#include "qvac_grid/models/dflash/dflash_model.h"
#include "qvac_grid/speculative/dflash_worker_v2.h"
#include "qvac_grid/layers/attention/attention_backend.h"
#include "qvac_grid/mem_cache/paged_attention_kv_pool.h"
#include "qvac_grid/model_loader/safetensors.h"
#include <ATen/cuda/CUDAGraph.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAFunctions.h>
#include <cstring>
#include <cmath>
#include <fstream>
#include <iostream>
#include <sstream>

using namespace qvac_grid;
namespace {
struct Fixture {
  SafetensorsFile file;
  explicit Fixture(const std::filesystem::path& p) : file(p) {}
  at::Tensor get(const std::string& name) const {
    const auto& info = file.tensor(name);
    const auto dtype = info.dtype == "BF16" ? at::kBFloat16 : info.dtype == "F32" ? at::kFloat
        : info.dtype == "I32" ? at::kInt : at::kLong;
    auto host = at::empty(info.shape, at::TensorOptions().dtype(dtype));
    const auto bytes = file.data(name);
    TORCH_CHECK(bytes.size() == host.nbytes(), "fixture dtype mismatch");
    std::memcpy(host.data_ptr(), bytes.data(), bytes.size());
    return host.to(at::Device(at::kCUDA, 0));
  }
};
void check_equal(const at::Tensor& a, const at::Tensor& b, const std::string& label) {
  TORCH_CHECK(a.sizes() == b.sizes() && a.scalar_type() == b.scalar_type() && at::equal(a, b),
      label, " differs from T");
}
struct RecordingBackend final : AttentionBackend {
  at::Tensor last, track;
  std::vector<std::int64_t>* events;
  void update_mamba_state_after_mtp_verify(const at::Tensor& l, const at::Tensor&,
      const at::Tensor& t, const at::Tensor&, const ForwardStateSlots*) override {
    events->push_back(4); last = l; track = t;
  }
};
}
int main(int argc, char** argv) {
  if (argc != 3) return 2;
  if (!c10::cuda::device_count()) return 77;
  try {
    c10::cuda::CUDAGuard guard(0);
    const at::Device device(at::kCUDA, 0);
    const std::filesystem::path manifest(argv[1]);
    auto package = std::make_shared<AotKernelPackage>(KernelManifest::from_file(manifest), manifest.parent_path());
    PackageKernels kernels(package, 0);
    for (const auto& entry : std::filesystem::directory_iterator(argv[2])) {
      if (!entry.is_directory()) continue;
      std::ifstream in(entry.path() / "config.json"); std::ostringstream text; text << in.rdbuf();
      auto config = DFlashModelConfig::from_json(json::parse(text.str()));
      DFlashDraftModel model(config, LinearOptions{.device=device, .kernels=&kernels});
      TorchCheckpoint checkpoint(entry.path() / "0/weights"); model.load_weights(checkpoint);
      PagedAttentionKvPool pool(8, 128, 1, 128, config.head_dim, device);
      for (std::int64_t i = 0; i < config.num_layers; ++i) pool.register_mha_layer(config.num_kv_heads);
      DFlashWorkerV2 worker(kernels, model, pool.layer_router(&kernels), device, 8200, std::nullopt, 1, 8);
      worker.init_fused_kv_helper();
      Fixture initial(entry.path() / "0/fixture.safetensors");
      auto target = initial.get("done_target"), logits = initial.get("done_logits");
      auto bias = initial.get("done_bias"), predict = initial.get("done_predict");
      DFlashVerifyCompletionInput args;
      args.candidates = initial.get("done_candidates"); args.prefix_lens = initial.get("done_prefix");
      args.positions = initial.get("positions"); args.draft_cache_locs = initial.get("done_locations");
      const auto bs = args.prefix_lens.numel();
      args.req_pool_indices = at::arange(bs, args.prefix_lens.options());
      args.mamba_track_interval = 8;
      std::vector<std::int64_t> events;
      RecordingBackend backend; backend.events = &events; args.target_attention_backend = &backend;
      DFlashVerifySamplingInfo sampling;
      sampling.batch_size = bs; sampling.logit_bias = bias;
      sampling.custom_logit_processor = [&](at::Tensor& x, std::int64_t repeat) {
        TORCH_CHECK(repeat == 8, "incorrect processor repeat"); events.push_back(1); x.mul_(.75).add_(.3);
      };
      args.sampling_info = &sampling;
      args.sync_target_predict = [&](at::Tensor&) { events.push_back(3); };
      at::Tensor published, before_write_k, before_write_v;
      args.on_publish = [&](const at::Tensor& lengths) {
        events.push_back(5); published = lengths.clone();
        before_write_k = pool.key_cache(0).clone(); before_write_v = pool.value_cache(0).clone();
      };
      DFlashVerifyCompletionOutput output;
      std::unique_ptr<Sampler> sampler;
      at::Tensor sample_ids, sample_q;
      SpeculativeVerifySamplingInfo target_sampling;
      target_sampling.need_top_k = false;
      bool sampled = false, block_verification = false;
      auto load = [&](int version) {
        Fixture f(entry.path() / std::to_string(version) / "fixture.safetensors");
        target.copy_(f.get("done_target")); logits.copy_(f.get("done_logits"));
        bias.copy_(f.get("done_bias")); predict.copy_(f.get("done_predict"));
        args.candidates.copy_(f.get("done_candidates")); args.prefix_lens.copy_(f.get("done_prefix"));
        args.positions.copy_(f.get("positions")); args.draft_cache_locs.copy_(f.get("done_locations"));
        if (sampled) {
          sample_ids = f.get("done_ids"); sample_q = f.get("done_q");
          target_sampling.temperatures = f.get("done_temperatures");
          sampler = std::make_unique<Sampler>(kernels, device,
              f.get("done_seed").item<std::int64_t>(), SamplingBackend::kFlashInfer);
        }
        return f;
      };
      auto run = [&] {
        for (std::int64_t i = 0; i < config.num_layers; ++i) {
          pool.key_cache(i).fill_(.5); pool.value_cache(i).fill_(-.5);
        }
        ModelRunnerOutput result;
        result.logits_output.next_token_logits = logits.clone();
        result.logits_output.hidden_states = target; result.can_run_graph = true;
        result.forward_pass_id = 42; result.state_updated = true;
        // Record only this invocation. The preceding scenario may have
        // tracked recurrent state even when this one does not call the backend.
        events.clear(); backend.last = at::Tensor{}; backend.track = at::Tensor{};
        output = sampled ? worker.complete_verify_selector(std::move(result), args,
            sample_ids, sample_q, target_sampling, *sampler, block_verification)
            : worker.complete_verify_greedy(std::move(result), args);
      };
      auto check = [&](const Fixture& f, bool host_events) {
        check_equal(output.acceptance.out_tokens.flatten(), f.get("done_tokens"), "tokens");
        check_equal(output.acceptance.commit_lens, f.get("done_commit"), "commit");
        check_equal(output.acceptance.new_seq_lens, f.get("done_lengths"), "lengths");
        check_equal(output.next_draft_input.bonus_tokens, f.get("done_bonus"), "bonus");
        check_equal(output.next_draft_input.new_seq_lens, f.get("done_lengths"), "next lengths");
        check_equal(output.target_output.logits_output.next_token_logits, f.get("done_adjusted"), "adjusted");
        check_equal(published, f.get("done_published"), "publication");
        TORCH_CHECK(!output.target_output.logits_output.hidden_states.defined() &&
            output.target_output.can_run_graph && output.target_output.state_updated &&
            output.target_output.forward_pass_id == 42, "target metadata or capture lifetime changed");
        const auto& next = output.next_draft_input;
        TORCH_CHECK(next.topk_p.sizes() == at::IntArrayRef({bs, 0}) && next.topk_p.scalar_type() == at::kFloat &&
            next.topk_index.sizes() == at::IntArrayRef({bs, 0}) && next.topk_index.scalar_type() == at::kLong &&
            next.hidden_states.sizes() == at::IntArrayRef({bs, 0}) && next.hidden_states.scalar_type() == at::kHalf &&
            next.bonus_tokens.is_same(output.acceptance.bonus) &&
            next.new_seq_lens.is_same(output.acceptance.new_seq_lens), "next draft metadata changed");
        check_equal(before_write_k, at::full_like(before_write_k, .5), "publish before key write");
        check_equal(before_write_v, at::full_like(before_write_v, -.5), "publish before value write");
        if (args.need_mamba_verify_commit) check_equal(backend.last, f.get("done_last"), "recurrent step");
        else TORCH_CHECK(!backend.last.defined(), "unexpected recurrent commit");
        if (args.mamba_track_indices.defined()) check_equal(backend.track, f.get("done_track"), "track step");
        else TORCH_CHECK(!backend.track.defined(), "invented recurrent checkpoint");
        if (host_events) check_equal(at::tensor(events, at::TensorOptions().dtype(at::kLong)).to(device),
                                    f.get("done_events"), "callback order");
        for (std::int64_t i = 0; i < config.num_layers; ++i) {
          check_equal(pool.key_cache(i), f.get("done_k." + std::to_string(i)), "committed key");
          check_equal(pool.value_cache(i), f.get("done_v." + std::to_string(i)), "committed value");
        }
      };
      for (int scenario = 0; scenario < 6; ++scenario) {
        const auto mode = scenario % 3;
        sampled = scenario >= 3; block_verification = mode == 2;
        args.target_predict = mode == 1 ? predict : at::Tensor{};
        args.need_mamba_verify_commit = mode != 0;
        args.mamba_track_indices = mode == 2 ? args.req_pool_indices : at::Tensor{};
        args.apply_grammar_mask = {};
        if (mode == 2) args.apply_grammar_mask = [&](at::Tensor& x) {
          events.push_back(2); x.slice(0, 0, x.size(0), 2).select(1, 0).fill_(-INFINITY);
        };
        auto f = load(scenario * 3); run(); check(f, true);
        if (sampled) {
          check_equal(sampler->uniform({7}), f.get("done_next_uniforms"), "completion RNG advancement");
          for (int mutation = 1; mutation < 3; ++mutation) {
            auto changed = load(scenario * 3 + mutation); run(); check(changed, true);
            check_equal(sampler->uniform({7}), changed.get("done_next_uniforms"), "changed completion RNG");
          }
          continue; // Serving graph runner tests cover RNG graph ownership.
        }
        // Exercise the worker's sampled-result publication/commit boundary with
        // fixed acceptance outputs. Distribution/kernel parity is a separate
        // test; the injected result here is the captured SGLang result.
        auto sparse_ids = args.candidates.slice(1, 1).unsqueeze(-1);
        auto sparse_q = at::ones(sparse_ids.sizes(), logits.options());
        int sampled_calls = 0, sync_calls = 0;
        auto accepted = worker.accept_block_selector(args.candidates, logits,
            sparse_ids, sparse_q,
            [&](const at::Tensor& candidates, const at::Tensor& target_logits, const at::Tensor& dense) {
              TORCH_CHECK(candidates.is_same(args.candidates) && target_logits.is_same(logits),
                  "selector accept changed input ownership");
              check_equal(dense, at::zeros_like(dense).scatter_(-1, sparse_ids, sparse_q), "dense selector q");
              ++sampled_calls;
              return std::pair{(f.get("done_commit")-1).to(at::kLong), f.get("done_bonus").to(at::kInt)};
            }, [&](at::Tensor& x) {
              TORCH_CHECK(x.scalar_type() == (sync_calls == 0 ? at::kInt : at::kLong),
                  "selector accept sync dtype/order differs");
              // Commit must consume the synchronized result, not local values.
              if (sync_calls == 0) x.zero_(); else x.fill_(3);
              ++sync_calls;
            });
        TORCH_CHECK(sampled_calls == 1 && sync_calls == 2 && !accepted.new_seq_lens.defined(),
            "selector accept callback/publication contract differs");
        check_equal(accepted.commit_lens, at::ones({bs}, args.candidates.options().dtype(at::kInt)),
            "synchronized selector commits");
        check_equal(accepted.out_tokens.select(1,0), at::full({bs},3,args.candidates.options()),
            "synchronized selector bonus");
        // Capture once per callback mode. Change all input tensors on replay,
        // comparing three independent recorded inputs under each fixed callback
        // mode.
        C10_CUDA_CHECK(cudaDeviceSynchronize());
        auto stream = c10::cuda::getStreamFromPool(); c10::cuda::CUDAStreamGuard sg(stream);
        run(); check(f, true);
        at::cuda::CUDAGraph graph; graph.capture_begin(); run(); graph.capture_end();
        target.zero_(); logits.fill_(17); bias.zero_(); predict.zero_();
        args.candidates.zero_(); args.prefix_lens.zero_(); args.draft_cache_locs.zero_();
        for (int mutation = 0; mutation < 3; ++mutation) {
          auto changed = load(mode * 3 + mutation); graph.replay(); check(changed, false);
        }
        f = load(mode * 3 + 2);
        // Captures are consumed synchronously, never retained in the result.
        target.zero_(); check(f, false);
      }
      std::cout << entry.path().filename() << " verify completion exact eager/replay PASS" << std::endl;
    }
  } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
  return 0;
}
