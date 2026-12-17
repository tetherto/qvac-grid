#include "qvac_grid/models/dflash/dflash_model.h"
#include "qvac_grid/speculative/dflash_worker_v2.h"
#include "qvac_grid/mem_cache/paged_attention_kv_pool.h"
#include "qvac_grid/model_loader/safetensors.h"
#include <ATen/cuda/CUDAGraph.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAFunctions.h>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>

using namespace qvac_grid;
namespace {
struct Fixture {
  SafetensorsFile file;
  explicit Fixture(const std::filesystem::path& p) : file(p) {}
  at::Tensor get(const std::string& name, bool cpu = false) const {
    const auto& info = file.tensor(name);
    const auto dtype = info.dtype == "BF16" ? at::kBFloat16 : info.dtype == "F32" ? at::kFloat
        : info.dtype == "I32" ? at::kInt : at::kLong;
    auto host = at::empty(info.shape, at::TensorOptions().dtype(dtype));
    const auto bytes = file.data(name);
    TORCH_CHECK(bytes.size() == host.nbytes(), "fixture dtype mismatch");
    std::memcpy(host.data_ptr(), bytes.data(), bytes.size());
    return cpu ? host : host.to(at::Device(at::kCUDA, 0));
  }
  std::vector<std::int32_t> lengths(const std::string& name) const {
    const auto t = get(name, true);
    return {t.const_data_ptr<std::int32_t>(), t.const_data_ptr<std::int32_t>() + t.numel()};
  }
};
void equal(const at::Tensor& a, const at::Tensor& b, const std::string& label) {
  TORCH_CHECK(a.sizes() == b.sizes() && a.scalar_type() == b.scalar_type() && at::equal(a, b),
      label, " differs from T");
}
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
      auto target = initial.get("pre_target");
      DFlashPrefillCompletionInput args;
      args.next_token_ids = initial.get("pre_ids"); args.draft_cache_locs = initial.get("pre_locations");
      ForwardBatch batch;
      batch.forward_mode = ForwardMode::EXTEND;
      batch.seq_lens = initial.get("pre_lengths"); batch.batch_size = batch.seq_lens.numel();
      batch.positions = initial.get("pre_positions"); batch.out_cache_loc = args.draft_cache_locs;
      batch.extend_seq_lens_cpu = initial.lengths("pre_extend");
      batch.extend_prefix_lens_cpu = initial.lengths("pre_prefix");
      std::vector<std::int64_t> events;
      at::Tensor published, before_k, before_v;
      args.sync_target_ids = [&](at::Tensor& ids) { events.push_back(1); ids.add_(1); };
      args.on_publish = [&](const at::Tensor& lengths) {
        events.push_back(2); published = lengths.clone();
        before_k = pool.key_cache(0).clone(); before_v = pool.value_cache(0).clone();
      };
      auto reset_pool = [&] {
        for (std::int64_t i = 0; i < config.num_layers; ++i) {
          pool.key_cache(i).fill_(.5); pool.value_cache(i).fill_(-.5);
        }
      };
      auto result = [&] {
        ModelRunnerOutput out;
        out.logits_output.hidden_states = target;
        out.forward_pass_id = 42; out.can_run_graph = true;
        return out;
      };
      DFlashPrefillCompletionOutput output;
      auto load = [&](int version) {
        Fixture f(entry.path() / std::to_string(version) / "fixture.safetensors");
        target.copy_(f.get("pre_target")); args.next_token_ids.copy_(f.get("pre_ids"));
        args.draft_cache_locs.copy_(f.get("pre_locations"));
        batch.positions.copy_(f.get("pre_positions")); batch.seq_lens.copy_(f.get("pre_lengths"));
        batch.extend_seq_lens_cpu = f.lengths("pre_extend");
        batch.extend_prefix_lens_cpu = f.lengths("pre_prefix");
        return f;
      };
      auto run = [&] {
        reset_pool(); events.clear(); output = worker.complete_prefill(result(), batch, args);
      };
      auto check = [&](const Fixture& f, bool host_events) {
        equal(output.next_token_ids, f.get("pre_bonus"), "synced target IDs");
        equal(output.new_seq_lens, f.get("pre_lengths"), "committed lengths");
        equal(output.next_draft_input.bonus_tokens, f.get("pre_bonus"), "next bonus");
        equal(output.next_draft_input.new_seq_lens, f.get("pre_next_lengths"), "next lengths");
        equal(published, f.get("pre_published"), "publication");
        equal(before_k, at::full_like(before_k, .5), "publish before key write");
        equal(before_v, at::full_like(before_v, -.5), "publish before value write");
        TORCH_CHECK(output.new_seq_lens.is_same(batch.seq_lens) &&
            output.next_token_ids.is_same(args.next_token_ids) &&
            output.next_draft_input.bonus_tokens.is_same(output.next_token_ids) &&
            !output.target_output.logits_output.hidden_states.defined() &&
            output.target_output.forward_pass_id == 42 && output.target_output.can_run_graph,
            "prefill aliases/capture lifetime/metadata changed");
        if (host_events) equal(at::tensor(events, at::kLong).to(device), f.get("pre_events"), "callback order");
        for (std::int64_t i = 0; i < config.num_layers; ++i) {
          equal(pool.key_cache(i), f.get("pre_k." + std::to_string(i)), "prompt key");
          equal(pool.value_cache(i), f.get("pre_v." + std::to_string(i)), "prompt value");
        }
      };
      for (int v = 0; v < 3; ++v) { auto f = load(v); run(); check(f, true); }
      C10_CUDA_CHECK(cudaDeviceSynchronize());
      auto stream = c10::cuda::getStreamFromPool(); c10::cuda::CUDAStreamGuard sg(stream);
      auto f = load(0); run(); check(f, true);
      f = load(0);
      at::cuda::CUDAGraph graph; graph.capture_begin(); run(); graph.capture_end();
      for (int v = 0; v < 3; ++v) { auto changed = load(v); graph.replay(); check(changed, false); }
      f = load(2); graph.replay(); check(f, false);
      target.zero_(); check(f, false);  // No retained reference is needed by KV.
      std::vector<std::int64_t> rejects;
      for (int missing = 0; missing < 4; ++missing) {
        reset_pool(); events.clear(); auto altered = batch; auto out = result();
        if (missing == 0) out.logits_output.hidden_states = at::Tensor{};
        if (missing == 1) altered.extend_seq_lens_cpu.reset();
        if (missing == 2) altered.extend_prefix_lens_cpu.reset();
        if (missing == 3) altered.out_cache_loc = at::Tensor{};
        try { worker.complete_prefill(std::move(out), altered, args); rejects.push_back(0); }
        catch (const c10::Error&) { rejects.push_back(1); }
        TORCH_CHECK(events == std::vector<std::int64_t>({1, 2}), "error publication ordering changed");
        for (std::int64_t i = 0; i < config.num_layers; ++i) {
          equal(pool.key_cache(i), at::full_like(pool.key_cache(i), .5), "error key writes");
          equal(pool.value_cache(i), at::full_like(pool.value_cache(i), -.5), "error value writes");
        }
      }
      equal(at::tensor(rejects, at::kLong).to(device), f.get("pre_reject"), "T prefill errors");
      ForwardBatch idle;
      idle.seq_lens = batch.seq_lens.slice(0, 0, 0);
      auto idle_args = args; idle_args.next_token_ids = args.next_token_ids.slice(0, 0, 0);
      events.clear(); auto idle_out = worker.complete_prefill(result(), idle, idle_args);
      TORCH_CHECK(events == std::vector<std::int64_t>({1, 2}) &&
          idle_out.target_output.logits_output.hidden_states.is_same(target) &&
          idle_out.next_draft_input.bonus_tokens.numel() == 0 &&
          idle_out.next_draft_input.new_seq_lens.numel() == 0,
          "idle rank did not skip context consumption");
      // Idle decode publishes empty int64 lengths, int32 acceptance and int64
      // tokens, retaining the running input for overlap collection.
      ScheduleBatch scheduled;
      SamplingBatchInfo sampling({}, config.vocab_size, device, nullptr, false);
      Sampler sampler(kernels, device, 1234, SamplingBackend::kFlashInfer);
      DFlashGenerationInput generation;
      int idle_publications = 0;
      generation.decode.on_publish = [&](const at::Tensor& lengths) {
        TORCH_CHECK(lengths.numel() == 0 && lengths.scalar_type() == at::kLong,
            "idle publication dtype differs from T");
        ++idle_publications;
      };
      generation.wait_for_fused_hicache_load = [] {
        TORCH_CHECK(false, "idle decode ran prefill cache wait");
      };
      for (int repeat = 0; repeat < 2; ++repeat) {
        const auto previous = scheduled.spec_info;
        auto generated = worker.forward_batch_generation(scheduled, idle, sampling, sampler, generation);
        equal(generated.next_token_ids, f.get("idle_tokens"), "T idle output IDs");
        equal(generated.accept_lens, f.get("idle_accept"), "T idle acceptance");
        equal(generated.new_seq_lens, f.get("idle_lengths"), "T idle lengths");
        TORCH_CHECK(scheduled.spec_info && (!previous || scheduled.spec_info == previous) &&
            generated.next_draft_input != scheduled.spec_info &&
            generated.speculative_num_draft_tokens == 8 && !generated.can_run_cuda_graph &&
            !generated.target_output.logits_output.next_token_logits.defined() &&
            !generated.pending_sample && generated.next_token_ids.numel() == 0 &&
            generated.next_token_ids.scalar_type() == at::kLong &&
            generated.accept_lens.numel() == 0 && generated.accept_lens.scalar_type() == at::kInt,
            "idle generation result differs from T");
      }
      scheduled.spec_info = std::make_shared<SpecInput>();
      bool rejected = false;
      try { (void)worker.forward_batch_generation(scheduled, idle, sampling, sampler, generation); }
      catch (const c10::Error& e) {
        rejected = std::string(e.what()).find(
            "DFLASH spec-v2 expected DFlashDraftInputV2 state on the running batch.") != std::string::npos;
      }
      TORCH_CHECK(rejected && idle_publications == 2, "invalid draft state must reject before publication");
      std::cout << entry.path().filename() << " prefill completion exact eager/replay PASS" << std::endl;
    }
  } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
  return 0;
}
