#include "qvac_grid/models/dflash/dflash_model.h"
#include "qvac_grid/models/dflash/dflash_executable_model.h"
#include "qvac_grid/managers/draft_tp_worker.h"
#include "qvac_grid/speculative/dflash_worker_v2.h"
#include "qvac_grid/speculative/draft_worker_common.h"
#include "qvac_grid/layers/attention/flashattention_backend.h"
#include "qvac_grid/layers/attention/paged_attention_backend.h"
#include "qvac_grid/layers/attention/gated_full_attention.h"
#include "qvac_grid/model_executor/forward_context.h"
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
  at::Tensor get(const std::string& name) const {
    const auto& info = file.tensor(name);
    const auto dtype = info.dtype == "BF16" ? at::kBFloat16 : info.dtype == "F32" ? at::kFloat : at::kLong;
    auto host = at::empty(info.shape, at::TensorOptions().dtype(dtype));
    const auto bytes = file.data(name);
    if (bytes.size() != host.nbytes()) throw std::runtime_error("fixture dtype mismatch");
    std::memcpy(host.data_ptr(), bytes.data(), bytes.size());
    return host.to(at::Device(at::kCUDA, 0));
  }
};
void check_equal(const at::Tensor& actual, const at::Tensor& expected, const std::string& label) {
  if (actual.sizes() != expected.sizes() || !at::equal(actual, expected))
    throw std::runtime_error(label + " differs from T" + (actual.numel() && actual.sizes() == expected.sizes()
        ? "; max=" + std::to_string((actual.to(at::kFloat) - expected.to(at::kFloat)).abs().max().item<double>()) : ""));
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
    KernelSelection selection;
    selection.architecture = package->manifest().architectures().front();
    selection.sm_target = package->manifest().target(); selection.tensor_parallel_size = 1;
    for (const auto& entry : std::filesystem::directory_iterator(argv[2])) {
      if (!entry.is_directory()) continue;
      std::cout << entry.path().filename() << " paged starting" << std::endl;
      std::ifstream in(entry.path() / "config.json"); std::ostringstream text; text << in.rdbuf();
      const auto raw = json::parse(text.str());
      auto config = DFlashModelConfig::from_json(raw);
      const bool target_input = raw.object().contains("fixture_verify_input") &&
          raw.object().at("fixture_verify_input").boolean();
      const bool block_forward = raw.object().contains("fixture_block_forward") &&
          raw.object().at("fixture_block_forward").boolean();
      std::optional<std::int64_t> window;
      if (raw.object().contains("fixture_window") && !raw.object().at("fixture_window").is_null())
        window = static_cast<std::int64_t>(raw.object().at("fixture_window").number());
      Fixture initial(entry.path() / "0/fixture.safetensors");
      const auto block = initial.get("block").item<std::int64_t>();
      ModelRunnerConfig runner_config;
      runner_config.devices = {device.index()}; runner_config.init_collectives = false;
      runner_config.state_slots = 8; runner_config.max_sequence_length = 16;
      DFlashExecutionOptions options;
      options.checkpoint = entry.path() / "0/weights";
      options.linear = LinearOptions{.device=device, .kernels=&kernels};
      options.block_size = block; options.page_size = 1; options.max_total_tokens = 128;
      options.attention.attention_backend = "fa3"; options.kernel_selection = selection;
      DraftTpModelWorker draft(std::make_unique<ModelRunner>(runner_config,
          ModelFactory{[&](ModelRunner& r) {
            return std::make_unique<DFlashExecutableModel>(r, config, options, *package);
          }}));
      auto& runner = draft.runner();
      runner.initialize(); runner.alloc_memory_pool(); runner.init_attention_backends();
      auto& model = static_cast<DFlashExecutableModel&>(runner.model()).draft_model();
      auto& pool = *runner.kv_pools().front();
      auto table = runner.request_pool()->req_to_token();
      auto& backend = *runner.attention_backend();
      DFlashWorkerV2 worker(kernels, model, pool.layer_router(&kernels), device, 8200, window, 1, block);
      worker.init_fused_kv_helper();
      std::unique_ptr<ParallelLMHead> head;
      std::unique_ptr<SelectorDraftSampler> sampler;
      std::int64_t capture_tail_calls = 0;
      auto* selector = dynamic_cast<DFlash2DraftModel*>(&model);
      if (block_forward) {
        if (!selector) throw std::runtime_error("block fixture requires selector model");
        auto weight = initial.get("block_head");
        head = std::make_unique<ParallelLMHead>(weight.size(0), config.hidden_size,
            VocabParallelOptions{.device=device, .kernels=&kernels});
        head->param("weight").weight_loader(head->param("weight"), weight, {});
        selector->bind_lm_head(*head, false);
        sampler = std::make_unique<SelectorDraftSampler>(*selector, block, 8, device, false);
        runner.capture_tail_hooks.push_back(make_draft_sampler_capture_hook(
            [&](const at::Tensor& states, const at::Tensor& ids) {
              ++capture_tail_calls;
              (*sampler)(states, ids);
            }));
      }
      const bool fused = bool(initial.get("paged_fused").item<std::int64_t>());
      auto target = initial.get("paged_target"), ctx_loc = initial.get("paged_ctx_loc"), ctx_pos = initial.get("paged_ctx_pos");
      auto hidden = initial.get("hidden"), positions = initial.get("positions");
      auto reqs = initial.get("paged_reqs"), lens = initial.get("paged_lens"), loc = initial.get("paged_out_loc");
      ForwardBatch batch;
      batch.forward_mode = ForwardMode::DRAFT_EXTEND_V2;
      batch.out_cache_loc = loc;
      batch.batch_size = reqs.numel();
      batch.device = device;
      batch.input_ids = at::zeros({hidden.size(0)}, hidden.options().dtype(at::kLong));
      batch.input_embeds = hidden; batch.positions = positions;
      auto spec = std::make_shared<PagedAttentionSpecInput>();
      spec->qo = at::arange(batch.batch_size + 1, at::TensorOptions().dtype(at::kInt)) * block;
      spec->req_pool_indices = reqs; spec->kv_lens = lens; spec->tokens = hidden.size(0);
      batch.spec_info = spec;
      DFlashDraftBlock prepared_block;
      auto prefix = initial.get("paged_prefix");
      auto target_table = table.clone();
      std::shared_ptr<PagedAttentionPlan> phase_plan;
      bool preserve_graph_inputs = false;
      auto load = [&](int version) {
        Fixture f(entry.path() / std::to_string(version) / "fixture.safetensors");
        table.copy_(f.get("paged_table")); reqs.copy_(f.get("paged_reqs")); lens.copy_(f.get("paged_lens"));
        loc.copy_(f.get("paged_out_loc")); target.copy_(f.get("paged_target"));
        ctx_loc.copy_(f.get("paged_ctx_loc")); ctx_pos.copy_(f.get("paged_ctx_pos"));
        hidden.copy_(f.get("hidden")); positions.copy_(f.get("positions"));
        if (block_forward) {
          target_table.copy_(f.get("paged_table")); prefix.copy_(f.get("paged_prefix"));
          prepared_block = worker.prepare_draft_block(f.get("block_anchors"), prefix, reqs,
              target_table, *config.draft.mask_token_id);
          DFlashDraftForwardInput in;
          in.block = prepared_block; in.input_embeds = hidden;
          in.prefix_lens = prefix; in.req_pool_indices = reqs;
          in.target_req_to_token = target_table; in.use_compact_draft_cache = window.has_value();
          in.enable_num_token_non_padded = true; in.can_run_decode_cuda_graph = true;
          auto host = prefix.to(at::kCPU);
          std::vector<std::int64_t> allocated(batch.batch_size);
          if (version == 0) in.batch_seq_lens_cpu = host;
          else if (version == 1) {
            in.nxt_kv_lens_cpu = host + block + 2;
            in.nxt_kv_lens_sum = in.nxt_kv_lens_cpu.sum().item<std::int64_t>();
          } else {
            for (std::size_t i = 0; i < allocated.size(); ++i)
              allocated[i] = host[i].item<std::int64_t>() + block + 2;
            in.allocated_lens = allocated;
          }
          auto staged = worker.prepare_draft_forward(runner, in, phase_plan);
          const auto staged_spec = std::static_pointer_cast<PagedAttentionSpecInput>(staged.spec_info);
          check_equal(staged_spec->kv_lens, f.get("paged_lens"), "draft KV lengths");
          check_equal(table, f.get("paged_draft_table"), "draft request table");
          check_equal(staged.positions, f.get("positions"), "block positions");
          check_equal(staged.out_cache_loc, f.get("paged_out_loc"), "block locations");
          if (staged.forward_mode != ForwardMode::TARGET_VERIFY ||
              staged.capture_hidden_mode != CaptureHiddenMode::NULL_MODE ||
              !staged.can_run_decode_cuda_graph ||
              staged.num_token_non_padded.item<std::int32_t>() != hidden.size(0))
            throw std::runtime_error("draft forward mode/capture/count changed");
          std::int64_t expected_sum = 0;
          for (std::size_t row = 0; row < staged.seq_lens_cpu.size(); ++row) {
            const auto committed = host[row].item<std::int64_t>();
            const auto expected = window ? (version == 2 ? *window :
                std::min(*window, committed + (version == 1 ? block + 2 : 0))) :
                committed + block + (version == 0 ? 0 : 2);
            if (staged.seq_lens_cpu[row] != expected)
              throw std::runtime_error("draft host bound changed");
            expected_sum += expected;
          }
          if (staged.seq_lens_sum != expected_sum) throw std::runtime_error("draft host sum changed");
          if (preserve_graph_inputs) {
            batch.seq_lens.copy_(staged.seq_lens);
            spec->kv_lens.copy_(staged_spec->kv_lens);
          } else {
            batch = std::move(staged); spec = std::move(staged_spec);
          }
          sampler->stage_sampling_params(batch.batch_size, nullptr);
        }
        if (target_input) {
          prefix.copy_(f.get("paged_prefix"));
          ForwardBatch committed;
          committed.forward_mode = ForwardMode::DECODE;
          committed.batch_size = reqs.numel(); committed.device = device;
          committed.input_embeds = hidden;
          committed.seq_lens = prefix; committed.req_pool_indices = reqs;
          const auto host = prefix.to(at::kCPU).contiguous();
          committed.seq_lens_cpu.assign(host.const_data_ptr<std::int64_t>(),
              host.const_data_ptr<std::int64_t>() + reqs.numel());
          auto staged = worker.prepare_target_verify(committed, batch.input_ids,
              positions, loc, phase_plan, {});
          auto staged_spec = std::static_pointer_cast<PagedAttentionSpecInput>(staged.spec_info);
          check_equal(staged_spec->kv_lens, lens, "target KV lengths");
          TORCH_CHECK(staged.capture_hidden_mode == CaptureHiddenMode::FULL &&
              !staged.return_hidden_states_before_norm, "target capture mode changed");
          if (preserve_graph_inputs) spec->kv_lens.copy_(staged_spec->kv_lens);
          else { batch = std::move(staged); spec = std::move(staged_spec); }
        }
        return f;
      };
      at::Tensor output;
      DFlashDraftForwardOutput proposal;
      bool graph_body = false;
      auto run = [&] {
        for (std::int64_t i = 0; i < config.num_layers; ++i) {
          pool.key_cache(i).fill_(.5); pool.value_cache(i).fill_(-.5);
        }
        worker.append_target_hidden_to_draft_kv_by_loc(target, ctx_loc, ctx_pos);
        if (block_forward) {
          proposal = worker.forward_selector_draft(runner, batch, prepared_block, *selector,
              nullptr, false, graph_body ? sampler.get() : nullptr);
          output = proposal.hidden_states;
        } else {
          // Reproduce the existing graph owner's per-phase metadata work.
          batch.forward_metadata_ready = false;
          ModelRunnerOutput result;
          if (target_input) {
            result = worker.forward_target_verify(runner, batch);
            const auto view = prepared_paged_verify_attention(batch, backend, table, kernels);
            TORCH_CHECK(view.backend == &backend && view.extend_mode == ForwardMode::TARGET_VERIFY &&
                view.num_tokens == batch.num_tokens() && view.positions.is_same(batch.positions) &&
                view.out_cache_loc.is_same(batch.out_cache_loc), "target attention binding changed");
          }
          else {
            backend.init_forward_metadata(batch);
            batch.mark_forward_metadata_ready();
            result = runner.forward_prepared(batch);
          }
          if (result.logits_output.next_token_logits.defined())
            throw std::runtime_error("draft runner must not project target logits");
          output = result.logits_output.hidden_states;
        }
      };
      auto check = [&](const Fixture& f) {
        check_equal(output, f.get("output"), "paged backbone hidden");
        for (std::int64_t i = 0; i < config.num_layers; ++i) {
          check_equal(pool.key_cache(i), f.get("paged_k." + std::to_string(i)), "paged key");
          check_equal(pool.value_cache(i), f.get("paged_v." + std::to_string(i)), "paged value");
        }
        if (worker.uses_fused_kv_materialize() != fused) throw std::runtime_error("unexpected context fallback");
        if (block_forward) {
          check_equal(proposal.draft_tokens, f.get("block_tokens"), "worker proposals");
          if (proposal.candidate_ids.defined() || proposal.q_rows.defined())
            throw std::runtime_error("greedy worker must not publish sparse q");
          if (graph_body) {
            check_equal(sampler->candidate_out.narrow(0, 0, batch.batch_size), f.get("block_candidates"), "graph candidates");
            check_equal(sampler->q_out.narrow(0, 0, batch.batch_size), f.get("block_q"), "graph q");
          }
        }
      };
      phase_plan = backend.create_plan(false); spec->plan = phase_plan;
      for (int version = 0; version < 3; ++version) { auto f = load(version); run(); check(f); }
      TORCH_CHECK(capture_tail_calls == 0, "capture tail ran during eager draft forward");
      C10_CUDA_CHECK(cudaDeviceSynchronize());
      auto stream = c10::cuda::getStreamFromPool(); c10::cuda::CUDAStreamGuard sg(stream);
      phase_plan = backend.create_plan(true); spec->plan = phase_plan;
      graph_body = true;
      auto f = load(0); preserve_graph_inputs = true; run(); check(f); load(0);
      at::cuda::CUDAGraph graph; graph.capture_begin(); run(); graph.capture_end();
      const auto calls_at_capture = capture_tail_calls;
      TORCH_CHECK(!block_forward || calls_at_capture == 2, "capture tail omitted or run twice");
      for (int version = 0; version < 3; ++version) { auto expected = load(version); graph.replay(); check(expected); }
      TORCH_CHECK(capture_tail_calls == calls_at_capture, "graph replay invoked host capture tail");
      if (runner.stage() != ModelRunner::Stage::kAttentionBackends ||
          &draft.request_to_token_pool() != runner.request_pool().get())
        throw std::runtime_error("draft runner ownership mismatch");
      std::cout << entry.path().filename() << " runner paged hidden/KV exact eager and changed-input graph PASS" << std::endl;
    }
  } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
  return 0;
}
