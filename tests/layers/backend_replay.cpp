#include "qvac_grid/layers/tiny_gemm.h"
#include "qvac_grid/layers/moe/moe_gate.h"
#include "qvac_grid/layers/moe/trtllm_moe_common.h"
#include "qvac_grid/layers/moe/topk.h"
#include "qvac_grid/layers/attention/gdn_convolution.h"
#include "qvac_grid/layers/attention/gdn_attention_metadata.h"
#include "qvac_grid/layers/attention/gdn_backend_core.h"
#include "qvac_grid/layers/attention/gdn_kernel_dispatcher.h"
#include "qvac_grid/layers/attention/paged_attention_backend.h"
#include "qvac_grid/layers/attention/gated_full_attention.h"
#include "qvac_grid/layers/radix_attention.h"
#include "qvac_grid/model_loader/torch_checkpoint.h"
#include "qvac_grid/models/qwen4_exp/qwen_ple.h"
#include <ATen/cuda/CUDAGraph.h>
#include <c10/cuda/CUDAGuard.h>
#include <fstream>
#include <iostream>
#include <sstream>

using namespace qvac_grid;
int main(int argc, char** argv) {
  if (argc != 3) return 77;
  try {
    TorchCheckpoint fixture(argv[1]);
    c10::cuda::CUDAStreamGuard stream(c10::cuda::getStreamFromPool());
    std::ifstream file(std::filesystem::path(argv[1]) / "cases.json");
    std::ostringstream text; text << file.rdbuf();
    const auto cases = json::parse(text.str());
    std::map<std::string, std::unique_ptr<PackageKernels>> packages;
    int checks = 0;
    for (const auto& c : cases.array()) {
      const auto name = c.at("name").string(), package = c.at("package").string();
      auto& kernels = packages[package];
      if (!kernels) {
        const auto path = std::filesystem::path(argv[2]) / "sm90" / package / "manifest.json";
        auto pkg = std::make_shared<AotKernelPackage>(KernelManifest::from_file(path), path.parent_path());
        kernels = std::make_unique<PackageKernels>(pkg, 0);
      }
      const auto kind = c.at("kind").string();
      std::unique_ptr<TinyGemm> tiny;
      std::unique_ptr<MoEGate> gate;
      std::unique_ptr<TrtllmMoEFinalize> finalize;
      std::unique_ptr<TopK> router;
      std::unique_ptr<FlashInferAttnBackend> attention;
      std::unique_ptr<GDNKernelDispatcher> gdn;
      std::shared_ptr<PagedAttentionPlan> attention_plan;
      ForwardBatch forward;
      FullAttentionBatch attention_batch;
      PagedAttentionForwardArgs attention_args;
      StandardTopKOutput route_output;
      std::optional<int64_t> live;
      ModelWeights weights;
      at::Tensor x, w, shared, key, value, chunk_states, decay, mapped_output, row_map;
      at::Tensor conv_state, conv_initial, windows;
      at::Tensor gate_a, gate_b, a_log, dt_bias, state_storage;
      at::Tensor ple_slots, ple_cu, ple_requests, ple_offsets, track_slots, track_offsets;
      GatedDeltaBatch batch;
      std::array<at::Tensor, 3> qkv;
      DeferredFinalizeOutput deferred;
      if (kind == "gdn_verify") {
        gdn = std::make_unique<GDNKernelDispatcher>(*kernels);
        x = fixture.view(name + ".0.x").cuda();
        key = fixture.view(name + ".k").cuda();
        value = fixture.view(name + ".v").cuda();
        gate_a = fixture.view(name + ".a").cuda();
        gate_b = fixture.view(name + ".b").cuda();
        a_log = fixture.view(name + ".a_log").cuda();
        dt_bias = fixture.view(name + ".dt_bias").cuda();
        conv_initial = fixture.view(name + ".state").cuda();
        // A layer view in an envelope-strided pool, not a contiguous clone.
        state_storage = at::empty({conv_initial.size(0), 2, conv_initial.size(1),
            conv_initial.size(2), conv_initial.size(3)}, conv_initial.options());
        conv_state = state_storage.select(1, 0);
        windows = fixture.view(name + ".0.windows").cuda();
        batch.query_start_loc = fixture.view(name + ".cu").cuda();
        batch.cache_indices = fixture.view(name + ".indices").cuda();
        batch.intermediate_indices = fixture.view(name + ".inter_indices").cuda();
        batch.num_sequences = batch.cache_indices.numel();
        batch.draft_tokens = c.at("width").integer();
        if (c.at("tree").boolean())
          batch.retrieve_parent_token = fixture.view(name + ".parents").cuda();
      } else if (kind == "ple_varlen") {
        x = fixture.view(name + ".0.x").cuda();
        w = fixture.view(name + ".weight").cuda();
        conv_initial = fixture.view(name + ".state").cuda();
        conv_state = at::empty_like(conv_initial);
        ple_slots = fixture.view(name + ".slots").cuda();
        ple_cu = fixture.view(name + ".cu").cuda();
        ple_requests = fixture.view(name + ".requests").cuda();
        ple_offsets = fixture.view(name + ".offsets").cuda();
        if (c.at("track").boolean()) {
          track_slots = fixture.view(name + ".track_slots").cuda();
          track_offsets = fixture.view(name + ".track_offsets").cuda();
        }
        bool rejected = false;
        try {
          (void)qwen_ple_varlen_convolution(*kernels, x, w, conv_state,
              ple_slots.to(at::kInt), ple_cu, ple_requests, ple_offsets, c.at("dilation").integer());
        } catch (const std::invalid_argument&) { rejected = true; }
        if (!rejected) throw std::runtime_error("PLE int32 slots accepted");
        if (track_slots.defined()) {
          rejected = false;
          try {
            (void)qwen_ple_varlen_convolution(*kernels, x, w, conv_state,
                ple_slots, ple_cu, ple_requests, ple_offsets, c.at("dilation").integer(), track_slots);
          } catch (const std::invalid_argument&) { rejected = true; }
          if (!rejected) throw std::runtime_error("PLE unpaired tracking accepted");
        }
      } else if (kind == "verify_plan") {
        x = fixture.view(name + ".0.x").cuda();
        attention = std::make_unique<FlashInferAttnBackend>(*kernels,
            PagedAttentionGeometry{"batch_prefill_bf16_bf16_hd256", x.device(), 24, 4, 256, 1});
        attention_plan = attention->create_plan(true);
        forward.forward_mode = ForwardMode::TARGET_VERIFY;
        attention_batch.extend_mode = ForwardMode::TARGET_VERIFY;
        attention_batch.qo_indptr = fixture.view(name + ".qo").cuda();
        attention_batch.kv_indptr = fixture.view(name + ".kv").cuda();
        attention_batch.kv_last_page_len = fixture.view(name + ".last").cuda();
        attention_args.key_cache = fixture.view(name + ".k").cuda();
        attention_args.value_cache = fixture.view(name + ".v").cuda();
        attention_batch.kv_indices = at::arange(attention_args.key_cache.size(0), x.options().dtype(at::kInt));
        attention_args.batch = &attention_batch;
        attention_args.kernels = kernels.get();
        attention_args.output = at::empty_like(x);
        attention_args.sm_scale = 1.0 / std::sqrt(256.0);
      } else if (kind == "tiny") {
        w = fixture.view(c.at("weight").string()).cuda();
        x = fixture.view(name + ".0.x").cuda();
        const auto dtype = fixture.view(name + ".0.expected").scalar_type();
        tiny = std::make_unique<TinyGemm>(*kernels, w.size(0), w.size(1), dtype);
        if (tiny->mma_min_m() != c.at("mma_min_m").integer() ||
            tiny->simt_schedule() != c.at("simt_schedule").string() ||
            tiny->mma_schedule() != c.at("mma_schedule").string())
          throw std::runtime_error("tiny_gemm runtime schedule differs from T: " + name);
        if (dtype == at::kFloat) {
          gate = std::make_unique<MoEGate>(weights, "gate", w.size(1), w.size(0),
              at::kBFloat16, w.device(), *kernels);
          gate->weight.copy_(w);
        }
      } else if (kind == "route") {
        TopKConfig config;
        config.top_k = c.at("top_k").integer();
        config.scoring_func = c.at("scoring").string();
        config.renormalize = c.at("renorm").boolean();
        config.shared_experts.num_fused_shared_experts = c.at("shared_slots").integer();
        if (config.scoring_func == "sigmoid") {
          config.routed_scaling_factor = c.at("scale").number();
          config.apply_routed_scaling_factor_on_output = true;
          config.use_grouped_topk = true;
          config.num_expert_group = config.topk_group = 1;
        }
        if (c.at("bias").boolean()) config.correction_bias = fixture.view(name + ".bias").cuda();
        if (!c.at("live").is_null()) live = c.at("live").integer();
        router = std::make_unique<TopK>(config, *kernels, at::Device(at::kCUDA, 0));
        x = fixture.view(name + ".0.x").cuda();
      } else if (kind == "chunk_output" || kind == "chunk_scatter") {
        x = fixture.view(name + ".0.x").cuda();
        key = fixture.view(name + ".k").cuda();
        value = fixture.view(name + ".v").cuda();
        chunk_states = fixture.view(name + ".h").cuda();
        decay = fixture.view(name + ".g").cuda();
        batch.query_start_loc = fixture.view(name + ".cu").cuda();
        batch.chunk_indices_o = fixture.view(name + ".indices").cuda();
        batch.chunk_o_bt = c.at("bt").integer();
        batch.num_chunks_o = batch.chunk_indices_o.size(0);
        if (kind == "chunk_scatter") {
          mapped_output = at::empty_like(fixture.view(name + ".0.expected").cuda());
          row_map = fixture.view(name + ".0.row_map").cuda();
          for (bool only_output : {false, true}) {
            bool rejected = false;
            try {
              (void)chunk_gdn_output(*kernels, x, key, value, chunk_states, decay, batch,
                  only_output ? mapped_output : at::Tensor{},
                  only_output ? at::Tensor{} : row_map);
            } catch (const std::invalid_argument&) { rejected = true; }
            if (!rejected) throw std::runtime_error("unpaired GDN mapped output accepted");
          }
        }
      } else if (kind == "qkv_split") {
        x = fixture.view(name + ".0.x").cuda();
        if (c.at("strided").boolean()) {
          auto padded = at::empty({x.size(0), x.size(1)*2}, x.options());
          auto view = padded.slice(1, 0, x.size(1)*2, 2);
          view.copy_(x); x = view;
        }
      } else if (kind == "convolution") {
        x = fixture.view(name + ".0.x").cuda();
        w = fixture.view(name + ".weight").cuda();
        conv_initial = fixture.view(name + ".state").cuda();
        conv_state = at::empty_like(conv_initial);
        batch.num_sequences = 2;
        batch.cache_indices = fixture.view(name + ".indices").cuda();
        batch.query_start_loc = fixture.view(name + ".cu").cuda();
        batch.has_initial_state = fixture.view(name + ".initial").cuda();
        batch.max_extend_len = c.at("length").integer();
        if (c.at("verify").boolean()) {
          batch.draft_tokens = batch.max_extend_len;
          batch.intermediate_indices = batch.cache_indices;
          windows = at::empty({conv_state.size(0), batch.draft_tokens, w.size(0), w.size(1)-1}, x.options());
        }
      } else {
        deferred.top_k = c.at("top_k").integer();
        deferred.gemm2_out = fixture.view(name + ".0.x").cuda();
        deferred.expanded_idx_to_permuted_idx = fixture.view(name + ".indices").cuda();
        deferred.expert_weights = fixture.view(name + ".weights").cuda();
        if (c.at("shared").boolean()) shared = fixture.view(name + ".shared").cuda();
        finalize = std::make_unique<TrtllmMoEFinalize>(*kernels, deferred.top_k, "test");
        x = deferred.gemm2_out;
      }
      const auto prepare_attention = [&] {
        if (!attention_plan) return;
        init_speculative_attention_metadata(attention_plan, fixture.view(name + ".qo"),
            fixture.view(name + ".kv"), fixture.view(name + ".last"),
            x.size(0), ForwardMode::TARGET_VERIFY);
        attention_plan->bind(attention_batch);
      };
      auto run = [&] {
        if (gdn) {
          conv_state.copy_(conv_initial);
          windows.fill_(42);
          return gdn->target_verify(x, key, value, gate_a, gate_b, a_log, dt_bias,
              conv_state, windows.narrow(1, 0, batch.draft_tokens), batch,
              c.at("pdl").boolean());
        }
        if (kind == "ple_varlen") {
          conv_state.copy_(conv_initial);
          return qwen_ple_varlen_convolution(*kernels, x, w, conv_state,
              ple_slots, ple_cu, ple_requests, ple_offsets, c.at("dilation").integer(),
              track_slots, track_offsets);
        }
        if (attention) {
          RadixAttention layer(24, 256, attention_args.sm_scale, 4, 0);
          return attention->forward_extend(x, {}, {}, layer, forward, false, &attention_args);
        }
        if (kind == "chunk_output" || kind == "chunk_scatter") {
          if (mapped_output.defined()) mapped_output.fill_(42);
          return chunk_gdn_output(*kernels, x, key, value, chunk_states, decay, batch,
                                  mapped_output, row_map);
        }
        if (kind == "qkv_split") {
          qkv = split_gdn_qkv(*kernels, x, c.at("heads").integer(), c.at("value_heads").integer(),
              c.at("key_dim").integer(), c.at("value_dim").integer());
          return qkv[0];
        }
        if (conv_state.defined()) {
          conv_state.copy_(conv_initial);
          if (windows.defined()) {
            windows.zero_();
            return gdn_convolution_verify(*kernels, w, conv_state, windows, x, batch, false);
          }
          auto input = x.transpose(0, 1), out = at::empty_like(input);
          gdn_convolution_extend(*kernels, w, conv_state, input, out, batch);
          return out.transpose(0, 1);
        }
        if (router) { route_output = router->forward(x, x, live); return route_output.topk_weights; }
        return tiny ? tiny->forward(x, w) : finalize->forward(deferred, shared);
      };
      auto check = [&](const at::Tensor& out, int i) {
        const auto expected = fixture.view(name + "." + std::to_string(i) + ".expected");
        if (!at::equal(out.cpu(), expected))
          throw std::runtime_error(kind + " target tensor mismatch: " + name + " iteration " + std::to_string(i));
        if (router && !at::equal(route_output.topk_ids.cpu(), fixture.view(name + "." + std::to_string(i) + ".ids")))
          throw std::runtime_error("route target index mismatch: " + name + " iteration " + std::to_string(i));
        if (conv_state.defined()) {
          const auto prefix = name + "." + std::to_string(i);
          if (!at::equal(conv_state.cpu(), fixture.view(prefix + ".state")) ||
              (windows.defined() && !at::equal(windows.cpu(), fixture.view(prefix + ".windows"))))
            throw std::runtime_error("convolution state/window mismatch: " + prefix);
        }
        if (kind == "qkv_split" &&
            (!at::equal(qkv[1].cpu(), fixture.view(name + "." + std::to_string(i) + ".k")) ||
             !at::equal(qkv[2].cpu(), fixture.view(name + "." + std::to_string(i) + ".v"))))
          throw std::runtime_error("GDN QKV split mismatch: " + name);
        ++checks;
      };
      const auto update_ple_metadata = [&](int i) {
        if (kind != "ple_varlen") return;
        const auto prefix = name + "." + std::to_string(i);
        ple_slots.copy_(fixture.view(prefix + ".slots"));
        if (track_slots.defined()) {
          track_slots.copy_(fixture.view(prefix + ".track_slots"));
          track_offsets.copy_(fixture.view(prefix + ".track_offsets"));
        }
      };
      update_ple_metadata(0);
      prepare_attention();
      auto out = run(); check(out, 0);
      prepare_attention();
      at::cuda::CUDAGraph graph;
      graph.capture_begin(); out = run(); graph.capture_end();
      for (int i = 1; i < 3; ++i) {
        x.copy_(fixture.view(name + "." + std::to_string(i) + ".x"));
        update_ple_metadata(i);
        prepare_attention();
        if (row_map.defined()) row_map.copy_(fixture.view(name + "." + std::to_string(i) + ".row_map"));
        graph.replay(); check(out, i);
      }
      if (gate) {
        const auto expected = fixture.view(name + ".2.gate_expected");
        if (!at::equal(gate->forward(x).cpu(), expected))
          throw std::runtime_error("MoEGate target eager mismatch: " + name);
        ++checks;
        at::cuda::CUDAGraph gate_graph;
        gate_graph.capture_begin(); auto result = gate->forward(x); gate_graph.capture_end();
        for (int i = 0; i < 3; ++i) {
          x.copy_(fixture.view(name + "." + std::to_string(i) + ".x"));
          gate_graph.replay();
          if (!at::equal(result.cpu(), fixture.view(name + "." + std::to_string(i) + ".gate_expected")))
            throw std::runtime_error("MoEGate target graph mismatch: " + name);
          ++checks;
        }
      }
    }
    std::cout << checks << " T backend tensor/graph comparisons, exact\n";
  } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
