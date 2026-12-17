#include "qvac_grid/entrypoints/model_defaults.h"
#include "qvac_grid/entrypoints/http_json.h"
#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <unistd.h>

using namespace qvac_grid;
namespace {
void require(bool condition, const char* message) {
  if (!condition) throw std::runtime_error(message);
}
template<class F> std::string rejects(F f) {
  try { f(); } catch (const std::exception& e) { return e.what(); }
  throw std::runtime_error("invalid defaults accepted");
}
ServerArgs parse_launch(std::vector<std::string> flags = {}) {
  std::vector<std::string> words{"server", "--model", "dummy", "--artifacts", "dummy"};
  words.insert(words.end(), flags.begin(), flags.end());
  std::vector<char*> argv;
  for (auto& w : words) argv.push_back(w.data());
  return parse_server_args(static_cast<int>(argv.size()), argv.data());
}
ServerArgs parse(std::vector<std::string> flags = {}) {
  flags.insert(flags.begin(), {"--tp-size", "2"});
  return parse_launch(std::move(flags));
}
void set(json::Value& value, const std::string& key, json::Value item) {
  auto object = value.object(); object[key] = std::move(item); value = json::Value(std::move(object));
}
void erase(json::Value& value, const std::string& key) {
  auto object = value.object(); object.erase(key); value = json::Value(std::move(object));
}
json::Value entry(std::string id, std::string architecture, int requests) {
  return json::Value(json::Value::Object{{"id", json::Value(id)}, {"architecture", json::Value(architecture)},
    {"values", json::parse("{\"--max-running-requests\":" + std::to_string(requests) + "}")},
    {"reason", json::Value(std::string("CPU synthetic catalog"))}});
}
ModelConfig model(std::string architecture, std::string type = {}, std::string method = {}) {
  ModelConfig m; m.architectures = {architecture}; m.model_type = type; m.quant_method = method;
  m.quantization_config = json::parse("{\"quant_method\":\"modelopt\",\"quant_algo\":\"NVFP4\"}");
  return m;
}
}
int main() {
  const auto root = std::filesystem::current_path() / ("model-defaults-test-" + std::to_string(getpid()));
  std::filesystem::create_directories(root);
  struct Cleanup { std::filesystem::path p; ~Cleanup() { std::filesystem::remove_all(p); } } cleanup{root};
  try {
    const auto shipped = load_model_defaults(QVAC_GRID_MODEL_DEFAULTS_DIR);
    // Shipped Qwen3.5 BF16 H100 TP1/TP2 entries default the ReplaySSM spec ring
    // on (resolution withdraws it without a linear-chain NEXTN/DFLASH verify).
    for (std::size_t tp : {1, 2}) {
      for (const std::string method : {"", "fp8"}) {
        auto s = parse(); s.tp_size = tp;
        apply_model_defaults(s, model("Qwen3_5ForConditionalGeneration", "qwen3_5", method),
            std::vector<ModelDefaultsGpu>(tp, {9, 0, "NVIDIA H100 80GB HBM3", 85000000000}), shipped);
        require(s.enable_linear_replayssm_spec == method.empty() &&
                s.applied_model_defaults.object().contains("--enable-linear-replayssm-spec") == method.empty(),
                "shipped Qwen3.5 H100 ReplaySSM default");
        // BF16 TP1/TP2 select static NEXTN 3/1/4 and Mamba/KV ratio 2.5; TP1
        // also uses fraction .90.
        if (method.empty())
          require(s.speculative_algorithm == "NEXTN" && s.speculative_num_steps == 3 &&
                      s.speculative_eagle_topk == 1 && s.speculative_num_draft_tokens == 4 &&
                      !s.speculative_adaptive &&
                      !s.applied_model_defaults.object().contains("--speculative-adaptive") &&
                      s.mamba_full_memory_ratio == 2.5 &&
                      (tp == 1 ? s.mem_fraction_static == 0.9 : s.max_total_tokens == 262144),
                  "shipped Qwen3.5 H100 NEXTN steps policy");
        else
          require(s.speculative_algorithm.empty(), "shipped Qwen3.5 H100 entries matched FP8");
      }
    }
    {
      auto s = parse({"--disable-model-defaults"});
      apply_model_defaults(s, model("Qwen3_5ForConditionalGeneration", "qwen3_5"),
          std::vector<ModelDefaultsGpu>(2, {9, 0, "NVIDIA H100 80GB HBM3", 85000000000}), shipped);
      require(s.speculative_algorithm.empty() && !s.enable_linear_replayssm_spec &&
              s.applied_model_defaults.object().empty(), "--disable-model-defaults kept the Qwen3.5 TP2 entry");
      s = parse({"--speculative-adaptive"});
      apply_model_defaults(s, model("Qwen3_5ForConditionalGeneration", "qwen3_5"),
          std::vector<ModelDefaultsGpu>(2, {9, 0, "NVIDIA H100 80GB HBM3", 85000000000}), shipped);
      require(s.speculative_adaptive && s.speculative_algorithm == "NEXTN", "explicit --speculative-adaptive lost precedence");
    }
    // Shipped RTX 5090 mixed NVFP4 entries: NEXTN 3/1/4, FP8 KV and eager
    // prefill; one request with a 180224-token context at TP1, four at TP2.
    for (std::size_t tp : {1, 2}) {
      auto m = model("Qwen3_5ForConditionalGeneration", "qwen3_5", "modelopt");
      m.quantization_config = json::parse("{\"quant_method\":\"modelopt\",\"quant_algo\":\"MIXED_PRECISION\","
          "\"config_groups\":{\"group_1\":{\"weights\":{\"num_bits\":4,\"type\":\"float\",\"group_size\":16}}}}");
      auto s = parse(); s.tp_size = tp;
      apply_model_defaults(s, m, std::vector<ModelDefaultsGpu>(tp, {12, 0, "NVIDIA GeForce RTX 5090", 34190917632}), shipped);
      require(s.kv_cache_dtype == "fp8_e4m3" && s.speculative_algorithm == "NEXTN" &&
                  s.speculative_num_steps == 3 && s.speculative_eagle_topk == 1 &&
                  s.speculative_num_draft_tokens == 4 && s.cuda_graph_backend_prefill == "disabled" &&
                  s.disable_prefill_cuda_graph &&
                  (tp == 1 ? s.mem_fraction_static == 0.915 && s.context_length == 180224 &&
                                 s.max_running_requests == 1 && s.max_mamba_cache_size == 5
                           : s.mem_fraction_static == 0.92 && s.context_length == 0 &&
                                 s.max_running_requests == 4 && s.max_mamba_cache_size == 20),
              "shipped RTX 5090 TP1/TP2 values");

      s = parse(); s.tp_size = tp;
      apply_model_defaults(s, m, std::vector<ModelDefaultsGpu>(tp, {12, 1, "NVIDIA GB10", 128000000000}), shipped);
      if (tp == 1) {
        require(s.kv_cache_dtype == "fp8_e4m3" && s.speculative_algorithm == "NEXTN" &&
                    s.speculative_num_steps == 3 && s.speculative_eagle_topk == 1 &&
                    s.speculative_num_draft_tokens == 4 && s.mem_fraction_static == 0.799 &&
                    s.max_running_requests == 4 && s.max_mamba_cache_size == 20 &&
                    s.context_length == 0 && !s.disable_prefill_cuda_graph,
                "shipped DGX Spark (GB10) TP1 values");
      } else {
        require(s.applied_model_defaults.object().empty(), "DGX Spark (GB10) TP1 entry matched TP2");
      }

      // H100 80GB TP1: four full contexts with NEXTN, FP8 KV and 20 recurrent
      // slots; the BF16 H100 entries (ReplaySSM) must not match the NVFP4 model.
      s = parse(); s.tp_size = tp;
      apply_model_defaults(s, m, std::vector<ModelDefaultsGpu>(tp, {9, 0, "NVIDIA H100 80GB HBM3", 85000000000}), shipped);
      if (tp == 1) {
        require(s.kv_cache_dtype == "fp8_e4m3" && s.speculative_algorithm == "NEXTN" &&
                    s.speculative_num_steps == 3 && s.speculative_eagle_topk == 1 &&
                    s.speculative_num_draft_tokens == 4 && s.mem_fraction_static == 0.94 &&
                    s.max_running_requests == 4 && s.max_mamba_cache_size == 20 &&
                    s.context_length == 0 && !s.enable_linear_replayssm_spec &&
                    s.mamba_full_memory_ratio != 2.5 &&
                    s.applied_model_defaults.object().size() == 8,
                "shipped H100 NVFP4 TP1 values");
      } else {
        require(s.applied_model_defaults.object().empty(), "H100 NVFP4 TP1 entry matched TP2");
      }
    }
    for (std::size_t n : {4, 8}) {
      auto glm = model("Glm5NextForConditionalGeneration", "glm5_next", "modelopt");
      std::vector<ModelDefaultsGpu> devices(n, {9, 0, "NVIDIA H100 80GB HBM3", 85000000000});
      auto args = parse_launch();
      apply_launch_layout_defaults(args, glm, devices, shipped);
      apply_model_defaults(args, glm, devices, shipped);
      // DP8 prefills 4096 tokens per worker; its 4096-token steps run without a graph.
      const std::int64_t worker_chunk = n == 8 ? 4096 : 1024;
      require(args.cuda_graph_bs_prefill == std::vector<std::int64_t>{16, 64, 256, 1024} &&
                  args.chunked_prefill_size == worker_chunk * static_cast<std::int64_t>(n),
              "shipped GLM H100 per-worker prefill chunk and graph buckets");
      require(args.tp_size == n && args.attn_dp_size == n && args.enable_dp_lm_head && args.ep_size == n &&
                  args.applied_model_defaults.at("--ep-size").at("value").integer() == static_cast<std::int64_t>(n) &&
                  args.speculative_algorithm == "DFLASH" && args.speculative_num_draft_tokens == 8 &&
                  args.speculative_draft_attention_backend == "fa3" && args.speculative_draft_kv_cache_dtype == "fp8_e4m3" &&
                  args.kv_cache_dtype == "fp8_e4m3" && args.disable_radix_cache && args.enable_linear_replayssm_spec &&
                  args.moe_runner_backend == "humming" && args.context_length == 262144 &&
                  args.max_total_tokens == (n == 4 ? 819200 : 1572864) && args.max_mamba_cache_size == (n == 4 ? 16 : 48),
              "shipped GLM H100 attention DP and DFlash2 defaults");
      args = parse_launch({"--moe-runner-backend", "marlin"});
      apply_launch_layout_defaults(args, glm, devices, shipped);
      apply_model_defaults(args, glm, devices, shipped);
      require(args.ep_size == n && args.moe_runner_backend == "marlin" &&
                  !args.applied_model_defaults.object().contains("--moe-runner-backend"),
              "explicit Marlin overrides the GLM H100 routed expert default");
      args = parse_launch({"--expert-parallel-size", "1"});
      apply_launch_layout_defaults(args, glm, devices, shipped);
      apply_model_defaults(args, glm, devices, shipped);
      require(args.attn_dp_size == n && args.ep_size == 1 && args.speculative_algorithm == "DFLASH" &&
                  !args.applied_model_defaults.object().contains("--ep-size"), "explicit EP1 overrides the GLM layout");
      args = parse_launch({"--attn-dp-size", "1", "--speculative-algorithm", "none", "--kv-cache-dtype", "bfloat16"});
      apply_launch_layout_defaults(args, glm, devices, shipped);
      apply_model_defaults(args, glm, devices, shipped);
      require(args.attn_dp_size == 1 && args.ep_size == 1 && args.kv_cache_dtype == "bfloat16" && args.speculative_algorithm == "none" &&
                  args.speculative_draft_attention_backend.empty() && !args.speculative_draft_kv_cache_dtype &&
                  args.speculative_num_draft_tokens == 0, "explicit GLM launch inherited DFlash draft parameters");
    }
    // GLM-5.3-Flash on four or eight B300: attention DP and EP over every GPU
    // with DFLASH, for the NVFP4 and the block-FP8 checkpoint.
    for (const char* quantization : {"modelopt", "fp8"}) {
      for (std::size_t n : {4, 8}) {
        const auto glm = model("Glm5NextForConditionalGeneration", "glm5_next", quantization);
        const std::vector<ModelDefaultsGpu> devices(n, {10, 3, "NVIDIA B300 SXM6 AC", 288000000000});
        const auto launch = [&](std::vector<std::string> flags = {}) {
          auto args = parse_launch(flags);
          apply_launch_layout_defaults(args, glm, devices, shipped);
          apply_model_defaults(args, glm, std::vector<ModelDefaultsGpu>(args.tp_size, devices.front()), shipped);
          return args;
        };
        const auto bare = launch();
        require(bare.tp_size == n && bare.attn_dp_size == n && bare.ep_size == n && bare.enable_dp_lm_head &&
                    bare.chunked_prefill_size == 8192 * static_cast<std::int64_t>(n) &&
                    bare.context_length == 262144 && bare.max_total_tokens == 4000000 &&
                    bare.max_running_requests == 128 && bare.max_mamba_cache_size == 257 &&
                    bare.disable_radix_cache && bare.enable_linear_replayssm_spec &&
                    bare.speculative_algorithm == "DFLASH" && bare.enable_prefill_delayer &&
                    bare.prefill_delayer_max_wait_ms == 60.0 && bare.prefill_delayer_lone_wait_ms == 2.0,
                "bare GLM-5.3-Flash launch on B300 did not default to attention DP EP DFLASH serving");
        const auto plain = launch({"--speculative-algorithm", "none", "--disable-prefill-delayer"});
        require(plain.speculative_algorithm == "none" && !plain.enable_prefill_delayer,
                "explicit GLM-5.3-Flash B300 flags lost precedence");
      }
    }
    {
      auto m = model("DeepseekV41ForCausalLM", "deepseek_v41", "fp8");
      m.quantization_config =
          json::parse(R"({"quant_method":"fp8","weight_block_size":[32,32],"expert_dtype":"fp4"})");
      m.dspark_block_size = 5;
      auto launch = [&](std::vector<std::string> flags = {}) {
        auto args = parse(flags);
        args.tp_size = 8;
        apply_model_defaults(args, m, std::vector<ModelDefaultsGpu>(
            8, {9, 0, "NVIDIA H100 80GB HBM3", 85000000000}), shipped);
        return args;
      };
      auto s = launch();
      require(s.max_running_requests == 64 && s.moe_runner_backend == "humming" &&
                  s.speculative_algorithm == "DSPARK" && s.chunked_prefill_size == 4096 &&
                  s.enable_exact_chunk_fill && s.cuda_graph_backend_prefill == "breakable" &&
                  s.disable_overlap_after_prefill,
              "shipped V4.1 H100 TP8 requests/humming/DSpark/prefill");
      // Default context 524288; explicit wins.
      require(s.context_length == 524288 &&
                  s.applied_model_defaults.at("--context-length").at("value").integer() == 524288 &&
                  launch({"--context-length", "262144"}).context_length == 262144 &&
                  !launch({"--context-length", "262144"}).applied_model_defaults.object().contains(
                      "--context-length"),
              "V4.1 H100 TP8 default context or explicit override");
      require(launch({"--moe-runner-backend", "marlin"}).moe_runner_backend == "marlin",
              "explicit Marlin overrides the V4.1 humming default");
      const auto expert_launch = [&](std::vector<std::string> flags) {
        flags.insert(flags.begin(), {"--attn-dp-size", "8", "--enable-dp-lm-head"});
        return launch(flags);
      };
      const auto ep = expert_launch({});
      const auto finalize = "--enable-tbo-fused-moe-finalize";
      require(ep.enable_tbo_fused_moe_finalize && ep.applied_model_defaults.at(finalize).at("value").boolean(),
              "qualified V4.1 DP8 DSpark layout defaults to grouped MoE finalize");
      for (const auto& flags : std::vector<std::vector<std::string>>{
               {"--disable-two-batch-overlap"}, {"--disable-tbo-fused-moe-finalize"},
               {"--chunked-prefill-size", "1024"}, {"--moe-runner-backend", "humming"}}) {
        const auto other = expert_launch(flags);
        require(!other.enable_tbo_fused_moe_finalize && !other.applied_model_defaults.object().contains(finalize),
                "incompatible or explicitly disabled grouped MoE finalize remained active");
      }
      require(!s.enable_tbo_fused_moe_finalize &&
                  expert_launch({"--disable-two-batch-overlap", finalize}).enable_tbo_fused_moe_finalize,
              "only an explicit incompatible finalize request should reach launch validation");
      require(s.enable_fused_indexer_prefill && ep.enable_fused_indexer_prefill &&
                  !expert_launch({"--disable-fused-indexer-prefill"}).enable_fused_indexer_prefill &&
                  expert_launch({"--enable-fused-indexer-prefill"}).enable_fused_indexer_prefill,
              "V4.1 fused prefill default and CLI overrides");
      auto generic = parse();
      apply_model_defaults(generic, m, {}, shipped);
      require(generic.enable_fused_indexer_prefill && generic.applied_model_defaults.object().size() == 1,
              "V4.1 architecture default outside the tuned H100 profile");
      require(ep.ep_size == 8 && ep.moe_runner_backend == "humming_adaptive" &&
                  ep.max_total_tokens == 11249920 && ep.mem_fraction_static == 0.95 && ep.enable_two_batch_overlap &&
                  ep.context_length == 1048576 && ep.max_running_requests == 90,
              "shipped V4.1 DP8 expert layout, context, requests and pool");
      // The layout's context and request limits are defaults: explicit flags win.
      {
        const auto small = expert_launch({"--context-length", "524288", "--max-running-requests", "64"});
        require(small.context_length == 524288 && small.max_running_requests == 64 &&
                    small.max_total_tokens == 11249920 &&
                    !small.applied_model_defaults.object().contains("--context-length") &&
                    !small.applied_model_defaults.object().contains("--max-running-requests"),
                "explicit context or request limit lost to the V4.1 DP8 layout");
      }
      // The DP8 DSpark layout prefills 8192 per rank; overlap stays qualified
      // at 4096 and 8192 per rank only.
      require(ep.chunked_prefill_size == 8192 * 8 &&
                  ep.applied_model_defaults.at("--chunked-prefill-size").at("value").integer() == 8192 * 8,
              "V4.1 DP8 DSpark layout chunk is not 8192 per rank");
      require(!expert_launch({"--disable-two-batch-overlap"}).enable_two_batch_overlap &&
                  !expert_launch({"--chunked-prefill-size", "1024"}).enable_two_batch_overlap &&
                  !expert_launch({"--chunked-prefill-size", "16384"}).enable_two_batch_overlap &&
                  !expert_launch({"--chunked-prefill-size", "131072"}).enable_two_batch_overlap &&
                  expert_launch({"--chunked-prefill-size", "32768"}).enable_two_batch_overlap &&
                  expert_launch({"--chunked-prefill-size", "32768"}).enable_tbo_fused_moe_finalize &&
                  expert_launch({"--chunked-prefill-size", "65536"}).enable_two_batch_overlap &&
                  !expert_launch({"--ep", "1"}).enable_two_batch_overlap &&
                  !s.enable_two_batch_overlap,
              "two-batch default must match the measured layout and respect explicit flags");
      require(expert_launch({"--chunked-prefill-size", "32768"}).chunked_prefill_size == 32768 &&
                  expert_launch({"--ep", "1"}).chunked_prefill_size == 4096 * 8 &&
                  expert_launch({"--speculative-algorithm", "none"}).chunked_prefill_size == 4096 * 8,
              "launches outside the DP8 DSpark layout keep the entry's per-rank chunk");
      require(expert_launch({"--ep", "1"}).moe_runner_backend == "humming" &&
                  expert_launch({"--moe-runner-backend", "marlin"}).ep_size == 1 &&
                  expert_launch({"--speculative-algorithm", "none"}).ep_size == 1 &&
                  expert_launch({"--max-total-tokens", "32768"}).max_total_tokens == 32768 &&
                  launch({"--attn-dp-size", "8"}).ep_size == 1,
              "DP8 expert layout must respect launch settings");
      // The prefill chunk is per attention-DP rank: DP launches without the
      // expert layout get 4096 times the DP size (the DP split then gives each
      // rank 4096); explicit wins.
      for (const auto dp : {2, 4, 8}) {
        const auto d = launch({"--attn-dp-size", std::to_string(dp)});
        require(d.chunked_prefill_size == 4096 * dp &&
                    d.applied_model_defaults.at("--chunked-prefill-size").at("value").integer() == 4096 * dp,
                "V4.1 attention-DP chunk is not 4096 per rank");
      }
      require(launch({"--attn-dp-size", "8", "--chunked-prefill-size", "2048"}).chunked_prefill_size == 2048,
              "explicit chunk lost precedence over the per-rank default");
      require(s.speculative_adaptive && s.speculative_adaptive_policy == "cost" &&
                  s.cuda_graph_batch_sizes == "1,2,4,8,16,24,32,40,48,56,64",
              "shipped DSpark adaptive graph defaults");
      std::ifstream config(s.speculative_adaptive_config);
      const auto policy = json::parse(std::string(std::istreambuf_iterator<char>(config), {}));
      require(http_json::serialize_json(policy) ==
                  R"({"1":{"candidate_steps":[5]},"16":{"candidate_steps":[2,3,5]},"32":{"candidate_steps":[2,3]}})",
              "shipped DSpark adaptive widths");
      for (const auto& flags : std::vector<std::vector<std::string>>{
               {"--speculative-algorithm", "none"}, {"--speculative-num-draft-tokens", "6"},
               {"--attn-dp-size", "8"}, {"--disable-cuda-graph"}, {"--disable-cuda-graph-padding"},
               {"--disable-decode-cuda-graph"}, {"--max-running-requests", "128"},
               {"--cuda-graph-max-bs-decode", "32"}, {"--cuda-graph-bs-decode", "1", "8"},
               {"--speculative-adaptive-policy", "acceptance"}}) {
        const auto other = launch(flags);
        require(!other.speculative_adaptive && other.speculative_adaptive_config.empty() &&
                    !other.applied_model_defaults.object().contains("--cuda-graph-bs-decode"),
                "incompatible launch inherited the adaptive catalog policy");
      }
      s = launch({"--cuda-graph-bs-decode", "1", "64", "--speculative-adaptive-config", "user.json"});
      require(s.speculative_adaptive && s.cuda_graph_batch_sizes == "1,64" &&
                  s.speculative_adaptive_config == "user.json", "explicit adaptive config or graphs lost");
      m.dspark_block_size = 3;
      require(!launch().speculative_adaptive, "adaptive default matched another checkpoint block size");
    }
    {
      // Launch-layout defaults: with eight matching H100 80GB GPUs visible, a
      // launch without layout flags is the --tp-size 8 --attn-dp-size 8
      // --enable-dp-lm-head launch. Each explicit layout flag wins and the
      // others still default.
      auto m = model("DeepseekV41ForCausalLM", "deepseek_v41", "fp8");
      m.quantization_config =
          json::parse(R"({"quant_method":"fp8","weight_block_size":[32,32],"expert_dtype":"fp4"})");
      m.dspark_block_size = 5;
      const ModelDefaultsGpu h100{9, 0, "NVIDIA H100 80GB HBM3", 85000000000};
      const auto bare_on = [&](std::vector<ModelDefaultsGpu> visible, std::vector<std::string> flags) {
        std::vector<std::string> words{"server", "--model", "dummy", "--artifacts", "dummy"};
        words.insert(words.end(), flags.begin(), flags.end());
        std::vector<char*> argv;
        for (auto& w : words) argv.push_back(w.data());
        auto args = parse_server_args(static_cast<int>(argv.size()), argv.data());
        apply_launch_layout_defaults(args, m, visible, shipped);
        apply_model_defaults(args, m, std::vector<ModelDefaultsGpu>(args.tp_size, h100), shipped);
        return args;
      };
      const auto bare = [&](std::vector<std::string> flags = {}) {
        return bare_on(std::vector<ModelDefaultsGpu>(8, h100), std::move(flags));
      };
      const auto layout_flags = {"--tp-size", "--attn-dp-size", "--enable-dp-lm-head"};
      const auto applied_layout = [&](const ServerArgs& a) {
        std::string flags;
        for (const auto* flag : layout_flags)
          if (a.applied_model_defaults.object().contains(flag)) flags += std::string(flags.empty() ? "" : " ") + flag;
        return flags;
      };
      const auto layout = [](const ServerArgs& a) {
        return std::to_string(a.tp_size) + '/' + std::to_string(a.attn_dp_size) + '/' +
               (a.enable_dp_lm_head ? "lm" : "-");
      };
      const auto d = bare();
      require(layout(d) == "8/8/lm" && applied_layout(d) == "--tp-size --attn-dp-size --enable-dp-lm-head",
              "bare V4.1 H100 launch did not default to TP8, attention DP8 and the DP LM head");
      require(d.applied_model_defaults.at("--tp-size").at("entry").string() == "deepseek-v41-flash-h100-80gb-tp8" &&
                  d.applied_model_defaults.at("--attn-dp-size").at("file").string() == "deepseek_v41.json" &&
                  d.applied_model_defaults.at("--enable-dp-lm-head").at("value").boolean(),
              "launch-layout provenance");
      require(serialize_server_args(deserialize_server_args(serialize_server_args(d))) == serialize_server_args(d),
              "wire lost launch-layout provenance");
      // The layout holds a prefill back until its shards can join, bounded
      // by wall clock; the disable spelling is the explicit form.
      require(d.enable_prefill_delayer && d.prefill_delayer_max_wait_ms == 10.0 &&
                  d.prefill_delayer_max_delay_passes == 30 &&
                  d.applied_model_defaults.object().contains("--enable-prefill-delayer"),
              "V4.1 H100 launch did not enable the prefill delayer");
      {
        const auto off = bare({"--disable-prefill-delayer"});
        require(!off.enable_prefill_delayer &&
                    !off.applied_model_defaults.object().contains("--enable-prefill-delayer") &&
                    off.max_running_requests == d.max_running_requests,
                "--disable-prefill-delayer did not override the model default");
      }
      // Apart from provenance, the bare launch resolves exactly as the explicit one.
      const auto resolved = [&](ServerArgs a) {
        a.explicit_server_options.clear(); a.launch_command.clear();
        auto applied = a.applied_model_defaults.object();
        for (const auto* flag : layout_flags) applied.erase(flag);
        a.applied_model_defaults = json::Value(std::move(applied));
        return serialize_server_args(a);
      };
      const auto explicit_layout = bare({"--tp-size", "8", "--attn-dp-size", "8", "--enable-dp-lm-head"});
      require(applied_layout(explicit_layout).empty() && resolved(d) == resolved(explicit_layout),
              "bare launch differs from the explicit DP8 DSpark launch");
      require(d.ep_size == 8 && d.moe_runner_backend == "humming_adaptive" && d.chunked_prefill_size == 8192 * 8 &&
                  d.max_total_tokens == 11249920 && d.enable_two_batch_overlap && d.enable_tbo_fused_moe_finalize &&
                  d.context_length == 1048576 && d.max_running_requests == 90 && d.speculative_algorithm == "DSPARK",
              "bare launch missed the DP8 DSpark layout values");
      // --attn-dp-size 1: plain TP8 with the entry's TP8 values; no DP LM head.
      const auto tp8 = bare({"--attn-dp-size", "1"});
      require(layout(tp8) == "8/1/-" && applied_layout(tp8) == "--tp-size" && tp8.ep_size == 1 &&
                  tp8.speculative_adaptive && tp8.max_total_tokens == 10617088 && tp8.chunked_prefill_size == 4096 &&
                  tp8.context_length == 524288 && tp8.max_running_requests == 64 && !tp8.enable_two_batch_overlap,
              "--attn-dp-size 1 is not plain TP8");
      const auto dp4 = bare({"--attn-dp-size", "4"});
      require(layout(dp4) == "8/4/lm" && applied_layout(dp4) == "--tp-size --enable-dp-lm-head" &&
                  dp4.chunked_prefill_size == 4096 * 4,
              "explicit --attn-dp-size 4 lost precedence");
      for (const auto& flags : std::vector<std::vector<std::string>>{
               {"--tp-size", "8"}, {"--tp", "8"}, {"--tensor-parallel-size=8"}}) {
        const auto t = bare(flags);
        require(layout(t) == "8/8/lm" && applied_layout(t) == "--attn-dp-size --enable-dp-lm-head",
                "explicit TP 8 (any alias) did not keep the other layout defaults");
      }
      const auto lm = bare({"--enable-dp-lm-head"});
      require(layout(lm) == "8/8/lm" && applied_layout(lm) == "--tp-size --attn-dp-size",
              "explicit --enable-dp-lm-head recorded as a default");
      const auto alias = bare({"--attention-data-parallel-size", "2"});
      require(layout(alias) == "8/2/lm" && applied_layout(alias) == "--tp-size --enable-dp-lm-head",
              "attention-DP alias lost precedence");
      // Another TP size leaves the entry's attention-DP values out; --dp-size
      // (replicas or the deprecated attention-DP spelling) is a DP choice.
      const auto tp4 = bare({"--tp-size", "4"});
      require(layout(tp4) == "4/1/-" && applied_layout(tp4).empty(), "TP4 launch got the TP8 layout's DP values");
      for (const auto& flags : std::vector<std::vector<std::string>>{
               {"--dp-size", "2"}, {"--dp", "8", "--enable-dp-attention"}}) {
        const auto r = bare(flags);
        require(r.tp_size == 8 && r.attn_dp_size == 1 && !r.enable_dp_lm_head && applied_layout(r) == "--tp-size",
                "explicit --dp-size received the attention-DP default");
      }
      // Fewer than eight matching GPUs, another GPU, another checkpoint or
      // --disable-model-defaults: no layout defaults (TP 1, as before).
      auto other = std::vector<ModelDefaultsGpu>(8, h100);
      other[5].device_name = "NVIDIA H100 PCIe";
      for (const auto& visible : {std::vector<ModelDefaultsGpu>(4, h100), std::vector<ModelDefaultsGpu>(7, h100),
                                  other, std::vector<ModelDefaultsGpu>{}}) {
        const auto r = bare_on(visible, {});
        require(layout(r) == "1/1/-" && applied_layout(r).empty(), "layout defaults without eight matching GPUs");
      }
      require(layout(bare_on(std::vector<ModelDefaultsGpu>(16, h100), {})) == "8/8/lm",
              "more than eight matching GPUs lost the layout defaults");
      const auto disabled = bare({"--disable-model-defaults"});
      require(layout(disabled) == "1/1/-" && disabled.applied_model_defaults.object().empty(),
              "--disable-model-defaults applied launch-layout defaults");
      m.quantization_config = json::parse(
          R"({"quant_method":"fp8","weight_block_size":[32,32],"expert_dtype":"fp4","moe_quant_algo":"NVFP4","group_size":16})");
      const auto nvfp4 = bare();
      require(layout(nvfp4) == layout(d) && nvfp4.ep_size == d.ep_size &&
                  nvfp4.moe_runner_backend == "humming_adaptive" && nvfp4.enable_tbo_fused_moe_finalize && nvfp4.speculative_algorithm == d.speculative_algorithm &&
                  nvfp4.chunked_prefill_size == d.chunked_prefill_size,
              "bare NVFP4 launch missed the adaptive DP8 DSpark layout");
      // The NVFP4 checkpoint serves the same context from its own, smaller pool and request limit.
      require(nvfp4.context_length == 1048576 && nvfp4.max_running_requests == 80 &&
                  nvfp4.max_total_tokens == 9999872,
              "bare NVFP4 launch missed its context, request limit or pool");
      {
        const auto plain = bare({"--attn-dp-size", "1"});
        require(plain.context_length == 524288 && plain.max_running_requests == 64,
                "plain TP8 NVFP4 launch took the DP8 layout's context or request limit");
      }
      const auto marlin = bare({"--moe-runner-backend", "marlin"});
      require(marlin.moe_runner_backend == "marlin" && marlin.ep_size == 8 &&
                  marlin.chunked_prefill_size == nvfp4.chunked_prefill_size &&
                  marlin.enable_two_batch_overlap && !marlin.enable_tbo_fused_moe_finalize,
              "explicit NVFP4 Marlin lost its DP8 expert layout");
      m.quantization_config = json::parse(R"({"quant_method":"fp8","weight_block_size":[128,128]})");
      require(layout(bare()) == "1/1/-", "launch layout matched another checkpoint quantization");
    }
    {
      // V4.1 on B300: a bare launch on four visible GPUs is TP4 text-only
      // DSpark serving, on eight TP8 with attention DP8; other counts get no layout.
      auto m = model("DeepseekV41ForCausalLM", "deepseek_v41", "fp8");
      m.quantization_config =
          json::parse(R"({"quant_method":"fp8","weight_block_size":[32,32],"expert_dtype":"fp4"})");
      m.dspark_block_size = 5;
      const ModelDefaultsGpu b300{10, 3, "NVIDIA B300 SXM6 AC", 288000000000};
      const auto bare_b300 = [&](std::size_t visible, std::vector<std::string> flags = {}) {
        std::vector<std::string> words{"server", "--model", "dummy", "--artifacts", "dummy"};
        words.insert(words.end(), flags.begin(), flags.end());
        std::vector<char*> argv;
        for (auto& w : words) argv.push_back(w.data());
        auto args = parse_server_args(static_cast<int>(argv.size()), argv.data());
        apply_launch_layout_defaults(args, m, std::vector<ModelDefaultsGpu>(visible, b300), shipped);
        apply_model_defaults(args, m, std::vector<ModelDefaultsGpu>(args.tp_size, b300), shipped);
        return args;
      };
      const auto tp4_values = [](const ServerArgs& s) {
        return s.tp_size == 4 && s.attn_dp_size == 1 && !s.language_model_only && s.context_length == 524288 &&
               s.max_running_requests == 128 && s.mem_fraction_static == 0.9 && s.chunked_prefill_size == 8192 &&
               s.cuda_graph_backend_prefill == "breakable" && s.speculative_algorithm == "DSPARK" &&
               !s.enable_fused_indexer_prefill &&
               s.applied_model_defaults.at("--speculative-algorithm").at("entry").string() ==
                   "deepseek-v41-flash-b300-tp4";
      };
      const auto tp4 = bare_b300(4);
      require(tp4_values(tp4) &&
                  tp4.applied_model_defaults.at("--tp-size").at("entry").string() == "deepseek-v41-flash-b300-tp4",
              "bare V4.1 B300 launch on four GPUs did not default to TP4 DSpark serving");
      const auto tp8_values = [](const ServerArgs& s) {
        return s.tp_size == 8 && !s.language_model_only && s.context_length == 524288 &&
               s.max_running_requests == 256 && s.mem_fraction_static == 0.72 &&
               s.speculative_algorithm == "DSPARK" && !s.enable_fused_indexer_prefill &&
               s.applied_model_defaults.at("--speculative-algorithm").at("entry").string() ==
                   "deepseek-v41-flash-b300-tp8";
      };
      const auto tp8 = bare_b300(8);
      require(tp8_values(tp8) && tp8.attn_dp_size == 8 && tp8.enable_dp_lm_head && tp8.ep_size == 8 &&
                  tp8.chunked_prefill_size == 8192 * 8 && tp8.enable_prefill_delayer &&
                  tp8.prefill_delayer_max_wait_ms == 60.0 && tp8.prefill_delayer_lone_wait_ms == 2.0 &&
                  tp8.applied_model_defaults.at("--tp-size").at("entry").string() == "deepseek-v41-flash-b300-tp8" &&
                  tp8.applied_model_defaults.at("--attn-dp-size").at("entry").string() == "deepseek-v41-flash-b300-tp8" &&
                  tp8.applied_model_defaults.at("--ep-size").at("entry").string() == "deepseek-v41-flash-b300-tp8",
              "bare V4.1 launch on eight B300 did not default to attention DP8 EP8 DSpark serving");
      require(bare_b300(5).tp_size == 1 && bare_b300(16).tp_size == 1,
              "B300 layout default without its exact device count");
      // --attn-dp-size 1 keeps plain TP8 with its breakable prefill graphs.
      const auto plain_tp8 = bare_b300(8, {"--attn-dp-size", "1"});
      require(tp8_values(plain_tp8) && plain_tp8.attn_dp_size == 1 && !plain_tp8.enable_dp_lm_head &&
                  plain_tp8.ep_size == 1 &&
                  plain_tp8.chunked_prefill_size == 8192 && plain_tp8.cuda_graph_backend_prefill == "breakable",
              "explicit --attn-dp-size 1 on eight B300 did not give plain TP8");
      // The same layout passed explicitly.
      const auto dp8 = bare_b300(8, {"--attn-dp-size", "8", "--enable-dp-lm-head"});
      require(tp8_values(dp8) && dp8.attn_dp_size == 8 && dp8.enable_dp_lm_head &&
                  dp8.chunked_prefill_size == 8192 * 8,
              "explicit attention DP8 on eight B300 lost the TP8 entry or its per-shard chunk");
      // An explicit --tp-size 4 on eight GPUs takes the TP4 entry.
      require(tp4_values(bare_b300(8, {"--tp-size", "4"})), "explicit --tp-size 4 on eight B300 lost the TP4 entry");
      const auto explicit_tp = bare_b300(4, {"--tp-size", "4", "--context-length", "16384"});
      require(explicit_tp.tp_size == 4 && explicit_tp.context_length == 16384 &&
                  !explicit_tp.applied_model_defaults.object().contains("--tp-size"),
              "explicit B300 flags lost precedence");
      require(bare_b300(2).tp_size == 1, "B300 layout default with fewer than four GPUs");
      // Without DSpark the catalog's other values still apply.
      const auto plain_tp4 = bare_b300(4, {"--speculative-algorithm", "none"});
      require(plain_tp4.tp_size == 4 && plain_tp4.context_length == 524288 &&
                  plain_tp4.speculative_algorithm != "DSPARK",
              "--speculative-algorithm none lost the B300 TP4 values");
    }
    {
      // GLM-5.3 on eight B300: a bare launch of the block-FP8 or the NVFP4
      // checkpoint is attention DP8 EP8 with NEXTN; any other launch only
      // turns the prefill graphs off, which the model does not have.
      const ModelDefaultsGpu b300{10, 3, "NVIDIA B300 SXM6 AC", 288000000000};
      for (const char* quantization : {R"({"quant_method":"fp8","weight_block_size":[128,128]})",
                                       R"({"quant_method":"modelopt","quant_algo":"MIXED_PRECISION"})"}) {
        auto m = model("GlmMoeDsaForCausalLM", "glm_moe_dsa", "fp8");
        m.quantization_config = json::parse(quantization);
        const auto launch = [&](std::size_t visible, std::vector<std::string> flags = {}) {
          std::vector<std::string> words{"server", "--model", "dummy", "--artifacts", "dummy"};
          words.insert(words.end(), flags.begin(), flags.end());
          std::vector<char*> argv;
          for (auto& w : words) argv.push_back(w.data());
          auto args = parse_server_args(static_cast<int>(argv.size()), argv.data());
          apply_launch_layout_defaults(args, m, std::vector<ModelDefaultsGpu>(visible, b300), shipped);
          apply_model_defaults(args, m, std::vector<ModelDefaultsGpu>(args.tp_size, b300), shipped);
          return args;
        };
        const auto bare = launch(8);
        require(bare.tp_size == 8 && bare.attn_dp_size == 8 && bare.ep_size == 8 && bare.enable_dp_lm_head &&
                    bare.chunked_prefill_size == 8192 * 8 && bare.context_length == 524288 &&
                    bare.max_running_requests == 256 && bare.mem_fraction_static == 0.71 &&
                    bare.speculative_algorithm == "NEXTN" && bare.speculative_num_steps == 6 &&
                    bare.speculative_num_draft_tokens == 7 && bare.enable_prefill_delayer &&
                    bare.disable_prefill_cuda_graph,
                "bare GLM-5.3 launch on eight B300 did not default to attention DP8 EP8 NEXTN serving");
        const auto tp4 = launch(4, {"--tp-size", "4"});
        require(tp4.tp_size == 4 && tp4.attn_dp_size == 1 && tp4.disable_prefill_cuda_graph &&
                    tp4.speculative_algorithm.empty() && tp4.applied_model_defaults.object().size() == 1,
                "GLM-5.3 TP4 launch did not only turn prefill CUDA graphs off");
      }
    }
    // DeepSeek V4 Flash H100 TP4: DSpark, 64 requests, fraction .82, Marlin
    // MXFP4 MoE (measured faster than FlashInfer MXFP4 on H100); other TP
    // sizes keep the default resolution; explicit flags win.
    for (std::size_t tp : {4, 8}) {
      auto m = model("DeepseekV4ForCausalLM", "deepseek_v4", "fp8");
      m.quantization_config = json::parse(R"({"quant_method":"fp8","weight_block_size":[128,128]})");
      auto s = parse(); s.tp_size = tp;
      apply_model_defaults(s, m, std::vector<ModelDefaultsGpu>(tp, {9, 0, "NVIDIA H100 80GB HBM3", 85000000000}),
                           shipped);
      require(tp == 4 ? s.speculative_algorithm == "DSPARK" && s.max_running_requests == 64 &&
                            s.mem_fraction_static == 0.82 && s.moe_runner_backend == "marlin" &&
                            s.enable_exact_chunk_fill && s.disable_overlap_after_prefill &&
                            s.cuda_graph_backend_prefill == "breakable" &&
                            s.cuda_graph_max_bs_prefill == 2048
                      : s.speculative_algorithm.empty() && s.applied_model_defaults.object().empty(),
              "shipped V4 H100 TP4 DSpark/Marlin/prefill graphs");
      s = parse({"--speculative-algorithm", "none", "--max-running-requests", "8", "--moe-runner-backend",
                 "flashinfer_mxfp4", "--cuda-graph-backend-prefill", "disabled"});
      s.tp_size = tp;
      apply_model_defaults(s, m, std::vector<ModelDefaultsGpu>(tp, {9, 0, "NVIDIA H100 80GB HBM3", 85000000000}),
                           shipped);
      require(s.speculative_algorithm == "none" && s.max_running_requests == 8 &&
                  s.moe_runner_backend == "flashinfer_mxfp4" &&
                  s.cuda_graph_backend_prefill == "disabled",
              "explicit V4 flags lost precedence");
    }
    // Qwen4Exp FP8 H100 TP2 serves the native QSA context limit 131072 at
    // fraction .88 and Mamba/KV ratio 2.0; the checkpoint's 262144 is
    // rejected natively and the automatic fraction leaves no KV memory.
    {
      auto m = model("Qwen4ExpForConditionalGeneration", "qwen4_exp", "fp8");
      m.quantization_config = json::parse(
          R"({"quant_method":"fp8","activation_scheme":"dynamic","weight_block_size":[128,128],"modules_to_not_convert":["lm_head"]})");
      auto s = parse();
      apply_model_defaults(s, m, std::vector<ModelDefaultsGpu>(2, {9, 0, "NVIDIA H100 80GB HBM3", 85000000000}),
                           shipped);
      require(s.context_length == 131072 && s.mem_fraction_static == 0.88 &&
                  s.mamba_full_memory_ratio == 2.0 && s.speculative_algorithm.empty() &&
                  s.enable_fused_hc_up_mix && s.enable_fused_hc_combine_gate &&
                  s.applied_model_defaults.object().size() == 5,
              "shipped Qwen4Exp H100 TP2 context");
      // The FP8 checkpoint keeps the default expert runners and QSA decode.
      require(s.moe_runner_backend == parse().moe_runner_backend &&
                  s.speculative_moe_runner_backend == parse().speculative_moe_runner_backend &&
                  !s.enable_split_k_qsa_decode,
              "Qwen4Exp FP8 entry changed its expert runners or QSA decode");
      s = parse({"--context-length", "32768"});
      apply_model_defaults(s, m, std::vector<ModelDefaultsGpu>(2, {9, 0, "NVIDIA H100 80GB HBM3", 85000000000}),
                           shipped);
      require(s.context_length == 32768, "explicit Qwen4Exp context lost precedence");
      require(s.applied_model_defaults.at("--mem-fraction-static").at("entry").string() ==
                  "qwen38-flash-next-fp8-h100-80gb-tp2",
              "the Qwen4Exp FP8 checkpoint matched another entry");
    }
    // The ModelOpt mixed NVFP4 export (NVFP4 routed experts) has its own H100
    // TP2 entry; the FP8 entry does not match it, nor it the FP8 checkpoint.
    // It selects Humming for the routed experts, the Triton MoE for the
    // block-FP8 MTP draft experts and split-K QSA decode.
    {
      auto m = model("Qwen4ExpForConditionalGeneration", "qwen4_exp", "modelopt");
      m.quantization_config = json::parse(
          R"({"quant_method":"modelopt","quant_algo":"MIXED_PRECISION","quantized_layers":{"model.language_model.layers.0.mlp.experts":{"quant_algo":"NVFP4","group_size":16},"mtp.layers.0.mlp.experts":{"quant_algo":"FP8_PB_WO","group_size":128}}})");
      const std::vector<ModelDefaultsGpu> h100(2, {9, 0, "NVIDIA H100 80GB HBM3", 85000000000});
      auto s = parse();
      apply_model_defaults(s, m, h100, shipped);
      require(s.context_length == 131072 && s.mem_fraction_static == 0.82 &&
                  s.mamba_full_memory_ratio == 2.0 && s.enable_fused_hc_up_mix &&
                  s.enable_fused_hc_combine_gate && s.moe_runner_backend == "humming" &&
                  s.speculative_moe_runner_backend == "triton" && s.enable_split_k_qsa_decode &&
                  s.applied_model_defaults.object().size() == 8 &&
                  s.applied_model_defaults.at("--context-length").at("entry").string() ==
                      "qwen38-flash-next-nvfp4-h100-80gb-tp2",
              "shipped Qwen4Exp NVFP4 H100 TP2 entry");
      // Each flag overrides its own value only: Marlin experts keep the
      // Triton draft runner and split-K, and the reverse.
      s = parse({"--moe-runner-backend", "marlin"});
      apply_model_defaults(s, m, h100, shipped);
      require(s.moe_runner_backend == "marlin" && s.speculative_moe_runner_backend == "triton" &&
                  s.enable_split_k_qsa_decode && !s.applied_model_defaults.object().contains("--moe-runner-backend"),
              "explicit --moe-runner-backend lost precedence");
      s = parse({"--speculative-moe-runner-backend", "auto"});
      apply_model_defaults(s, m, h100, shipped);
      require(s.speculative_moe_runner_backend == "auto" && s.moe_runner_backend == "humming",
              "explicit --speculative-moe-runner-backend lost precedence");
      s = parse({"--disable-split-k-qsa-decode"});
      apply_model_defaults(s, m, h100, shipped);
      require(!s.enable_split_k_qsa_decode && s.moe_runner_backend == "humming" &&
                  !s.applied_model_defaults.object().contains("--enable-split-k-qsa-decode"),
              "explicit --disable-split-k-qsa-decode lost precedence");
      s = parse({"--mem-fraction-static", "0.75"});
      apply_model_defaults(s, m, std::vector<ModelDefaultsGpu>(2, {9, 0, "NVIDIA H100 80GB HBM3", 85000000000}),
                           shipped);
      require(s.mem_fraction_static == 0.75, "explicit Qwen4Exp NVFP4 fraction lost precedence");
      s = parse({"--disable-fused-hc-up-mix"});
      apply_model_defaults(s, m, std::vector<ModelDefaultsGpu>(2, {9, 0, "NVIDIA H100 80GB HBM3", 85000000000}),
                           shipped);
      require(!s.enable_fused_hc_up_mix, "explicit --disable-fused-hc-up-mix lost precedence");
      s = parse({"--disable-fused-hc-combine-gate"});
      apply_model_defaults(s, m, std::vector<ModelDefaultsGpu>(2, {9, 0, "NVIDIA H100 80GB HBM3", 85000000000}),
                           shipped);
      require(!s.enable_fused_hc_combine_gate && s.enable_fused_hc_up_mix,
              "explicit --disable-fused-hc-combine-gate lost precedence");
    }
    auto load = [&](json::Value::Array entries) {
      std::ofstream(root / "fixture.json") << http_json::serialize_json(json::Value(json::Value::Object{
        {"schema_version", json::parse("1")}, {"entries", json::Value(std::move(entries))}}));
      return load_model_defaults(root);
    };
    const auto h100 = json::parse(R"({"compute_capability":[9,0],"device_name":"NVIDIA H100 80GB HBM3","memory_min_bytes":79000000000,"memory_max_bytes":87000000000})");
    std::vector<ModelDefaultsGpu> devices(2, {9, 0, "NVIDIA H100 80GB HBM3", 80000000000});
    auto base = entry("generic", "Qwen3_5ForConditionalGeneration", 4);
    auto tuned = entry("h100", "Qwen3_5ForConditionalGeneration", 16);
    set(tuned, "gpu", h100); set(tuned, "tp_size", json::parse("[1,2]"));
    set(tuned, "model_type", json::Value(std::string("qwen3_5")));
    set(tuned, "quantization", json::Value(std::string("none")));
    set(tuned, "values", json::parse(R"({"--context-length":8192,"--max-running-requests":16,"--chunked-prefill-size":1024,"--moe-runner-backend":"marlin","--engram-config":{"placement":"cpu"},"--cuda-graph-bs-decode":[1,2,4,8],"--disable-radix-cache":true,"--max-mamba-cache-size":48,"--speculative-algorithm":"NEXTN","--schedule-policy":"lpm","--reasoning-parser":"qwen3","--schedule-conservativeness":0.8})"));
    auto gb10 = entry("gb10", "Qwen4ExpForCausalLM", 8);
    set(gb10, "gpu", json::parse(R"({"compute_capability":[12,1],"device_name":"NVIDIA GB10","memory_min_bytes":100000000000})"));
    set(gb10, "quantization", json::parse(R"({"quant_method":"modelopt","quant_algo":"NVFP4"})"));
    auto ds = entry("v41-any", "DeepseekV41ForCausalLM", 12); // Any TP and GPU.
    auto entries = load({base, tuned, gb10, ds});
    auto q = model("Qwen3_5ForConditionalGeneration", "qwen3_5");
    auto a = parse(); const auto original = serialize_server_args(a);
    apply_model_defaults(a, model("OtherArchitecture"), devices, entries);
    require(serialize_server_args(a) == original, "unmatched architecture changed args");
    for (int mismatch = 0; mismatch < 7; ++mismatch) {
      a = parse(); auto ds = devices; auto m = q;
      if (mismatch == 0) ds[1].compute_minor = 1;
      if (mismatch == 1) ds[1].device_name = "Other GPU";
      if (mismatch == 2) ds[1].memory_bytes = 78999999999;
      if (mismatch == 3) ds[1].memory_bytes = 87000000001;
      if (mismatch == 4) { a.tp_size = 3; ds.push_back(ds[0]); }
      if (mismatch == 5) m.quant_method = "fp8";
      if (mismatch == 6) m.model_type = "different";
      apply_model_defaults(a, m, ds, entries);
      require(a.max_running_requests == 4, "selector mismatch did not select generic profile");
    }
    a = parse(); devices[1].memory_bytes = 87000000000;
    apply_model_defaults(a, q, devices, entries);
    require(a.context_length == 8192 && a.context_length_explicit && a.max_running_requests == 16 &&
            a.max_running_requests_explicit && a.chunked_prefill_size == 1024 && a.moe_runner_backend == "marlin" &&
            a.engram_config.at("placement").string() == "cpu" && a.max_mamba_cache_size == 48 &&
            a.schedule_policy == "lpm" && a.reasoning_parser == "qwen3" && a.schedule_conservativeness == 0.8,
            "generic parser did not apply all tuning fields");
    require(a.explicit_server_options == parse().explicit_server_options && a.launch_command == parse().launch_command,
            "defaults changed CLI provenance");
    require(a.applied_model_defaults.at("--context-length").at("entry").string() == "h100", "missing provenance");
    require(serialize_server_args(deserialize_server_args(serialize_server_args(a))) == serialize_server_args(a), "wire lost defaults");
    // Reversed file order has no effect; only the most specific entry applies.
    auto reverse = load({ds, gb10, tuned, base}); auto b = parse(); apply_model_defaults(b, q, devices, reverse);
    require(serialize_server_args(a) == serialize_server_args(b), "file order changed selected entry");
    a = parse({"--context-length=4096", "--max-running-requests", "3", "--chunked-prefill-size", "0",
               "--moe-runner-backend", "auto", "--engram-config", "{\"placement\":\"gpu\"}",
               "--cache-policy", "radix", "--cuda-graph-batch-sizes", "1,3", "--max-mamba-cache-size", "24",
               "--speculative-algorithm", "none", "--schedule-policy", "fcfs", "--reasoning-parser", "none",
               "--schedule-conservativeness", "1"});
    const auto explicit_before = serialize_server_args(a); apply_model_defaults(a, q, devices, entries);
    require(serialize_server_args(a) == explicit_before, "explicit flag/alias lost precedence");
    a = parse({"--disable-model-defaults"}); const auto disabled = serialize_server_args(a);
    require(a.prefill_decode_interval == parse().prefill_decode_interval, "disable changed unrelated global cadence");
    apply_model_defaults(a, q, devices, entries); require(serialize_server_args(a) == disabled, "disable changed args");
    a = parse(); a.tp_size = 7; apply_model_defaults(a, model("DeepseekV41ForCausalLM"), {}, entries);
    require(a.max_running_requests == 12, "any TP/GPU selector failed");
    a = parse(); apply_model_defaults(a, model("Qwen4ExpForCausalLM", "qwen4_exp", "modelopt"),
        std::vector<ModelDefaultsGpu>(2, {12, 1, "NVIDIA GB10", 120000000000}), entries);
    require(a.max_running_requests == 8, "SM121 unified-memory selector failed");
    auto fp8 = model("Qwen4ExpForCausalLM", "qwen4_exp", "modelopt");
    set(fp8.quantization_config, "quant_algo", json::Value(std::string("FP8"))); a = parse();
    apply_model_defaults(a, fp8, std::vector<ModelDefaultsGpu>(2, {12, 1, "NVIDIA GB10", 120000000000}), entries);
    require(serialize_server_args(a) == original, "NVFP4 entry applied to FP8 checkpoint");
    auto memory_only = base; set(memory_only, "id", json::Value(std::string("memory-only")));
    set(memory_only, "gpu", json::parse(R"({"memory_min_bytes":1})"));
    a = parse(); apply_model_defaults(a, q, devices, load({memory_only})); require(a.max_running_requests == 4, "memory-only selector failed");
    {
      // A catalog value the launch's parallel layout rules out is withdrawn
      // (as a refused catalog speculative algorithm); an explicit one is kept
      // for the later rejection, and the entry's other values still apply.
      auto layout = entry("layout", "Qwen3_5ForConditionalGeneration", 6);
      set(layout, "values", json::parse(R"({"--max-running-requests":6,"--disable-overlap-after-prefill":true})"));
      const auto catalog = load({layout});
      const LayoutDefaultCheck dp_layout = [](const ServerArgs& c) {
        return c.attn_dp_size > 1 && c.disable_overlap_after_prefill
            ? std::vector<std::string>{"--disable-overlap-after-prefill"} : std::vector<std::string>{};
      };
      auto l = parse(); l.attn_dp_size = 2;
      apply_model_defaults(l, q, devices, catalog, {}, dp_layout);
      require(l.max_running_requests == 6 && !l.disable_overlap_after_prefill &&
                  !l.applied_model_defaults.object().contains("--disable-overlap-after-prefill"),
              "layout-ruled-out catalog value was applied");
      l = parse();
      apply_model_defaults(l, q, devices, catalog, {}, dp_layout);
      require(l.disable_overlap_after_prefill, "catalog value withdrawn without the ruling layout");
      l = parse({"--disable-overlap-after-prefill"}); l.attn_dp_size = 2;
      apply_model_defaults(l, q, devices, catalog, {}, dp_layout);
      require(l.disable_overlap_after_prefill && l.max_running_requests == 6,
              "explicit flag withdrawn by the layout check");
    }
    auto tied = base; set(tied, "id", json::Value(std::string("tie")));
    a = parse(); auto error = rejects([&] { apply_model_defaults(a, q, devices, load({base, tied})); });
    require(error.find("generic") != error.npos && error.find("tie") != error.npos, "ambiguity omitted IDs");
    require(serialize_server_args(a) == original, "ambiguity partially applied defaults");
    apply_model_defaults(a, q, devices, load({base, tied, tuned})); require(a.max_running_requests == 16, "lower-specificity tie rejected winner");
    rejects([&] { a = parse(); apply_model_defaults(a, q, {}, entries); });
    for (const auto& bad : {R"({"--unknown":1})", R"({"--context-length":0})", R"({"--context-length":1.5})",
         R"({"--mem-fraction-static":1.1})", R"({"--moe-runner-backend":"typo"})", R"({"--speculative-algorithm":"typo"})",
         R"({"--schedule-policy":"typo"})", R"({"--chunked-prefill-size":-2})", R"({"--engram-config":{"placement":"invalid"}})",
         R"({"--cuda-graph-bs-decode":[]})", R"({"--disable-radix-cache":false})", R"({"--speculative-num-steps":4294967296})",
         R"({"--model-path":"somewhere"})", R"({"--host":"127.0.0.1"})", R"({"--api-key":"secret"})", R"({"--base-gpu-id":0})",
         R"({"--speculative-draft-model":"draft"})", R"({"--speculative-draft-model-path":"draft"})",
         R"({"--tp-size":8})", R"({"--disable-model-defaults":true})", R"({"--model-defaults-dir":"elsewhere"})"}) {
      auto e = base; set(e, "values", json::parse(bad)); rejects([&] { (void)load({e}); });
    }
    // A previously unlisted flag needs no catalog implementation; CLI validation applies.
    auto e = base; set(e, "values", json::parse(R"({"--watchdog-timeout":42,"--enable-priority-scheduling":true,"--default-priority-value":-10})"));
    a = parse(); apply_model_defaults(a, q, {}, load({e}));
    require(a.watchdog_timeout == 42 && a.enable_priority_scheduling && a.default_priority_value == -10, "new tuning flags need allow-list");
    for (const auto& key : {"architecture", "reason"}) {
      auto e = base; erase(e, key); rejects([&] { (void)load({e}); });
    }
    {
      // Per attention-DP rank values: only the prefill chunk, positive.
      auto per_rank = base; set(per_rank, "attn_dp_rank_values", json::parse(R"({"--chunked-prefill-size":512})"));
      const auto catalog = load({per_rank});
      auto l = parse(); l.attn_dp_size = 4; apply_model_defaults(l, q, devices, catalog);
      require(l.chunked_prefill_size == 2048 && l.max_running_requests == 4, "per-rank chunk not scaled by DP size");
      l = parse(); apply_model_defaults(l, q, devices, catalog);
      require(l.chunked_prefill_size == 0 && !l.applied_model_defaults.object().contains("--chunked-prefill-size"),
              "per-rank chunk applied without attention DP");
    }
    {
      // Expert layouts: their own per-rank chunk, and overlap values only with
      // the per-rank chunks they were qualified at.
      const auto layout = json::parse(R"({"algorithm":"DSPARK","attn_dp_size":8,"ep_size":8,"backend":"humming_adaptive",
          "attn_dp_rank_values":{"--chunked-prefill-size":8192},"overlap_rank_chunks":[4096,8192],
          "values":{"--enable-two-batch-overlap":true}})");
      auto with = [&](json::Value l) { auto e = base; set(e, "speculative_expert_layout", std::move(l)); return e; };
      (void)load({with(layout)});
      for (const auto& bad : {R"({"overlap_rank_chunks":[]})", R"({"overlap_rank_chunks":[0]})",
           R"({"overlap_rank_chunks":[4096,4096]})", R"({"overlap_rank_chunks":4096})",
           R"({"attn_dp_rank_values":{}})", R"({"attn_dp_rank_values":{"--chunked-prefill-size":0}})",
           R"({"attn_dp_rank_values":{"--max-running-requests":8}})"}) {
        auto l = layout; const auto patch = json::parse(bad);
        for (const auto& [key, value] : patch.object()) set(l, key, value);
        rejects([&] { (void)load({with(l)}); });
      }
      auto l = layout; erase(l, "overlap_rank_chunks");
      rejects([&] { (void)load({with(l)}); });
      set(l, "values", json::parse(R"({"--max-total-tokens":1024})"));
      (void)load({with(l)});
      // A layout may also carry its own context and request limits; other flags stay in the entry.
      set(l, "values", json::parse(R"({"--context-length":2048,"--max-running-requests":8})"));
      (void)load({with(l)});
      set(l, "values", json::parse(R"({"--chunked-prefill-size":4096})"));
      rejects([&] { (void)load({with(l)}); });
    }
    {
      // Launch layouts: a tp_size the entry's TP selector allows, attention DP
      // dividing it, the DP LM head only as a true switch with attention DP,
      // and a gpu selector to match the visible devices against.
      auto with = [&](json::Value e, const char* layout) { set(e, "launch_layout", json::parse(layout)); return e; };
      const auto catalog = load({base, with(tuned, R"({"tp_size":2,"attn_dp_size":2,"enable_dp_lm_head":true})")});
      std::vector<std::string> words{"server", "--model", "dummy", "--artifacts", "dummy"};
      std::vector<char*> argv;
      for (auto& w : words) argv.push_back(w.data());
      auto l = parse_server_args(static_cast<int>(argv.size()), argv.data());
      apply_launch_layout_defaults(l, q, devices, catalog);
      require(l.tp_size == 2 && l.attn_dp_size == 2 && l.enable_dp_lm_head &&
                  l.applied_model_defaults.at("--tp-size").at("entry").string() == "h100",
              "fixture launch layout not applied");
      l = parse_server_args(static_cast<int>(argv.size()), argv.data());
      apply_launch_layout_defaults(l, q, {devices[0]}, catalog);
      require(l.tp_size == 1 && l.applied_model_defaults.object().empty(), "launch layout applied on one GPU");
      for (const auto& bad : {R"({"tp_size":4})", R"({"tp_size":2,"attn_dp_size":3})", R"({"tp_size":0})",
           R"({"tp_size":2,"enable_dp_lm_head":true})", R"({"tp_size":2,"attn_dp_size":2,"enable_dp_lm_head":false})",
           R"({"attn_dp_size":2})", R"({"tp_size":2,"ep_size":3})", R"({"tp_size":2,"ep_size":0})", R"({"tp_size":2,"ep_size":"2"})", R"([2])"})
        rejects([&] { (void)load({with(tuned, bad)}); });
      rejects([&] { (void)load({with(base, R"({"tp_size":2})")}); });
      const auto small = with(tuned, R"({"tp_size":1,"exact_device_count":true})");
      auto large = with(tuned, R"({"tp_size":2,"attn_dp_size":2,"exact_device_count":true})");
      set(large, "id", json::Value(std::string("two-devices")));
      const auto by_group = load({small, large});
      auto select = [&](ServerArgs args, std::vector<ModelDefaultsGpu> visible) {
        apply_launch_layout_defaults(args, q, visible, by_group);
        return args;
      };
      auto bare = [&] { return parse_server_args(static_cast<int>(argv.size()), argv.data()); };
      require(select(bare(), devices).attn_dp_size == 2, "full visible group did not select its layout");
      require(select(bare(), {devices[0]}).applied_model_defaults.at("--tp-size").at("entry").string() == "h100",
              "single visible device did not select its layout");
      auto subset = parse({"--tp", "1"});
      require(select(subset, devices).applied_model_defaults.object().empty(),
              "explicit one-device launch received another group's defaults");
      auto three = devices;
      three.push_back(devices[0]);
      require(select(bare(), three).applied_model_defaults.object().empty(), "unqualified group size received defaults");
      require(select(parse({"--tp", "2"}), three).attn_dp_size == 2, "explicit TP group lost its attention-DP default");
      three[1].device_name = "Other GPU";
      require(select(parse({"--tp", "2"}), three).attn_dp_size == 1, "heterogeneous explicit TP group matched");
      rejects([&] { (void)load({with(tuned, R"({"tp_size":2,"exact_device_count":2})")}); });
      auto twin = with(tuned, R"({"tp_size":2})"); set(twin, "id", json::Value(std::string("twin")));
      const auto tie = load({with(tuned, R"({"tp_size":1})"), twin});
      l = parse_server_args(static_cast<int>(argv.size()), argv.data());
      const auto error = rejects([&] { apply_launch_layout_defaults(l, q, devices, tie); });
      require(error.find("h100") != error.npos && error.find("twin") != error.npos, "launch-layout ambiguity omitted IDs");
    }
    for (const auto& bad : {R"({"tp_size":[]})", R"({"tp_size":[1,1]})", R"({"gpu":{"compute_capability":[9],"unknown":1}})",
         R"({"gpu":{"memory_min_bytes":90,"memory_max_bytes":80}})", R"({"quantization":{}})", R"({"model_type":""})",
         R"({"attn_dp_rank_values":{}})", R"({"attn_dp_rank_values":{"--chunked-prefill-size":0}})",
         R"({"attn_dp_rank_values":{"--chunked-prefill-size":-1}})", R"({"attn_dp_rank_values":{"--max-running-requests":8}})",
         R"({"attn_dp_rank_values":[4096]})"}) {
      auto e = base; const auto patch = json::parse(bad);
      for (const auto& [key, value] : patch.object()) set(e, key, value);
      rejects([&] { (void)load({e}); });
    }
    rejects([&] { (void)load({base, base}); });
    std::cout << "generic model/GPU catalog selectors, specificity, CLI validation, precedence and provenance pass\n";
  } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
