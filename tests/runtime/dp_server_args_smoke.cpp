// Attention-DP server arguments: the deprecated DP-attention flags,
// handle_data_parallelism with its defaults and DP LM-head validation, the
// load-balance method, the graph memory reservation, the resolved dict, and
// the native rejections.
#include "qvac_grid/entrypoints/dflash_server_args.h"
#include "qvac_grid/managers/scheduler_options.h"
#include "qvac_grid/entrypoints/server_args.h"
#include "qvac_grid/model_executor/memory_defaults.h"
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <vector>
using namespace qvac_grid;
namespace {
void require(bool ok, const std::string& what) {
  if (!ok) throw std::runtime_error(what);
}
std::string rejection(const std::function<void()>& call) {
  try { call(); } catch (const std::invalid_argument& error) { return error.what(); }
  return {};
}
}  // namespace

int main() {
  const auto root = std::filesystem::current_path() / ("dp-server-args-" + std::to_string(getpid()));
  struct Cleanup { std::filesystem::path path; ~Cleanup() { std::filesystem::remove_all(path); } } cleanup{root};
  try {
    const auto glm = root / "glm", other = root / "other", v41 = root / "v41", v4 = root / "v4";
    std::filesystem::create_directories(glm / "catalog");
    std::filesystem::create_directories(other / "catalog");
    std::filesystem::create_directories(v41 / "catalog");
    std::filesystem::create_directories(v4 / "catalog");
    std::ofstream(v4 / "config.json") << R"({"architectures":["DeepseekV4ForCausalLM"],"model_type":"deepseek_v4","max_position_embeddings":4096})";
    std::ofstream(v41 / "config.json") << R"({"architectures":["DeepseekV41ForCausalLM"],"model_type":"deepseek_v41","max_position_embeddings":4096})";
    std::ofstream(glm / "config.json") << R"({"architectures":["Glm5NextForConditionalGeneration"],"model_type":"glm5_next","text_config":{"hidden_size":64,"num_attention_heads":8,"num_hidden_layers":8,"vocab_size":128,"max_position_embeddings":4096,"index_kpool":2,"linear_num_heads":8,"linear_head_dim":16,"linear_conv_kernel_dim":3}})";
    std::ofstream(other / "config.json") << R"({"architectures":["TestForCausalLM"],"model_type":"test","max_position_embeddings":4096})";
    const auto parse = [](const std::filesystem::path& model, std::vector<std::string> extra) {
      std::vector<std::string> words{"qvac_grid_server", "--model", model.string(), "--artifacts",
          model.string(), "--model-defaults-dir", (model / "catalog").string()};
      words.insert(words.end(), extra.begin(), extra.end());
      std::vector<char*> argv;
      for (auto& word : words) argv.push_back(word.data());
      return parse_server_args(static_cast<int>(argv.size()), argv.data());
    };
    const auto resolved = [&](const std::filesystem::path& model, std::vector<std::string> extra) {
      auto args = parse(model, std::move(extra));
      resolve_server_args(args);
      return args;
    };

    // Deprecated spelling: --dp-size N --enable-dp-attention -> attn_dp_size N.
    auto a = resolved(glm, {"--tp-size", "4", "--dp-size", "2", "--enable-dp-attention",
                            "--disable-overlap-schedule"});
    require(a.attn_dp_size == 2 && a.dp_size == 1 && !a.enable_dp_attention, "deprecated DP spelling");
    require(std::abs(a.schedule_conservativeness - 0.3) < 1e-12, "DP schedule conservativeness");
    require(a.load_balance_method == "round_robin", "auto load balance method");
    require(a.chunked_prefill_size == 0 && a.original_chunked_prefill_size == 0,
            "tier chunk splits on the rank");
    require(make_runtime_context(a).parallel.attn_dp_size == 2, "runtime context attention DP");
    // The adaptive expert layout's prefill threshold: default, explicit value
    // over the rank wire, and the negative rejection.
    require(a.moe_layout_prefill_switch_tokens == 65536 &&
            deserialize_server_args(serialize_server_args(a)).moe_layout_prefill_switch_tokens == 65536,
            "expert layout prefill switch default");
    {
      const auto layout = resolved(glm, {"--tp-size", "4", "--dp-size", "2", "--enable-dp-attention",
                                         "--disable-overlap-schedule",
                                         "--moe-layout-prefill-switch-tokens", "0"});
      require(layout.moe_layout_prefill_switch_tokens == 0 &&
              deserialize_server_args(serialize_server_args(layout)).moe_layout_prefill_switch_tokens == 0,
              "expert layout prefill switch tokens");
      require(!rejection([&] { (void)parse(glm, {"--moe-layout-prefill-switch-tokens", "-1"}); }).empty(),
              "negative expert layout prefill switch tokens");
    }
    // Beside an explicit --attn-dp-size the deprecated flag moves nothing, so
    // --dp-size keeps counting replicas and the combination is rejected.
    require(rejection([&] { (void)resolved(glm, {"--tp-size", "4", "--dp-size", "4",
        "--attn-dp-size", "2", "--enable-dp-attention", "--disable-overlap-schedule"}); }) ==
        "--dp-size 4 with --attn-dp-size 2: data-parallel replicas combined with attention "
        "data parallelism are not supported.", "deprecated flag beside --attn-dp-size");
    // Explicit sizes split at resolution: Python floor division.
    a = resolved(glm, {"--tp-size", "4", "--attention-data-parallel-size", "4",
                       "--chunked-prefill-size", "8191", "--disable-overlap-schedule",
                       "--load-balance-method", "total_tokens", "--enable-dp-lm-head",
                       "--enable-dp-attention-local-control-broadcast"});
    require(a.chunked_prefill_size == 2047 && a.original_chunked_prefill_size == 8191,
            "explicit chunk split");
    require(a.load_balance_method == "total_tokens" && a.enable_dp_lm_head &&
            a.enable_dp_attention_local_control_broadcast, "explicit DP controller flags");
    a = resolved(glm, {"--tp-size", "4", "--attn-dp-size", "2", "--chunked-prefill-size", "-1",
                       "--disable-overlap-schedule"});
    require(a.chunked_prefill_size == -1 && a.original_chunked_prefill_size == -1,
            "disabled chunking stays disabled");
    // Rank-side tier: the GPU-memory tier, then the DP split, exactly once.
    a = resolved(glm, {"--tp-size", "4", "--attn-dp-size", "2", "--disable-overlap-schedule"});
    resolve_rank_scheduler_args(a, 80.0 * 1024);
    require(a.chunked_prefill_size == 4096 && a.original_chunked_prefill_size == 8192,
            "rank tier split");
    resolve_rank_scheduler_args(a, 80.0 * 1024);
    require(a.chunked_prefill_size == 4096, "rank split is idempotent");
    const auto wire = deserialize_server_args(serialize_server_args(a));
    require(wire.attn_dp_size == 2 && wire.original_chunked_prefill_size == 8192 &&
            wire.load_balance_method == "round_robin", "rank wire");
    const auto info = resolved_server_args(a).object();
    require(info.at("enable_dp_attention").boolean() && info.at("attn_dp_size").integer() == 2 &&
            info.at("chunked_prefill_size").integer() == 4096 &&
            !info.contains("original_chunked_prefill_size"), "resolved_dict DP fields");

    // Data-parallelism defaults: one DP rank resets the DP LM head.
    a = resolved(glm, {"--enable-dp-lm-head", "--disable-overlap-schedule"});
    require(!a.enable_dp_lm_head && a.attn_dp_size == 1 && a.load_balance_method == "round_robin" &&
            std::abs(a.schedule_conservativeness - 1.0) < 1e-12, "single-rank DP LM head reset");
    require(!resolved_server_args(a).object().at("enable_dp_attention").boolean(),
            "feature-off resolved_dict");

    // Invalid DP layouts and options.
    require(rejection([&] { (void)resolved(glm, {"--attn-dp-size", "0",
        "--disable-overlap-schedule"}); }) ==
            "--attn-dp-size must be positive (got 0).", "zero attention DP");
    require(rejection([&] { (void)resolved(glm, {"--tp-size", "4", "--attn-dp-size", "2",
        "--dp-size", "2", "--disable-overlap-schedule"}); }) ==
        "--dp-size 2 with --attn-dp-size 2: data-parallel replicas combined with attention "
        "data parallelism are not supported.", "replicas with attention DP");
    require(rejection([&] { (void)resolved(glm, {"--dp-size", "2", "--enable-dp-lm-head",
        "--disable-overlap-schedule"}); }) ==
            "--enable-dp-lm-head requires attention DP (--attn-dp-size).", "DP LM head without DP");
    require(rejection([&] { (void)resolved(glm, {"--tp-size", "4", "--attn-dp-size", "3",
        "--disable-overlap-schedule"}); }) ==
        "tp_size must be divisible by attn_dp_size * attn_cp_size", "indivisible attention DP");
    // Native rejections: unsupported models, speculation.
    require(rejection([&] { (void)resolved(other, {"--tp-size", "2", "--attn-dp-size", "2",
        "--disable-overlap-schedule"}); }).find("TestForCausalLM has no native attention data "
        "parallel implementation") == 0, "model without attention DP");
    // DP-attention batches overlap (event_loop_overlap): the default schedule is
    // accepted.
    a = resolved(glm, {"--tp-size", "4", "--attn-dp-size", "2", "--disable-radix-cache"});
    require(a.attn_dp_size == 2, "attention DP with overlap");
    // EAGLE/NEXTN is accepted with attention DP; GLM wires it. Adaptive
    // steps fall back to static ones (adaptive_unsupported_reason).
    a = resolved(glm, {"--tp-size", "4", "--attn-dp-size", "2", "--speculative-algorithm",
                       "NEXTN", "--mamba-radix-cache-strategy", "extra_buffer", "--speculative-adaptive"});
    require(a.attn_dp_size == 2 && a.speculative_algorithm == "EAGLE" && !a.speculative_adaptive &&
            a.speculative_num_steps == 3 && a.speculative_num_draft_tokens == 4,
            "attention DP NEXTN, adaptive falls back to static");
    // The NEXTN draft MLA/index pool is packed into each shard's HiCache
    // stack.
    a = resolved(glm, {"--tp-size", "4", "--attn-dp-size", "2", "--speculative-algorithm",
                       "NEXTN", "--enable-hierarchical-cache", "--mamba-radix-cache-strategy",
                       "extra_buffer"});
    require(a.attn_dp_size == 2 && a.speculative_algorithm == "EAGLE" &&
            a.enable_hierarchical_cache, "attention DP NEXTN with HiCache");
    // The catalog's NEXTN stays on for DP + HiCache launches.
    {
      const auto cat = root / "glmcat";
      std::filesystem::create_directories(cat / "catalog");
      std::filesystem::copy_file(glm / "config.json", cat / "config.json");
      std::ofstream(cat / "catalog/fixture.json") << R"({"schema_version":1,"entries":[{"id":"nextn","architecture":"Glm5NextForConditionalGeneration","values":{"--speculative-algorithm":"NEXTN","--speculative-num-steps":3,"--speculative-eagle-topk":1,"--speculative-num-draft-tokens":4},"reason":"CPU speculative default test"}]})";
      for (const char* dp : {"2", "4"}) {
        a = resolved(cat, {"--tp-size", "4", "--attn-dp-size", dp, "--enable-hierarchical-cache",
                           "--mamba-radix-cache-strategy", "extra_buffer"});
        require(a.speculative_algorithm == "EAGLE" && a.speculative_num_draft_tokens == 4 &&
                a.applied_model_defaults.object().contains("--speculative-algorithm"),
                "catalog NEXTN kept for attention DP HiCache");
      }
    }
    // NGRAM with attention DP is rejected; so is a model without that DP
    // speculative path.
    require(rejection([&] { (void)resolved(glm, {"--tp-size", "4", "--attn-dp-size", "2",
        "--disable-overlap-schedule", "--speculative-algorithm", "NGRAM",
        "--speculative-ngram-max-bfs-breadth", "1"}); }) ==
        "Currently ngram speculative decoding does not support dp attention.",
        "attention DP NGRAM");
    require(rejection([&] { (void)resolved(glm, {"--tp-size", "4", "--attn-dp-size", "2",
        "--disable-overlap-schedule", "--speculative-algorithm", "DSPARK",
        "--speculative-num-draft-tokens", "4"}); }) ==
        "Glm5NextForConditionalGeneration has no native attention data parallel implementation "
        "of --speculative-algorithm dspark (--attn-dp-size 2)", "attention DP DSpark on GLM");
    // HiCache is accepted with attention DP (one cache per attention shard).
    a = resolved(glm, {"--tp-size", "4", "--attn-dp-size", "2",
        "--disable-overlap-schedule", "--enable-hierarchical-cache"});
    require(a.attn_dp_size == 2 && a.enable_hierarchical_cache, "attention DP HiCache");
    for (const char* dp : {"2", "4"}) {
      a = resolved(v4, {"--tp-size", "4", "--attn-dp-size", dp,
          "--disable-overlap-schedule", "--enable-hierarchical-cache"});
      require(a.attn_dp_size == std::stoi(dp) && a.enable_hierarchical_cache,
              "V4 attention DP HiCache");
    }
    // --disable-overlap-after-prefill would need a vote on the DP-synchronized
    // is_extend_in_batch; it is rejected.
    require(rejection([&] { (void)resolved(glm, {"--tp-size", "4", "--attn-dp-size", "2",
        "--disable-overlap-schedule", "--disable-overlap-after-prefill"}); }) ==
        "--disable-overlap-after-prefill is not implemented with attention data parallelism "
        "(--attn-dp-size 2)", "attention DP with --disable-overlap-after-prefill");
    // Native rejection until a model's DP HiCache stack is qualified.
    require(rejection([&] { (void)resolved(v41, {"--tp-size", "8", "--attn-dp-size", "2",
        "--disable-overlap-schedule", "--enable-hierarchical-cache"}); })
        .find("has no native attention data parallel HiCache implementation") != std::string::npos,
        "unqualified attention DP HiCache");

    // DSpark under attention DP and its MoE-draft layout: DeepSeek V4/V4.1
    // drafts need attention TP 1.
    const auto dspark = [&](const std::filesystem::path& model, std::vector<std::string> extra) {
      extra.insert(extra.end(), {"--disable-overlap-schedule", "--speculative-algorithm", "DSPARK",
                                 "--speculative-num-draft-tokens", "4"});
      return resolved(model, std::move(extra));
    };
    a = dspark(v4, {"--tp-size", "4", "--attn-dp-size", "4", "--enable-dp-lm-head"});
    require(a.attn_dp_size == 4 && a.speculative_algorithm == "dspark" && a.enable_dp_lm_head,
            "V4 DSpark attention TP 1");
    a = dspark(v41, {"--tp-size", "8", "--attn-dp-size", "8", "--enable-dp-lm-head"});
    require(a.attn_dp_size == 8 && a.speculative_algorithm == "dspark", "V4.1 DSpark attention TP 1");
    // The prefill delayer negotiates on the speculative prefill gate: it
    // needs speculative decoding and attention DP. The disable spelling is
    // the same option, so it overrides a model default.
    require(!a.enable_prefill_delayer && a.prefill_delayer_max_delay_passes == 30,
            "prefill delayer defaults");
    a = dspark(v41, {"--tp-size", "8", "--attn-dp-size", "8", "--enable-dp-lm-head",
                     "--enable-prefill-delayer", "--prefill-delayer-max-delay-passes", "5",
                     "--prefill-delayer-token-usage-low-watermark", "0.25",
                     "--prefill-delayer-max-wait-ms", "12.5"});
    require(a.enable_prefill_delayer && a.prefill_delayer_max_delay_passes == 5 &&
            a.prefill_delayer_token_usage_low_watermark == 0.25 &&
            schedule_arguments(a).prefill_delayer_max_wait_ms == 12.5 &&
            schedule_arguments(a).enable_prefill_delayer &&
            schedule_arguments(a).prefill_delayer_max_delay_passes == 5,
            "prefill delayer with speculative attention DP");
    a = dspark(v41, {"--tp-size", "8", "--attn-dp-size", "8", "--enable-dp-lm-head",
                     "--disable-prefill-delayer"});
    require(!a.enable_prefill_delayer &&
            std::find(a.explicit_server_options.begin(), a.explicit_server_options.end(),
                      "--enable-prefill-delayer") != a.explicit_server_options.end(),
            "--disable-prefill-delayer is the explicit form of the option");
    const std::string delayer_layout = "--enable-prefill-delayer is implemented for speculative "
        "decoding with attention data parallelism (--attn-dp-size above 1)";
    require(rejection([&] { (void)resolved(glm, {"--tp-size", "4", "--attn-dp-size", "2",
        "--disable-radix-cache", "--enable-prefill-delayer"}); }) == delayer_layout,
        "prefill delayer without speculative decoding");
    require(rejection([&] { (void)resolved(glm, {"--tp-size", "4", "--enable-prefill-delayer"}); }) ==
        delayer_layout, "prefill delayer without attention DP");
    require(rejection([&] { (void)resolved(glm, {"--prefill-delayer-max-delay-passes", "0"}); }) ==
        "--prefill-delayer-max-delay-passes must be positive", "prefill delayer pass limit");
    // Adaptive steps: per-rank tier decisions fall back to static.
    a = dspark(v4, {"--tp-size", "4", "--attn-dp-size", "4", "--enable-dp-lm-head",
                    "--speculative-adaptive", "--speculative-adaptive-policy", "cost"});
    require(!a.speculative_adaptive && a.speculative_num_draft_tokens == 4,
            "DSpark cost adaptive falls back under DP");
    require(rejection([&] { (void)dspark(v4, {"--tp-size", "4", "--attn-dp-size", "4"}); }) ==
        "DSpark with dp attention requires --enable-dp-lm-head.", "DSpark DP without DP LM head");
    const std::string moe_draft = "DSpark + dp attention with a DeepSeek-V4 (MoE) draft requires "
        "attn_tp == 1 (set --dp-size == --tp). attn_tp > 1 corrupts the MoE-under-DP all-reduce.";
    require(rejection([&] { (void)dspark(v4, {"--tp-size", "4", "--attn-dp-size", "2",
        "--enable-dp-lm-head"}); }) == moe_draft, "V4 DSpark attention TP 2");
    for (const auto* dp : {"2", "4"})
      require(rejection([&] { (void)dspark(v41, {"--tp-size", "8", "--attn-dp-size", dp,
          "--enable-dp-lm-head"}); }) == moe_draft, std::string("V4.1 DSpark DP") + dp);
    require(rejection([&] { (void)dspark(v4, {"--tp-size", "4", "--attn-dp-size", "4",
        "--enable-dp-lm-head", "--enable-hierarchical-cache"}); })
        .find("of --speculative-algorithm dspark with --enable-hierarchical-cache") != std::string::npos,
        "DSpark DP HiCache");
    // read_ragged_verify_mode and the static-only native verifier.
    const auto ragged = [&](const char* mode) {
      setenv("SGLANG_RAGGED_VERIFY_MODE", mode, 1);
      const auto message = rejection([&] { (void)dspark(v4, {"--tp-size", "4", "--attn-dp-size", "4",
          "--enable-dp-lm-head"}); });
      unsetenv("SGLANG_RAGGED_VERIFY_MODE");
      return message;
    };
    require(ragged("bogus") == "invalid SGLANG_RAGGED_VERIFY_MODE='bogus'; expected one of "
        "'static', 'cap-accept', 'compact'", "invalid ragged verify mode");
    require(ragged("compact").find("has no native implementation (static only)") != std::string::npos,
        "compact ragged verify");
    require(ragged("static").empty(), "static ragged verify");
    setenv("SGLANG_ENABLE_DP_SPEC_PREFILL_COORDINATION", "1", 1);
    const auto coordination = rejection([&] { (void)dspark(v4, {"--tp-size", "4", "--attn-dp-size",
        "4", "--enable-dp-lm-head"}); });
    unsetenv("SGLANG_ENABLE_DP_SPEC_PREFILL_COORDINATION");
    require(coordination.find("SGLANG_ENABLE_DP_SPEC_PREFILL_COORDINATION=1") != std::string::npos,
            "DP spec prefill coordination");
    // The generic speculative check runs for every launch; the coordinated
    // scheduler itself is not implemented, so DP launches reject it.
    setenv("SGLANG_ENABLE_DP_SPEC_PREFILL_COORDINATION", "1", 1);
    const auto nextn = [&](const char* dp) {
      return rejection([&] { (void)resolved(glm, {"--tp-size", "4", "--attn-dp-size", dp,
          "--speculative-algorithm", "NEXTN", "--mamba-radix-cache-strategy", "extra_buffer"}); });
    };
    const auto plain_coordination = rejection([&] { (void)resolved(glm, {"--tp-size", "4",
        "--mamba-radix-cache-strategy", "extra_buffer"}); });
    const auto nextn_dp2 = nextn("2"), nextn_dp1 = nextn("1");
    unsetenv("SGLANG_ENABLE_DP_SPEC_PREFILL_COORDINATION");
    require(plain_coordination ==
        "DP spec/prefill coordination requires single-layer EAGLE, EAGLE3 or DSPARK",
        "coordination without speculation: " + plain_coordination);
    require(nextn_dp2.find("has no native implementation with attention DP") != std::string::npos,
            "coordination with DP NEXTN: " + nextn_dp2);
    require(nextn_dp1.empty(), "coordination without attention DP is inert: " + nextn_dp1);

    // The DFLASH attention-DP branch, after handle_data_parallelism: GLM serves
    // the DFlash2 block draft on attention TP at DP2 and DP4 with the DP LM
    // head.
    const auto draft = root / "dflash-draft";
    std::filesystem::create_directories(draft);
    std::ofstream(draft / "config.json") << R"({"architectures":["DFlash2DraftModel"],
        "model_type":"qwen3","num_hidden_layers":2,"hidden_size":64,"num_attention_heads":4,
        "num_key_value_heads":2,"head_dim":16,"layer_types":["sliding_attention","sliding_attention"],
        "sliding_window":32,"dflash_config":{"block_size":8,"mask_token_id":5,
        "target_layer_ids":[1,2]}})";
    const auto dflash = [&](std::vector<std::string> extra) {
      extra.insert(extra.end(), {"--tp-size", "4", "--speculative-algorithm", "DFLASH",
          "--speculative-draft-model-path", draft.string(),
          "--speculative-draft-attention-backend", "fa3",
          "--mamba-radix-cache-strategy", "extra_buffer"});
      return resolved(glm, std::move(extra));
    };
    for (const char* dp : {"2", "4"}) {
      a = dflash({"--attn-dp-size", dp, "--enable-dp-lm-head"});
      require(a.attn_dp_size == std::stoi(dp) && a.speculative_algorithm == "DFLASH" &&
              a.enable_dp_lm_head && a.speculative_num_draft_tokens == 8 &&
              a.speculative_num_steps == 1 && a.speculative_eagle_topk == 1 &&
              !a.speculative_dflash_draft_kv_ring, std::string("GLM DFLASH DP") + dp);
      require(rejection([&] { (void)dflash({"--attn-dp-size", dp}); }) ==
              "DFLASH with dp attention requires --enable-dp-lm-head.",
              std::string("GLM DFLASH DP") + dp + " without the DP LM head");
    }
    require(!dflash({}).enable_dp_lm_head, "GLM DFLASH without attention DP");
    // Native-only: the DP HiCache stack exports no draft pool.
    require(rejection([&] { (void)dflash({"--attn-dp-size", "2", "--enable-dp-lm-head",
        "--enable-hierarchical-cache"}); }).find(
        "of --speculative-algorithm DFLASH with --enable-hierarchical-cache") != std::string::npos,
        "GLM DFLASH DP HiCache");
    // handle_data_parallelism runs first: a bad DP layout wins over the DFLASH check.
    require(rejection([&] { (void)dflash({"--attn-dp-size", "3"}); }) ==
        "tp_size must be divisible by attn_dp_size * attn_cp_size", "DFLASH bad DP layout");
    // The generic coordination check is raised before the DFLASH-specific
    // message, with or without attention DP.
    setenv("SGLANG_ENABLE_DP_SPEC_PREFILL_COORDINATION", "1", 1);
    const auto dflash_coordination = rejection([&] { (void)dflash({"--attn-dp-size", "2",
        "--enable-dp-lm-head"}); });
    unsetenv("SGLANG_ENABLE_DP_SPEC_PREFILL_COORDINATION");
    require(dflash_coordination ==
        "DP spec/prefill coordination requires single-layer EAGLE, EAGLE3 or DSPARK",
        "DFLASH DP coordination: " + dflash_coordination);
    // Explicit off keeps the launch.
    setenv("SGLANG_ENABLE_DP_SPEC_PREFILL_COORDINATION", "0", 1);
    a = dflash({"--attn-dp-size", "2", "--enable-dp-lm-head"});
    unsetenv("SGLANG_ENABLE_DP_SPEC_PREFILL_COORDINATION");
    require(a.attn_dp_size == 2, "DFLASH DP with coordination off");
    // The DFLASH DP branch itself, as resolve_dflash_server_args runs it.
    DFlashResolutionContext context;
    context.device = "cuda";
    context.attn_dp_enabled = true;
    context.enable_dp_lm_head = true;
    validate_dflash_attention_data_parallel(context);
    const auto branch = [&](auto mutate) {
      auto c = context;
      mutate(c);
      try { validate_dflash_attention_data_parallel(c); } catch (const std::invalid_argument& e) {
        return std::string(e.what());
      }
      return std::string();
    };
    require(branch([](auto& c) { c.device = "xpu"; }) ==
            "DFLASH with dp attention requires CUDA or NPU.", "DFLASH DP device");
    require(branch([](auto& c) { c.device = "npu"; c.enable_dp_lm_head = false; }).empty(),
            "DFLASH DP on NPU");
    require(branch([](auto& c) { c.attn_cp_size = 2; }) ==
            "DFLASH with dp attention does not support context parallel.", "DFLASH DP CP");
    require(branch([](auto& c) { c.dp_spec_prefill_coordination = true; }) ==
            "DFLASH with dp attention requires SGLANG_ENABLE_DP_SPEC_PREFILL_COORDINATION=0.",
            "DFLASH DP coordination branch");
    require(branch([](auto& c) { c.attn_dp_enabled = false; c.enable_dp_lm_head = false; }).empty(),
            "DFLASH without DP");

    // Decoder SWA bounded replay resolves on for TP-only and attention TP 1,
    // off for attention DP with an attention-TP group; an explicit enable
    // there is rejected.
    const auto replay = [&](std::vector<std::string> extra) {
      extra.insert(extra.end(), {"--tp-size", "8", "--disable-overlap-schedule"});
      return resolved(v41, std::move(extra)).enable_decoder_swa_bounded_replay;
    };
    require(replay({}) == true, "V4.1 TP-only bounded replay");
    require(replay({"--attn-dp-size", "2"}) == false, "V4.1 DP2 bounded replay");
    require(replay({"--attn-dp-size", "4"}) == false, "V4.1 DP4 bounded replay");
    require(replay({"--attn-dp-size", "8"}) == true, "V4.1 attention TP 1 bounded replay");
    require(replay({"--attn-dp-size", "8", "--no-enable-decoder-swa-bounded-replay"}) == false,
            "V4.1 explicit bounded replay off");
    require(replay({"--enable-decoder-swa-bounded-replay"}) == true, "V4.1 explicit bounded replay on");
    require(rejection([&] { (void)replay({"--attn-dp-size", "2", "--enable-decoder-swa-bounded-replay"}); })
        .find("cannot be combined with DP attention other than attention TP 1") != std::string::npos,
        "V4.1 bounded replay with attention TP");
    require(rejection([&] { (void)resolved(glm, {"--tp-size", "4", "--disable-overlap-schedule",
        "--enable-decoder-swa-bounded-replay"}); }).find("has no decoder SWA bounded replay") !=
        std::string::npos, "bounded replay on another model");
    require(resolved(glm, {"--tp-size", "4", "--disable-overlap-schedule",
        "--no-enable-decoder-swa-bounded-replay"}).enable_decoder_swa_bounded_replay == false,
        "bounded replay off on another model");

    // reserve_for_graph_mb with attention DP (max_bs > 300 adds 1.5x).
    MemFractionInputs fraction{.gpu_mem_mib = 81559, .activation_tokens = 8192, .tp_size = 4,
        .pp_size = 1, .decode_graph_max_bs = 512, .prefill_graph_buckets = 1,
        .prefill_graph_uses_mla = true};
    require(std::abs(default_mem_fraction_static(fraction) - 0.805) < 1e-12, "TP mem fraction");
    fraction.attn_dp_size = 2;
    fraction.dp_decode_graph_max_bs = 512;
    // 512 + 8192*1.5 + 512 + 512*2 + 512*2*(3+1.5) + 1536 = 20480 MiB.
    require(std::abs(default_mem_fraction_static(fraction) - 0.749) < 1e-12, "DP mem fraction");
    std::cout << "attention-DP server arguments pass\n";
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
  return 0;
}
