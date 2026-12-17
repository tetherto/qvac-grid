#include "qvac_grid/entrypoints/server_args.h"
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <vector>
using namespace qvac_grid;
int main() {
  const auto dir = std::filesystem::current_path() / ("model-defaults-resolution-" + std::to_string(getpid()));
  std::filesystem::create_directories(dir / "catalog");
  struct Cleanup { std::filesystem::path p; ~Cleanup() { std::filesystem::remove_all(p); } } cleanup{dir};
  try {
    std::ofstream(dir / "config.json") << R"({"model_type":"deepseek_v41","architectures":["DeepseekV41ForCausalLM"],"max_position_embeddings":8192})";
    std::ofstream(dir / "catalog/fixture.json") << R"({"schema_version":1,"entries":[{"id":"synthetic","architecture":"DeepseekV41ForCausalLM","values":{"--max-running-requests":17},"reason":"CPU layering test"}]})";
    auto make = [&] { ServerArgs a; a.model_path = dir; a.artifact_directory = dir; a.model_defaults_dir = dir / "catalog"; return a; };
    auto a = make(); a.disable_model_defaults = true; resolve_server_args(a);
    if (a.max_running_requests != 256 || a.prefill_decode_interval != 0) throw std::runtime_error("upstream model override/global default changed");
    a = make(); resolve_server_args(a);
    if (a.max_running_requests != 17 || a.requested_max_running_requests != 17) throw std::runtime_error("catalog did not override upstream model provider");
    a = make(); a.max_running_requests = 9; a.max_running_requests_explicit = true; a.explicit_server_options = {"--max-running-requests"}; resolve_server_args(a);
    if (a.max_running_requests != 9 || !a.applied_model_defaults.object().empty()) throw std::runtime_error("user did not override both lower layers");
    std::cout << "upstream model override -> catalog -> explicit flag precedence pass\n";
    // A catalog ReplaySSM spec-verify default: on for linear-chain NEXTN,
    // withdrawn elsewhere, off under --disable-model-defaults; the explicit
    // flag keeps its rejection without speculation.
    const auto qwen = dir / "qwen";
    std::filesystem::create_directories(qwen / "catalog");
    std::ofstream(qwen / "config.json") << R"({"model_type":"qwen3_5","architectures":["Qwen3_5ForConditionalGeneration"],"max_position_embeddings":131072})";
    std::ofstream(qwen / "catalog/fixture.json") << R"({"schema_version":1,"entries":[{"id":"replayssm","architecture":"Qwen3_5ForConditionalGeneration","values":{"--enable-linear-replayssm-spec":true},"reason":"CPU ReplaySSM default test"}]})";
    const std::string flag = "--enable-linear-replayssm-spec";
    auto launch = [&](std::vector<std::string> flags) {
      std::vector<std::string> words{"server", "--model", qwen.string(), "--artifacts", qwen.string(),
                                     "--model-defaults-dir", (qwen / "catalog").string()};
      words.insert(words.end(), flags.begin(), flags.end());
      std::vector<char*> argv;
      for (auto& w : words) argv.push_back(w.data());
      auto args = parse_server_args(static_cast<int>(argv.size()), argv.data());
      resolve_server_args(args);
      return args;
    };
    auto q = launch({"--speculative-algorithm", "NEXTN"});
    if (!q.enable_linear_replayssm_spec || q.mamba_ssm_dtype != "float32" ||
        !q.applied_model_defaults.object().contains(flag))
      throw std::runtime_error("catalog did not enable ReplaySSM for NEXTN");
    for (const auto& flags : std::vector<std::vector<std::string>>{{},
             {"--speculative-algorithm", "NEXTN", "--speculative-num-steps", "3",
              "--speculative-eagle-topk", "4", "--speculative-num-draft-tokens", "8"},
             {"--speculative-algorithm", "NEXTN", "--disable-model-defaults"}}) {
      q = launch(flags);
      if (q.enable_linear_replayssm_spec || q.applied_model_defaults.object().contains(flag))
        throw std::runtime_error("ReplaySSM default was not withdrawn or overridden");
    }
    try {
      (void)launch({flag});
      throw std::logic_error("explicit ReplaySSM without speculation accepted");
    } catch (const std::invalid_argument&) {}
    std::cout << "ReplaySSM spec default: NEXTN on, plain/tree/disabled off, explicit rejected pass\n";
    // The Qwen4Exp kernel flags: rejected for other models, and split-K QSA
    // decode under deterministic inference (its split follows the batch).
    const auto expect_rejected = [](const auto& run, const std::string& message) {
      try {
        (void)run();
      } catch (const std::invalid_argument& e) {
        if (std::string(e.what()).find(message) == std::string::npos)
          throw std::runtime_error(std::string("rejected for another reason: ") + e.what());
        return;
      }
      throw std::logic_error("accepted, expected: " + message);
    };
    expect_rejected([&] { return launch({"--enable-split-k-qsa-decode"}); },
                    "requires a model with QSA sparse attention");
    expect_rejected([&] { return launch({"--enable-fused-hc-up-mix"}); },
                    "requires a model with a hyperconnection mix");
    expect_rejected([&] { return launch({"--enable-fused-hc-combine-gate"}); },
                    "requires a model with a hyperconnection mix");
    const auto qsa = dir / "qsa";
    std::filesystem::create_directories(qsa);
    std::ofstream(qsa / "config.json") << R"({"model_type":"qwen4_exp","architectures":["Qwen4ExpForConditionalGeneration"],"max_position_embeddings":131072})";
    auto qsa_launch = [&](std::vector<std::string> flags) {
      std::vector<std::string> words{"server", "--model", qsa.string(), "--artifacts", qsa.string(),
                                     "--disable-model-defaults"};
      words.insert(words.end(), flags.begin(), flags.end());
      std::vector<char*> argv;
      for (auto& w : words) argv.push_back(w.data());
      auto args = parse_server_args(static_cast<int>(argv.size()), argv.data());
      resolve_server_args(args);
      return args;
    };
    if (!qsa_launch({"--enable-split-k-qsa-decode"}).enable_split_k_qsa_decode)
      throw std::runtime_error("--enable-split-k-qsa-decode not resolved on a QSA model");
    expect_rejected(
        [&] { return qsa_launch({"--enable-split-k-qsa-decode", "--enable-deterministic-inference"}); },
        "not batch invariant");
    if (!qsa_launch({"--enable-fused-hc-up-mix"}).enable_fused_hc_up_mix)
      throw std::runtime_error("--enable-fused-hc-up-mix not resolved on a hyperconnection model");
    if (!qsa_launch({"--enable-fused-hc-combine-gate"}).enable_fused_hc_combine_gate)
      throw std::runtime_error("--enable-fused-hc-combine-gate not resolved on a hyperconnection model");
    std::cout << "split-K QSA decode and fused hyperconnection kernels: Qwen4Exp accepted, other models "
                 "and split-K with deterministic inference rejected pass\n";
    // A catalog split-K QSA decode never makes a deterministic launch fail:
    // it is withdrawn there, and --disable-split-k-qsa-decode overrides it.
    std::filesystem::create_directories(qsa / "catalog");
    std::ofstream(qsa / "catalog/fixture.json") << R"({"schema_version":1,"entries":[{"id":"split-k","architecture":"Qwen4ExpForConditionalGeneration","values":{"--enable-split-k-qsa-decode":true,"--enable-fused-hc-up-mix":true},"reason":"CPU split-K default test"}]})";
    const std::string split_k = "--enable-split-k-qsa-decode";
    auto qsa_catalog_launch = [&](std::vector<std::string> flags) {
      std::vector<std::string> words{"server", "--model", qsa.string(), "--artifacts", qsa.string(),
                                     "--model-defaults-dir", (qsa / "catalog").string()};
      words.insert(words.end(), flags.begin(), flags.end());
      std::vector<char*> argv;
      for (auto& w : words) argv.push_back(w.data());
      auto args = parse_server_args(static_cast<int>(argv.size()), argv.data());
      resolve_server_args(args);
      return args;
    };
    auto k = qsa_catalog_launch({});
    if (!k.enable_split_k_qsa_decode || !k.applied_model_defaults.object().contains(split_k))
      throw std::runtime_error("catalog split-K QSA decode not applied");
    k = qsa_catalog_launch({"--enable-deterministic-inference"});
    if (k.enable_split_k_qsa_decode || k.applied_model_defaults.object().contains(split_k) ||
        !k.enable_fused_hc_up_mix)
      throw std::runtime_error("catalog split-K QSA decode not withdrawn under deterministic inference");
    k = qsa_catalog_launch({"--disable-split-k-qsa-decode"});
    if (k.enable_split_k_qsa_decode || k.applied_model_defaults.object().contains(split_k))
      throw std::runtime_error("--disable-split-k-qsa-decode did not override the catalog");
    expect_rejected([&] { return qsa_catalog_launch({split_k, "--enable-deterministic-inference"}); },
                    "not batch invariant");
    std::cout << "catalog split-K QSA decode: on, withdrawn under deterministic inference, "
                 "overridden, explicit rejected pass\n";
    // Catalog speculation never makes an explicit launch fail. A catalog
    // DSpark is withdrawn under DP layouts DSpark does not serve (HiCache, no
    // --enable-dp-lm-head, attention TP > 1 with the MoE draft) and kept on
    // attention TP 1; explicit DSpark rejects.
    const auto v4 = dir / "v4";
    std::filesystem::create_directories(v4 / "catalog");
    std::ofstream(v4 / "config.json") << R"({"model_type":"deepseek_v4","architectures":["DeepseekV4ForCausalLM"],"max_position_embeddings":8192,"dspark_block_size":3})";
    std::ofstream(v4 / "catalog/fixture.json") << R"({"schema_version":1,"entries":[{"id":"dspark","architecture":"DeepseekV4ForCausalLM","values":{"--speculative-algorithm":"DSPARK","--speculative-num-draft-tokens":4,"--max-running-requests":64},"reason":"CPU speculative default test"}]})";
    auto v4_launch = [&](std::vector<std::string> flags) {
      std::vector<std::string> words{"server", "--model", v4.string(), "--artifacts", v4.string(),
                                     "--model-defaults-dir", (v4 / "catalog").string(), "--tp-size", "4"};
      words.insert(words.end(), flags.begin(), flags.end());
      std::vector<char*> argv;
      for (auto& w : words) argv.push_back(w.data());
      auto args = parse_server_args(static_cast<int>(argv.size()), argv.data());
      resolve_server_args(args);
      return args;
    };
    auto v = v4_launch({});
    if (v.speculative_algorithm != "dspark" || v.speculative_num_draft_tokens != 4 ||
        !v.applied_model_defaults.object().contains("--speculative-algorithm"))
      throw std::runtime_error("catalog DSpark not applied on the plain launch");
    for (const auto& flags : std::vector<std::vector<std::string>>{{"--attn-dp-size", "2"},
             {"--attn-dp-size", "2", "--enable-dp-lm-head"}, {"--attn-dp-size", "4"},
             {"--attn-dp-size", "4", "--enable-dp-lm-head", "--enable-hierarchical-cache"},
             {"--attn-dp-size", "2", "--enable-hierarchical-cache"},
             {"--dp-size", "4", "--enable-dp-attention", "--enable-hierarchical-cache"}}) {
      v = v4_launch(flags);
      const auto& applied = v.applied_model_defaults.object();
      if (!v.speculative_algorithm.empty() || v.speculative_num_draft_tokens != 0 ||
          applied.contains("--speculative-algorithm") || applied.contains("--speculative-num-draft-tokens") ||
          v.max_running_requests != 64 || !applied.contains("--max-running-requests"))
        throw std::runtime_error("catalog DSpark not withdrawn under attention DP");
    }
    try {
      (void)v4_launch({"--attn-dp-size", "2", "--enable-hierarchical-cache", "--speculative-algorithm", "DSPARK"});
      throw std::logic_error("explicit DSpark with attention DP accepted");
    } catch (const std::invalid_argument& e) {
      if (std::string(e.what()).find("attention data parallel implementation of --speculative-algorithm dspark") == std::string::npos)
        throw std::runtime_error(std::string("explicit DSpark rejected for another reason: ") + e.what());
    }
    v = v4_launch({"--attn-dp-size", "4", "--enable-dp-lm-head"});
    if (v.speculative_algorithm != "dspark" || v.speculative_num_draft_tokens != 4 ||
        !v.applied_model_defaults.object().contains("--speculative-algorithm"))
      throw std::runtime_error("catalog DSpark withdrawn on the served DP4 layout");
    try {
      (void)v4_launch({"--attn-dp-size", "2", "--enable-dp-lm-head", "--speculative-algorithm", "DSPARK"});
      throw std::logic_error("explicit DSpark with attention TP 2 accepted");
    } catch (const std::invalid_argument& e) {
      if (std::string(e.what()).find("requires attn_tp == 1") == std::string::npos)
        throw std::runtime_error(std::string("explicit DSpark DP2 rejected for another reason: ") + e.what());
    }
    std::cout << "catalog speculation: plain and DP4 on, unserved DP layouts withdrawn, explicit rejected pass\n";
    // A catalog prefill delayer never makes a launch fail: it stays on only
    // with speculation under attention DP and is withdrawn on every other
    // layout of the same entry; --disable-prefill-delayer overrides it.
    std::ofstream(v4 / "catalog/fixture.json") << R"({"schema_version":1,"entries":[{"id":"delayer","architecture":"DeepseekV4ForCausalLM","values":{"--speculative-algorithm":"DSPARK","--speculative-num-draft-tokens":4,"--enable-prefill-delayer":true,"--prefill-delayer-max-wait-ms":10},"reason":"CPU prefill delayer default test"}]})";
    const std::string delayer = "--enable-prefill-delayer";
    v = v4_launch({"--attn-dp-size", "4", "--enable-dp-lm-head"});
    if (!v.enable_prefill_delayer || v.prefill_delayer_max_wait_ms != 10.0 ||
        !v.applied_model_defaults.object().contains(delayer))
      throw std::runtime_error("catalog prefill delayer not applied with speculation under attention DP");
    for (const auto& flags : std::vector<std::vector<std::string>>{{},
             {"--attn-dp-size", "2"}, {"--attn-dp-size", "4"},
             {"--attn-dp-size", "4", "--enable-dp-lm-head", "--disable-prefill-delayer"},
             {"--attn-dp-size", "4", "--enable-dp-lm-head", "--disable-model-defaults"}}) {
      v = v4_launch(flags);
      if (v.enable_prefill_delayer || v.applied_model_defaults.object().contains(delayer))
        throw std::runtime_error("catalog prefill delayer not withdrawn or overridden");
    }
    try {
      (void)v4_launch({delayer});
      throw std::logic_error("explicit prefill delayer without attention DP accepted");
    } catch (const std::invalid_argument&) {}
    std::cout << "catalog prefill delayer: speculative DP on, other layouts withdrawn, explicit rejected pass\n";
  } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
