// Launch resolution of --speculative-algorithm DFLASH through resolve_server_args:
// the DFLASH defaults, the draft-path and option acceptance only DFLASH has,
// and unchanged feature-off rejections.
#include "qvac_grid/entrypoints/server_args.h"
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>
#include <unistd.h>
using namespace qvac_grid;
int main() {
  const auto dir = std::filesystem::temp_directory_path() /
      ("qvac-grid-dflash-args-" + std::to_string(getpid()));
  const auto target = dir / "target", draft = dir / "draft";
  std::filesystem::create_directories(target);
  std::filesystem::create_directories(draft);
  struct Cleanup { std::filesystem::path p; ~Cleanup() { std::filesystem::remove_all(p); } } cleanup{dir};
  std::ofstream(target / "config.json") <<
      R"({"model_type":"test","architectures":[],"max_position_embeddings":128})";
  std::ofstream(draft / "config.json") << R"({"architectures":["DFlash2DraftModel"],
      "model_type":"qwen3","num_hidden_layers":2,"hidden_size":64,"num_attention_heads":4,
      "num_key_value_heads":2,"head_dim":16,"layer_types":["sliding_attention","sliding_attention"],
      "sliding_window":32,"dflash_config":{"block_size":8,"mask_token_id":5,
      "target_layer_ids":[1,2]}})";
  auto make = [&] {
    ServerArgs a;
    a.model_path = target;
    a.speculative_algorithm = "dflash";
    a.speculative_draft_model_path = draft;
    return a;
  };
  auto require = [](bool ok, const char* what) {
    if (!ok) throw std::runtime_error(std::string("DFLASH launch assertion: ") + what);
  };
  auto rejected = [](ServerArgs a) {
    try { resolve_server_args(a); } catch (const std::invalid_argument&) { return true; }
    return false;
  };
  auto a = make();
  resolve_server_args(a);
  require(a.speculative_algorithm == "DFLASH", "alias");
  require(a.speculative_num_draft_tokens == 8 && a.speculative_num_steps == 1 &&
      a.speculative_eagle_topk == 1, "block size from draft config, steps/topk one");
  require(a.speculative_draft_attention_backend == "flashinfer", "CUDA fallback draft backend");
  require(a.max_running_requests == 48, "unresolved request limit becomes 48");
  require(!a.speculative_dflash_draft_kv_ring, "GQA draft keeps the ring off");
  a = make();
  a.attention_backend = "fa3";
  a.speculative_num_draft_tokens = 16;
  a.speculative_use_block_verification = true;
  resolve_server_args(a);
  require(a.speculative_draft_attention_backend == "fa3", "target prefill backend selects draft backend");
  require(a.speculative_num_draft_tokens == 16, "explicit draft tokens win over the checkpoint");
  const auto wired = deserialize_server_args(serialize_server_args(a));
  require(wired.speculative_draft_model_path == a.speculative_draft_model_path &&
      wired.speculative_use_block_verification &&
      wired.speculative_draft_attention_backend == "fa3", "rank transport");
  a = make();
  a.speculative_dflash_block_size = 8;
  a.speculative_num_draft_tokens = 8;
  resolve_server_args(a);
  require(a.speculative_num_draft_tokens == 8, "matching block size");
  const std::function<void(ServerArgs&)> invalid[] = {
      [](ServerArgs& b) { b.speculative_dflash_block_size = 4; b.speculative_num_draft_tokens = 8; },
      [](ServerArgs& b) { b.speculative_dflash_block_size = 0; },
      [](ServerArgs& b) { b.speculative_draft_model_path.clear(); },
      [](ServerArgs& b) { b.pp_size = 2; },
      // Not attached natively: compact draft window and the MLA ring.
      [](ServerArgs& b) { b.speculative_draft_window_size = 64; },
      [](ServerArgs& b) { b.speculative_draft_sink_size = 1; },
      // FlashInfer draft pools still require compute dtype.
      [](ServerArgs& b) { b.kv_cache_dtype = "fp8_e4m3"; b.speculative_draft_attention_backend = "flashinfer"; },
      [](ServerArgs& b) { b.speculative_draft_kv_cache_dtype = "fp8_e5m2"; },
  };
  for (const auto& mutate : invalid) {
    auto b = make();
    mutate(b);
    require(rejected(b), "invalid DFLASH launch rejected");
  }
  // An explicit BF16 draft pool (or an fa4 draft) serves a quantized target KV.
  a = make();
  a.kv_cache_dtype = "fp8_e4m3";
  a.attention_backend = "fa3";
  resolve_server_args(a);
  a = make();
  a.kv_cache_dtype = "fp8_e4m3";
  a.attention_backend = "fa3";
  a.speculative_draft_kv_cache_dtype = "bf16";
  resolve_server_args(a);
  require(deserialize_server_args(serialize_server_args(a)).speculative_draft_kv_cache_dtype ==
      std::optional<std::string>("bf16"), "draft KV dtype rank transport");
  a = make();
  a.kv_cache_dtype = "fp8_e4m3";
  a.speculative_draft_attention_backend = "fa4";
  resolve_server_args(a);
  // Feature-off and other algorithms keep their previous rejections.
  for (const auto* algorithm : {"none", "EAGLE"}) {
    auto b = make();
    b.speculative_algorithm = algorithm;
    b.speculative_draft_model_path.clear();
    b.speculative_dflash_block_size = 8;
    require(rejected(b), "DFLASH-only option rejected without DFLASH");
    b = make();
    b.speculative_algorithm = algorithm;
    require(rejected(b), "distinct draft path rejected without DFLASH");
    b = make();
    b.speculative_algorithm = algorithm;
    b.speculative_draft_model_path.clear();
    b.speculative_draft_kv_cache_dtype = "bf16";
    require(rejected(b), "draft KV dtype rejected without DFLASH");
  }
  std::cout << "DFLASH launch defaults/backends/transport/rejections pass\n";
}
