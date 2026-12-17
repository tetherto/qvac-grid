// --speculative-adaptive resolution: defaults, refusals and the wire.
#include "qvac_grid/entrypoints/server_args.h"
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <unistd.h>
using namespace qvac_grid;
int main() {
  const auto dir = std::filesystem::temp_directory_path() / ("qvac-grid-adaptive-args-" + std::to_string(getpid()));
  std::filesystem::create_directories(dir);
  struct Cleanup { std::filesystem::path p; ~Cleanup() { std::filesystem::remove_all(p); } } cleanup{dir};
  std::ofstream(dir / "config.json") << R"({"model_type":"test","architectures":[],"max_position_embeddings":128,"dspark_block_size":5})";
  std::ofstream(dir / "adaptive.json") << R"({"1":{"candidate_steps":[2,4]},"8":{"candidate_steps":[1]}})";
  const auto require = [](bool b, const char* what) { if (!b) throw std::runtime_error(what); };
  const auto make = [&](std::string algorithm) {
    ServerArgs a; a.model_path = dir; a.speculative_algorithm = std::move(algorithm);
    a.speculative_adaptive = true; return a;
  };
  // Defaults: candidates [0,1,3,5,7], middle step 3, topk 1, draft 4.
  auto a = make("NEXTN"); resolve_server_args(a);
  require(a.speculative_adaptive && a.speculative_num_steps == 3 && a.speculative_eagle_topk == 1 &&
          a.speculative_num_draft_tokens == 4, "default adaptive resolution");
  a = make("NEXTN"); a.speculative_adaptive_policy = "cost";
  bool cost_rejected = false;
  try { resolve_server_args(a); }
  catch (const std::invalid_argument& e) {
    cost_rejected = std::string(e.what()).find("--enable-deterministic-inference") != std::string::npos;
  }
  require(cost_rejected, "cost policy accepted shape-dependent target arithmetic");
  a = make("NEXTN"); a.speculative_adaptive_policy = "cost";
  a.enable_deterministic_inference = true; resolve_server_args(a);
  require(a.speculative_adaptive && a.speculative_adaptive_policy == "cost" &&
          a.speculative_num_steps == 3, "deterministic cost policy rejected");
  a = make("EAGLE"); a.speculative_num_steps = 5; resolve_server_args(a);
  require(a.speculative_num_steps == 5 && a.speculative_num_draft_tokens == 6, "explicit step");
  // A config file: candidates [1,2,4], middle 2.
  a = make("EAGLE"); a.speculative_adaptive_config = dir / "adaptive.json"; resolve_server_args(a);
  require(a.speculative_num_steps == 2 && a.speculative_num_draft_tokens == 3, "config resolution");
  require(deserialize_server_args(serialize_server_args(a)).speculative_adaptive_config ==
          a.speculative_adaptive_config, "wire");
  // Unsupported algorithms and trees fall back to static parameters.
  bool rejected = false;
  a = make("DSPARK"); resolve_server_args(a);
  require(!a.speculative_adaptive && a.speculative_num_draft_tokens == 6, "DSpark refusal");
  a = make("DSPARK"); a.speculative_adaptive_policy = "cost";
  rejected = false;
  try { resolve_server_args(a); }
  catch (const std::invalid_argument& e) {
    rejected = std::string(e.what()).find("positive candidate_steps") != std::string::npos;
  }
  require(rejected, "DSpark silently accepted unsupported zero-draft states");
  std::ofstream(dir / "dspark-cost.json") << R"({"1":{"candidate_steps":[1,3,5,7]},"8":{"candidate_steps":[1,3]},"32":{"candidate_steps":[1]}})";
  a = make("DSPARK"); a.speculative_adaptive_policy = "cost";
  a.speculative_adaptive_config = dir / "dspark-cost.json";
  resolve_server_args(a);
  require(a.speculative_adaptive && a.speculative_num_draft_tokens == 6 &&
          a.speculative_num_steps == 1 && !a.enable_deterministic_inference,
          "native DSpark cost resolution changed fixed algorithm parameters");
  require(deserialize_server_args(serialize_server_args(a)).speculative_adaptive_policy == "cost",
          "DSpark cost wire");
  a.disable_decode_cuda_graph = true; rejected = false;
  try { resolve_server_args(a); } catch (const std::invalid_argument&) { rejected = true; }
  require(rejected, "DSpark cost accepted absent captured graphs");
  a = make("EAGLE"); a.speculative_num_steps = 3; a.speculative_eagle_topk = 4; a.speculative_num_draft_tokens = 8;
  resolve_server_args(a);
  require(!a.speculative_adaptive && a.speculative_num_draft_tokens == 8, "tree refusal");
  a = make(""); resolve_server_args(a); require(!a.speculative_adaptive, "no algorithm");
  // A step outside the candidates is rejected.
  rejected = false;
  a = make("EAGLE"); a.speculative_num_steps = 2;
  try { resolve_server_args(a); } catch (const std::invalid_argument&) { rejected = true; }
  require(rejected, "step outside candidates");
  std::cout << "adaptive default/explicit/config/wire/refusal args pass\n";
}
