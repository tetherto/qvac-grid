#include "qvac_grid/entrypoints/server_args.h"

#include <filesystem>
#include <fstream>
#include <iostream>
#include <unistd.h>

int main() {
  using namespace qvac_grid;
  const auto directory = std::filesystem::current_path() /
      ("ngram-resolution-" + std::to_string(getpid()));
  std::filesystem::create_directories(directory);
  struct Cleanup {
    std::filesystem::path path;
    ~Cleanup() { std::filesystem::remove_all(path); }
  } cleanup{directory};
  std::ofstream(directory / "config.json") <<
      R"({"model_type":"test","architectures":[],"max_position_embeddings":128})";
  try {
    const auto make = [&] {
      ServerArgs args;
      args.model_path = args.artifact_directory = directory;
      args.disable_model_defaults = true;
      args.speculative_algorithm = "nGrAm";
      return args;
    };
    const auto require = [](bool condition, const char* message) {
      if (!condition) throw std::runtime_error(message);
    };
    auto args = make();
    args.enable_mixed_chunk = true;
    args.speculative_adaptive = true;
    args.speculative_adaptive_config = directory / "unused-config.json";
    // NGRAM adaptive is disabled before this nonexistent file is read. The
    // cost policy must also become inert after that decision.
    args.speculative_adaptive_policy = "cost";
    args.speculative_draft_model_path = directory / "unused-draft";
    resolve_server_args(args);
    require(args.speculative_algorithm == "NGRAM" && !args.speculative_adaptive &&
        !args.enable_mixed_chunk && args.speculative_num_draft_tokens == 12 &&
        args.speculative_eagle_topk == 10 && args.speculative_num_steps == 1 &&
        args.max_running_requests == 48 && !args.max_running_requests_unresolved,
        "NGRAM full resolution/adaptive ordering");
    const auto copy = deserialize_server_args(serialize_server_args(args));
    require(copy.speculative_algorithm == "NGRAM" &&
        copy.speculative_draft_model_path == args.speculative_draft_model_path,
        "NGRAM full resolution rank wire");
    args = make();
    args.max_running_requests = 9;
    args.max_running_requests_explicit = true;
    args.explicit_server_options = {"--speculative-num-steps"};
    args.speculative_num_draft_tokens = 24;
    args.speculative_num_steps = 0;
    args.speculative_ngram_max_bfs_breadth = 4;
    args.speculative_eagle_topk = 7;
    resolve_server_args(args);
    require(args.max_running_requests == 9 && args.speculative_num_steps == 0 &&
        args.speculative_eagle_topk == 4 && args.speculative_num_draft_tokens == 24,
        "NGRAM explicit limits/zero steps/topk precedence");
    args.speculative_num_steps = -4;
    require(make_runtime_context(args).speculative_num_steps == -4,
        "runtime context truncated NGRAM integer configuration");
    args = make();
    args.speculative_algorithm = "none";
    resolve_server_args(args);
    require(args.max_running_requests_unresolved && args.max_running_requests == 256 &&
        args.speculative_num_steps == 0 && args.speculative_eagle_topk == 0 &&
        args.speculative_num_draft_tokens == 0, "feature-off resolution changed");
    std::cout << "NGRAM full resolution, adaptive ordering, rank wire and feature-off pass\n";
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
