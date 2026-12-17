#include "qvac_grid/entrypoints/server_args.h"
#include "qvac_grid/entrypoints/http_json.h"
#include "qvac_grid/speculative/ngram_config.h"

#include <iostream>

// Probe-only positional arguments supply resolved runtime device/DP-attention
// state without constructing a model or touching CUDA. All flags go through
// the production CLI parser and rank transport.
int main(int argc, char** argv) {
  try {
    if (argc < 3) throw std::invalid_argument("expected device|parse and DP-attention state");
    const std::string device = argv[1];
    const bool dp = std::string_view(argv[2]) == "1";
    argc -= 2;
    argv += 2;
    auto args = qvac_grid::parse_server_args(argc, argv);
    if (device != "parse") {
      args.max_running_requests_unresolved = !args.max_running_requests_explicit;
      qvac_grid::resolve_ngram_server_args(args, device, dp);
    }
    const auto wire = qvac_grid::serialize_server_args(args);
    const auto copy = qvac_grid::deserialize_server_args(wire);
    if (wire != qvac_grid::serialize_server_args(copy))
      throw std::runtime_error("NGRAM configuration changed during rank transport");
    auto reapplied = copy;
    qvac_grid::apply_schedule_arguments(reapplied, qvac_grid::schedule_arguments(copy));
    if (wire != qvac_grid::serialize_server_args(reapplied))
      throw std::runtime_error("scheduler projection changed NGRAM configuration");
    std::cout << "{\"wire\":" << wire << ",\"public\":"
              << qvac_grid::http_json::serialize_json(qvac_grid::resolved_server_args(copy)) << "}\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 2;
  }
}
