#include "qvac_grid/entrypoints/server_args.h"
#include <iostream>
#include <stdexcept>

int main(int argc, char** argv) {
  try {
    const bool resolve_names = argc > 1 && std::string_view(argv[1]) == "--resolve-cli";
    if (resolve_names) { --argc; ++argv; }
    auto args = qvac_grid::parse_server_args(argc, argv);
    if (resolve_names) qvac_grid::resolve_server_arg_names(args);
    // Exercise values that CLI parsing alone cannot produce, including
    // package metadata, optional values and precision-sensitive fractions.
    args.kernel_paths = {{"kernel", "path with spaces/\"quotes\""}};
    args.prefill_cuda_graph_bs = {1, 17, 8192};
    args.requested_max_running_requests = 19;
    const auto wire = qvac_grid::serialize_server_args(args);
    const auto copy = qvac_grid::deserialize_server_args(wire);
    if (qvac_grid::serialize_server_args(copy) != wire)
      throw std::runtime_error("ServerArgs did not survive rank transport");
    if(args.mm_process_config.is_object()) {
      // Float/int distinctions affect multimodal artifact fingerprints.
      const auto original=qvac_grid::json::parse("{\"image\":{\"x\":1.0,\"y\":-0.0,\"z\":1}}");
      auto typed=args;typed.mm_process_config=original;
      auto transported=qvac_grid::deserialize_server_args(qvac_grid::serialize_server_args(typed));
      const auto& image=transported.mm_process_config.at("image");
      if(image.at("x").is_integer_literal() || image.at("y").is_integer_literal() || !image.at("z").is_integer_literal())
        throw std::runtime_error("rank transport changed typed processor options");
    }
    auto schedule = qvac_grid::schedule_arguments(copy);
    auto reapplied = copy;
    qvac_grid::apply_schedule_arguments(reapplied, schedule);
    if (qvac_grid::serialize_server_args(reapplied) != wire)
      throw std::runtime_error("scheduler projection changed ServerArgs");
    bool rejected = false;
    try { (void)qvac_grid::deserialize_server_args("{}"); }
    catch (const std::exception&) { rejected = true; }
    if (!rejected) throw std::runtime_error("missing wire fields accepted");
    std::cout << wire << '\n';
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 2;
  }
}
