// Every ServerArgs wire field survives both shared option projections.
#include "qvac_grid/managers/scheduler_options.h"
#include "qvac_grid/sampling/sampling_backend.h"

#include <algorithm>
#include <cctype>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {

std::string json_list(const std::vector<std::int64_t> &values) {
  std::string out = "[";
  for (std::size_t i = 0; i < values.size(); ++i)
    out += (i ? "," : "") + std::to_string(values[i]);
  return out + "]";
}

// --graph-resolution GPU_MIB USE_MLA POOL[,POOL...] SERVER-ARGS...
// prints the rank's resolved cuda_graph_config, the graph memory reserve and
// the captured decode sizes per request pool.
int graph_resolution(int argc, char **argv) {
  using namespace qvac_grid;
  const double gpu_mib = std::stod(argv[2]);
  const bool use_mla = std::string_view(argv[3]) == "1";
  const auto pools = parse_cuda_graph_batch_sizes(argv[4]);
  argv[4] = argv[0];
  auto args = parse_server_args(argc - 4, argv + 4);
  resolve_server_arg_names(args);
  args.requested_max_running_requests =
      args.max_running_requests_explicit
          ? std::optional<std::uint64_t>(args.max_running_requests)
          : std::nullopt;
  // The rank receives the frontend's arguments over the wire.
  args = deserialize_server_args(serialize_server_args(args));
  resolve_rank_scheduler_args(args, gpu_mib);
  const auto decode_bs = parse_cuda_graph_batch_sizes(args.cuda_graph_batch_sizes);
  const auto prefill_bs = prefill_cuda_graph_bs(args, use_mla);
  // default_mem_fraction_static's graph terms (reserve_for_graph_mb).
  const double decode_reserve =
      static_cast<double>(decode_cuda_graph_reserve_bs(args)) * 2;
  // The MLA reserve is fixed whenever the prefill phase is enabled.
  const double prefill_reserve = prefill_cuda_graph_disabled(args) ? 0.0
      : use_mla ? 1.5 * 1024 : static_cast<double>(prefill_bs.size()) * 8;
  std::cout << "{\"max_bs\":" << args.cuda_graph_max_bs
            << ",\"bs\":" << json_list(decode_bs)
            << ",\"chunked_prefill_size\":" << args.chunked_prefill_size
            << ",\"prefill_bs\":" << json_list(prefill_bs)
            << ",\"decode_reserve_mb\":" << decode_reserve
            << ",\"prefill_reserve_mb\":" << prefill_reserve << ",\"capture\":{";
  for (std::size_t i = 0; i < pools.size(); ++i)
    std::cout << (i ? "," : "") << '"' << pools[i] << "\":"
              << json_list(get_batch_sizes_to_capture(decode_bs, pools[i]));
  std::cout << "}}\n";
  return 0;
}

}  // namespace

int main(int argc, char **argv) {
  using namespace qvac_grid;
  try {
    if (argc > 4 && std::string_view(argv[1]) == "--graph-resolution")
      return graph_resolution(argc, argv);
    const bool resolve_names =
        argc > 1 && std::string_view(argv[1]) == "--resolve-cli";
    if (resolve_names) {
      --argc;
      ++argv;
    }
    auto args = parse_server_args(argc, argv);
    if (resolve_names)
      resolve_server_arg_names(args);
    args.requested_max_running_requests =
        args.max_running_requests_explicit
            ? std::optional<std::uint64_t>(args.max_running_requests)
            : std::nullopt;
    // make_runtime_context intentionally disables symmetric memory for the
    // deterministic multi-rank configuration before the process launch.
    if (args.enable_deterministic_inference && args.tp_size > 1)
      args.enable_torch_symm_mem = false;
    const auto expected = serialize_server_args(args);
    const auto context = make_runtime_context(args);
    const auto engine =
        make_scheduler_engine_options(context, "registry-selected");
    if (serialize_server_args(engine.server_args) != expected)
      throw std::runtime_error(
          "shared engine projection changed serialized ServerArgs");
    SchedulerProcessArguments process;
    process.server_args = deserialize_server_args(expected);
    process.rank = args.tp_size - 1;
    process.world_size = args.tp_size;
    process.device = args.base_gpu_id + process.rank;
    process.random_seed = args.random_seed.value_or(0);
    const auto loop = make_scheduler_loop_config(process);
    auto roundtrip = process.server_args;
    apply_schedule_arguments(roundtrip, loop.schedule);
    if (serialize_server_args(roundtrip) != expected ||
        loop.max_sequence_length != args.context_length ||
        loop.enable_radix_cache != !args.disable_radix_cache ||
        loop.mamba_track_interval != args.mamba_track_interval ||
        loop.chunked_prefill_size != args.chunked_prefill_size ||
        loop.tp_rank != process.rank || loop.tp_size != process.world_size ||
        loop.device != process.device ||
        loop.random_seed != process.random_seed ||
        loop.deterministic_inference != args.enable_deterministic_inference ||
        loop.hybrid_cache_checkpoints_level != args.hybrid_cache_checkpoints_level)
      throw std::runtime_error(
          "shared rank projection changed resolved arguments");
    // spec_utils.spec_prepare_for_decode: the DFLASH family (DFLASH, DSPARK)
    // adds SGLANG_OPT_SPEC_DECODE_HEADROOM_PAGES's default 2 pages to a
    // verify allocation (add_spec_decode_headroom_pages); EAGLE adds none.
    std::string algorithm = args.speculative_algorithm;
    std::transform(algorithm.begin(), algorithm.end(), algorithm.begin(),
                   [](unsigned char c) { return static_cast<char>(std::toupper(c)); });
    const std::int64_t headroom =
        algorithm == "DFLASH" || algorithm == "DSPARK" ? 2 : 0;
    if (loop.spec_decode_headroom_pages != headroom)
      throw std::runtime_error("speculative decode headroom pages " +
                               std::to_string(loop.spec_decode_headroom_pages) +
                               " for --speculative-algorithm '" +
                               args.speculative_algorithm + "', expected " +
                               std::to_string(headroom));
    std::cout << expected << '\n';
    return 0;
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 2;
  }
}
