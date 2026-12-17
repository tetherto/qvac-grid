#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string_view>
#include <vector>

#include "qvac_grid/model_executor/decode_graph_schedule.h"

namespace {

void require(bool condition, const char* message) {
  if (!condition) throw std::runtime_error(message);
}

}  // namespace

int main(int argc, char** argv) {
  try {
    using qvac_grid::generate_decode_cuda_graph_batch_sizes;
    using qvac_grid::get_batch_sizes_to_capture;
    using qvac_grid::parse_cuda_graph_batch_sizes;
    using qvac_grid::resolve_decode_cuda_graph_config;
    const auto maximum_of = [](std::int64_t hardware, std::uint64_t running,
                               std::string_view configured) {
      std::optional<std::int64_t> limit;
      if (running > 0) limit = static_cast<std::int64_t>(running);
      return resolve_decode_cuda_graph_config({
          .tier_max_bs = hardware, .max_running_requests = limit,
          .bs = parse_cuda_graph_batch_sizes(configured)}).max_bs;
    };
    if (argc == 2 && std::string_view(argv[1]) == "--dump-defaults") {
      for (const std::int64_t hardware : {8, 32, 48, 160, 256, 512})
        for (const std::uint64_t running : {0, 1, 7, 16, 64, 256, 1024})
          for (const std::string_view configured : {"", "1,2,4", "1,8,32,512"})
            std::cout << '[' << hardware << ',' << running << ",\"" << configured
                      << "\"," << maximum_of(hardware, running, configured) << "]\n";
      return 0;
    }
    if (argc == 2 && std::string_view(argv[1]) == "--dump-alignment") {
      for (int alignment : {1, 2, 4, 8})
        for (int pool : {1, 2, 3, 7, 8, 9, 15, 32})
          for (const auto csv : {"1,2,4,8,16", "3,5,9", "2,6,10,18", "1"})
            for (int width : {1, 2, 3, 4, 6, 8}) {
              std::cout << '[' << alignment << ',' << pool << ',' << width << ",\"" << csv << "\",";
              try {
                const auto values = get_batch_sizes_to_capture(parse_cuda_graph_batch_sizes(csv), pool, alignment, width);
                std::cout << '[';
                for (std::size_t i = 0; i < values.size(); ++i) std::cout << (i ? "," : "") << values[i];
                std::cout << ']';
              } catch (const std::invalid_argument&) { std::cout << "null"; }
              std::cout << "]\n";
            }
      return 0;
    }
    require(maximum_of(256, 16, "") == 16,
            "hardware graph default must be capped before memory sizing");
    require(maximum_of(8, 16, "") == 8 && maximum_of(256, 0, "") == 256,
            "running limit must not extend the hardware default");
    require(maximum_of(256, 16, "1,8,32") == 32,
            "explicit graph buckets must set the memory-sizing maximum before pool filtering");
    require(resolve_decode_cuda_graph_config({.tier_max_bs = 256, .max_running_requests = 4,
                                              .max_bs = 20}).max_bs == 20,
            "an explicit max_bs must not be capped by the running limit");
    if (argc == 2 && std::string_view(argv[1]) == "--dump") {
      for (std::int64_t maximum = 1; maximum <= 1024; ++maximum) {
        for (const bool speculative : {false, true}) {
          for (const bool no_padding : {false, true}) {
            const auto sizes = generate_decode_cuda_graph_batch_sizes(
                maximum, speculative, no_padding);
            std::cout << '[' << maximum << ',' << speculative << ','
                      << no_padding << ",[";
            for (std::size_t i = 0; i < sizes.size(); ++i)
              std::cout << (i ? "," : "") << sizes[i];
            std::cout << "]]\n";
          }
        }
      }
      return 0;
    }
    std::size_t pool_cases = 0;
    for (std::int64_t maximum = 1; maximum <= 1024; ++maximum) {
      for (const bool speculative : {false, true}) {
        const auto generated =
            generate_decode_cuda_graph_batch_sizes(maximum, speculative);
        for (const auto pool : {std::int64_t{1}, maximum / 2 + 1,
                                maximum, maximum + 1}) {
          std::vector<std::int64_t> expected;
          for (const auto size : generated)
            if (size <= pool) expected.push_back(size);
          if (generated.back() > pool &&
              (expected.empty() || expected.back() != pool)) expected.push_back(pool);
          require(get_batch_sizes_to_capture(generated, pool) == expected,
                  "request-pool filtering differs from upstream");
          ++pool_cases;
        }
        const auto dense =
            generate_decode_cuda_graph_batch_sizes(maximum, speculative, true);
        require(dense.size() == static_cast<std::size_t>(maximum),
                "no-padding schedule is not dense");
        for (std::int64_t i = 0; i < maximum; ++i)
          require(dense[static_cast<std::size_t>(i)] == i + 1,
                  "no-padding schedule missed a size");
      }
    }
    require(get_batch_sizes_to_capture({1, 2, 3, 4, 5, 6, 7, 8}, 4) ==
                std::vector<std::int64_t>({1, 2, 3, 4}),
            "buckets were not clamped to the request pool");
    require(get_batch_sizes_to_capture({1, 2, 4, 8}, 6) ==
                std::vector<std::int64_t>({1, 2, 4, 6}),
            "the request-pool maximum was not retained");
    require(get_batch_sizes_to_capture({1, 2, 4, 8}, 4, 2, 4) ==
                std::vector<std::int64_t>({1, 2, 4}) &&
            get_batch_sizes_to_capture({1, 2, 4, 8}, 4, 2) ==
                std::vector<std::int64_t>({2, 4}),
            "DP target verify and draft need their respective capture widths");
    require(get_batch_sizes_to_capture({8, 2, 4}, 16) ==
                std::vector<std::int64_t>({2, 4, 8}),
            "an explicit list without size 1 must be kept, sorted");
    require(get_batch_sizes_to_capture({3, 9}, 2) == std::vector<std::int64_t>({2}),
            "a pool below every bucket must capture the pool size");
    require(qvac_grid::pad_decode_graph_batch(3, {1, 2, 4, 6}) == 4 &&
                qvac_grid::pad_decode_graph_batch(7, {1, 2, 4, 6}) == 0,
            "decode graph padding differs from the capture schedule");
    require(qvac_grid::resolve_prefill_cuda_graph_bs(std::nullopt, 16384, true, std::nullopt)
                    .back() == 8192 &&
                qvac_grid::resolve_prefill_cuda_graph_bs(std::nullopt, -1, false, std::nullopt)
                    .empty() &&
                qvac_grid::resolve_prefill_cuda_graph_bs(std::nullopt, 8192, false, 2000)
                    .back() == 1792 &&
                qvac_grid::resolve_prefill_cuda_graph_bs(1000, 8192, false, 500).back() == 960,
            "prefill graph sizes differ from memory_hook");
    std::cout << "explicit_list_without_one=true\n"
              << "resolved_maximum_retained=true\n"
              << "upstream_pool_cases=" << pool_cases << "\n"
              << "status=pass\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
