// Marlin MoE block_size_m: the occupancy heuristic and the token ranges a
// package's marlin_moe data file may set in its place. CPU only.

#include "qvac_grid/layers/moe/marlin_runner.h"

#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using qvac_grid::MarlinBlockSizeRange;
using qvac_grid::marlin_moe_block_size;
using qvac_grid::marlin_moe_block_size_ranges;
namespace json = qvac_grid::json;

void expect(bool condition, const std::string& what) {
  if (!condition) throw std::runtime_error("check failed: " + what);
}

template <typename F>
void expect_throws(F&& call, const std::string& what) {
  try {
    call();
  } catch (const std::exception&) {
    return;
  }
  throw std::runtime_error("expected an exception: " + what);
}

json::Value parse(const std::string& text) { return json::Parser(text).parse(); }

[[maybe_unused]] json::Value read_json(const char* path) {
  std::ifstream input(path);
  if (!input) throw std::runtime_error(std::string("cannot read ") + path);
  std::stringstream text;
  text << input.rdbuf();
  return parse(text.str());
}

}  // namespace

int main() {
  try {
    const std::vector<MarlinBlockSizeRange> none;
    // Heuristic: first block with tokens * top_k / experts / block < 0.9.
    // 384 experts, top-6: 8 up to 460 tokens, 16 from 461.
    expect(marlin_moe_block_size(1, 6, 384, 5120, 320, none) == 8, "decode block 8");
    expect(marlin_moe_block_size(384, 6, 384, 5120, 320, none) == 8, "384 rows block 8");
    expect(marlin_moe_block_size(460, 6, 384, 5120, 320, none) == 8, "460 rows block 8");
    expect(marlin_moe_block_size(461, 6, 384, 5120, 320, none) == 16, "461 rows block 16");
    expect(marlin_moe_block_size(1000, 6, 384, 5120, 320, none) == 32, "1000 rows block 32");
    // No candidate qualifies: the loop ends on 64.
    expect(marlin_moe_block_size(4096, 6, 384, 5120, 320, none) == 64, "prefill block 64");
    expect(marlin_moe_block_size(256, 8, 256, 4096, 512, none) == 16, "256 experts top-8");

    const std::string h100 = "NVIDIA H100 80GB HBM3";
    const auto entry = [&](const std::string& device, long long lo, long long hi, int block,
                           int experts = 384) {
      return "{\"device_name\": \"" + device + "\", \"num_experts\": " +
             std::to_string(experts) +
             ", \"top_k\": 6, \"hidden_size\": 5120, \"intermediate_size\": 320, "
             "\"min_tokens\": " +
             std::to_string(lo) + ", \"max_tokens\": " + std::to_string(hi) +
             ", \"block_size_m\": " + std::to_string(block) + "}";
    };
    const auto table = [](const std::string& entries, int version = 1) {
      return parse("{\"format_version\": " + std::to_string(version) +
                   ", \"block_size_m\": [" + entries + "]}");
    };
    const json::Value two = table(entry(h100, 96, 460, 16) + ", " + entry(h100, 1, 95, 8) +
                                  ", " + entry("NVIDIA H200", 96, 460, 32) + ", " +
                                  entry(h100, 96, 460, 32, 256));
    const auto ranges = marlin_moe_block_size_ranges(two, h100);
    expect(ranges.size() == 3, "three H100 entries");
    expect(marlin_moe_block_size(95, 6, 384, 5120, 320, ranges) == 8, "below the range");
    expect(marlin_moe_block_size(96, 6, 384, 5120, 320, ranges) == 16, "range start");
    expect(marlin_moe_block_size(384, 6, 384, 5120, 320, ranges) == 16, "384 rows in range");
    expect(marlin_moe_block_size(460, 6, 384, 5120, 320, ranges) == 16, "range end");
    expect(marlin_moe_block_size(461, 6, 384, 5120, 320, ranges) == 16, "heuristic after");
    expect(marlin_moe_block_size(2000, 6, 384, 5120, 320, ranges) == 48, "heuristic prefill");
    expect(marlin_moe_block_size(384, 6, 384, 5120, 288, ranges) == 8, "other intermediate");
    expect(marlin_moe_block_size(384, 6, 384, 4096, 320, ranges) == 8, "other hidden");
    // 384 * 8 / 384 / 8 = 1.0: the heuristic moves to 16 for top-8.
    expect(marlin_moe_block_size(384, 8, 384, 5120, 320, ranges) == 16, "other top-k");
    expect(marlin_moe_block_size(300, 8, 384, 5120, 320, ranges) == 8, "other top-k, 300 rows");
    expect(marlin_moe_block_size(384, 6, 256, 5120, 320, ranges) == 32, "256-expert entry");
    expect(marlin_moe_block_size_ranges(two, "NVIDIA H100 PCIe").empty(), "other GPU");
    expect(marlin_moe_block_size_ranges(two, "NVIDIA H200").size() == 1, "H200 entry");
    expect(marlin_moe_block_size_ranges(table(""), h100).empty(), "empty table");

    expect_throws([&] { (void)marlin_moe_block_size_ranges(table(entry(h100, 1, 8, 8), 2), h100); },
                  "format version");
    expect_throws([&] { (void)marlin_moe_block_size_ranges(table(entry(h100, 1, 8, 24)), h100); },
                  "no Marlin tile of 24");
    expect_throws([&] { (void)marlin_moe_block_size_ranges(table(entry(h100, 0, 8, 8)), h100); },
                  "zero min_tokens");
    expect_throws([&] { (void)marlin_moe_block_size_ranges(table(entry(h100, 9, 8, 8)), h100); },
                  "max below min");
    expect_throws([&] { (void)marlin_moe_block_size_ranges(table(entry("", 1, 8, 8)), h100); },
                  "empty device name");
    expect_throws([&] {
      (void)marlin_moe_block_size_ranges(
          table(entry(h100, 1, 100, 8) + ", " + entry(h100, 100, 200, 16)), h100);
    }, "overlapping ranges");
    // Overlap on another GPU is still a malformed table.
    expect_throws([&] {
      (void)marlin_moe_block_size_ranges(
          table(entry("NVIDIA H200", 1, 100, 8) + ", " + entry("NVIDIA H200", 50, 60, 16)),
          h100);
    }, "overlapping ranges on another GPU");

#ifdef QVAC_GRID_MARLIN_MOE_TABLE
    const auto packaged = marlin_moe_block_size_ranges(read_json(QVAC_GRID_MARLIN_MOE_TABLE), h100);
    expect(!packaged.empty(), "packaged H100 entries");
    for (const auto& range : packaged)
      expect(marlin_moe_block_size(range.min_tokens, range.top_k, range.num_experts,
                                   range.hidden_size, range.intermediate_size, packaged) ==
                 range.block_size_m,
             "packaged range selects its block");
#endif
    std::cout << "marlin_moe_block_size_smoke passed\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
