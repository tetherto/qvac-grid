// FlashInfer all-reduce one-shot rule and the per-GPU limit from a package's
// flashinfer_allreduce data file. CPU only.

#include "qvac_grid/distributed/flashinfer_allreduce_tuning.h"

#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using qvac_grid::flashinfer_allreduce_custom_first_bytes;
using qvac_grid::flashinfer_allreduce_oneshot_max_comm_mib;
using qvac_grid::flashinfer_use_oneshot;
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

json::Value read(const char* path) {
  std::ifstream input(path);
  if (!input) throw std::runtime_error(std::string("cannot read ") + path);
  std::stringstream text;
  text << input.rdbuf();
  return parse(text.str());
}

}  // namespace

int main() {
  try {
    // FlashInfer's B200-tuned limits: 42 MiB at 8 ranks, 64 at 4, 512 at 2.
    expect(flashinfer_use_oneshot(268, 5120, 8), "TP8 268 tokens one-shot");
    expect(!flashinfer_use_oneshot(269, 5120, 8), "TP8 269 tokens two-shot");
    expect(flashinfer_use_oneshot(1024, 4096, 4), "TP4 1024 tokens one-shot");
    expect(!flashinfer_use_oneshot(1025, 4096, 4), "TP4 1025 tokens two-shot");
    expect(flashinfer_use_oneshot(4096, 4096, 2), "TP2 4096 tokens one-shot");
    expect_throws([] { (void)flashinfer_use_oneshot(16, 4096, 3); }, "world size 3");

    // A package limit replaces the threshold: 8 MiB at TP8 is 51.2 tokens of
    // hidden 5120 (163840 bytes each).
    expect(flashinfer_use_oneshot(51, 5120, 8, 8.0), "TP8 limit 51 tokens one-shot");
    expect(!flashinfer_use_oneshot(52, 5120, 8, 8.0), "TP8 limit 52 tokens two-shot");
    expect(!flashinfer_use_oneshot(192, 5120, 8, 8.0), "TP8 limit 192 tokens two-shot");
    expect(flashinfer_use_oneshot(224, 4096, 4, 14.0), "TP4 limit 224 tokens one-shot");
    expect(!flashinfer_use_oneshot(225, 4096, 4, 14.0), "TP4 limit 225 tokens two-shot");
    // Two-shot needs more tokens than ranks: a limit that small keeps one-shot.
    expect(flashinfer_use_oneshot(8, 5120, 8, 0.001), "tiny limit at 8 tokens stays one-shot");
    expect(!flashinfer_use_oneshot(9, 5120, 8, 0.001), "tiny limit at 9 tokens two-shot");

    const std::string h100 = "NVIDIA H100 80GB HBM3";
    const json::Value table = read(QVAC_GRID_FLASHINFER_ALLREDUCE_TABLE);
    const std::vector<std::string> eight(8, h100), four(4, h100);
    expect(flashinfer_allreduce_oneshot_max_comm_mib(table, eight, 8) == 8.0, "H100 TP8 entry");
    expect(flashinfer_allreduce_oneshot_max_comm_mib(table, four, 4) == 14.0, "H100 TP4 entry");
    expect(!flashinfer_allreduce_oneshot_max_comm_mib(table, {h100, h100}, 2), "no TP2 entry");
    std::vector<std::string> mixed = eight;
    mixed.back() = "NVIDIA H100 PCIe";
    expect(!flashinfer_allreduce_oneshot_max_comm_mib(table, mixed, 8), "mixed devices");
    expect(!flashinfer_allreduce_oneshot_max_comm_mib(
               table, std::vector<std::string>(8, "NVIDIA H200"), 8),
           "other GPU");
    const json::Value tp4_package = read(QVAC_GRID_FLASHINFER_ALLREDUCE_TABLE_TP4);
    expect(flashinfer_allreduce_oneshot_max_comm_mib(tp4_package, eight, 8) == 8.0 &&
               flashinfer_allreduce_oneshot_max_comm_mib(tp4_package, four, 4) == 14.0,
           "both DeepSeek packages carry the same table");

    const auto bad = [](const std::string& entries, int version = 1) {
      return parse("{\"format_version\": " + std::to_string(version) +
                   ", \"all_reduce_oneshot_max_comm_mib\": [" + entries + "]}");
    };
    const std::string entry = "{\"device_name\": \"" + h100 +
                              "\", \"world_size\": 8, \"max_comm_mib\": 8}";
    expect_throws([&] { (void)flashinfer_allreduce_oneshot_max_comm_mib(bad(entry, 2), eight, 8); },
                  "format version");
    expect_throws([&] {
      (void)flashinfer_allreduce_oneshot_max_comm_mib(bad(entry + ", " + entry), eight, 8);
    }, "duplicate entry");
    expect_throws([&] {
      (void)flashinfer_allreduce_oneshot_max_comm_mib(
          bad("{\"device_name\": \"" + h100 + "\", \"world_size\": 8, \"max_comm_mib\": 0}"),
          eight, 8);
    }, "non-positive limit");
    expect_throws([&] {
      (void)flashinfer_allreduce_oneshot_max_comm_mib(
          bad("{\"device_name\": \"\", \"world_size\": 8, \"max_comm_mib\": 8}"), eight, 8);
    }, "empty device name");

    // The optional custom_all_reduce_first ranges.
    expect(!flashinfer_allreduce_custom_first_bytes(bad(entry), eight, 8), "no range list");
    const auto ranges = [&](const std::string& entries) {
      return parse("{\"format_version\": 1, \"all_reduce_oneshot_max_comm_mib\": [" + entry +
                   "], \"custom_all_reduce_first\": [" + entries + "]}");
    };
    const auto range = [&](int world, long long lo, long long hi) {
      return "{\"device_name\": \"" + h100 + "\", \"world_size\": " + std::to_string(world) +
             ", \"min_bytes\": " + std::to_string(lo) + ", \"max_bytes\": " + std::to_string(hi) +
             "}";
    };
    const json::Value two = ranges(range(8, 524288, 33554432) + ", " + range(4, 1, 16));
    const auto tp8 = flashinfer_allreduce_custom_first_bytes(two, eight, 8);
    expect(tp8 && tp8->min_bytes == 524288 && tp8->max_bytes == 33554432, "TP8 range");
    const auto tp4 = flashinfer_allreduce_custom_first_bytes(two, four, 4);
    expect(tp4 && tp4->min_bytes == 1 && tp4->max_bytes == 16, "TP4 range");
    expect(!flashinfer_allreduce_custom_first_bytes(two, mixed, 8), "mixed devices, no range");
    expect(!flashinfer_allreduce_custom_first_bytes(two, {h100, h100}, 2), "no TP2 range");
    expect_throws([&] {
      (void)flashinfer_allreduce_custom_first_bytes(ranges(range(8, 0, 16)), eight, 8);
    }, "zero min_bytes");
    expect_throws([&] {
      (void)flashinfer_allreduce_custom_first_bytes(ranges(range(8, 32, 16)), eight, 8);
    }, "max below min");
    expect_throws([&] {
      (void)flashinfer_allreduce_custom_first_bytes(
          ranges(range(8, 16, 32) + ", " + range(8, 64, 128)), eight, 8);
    }, "duplicate range");
    for (const char* path :
         {QVAC_GRID_FLASHINFER_ALLREDUCE_TABLE, QVAC_GRID_FLASHINFER_ALLREDUCE_TABLE_TP4})
      for (int world : {4, 8}) {
        const auto packaged = flashinfer_allreduce_custom_first_bytes(
            read(path), std::vector<std::string>(world, h100), world);
        expect(!packaged || packaged->min_bytes <= packaged->max_bytes, "packaged range");
      }
    // The V4.1 TP8 package puts the custom all-reduce first on 8 H100 80GB
    // ranks up to the SM90 TP8 custom all-reduce limit (7.5 MiB);
    // other world sizes and the V4 TP4 package keep FlashInfer first.
    const auto v41_tp8 = flashinfer_allreduce_custom_first_bytes(
        read(QVAC_GRID_FLASHINFER_ALLREDUCE_TABLE), eight, 8);
    expect(v41_tp8 && v41_tp8->min_bytes == 1 && v41_tp8->max_bytes == 7864320,
           "V4.1 TP8 custom-first range");
    expect(!flashinfer_allreduce_custom_first_bytes(read(QVAC_GRID_FLASHINFER_ALLREDUCE_TABLE),
                                                    four, 4),
           "V4.1 package, no TP4 range");
    expect(!flashinfer_allreduce_custom_first_bytes(
               read(QVAC_GRID_FLASHINFER_ALLREDUCE_TABLE_TP4), four, 4),
           "V4 TP4 package, no range");
  } catch (const std::exception& error) {
    std::cerr << "flashinfer_allreduce_tuning_smoke: " << error.what() << '\n';
    return 1;
  }
  std::cout << "flashinfer_allreduce_tuning_smoke: ok\n";
  return 0;
}
