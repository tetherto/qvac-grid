#include "qvac_grid/layers/attention/dsa_indexer_kernels.h"
#include "qvac_grid/kernels/topk_ops.h"
#include "qvac_grid/kernels/aot_kernel_package.h"
#include "qvac_grid/kernels/package_kernels.h"
#include "qvac_grid/model_loader/torch_checkpoint.h"
#include <ATen/cuda/CUDAGraph.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>

#include <algorithm>
#include <cstdlib>
#include <iostream>
#include <set>

using namespace qvac_grid;
int main(int argc, char** argv) {
  try {
    const auto* manifest = std::getenv("QVAC_GRID_TEST_DSA_MANIFEST");
    const bool unaligned_fixture = argc == 2 && std::string(argv[1]) == "--unaligned2048";
    const auto* dir = std::getenv(unaligned_fixture ? "QVAC_GRID_TEST_DSA_INDEXER_UNALIGNED_FIXTURE" : "QVAC_GRID_TEST_DSA_INDEXER_FIXTURE");
    if (!manifest || !dir) { std::cout << "QVAC_GRID_TEST_SKIPPED: DSA manifest and indexer fixture required\n"; return 77; }
    const c10::cuda::CUDAGuard guard(0);
    const at::Device device(at::kCUDA, 0);
    auto package = std::make_shared<AotKernelPackage>(KernelManifest::from_file(manifest), std::filesystem::path(manifest).parent_path());
    PackageKernels kernels(package, 0);
    TopkV2Ops topk_v2(*package, 0);
    TorchCheckpoint fixture(dir);
    int quant_count = 0, topk_count = 0, exact_rows = 0, spread_rows = 0, envelope_rows = 0, order_rows = 0;
    int outside_spread = 0;
    auto equal = [&](const at::Tensor& value, const at::Tensor& ref, const std::string& label) {
      if (value.sizes() != ref.sizes() || value.scalar_type() != ref.scalar_type() ||
          !at::equal(value.contiguous().view(at::kByte), ref.contiguous().view(at::kByte)))
        throw std::runtime_error("DSA indexer differs from pinned upstream: " + label);
    };
    for (; fixture.contains("quant" + std::to_string(quant_count) + ".meta"); ++quant_count) {
      const auto p = "quant" + std::to_string(quant_count) + ".";
      auto meta = fixture.load(p + "meta", at::kCPU);
      const auto* m = meta.const_data_ptr<std::int64_t>();
      auto x = fixture.load(p + "step0.x", device);
      auto check = [&](const auto& output, int step) {
        equal(output.first, fixture.load(p + "step" + std::to_string(step) + ".q", device), p + "query");
        equal(output.second, fixture.load(p + "step" + std::to_string(step) + ".scale", device), p + "scale");
      };
      check(dsa_indexer_act_quant(kernels, x, m[0], m[1]), 0);
      const c10::cuda::CUDAStreamGuard capture_guard(c10::cuda::getStreamFromPool(false, 0));
      cudaDeviceSynchronize();
      std::pair<at::Tensor, at::Tensor> output;
      at::cuda::CUDAGraph graph;
      graph.capture_begin(at::cuda::graph_pool_handle(), cudaStreamCaptureModeThreadLocal);
      output = dsa_indexer_act_quant(kernels, x, m[0], m[1]); graph.capture_end();
      x.copy_(fixture.load(p + "step1.x", device)); graph.replay(); check(output, 1);
    }
    for (; fixture.contains("topk" + std::to_string(topk_count) + ".meta"); ++topk_count) {
      const auto p = "topk" + std::to_string(topk_count) + ".";
      const auto get = [&](const std::string& name) { return fixture.load(p + name, device); };
      const auto maybe = [&](const std::string& name) { return fixture.contains(p + name) ? get(name) : at::Tensor(); };
      auto meta = fixture.load(p + "meta", at::kCPU);
      const auto* m = meta.const_data_ptr<std::int64_t>();
      const auto pool = m[0], topk = m[1], repeats = m[3];
      auto lengths = get("lengths"), initial = get("step0.score");
      auto score = at::empty({initial.size(0), m[4]}, initial.options()).narrow(1, 0, initial.size(1));
      score.copy_(initial);
      DsaTopkMapping mapping{maybe("page_table"), maybe("topk_offsets"), maybe("row_starts"),
          maybe("seq_lens"), maybe("page_table_row_index"), m[2]};
      mapping.topk_v2_plan = maybe("topk_v2_plan");
      auto check = [&](const at::Tensor& output, int step) {
        std::vector<at::Tensor> refs;
        for (int r = 0; r < repeats; ++r) refs.push_back(get("step" + std::to_string(step) + ".ref" + std::to_string(r)).cpu());
        // Per-token selection counts over `runs` reference calls, recorded
        // where the reference membership varies (tied scores admitted in atomic
        // order).
        const auto counts = maybe("step" + std::to_string(step) + ".counts");
        const auto runs = counts.defined() ? get("step" + std::to_string(step) + ".runs").cpu().item<std::int64_t>() : 0;
        const auto host_counts = counts.defined() ? counts.cpu() : at::Tensor();
        auto actual = output.cpu();
        if (actual.sizes() != refs.front().sizes() || actual.scalar_type() != at::kInt)
          throw std::runtime_error("DSA top-k result shape/dtype mismatch");
        const auto lens = lengths.cpu();
        for (std::int64_t row = 0; row < actual.size(0); ++row) {
          // Selection above the group budget emits atomic, unordered indices;
          // five identical samples cannot prove deterministic ordering. Below
          // that budget the reference emits every history token in fixed order.
          const bool stable = row >= lens.numel() || lens[row].item<std::int32_t>() <= topk / pool;
          if (stable) {
            if (!at::equal(actual[row], refs.front()[row])) {
              auto different = at::nonzero(actual[row] != refs.front()[row]).flatten();
              const auto first = different[0].item<std::int64_t>();
              std::cerr << p << "step=" << step << " row=" << row << " first=" << first
                        << " actual=" << actual[row][first].item<std::int32_t>()
                        << " expected=" << refs.front()[row][first].item<std::int32_t>()
                        << " differences=" << different.numel() << " sorted_equal="
                        << at::equal(std::get<0>(actual[row].sort()), std::get<0>(refs.front()[row].sort())) << '\n';
            }
            equal(actual[row], refs.front()[row], p + "stable row"); ++exact_rows; continue;
          }
          ++spread_rows;
          order_rows += !at::equal(actual[row], refs.front()[row]);
          const auto history = std::min<std::int64_t>(topk, lens[row].item<std::int32_t>() * pool);
          auto values = [](const at::Tensor& t, std::int64_t n) {
            std::set<std::int32_t> v; const auto* ptr = t.const_data_ptr<std::int32_t>();
            for (std::int64_t i = 0; i < n; ++i) v.insert(ptr[i]); return v;
          };
          const auto selected = values(actual[row], history);
          if (selected.size() != history || selected.count(-1)) throw std::runtime_error("DSA top-k duplicate or invalid history token");
          // Native's membership must lie inside the reference's per-token
          // envelope: only tokens some reference call selected, and every token
          // all of them selected. Without recorded counts every reference call
          // agreed.
          int never = 0, missed = 0;
          if (counts.defined()) {
            ++envelope_rows;
            const auto row_counts = host_counts[row];
            const auto* c = row_counts.const_data_ptr<std::int32_t>();
            const auto size = row_counts.numel();
            for (auto token : selected) never += token >= size || c[token] == 0;
            for (std::int64_t token = 0; token < size; ++token) missed += c[token] == runs && !selected.count(token);
          } else {
            const auto expected = values(refs.front()[row], history);
            for (const auto& ref : refs)
              if (values(ref[row], history) != expected)
                throw std::runtime_error("upstream membership varies without recorded run counts: " + p);
            for (auto token : selected) never += !expected.count(token);
          }
          if (never || missed) {
            std::cerr << "OUTSIDE_ENVELOPE " << p << "step=" << step << " row=" << row
                      << " never_selected_upstream=" << never << " always_selected_upstream_missing=" << missed
                      << " upstream_runs=" << (counts.defined() ? runs : repeats) << '\n';
            ++outside_spread;
          }
          for (const auto& ref : refs)
            equal(actual[row].slice(0, history), ref[row].slice(0, history), p + "tail/padding");
        }
      };
      check(dsa_kpool_topk(kernels, topk_v2, score, lengths, pool, topk, mapping), 0);
      const c10::cuda::CUDAStreamGuard capture_guard(c10::cuda::getStreamFromPool(false, 0));
      cudaDeviceSynchronize();
      at::Tensor output;
      at::cuda::CUDAGraph graph;
      graph.capture_begin(at::cuda::graph_pool_handle(), cudaStreamCaptureModeThreadLocal);
      output = dsa_kpool_topk(kernels, topk_v2, score, lengths, pool, topk, mapping); graph.capture_end();
      score.copy_(get("step1.score")); graph.replay(); check(output, 1);
      score.copy_(get("step0.score")); graph.replay(); check(output, 0);
    }
    if (!topk_count) throw std::runtime_error("empty DSA indexer fixture");
    std::cout << "PASS " << quant_count << " byte-exact quantization cases with graph replay; " << topk_count
              << " pooled top-k cases with two graph replays; rows: " << exact_rows << " raw exact, " << spread_rows
              << " membership checks (" << envelope_rows << " against recorded upstream tie envelopes, " << order_rows
              << " raw-order differences); tail/padding exact\n";
    if (outside_spread) std::cerr << "FAIL " << outside_spread << " memberships outside upstream's recorded envelope\n";
    return outside_spread ? 1 : 0;
  } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
