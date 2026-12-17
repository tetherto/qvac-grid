// planar_causal_conv against the Triton _causal_conv1d_fwd_kernel it replaces
// in the KDA prefill graph, both from the same package and launched as
// KDAPrefillGraphMetadata::forward launches them (Q, K and V planes out, the
// carried windows updated in place), on packed batches of a fixed token bucket:
// sequences of 1 to 4 tokens, around the 128-token tile and the 8-token Triton
// block, long ones, with and without a carried window, padded sequence rows and
// bucket tokens past the batch. Eagerly and replayed from a CUDA graph captured
// once per bucket with the batch plan refilled.
//
// Tolerance: the CUDA SiLU uses ex2.approx and rcp.approx, Triton its own exp
// and division, and the two may contract the fp32 window sum differently, so a
// BF16 output may differ from Triton's by one unit in the last place of the
// larger of the two values (BF16 ulp = 2^(floor(log2 |y|) - 7)), with 2^-16
// as the floor near zero where the fp32 sums can differ in sign. The carried
// windows are copies of input tokens: bit for bit, as are the tokens past the
// batch and the unused state slots (untouched by both).
#include "qvac_grid/layers/attention/kda_prefill_graph.h"
#include "qvac_grid/kernels/package_kernels.h"
#include "qvac_grid/kernels/tvm_ffi_call.h"
#include <ATen/ATen.h>
#include <ATen/CPUGeneratorImpl.h>
#include <ATen/cuda/CUDAGraph.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>
using namespace qvac_grid;
namespace {
std::int64_t cd(std::int64_t n, std::int64_t d) { return (n + d - 1) / d; }
std::int64_t pow2(std::int64_t n) { std::int64_t r = 1; while (r < n) r *= 2; return r; }
bool same_bytes(const at::Tensor& a, const at::Tensor& b) {
  return a.sizes() == b.sizes() && at::equal(a.contiguous().view(at::kShort), b.contiguous().view(at::kShort));
}
// Within one BF16 ulp of the larger magnitude (2^-16 at least); returns how
// many values differ at all.
std::int64_t require_ulp(const at::Tensor& got, const at::Tensor& want, const std::string& what) {
  const auto a = got.to(at::kFloat), b = want.to(at::kFloat);
  if (!at::isfinite(a).all().item<bool>()) throw std::runtime_error(what + ": non-finite output");
  const auto bound = at::clamp_min(at::exp2(at::floor(at::log2(at::maximum(a.abs(), b.abs()))) - 7),
                                   std::ldexp(1.0, -16));
  const auto diff = (a - b).abs();
  const auto over = (diff > bound).sum().item<std::int64_t>();
  if (over)
    throw std::runtime_error(what + ": " + std::to_string(over) + " values beyond one BF16 ulp of Triton's, max diff " +
                             std::to_string(diff.max().item<double>()));
  return (diff > 0).sum().item<std::int64_t>();
}
struct Batch {
  std::vector<std::int64_t> lens;
  std::vector<bool> carried;
};
}  // namespace

int main(int argc, char** argv) {
  try {
    const char* env = std::getenv("QVAC_GRID_TEST_GLM5_NEXT_PACKAGE");
    const std::filesystem::path dir = argc > 1 ? argv[1] : env ? env : "";
    const int index = argc > 2 ? std::stoi(argv[2]) : std::getenv("QVAC_GRID_TEST_DEVICE") ?
        std::stoi(std::getenv("QVAC_GRID_TEST_DEVICE")) : 0;
    if (dir.empty() || !std::filesystem::is_regular_file(dir / "manifest.json")) {
      std::cout << "QVAC_GRID_TEST_SKIPPED: set QVAC_GRID_TEST_GLM5_NEXT_PACKAGE to an sm103 glm5_next package\n";
      return 77;
    }
    const at::Device device(at::kCUDA, index);
    const c10::cuda::CUDAGuard guard(device);
    auto package = std::make_shared<AotKernelPackage>(KernelManifest::from_file(dir / "manifest.json"), dir);
    PackageKernels kernels(package, index);
    if (!kernels.has_module("planar_causal_conv") || !kernels.runtime_compile_enabled()) {
      std::cout << "QVAC_GRID_TEST_SKIPPED: package lacks planar_causal_conv or Triton runtime compilation\n";
      return 77;
    }
    const auto planar = reinterpret_cast<TVMFFISafeCallType>(kernels.tvm_function("planar_causal_conv", "planar_causal_conv"));
    const auto bf16 = at::TensorOptions().device(device).dtype(at::kBFloat16);
    auto generator = at::make_generator<at::CPUGeneratorImpl>(20261217);
    const auto cpu = at::TensorOptions().dtype(at::kFloat);
    constexpr std::int64_t bucket = 4096, max_seqs = 64, slots = 2 * max_seqs + 3;
    constexpr double sentinel = 7.0;  // BF16-exact; marks tokens no sequence covers
    // Lengths and whether each sequence carries a window in.
    const std::vector<Batch> batches{
        {{1, 2, 3, 4}, {true, true, true, true}},
        {{1, 2, 3, 4}, {false, false, false, false}},
        {{4, 3, 2, 1, 1, 2}, {true, false, true, false, false, true}},
        {{5, 7, 8, 9, 127, 128, 129, 256, 300, 1000, 1, 2},
         {true, false, true, false, true, false, true, true, false, true, false, true}},
        {{2053}, {true}},
        {{3000, 1095, 1}, {false, true, true}},
        {std::vector<std::int64_t>(max_seqs, 64), std::vector<bool>(max_seqs, true)},
    };
    std::int64_t checks = 0, last_bit = 0, values = 0;
    // Plane widths: tiny, not a power of two (partial channel blocks of both
    // kernels), a GLM KDA plane; the 1032 case reads rows with a wider pitch
    // and carries its windows in a padded pool.
    for (const std::int64_t plane : {std::int64_t{128}, std::int64_t{1032}, std::int64_t{4096}}) {
      const auto C = 3 * plane;
      const bool pitched = plane == 1032;
      auto storage = at::empty({bucket, pitched ? C + 64 : C}, bf16);
      auto input = storage.narrow(1, 0, C);
      const auto weight = (at::rand({C, 4}, generator, cpu) - 0.5).to(device);
      auto pool_storage = at::empty({slots, pitched ? 4 : 3, C}, bf16);
      auto conv = pool_storage.narrow(1, 0, 3);
      auto conv_t = at::empty_like(conv);  // Triton's copy of the pool
      KDAPrefillGraphMetadata meta(bucket, false, device, max_seqs);
      auto out = at::empty({3, bucket, plane}, bf16), out_t = at::empty_like(out);
      const auto run_planar = [&] {
        (void)tvm_ffi_call(planar, device, input, weight, conv, meta.batch.cache_indices,
                           meta.batch.has_initial_state, meta.batch.query_start_loc, out);
      };
      // As KDAPrefillGraphMetadata::forward launches it with Q, K and V planes.
      const auto run_triton = [&] {
        auto x = input.transpose(0, 1), cache = conv_t.transpose(-1, -2);
        TritonLaunchArgs args;
        args.pointer(x).pointer(weight).none().pointer(cache).pointer(meta.batch.cache_indices)
            .pointer(meta.batch.has_initial_state).pointer(meta.batch.query_start_loc).pointer(out_t)
            .pointer(meta.conv_block_table)
            .constexpr_int(x.size(0)).annotated_int32(bucket).constexpr_int(cache.size(0))
            .constexpr_int(0).constexpr_int(x.stride(0)).constexpr_int(x.stride(1))
            .constexpr_int(weight.stride(0)).constexpr_int(weight.stride(1))
            .constexpr_int(cache.stride(0)).constexpr_int(cache.stride(1)).constexpr_int(cache.stride(2))
            .constexpr_int(0).constexpr_int(1).constexpr_int(plane).constexpr_int(-1)
            .constexpr_bool(false).constexpr_int(weight.size(1)).constexpr_bool(true).constexpr_bool(true)
            .constexpr_bool(true).constexpr_bool(true).constexpr_bool(true).constexpr_int(pow2(weight.size(1) - 1))
            .constexpr_int(8).constexpr_int(256).constexpr_bool(true).constexpr_int(plane);
        kernels.launch_triton("_causal_conv1d_fwd_kernel", args,
                              "{'num_stages': 2, 'debug': False, 'instrumentation_mode': ''}",
                              {static_cast<std::uint32_t>(meta.max_conv_blocks), 1,
                               static_cast<std::uint32_t>(cd(C, 256))},
                              reinterpret_cast<CUstream>(c10::cuda::getCurrentCUDAStream(index).stream()));
      };
      std::unique_ptr<at::cuda::CUDAGraph> graph;
      for (std::size_t b = 0; b < batches.size(); ++b) {
        const auto& batch = batches[b];
        const auto n = static_cast<std::int64_t>(batch.lens.size());
        const auto total = std::accumulate(batch.lens.begin(), batch.lens.end(), std::int64_t{0});
        // Distinct slots, some never used.
        const auto order = at::randperm(slots, generator, at::TensorOptions().dtype(at::kLong)).narrow(0, 0, n);
        const auto slot_ids = order.to(at::kInt).to(device);
        std::vector<std::int64_t> prefix;
        for (const bool carried : batch.carried) prefix.push_back(carried ? 1 : 0);
        meta.fill(batch.lens, prefix, slot_ids);
        // The same inputs for each run.
        const auto x0 = at::randn({bucket, C}, generator, cpu).to(bf16);
        const auto pool0 = at::randn({slots, 3, C}, generator, cpu).to(bf16);
        const auto reset = [&] {
          input.copy_(x0);
          conv.copy_(pool0);
          out.fill_(sentinel);
        };
        const auto what = "plane " + std::to_string(plane) + " batch " + std::to_string(b);
        reset();
        conv_t.copy_(pool0);
        out_t.fill_(sentinel);
        run_triton();
        const auto check = [&](const std::string& mode) {
          c10::cuda::getCurrentCUDAStream(index).synchronize();
          last_bit += require_ulp(out.narrow(1, 0, total), out_t.narrow(1, 0, total), what + mode + " output");
          values += 3 * total * plane;
          if (!same_bytes(out.narrow(1, total, bucket - total), out_t.narrow(1, total, bucket - total)) ||
              !same_bytes(out_t.narrow(1, total, bucket - total),
                          at::full({3, bucket - total, plane}, sentinel, bf16)))
            throw std::runtime_error(what + mode + ": tokens past the batch were written");
          if (!same_bytes(conv, conv_t)) throw std::runtime_error(what + mode + ": carried windows differ");
          ++checks;
        };
        run_planar();
        check(" eager");
        // One graph per bucket, captured with the first plan, replayed with each.
        if (!graph) {
          reset();
          graph = std::make_unique<at::cuda::CUDAGraph>();
          {
            c10::cuda::CUDAStreamGuard stream(c10::cuda::getStreamFromPool(false, index));
            graph->capture_begin();
            run_planar();
            graph->capture_end();
          }
        }
        reset();
        graph->replay();
        check(" graph");
      }
      graph.reset();
    }
    std::cout << "planar_causal_conv vs Triton: " << checks << " checks passed, " << last_bit << " of " << values
              << " outputs differ in the last BF16 bit, carried windows bit for bit\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "planar_causal_conv_triton: " << error.what() << '\n';
    return 1;
  }
}
