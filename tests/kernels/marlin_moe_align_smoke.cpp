// Marlin MoE alignment with int32[2] counts against SGLang:
// tools/upstream_reference/marlin_moe_align_fixture.py runs
// moe_align_single_token (M == 1) and moe_align_block_size with
// return_inactive_prefix_count=True (Triton small_numel up to 64 routed
// entries, the JIT MoeAlignBlockSizeKernel above) on DeepSeek V4's routing
// shape. The shared Marlin launchers (make_marlin_moe_kernels:
// moe_align_single_token / moe_align_block_size in inactive-prefix mode) must produce the same buffer sizes, the same
// {padded tokens, inactive prefix blocks} count, the same block experts and
// the same row set for every expert (rows across an expert's blocks are placed by
// atomics, on both sides).
//
//   marlin_moe_align_smoke MANIFEST ARTIFACT_DIR DEVICE FIXTURE

#include "qvac_grid/kernels/aot_kernel_package.h"
#include "qvac_grid/layers/moe/marlin_runner.h"
#include "qvac_grid/kernels/package_kernels.h"
#include "qvac_grid/model_loader/kernel_manifest.h"
#include "qvac_grid/model_loader/safetensors.h"

#include <ATen/ATen.h>
#include <c10/cuda/CUDAGuard.h>

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {

at::Tensor load(const qvac_grid::SafetensorsFile& file, const std::string& name,
                const at::Device& device) {
  const qvac_grid::TensorInfo& info = file.tensor(name);
  if (info.dtype != "I32") throw std::runtime_error("unexpected fixture dtype " + info.dtype);
  at::Tensor host = at::empty(info.shape, at::TensorOptions().dtype(at::kInt));
  const auto bytes = file.data(name);
  if (bytes.size() != static_cast<std::size_t>(host.nbytes()))
    throw std::runtime_error("fixture size mismatch for " + name);
  std::memcpy(host.data_ptr(), bytes.data(), bytes.size());
  return host.to(device);
}

}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc != 5)
      throw std::invalid_argument(
          "usage: marlin_moe_align_smoke MANIFEST ARTIFACT_DIR DEVICE FIXTURE");
    const char* ptx_jit = std::getenv("CUDA_DISABLE_PTX_JIT");
    if (!ptx_jit || std::string(ptx_jit) != "1")
      throw std::runtime_error("CUDA_DISABLE_PTX_JIT=1 is required");
    constexpr std::int64_t experts = 256;
    const int device_index = std::stoi(argv[3]);
    c10::cuda::CUDAGuard guard(device_index);
    const at::Device device(at::kCUDA, device_index);
    qvac_grid::AotKernelPackage package(qvac_grid::KernelManifest::from_file(argv[1]), argv[2]);
    const qvac_grid::PackageKernels kernels(
        std::shared_ptr<const qvac_grid::AotKernelPackage>(&package, [](const auto*) {}), device_index);
    const auto ops = qvac_grid::make_marlin_moe_kernels(kernels);
    const qvac_grid::SafetensorsFile fixture(argv[4]);
    int cases = 0;
    int failures = 0;
    for (; fixture.tensors().contains("case" + std::to_string(cases) + ".ids"); ++cases) {
      const std::string prefix = "case" + std::to_string(cases) + ".";
      const auto get = [&](const char* name) { return load(fixture, prefix + name, device); };
      const at::Tensor ids = get("ids");
      const std::int64_t block = get("block").cpu().item<std::int32_t>();
      const at::Tensor expected_sorted = get("sorted");
      const at::Tensor expected_experts = get("experts");
      const at::Tensor expected_count = get("count");
      const auto options = ids.options();
      // The buffer sizes are the shared runner's (fused_marlin_moe align_topk).
      at::Tensor count = at::empty({2}, options);
      at::Tensor sorted, block_experts;
      if (ids.size(0) == 1) {
        sorted = at::empty({ids.size(1) * block}, options);
        block_experts = at::empty({ids.size(1)}, options);
        ops.moe_align_single_token(ids, block, sorted, block_experts, count);
      } else {
        const std::int64_t numel = ids.numel();
        std::int64_t padded = numel < experts + 1 ? numel * block
                                                  : numel + (experts + 1) * (block - 1);
        padded = (padded + 3) / 4 * 4;
        sorted = at::empty({padded}, options);
        block_experts = at::empty({(padded + block - 1) / block}, options);
        at::Tensor cumsum = at::empty({experts + 2}, options);
        ops.moe_align_block_size(ids, experts + 1, block, sorted, block_experts, count, cumsum,
                                 true, false, true);
      }
      std::string mismatch;
      if (sorted.sizes() != expected_sorted.sizes()) mismatch += " sorted_size";
      if (block_experts.sizes() != expected_experts.sizes()) mismatch += " experts_size";
      if (!at::equal(count, expected_count)) mismatch += " count";
      const std::int64_t used = expected_count[0].item<std::int32_t>();
      if (mismatch.empty()) {
        const std::int64_t blocks = used / block;
        if (!at::equal(block_experts.narrow(0, 0, blocks), expected_experts.narrow(0, 0, blocks)))
          mismatch += " block_experts";
        // Each expert's rows (and padding) as a set over its blocks.
        const at::Tensor slot_expert = expected_experts.narrow(0, 0, blocks)
                                           .to(at::kLong)
                                           .repeat_interleave(block);
        const auto rows = [&](const at::Tensor& t) {
          return std::get<0>(
              (slot_expert * (ids.numel() + 1) + t.narrow(0, 0, used).to(at::kLong)).sort());
        };
        if (!at::equal(rows(sorted), rows(expected_sorted))) mismatch += " expert_rows";
      }
      std::cout << "case " << cases << " M=" << ids.size(0) << " block=" << block
                << " count=[" << expected_count[0].item<std::int32_t>() << ", "
                << expected_count[1].item<std::int32_t>() << "]"
                << (mismatch.empty() ? ": identical" : ": DIFFERS:") << mismatch << '\n';
      failures += !mismatch.empty();
    }
    if (cases == 0) throw std::runtime_error("the fixture has no cases");
    std::cout << "marlin_moe_align_smoke: " << cases - failures << "/" << cases
              << " cases match upstream\n";
    return failures == 0 ? 0 : 1;
  } catch (const std::exception& error) {
    std::cerr << "marlin_moe_align_smoke: FAIL: " << error.what() << '\n';
    return 1;
  }
}
