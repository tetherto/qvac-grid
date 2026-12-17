// The first-party route permutation kernel (kernels/csrc/qvac_grid/moe/
// route_permute_prepare.cuh) against the chain it replaces in the grouped
// MoE dispatch: a sort of the local expert IDs followed by the packaged
// moe_permute_prepare. The expert offsets and every slot's destination must
// have the same bits for each slot count, expert count and ID distribution.
// The mapped entry is compared with the same chain behind the dispatcher's
// ATen gather of global IDs through a rank table and ATen's scaling of the
// route weights, and the 256-expert entry (route_permute_prepare_e256) with
// the chain up to its 2048 slots.
//
//   route_permute_prepare_bitwise MANIFEST ARTIFACT_DIR DEVICE

#include "qvac_grid/kernels/aot_kernel_package.h"
#include "qvac_grid/model_loader/kernel_manifest.h"
#include "qvac_grid/kernels/package_kernels.h"
#include "qvac_grid/kernels/tvm_ffi_call.h"

#include <ATen/ATen.h>
#include <c10/cuda/CUDAGuard.h>

#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>

int main(int argc, char** argv) {
  try {
    if (argc != 4)
      throw std::invalid_argument("usage: route_permute_prepare_bitwise MANIFEST ARTIFACT_DIR DEVICE");
    const char* ptx_jit = std::getenv("CUDA_DISABLE_PTX_JIT");
    if (!ptx_jit || std::string(ptx_jit) != "1")
      throw std::runtime_error("CUDA_DISABLE_PTX_JIT=1 is required");
    const int device_index = std::stoi(argv[3]);
    c10::cuda::CUDAGuard guard(device_index);
    const at::Device device(at::kCUDA, device_index);
    qvac_grid::AotKernelPackage package(qvac_grid::KernelManifest::from_file(argv[1]), argv[2]);
    const qvac_grid::PackageKernels kernels(
        std::shared_ptr<const qvac_grid::AotKernelPackage>(&package, [](const auto*) {}),
        device_index);
    if (!kernels.has_module("route_permute_prepare")) {
      std::cout << "QVAC_GRID_TEST_SKIPPED: the package has no route_permute_prepare module\n";
      return 0;
    }
    const auto fused = kernels.tvm_function("route_permute_prepare", "route_permute_prepare");
    const auto mapped = kernels.tvm_function("route_permute_prepare", "route_permute_prepare_mapped");
    const auto wide = kernels.tvm_function("route_permute_prepare", "route_permute_prepare_e256");
    const auto prepare = kernels.tvm_function("moe_permute_prepare", "moe_permute_prepare");

    // Slot counts above the 32-element bitonic sort, up to the kernel's limit.
    const std::int64_t slot_counts[] = {33, 48, 63, 64, 65, 96, 1000, 1152, 2304, 4095, 4096};
    const std::int64_t expert_counts[] = {1, 2, 7, 48, 64};
    // The share of inactive slots: none, a few, an expert-parallel rank's
    // seven in eight, and every slot.
    const double inactive_shares[] = {0.0, 0.1, 0.875, 1.0};
    const auto ints = at::TensorOptions().dtype(at::kInt).device(device);
    int cases = 0;
    int failures = 0;
    for (int seed = 0; seed < 4; ++seed) {
      at::manual_seed(4321 + seed);
      for (const auto slots : slot_counts) {
        for (const auto experts : expert_counts) {
          for (const auto share : inactive_shares) {
            for (int shape = 0; shape < 3; ++shape) {
              // Uniform experts, one hot expert, or runs of equal IDs.
              at::Tensor ids = at::randint(0, experts, {slots}, at::kInt);
              if (shape == 1) ids.masked_fill_(at::rand({slots}) < 0.7, experts - 1);
              if (shape == 2) ids = (at::arange(slots, at::kInt) / 5).remainder(experts).to(at::kInt);
              ids.masked_fill_(at::rand({slots}) < share, -1);
              ids = ids.to(device).contiguous();

              auto [sorted, order] = at::sort(ids);
              at::Tensor expected_offsets = at::full({experts + 1}, 77, ints);
              at::Tensor expected_map = at::full({slots}, 77, ints);
              qvac_grid::tvm_ffi_call(prepare, device, sorted, order, expected_offsets, expected_map,
                                      experts, false, true);
              at::Tensor offsets = at::full({experts + 1}, 99, ints);
              at::Tensor map = at::full({slots}, 99, ints);
              qvac_grid::tvm_ffi_call(fused, device, ids, offsets, map, experts);
              ++cases;
              const bool same_offsets = at::equal(offsets, expected_offsets);
              const bool same_map = at::equal(map, expected_map);
              // The same routes as global IDs of eight ranks' experts: this
              // rank owns a random `experts` of them.
              const auto global = 8 * experts;
              at::Tensor table = at::full({global + 1}, -1, at::kInt);
              const at::Tensor owned = at::randperm(global).narrow(0, 0, experts);
              table.index_put_({owned}, at::arange(experts, at::kInt));
              table = table.to(device);
              at::Tensor global_ids = at::randint(0, global, {slots}, at::kInt);
              if (shape == 1) global_ids.masked_fill_(at::rand({slots}) < 0.7, owned[0].item<int>());
              global_ids.masked_fill_(at::rand({slots}) < share, -1);
              global_ids = global_ids.to(device).contiguous();
              const at::Tensor weights = at::rand({slots}, at::kFloat).to(device);
              const double scale = seed % 2 ? 1.0 : 2.5 / (1 + seed);
              const at::Tensor local_ids = table.index({global_ids});
              const at::Tensor expected_scaled = weights.mul(scale);
              auto [local_sorted, local_order] = at::sort(local_ids);
              at::Tensor mapped_expected_offsets = at::full({experts + 1}, 77, ints);
              at::Tensor mapped_expected_map = at::full({slots}, 77, ints);
              qvac_grid::tvm_ffi_call(prepare, device, local_sorted, local_order, mapped_expected_offsets,
                                      mapped_expected_map, experts, false, true);
              at::Tensor mapped_offsets = at::full({experts + 1}, 99, ints);
              at::Tensor mapped_map = at::full({slots}, 99, ints);
              at::Tensor scaled = at::full({slots}, 99.0, weights.options());
              qvac_grid::tvm_ffi_call(mapped, device, global_ids, table, weights, scaled, mapped_offsets,
                                      mapped_map, experts, scale);
              ++cases;
              if (!at::equal(mapped_offsets, mapped_expected_offsets) || !at::equal(mapped_map, mapped_expected_map) ||
                  !at::equal(scaled.view(at::kInt), expected_scaled.view(at::kInt))) {
                ++failures;
                std::cerr << "MISMATCH mapped seed " << seed << " slots " << slots << " experts " << experts
                          << " inactive " << share << " shape " << shape << '\n';
              }
              if (!same_offsets || !same_map) {
                ++failures;
                std::cerr << "MISMATCH seed " << seed << " slots " << slots << " experts " << experts
                          << " inactive " << share << " shape " << shape << ":"
                          << (same_offsets ? "" : " offsets") << (same_map ? "" : " src2dst") << " ("
                          << at::ne(map, expected_map).sum().item<std::int64_t>() << " of " << slots
                          << " destinations)\n";
              }
            }
          }
        }
      }
    }
    // The 256-expert entry: verify-sized slot counts of a 512-expert model
    // on two ranks, up to its capacity.
    const std::int64_t wide_slot_counts[] = {33, 40, 64, 320, 1000, 1280, 2047, 2048};
    const std::int64_t wide_expert_counts[] = {1, 64, 65, 128, 255, 256};
    for (int seed = 0; seed < 2; ++seed) {
      at::manual_seed(8765 + seed);
      for (const auto slots : wide_slot_counts) {
        for (const auto experts : wide_expert_counts) {
          for (const auto share : inactive_shares) {
            for (int shape = 0; shape < 3; ++shape) {
              at::Tensor ids = at::randint(0, experts, {slots}, at::kInt);
              if (shape == 1) ids.masked_fill_(at::rand({slots}) < 0.7, experts - 1);
              if (shape == 2) ids = (at::arange(slots, at::kInt) / 5).remainder(experts).to(at::kInt);
              ids.masked_fill_(at::rand({slots}) < share, -1);
              ids = ids.to(device).contiguous();
              auto [sorted, order] = at::sort(ids);
              at::Tensor expected_offsets = at::full({experts + 1}, 77, ints);
              at::Tensor expected_map = at::full({slots}, 77, ints);
              qvac_grid::tvm_ffi_call(prepare, device, sorted, order, expected_offsets, expected_map,
                                      experts, false, true);
              at::Tensor offsets = at::full({experts + 1}, 99, ints);
              at::Tensor map = at::full({slots}, 99, ints);
              qvac_grid::tvm_ffi_call(wide, device, ids, offsets, map, experts);
              ++cases;
              if (!at::equal(offsets, expected_offsets) || !at::equal(map, expected_map)) {
                ++failures;
                std::cerr << "MISMATCH e256 seed " << seed << " slots " << slots << " experts " << experts
                          << " inactive " << share << " shape " << shape << '\n';
              }
            }
          }
        }
      }
    }
    std::cout << "route_permute_prepare_bitwise: " << cases << " cases, " << failures
              << " mismatches\n";
    return failures == 0 ? 0 : 1;
  } catch (const std::exception& error) {
    std::cerr << "route_permute_prepare_bitwise: " << error.what() << '\n';
    return 1;
  }
}
