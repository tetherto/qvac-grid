#include "qvac_grid/layers/attention/mqa_logits_utils.h"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime_api.h>

#include <algorithm>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace qvac_grid::mqa_logits {

double free_mem_fraction() {
  static const double fraction = [] {
    const char *value = std::getenv("SGLANG_DSA_MQA_LOGITS_FREE_MEM_FRACTION");
    if (value == nullptr || *value == '\0')
      return 0.2;
    const double parsed = std::stod(value);
    if (!(parsed >= 0.0)) {
      throw std::runtime_error(
          "invalid SGLANG_DSA_MQA_LOGITS_FREE_MEM_FRACTION");
    }
    return parsed;
  }();
  return fraction;
}

bool needs_budget_check(std::int64_t num_rows, std::int64_t num_cols) {
  return num_rows * num_cols >= kStaticSkipElems;
}

std::int64_t row_bytes(std::int64_t num_cols) {
  const std::int64_t aligned_cols =
      (num_cols + kRowAlignElems - 1) / kRowAlignElems * kRowAlignElems;
  return aligned_cols * kBytesPerElem;
}

std::int64_t static_budget_bytes(std::int64_t total_mem,
                                 std::optional<double> mem_fraction_static) {
  const auto total_mem_budget = static_cast<std::int64_t>(
      static_cast<double>(total_mem) * kTotalMemFraction);
  std::int64_t budget = total_mem_budget;
  if (mem_fraction_static) {
    const auto static_free_mem = static_cast<std::int64_t>(
        static_cast<double>(total_mem) *
        std::max(0.0, 1.0 - *mem_fraction_static));
    budget = std::min(
        static_cast<std::int64_t>(static_cast<double>(static_free_mem) *
                                  free_mem_fraction()),
        total_mem_budget);
  }
  return std::max<std::int64_t>(1, budget);
}

std::int64_t budget_bytes(int device, std::optional<double> mem_fraction_static,
                          bool allow_sync) {
  const auto *properties = at::cuda::getDeviceProperties(device);
  std::int64_t budget = static_budget_bytes(
      static_cast<std::int64_t>(properties->totalGlobalMem),
      mem_fraction_static);
  if (allow_sync) {
    c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device));
    std::size_t free_mem = 0;
    std::size_t total_mem = 0;
    const cudaError_t status = cudaMemGetInfo(&free_mem, &total_mem);
    if (status != cudaSuccess) {
      throw std::runtime_error(std::string("cudaMemGetInfo failed: ") +
                               cudaGetErrorString(status));
    }
    budget = std::min(static_cast<std::int64_t>(
                          static_cast<double>(free_mem) * free_mem_fraction()),
                      budget);
  }
  return std::max<std::int64_t>(1, budget);
}

std::pair<bool, std::int64_t>
should_chunk(std::int64_t num_rows, std::int64_t num_cols,
             const std::function<std::int64_t()> &get_budget_bytes) {
  if (!needs_budget_check(num_rows, num_cols))
    return {false, 0};
  const std::int64_t budget = get_budget_bytes();
  const std::int64_t logits_bytes = num_rows * num_cols * kBytesPerElem;
  return {logits_bytes > budget, budget};
}

std::optional<std::int64_t> rows_per_chunk(std::int64_t num_rows,
                                           std::int64_t row_bytes,
                                           std::int64_t budget_bytes) {
  if (num_rows * row_bytes <= budget_bytes)
    return std::nullopt;
  const std::int64_t rows =
      std::max<std::int64_t>(budget_bytes / std::max<std::int64_t>(row_bytes, 1), 1);
  if (rows < num_rows)
    return rows;
  return std::nullopt;
}

}  // namespace qvac_grid::mqa_logits
