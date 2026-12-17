#pragma once

// Memory budget for the fp32 MQA-logits scratch of the DeepSeek sparse
// attention indexers. The indexer scores every query row against every key
// column into one fp32 logits matrix that no pool sized by
// --mem-fraction-static accounts for; these helpers bound that matrix and
// slice it by query rows.

#include <cstdint>
#include <functional>
#include <optional>
#include <utility>

namespace qvac_grid::mqa_logits {

inline constexpr std::int64_t kBytesPerElem = 4;
inline constexpr std::int64_t kStaticSkipElems = 8'000'000;
inline constexpr double kTotalMemFraction = 0.3;
// DeepGEMM pads the logits row stride to 1024 bytes, i.e. 256 fp32 columns.
inline constexpr std::int64_t kRowAlignElems = 256;

// The SGLANG_DSA_MQA_LOGITS_FREE_MEM_FRACTION environment variable, default
// 0.2.
[[nodiscard]] double free_mem_fraction();

[[nodiscard]] bool needs_budget_check(std::int64_t num_rows,
                                      std::int64_t num_cols);

[[nodiscard]] std::int64_t row_bytes(std::int64_t num_cols);

// mqa_logits_static_budget_bytes for a device of total_mem bytes; an unset
// mem_fraction_static budgets 30 % of the device.
[[nodiscard]] std::int64_t
static_budget_bytes(std::int64_t total_mem,
                    std::optional<double> mem_fraction_static);

// mqa_logits_budget_bytes: the static budget on `device`, capped by the
// current free memory when allow_sync (cudaMemGetInfo synchronizes, so
// callers pass false under CUDA graph capture).
[[nodiscard]] std::int64_t budget_bytes(int device,
                                        std::optional<double> mem_fraction_static,
                                        bool allow_sync);

// mqa_logits_should_chunk (CUDA): whether a [num_rows, num_cols] fp32 logits
// matrix must be row-chunked, and the budget. Below kStaticSkipElems it never
// chunks and get_budget_bytes is not called.
[[nodiscard]] std::pair<bool, std::int64_t>
should_chunk(std::int64_t num_rows, std::int64_t num_cols,
             const std::function<std::int64_t()> &get_budget_bytes);

// mqa_logits_rows_per_chunk: query rows per chunk so one logits chunk fits
// the budget; nullopt when all rows fit.
[[nodiscard]] std::optional<std::int64_t>
rows_per_chunk(std::int64_t num_rows, std::int64_t row_bytes,
               std::int64_t budget_bytes);

}  // namespace qvac_grid::mqa_logits
