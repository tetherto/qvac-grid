#pragma once

#include <ATen/ATen.h>

#include <string_view>

namespace qvac_grid {

// Debugging only: with QVAC_GRID_TENSOR_DUMP_DIR set, copies `tensor` to the
// host and writes its raw bytes to <dir>/rank<r>/<name>.<call>.bin, with one
// JSON line per tensor (name, call, dtype, shape) in <dir>/rank<r>/index.jsonl.
// The rank is QVAC_GRID_TP_RANK (rank processes) or the CUDA device index. It
// synchronizes the stream and so must not be used under CUDA graph capture; it
// never changes what is computed. Without the variable it does nothing.
void debug_tensor_dump(std::string_view name, const at::Tensor& tensor);

// Whether QVAC_GRID_TENSOR_DUMP_DIR is set, for dump points that would
// otherwise build a tensor only to dump it.
[[nodiscard]] bool debug_tensor_dump_enabled();

}  // namespace qvac_grid
