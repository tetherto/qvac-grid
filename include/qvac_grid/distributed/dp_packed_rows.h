#pragma once
#include "qvac_grid/distributed/dp_row_transport.h"
#include <array>

namespace qvac_grid {
// Gathers equal per-shard slots of rows held as four columns (quantized MoE
// rows, their scales, expert ids and weights) in one NVLink all-gather.
// Pure data movement.
class DpPackedRowGather {
 public:
  using Columns = std::array<at::Tensor, 4>;
  // Collective, outside CUDA-graph capture, as DpRowTransport::make. Null when
  // the package lacks the kernels or the group the planes.
  static std::shared_ptr<DpPackedRowGather> make(std::shared_ptr<NcclGroup> group,
      const PackageKernels& kernels, std::int64_t row_bytes, std::int64_t max_rows);
  // Whether a slot of `rows` rows per shard fits; the same answer on every rank.
  [[nodiscard]] bool fits(std::int64_t rows) const noexcept { return rows > 0 && rows <= max_rows_; }
  // Every shard's rows, rank-major, as views of the transport's symmetric
  // buffer: valid until the next call.
  // Column `by_group` (-1: none) is held by group, [k, rows], and returned as
  // [k, all rows]; see groups_fit().
  Columns operator()(const Columns& local, std::int64_t by_group = -1);
  // Whether the groups of a column of `element_bytes` elements can move so.
  [[nodiscard]] static bool groups_fit(std::int64_t rows, std::int64_t element_bytes) noexcept {
    return rows > 0 && rows * element_bytes % 16 == 0;
  }

 private:
  DpPackedRowGather() = default;
  std::shared_ptr<DpRowTransport> transport_;
  void* gather_ = nullptr;
  std::int64_t row_bytes_ = 0, max_rows_ = 0;
};
}  // namespace qvac_grid
