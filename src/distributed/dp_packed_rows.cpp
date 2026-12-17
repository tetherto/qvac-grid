#include "qvac_grid/distributed/dp_packed_rows.h"
#include "qvac_grid/distributed/nccl_group.h"
#include "qvac_grid/kernels/package_kernels.h"
#include <stdexcept>

namespace qvac_grid {
std::shared_ptr<DpPackedRowGather> DpPackedRowGather::make(std::shared_ptr<NcclGroup> group,
    const PackageKernels& kernels, std::int64_t row_bytes, std::int64_t max_rows) {
  if (!group || row_bytes <= 0 || row_bytes % 16 || max_rows <= 0) return nullptr;
  auto result = std::shared_ptr<DpPackedRowGather>(new DpPackedRowGather());
  for (const auto& record : kernels.package()->manifest().artifacts()) {
    const auto family = record.selectors.find("operation_family");
    if (family == record.selectors.end() || family->second != "dp_column_gather") continue;
    if (result->gather_) throw std::runtime_error("ambiguous DP column gather kernels");
    result->gather_ = reinterpret_cast<void*>(kernels.tvm_function(record.operation, "column_gather"));
  }
  if (!result->gather_) return nullptr;
  result->row_bytes_ = row_bytes;
  result->max_rows_ = max_rows;
  // The exchange moves bytes; BF16 is the transport's element type.
  result->transport_ = DpRowTransport::make(std::move(group), kernels, row_bytes / 2, at::kBFloat16, max_rows);
  return result->transport_ ? result : nullptr;
}

DpPackedRowGather::Columns DpPackedRowGather::operator()(const Columns& local, std::int64_t by_group) {
  if (by_group < -1 || by_group >= static_cast<std::int64_t>(local.size()))
    throw std::invalid_argument("DP packed row gather: no such column");
  const auto rows = local[by_group == 0 ? 1 : 0].size(0);
  std::int64_t bytes = 0;
  for (std::size_t i = 0; i < local.size(); ++i) {
    const auto& column = local[i];
    const std::int64_t row_dim = static_cast<std::int64_t>(i) == by_group ? 1 : 0;
    if (column.dim() != 2 || column.size(row_dim) != rows || !column.is_contiguous() ||
        (row_dim && !groups_fit(rows, static_cast<std::int64_t>(column.element_size()))))
      throw std::invalid_argument("DP packed row gather needs contiguous columns of equal rows");
    bytes += column.size(1 - row_dim) * static_cast<std::int64_t>(column.element_size());
  }
  if (!fits(rows) || bytes != row_bytes_)
    throw std::invalid_argument("DP packed row gather: slot or row size differs from its transport");
  auto all = transport_->all_gather(gather_, local, by_group);
  if (!all) throw std::logic_error("DP packed row gather exceeds its transport");
  return *all;
}
}  // namespace qvac_grid
