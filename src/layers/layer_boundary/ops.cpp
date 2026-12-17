#include "qvac_grid/layers/layer_boundary/ops.h"
#include "qvac_grid/model_executor/forward_batch.h"
#include "qvac_grid/distributed/nccl_group.h"
#include "qvac_grid/distributed/dp_row_transport.h"
#include "qvac_grid/model_executor/multi_device_cuda_graph.h"
#include <algorithm>
#include <numeric>

namespace qvac_grid::layer_boundary {
namespace {
at::Tensor with_rows(const at::Tensor& value, std::int64_t rows) {
  auto shape = value.sizes().vec();
  if (shape.empty() || rows < 0) throw std::invalid_argument("boundary needs nonnegative row capacity");
  shape[0] = rows;
  return at::empty(shape, value.options());
}
// torch.tensor_split's uneven-row behavior; slice returns a view, unlike
// tp_slice's cloned compute operand. Never truncate remainder rows.
at::Tensor slice(const at::Tensor& value, std::int64_t size, std::int64_t rank) {
  const auto n = value.size(0), short_size = n / size, extra = n % size;
  return value.narrow(0, rank * short_size + std::min(rank, extra), short_size + (rank < extra));
}
// DeepSeek V4.1's DpRowTransport/all_gatherv layout: one TP rank per
// attention-DP shard.
bool one_rank_per_shard(const RowContext& context) {
  return context.config.topology.attn_tp_size() == 1 &&
      context.config.topology.attn_dp_size() == context.tp.world_size();
}
}

at::Tensor attn_tp_gather(const at::Tensor& value, const RowContext& context) {
  auto output = with_rows(value, value.size(0) * context.attn_tp.world_size());
  context.attn_tp.all_gather_into_tensor(output, value);
  return output;
}

at::Tensor attn_tp_reduce_scatter(at::Tensor value, const RowContext& context) {
  auto output = slice(value, context.attn_tp.world_size(), context.attn_tp.rank());
  context.attn_tp.reduce_scatter_tensor(output, value);
  return output;
}

std::pair<at::Tensor, at::Tensor> tp_reduce_scatter(
    at::Tensor value, at::Tensor residual, const RowContext& context) {
  if (value.size(0) == 0) return {value, value};  // Empty in, empty out
  const auto size = context.tp.world_size();
  if (value.size(0) % size) throw std::invalid_argument("TP boundary rows must divide TP size");
  auto output = with_rows(value, value.size(0) / size);
  context.tp.reduce_scatter_tensor(output, value);
  if (residual.defined()) residual = slice(residual, size, context.tp.rank());
  return {output, residual};
}

std::pair<at::Tensor, at::Tensor> tp_slice(
    const at::Tensor& value, at::Tensor residual, const RowContext& context) {
  auto output = slice(value, context.tp.world_size(), context.tp.rank()).clone();
  if (residual.defined()) residual = slice(residual, context.tp.world_size(), context.tp.rank());
  return {output, residual};
}

at::Tensor dp_gather(at::Tensor value, ForwardBatch& batch, const RowContext& context) {
  auto output = with_rows(value, batch.global_dp_buffer_len);
  dp_gather_replicate(output, value, batch, context.config, context.tp, context.attn_tp, context.kernels);
  return output;
}

at::Tensor dp_gather_sum(at::Tensor value, ForwardBatch& batch, const RowContext& context) {
  auto output = with_rows(value, batch.global_dp_buffer_len);
  dp_gather_partial(output, value, batch, context.config, context.tp, context.attn_tp, context.kernels);
  return output;
}

at::Tensor to_dp_local(DpReturn step, at::Tensor value, ForwardBatch& batch, const RowContext& context) {
  auto output = with_rows(value, context.local_buffer_len);
  if (step == DpReturn::REDUCE_SCATTERV) {
    const auto& sizes = batch.global_num_tokens_padded_cpu.value();
    if (sizes.size() != static_cast<std::size_t>(context.tp.world_size()) ||
        context.config.topology.attn_tp_size() != 1 || sizes.at(context.tp.rank()) != output.size(0))
      throw std::invalid_argument("packed FFN return requires one row count per attention DP rank");
    if (std::all_of(sizes.begin(), sizes.end(), [&](auto n) { return n == sizes.front(); }))
      context.tp.reduce_scatter_tensor(output, value);
    else
      context.tp.reduce_scatterv(output, value, sizes);
  } else if (step == DpReturn::REDUCE_SCATTER) {
    dp_reduce_scatter_tensor(output, value, context.config, context.tp, context.attn_tp);
  } else {
    dp_scatter(output, value, batch, context.config, context.kernels);
  }
  return output;
}

at::Tensor all_reduce_to_dp_local(
    NcclGroup& group, at::Tensor value, ForwardBatch& batch, const RowContext& context) {
  std::vector<at::Tensor> output{value};
  group.all_reduce_sum(output);
  return to_dp_local(DpReturn::SCATTER, output.front(), batch, context);
}

at::Tensor dp_gather_input(at::Tensor value, ForwardBatch& batch, const RowContext& context,
                           bool partial) {
  // With attention TP 1 the partial and replicated gathers are the same
  // placement; the shard's rows are already complete.
  if (one_rank_per_shard(context) && value.dim() == 2) {
    const auto world = context.tp.world_size();
    auto* transport = context.row_transport;
    if (transport && batch.dp_padding_mode == DpPaddingMode::MAX_LEN && transport->accepts(value) &&
        batch.global_dp_buffer_len == world * value.size(0))
      if (auto gathered = transport->all_gather(value)) return *gathered;
    // A large unquantized SUM_LEN extend gather writes every DP slot with
    // all_gatherv, as the zero-filled all-reduce leaves them.
    const auto& sizes = batch.global_num_tokens_cpu;
    if (batch.is_extend_in_batch && batch.dp_padding_mode == DpPaddingMode::SUM_LEN &&
        !get_is_capture_mode() && sizes && static_cast<std::int64_t>(sizes->size()) == world &&
        std::accumulate(sizes->begin(), sizes->end(), std::int64_t{0}) == batch.global_dp_buffer_len &&
        batch.global_dp_buffer_len * value.size(1) * value.element_size() >
            context.tp.size_invariant_all_reduce_bytes()) {
      auto output = with_rows(value, batch.global_dp_buffer_len);
      const auto count = sizes->at(context.tp.rank());
      auto shard = value.size(0) >= count
          ? value.narrow(0, 0, count).contiguous()
          : at::constant_pad_nd(value, {0, 0, 0, count - value.size(0)});
      context.tp.all_gatherv(output, shard, *sizes);
      return output;
    }
  }
  return partial ? dp_gather_sum(value, batch, context) : dp_gather(value, batch, context);
}

at::Tensor dp_reduce_scatter_return(at::Tensor value, ForwardBatch& batch, const RowContext& context) {
  auto* transport = context.row_transport;
  if (transport && batch.dp_padding_mode == DpPaddingMode::MAX_LEN && one_rank_per_shard(context) &&
      transport->accepts(value) && value.size(0) == context.tp.world_size() * context.local_buffer_len) {
    auto output = with_rows(value, context.local_buffer_len);
    if (transport->reduce_scatter(output, value)) return output;
  }
  // The all-reduce's own kernels where its rows do not depend on the size.
  if (static_cast<std::int64_t>(value.nbytes()) <= context.tp.size_invariant_all_reduce_bytes())
    return all_reduce_to_dp_local(context.tp, std::move(value), batch, context);
  return to_dp_local(DpReturn::REDUCE_SCATTER, std::move(value), batch, context);
}

at::Tensor move_rows(at::Tensor value, Layout rows, Layout to,
                     ForwardBatch& batch, const RowContext& context) {
  for (const auto move : row_moves(rows, to)) {
    switch (move) {
      case RowMove::GATHER_ATTN_TP: value = attn_tp_gather(value, context); break;
      case RowMove::GATHER_ATTN_DP: value = dp_gather(value, batch, context); break;
      case RowMove::SCATTER_ATTN_DP: value = to_dp_local(DpReturn::SCATTER, value, batch, context); break;
      case RowMove::SLICE_ATTN_TP: value = slice(value, context.attn_tp.world_size(), context.attn_tp.rank()); break;
    }
  }
  return value;
}
}  // namespace qvac_grid::layer_boundary
