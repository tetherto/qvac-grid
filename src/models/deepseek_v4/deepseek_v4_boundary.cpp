#include "qvac_grid/distributed/reduce_scatter_rows.h"
#include "qvac_grid/models/deepseek_v4/deepseek_v4_boundary.h"

#include "qvac_grid/distributed/dp_row_transport.h"
#include "qvac_grid/model_executor/forward_batch.h"
#include "qvac_grid/distributed/nccl_group.h"

#include "qvac_grid/model_executor/multi_device_cuda_graph.h"

#include <algorithm>
#include <numeric>
#include <stdexcept>

namespace qvac_grid {

DeepseekV4LayerCall::DeepseekV4LayerCall(Reduce tp_all_reduce, Reduce attn_tp_all_reduce,
                                         std::shared_ptr<const DeepseekV4DpRows> rows)
    : tp_all_reduce_(std::move(tp_all_reduce)),
      attn_tp_all_reduce_(std::move(attn_tp_all_reduce)),
      rows_(std::move(rows)) {
  if (!tp_all_reduce_ || !attn_tp_all_reduce_ ||
      (rows_ && (!rows_->batch || !rows_->config || !rows_->tp || !rows_->attn_tp)))
    throw std::invalid_argument("DeepSeek DP layer call requires TP/attention-TP sums and DP rows");
}

void DeepseekV4LayerCall::finish_attention(at::Tensor& output) const {
  // UnreducedOutput(group=ATTN_TP); attention TP is the whole TP group at DP1.
  if (attn_tp_all_reduce_) attn_tp_all_reduce_(output);
  else tp_all_reduce_(output);
}

DeepseekV4MoeTransport DeepseekV4LayerCall::bind_moe(const at::Tensor& local,
                                                     const at::Tensor& input_ids) const {
  DeepseekV4MoeTransport transport;
  transport.tp_all_reduce_ = &tp_all_reduce_;
  transport.source_rows_ = local.size(0);
  if (!rows_) {
    transport.input = local;
    transport.input_ids = input_ids;
    return transport;
  }
  // Attention already summed over attention TP, so the rows are replicated
  // there and gathered without a partial sum.
  auto& batch = *rows_->batch;
  if (!batch.dp_padding_mode)
    throw std::logic_error("DeepSeek DP MoE gather requires an MLP-synchronized batch");
  transport.rows_ = rows_.get();
  // Attention and mHC ran on the real rows; the MLP-sync padding rows enter
  // the gather as zeros.
  if (local.size(0) > rows_->local_rows)
    throw std::invalid_argument("DeepSeek MoE operand exceeds its MLP-synchronized rows");
  at::Tensor source = local.size(0) == rows_->local_rows
      ? local.contiguous()
      : at::constant_pad_nd(local, {0, 0, 0, rows_->local_rows - local.size(0)});
  std::optional<at::Tensor> gathered;
  if (rows_->row_transport && batch.global_dp_buffer_len == rows_->tp->world_size() * source.size(0))
    gathered = rows_->row_transport->all_gather(source);
  if (gathered) {
    transport.input = std::move(*gathered);
  } else {
    transport.input = at::empty({batch.global_dp_buffer_len, local.size(1)}, local.options());
    // A large unquantized SUM_LEN gather uses all_gatherv, which writes every
    // DP slot directly, including when the rank sizes differ. Short gathers
    // stay on the group's existing size-invariant reduction path.
    const auto& sizes = batch.global_num_tokens_cpu;
    if (batch.is_extend_in_batch && batch.dp_padding_mode == DpPaddingMode::SUM_LEN &&
        !get_is_capture_mode() && rows_->config->topology.attn_tp_size() == 1 &&
        rows_->config->topology.attn_dp_size() == rows_->tp->world_size() &&
        transport.input.nbytes() > static_cast<std::size_t>(rows_->tp->size_invariant_all_reduce_bytes()) &&
        sizes && static_cast<std::int64_t>(sizes->size()) == rows_->tp->world_size() &&
        std::accumulate(sizes->begin(), sizes->end(), std::int64_t{0}) == batch.global_dp_buffer_len) {
      const auto count = sizes->at(rows_->tp->rank());
      auto shard = source.size(0) >= count
          ? source.narrow(0, 0, count)
          : at::constant_pad_nd(source, {0, 0, 0, count - source.size(0)});
      rows_->tp->all_gatherv(transport.input, shard, *sizes);
    } else {
      dp_gather_replicate(transport.input, source, batch, *rows_->config, *rows_->tp,
                          *rows_->attn_tp, rows_->kernels);
    }
  }
  transport.input_ids = rows_->input_ids_global;
  transport.padding_rows = rows_->moe_padding_rows;
  return transport;
}

bool DeepseekV4LayerCall::moe_parts_eligible() const {
  if (!rows_ || get_is_capture_mode()) return false;
  const auto& batch = *rows_->batch;
  const auto& sizes = batch.global_num_tokens_cpu;
  const auto world = rows_->tp->world_size();
  return batch.dp_padding_mode && batch.is_extend_in_batch &&
      batch.dp_padding_mode == DpPaddingMode::SUM_LEN &&
      rows_->config->topology.attn_tp_size() == 1 && rows_->config->topology.attn_dp_size() == world &&
      sizes && static_cast<std::int64_t>(sizes->size()) == world &&
      std::accumulate(sizes->begin(), sizes->end(), std::int64_t{0}) == batch.global_dp_buffer_len;
}

std::optional<DeepseekV4MoeTransport> DeepseekV4LayerCall::bind_moe_parts(
    const at::Tensor& local, const std::vector<at::Tensor>& parts,
    std::vector<at::Tensor>& gathered) const {
  if (!moe_parts_eligible()) return std::nullopt;
  auto& batch = *rows_->batch;
  const auto& sizes = batch.global_num_tokens_cpu;
  const auto count = sizes->at(rows_->tp->rank());
  if (local.size(0) > rows_->local_rows)
    throw std::invalid_argument("DeepSeek MoE gathered parts exceed the local DP rows");
  gathered.clear();
  for (const auto& part : parts) {
    if (part.size(0) != local.size(0) || part.dim() != 2)
      throw std::invalid_argument("DeepSeek MoE gathered parts must align with the local rows");
    auto shard = part.size(0) >= count
        ? part.narrow(0, 0, count).contiguous()
        : at::constant_pad_nd(part, {0, 0, 0, count - part.size(0)});
    auto out = at::empty({batch.global_dp_buffer_len, part.size(1)}, part.options());
    rows_->tp->all_gatherv(out, shard, *sizes);
    gathered.push_back(std::move(out));
  }
  DeepseekV4MoeTransport transport;
  transport.tp_all_reduce_ = &tp_all_reduce_;
  transport.source_rows_ = local.size(0);
  transport.rows_ = rows_.get();
  transport.input = at::empty({batch.global_dp_buffer_len, local.size(1)}, local.options());
  transport.input_ids = rows_->input_ids_global;
  transport.padding_rows = rows_->moe_padding_rows;
  return transport;
}

at::Tensor DeepseekV4MoeTransport::return_sharded_output(
    at::Tensor routed, const at::Tensor& shared, bool use_tp_moe) const {
  if (!use_tp_moe && rows_ && rows_->batch->dp_padding_mode == DpPaddingMode::MAX_LEN &&
      !rows_->batch->is_extend_in_batch && rows_->tp->world_size() > 1 &&
      rows_->config->topology.attn_dp_size() == rows_->tp->world_size() &&
      rows_->config->topology.moe_ep_size() == rows_->tp->world_size()) {
    // MAX_LEN pads the collective sizes uniformly, including idle peers.
    // The local receive pointer is exactly NCCL's in-place destination.
    routed.add_(shared);
    // The same ring-ordered sum over the pull plane where the group proved
    // it equal (DpRowTransport), else the NCCL collective.
    const auto rows = routed.size(0) / rows_->tp->world_size();
    auto local = routed.narrow(0, rows_->tp->rank() * rows, rows);
    if (!rows_->row_transport || !routed.is_contiguous() || routed.size(0) % rows_->tp->world_size() ||
        !rows_->row_transport->ring_reduce_scatter(local, routed))
      local = reduce_scatter_owned_rows(*rows_->tp, routed);
    return local.narrow(0, 0, source_rows_);
  }
  return return_output(routed + shared, use_tp_moe);
}

at::Tensor DeepseekV4MoeTransport::return_sharded_deferred(const FinishSharded& finish, const at::Tensor& shared,
                                                           bool use_tp_moe) const {
  if (!use_tp_moe && rows_ && rows_->batch->dp_padding_mode == DpPaddingMode::MAX_LEN &&
      !rows_->batch->is_extend_in_batch && rows_->tp->world_size() > 1 &&
      rows_->config->topology.attn_dp_size() == rows_->tp->world_size() &&
      rows_->config->topology.moe_ep_size() == rows_->tp->world_size()) {
    const auto world = rows_->tp->world_size();
    const auto rows = shared.size(0) / world;
    at::Tensor routed;
    if (rows_->row_transport && shared.size(0) % world == 0) {
      if (auto stage = rows_->row_transport->ring_stage(rows); stage.defined()) {
        routed = finish(shared, stage);
        if (routed.data_ptr() == stage.data_ptr()) {
          // Peers read the stage until this rank's launch ends, so the local
          // slot is returned into its own rows.
          auto local = at::empty({rows, shared.size(1)}, shared.options());
          if (!rows_->row_transport->ring_reduce_scatter(local, routed))
            throw std::logic_error("ring reduce-scatter declined the rows it staged");
          return local.narrow(0, 0, source_rows_);
        }
      }
    }
    if (!routed.defined()) routed = finish(shared, {});
    auto local = routed.narrow(0, rows_->tp->rank() * rows, rows);
    if (!rows_->row_transport || !routed.is_contiguous() || routed.size(0) % world ||
        !rows_->row_transport->ring_reduce_scatter(local, routed))
      local = reduce_scatter_owned_rows(*rows_->tp, routed);
    return local.narrow(0, 0, source_rows_);
  }
  return return_output(finish(shared, {}), use_tp_moe);
}

at::Tensor DeepseekV4MoeTransport::return_output(at::Tensor output) const {
  return return_output(std::move(output), false);
}
at::Tensor DeepseekV4MoeTransport::return_output(at::Tensor output, bool use_tp_moe) const {
  // Explicit per-shard sizes when each attention-DP rank is also a whole
  // expert partition.
  if (!use_tp_moe && rows_ && rows_->tp->world_size() > 1 &&
      rows_->config->topology.attn_dp_size() == rows_->tp->world_size() &&
      rows_->config->topology.moe_ep_size() == rows_->tp->world_size()) {
    const auto& sizes = rows_->batch->global_num_tokens_cpu.value();
    auto local = at::empty({sizes.at(rows_->tp->rank()), output.size(1)}, output.options());
    if (std::all_of(sizes.begin(), sizes.end(), [&](auto n) { return n == sizes.front(); }))
      rows_->tp->reduce_scatter_tensor(local, output);
    else
      rows_->tp->reduce_scatterv(local, output, sizes);
    return local.narrow(0, 0, source_rows_);
  }
  if (rows_ && rows_->row_transport && output.is_contiguous() &&
      output.size(0) == rows_->tp->world_size() * rows_->local_rows) {
    // The reduce-scatter half of the all-reduce the TP sum would run: this
    // shard's rows of the same sum (DpRowTransport).
    at::Tensor local = at::empty({rows_->local_rows, output.size(1)}, output.options());
    if (rows_->row_transport->reduce_scatter(local, output))
      return local.size(0) == source_rows_ ? local : local.narrow(0, 0, source_rows_);
  }
  // A partial output: its MOE_OUTPUT (TP) sum precedes the row return.
  (*tp_all_reduce_)(output);
  if (!rows_) return output;
  at::Tensor local = at::empty({rows_->local_rows, output.size(1)}, output.options());
  dp_scatter(local, output, *rows_->batch, *rows_->config, rows_->kernels);
  return local.size(0) == source_rows_ ? local : local.narrow(0, 0, source_rows_);
}

DeepseekV4LayerCall make_deepseek_v4_dp_layer_call(
    ForwardBatch& batch, const DeepseekV4DpAttention& dp,
    std::function<void(at::Tensor&)> tp_all_reduce, const at::Tensor& gate_ids) {
  if (!dp.tp || !dp.attn_tp || !dp.kernels || !batch.dp_padding_mode ||
      !batch.global_num_tokens_cpu || !batch.input_ids.defined() ||
      (gate_ids.defined() && gate_ids.sizes() != batch.input_ids.sizes()))
    throw std::logic_error("DeepSeek attention DP requires an MLP-synchronized batch");
  auto rows = std::make_shared<DeepseekV4DpRows>();
  rows->batch = &batch;
  rows->config = &dp.config;
  rows->tp = dp.tp.get();
  rows->attn_tp = dp.attn_tp.get();
  rows->kernels = dp.kernels;
  rows->local_rows = batch.input_ids.size(0);
  // Equal MAX_LEN slots, one TP rank per shard: the gather and the return
  // ride the custom all-reduce planes (DpRowTransport).
  if (dp.row_transport && batch.dp_padding_mode == DpPaddingMode::MAX_LEN &&
      dp.config.topology.attn_tp_size() == 1 &&
      dp.config.topology.attn_dp_size() == dp.tp->world_size())
    rows->row_transport = dp.row_transport.get();
  // The hash gates' token ids, gathered once in the MoE row layout.
  at::Tensor local_ids = (gate_ids.defined() ? gate_ids : batch.input_ids).reshape({-1, 1}).clone();
  // A MAX_LEN gather of request windows carries every shard's padding up to the
  // widest shard (or graph bucket). Each shard's live-row flags ride the same
  // gather so the MoE leaves the padding rows undispatched.
  const at::Tensor live = batch.dp_padding_mode == DpPaddingMode::MAX_LEN
      ? dp_uniform_live_rows(batch) : at::Tensor{};
  if (live.defined()) local_ids = at::cat({local_ids, live.to(local_ids.scalar_type())}, 1);
  at::Tensor gathered = at::empty({batch.global_dp_buffer_len, local_ids.size(1)}, local_ids.options());
  dp_gather_replicate(gathered, local_ids, batch, dp.config, *dp.tp, *dp.attn_tp, dp.kernels);
  if (live.defined()) {
    rows->input_ids_global = gathered.select(1, 0).contiguous();
    rows->moe_padding_rows = gathered.narrow(1, 1, 1).eq(0);
  } else {
    rows->input_ids_global = gathered.view({-1});
  }
  if (batch.tbo_first_tokens && batch.dp_padding_mode == DpPaddingMode::SUM_LEN) {
    rows->two_batch = std::make_shared<TwoBatchOverlap>(*dp.tp, *batch.global_num_tokens_cpu,
        *batch.tbo_first_tokens, batch.input_ids.get_device());
  }
  auto attn_tp = dp.attn_tp;
  return DeepseekV4LayerCall(std::move(tp_all_reduce),
                             [attn_tp](at::Tensor& tensor) {
                               std::vector<at::Tensor> values{tensor};
                               attn_tp->all_reduce_sum(values);
                               tensor = std::move(values.front());
                             }, std::move(rows));
}

DeepseekV4LayerCall make_deepseek_v4_late_dp_layer_call(
    ForwardBatch& batch, const DeepseekV4DpAttention& dp,
    std::function<void(at::Tensor&)> tp_all_reduce, std::int64_t local_rows,
    const at::Tensor& gate_ids) {
  if (!dp.tp || !dp.attn_tp || !dp.kernels ||
      batch.dp_padding_mode != DpPaddingMode::SUM_LEN || !batch.global_num_tokens_cpu ||
      local_rows < 0 || (gate_ids.defined() && gate_ids.size(0) != local_rows))
    throw std::logic_error("DeepSeek late-layer DP requires the late-layer row counts");
  auto rows = std::make_shared<DeepseekV4DpRows>();
  rows->batch = &batch;
  rows->config = &dp.config;
  rows->tp = dp.tp.get();
  rows->attn_tp = dp.attn_tp.get();
  rows->kernels = dp.kernels;
  rows->local_rows = local_rows;
  if (gate_ids.defined()) {
    // The compact tail ids in the late MoE layout.
    at::Tensor local_ids = gate_ids.reshape({-1, 1}).clone();
    rows->input_ids_global = at::empty({batch.global_dp_buffer_len, 1}, local_ids.options());
    dp_gather_replicate(rows->input_ids_global, local_ids, batch, dp.config,
                        *dp.tp, *dp.attn_tp, dp.kernels);
    rows->input_ids_global = rows->input_ids_global.view({-1});
  }
  auto attn_tp = dp.attn_tp;
  return DeepseekV4LayerCall(std::move(tp_all_reduce),
                             [attn_tp](at::Tensor& tensor) {
                               std::vector<at::Tensor> values{tensor};
                               attn_tp->all_reduce_sum(values);
                               tensor = std::move(values.front());
                             }, std::move(rows));
}

}  // namespace qvac_grid
