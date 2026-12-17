#include "qvac_grid/models/qwen4_exp/qwen_dp_rows.h"

#include "qvac_grid/model_executor/forward_batch.h"
#include "qvac_grid/models/qwen4_exp/qwen_qsa_attn_backend.h"
#include "qvac_grid/distributed/nccl_group.h"
#include "qvac_grid/speculative/speculative_model.h"

#include <stdexcept>

namespace qvac_grid {
namespace {
const QwenDpAttention& require(const QwenDpAttention& dp, const ForwardBatch& batch,
                               std::int64_t local_rows) {
  if (!dp.tp || !dp.attn_tp || !dp.kernels || dp.config.topology.attn_dp_size() <= 1 ||
      !batch.dp_padding_mode || !batch.global_num_tokens_cpu ||
      !batch.global_num_tokens_gpu.defined() || batch.global_dp_buffer_len <= 0 ||
      local_rows < 0)
    throw std::logic_error("Qwen4Exp attention DP requires an MLP-synchronized batch");
  return dp;
}
}  // namespace

QwenDpRows::QwenDpRows(ForwardBatch& batch, const QwenDpAttention& dp,
                       std::int64_t local_rows)
    : batch_(&batch), dp_(&require(dp, batch, local_rows)),
      context_{dp.config, *dp.tp, *dp.attn_tp, dp.kernels, local_rows} {}

at::Tensor QwenDpRows::gather(const at::Tensor& local) const {
  if (local.dim() < 1 || local.size(0) > local_rows())
    throw std::invalid_argument("Qwen4Exp DP rows exceed their MLP-synchronized count");
  auto padded = local.size(0) == local_rows() ? local.contiguous()
      : at::constant_pad_nd(local, {0, 0, 0, local_rows() - local.size(0)});
  return layer_boundary::dp_gather(std::move(padded), *batch_, context_);
}

at::Tensor QwenDpRows::scatter(const at::Tensor& global, std::int64_t rows) const {
  if (rows < 0 || rows > local_rows())
    throw std::invalid_argument("Qwen4Exp DP scatter rows exceed the local count");
  auto local = layer_boundary::to_dp_local(layer_boundary::DpReturn::SCATTER,
                                           global.contiguous(), *batch_, context_);
  return rows == local.size(0) ? local : local.narrow(0, 0, rows);
}

at::Tensor QwenDpRows::all_reduce_scatter(at::Tensor global, std::int64_t rows) const {
  if (rows < 0 || rows > local_rows())
    throw std::invalid_argument("Qwen4Exp DP scatter rows exceed the local count");
  auto local = layer_boundary::all_reduce_to_dp_local(*dp_->tp, std::move(global), *batch_,
                                                      context_);
  return rows == local.size(0) ? local : local.narrow(0, 0, rows);
}

namespace {
ForwardBatch dp_row_batch(const at::Device& device, ForwardMode mode, std::int64_t requests,
                          std::int64_t tokens) {
  if (requests < 0 || tokens < 0)
    throw std::invalid_argument("Qwen4Exp DP phase rows must be nonnegative");
  ForwardBatch batch;
  batch.device = device;
  batch.forward_mode = mode;
  batch.batch_size = requests;
  const auto options = at::TensorOptions().device(device);
  batch.input_ids = at::zeros({tokens}, options.dtype(at::kLong));
  batch.positions = at::zeros({tokens}, options.dtype(at::kLong));
  batch.seq_lens = at::ones({requests}, options.dtype(at::kInt));
  batch.req_pool_indices = at::zeros({requests}, options.dtype(at::kLong));
  batch.seq_lens_cpu.assign(static_cast<std::size_t>(requests), 1);
  batch.req_pool_indices_cpu.assign(static_cast<std::size_t>(requests), 0);
  return batch;
}
}  // namespace

ForwardBatch qwen_dp_phase_batch(const QwenDpAttention& dp, const SpeculativeDpStep& step,
                                 const at::Device& device, ForwardMode mode, std::int64_t width,
                                 bool draft, std::int64_t requests, bool can_run_graph) {
  if (width <= 0) throw std::invalid_argument("Qwen4Exp DP phase requires a positive width");
  auto batch = dp_row_batch(device, requests ? mode : ForwardMode::IDLE, requests,
                            requests * width);
  auto input = std::make_shared<QsaMetadataInput>();
  input->width = width;
  input->draft = draft;
  batch.spec_info = std::move(input);
  batch.init_speculative_mlp_sync_fields(step.num_tokens, step.num_tokens_for_logprob,
                                         can_run_graph);
  batch.prepare_mlp_sync_batch(dp.config, 1, dp.kernels);
  return batch;
}

ForwardBatch qwen_dp_prefill_batch(const QwenDpAttention& dp, const SpeculativeDpStep& step,
                                   const at::Device& device, std::int64_t tokens) {
  // An extend batch (an idle shard's rows join as an empty extend).
  auto batch = dp_row_batch(device, ForwardMode::EXTEND, 0, tokens);
  ScheduleBatch sync;
  sync.is_extend_in_batch = true;
  sync.global_num_tokens = step.num_tokens;
  sync.global_num_tokens_for_logprob = step.num_tokens_for_logprob;
  batch.init_mlp_sync_fields(sync, tokens);
  batch.prepare_mlp_sync_batch(dp.config, 1, dp.kernels);
  return batch;
}

}  // namespace qvac_grid
