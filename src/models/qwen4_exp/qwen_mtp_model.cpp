#include "qvac_grid/layers/norm/gemma_rms_norm.h"
#include "qvac_grid/models/qwen4_exp/qwen_mtp_model.h"
#include "qvac_grid/models/qwen4_exp/qwen_positions.h"
#include "qvac_grid/models/qwen4_exp/qwen_mtp_sparse_indices.h"
#include "qvac_grid/model_executor/forward_batch.h"
#include "qvac_grid/model_executor/forward_context.h"
#include "qvac_grid/model_executor/model_runner.h"

#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>

#include <algorithm>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <unordered_set>
#include <stdexcept>
#include <utility>

#include "qvac_grid/kernels/batch_invariant_ops.h"
#include "qvac_grid/models/qwen4_exp/qwen_package_kernels.h"
#include "qvac_grid/model_executor/runtime_options.h"
#include "qvac_grid/kernels/triton_specialization.h"

namespace qvac_grid {

void QwenMtpModel::load_weights(TorchCheckpoint &checkpoint) {
  qwen4_exp_load_weights(weight_parameters_, checkpoint, true);
}

namespace {

constexpr std::int64_t kKvPageSize = 64;
constexpr std::int64_t kKvHeadDimension = 256;

at::Tensor state_index(std::int64_t state_slot, const at::Device &device) {
  return at::tensor({state_slot},
                    at::TensorOptions().device(device).dtype(at::kInt));
}

std::int64_t next_power_of_two(std::int64_t value) {
  std::int64_t power = 1;
  while (power < value)
    power <<= 1;
  return power;
}

} // namespace

// The attention-DP rows of one draft forward: the phase's MLP-synchronized
// counts (qwen_dp_phase_batch / qwen_dp_prefill_batch) for the MoE row
// transport and the shared LM head's exchange while the forward runs.
class QwenMtpModel::DpForward final {
public:
  // An eager forward's phase counts.
  DpForward(QwenMtpModel &model, ForwardBatch &&batch)
      : model_(model), owned_(std::move(batch)),
        rows_(*owned_, *model.dp_, owned_->input_ids.size(0)) {
    enter(false);
  }
  // A captured bucket's static batch (equal per-shard counts): the graph
  // runners select the accepted row before the head.
  DpForward(QwenMtpModel &model, ForwardBatch &captured)
      : model_(model), rows_(captured, *model.dp_, captured.input_ids.size(0)) {
    enter(true);
  }
  DpForward(const DpForward &) = delete;
  DpForward &operator=(const DpForward &) = delete;
  ~DpForward() {
    model_.dp_rows_ = nullptr;
    model_.dp_select_first_ = false;
  }
  [[nodiscard]] const QwenDpRows &rows() const noexcept { return rows_; }

private:
  void enter(bool select_first) {
    if (model_.dp_rows_) throw std::logic_error("nested Qwen MTP DP forwards");
    model_.dp_rows_ = &rows_;
    model_.dp_select_first_ = select_first;
  }
  QwenMtpModel &model_;
  std::optional<ForwardBatch> owned_;
  QwenDpRows rows_;
};

class QwenMtpModel::DraftTopk1 final {
public:
  // The split argmax compiles at run time through the Qwen4Exp kernel package.
  explicit DraftTopk1(int device_index)
      : device_(at::kCUDA, device_index),
        kernels_(&qwen_package_kernels(device_index)) {}

  [[nodiscard]] at::Tensor select(const at::Tensor &logits,
                                  const at::Tensor &positions,
                                  at::Tensor &draft_tokens,
                                  std::int64_t column) const {
    const std::int64_t rows = logits.dim() == 2 ? logits.size(0) : 0;
    if (rows <= 0 || logits.scalar_type() != at::kFloat ||
        !logits.is_contiguous() || logits.device() != device_ ||
        positions.sizes() != at::IntArrayRef({rows}) ||
        positions.scalar_type() != at::kLong || positions.device() != device_ ||
        draft_tokens.dim() != 2 || draft_tokens.size(0) != rows ||
        draft_tokens.scalar_type() != at::kLong ||
        draft_tokens.device() != device_ || (column < 1 || column >= draft_tokens.size(1))) {
      throw std::invalid_argument("invalid draft top-k=1 inputs");
    }

    // Draft top-1: BLOCK 8192, num_splits cdiv(vocab, BLOCK); partial argmax
    // over grid (bs, num_splits) with num_warps 8, finalize over grid (bs,)
    // with BLOCK next_power_of_2(num_splits) and num_warps 1, writing
    // draft_tokens[:, column].
    constexpr std::int64_t kBlock = 8192;
    const std::int64_t batch = logits.size(0);
    const std::int64_t vocab_size = logits.size(1);
    const std::int64_t num_splits = (vocab_size + kBlock - 1) / kBlock;
    c10::cuda::CUDAGuard guard(device_);
    const auto stream = c10::cuda::getCurrentCUDAStream(device_.index());
    const CUstream cu_stream = reinterpret_cast<CUstream>(stream.stream());
    at::Tensor partial_values = at::empty(
        {batch, num_splits}, logits.options().dtype(at::kFloat));
    at::Tensor partial_indices = at::empty(
        {batch, num_splits}, logits.options().dtype(at::kInt));
    at::Tensor topk_probability =
        at::empty({batch, 1}, logits.options().dtype(at::kFloat));
    at::Tensor topk_index =
        at::empty({batch, 1}, logits.options().dtype(at::kLong));
    const PackageKernels &kernels = *kernels_;

    TritonLaunchArgs partial;
    partial.pointer(logits).pointer(partial_values).pointer(partial_indices)
        .integer(logits.stride(0)).constexpr_int(vocab_size)
        .constexpr_int(num_splits).constexpr_int(kBlock);
    kernels.launch_triton(
        "_draft_topk1_partial_argmax_kernel", partial,
        "{'num_warps': 8, 'debug': False, 'instrumentation_mode': ''}",
        {static_cast<std::uint32_t>(batch),
         static_cast<std::uint32_t>(num_splits), 1},
        cu_stream);

    // draft_token_column is a plain Python int: Triton folds column 1 into a
    // constexpr and keeps column 2 a runtime i32, as integer() does.
    TritonLaunchArgs finalize;
    finalize.pointer(partial_values).pointer(partial_indices)
        .pointer(topk_probability).pointer(topk_index).pointer(positions)
        .pointer(draft_tokens).integer(draft_tokens.stride(0)).integer(column)
        .constexpr_int(num_splits).constexpr_bool(true)
        .constexpr_int(next_power_of_two(num_splits));
    kernels.launch_triton(
        "_draft_topk1_finalize_kernel", finalize,
        "{'num_warps': 1, 'debug': False, 'instrumentation_mode': ''}",
        {static_cast<std::uint32_t>(batch), 1, 1}, cu_stream);
    return topk_index.view({batch});
  }

private:
  at::Device device_;
  const PackageKernels *kernels_;
};

QwenMtpModel::QwenMtpModel(TorchCheckpoint &checkpoint,
                           const QwenModelConfig &config,
                           const QwenKernelArtifacts &artifacts,
                           std::vector<int> devices, std::int64_t state_slots,
                           std::int64_t max_sequence_length,
                           std::shared_ptr<NcclGroup> group,
                           QwenTextModelDecode &target_model,
                           std::int64_t max_prefill_tokens, std::int64_t verify_width,
                           const QwenDpAttention *dp)
    : config_(config), target_(&target_model), dp_(dp),
      devices_(std::move(devices)), state_slots_(state_slots),
      max_sequence_length_(max_sequence_length), group_(std::move(group)) {
  checkpoint_ = &checkpoint;
  if (devices_.empty() || state_slots_ <= 1 || max_sequence_length <= 0 ||
      !group_ || (dp_ && (devices_.size() != 1 || !dp_->attn_tp))) {
    throw std::invalid_argument("invalid Qwen MTP runtime configuration");
  }

  set_embed_and_head(
      [&target_model](const at::Tensor& ids) { return target_model.embed_base_tokens(ids); },
      [&target_model](const at::Tensor& hidden, const at::Tensor& rows) {
        // LogitsProcessor casts gathered logits before draft_topk1_postprocess.
        return target_model.head_logits(rows.defined()
            ? hidden.index_select(0, rows) : hidden).to(at::kFloat);
      });

  // A private copy of the target config for the embedded next-N model: one
  // full-attention layer and no PLE.
  config_.num_hidden_layers = 1;
  config_.layer_types = {"full_attention"};
  config_.ple_layer_ids.clear();
  draft_topk1_ = std::make_unique<DraftTopk1>(devices_.front());
  shared_sparse_indices_.resize(static_cast<std::size_t>(state_slots_));
  shared_sparse_capture_lengths_.assign(static_cast<std::size_t>(state_slots_),
                                        -1);

  initialize_qwen_weight_registries(weight_parameters_, devices_, true);
  allocations_.resize(devices_.size());
  for (std::size_t rank = 0; rank < devices_.size(); ++rank) {
    const at::Device device(at::kCUDA, devices_[rank]);
    // GemmaRMSNorm on CUDA, deterministic inference included, is FlashInfer's
    // runtime-compiled norm, not decomposed ATen math.
    const auto &norm_kernels = qwen_package_kernels(devices_[rank]);
    add_input_fusion(device,
                     std::make_unique<Qwen4ExpMTPInputFusion>(
                         checkpoint, config_.hidden_size, config_.hc_count,
                         config_.rms_norm_eps, norm_kernels, device,
                         deterministic_inference() ? &norm_kernels : nullptr,
                         &weight_parameters_.at(devices_[rank])));
    add_output_layer(std::make_unique<Qwen4ExpModelOutput>(
        checkpoint, "mtp", device,
        config_.hc_count, config_.hidden_size, config_.hc_lowrank,
        config_.rms_norm_eps, &weight_parameters_.at(devices_[rank])));
    allocations_[rank].resize(static_cast<std::size_t>(state_slots_));
  }

  set_decoder(std::make_unique<QwenDecoderLayerDecode>(
      checkpoint, config_, 0, QwenAttentionKind::Qsa, artifacts, devices_,
      state_slots_, max_sequence_length, group_,
      std::vector<std::shared_ptr<PagedAttentionKvPool>>{},
      std::vector<std::shared_ptr<MambaStatePool>>{}, "mtp.layers.0.",
      /*defer_memory_pools=*/true, LinearAttnBackendOptions{}, &weight_parameters_, max_prefill_tokens,
      verify_width, dp_ ? dp_->attn_tp : nullptr));
}

void QwenMtpModel::set_dp_step(const SpeculativeDpStep *step) {
  if (step && !dp_)
    throw std::logic_error("Qwen MTP speculative DP step without attention DP");
  dp_step_ = step;
}

void QwenMtpModel::forward_idle(ForwardMode mode, std::int64_t width, AttentionBackend &) {
  if (!dp_ || !dp_step_)
    throw std::logic_error("idle Qwen MTP draft requires a synchronized DP round");
  const at::Device device(at::kCUDA, devices_.front());
  DpForward forward(*this, mode == ForwardMode::EXTEND
      ? qwen_dp_prefill_batch(*dp_, *dp_step_, device, 0)
      : qwen_dp_phase_batch(*dp_, *dp_step_, device, mode, width, true, 0));
  // An IDLE draft batch: no MTP fusion or attention; the FFN boundary and the
  // LM head's DP exchange run with no local rows.
  decoder().forward_idle(forward.rows());
  (void)target_->dp_head_logits(
      at::empty({0, config_.hidden_size}, at::TensorOptions().device(device).dtype(at::kBFloat16)),
      forward.rows());
}

QwenMtpModel::~QwenMtpModel() = default;

void QwenMtpModel::attach_runner(ModelRunner& runner, std::size_t drafts) {
  if (runner_) throw std::logic_error("Qwen MTP runner already attached");
  runner_ = &runner;
  auto extend = make_qsa_draft_attention_backend(qsa_backend_);
  attention_backend_ = extend.get();
  runner.set_draft_attention_backends(make_qsa_draft_decode_backends(drafts),
                                      std::move(extend));
}

void QwenMtpModel::load_weights() {
  if (!runner_ || !checkpoint_) throw std::logic_error("Qwen MTP weights require its runner, once");
  load_weights(*checkpoint_);
  checkpoint_ = nullptr;
}

void QwenMtpModel::bind_paged_memory_pools(
    const std::vector<std::shared_ptr<PagedAttentionKvPool>>& kv,
    const std::vector<std::shared_ptr<MambaStatePool>>&) {
  if (!runner_ || !kv_pools_.empty() || kv.size() != devices_.size())
    throw std::logic_error("Qwen MTP requires its runner-owned paged pools, once");
  kv_pools_ = kv;
  for (const auto& pool : kv_pools_)
    kv_allocators_.push_back(std::make_unique<PagedSequenceAllocator>(*pool));
  decoder().register_memory_pools(kv_pools_, {});
  for (const auto& pool : kv_pools_) pool->allocate_storage();
  decoder().bind_memory_pool_storage();
}

bool QwenMtpModel::begin_sequence(std::int64_t state_slot) {
  if (state_slot <= 0 || state_slot >= state_slots_)
    throw std::out_of_range("MTP state slot is out of range");
  const std::size_t slot = static_cast<std::size_t>(state_slot);
  for (const auto &rank : allocations_) {
    if (rank[slot])
      return false;
  }
  std::vector<PagedSequenceAllocation> created;
  created.reserve(kv_pools_.size());
  for (std::size_t rank = 0; rank < kv_pools_.size(); ++rank) {
    auto allocation = kv_allocators_[rank]->allocate_sequence(state_slot);
    if (!allocation) {
      for (std::size_t prior = 0; prior < created.size(); ++prior)
        kv_allocators_[prior]->release(created[prior]);
      return false;
    }
    created.push_back(*allocation);
  }
  for (std::size_t rank = 0; rank < created.size(); ++rank)
    allocations_[rank][slot] = created[rank];
  shared_sparse_indices_[slot].clear();
  shared_sparse_capture_lengths_[slot] = -1;
  decoder().prepare_sequence(state_slot, 0);
  return true;
}

void QwenMtpModel::begin_external_sequence(std::int64_t state_slot,
                                           std::int64_t prefix_length) {
  if (state_slot <= 0 || state_slot >= state_slots_ || prefix_length < 0)
    throw std::out_of_range("invalid external MTP sequence");
  const std::size_t slot = static_cast<std::size_t>(state_slot);
  for (const auto &rank : allocations_) {
    if (rank[slot])
      throw std::logic_error("MTP sequence slot is already active");
  }
  for (std::size_t rank = 0; rank < kv_pools_.size(); ++rank) {
    auto allocation = kv_allocators_[rank]->allocate_external_sequence(state_slot);
    if (!allocation)
      throw std::logic_error("external MTP sequence KV slot is busy");
    allocations_[rank][slot] = *allocation;
  }
  shared_sparse_indices_[slot].clear();
  shared_sparse_capture_lengths_[slot] = -1;
  decoder().prepare_sequence(state_slot, prefix_length);
}

void QwenMtpModel::assign_locations(std::int64_t state_slot, std::int64_t start,
                                    std::span<const std::int32_t> locations) {
  if (state_slot <= 0 || state_slot >= state_slots_)
    throw std::out_of_range("MTP state slot is out of range");
  const std::size_t slot = static_cast<std::size_t>(state_slot);
  for (std::size_t rank = 0; rank < kv_pools_.size(); ++rank) {
    if (!allocations_[rank][slot])
      throw std::logic_error("MTP KV placement for an inactive sequence");
    kv_allocators_[rank]->assign_locations(*allocations_[rank][slot], start, locations);
  }
}

bool QwenMtpModel::reserve_sequence(std::int64_t state_slot,
                                    std::int64_t target_length) {
  if (state_slot <= 0 || state_slot >= state_slots_ || target_length < 0)
    throw std::out_of_range("invalid MTP sequence reservation");
  const std::size_t slot = static_cast<std::size_t>(state_slot);
  std::vector<std::int64_t> previous;
  previous.reserve(kv_pools_.size());
  for (std::size_t rank = 0; rank < kv_pools_.size(); ++rank) {
    if (!allocations_[rank][slot])
      throw std::logic_error("MTP sequence is not active");
    previous.push_back(kv_allocators_[rank]->sequence_length(state_slot));
    if (!kv_allocators_[rank]->reserve(*allocations_[rank][slot], target_length,
                                  false)) {
      for (std::size_t prior = 0; prior < rank; ++prior) {
        kv_allocators_[prior]->truncate(*allocations_[prior][slot], previous[prior]);
      }
      return false;
    }
  }
  // The draft writes every token it reserves (prefill, draft steps), and a
  // rejected draft suffix is dropped with truncate_sequence. Commit the
  // reserved length, so sequence_length() is the draft's committed length the
  // speculative step compares with the target's (the pool's reserve() only
  // maps pages since committed and reserved lengths were separated).
  for (std::size_t rank = 0; rank < kv_pools_.size(); ++rank)
    kv_allocators_[rank]->commit(*allocations_[rank][slot], target_length);
  return true;
}

void QwenMtpModel::truncate_sequence(std::int64_t state_slot,
                                     std::int64_t target_length) {
  if (state_slot <= 0 || state_slot >= state_slots_)
    throw std::out_of_range("MTP state slot is out of range");
  const std::size_t slot = static_cast<std::size_t>(state_slot);
  for (std::size_t rank = 0; rank < kv_pools_.size(); ++rank) {
    if (!allocations_[rank][slot])
      throw std::logic_error("MTP sequence is not active");
    kv_allocators_[rank]->truncate(*allocations_[rank][slot], target_length);
  }
  decoder().prepare_sequence(state_slot, target_length);
}

void QwenMtpModel::end_sequence(std::int64_t state_slot) {
  if (state_slot <= 0 || state_slot >= state_slots_)
    throw std::out_of_range("MTP state slot is out of range");
  const std::size_t slot = static_cast<std::size_t>(state_slot);
  for (std::size_t rank = 0; rank < kv_pools_.size(); ++rank) {
    if (allocations_[rank][slot]) {
      kv_allocators_[rank]->release(*allocations_[rank][slot]);
      allocations_[rank][slot].reset();
    }
  }
  shared_sparse_indices_[slot].clear();
  shared_sparse_capture_lengths_[slot] = -1;
  decoder().prepare_sequence(state_slot, 0);
}

std::int64_t QwenMtpModel::sequence_length(std::int64_t state_slot) const {
  return kv_allocators_.front()->sequence_length(state_slot);
}


SpeculativeDraftOutput
QwenMtpModel::finish(std::vector<at::Tensor> branches,
                      const at::Tensor &select_index) const {
  if (dp_rows_ && dp_select_first_) {
    auto output = forward_output(branches.front(), {}, select_index);
    return {target_->dp_head_logits(output.logits_hidden, *dp_rows_).to(at::kFloat),
            std::move(output.hidden)};
  }
  if (dp_rows_) {
    // The eager draft forward under attention DP: every row is a logits row of
    // the batch's DP counts; draft extend selects the accepted row after the
    // head (its captured runner selects first).
    auto output = forward_output(branches.front());
    auto logits = target_->dp_head_logits(output.logits_hidden, *dp_rows_).to(at::kFloat);
    if (select_index.defined()) {
      logits = logits.index_select(0, select_index);
      output.hidden = output.hidden.index_select(0, select_index);
    }
    return {std::move(logits), std::move(output.hidden)};
  }
  auto output = forward_output(branches.front(), {}, select_index);
  return {compute_logits(output.logits_hidden),
          std::move(output.hidden)};
}

void QwenMtpModel::capture_sparse_indices(std::int64_t state_slot,
                                          const at::Tensor &positions) {
  const std::size_t slot = static_cast<std::size_t>(state_slot);
  std::vector<at::Tensor> selected = decoder().qsa_selected_tokens();
  if (selected.size() != devices_.size() || !qwen_valid_positions(positions) || positions.size(1) <= 0) {
    shared_sparse_indices_[slot].clear();
    shared_sparse_capture_lengths_[slot] = -1;
    return;
  }
  for (at::Tensor &rank : selected) {
    if (!rank.defined() || rank.dim() != 2 || rank.size(0) <= 0) {
      shared_sparse_indices_[slot].clear();
      shared_sparse_capture_lengths_[slot] = -1;
      return;
    }
    rank = rank.narrow(0, rank.size(0) - 1, 1).clone();
  }
  shared_sparse_indices_[slot] = std::move(selected);
  shared_sparse_capture_lengths_[slot] = qwen_sequence_positions(positions)
                                             .select(0, positions.size(1) - 1)
                                             .item<std::int64_t>() +
                                         1;
}

void QwenMtpModel::capture_sparse_indices_batch(const at::Tensor &state_indices,
                                                const at::Tensor &positions) {
  if (state_indices.dim() != 1 || !qwen_valid_positions(positions) || positions.size(1) != state_indices.size(0)) {
    throw std::invalid_argument("invalid batched sparse-index metadata");
  }
  const at::Tensor slots = state_indices.to(at::kCPU).to(at::kInt).contiguous();
  const auto *slot_data = slots.const_data_ptr<std::int32_t>();
  std::vector<at::Tensor> selected = decoder().qsa_selected_tokens();
  if (selected.size() != devices_.size())
    return;
  for (std::int64_t row = 0; row < slots.numel(); ++row) {
    const std::int64_t slot = slot_data[row];
    if (slot <= 0 || slot >= state_slots_)
      throw std::out_of_range("MTP batch state slot is out of range");
    std::vector<at::Tensor> row_indices;
    row_indices.reserve(selected.size());
    bool valid = true;
    for (const at::Tensor &rank : selected) {
      if (!rank.defined() || rank.dim() != 2 || rank.size(0) != slots.numel()) {
        valid = false;
        break;
      }
      row_indices.push_back(rank.narrow(0, row, 1).clone());
    }
    if (!valid) {
      shared_sparse_indices_[static_cast<std::size_t>(slot)].clear();
      shared_sparse_capture_lengths_[static_cast<std::size_t>(slot)] = -1;
      continue;
    }
    shared_sparse_indices_[static_cast<std::size_t>(slot)] =
        std::move(row_indices);
    shared_sparse_capture_lengths_[static_cast<std::size_t>(slot)] =
        qwen_sequence_positions(positions).select(0, row).item<std::int64_t>() + 1;
  }
}

std::vector<at::Tensor>
QwenMtpModel::reusable_sparse_indices(std::int64_t state_slot,
                                      const at::Tensor &positions) const {
  const std::size_t slot = static_cast<std::size_t>(state_slot);
  const std::int64_t captured = shared_sparse_capture_lengths_[slot];
  if (captured < 0 || captured % 4 != 0 || !qwen_valid_positions(positions) || positions.size(1) != 1 ||
      shared_sparse_indices_[slot].size() != devices_.size()) {
    return {};
  }
  const std::int64_t current =
      qwen_sequence_positions(positions).select(0, 0).item<std::int64_t>();
  const std::int64_t tail = current - captured + 1;
  if (tail <= 0 || tail > 3)
    return {};
  const std::int64_t base_valid = std::min<std::int64_t>(512, captured / 4) * 4;
  std::vector<at::Tensor> result;
  result.reserve(devices_.size());
  for (const at::Tensor &captured_indices : shared_sparse_indices_[slot]) {
    if (!captured_indices.defined() || captured_indices.dim() != 2 ||
        captured_indices.size(0) != 1 ||
        base_valid + tail > captured_indices.size(1)) {
      return {};
    }
    at::Tensor indices = captured_indices.clone();
    indices.narrow(1, base_valid, tail)
        .copy_(at::arange(
                   captured, current + 1,
                   at::TensorOptions().device(indices.device()).dtype(at::kInt))
                   .view({1, tail}));
    if (base_valid + tail < indices.size(1)) {
      indices.narrow(1, base_valid + tail, indices.size(1) - base_valid - tail)
          .fill_(-1);
    }
    result.push_back(std::move(indices));
  }
  return result;
}

void QwenMtpModel::configure_prefill_graphs(
    std::vector<std::int64_t> buckets, std::int64_t max_live_tokens,
    c10::MempoolId_t pool) {
  if (prefill_graph_runner_ || pending_prefill_graphs_)
    throw std::logic_error("Qwen4Exp MTP prefill graphs were already configured");
  CudaGraphInit::Prefill init;
  init.token_buckets = std::move(buckets);
  init.max_capture_tokens = max_live_tokens;
  init.breakable = true;
  init.breakable_pool = pool;
  init.capture_barrier = [this] { group_->barrier(); };
  init.model = this;
  init.on_built = [this](PrefillCudaGraphRunner& runner) { prefill_graph_runner_ = &runner; };
  pending_prefill_graphs_ = std::move(init);
}

CudaGraphInit QwenMtpModel::cuda_graph_init() {
  CudaGraphInit init;
  init.prefill = std::exchange(pending_prefill_graphs_, std::nullopt);
  return init;
}

void QwenMtpModel::release_prefill_graphs() {
  prefill_graph_runner_ = nullptr;
  prefill_batch_ = {};
  decoder().release_prefill_bridges();
}

void QwenMtpModel::capture_prefill_shape(std::int64_t padded, std::int64_t live) {
  const auto options = at::TensorOptions().device(at::Device(at::kCUDA, devices_.front()));
  const auto ids = at::zeros({live}, options.dtype(at::kLong));
  const auto positions = at::arange(live, ids.options()).unsqueeze(0).repeat({3, 1});
  const auto hidden = at::zeros({live, config_.hc_count * config_.hidden_size},
                                 options.dtype(at::kBFloat16));
  QwenPackedPrefillMetadata metadata;
  metadata.start_locs = {0};
  metadata.sequence_lens = {static_cast<std::int32_t>(live)};
  metadata.state_slots = metadata.recurrent_state_slots = {0};
  metadata.num_prefill_sequences = 1;
  (void)run_breakable_prefill(ids, positions, hidden, metadata, padded, true);
}

void QwenMtpModel::finish_prefill_capture() {
  decoder().reset_state();
  prefill_batch_ = {};
}

std::vector<at::Tensor> QwenMtpModel::run_breakable_prefill(
    const at::Tensor &ids, const at::Tensor &positions,
    const at::Tensor &target_hidden, const QwenPackedPrefillMetadata &metadata,
    std::int64_t padded, bool capture_scratch) {
  ForwardContextScope attention_scope(ForwardContext{*attention_backend_});
  auto &batch = prefill_batch_;
  batch = {};
  batch.gdn_extend_plans.resize(devices_.size());
  batch.ngram_plans.resize(devices_.size());
  batch.qsa_extend_plans.resize(devices_.size());
  batch.num_tokens = ids.numel();
  batch.metadata = metadata;
  batch.capture_scratch = capture_scratch;
  auto padded_ids = at::zeros({padded}, ids.options());
  padded_ids.narrow(0, 0, batch.num_tokens).copy_(ids);
  // 8ff02f582: MTP's target hidden side channel follows the same token bucket
  // as input_ids; only the live prefix is consumed by stateful eager breaks.
  auto padded_hidden = at::zeros({padded, target_hidden.size(1)}, target_hidden.options());
  padded_hidden.narrow(0, 0, batch.num_tokens).copy_(target_hidden);
  BreakableCudaGraph::Tensors inputs{padded_ids, padded_hidden};
  const auto states = at::tensor(metadata.state_slots, at::TensorOptions().dtype(at::kInt));
  for (int device_index : devices_) {
    const at::Device device(at::kCUDA, device_index);
    batch.positions.push_back(positions.to(device));
    batch.token_ids.push_back(ids.to(device));
    batch.states.push_back(states.to(device));
    batch.recurrent_states.push_back(batch.states.back());
    // The captured graph reads the M-RoPE axes; text rows (the only rows a
    // replay serves) carry their sequence position on every axis.
    auto p = at::zeros({kQwenRopeAxes, padded}, positions.options().device(device));
    p.narrow(1, 0, batch.num_tokens).copy_(qwen_rope_positions(batch.positions.back()));
    inputs.push_back(p);
  }
  auto outputs = prefill_graph_runner_->run_breakable(inputs, [this](const auto &stable) {
    BreakableCudaGraph::eager({}, [this](const auto &) {
      if (prefill_batch_.capture_scratch) decoder().reset_state();
      return BreakableCudaGraph::Tensors{};
    });
    return forward_mtp(stable[0], stable[1], [&](auto& layer, HiddenStates branches) {
      const std::vector<at::Tensor> rank_positions(stable.begin() + 2,
                                                   stable.end());
      return layer.forward_breakable_prefill(branches, rank_positions,
                                               prefill_batch_);
    });
  }, [this](const auto &capture) {
    auto collectives = group_->graph_capture();
    capture();
    collectives.finish();
  });
  if (!capture_scratch && std::getenv("QVAC_GRID_PREFILL_GRAPH_TRACE"))
    std::cerr << "prefill_graph draft tokens=" << batch.num_tokens
              << " padded=" << padded << " replay=" << prefill_graph_runner_->breakable_replays() << '\n';
  for (auto &output : outputs) output = output.narrow(0, 0, batch.num_tokens);
  return outputs;
}

SpeculativeDraftOutput
QwenMtpModel::prefill(const at::Tensor &token_ids, const at::Tensor &positions,
                      const at::Tensor &target_hidden_states,
                      std::int64_t state_slot) {
  return prefill_sequence(token_ids, positions, target_hidden_states, state_slot, {});
}

SpeculativeDraftOutput
QwenMtpModel::prefill_sequence(const at::Tensor &token_ids, const at::Tensor &positions,
                               const at::Tensor &target_hidden_states,
                               std::int64_t state_slot, const at::Tensor &input_embeds) {
  ForwardContextScope attention_scope(ForwardContext{*attention_backend_});
  // Supplied embeddings (image requests) run eagerly.
  const auto padded = prefill_graph_runner_ && !input_embeds.defined()
      ? prefill_graph_runner_->padded_num_tokens(token_ids.numel()) : 0;
  std::vector<at::Tensor> branches;
  if (padded > 0) {
    QwenPackedPrefillMetadata metadata;
    metadata.start_locs = {0};
    metadata.sequence_lens = {static_cast<std::int32_t>(token_ids.numel())};
    metadata.state_slots = metadata.recurrent_state_slots = {state_slot};
    metadata.num_prefill_sequences = 1;
    branches = run_breakable_prefill(token_ids, positions, target_hidden_states,
                                    metadata, padded);
  } else {
    branches = forward_mtp(
        token_ids, target_hidden_states, [&](auto& layer, HiddenStates branches) {
          std::vector<at::Tensor> rank_positions;
          std::vector<at::Tensor> rank_states;
          std::vector<at::Tensor> rank_tokens;
          rank_positions.reserve(devices_.size());
          rank_states.reserve(devices_.size());
          rank_tokens.reserve(devices_.size());
          for (int device_index : devices_) {
            const at::Device device(at::kCUDA, device_index);
            rank_positions.push_back(positions.to(device));
            rank_states.push_back(state_index(state_slot, device));
            rank_tokens.push_back(token_ids.to(device));
          }
          return layer
              .forward_prefill_ranks(branches, rank_positions, rank_states,
                                      rank_tokens, state_slot)
              .branches;
        }, input_embeds);
  }
  capture_sparse_indices(state_slot, positions);
  // The EAGLE draft extend takes logits of the final extend row only. The
  // intermediate rows are needed to populate draft KV/QSA state, but
  // materializing their full-vocabulary logits retains roughly a gigabyte of
  // allocator storage for a 1024-token prompt on this checkpoint. The caller
  // seeds the next draft exclusively from the last row.
  for (at::Tensor &rank : branches)
    rank = rank.narrow(0, rank.size(0) - 1, 1);
  return finish(std::move(branches));
}

SpeculativeDraftOutput QwenMtpModel::prefill_batch(
    const at::Tensor &token_ids, const at::Tensor &positions,
    const at::Tensor &target_hidden_states,
    std::span<const std::int64_t> state_slots,
    std::span<const std::int64_t> starts,
    std::span<const std::int32_t> lengths, const at::Tensor &input_embeds) {
  if (input_embeds.defined() &&
      (input_embeds.dim() != 2 || input_embeds.size(0) != token_ids.numel() ||
       input_embeds.size(1) != config_.hidden_size))
    throw std::invalid_argument("MTP draft input embeddings must be [tokens, hidden]");
  if (!dp_step_ && state_slots.size() == 1 && starts.size() == 1 && lengths.size() == 1 &&
      lengths.front() == token_ids.numel())
    return prefill_sequence(token_ids, positions, target_hidden_states, state_slots.front(),
                            input_embeds);
  ForwardContextScope attention_scope(ForwardContext{*attention_backend_});
  // The prefill draft extend under attention DP: one packed draft extend of
  // this shard's requests on the round's synchronized token counts.
  std::optional<DpForward> dp_forward;
  if (dp_step_)
    dp_forward.emplace(*this, qwen_dp_prefill_batch(*dp_, *dp_step_, token_ids.device(),
                                                    token_ids.numel()));
  if (state_slots.size() < (dp_step_ ? 1u : 2u) || starts.size() != state_slots.size() ||
      lengths.size() != state_slots.size() || token_ids.dim() != 1 ||
      !qwen_valid_positions(positions, token_ids.numel()))
    throw std::invalid_argument("invalid packed MTP prefill metadata");
  QwenPackedPrefillMetadata metadata;
  metadata.state_slots.assign(state_slots.begin(), state_slots.end());
  metadata.recurrent_state_slots = metadata.state_slots;
  metadata.sequence_lens.assign(lengths.begin(), lengths.end());
  metadata.num_prefill_sequences = state_slots.size();
  std::vector<std::int64_t> last_rows;
  std::unordered_set<std::int64_t> seen;
  std::int64_t total = 0;
  for (std::size_t row = 0; row < state_slots.size(); ++row) {
    if (state_slots[row] <= 0 || state_slots[row] >= state_slots_ ||
        !seen.insert(state_slots[row]).second || starts[row] < 0 ||
        lengths[row] <= 0 ||
        lengths[row] > std::numeric_limits<std::int32_t>::max() - total)
      throw std::invalid_argument("invalid packed MTP prefill range");
    metadata.start_locs.push_back(static_cast<std::int32_t>(total));
    total += lengths[row];
    last_rows.push_back(total - 1);
  }
  if (total != token_ids.numel())
    throw std::invalid_argument("packed MTP ranges must cover the input");
  const auto padded = prefill_graph_runner_ && !dp_rows_ && !input_embeds.defined()
      ? prefill_graph_runner_->padded_num_tokens(token_ids.numel()) : 0;
  std::vector<at::Tensor> branches;
  if (padded > 0) {
    branches = run_breakable_prefill(token_ids, positions, target_hidden_states,
                                    metadata, padded);
  } else {
    branches = forward_mtp(
        token_ids, target_hidden_states, [&](auto& layer, HiddenStates branches) {
          std::vector<at::Tensor> rank_positions, rank_states, rank_tokens;
          const auto cpu_slots = at::tensor(metadata.state_slots, at::kInt);
          for (int device_index : devices_) {
            const at::Device device(at::kCUDA, device_index);
            rank_positions.push_back(positions.to(device));
            rank_states.push_back(cpu_slots.to(device));
            rank_tokens.push_back(token_ids.to(device));
          }
          return layer
              .forward_prefill_packed_ranks(branches, rank_positions,
                                             rank_states, rank_tokens, metadata,
                                             nullptr, dp_rows_)
              .branches;
        }, input_embeds);
  }
  const auto selected = step_state_rows();
  for (std::size_t row = 0; row < state_slots.size(); ++row) {
    auto &owned = shared_sparse_indices_[state_slots[row]];
    owned.clear();
    for (const auto &rank : selected)
      owned.push_back(rank.narrow(0, last_rows[row], 1).clone());
    // Lengths are already known on the host; no device scalar collection.
    shared_sparse_capture_lengths_[state_slots[row]] = starts[row] + lengths[row];
  }
  for (auto &rank : branches) {
    const auto indices = at::tensor(last_rows,
        at::TensorOptions().device(rank.device()).dtype(at::kLong));
    rank = rank.index_select(0, indices);
  }
  return finish(std::move(branches));
}

SpeculativeDraftOutput
QwenMtpModel::decode(const at::Tensor &token_ids, const at::Tensor &positions,
                     const at::Tensor &target_hidden_states,
                     std::int64_t state_slot, bool reuse_sparse_indices) {
  ForwardContextScope attention_scope(ForwardContext{*attention_backend_});
  std::vector<at::Tensor> branches =
      forward_mtp(token_ids, target_hidden_states, [&](auto& layer, HiddenStates branches) {
        std::vector<at::Tensor> rank_positions;
        std::vector<at::Tensor> rank_states;
        rank_positions.reserve(devices_.size());
        rank_states.reserve(devices_.size());
        for (int device_index : devices_) {
          const at::Device device(at::kCUDA, device_index);
          rank_positions.push_back(positions.to(device));
          rank_states.push_back(state_index(state_slot, device));
        }
        std::vector<at::Tensor> reused =
            reuse_sparse_indices
                ? reusable_sparse_indices(state_slot, positions)
                : std::vector<at::Tensor>{};
        auto outputs =
            layer
                .forward_ranks(branches, rank_positions, rank_states,
                                token_ids, at::Tensor(), nullptr, nullptr,
                                reused.empty() ? nullptr : &reused)
                .branches;
        if (reused.empty())
          capture_sparse_indices(state_slot, positions);
        return outputs;
      });
  return finish(std::move(branches));
}

SpeculativeDraftOutput QwenMtpModel::decode_batch(
    const at::Tensor &token_ids, const at::Tensor &positions,
    const at::Tensor &target_hidden_states, const at::Tensor &state_indices) {
  ForwardContextScope attention_scope(ForwardContext{*attention_backend_});
  const std::int64_t batch = token_ids.numel();
  if (token_ids.dim() != 1 || batch <= 0 ||
      !qwen_valid_positions(positions, batch) ||
      state_indices.sizes() != at::IntArrayRef({batch})) {
    throw std::invalid_argument("invalid batched MTP decode inputs");
  }
  std::vector<at::Tensor> branches =
      forward_mtp(token_ids, target_hidden_states, [&](auto& layer, HiddenStates branches) {
        std::vector<at::Tensor> rank_positions;
        std::vector<at::Tensor> rank_states;
        rank_positions.reserve(devices_.size());
        rank_states.reserve(devices_.size());
        for (int device_index : devices_) {
          const at::Device device(at::kCUDA, device_index);
          rank_positions.push_back(positions.to(device));
          rank_states.push_back(state_indices.to(device));
        }
        return layer
            .forward_ranks(branches, rank_positions, rank_states, token_ids,
                            at::Tensor(), nullptr, nullptr, nullptr)
            .branches;
      });
  capture_sparse_indices_batch(state_indices, positions);
  return finish(std::move(branches));
}

SpeculativeDraftOutput QwenMtpModel::decode_graph(
    const at::Tensor &token_ids, const at::Tensor &positions,
    const at::Tensor &target_hidden_states, const at::Tensor &state_indices,
    const std::vector<at::Tensor> *reused_qsa_selected_tokens) {
  return decode_graph_with_backend(token_ids, positions, target_hidden_states,
      state_indices, reused_qsa_selected_tokens, *qsa_backend_);
}

SpeculativeDraftOutput QwenMtpModel::decode_graph_with_backend(
    const at::Tensor& token_ids, const at::Tensor& positions,
    const at::Tensor& target_hidden_states, const at::Tensor& state_indices,
    const SpeculativeStepState* reused_qsa_selected_tokens,
    QsaAttnBackend& backend, ForwardBatch* prepared_batch) {
  ForwardContextScope attention_scope(ForwardContext{backend});
  // One row per request.
  const std::int64_t rows = token_ids.dim() == 1 ? token_ids.size(0) : 0;
  if (rows <= 0 || !qwen_valid_positions(positions, rows) ||
      state_indices.sizes() != at::IntArrayRef({rows})) {
    throw std::invalid_argument("invalid MTP decode graph inputs");
  }
  std::vector<at::Tensor> branches =
      forward_mtp(token_ids, target_hidden_states, [&](auto& layer, HiddenStates branches) {
        std::vector<at::Tensor> rank_positions;
        std::vector<at::Tensor> rank_states;
        rank_positions.reserve(devices_.size());
        rank_states.reserve(devices_.size());
        for (int device_index : devices_) {
          const at::Device device(at::kCUDA, device_index);
          rank_positions.push_back(positions.to(device));
          rank_states.push_back(state_indices.to(device));
        }
        ForwardBatch eager_batch;
        if (prepared_batch) {
          backend.init_forward_metadata_in_graph(*prepared_batch);
        } else {
          eager_batch.forward_mode = ForwardMode::DECODE;
          auto input = std::make_shared<QsaMetadataInput>();
          input->positions = rank_positions;
          input->request_indices = rank_states;
          eager_batch.spec_info = std::move(input);
          backend.init_forward_metadata(eager_batch);
          prepared_batch = &eager_batch;
        }
        const auto& metadata = dynamic_cast<QsaIndexerMetadata&>(
            *backend.get_indexer_metadata(0, *prepared_batch));
        return layer.forward_ranks(branches, rank_positions, rank_states, token_ids,
                                at::Tensor(), &metadata.ranks,
                                nullptr, reused_qsa_selected_tokens, dp_rows_)
                .branches;
      });
  return finish(std::move(branches));
}

SpeculativeStepState QwenMtpModel::step_state() const {
  SpeculativeStepState state = step_state_rows();
  for (at::Tensor &rank : state)
    rank = rank.narrow(0, rank.size(0) - 1, 1);
  return state;
}

SpeculativeStepState QwenMtpModel::step_state_rows() const {
  SpeculativeStepState state = decoder().qsa_selected_tokens();
  for (const at::Tensor &rank : state) {
    if (!rank.defined() || rank.dim() != 2 || rank.size(0) <= 0)
      throw std::logic_error("MTP QSA step state is unavailable");
  }
  return state;
}

AttentionBackend& QwenMtpModel::draft_attention_backend(
    std::size_t step, std::size_t num_draft_tokens) {
  if (num_draft_tokens < 2 || step >= num_draft_tokens - 1)
    throw std::invalid_argument("invalid draft attention step");
  return runner_->draft_attention_backend(step, num_draft_tokens);
}

at::Tensor QwenMtpModel::draft_graph(
    const at::Tensor &seed_token, const at::Tensor &positions,
    const at::Tensor &target_hidden_states, const at::Tensor &state_indices,
    const SpeculativeStepState &seed_step_state,
    std::size_t num_draft_tokens, std::span<ForwardBatch> attention_batches) {
  if (attention_batches.size() != num_draft_tokens - 1)
    throw std::invalid_argument("draft graph requires prepared metadata per step");
  // `batch` requests; positions holds each draft step's rows in turn
  // (step-major: step s is columns s * batch .. (s + 1) * batch - 1).
  const std::int64_t batch = seed_token.dim() == 1 ? seed_token.size(0) : 0;
  if (num_draft_tokens < 1 ||
      num_draft_tokens >= static_cast<std::size_t>(config_.indexer_compress_ratio) ||
      batch <= 0 ||
      seed_token.scalar_type() != at::kLong ||
      !qwen_valid_positions(positions, static_cast<std::int64_t>(num_draft_tokens - 1) * batch) ||
      positions.scalar_type() != at::kLong ||
      state_indices.sizes() != at::IntArrayRef({batch}) ||
      state_indices.scalar_type() != at::kInt ||
      seed_step_state.size() != devices_.size()) {
    throw std::invalid_argument("invalid MTP draft graph inputs");
  }
  for (std::size_t rank = 0; rank < seed_step_state.size(); ++rank) {
    if (!seed_step_state[rank].defined() ||
        seed_step_state[rank].dim() != 2 ||
        seed_step_state[rank].size(0) != batch ||
        seed_step_state[rank].scalar_type() != at::kInt ||
        seed_step_state[rank].device() !=
            at::Device(at::kCUDA, devices_[rank])) {
      throw std::invalid_argument("invalid target-aligned MTP QSA state");
    }
  }

  at::Tensor draft_tokens =
      at::empty({batch, static_cast<std::int64_t>(num_draft_tokens)},
                at::TensorOptions().device(seed_token.device()).dtype(at::kLong));
  draft_tokens.select(1, 0).copy_(seed_token);
  // One-step EAGLE already has its sole draft token from draft extend.
  // Draft decode is skipped, so there are no position rows to snapshot.
  if (num_draft_tokens == 1)
    return draft_tokens.view({batch});
  // Attention DP: the chain's steps share one round's counts (draft decode,
  // top-k 1 rows per request).
  std::optional<DpForward> dp_forward;
  if (dp_ && attention_batches.front().global_num_tokens_cpu)
    dp_forward.emplace(*this, attention_batches.front());
  else if (dp_step_)
    dp_forward.emplace(*this, qwen_dp_phase_batch(*dp_, *dp_step_, seed_token.device(),
                                                  ForwardMode::DECODE, 1, true, batch));
  at::Tensor current_token = seed_token;
  at::Tensor hidden = target_hidden_states;
  // draft_topk1_postprocess advances each step's positions in place. Keep
  // the frozen selection's capture length stable across the whole chain.
  const at::Tensor captured_lengths =
      qwen_sequence_positions(positions).narrow(0, 0, batch).clone();
  for (std::int64_t step = 0; step < static_cast<std::int64_t>(num_draft_tokens - 1); ++step) {
    const at::Tensor step_positions = positions.narrow(1, step * batch, batch);
    SpeculativeStepState selected;
    selected.reserve(seed_step_state.size());
    for (const auto& frozen : seed_step_state)
      selected.push_back(lookup_mtp_sparse_indices(
          frozen, captured_lengths,
          qwen_sequence_positions(step_positions), num_draft_tokens));
    SpeculativeDraftOutput output = decode_graph_with_backend(
        current_token, step_positions, hidden, state_indices, &selected,
        dynamic_cast<QsaAttnBackend&>(runner_->draft_attention_backend(step, num_draft_tokens)),
        &attention_batches[step]);
    current_token = draft_topk1_->select(
        output.logits, qwen_sequence_positions(step_positions), draft_tokens, step + 1);
    hidden = std::move(output.hidden_states);
  }
  // Each request's chain starts with its seed, requests in order.
  return draft_tokens.view({batch * static_cast<std::int64_t>(num_draft_tokens)});
}

SpeculativeDraftOutput QwenMtpModel::extend_graph(
    const at::Tensor &token_ids, const at::Tensor &positions,
    const at::Tensor &target_hidden_states, const at::Tensor &state_indices,
    const at::Tensor &select_index, ForwardBatch& attention_batch) {
  ForwardContextScope attention_scope(ForwardContext{*attention_backend_});
  // state_indices.size(0) requests of equal row counts, in order.
  const std::int64_t tokens = token_ids.dim() == 1 ? token_ids.size(0) : 0;
  const std::int64_t batch =
      state_indices.dim() == 1 ? state_indices.size(0) : 0;
  if (batch <= 0 || tokens <= batch || tokens % batch != 0 ||
      !qwen_valid_positions(positions, tokens) ||
      target_hidden_states.size(0) != tokens ||
      select_index.sizes() != at::IntArrayRef({batch}) ||
      select_index.scalar_type() != at::kLong ||
      select_index.device() != token_ids.device()) {
    throw std::invalid_argument("invalid MTP extend graph inputs");
  }
  std::optional<DpForward> dp_forward;
  if (dp_ && attention_batch.global_num_tokens_cpu)
    dp_forward.emplace(*this, attention_batch);
  else if (dp_step_)
    dp_forward.emplace(*this, qwen_dp_phase_batch(*dp_, *dp_step_, token_ids.device(),
                                                  ForwardMode::DRAFT_EXTEND_V2,
                                                  tokens / batch, true, batch));
  std::vector<at::Tensor> branches =
      forward_mtp(token_ids, target_hidden_states, [&](auto& layer, HiddenStates branches) {
        std::vector<at::Tensor> rank_positions;
        std::vector<at::Tensor> rank_states;
        rank_positions.reserve(devices_.size());
        rank_states.reserve(devices_.size());
        for (int device_index : devices_) {
          const at::Device device(at::kCUDA, device_index);
          rank_positions.push_back(positions.to(device));
          rank_states.push_back(state_indices.to(device));
        }
        attention_backend_->init_forward_metadata_in_graph(attention_batch);
        const auto& metadata = dynamic_cast<QsaIndexerMetadata&>(
            *attention_backend_->get_indexer_metadata(0, attention_batch));
        return layer.forward_target_verify_graph_ranks(branches, rank_positions,
                                                           rank_states, token_ids,
                                                           at::Tensor(), rank_states,
                                                           nullptr, &metadata.row_request_indices,
                                                           ForwardMode::DRAFT_EXTEND_V2, dp_rows_)
                       .branches;
      });
  return finish(std::move(branches), select_index);
}

std::unique_ptr<QwenMtpModel> make_qwen_speculative_draft_model(
    TorchCheckpoint &checkpoint, const QwenModelConfig &config,
    const QwenKernelArtifacts &artifacts, std::vector<int> devices,
    std::int64_t state_slots, std::int64_t max_sequence_length,
    std::shared_ptr<NcclGroup> group, QwenTextModelDecode &target_model,
    std::int64_t max_prefill_tokens, std::int64_t verify_width,
    const QwenDpAttention *dp) {
  return std::make_unique<QwenMtpModel>(
      checkpoint, config, artifacts, std::move(devices), state_slots,
      max_sequence_length, std::move(group), target_model, max_prefill_tokens,
      verify_width, dp);
}

} // namespace qvac_grid
