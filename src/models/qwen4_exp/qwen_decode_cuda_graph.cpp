#include "qvac_grid/observability/cuda_memory_usage.h"
#include "qvac_grid/models/qwen4_exp/qwen_decode_cuda_graph.h"
#include "qvac_grid/models/qwen4_exp/qwen_positions.h"
#include "qvac_grid/utils/trace.h"

#include <ATen/Functions.h>
#include <c10/cuda/CUDACachingAllocator.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <map>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>

#include "qvac_grid/model_executor/decode_graph_schedule.h"
#include "qvac_grid/model_executor/cuda_graph_input_staging.h"
#include "qvac_grid/model_executor/cuda_graph_runner.h"
#include "qvac_grid/distributed/nccl_group.h"
#include "qvac_grid/models/qwen4_exp/qwen_executable_model.h"
#include "qvac_grid/models/qwen4_exp/qwen_qsa_attn_backend.h"
#include "qvac_grid/model_executor/speculative_cuda_graph_runner.h"

namespace qvac_grid {
namespace {

// The captured [4, rows] layout of staged positions ([3|4, rows]).
at::Tensor graph_positions(const at::Tensor &positions) {
  return positions.size(0) == kQwenPositionRows
             ? positions
             : at::cat({positions, qwen_sequence_positions(positions).unsqueeze(0)}, 0);
}

// The [4, rows] decode positions of one-token rows owned by `slots`: the
// sequence positions, plus the requests' M-RoPE deltas while an image
// request is active.
void stage_decode_positions(at::Tensor rows, const QwenExecutableModel &model,
                            const at::Tensor &positions, const at::Tensor &slots) {
  const std::int64_t count = positions.numel();
  if (model.mrope_deltas_active())
    rows.copy_(model.slot_positions(positions.reshape({count}), slots));
  else
    rows.copy_(positions.reshape({1, count}).expand({kQwenPositionRows, count}));
}

class DecodeGraphModel final : public CudaGraphModel {
public:
  DecodeGraphModel(QwenExecutableModel &model_runner, at::Device device,
                   QwenDecodeGraphKey key)
      : model_runner_(model_runner), device_(std::move(device)),
        key_(key),
        token_ids_(
            at::zeros({key_.batch_size},
                      at::TensorOptions().device(device_).dtype(at::kLong))),
        positions_(
            at::zeros({kQwenPositionRows, key_.batch_size},
                      at::TensorOptions().device(device_).dtype(at::kLong))),
        logical_slots_(
            at::zeros({key_.batch_size},
                      at::TensorOptions().device(device_).dtype(at::kInt))),
        recurrent_slots_(
            at::zeros({key_.batch_size},
                      at::TensorOptions().device(device_).dtype(at::kInt))) {
    metadata_.forward_mode = ForwardMode::DECODE;
    metadata_.batch_size = key_.batch_size;
    // The static batch's device: the bucket's DP counts live beside it.
    metadata_.input_ids = token_ids_;
    metadata_.device = device_;
    auto input = std::make_shared<QsaMetadataInput>();
    input->graph_owned = true;
    for (int device : model_runner_.runner().devices()) {
      input->positions.push_back(positions_);
      input->request_indices.push_back(logical_slots_);
      input->devices.push_back(device);
    }
    metadata_.spec_info = std::move(input);
  }

private:
  AttentionBackend* attention_backend() override {
    return model_runner_.runner().attention_backend();
  }
  ForwardBatch* attention_capture_batch() override { return &metadata_; }
  ForwardBatch& attention_replay_batch(ForwardBatch&) override { return metadata_; }
  void capture_barrier() override {
    if (auto& group = model_runner_.runner().group()) group->barrier();
  }
  at::Tensor prepare_replay(ForwardBatch &batch) override {
    const std::int64_t raw_batch_size = batch.batch_size;
    // Under attention DP an idle shard replays its peers' bucket on padding
    // rows only.
    const bool dp = model_runner_.dp_attention() != nullptr;
    if (dp && raw_batch_size == 0) {
      // Every row is padding: slot 0, no token, no lookup ids.
      prepare_capture();
      return at::Tensor();
    }
    if (raw_batch_size <= 0 || raw_batch_size > key_.batch_size ||
        batch.input_ids.numel() != raw_batch_size ||
        batch.positions.numel() != raw_batch_size ||
        batch.req_pool_indices.numel() != raw_batch_size) {
      throw std::invalid_argument(
          "decode graph ForwardBatch does not match its planned bucket");
    }
    stage(batch.input_ids, batch.positions,
          batch.decode_inputs_from_device ? batch.req_pool_indices
                         : batch.req_pool_indices.to(at::kInt));
    at::Tensor prepared = batch.decode_inputs_from_device
        ? model_runner_.prepare_decode_ple_device(
              token_ids_.narrow(0, 0, raw_batch_size),
              recurrent_slots_.narrow(0, 0, raw_batch_size))
        : model_runner_.prepare_decode_ple(
              token_ids_.narrow(0, 0, raw_batch_size),
              logical_slots_.narrow(0, 0, raw_batch_size));
    if (prepared.defined()) {
      const bool valid_payload =
          prepared.scalar_type() == at::kBFloat16 ||
          (prepared.dim() == 2 && prepared.scalar_type() == at::kLong &&
           prepared.size(1) == 16);
      if (prepared.dim() != 2 || prepared.size(0) != raw_batch_size ||
          !valid_payload || prepared.device() != device_)
        throw std::runtime_error(
            "prepared decode graph PLE has an invalid shape, type, or device");
      if (!prepared_ple_.defined())
        prepared_ple_ =
            at::zeros({key_.batch_size, prepared.size(1)}, prepared.options());
      if (prepared_ple_.size(1) != prepared.size(1))
        throw std::logic_error("decode graph PLE width changed");
      stage_graph_rows(prepared_ple_, prepared.narrow(0, 0, raw_batch_size));
    } else if (prepared_ple_.defined()) {
      throw std::logic_error("decode graph PLE availability changed");
    }
    return prepared;
  }

  void prepare_capture() override {
    token_ids_.zero_();
    positions_.zero_();
    logical_slots_.zero_();
    recurrent_slots_.zero_();
    if (prepared_ple_.defined()) prepared_ple_.zero_();
  }

  void restore_replay(ForwardBatch &batch, const at::Tensor &prepared) override {
    if (batch.batch_size == 0) {
      prepare_capture();
      return;
    }
    stage(batch.input_ids, batch.positions,
          batch.decode_inputs_from_device ? batch.req_pool_indices
                         : batch.req_pool_indices.to(at::kInt));
    if (prepared_ple_.defined()) {
      stage_graph_rows(prepared_ple_, prepared.narrow(0, 0, batch.batch_size));
    }
  }

  at::Tensor forward() override {
    // Under attention DP the bucket's static counts (CudaGraphBucket) drive
    // the row transports: every bucket row enters them, padding included.
    std::optional<QwenDpRows> dp;
    if (const auto* workers = model_runner_.dp_attention())
      dp.emplace(metadata_, *workers, key_.batch_size);
    // Keep the FP32 logits conversion captured, as before the runner move.
    return model_runner_
        .decode_logits_prepared(token_ids_, positions_, logical_slots_,
                                prepared_ple_, recurrent_slots_, &metadata_,
                                dp ? &*dp : nullptr)
        .to(at::kFloat);
  }

  // Stages `raw` rows; the remaining rows point at the reserved slot 0.
  void stage(const at::Tensor &token_ids, const at::Tensor &positions,
             const at::Tensor &logical_slots) {
    const std::int64_t raw_batch_size = token_ids.numel();
    token_ids_.narrow(0, 0, raw_batch_size).copy_(token_ids.view({-1}));
    stage_decode_positions(positions_.narrow(1, 0, raw_batch_size), model_runner_, positions,
                           logical_slots);
    logical_slots_.narrow(0, 0, raw_batch_size).copy_(logical_slots);
    recurrent_slots_.narrow(0, 0, raw_batch_size)
        .copy_(model_runner_.decode_graph_recurrent_state_indices(
            logical_slots_.narrow(0, 0, raw_batch_size)));
    reset_graph_padding(token_ids_, raw_batch_size);
    reset_graph_padding(positions_, raw_batch_size, 0, 1);
    reset_graph_padding(logical_slots_, raw_batch_size);
    reset_graph_padding(recurrent_slots_, raw_batch_size);
  }

  QwenExecutableModel &model_runner_;
  at::Device device_;
  QwenDecodeGraphKey key_;
  at::Tensor token_ids_;
  at::Tensor positions_;
  at::Tensor logical_slots_;
  at::Tensor recurrent_slots_;
  at::Tensor prepared_ple_;
  ForwardBatch metadata_;
};

// Stages `source` (the first rows of a padded speculative bucket) into the
// captured buffer along `dim` and zeroes the remaining rows, so padding rows
// always point at the never-allocated slot 0 rather than at a request a
// previous, larger replay staged there.
void stage_rows(at::Tensor &buffer, const at::Tensor &source,
                std::int64_t dim = 0) {
  stage_graph_rows(buffer, source, 0, dim);
}

class TargetVerifyGraphBucket final : public SpeculativeGraphInput {
public:
  // TARGET_VERIFY uses the configured captured_req_width; smaller batches
  // replay with padding rows.
  TargetVerifyGraphBucket(QwenExecutableModel &model_runner, at::Device device,
                          std::int64_t batch, std::int64_t width)
      : model_runner_(model_runner), device_(std::move(device)), batch_(batch),
        width_(width), rows_(batch * width_),
        token_ids_(
            at::zeros({rows_},
                      at::TensorOptions().device(device_).dtype(at::kLong))),
        positions_(
            at::zeros({kQwenPositionRows, rows_},
                      at::TensorOptions().device(device_).dtype(at::kLong))),
        state_slots_(
            at::zeros({batch_},
                      at::TensorOptions().device(device_).dtype(at::kInt))),
        recurrent_slots_(
            at::zeros({batch_},
                      at::TensorOptions().device(device_).dtype(at::kInt))) {
    metadata_.forward_mode = ForwardMode::TARGET_VERIFY;
    metadata_.batch_size = batch_;
    auto input = std::make_shared<QsaMetadataInput>();
    input->graph_owned = true;
    input->width = width_;
    for (int device : model_runner_.runner().devices()) {
      input->positions.push_back(positions_);
      input->request_indices.push_back(state_slots_);
      input->devices.push_back(device);
    }
    metadata_.spec_info = std::move(input);
    // Attention DP: the capture's equal per-shard counts (every verify row a
    // logits row), which a replayed bucket keeps on every shard.
    if (const auto* dp = model_runner_.dp_attention()) {
      metadata_.input_ids = token_ids_;
      metadata_.device = device_;
      metadata_.init_dp_graph_counts(dp->config, width_, width_);
    }
  }

  // An idle attention-DP shard replays its peers' bucket on padding rows
  // (slot 0, no tokens); nothing it writes is committed.
  void replay_idle() {
    owner().activate(SpeculativeCudaGraphRunner::Phase::Verify, batch_);
    token_ids_.zero_();
    positions_.zero_();
    state_slots_.zero_();
    recurrent_slots_.zero_();
    if (prepared_ple_.defined()) prepared_ple_.zero_();
    model_runner_.runner().attention_backend()->init_forward_metadata_out_graph(metadata_);
    owner().replay(SpeculativeCudaGraphRunner::Phase::Verify, batch_);
  }

  [[nodiscard]] QwenTargetVerifyGraphOutput
  execute(const at::Tensor &token_ids, const at::Tensor &positions,
          const at::Tensor &state_index,
          const at::Tensor &recurrent_state_index) {
    validate_inputs(token_ids, positions, state_index, recurrent_state_index);
    const std::int64_t requests = state_index.size(0);
    using Clock = std::chrono::steady_clock;
    const bool trace =
        std::getenv("QVAC_GRID_SPECULATIVE_PHASE_TRACE") != nullptr;
    const auto begin = Clock::now();
    owner().activate(SpeculativeCudaGraphRunner::Phase::Verify, batch_);

    at::Tensor prepared =
        model_runner_.prepare_target_verify_ple_context(recurrent_state_index);
    const auto prepared_at = Clock::now();
    if (prepared.defined()) {
      if (prepared.scalar_type() != at::kLong ||
          prepared.sizes() != at::IntArrayRef({requests, 2}) ||
          prepared.device() != device_) {
        throw std::runtime_error(
            "prepared target-verify PLE has an invalid shape, type, or device");
      }
      if (!prepared_ple_.defined())
        prepared_ple_ = at::zeros({batch_, 2}, prepared.options());
    } else if (prepared_ple_.defined()) {
      throw std::logic_error("target-verify PLE availability changed");
    }


    Clock::time_point staged_at;
    device_timer_ctx(model_runner_.runner().device_timer(), "target_verify", [&] {
      stage_rows(token_ids_, token_ids);
      stage_rows(positions_, graph_positions(positions), 1);
      stage_rows(state_slots_, state_index);
      stage_rows(recurrent_slots_, recurrent_state_index);
      if (prepared_ple_.defined())
        stage_rows(prepared_ple_, prepared);
      staged_at = Clock::now();
      model_runner_.runner().attention_backend()->init_forward_metadata_out_graph(metadata_);
      owner().replay(SpeculativeCudaGraphRunner::Phase::Verify, batch_);
    });
    const auto replayed_at = Clock::now();
    if (trace) {
      static thread_local std::array<double, 3> accumulated{};
      static thread_local std::size_t calls = 0;
      accumulated[0] +=
          std::chrono::duration<double, std::milli>(prepared_at - begin)
              .count();
      accumulated[1] +=
          std::chrono::duration<double, std::milli>(staged_at - prepared_at)
              .count();
      accumulated[2] +=
          std::chrono::duration<double, std::milli>(replayed_at - staged_at)
              .count();
      ++calls;
      if (calls % 50 == 0) {
        std::cerr << "target_verify_launch_ms calls=" << calls
                  << " ple=" << accumulated[0] / calls
                  << " stage=" << accumulated[1] / calls
                  << " replay=" << accumulated[2] / calls << '\n';
      }
    }
    const at::Tensor &logits = owner().output(SpeculativeCudaGraphRunner::Phase::Verify, batch_);
    if (!logits.defined() || logits.dim() != 2 || logits.size(0) != rows_ ||
        !hidden_states_.defined() || hidden_states_.dim() != 2 ||
        hidden_states_.size(0) != rows_) {
      throw std::logic_error("captured target-verify output is invalid");
    }
    const std::int64_t rows = requests * width_;
    return {logits.narrow(0, 0, rows), hidden_states_.narrow(0, 0, rows)};
  }

  [[nodiscard]] std::size_t node_count() const noexcept {
    return owner().node_count(SpeculativeCudaGraphRunner::Phase::Verify, batch_);
  }

  void prepare_capture() override {
    if (std::getenv("QVAC_GRID_TARGET_VERIFY_CAPTURE_DIAGNOSTIC"))
      write_trace("cuda_graph_kind=target_verify capture_begin batch=" +
                  std::to_string(batch_) + "\n");
    model_runner_.prepare_target_verify_graph(width_);
    prepared_ple_ = model_runner_.prepare_target_verify_ple_context(recurrent_slots_);
    if (prepared_ple_.defined()) prepared_ple_ = at::zeros({batch_, 2}, prepared_ple_.options());
    model_runner_.runner().attention_backend()->init_forward_metadata_out_graph(metadata_, true);
  }
  at::Tensor forward() override {
    auto& backend = *model_runner_.runner().attention_backend();
    backend.init_forward_metadata_in_graph(metadata_);
    // Under attention DP every bucket row enters the row transports.
    std::optional<QwenDpRows> dp;
    if (const auto* workers = model_runner_.dp_attention())
      dp.emplace(metadata_, *workers, rows_);
    auto output = model_runner_.target_verify_output_prepared(
        token_ids_, positions_, state_slots_, prepared_ple_, recurrent_slots_, metadata_,
        dp ? &*dp : nullptr);
    hidden_states_ = output.hidden_states;
    return output.logits;
  }
  void after_warmup() override {
    model_runner_.runner().attention_backend()->on_after_cuda_graph_warmup();
  }

private:
  void
  validate_inputs(const at::Tensor &token_ids, const at::Tensor &positions,
                  const at::Tensor &state_index,
                  const at::Tensor &recurrent_state_index) const {
    const std::int64_t requests = state_index.dim() == 1 ? state_index.size(0) : 0;
    const std::int64_t rows = requests * width_;
    if (requests <= 0 || requests > batch_ ||
        token_ids.sizes() != at::IntArrayRef({rows}) ||
        token_ids.scalar_type() != at::kLong || token_ids.device() != device_ ||
        !qwen_valid_positions(positions, rows) ||
        positions.scalar_type() != at::kLong || positions.device() != device_ ||
        state_index.scalar_type() != at::kInt ||
        state_index.device() != device_ ||
        recurrent_state_index.sizes() != at::IntArrayRef({requests}) ||
        recurrent_state_index.scalar_type() != at::kInt ||
        recurrent_state_index.device() != device_) {
      throw std::invalid_argument("invalid target-verify graph inputs");
    }
  }

  QwenExecutableModel &model_runner_;
  at::Device device_;
  std::int64_t batch_;
  std::int64_t width_;
  std::int64_t rows_;
  at::Tensor token_ids_;
  at::Tensor positions_;
  at::Tensor state_slots_;
  at::Tensor recurrent_slots_;
  at::Tensor prepared_ple_;
  at::Tensor hidden_states_;
  ForwardBatch metadata_;
  SpeculativeCudaGraphRunner& owner() const {
    return *model_runner_.runner().speculative_graph_runner();
  }
};

// An external uniform verify block (DFLASH) on the runner's decode graph
// runner: the shared owner captures and replays; this adapter stages the
// TargetVerifyGraphBucket inputs (QSA rows and positions, recurrent slots,
// PLE context) and exposes the FULL captures as the bucket's hidden states.
class UniformVerifyGraphModel final : public CudaGraphModel {
public:
  UniformVerifyGraphModel(QwenExecutableModel &model_runner, std::int64_t batch,
                          std::int64_t width)
      : model_runner_(model_runner), batch_(batch), width_(width), rows_(batch * width) {
    const auto device = model_runner_.runner().device();
    const auto long_options = at::TensorOptions().device(device).dtype(at::kLong);
    const auto int_options = at::TensorOptions().device(device).dtype(at::kInt);
    token_ids_ = at::zeros({rows_}, long_options);
    positions_ = at::zeros({kQwenPositionRows, rows_}, long_options);
    state_slots_ = at::zeros({batch_}, int_options);
    recurrent_slots_ = at::zeros({batch_}, int_options);
    metadata_.forward_mode = ForwardMode::TARGET_VERIFY;
    metadata_.batch_size = batch_;
    auto input = std::make_shared<QsaMetadataInput>();
    input->graph_owned = true;
    for (int rank_device : model_runner_.runner().devices()) {
      input->positions.push_back(positions_);
      input->request_indices.push_back(state_slots_);
      input->devices.push_back(rank_device);
    }
    metadata_.spec_info = std::move(input);
  }

  AttentionBackend *attention_backend() override {
    return model_runner_.runner().attention_backend();
  }
  ForwardBatch *attention_capture_batch() override { return &metadata_; }
  // The backend plans from the staged rows, as TargetVerifyGraphBucket does.
  ForwardBatch &attention_replay_batch(ForwardBatch &live) override {
    stage(live);
    return metadata_;
  }
  at::Tensor prepare_replay(ForwardBatch &) override { return {}; }
  void restore_replay(ForwardBatch &live, const at::Tensor &) override { stage(live); }
  void prepare_capture() override {
    // Warmup and capture read only the reserved padding slot zero.
    token_ids_.zero_();
    positions_.zero_();
    state_slots_.zero_();
    recurrent_slots_.zero_();
    model_runner_.prepare_target_verify_graph(width_);
    const at::Tensor prepared = model_runner_.prepare_target_verify_ple_context(recurrent_slots_);
    prepared_ple_ = prepared.defined() ? at::zeros({batch_, 2}, prepared.options()) : at::Tensor{};
    attention_backend()->init_forward_metadata_out_graph(metadata_, true);
  }
  at::Tensor forward() override {
    auto output = model_runner_.uniform_verify_output(token_ids_, positions_, state_slots_,
                                                      prepared_ple_, recurrent_slots_, metadata_);
    hidden_states_ = std::move(output.aux_hidden_states);
    // Keep the FP32 logits conversion captured, as the decode graphs do.
    return output.logits.to(at::kFloat);
  }
  at::Tensor hidden_states() const override { return hidden_states_; }
  void capture_barrier() override {
    if (auto &group = model_runner_.runner().group()) group->barrier();
  }
  // The verify body's collectives capture as in the NEXTN verify graphs
  // (SpeculativeCudaGraphRunner::capture).
  void with_capture_context(const std::function<void()> &capture) override {
    auto &group = model_runner_.runner().group();
    auto collectives = group ? group->graph_capture() : CustomAllReduceV2::Capture(nullptr);
    capture();
    collectives.finish();
  }

private:
  void stage(const ForwardBatch &live) {
    const std::int64_t requests = live.batch_size;
    const std::int64_t rows = requests * width_;
    if (!is_target_verify(live.forward_mode) || !live.spec_info ||
        live.spec_info->uniform_verify_tokens() != width_ || requests <= 0 ||
        requests > batch_ || live.input_ids.numel() != rows ||
        live.positions.numel() != rows || live.req_pool_indices.numel() != requests ||
        live.input_embeds.defined() || live.replace_embeds.defined())
      throw std::invalid_argument("Qwen4Exp uniform verify graph has inconsistent live rows");
    const at::Tensor slots = live.req_pool_indices.to(at::kInt);
    const at::Tensor recurrent = model_runner_.decode_graph_recurrent_state_indices(slots);
    model_runner_.stage_uniform_verify_ple(recurrent, live.input_ids);
    model_runner_.publish_uniform_verify_state_slots(recurrent, live.mamba_track_indices);
    stage_rows(token_ids_, live.input_ids.reshape({rows}));
    stage_rows(positions_,
               model_runner_.mrope_deltas_active()
                   ? model_runner_.slot_positions(live.positions.reshape({rows}), slots)
                   : live.positions.reshape({1, rows}).expand({kQwenPositionRows, rows}),
               1);
    stage_rows(state_slots_, slots);
    stage_rows(recurrent_slots_, recurrent.to(at::kInt));
    if (prepared_ple_.defined())
      stage_rows(prepared_ple_, model_runner_.prepare_target_verify_ple_context(recurrent));
  }

  QwenExecutableModel &model_runner_;
  std::int64_t batch_;
  std::int64_t width_;
  std::int64_t rows_;
  at::Tensor token_ids_;
  at::Tensor positions_;
  at::Tensor state_slots_;
  at::Tensor recurrent_slots_;
  at::Tensor prepared_ple_;
  at::Tensor hidden_states_;
  ForwardBatch metadata_;
};

class MtpGraphBucket final : public SpeculativeGraphInput {
public:
  // The draft extend for up to `batch` requests of `width` rows each (one per
  // verified token); smaller batches replay with padding rows.
  MtpGraphBucket(QwenExecutableModel &model_runner, at::Device device,
                 std::int64_t batch, std::int64_t width)
      : model_runner_(model_runner), device_(std::move(device)), batch_(batch),
        width_(width),
        token_ids_(
            at::zeros({batch_ * width_},
                      at::TensorOptions().device(device_).dtype(at::kLong))),
        positions_(
            at::zeros({kQwenPositionRows, batch_ * width_},
                      at::TensorOptions().device(device_).dtype(at::kLong))),
        state_index_(at::zeros(
            {batch_}, at::TensorOptions().device(device_).dtype(at::kInt))),
        select_index_(at::zeros(
            {batch_}, at::TensorOptions().device(device_).dtype(at::kLong))) {
    if (batch_ <= 0 || width_ <= 1)
      throw std::invalid_argument("invalid MTP graph bucket");
    auto input = std::make_shared<QsaMetadataInput>();
    input->graph_owned = true;
    for (int device : model_runner_.runner().devices()) {
      input->positions.push_back(positions_);
      input->request_indices.push_back(state_index_);
      input->devices.push_back(device);
    }
    input->width = width_;
    input->draft = true;
    metadata_.forward_mode = ForwardMode::DRAFT_EXTEND_V2;
    metadata_.batch_size = batch_;
    metadata_.spec_info = std::move(input);
    // Attention DP: the captured draft extend selects one row per request
    // before the head (num_tokens_for_logprob_per_req = 1).
    if (const auto* dp = model_runner_.dp_attention()) {
      metadata_.input_ids = token_ids_;
      metadata_.device = device_;
      metadata_.init_dp_graph_counts(dp->config, width_, 1);
    }
  }

  void replay_idle() {
    if (!target_hidden_states_.defined())
      throw std::logic_error("MTP extend graph replayed before capture");
    owner().activate(SpeculativeCudaGraphRunner::Phase::Extend, batch_);
    token_ids_.zero_();
    positions_.zero_();
    target_hidden_states_.zero_();
    state_index_.zero_();
    select_index_.copy_(at::arange(batch_, select_index_.options()) * width_ + width_ - 1);
    model_runner_.draft_runner().draft_extend_attention_backend()
        .init_forward_metadata_out_graph(metadata_);
    owner().replay(SpeculativeCudaGraphRunner::Phase::Extend, batch_);
  }

  [[nodiscard]] QwenTargetVerifyGraphOutput
  execute(const at::Tensor &token_ids, const at::Tensor &positions,
          const at::Tensor &target_hidden_states,
          const at::Tensor &state_index, const at::Tensor &select_index) {
    const std::int64_t requests = state_index.dim() == 1 ? state_index.size(0) : 0;
    const std::int64_t rows = requests * width_;
    if (requests <= 0 || requests > batch_ ||
        token_ids.sizes() != at::IntArrayRef({rows}) ||
        token_ids.scalar_type() != at::kLong || token_ids.device() != device_ ||
        !qwen_valid_positions(positions, rows) ||
        positions.scalar_type() != at::kLong || positions.device() != device_ ||
        target_hidden_states.dim() != 2 ||
        target_hidden_states.size(0) != rows ||
        target_hidden_states.device() != device_ ||
        state_index.scalar_type() != at::kInt ||
        state_index.device() != device_ ||
        select_index.sizes() != at::IntArrayRef({requests}) ||
        select_index.scalar_type() != at::kLong ||
        select_index.device() != device_) {
      throw std::invalid_argument("invalid MTP graph inputs");
    }
    owner().activate(SpeculativeCudaGraphRunner::Phase::Extend, batch_);

    stage_rows(token_ids_, token_ids);
    stage_rows(positions_, graph_positions(positions), 1);
    stage_rows(target_hidden_states_, target_hidden_states);
    stage_rows(state_index_, state_index);
    stage_rows(select_index_, select_index);
    model_runner_.draft_runner().draft_extend_attention_backend()
        .init_forward_metadata_out_graph(metadata_);
    device_timer_ctx(model_runner_.runner().device_timer(), "eagle_draft_extend",
                     [&] { owner().replay(SpeculativeCudaGraphRunner::Phase::Extend, batch_); });
    // Rows are request-major, so the real requests are the leading rows.
    SpeculativeStepState step_state = step_state_;
    for (at::Tensor &rank : step_state)
      rank = rank.narrow(0, 0, rows);
    return {owner().output(SpeculativeCudaGraphRunner::Phase::Extend, batch_).narrow(0, 0, requests),
            hidden_states_.narrow(0, 0, requests), std::move(step_state)};
  }

  void initialize(const at::Tensor& target_hidden_states) {
    if (!target_hidden_states_.defined())
      target_hidden_states_ =
          at::zeros({batch_ * width_, target_hidden_states.size(1)},
                    target_hidden_states.options());
    if (target_hidden_states_.size(1) != target_hidden_states.size(1) ||
        target_hidden_states_.scalar_type() !=
            target_hidden_states.scalar_type()) {
      throw std::logic_error("MTP graph hidden-state shape changed");
    }

  }
  void prepare_capture() override {
    model_runner_.draft_runner().draft_extend_attention_backend()
        .init_forward_metadata_out_graph(metadata_, true);
  }
  at::Tensor forward() override {
    auto output = model_runner_.speculative_extend_graph_output(
        token_ids_, positions_, target_hidden_states_, state_index_, select_index_, metadata_);
    hidden_states_ = output.hidden_states;
    step_state_ = model_runner_.speculative_step_state_rows();
    return output.logits;
  }
  void after_warmup() override {
    model_runner_.draft_runner().draft_extend_attention_backend().on_after_cuda_graph_warmup();
  }

private:
  QwenExecutableModel &model_runner_;
  at::Device device_;
  std::int64_t batch_;
  std::int64_t width_;
  at::Tensor token_ids_;
  at::Tensor positions_;
  at::Tensor target_hidden_states_;
  at::Tensor state_index_;
  at::Tensor select_index_;
  at::Tensor hidden_states_;
  SpeculativeStepState step_state_;
  ForwardBatch metadata_;
  SpeculativeCudaGraphRunner& owner() const {
    return *model_runner_.draft_runner().speculative_graph_runner();
  }
};

class MtpDraftGraphBucket final : public SpeculativeGraphInput {
public:
  // The draft decode steps for up to `batch` requests (positions step-major);
  // smaller batches replay with padding rows.
  MtpDraftGraphBucket(QwenExecutableModel &model_runner, at::Device device,
                      std::int64_t batch, std::int64_t drafts)
      : model_runner_(model_runner), device_(std::move(device)), batch_(batch),
        drafts_(drafts), seed_token_(at::zeros(
            {batch_}, at::TensorOptions().device(device_).dtype(at::kLong))),
        positions_(at::zeros(
            {kQwenPositionRows, (drafts_ - 1) * batch_},
            at::TensorOptions().device(device_).dtype(at::kLong))),
        state_index_(at::zeros(
            {batch_}, at::TensorOptions().device(device_).dtype(at::kInt))) {
    metadata_.resize(drafts_ - 1);
    for (std::int64_t step = 0; step < drafts_ - 1; ++step) {
      auto input = std::make_shared<QsaMetadataInput>();
      input->graph_owned = true;
      for (int device : model_runner_.runner().devices()) {
        input->positions.push_back(positions_.narrow(1, step * batch_, batch_));
        input->request_indices.push_back(state_index_);
        input->devices.push_back(device);
      }
      input->width = 1;
      input->draft = true;
      metadata_[step].forward_mode = ForwardMode::DECODE;
      metadata_[step].batch_size = batch_;
      metadata_[step].spec_info = std::move(input);
      // Attention DP: every chain step's equal per-shard request counts.
      if (const auto* dp = model_runner_.dp_attention()) {
        metadata_[step].input_ids = seed_token_;
        metadata_[step].device = device_;
        metadata_[step].init_dp_graph_counts(dp->config, 1, 1);
      }
    }
  }

  void replay_idle() {
    if (!target_hidden_states_.defined())
      throw std::logic_error("MTP draft graph replayed before capture");
    owner().activate(SpeculativeCudaGraphRunner::Phase::Draft, batch_);
    seed_token_.zero_();
    positions_.zero_();
    target_hidden_states_.zero_();
    state_index_.zero_();
    for (auto &rank : seed_step_state_) rank.zero_();
    for (std::size_t step = 0; step < metadata_.size(); ++step)
      model_runner_.draft_runner().draft_attention_backend(step, drafts_)
          .init_forward_metadata_out_graph(metadata_[step]);
    owner().replay(SpeculativeCudaGraphRunner::Phase::Draft, batch_);
  }

  [[nodiscard]] at::Tensor execute(
      const at::Tensor &seed_token, const at::Tensor &positions,
      const at::Tensor &target_hidden_states, const at::Tensor &state_index,
      const SpeculativeStepState &seed_step_state,
      std::size_t num_draft_tokens) {
    const std::int64_t requests = state_index.dim() == 1 ? state_index.size(0) : 0;
    if (num_draft_tokens != static_cast<std::size_t>(drafts_) || requests <= 0 || requests > batch_ ||
        seed_token.sizes() != at::IntArrayRef({requests}) ||
        seed_token.scalar_type() != at::kLong || seed_token.device() != device_ ||
        !qwen_valid_positions(positions, (drafts_ - 1) * requests) ||
        positions.scalar_type() != at::kLong || positions.device() != device_ ||
        target_hidden_states.dim() != 2 ||
        target_hidden_states.size(0) != requests ||
        target_hidden_states.device() != device_ ||
        state_index.scalar_type() != at::kInt ||
        state_index.device() != device_ || seed_step_state.empty()) {
      throw std::invalid_argument("invalid MTP draft graph inputs");
    }
    owner().activate(SpeculativeCudaGraphRunner::Phase::Draft, batch_);

    stage_rows(seed_token_, seed_token);
    at::Tensor step_positions = positions_.view({kQwenPositionRows, drafts_ - 1, batch_});
    stage_rows(step_positions,
               graph_positions(positions).reshape({kQwenPositionRows, drafts_ - 1, requests}), 2);
    stage_rows(target_hidden_states_, target_hidden_states);
    stage_rows(state_index_, state_index);
    for (std::size_t rank = 0; rank < seed_step_state.size(); ++rank)
      stage_rows(seed_step_state_[rank], seed_step_state[rank]);
    for (std::size_t step = 0; step < metadata_.size(); ++step)
      model_runner_.draft_runner().draft_attention_backend(step, num_draft_tokens)
          .init_forward_metadata_out_graph(metadata_[step]);
    device_timer_ctx(model_runner_.runner().device_timer(), "eagle_draft",
                     [&] { owner().replay(SpeculativeCudaGraphRunner::Phase::Draft, batch_); });
    // Each request's chain starts with its seed, requests in order.
    return owner().output(SpeculativeCudaGraphRunner::Phase::Draft, batch_).narrow(0, 0, drafts_ * requests);
  }

  void initialize(const at::Tensor& target_hidden_states, const SpeculativeStepState& seed_step_state) {
    if (!target_hidden_states_.defined())
      target_hidden_states_ = at::zeros({batch_, target_hidden_states.size(1)},
                                        target_hidden_states.options());
    if (target_hidden_states_.size(1) != target_hidden_states.size(1) ||
        target_hidden_states_.scalar_type() !=
            target_hidden_states.scalar_type()) {
      throw std::logic_error("MTP draft graph hidden-state shape changed");
    }
    if (seed_step_state_.empty()) {
      seed_step_state_.reserve(seed_step_state.size());
      for (const at::Tensor &rank : seed_step_state)
        seed_step_state_.push_back(
            at::zeros({batch_, rank.size(1)}, rank.options()));
    }
    if (seed_step_state_.size() != seed_step_state.size())
      throw std::logic_error("MTP draft graph rank count changed");
    for (std::size_t rank = 0; rank < seed_step_state.size(); ++rank) {
      if (seed_step_state[rank].dim() != 2 ||
          seed_step_state[rank].size(0) != batch_ ||
          seed_step_state_[rank].size(1) != seed_step_state[rank].size(1) ||
          seed_step_state_[rank].scalar_type() !=
              seed_step_state[rank].scalar_type() ||
          seed_step_state_[rank].device() != seed_step_state[rank].device()) {
        throw std::logic_error("MTP draft graph QSA-state shape changed");
      }
    }

  }
  void prepare_capture() override {
    for (std::size_t step = 0; step < metadata_.size(); ++step)
      model_runner_.draft_runner().draft_attention_backend(step, drafts_)
          .init_forward_metadata_out_graph(metadata_[step], true);
  }
  at::Tensor forward() override {
    return model_runner_.speculative_draft_graph_output(
        seed_token_, positions_, target_hidden_states_, state_index_, seed_step_state_, drafts_, metadata_);
  }
  void after_warmup() override {
    for (std::size_t step = 0; step < metadata_.size(); ++step)
      model_runner_.draft_runner().draft_attention_backend(step, drafts_).on_after_cuda_graph_warmup();
  }

private:
  QwenExecutableModel &model_runner_;
  at::Device device_;
  std::int64_t batch_;
  std::int64_t drafts_;
  at::Tensor seed_token_;
  at::Tensor positions_;
  at::Tensor target_hidden_states_;
  at::Tensor state_index_;
  SpeculativeStepState seed_step_state_;
  std::vector<ForwardBatch> metadata_;
  SpeculativeCudaGraphRunner& owner() const {
    return *model_runner_.draft_runner().speculative_graph_runner();
  }
};

} // namespace

std::unique_ptr<CudaGraphModel>
make_qwen_uniform_verify_graph(QwenExecutableModel &model, std::int64_t batch,
                               std::int64_t width) {
  if (batch <= 0 || width <= 1)
    throw std::invalid_argument("invalid Qwen4Exp uniform verify graph bucket");
  return std::make_unique<UniformVerifyGraphModel>(model, batch, width);
}

QwenDecodeGraphConfig
make_qwen_decode_graph_config(std::size_t max_running_requests,
                              std::string_view configured_batch_sizes,
                              std::int64_t speculative_verify_width,
                              std::int64_t alignment) {
  if (max_running_requests == 0 ||
      max_running_requests >
          static_cast<std::size_t>(std::numeric_limits<std::int64_t>::max())) {
    throw std::invalid_argument(
        "decode graph max_running_requests must be positive");
  }

  if (speculative_verify_width < 1)
    throw std::invalid_argument("speculative verify width must be positive");
  QwenDecodeGraphConfig result;
  result.speculative_verify_width = speculative_verify_width;
  // The resolved cuda_graph_config[decode].bs; empty when decode graphs are
  // disabled.
  const auto resolved = parse_cuda_graph_batch_sizes(configured_batch_sizes);
  if (!resolved.empty()) {
    result.batch_sizes = get_batch_sizes_to_capture(
        resolved, static_cast<std::int64_t>(max_running_requests), alignment);
    result.verify_batch_sizes = get_batch_sizes_to_capture(
        resolved, static_cast<std::int64_t>(max_running_requests), alignment,
        speculative_verify_width);
  }
  return result;
}

std::int64_t qwen_speculative_verify_rows(std::int64_t max_running_requests,
                                          std::int64_t alignment) {
  return aligned_cuda_graph_request_capacity(max_running_requests, alignment);
}

class QwenDecodeCudaGraphRunner::Impl final {
public:
  Impl(QwenExecutableModel &model_runner, at::Device device,
       QwenDecodeGraphConfig config)
      : model_runner_(model_runner), device_(std::move(device)),
        config_(std::move(config)),
        graph_pool_(at::cuda::graph_pool_handle()),
        graphs_(nullptr) {}

  // ModelRunner::init_cuda_graphs builds and owns the ordinary decode
  // runner in the global pool the speculative graphs share; this adapter
  // keeps a non-owning view for local overlap steps.
  CudaGraphInit::Decode decode_graph_init() {
    CudaGraphInit::Decode init;
    init.batch_sizes = config_.batch_sizes;
    init.pool = graph_pool_;
    init.make_model = [this](const DecodeGraphKey& key) -> std::unique_ptr<CudaGraphModel> {
      return std::make_unique<DecodeGraphModel>(model_runner_, device_, key);
    };
    init.on_built = [this](CudaGraphRunner& graphs) { graphs_ = &graphs; };
    init.capture_bucket = [this](CudaGraphRunner&, std::int64_t batch_size) {
      capture_decode_step(batch_size);
    };
    return init;
  }

  QwenDecodeGraphState state() const {
    return graphs_ ? graphs_->state() : QwenDecodeGraphState{};
  }

  at::Tensor execute(ForwardBatch &batch) {
    return require_graphs().execute(batch);
  }

  // Speculative graphs are captured lazily at the configured CUDA graph
  // batch sizes; a batch replays on the smallest bucket that holds it.
  [[nodiscard]] std::int64_t max_speculative_batch() const {
    return config_.batch_sizes.empty() ? 0 : config_.batch_sizes.back();
  }

  QwenTargetVerifyGraphOutput execute_target_verify(
      const at::Tensor &token_ids, const at::Tensor &positions,
      const at::Tensor &state_index, const at::Tensor &recurrent_state_index,
      std::int64_t bucket = 0) {
    // Every decode/speculative capture goes through one global graph memory
    // pool. Sharing it lets the allocator reuse non-live capture temporaries
    // across batch buckets and phases; graph outputs stay owned by their bucket
    // and therefore cannot alias while live.
    const auto batch = bucket > 0 ? bucket : speculative_bucket(state_index, true);
    auto& owner = *model_runner_.runner().speculative_graph_runner();
    using Phase = SpeculativeCudaGraphRunner::Phase;
    if (!owner.contains(Phase::Verify, batch)) {
      require_startup_capture();
      owner.capture(Phase::Verify, batch, {device_.index()}, model_runner_.runner().group(),
          std::make_unique<TargetVerifyGraphBucket>(model_runner_, device_, batch,
                                                    config_.speculative_verify_width),
          model_runner_.runner().attention_tp_group());
    }
    return dynamic_cast<TargetVerifyGraphBucket&>(owner.input(Phase::Verify, batch))
        .execute(token_ids, positions, state_index, recurrent_state_index);
  }

  at::Tensor execute_mtp_draft(
      const at::Tensor &token_ids, const at::Tensor &positions,
      const at::Tensor &target_hidden_states, const at::Tensor &state_index,
      const SpeculativeStepState &seed_step_state,
      std::size_t num_draft_tokens, std::int64_t bucket = 0) {
    const std::int64_t batch = bucket > 0 ? bucket : speculative_bucket(state_index, false);
    auto& owner = *model_runner_.draft_runner().speculative_graph_runner();
    using Phase = SpeculativeCudaGraphRunner::Phase;
    if (!owner.contains(Phase::Draft, batch)) {
      require_startup_capture();
      auto input = std::make_unique<MtpDraftGraphBucket>(model_runner_, device_, batch,
                                                        config_.speculative_verify_width - 1);
      input->initialize(target_hidden_states, seed_step_state);
      owner.capture(Phase::Draft, batch, {device_.index()}, model_runner_.runner().group(),
                    std::move(input), model_runner_.runner().attention_tp_group());
    }
    return dynamic_cast<MtpDraftGraphBucket&>(owner.input(Phase::Draft, batch))
        .execute(token_ids, positions, target_hidden_states, state_index, seed_step_state, num_draft_tokens);
  }

  QwenTargetVerifyGraphOutput
  execute_mtp_extend(const at::Tensor &token_ids, const at::Tensor &positions,
                     const at::Tensor &target_hidden_states,
                     const at::Tensor &state_index,
                     const at::Tensor &select_index, std::int64_t bucket = 0) {
    const std::int64_t batch = bucket > 0 ? bucket : speculative_bucket(state_index, false);
    auto& owner = *model_runner_.draft_runner().speculative_graph_runner();
    using Phase = SpeculativeCudaGraphRunner::Phase;
    if (!owner.contains(Phase::Extend, batch)) {
      require_startup_capture();
      auto input = std::make_unique<MtpGraphBucket>(model_runner_, device_, batch,
                                                  config_.speculative_verify_width);
      input->initialize(target_hidden_states);
      owner.capture(Phase::Extend, batch, {device_.index()}, model_runner_.runner().group(),
                    std::move(input), model_runner_.runner().attention_tp_group());
    }
    return dynamic_cast<MtpGraphBucket&>(owner.input(Phase::Extend, batch))
        .execute(token_ids, positions, target_hidden_states, state_index, select_index);
  }

  std::size_t node_count(const QwenDecodeGraphKey &key) const {
    return graphs_ ? graphs_->node_count(key) : 0;
  }

  [[nodiscard]] std::optional<std::int64_t>
  speculative_dp_bucket(std::int64_t requests, bool verify) const {
    const auto &sizes = verify ? config_.verify_batch_sizes : config_.batch_sizes;
    if (requests <= 0 || sizes.empty() || requests > sizes.back()) return std::nullopt;
    return pad_decode_graph_batch(requests, sizes);
  }
  template <class Bucket>
  void replay_idle(SpeculativeCudaGraphRunner &owner, SpeculativeCudaGraphRunner::Phase phase,
                   std::int64_t bucket) {
    if (!owner.contains(phase, bucket))
      throw std::logic_error("Qwen speculative DP bucket was not captured at startup");
    dynamic_cast<Bucket &>(owner.input(phase, bucket)).replay_idle();
  }
  void replay_idle_target_verify(std::int64_t bucket) {
    replay_idle<TargetVerifyGraphBucket>(*model_runner_.runner().speculative_graph_runner(),
                                         SpeculativeCudaGraphRunner::Phase::Verify, bucket);
  }
  void replay_idle_mtp_draft(std::int64_t bucket) {
    replay_idle<MtpDraftGraphBucket>(*model_runner_.draft_runner().speculative_graph_runner(),
                                     SpeculativeCudaGraphRunner::Phase::Draft, bucket);
  }
  void replay_idle_mtp_extend(std::int64_t bucket) {
    replay_idle<MtpGraphBucket>(*model_runner_.draft_runner().speculative_graph_runner(),
                                SpeculativeCudaGraphRunner::Phase::Extend, bucket);
  }

  // Startup stages reserved device inputs into the same ordinary-decode buckets.
  at::Tensor execute_decode_step(const at::Tensor &token_ids,
                                 const at::Tensor &positions,
                                 const at::Tensor &logical_slots) {
    ForwardBatch batch;
    batch.forward_mode = ForwardMode::DECODE;
    batch.batch_size = token_ids.numel();
    batch.input_ids = token_ids;
    batch.positions = positions;
    batch.req_pool_indices = logical_slots;
    batch.decode_inputs_from_device = true;
    // Under attention DP every rank captures the same bucket together: equal
    // raw counts select it (the bucket supplies the transports' counts).
    if (const auto* dp = model_runner_.dp_attention())
      batch.original_global_num_tokens_cpu = std::vector<std::int64_t>(
          static_cast<std::size_t>(dp->config.topology.attn_dp_size()), batch.batch_size);
    return require_graphs().execute_unplanned(batch);
  }

  // One startup bucket (ModelRunner captures the largest first, so smaller
  // shapes reuse its graph-pool storage).
  void capture_decode_step(std::int64_t batch_size) {
    const auto long_options =
        at::TensorOptions().device(device_).dtype(at::kLong);
    const auto int_options =
        at::TensorOptions().device(device_).dtype(at::kInt);
    if (require_graphs().contains({ForwardMode::DECODE, 1, batch_size, 0}))
      return;
    // Slot zero is permanently reserved for padding. Capturing and the
    // initial replay may mutate only that inert row.
    (void)execute_decode_step(at::zeros({batch_size}, long_options),
                              at::zeros({batch_size}, long_options),
                              at::zeros({batch_size}, int_options));
  }

  void capture_speculative_steps() {
    model_runner_.runner().set_speculative_graph_runner(
        std::make_unique<SpeculativeCudaGraphRunner>(device_.index(), graph_pool_));
    model_runner_.draft_runner().set_speculative_graph_runner(
        std::make_unique<SpeculativeCudaGraphRunner>(device_.index(), graph_pool_));
    struct StartupScope {
      bool& flag;
      explicit StartupScope(bool& flag) : flag(flag) { flag = true; }
      ~StartupScope() { flag = false; }
    } scope(capturing_);
    const std::int64_t kVerifyWidth = config_.speculative_verify_width;
    const auto long_options =
        at::TensorOptions().device(device_).dtype(at::kLong);
    const auto int_options =
        at::TensorOptions().device(device_).dtype(at::kInt);

    // Capture the largest shape first so all smaller shapes can reuse the same
    // global graph-pool storage. All rows use permanently reserved
    // request/recurrent slot zero, exactly as the individual buckets' capture
    // warm-ups do.
    const auto &verify_sizes = config_.verify_batch_sizes.empty()
        ? config_.batch_sizes : config_.verify_batch_sizes;
    for (auto bucket = verify_sizes.rbegin(); bucket != verify_sizes.rend(); ++bucket) {
      const std::int64_t batch = *bucket;
      const std::int64_t rows = batch * kVerifyWidth;
      const at::Tensor state_index = at::zeros({batch}, int_options);
      const at::Tensor recurrent_index = at::zeros({batch}, int_options);
      const at::Tensor verify_tokens = at::zeros({rows}, long_options);
      const at::Tensor verify_positions =
          at::zeros({kQwenPositionRows, rows}, long_options);

      double capture_available = available_gpu_memory_gb(device_.index());
      const auto record_memory = [&](const char* phase, bool draft) {
        const double available = available_gpu_memory_gb(device_.index());
        auto& usage = draft ? model_runner_.runner().memory_usage.draft_graph_memory_usage
                            : model_runner_.runner().memory_usage.graph_memory_usage;
        usage[phase] += capture_available - available;
        capture_available = available;
      };
      QwenTargetVerifyGraphOutput verified = execute_target_verify(
          verify_tokens, verify_positions, state_index, recurrent_index, batch);
      record_memory("target_verify", false);
      // Draft buckets align request rows (captured_req_width 1): a subset.
      if (!std::binary_search(config_.batch_sizes.begin(), config_.batch_sizes.end(), batch))
        continue;
      const at::Tensor seed_rows =
          at::arange(0, rows, kVerifyWidth, long_options);
      QwenTargetVerifyGraphOutput extended = execute_mtp_extend(
          verify_tokens, verify_positions, verified.hidden_states, state_index,
          seed_rows, batch);
      record_memory("draft_extend", true);
      SpeculativeStepState seed_state = std::move(extended.step_state);
      for (at::Tensor &rank : seed_state)
        rank = rank.index_select(0, seed_rows.to(rank.device(), true));
      (void)execute_mtp_draft(
          at::zeros({batch}, long_options),
          at::zeros({kQwenPositionRows, (kVerifyWidth - 2) * batch}, long_options),
          extended.hidden_states, state_index,
          seed_state, static_cast<std::size_t>(kVerifyWidth - 1), batch);
      record_memory("draft_decode", true);
    }
  }

  void invalidate() {
    if (graphs_) graphs_->invalidate();
  }

private:
  QwenExecutableModel &model_runner_;
  at::Device device_;
  QwenDecodeGraphConfig config_;
  c10::MempoolId_t graph_pool_;
  CudaGraphRunner* graphs_;
  bool capturing_ = false;
  void require_startup_capture() const {
    if (!capturing_) throw std::logic_error("Qwen speculative graph bucket was not captured at startup");
  }
  CudaGraphRunner& require_graphs() const {
    if (!graphs_) throw std::logic_error("Qwen4Exp decode CUDA graphs were not captured");
    return *graphs_;
  }
  [[nodiscard]] std::int64_t
  speculative_bucket(const at::Tensor &state_index, bool verify) const {
    if (config_.speculative_verify_width <= 1)
      throw std::logic_error("speculative graphs are not configured");
    const auto &sizes = verify && !config_.verify_batch_sizes.empty()
        ? config_.verify_batch_sizes : config_.batch_sizes;
    const std::int64_t bucket = pad_decode_graph_batch(state_index.size(0), sizes);
    if (bucket <= 0)
      throw std::invalid_argument(
          "speculative batch exceeds the largest CUDA graph batch size");
    return bucket;
  }

};

QwenDecodeCudaGraphRunner::QwenDecodeCudaGraphRunner(
    QwenExecutableModel &model_runner, at::Device device, QwenDecodeGraphConfig config)
    : impl_(std::make_unique<Impl>(model_runner, std::move(device),
                                   std::move(config))) {}

QwenDecodeCudaGraphRunner::~QwenDecodeCudaGraphRunner() = default;

QwenDecodeGraphState QwenDecodeCudaGraphRunner::state() const {
  return impl_->state();
}

at::Tensor QwenDecodeCudaGraphRunner::execute(ForwardBatch &batch) {
  return impl_->execute(batch);
}

QwenTargetVerifyGraphOutput QwenDecodeCudaGraphRunner::execute_target_verify(
    const at::Tensor &token_ids, const at::Tensor &positions,
    const at::Tensor &state_index, const at::Tensor &recurrent_state_index,
    std::int64_t bucket) {
  return impl_->execute_target_verify(
      token_ids, positions, state_index, recurrent_state_index, bucket);
}

std::optional<std::int64_t>
QwenDecodeCudaGraphRunner::speculative_dp_bucket(std::int64_t requests, bool verify) const {
  return impl_->speculative_dp_bucket(requests, verify);
}
void QwenDecodeCudaGraphRunner::replay_idle_target_verify(std::int64_t bucket) {
  impl_->replay_idle_target_verify(bucket);
}
void QwenDecodeCudaGraphRunner::replay_idle_mtp_draft(std::int64_t bucket) {
  impl_->replay_idle_mtp_draft(bucket);
}
void QwenDecodeCudaGraphRunner::replay_idle_mtp_extend(std::int64_t bucket) {
  impl_->replay_idle_mtp_extend(bucket);
}

at::Tensor QwenDecodeCudaGraphRunner::execute_decode_step(
    const at::Tensor &token_ids, const at::Tensor &positions,
    const at::Tensor &logical_slots) {
  return impl_->execute_decode_step(token_ids, positions, logical_slots);
}

CudaGraphInit::Decode QwenDecodeCudaGraphRunner::decode_graph_init() {
  return impl_->decode_graph_init();
}

void QwenDecodeCudaGraphRunner::capture_speculative_steps() {
  impl_->capture_speculative_steps();
}

std::int64_t QwenDecodeCudaGraphRunner::max_speculative_batch() const {
  return impl_->max_speculative_batch();
}

at::Tensor QwenDecodeCudaGraphRunner::execute_mtp_draft(
    const at::Tensor &token_ids, const at::Tensor &positions,
    const at::Tensor &target_hidden_states, const at::Tensor &state_index,
    const SpeculativeStepState &seed_step_state,
    std::size_t num_draft_tokens, std::int64_t bucket) {
  return impl_->execute_mtp_draft(token_ids, positions, target_hidden_states,
                                  state_index, seed_step_state,
                                  num_draft_tokens, bucket);
}

QwenTargetVerifyGraphOutput QwenDecodeCudaGraphRunner::execute_mtp_extend(
    const at::Tensor &token_ids, const at::Tensor &positions,
    const at::Tensor &target_hidden_states, const at::Tensor &state_index,
    const at::Tensor &select_index, std::int64_t bucket) {
  return impl_->execute_mtp_extend(token_ids, positions, target_hidden_states,
                                   state_index, select_index, bucket);
}

std::size_t
QwenDecodeCudaGraphRunner::node_count(const QwenDecodeGraphKey &key) const {
  return impl_->node_count(key);
}

void QwenDecodeCudaGraphRunner::invalidate() { impl_->invalidate(); }

} // namespace qvac_grid
