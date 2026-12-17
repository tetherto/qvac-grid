#include "qvac_grid/model_executor/forward_batch.h"
#include "qvac_grid/layers/attention/attention_backend.h"
#include "qvac_grid/multimodal/multimodal_embedding.h"
#include "qvac_grid/utils/host_tensor.h"
#include "qvac_grid/utils/confidential_compute.h"

#include <ATen/Functions.h>

#include <algorithm>
#include <iterator>
#include <numeric>
#include <stdexcept>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>

namespace qvac_grid {
namespace {

void validate_mode(ForwardMode mode) {
  switch (mode) {
  case ForwardMode::EXTEND:
  case ForwardMode::DECODE:
  case ForwardMode::MIXED:
  case ForwardMode::IDLE:
  case ForwardMode::TARGET_VERIFY:
  case ForwardMode::DRAFT_EXTEND_V2:
  case ForwardMode::PREBUILT:
  case ForwardMode::SPLIT_PREFILL:
  case ForwardMode::DLLM_EXTEND:
    return;
  }
  throw std::invalid_argument("unknown ForwardMode value");
}

template <typename T>
at::Tensor upload(const std::vector<T> &values, at::ScalarType dtype,
                  const at::Device &device) {
  return host_tensor(values, dtype, device);
}

at::Tensor upload_bool(const std::vector<bool> &values,
                       const at::Device &device) {
  return host_tensor(values, at::kBool, device);
}

template <typename T>
at::Tensor upload_optional(const std::optional<std::vector<T>> &values,
                           at::ScalarType dtype, const at::Device &device) {
  return values ? upload(*values, dtype, device) : at::Tensor{};
}

at::Tensor own_optional_tensor(const std::shared_ptr<at::Tensor> &source,
                               const at::Device &device) {
  if (!source || !source->defined()) {
    return {};
  }
  // A pageable blocking upload waits for the stream's queued work; stage CPU
  // sources pinned and nonblocking where CC allows. The staging buffer is
  // always this batch's own: the caller may reuse its tensor after return.
  if (source->is_cpu() && device.is_cuda() && is_pin_memory_available(device)) {
    auto pinned = at::empty(source->sizes(), source->options().pinned_memory(true));
    pinned.copy_(*source);
    return pinned.to(device, pinned.scalar_type(), /*non_blocking=*/true, /*copy=*/true);
  }
  return source->to(device, source->scalar_type(), /*non_blocking=*/false,
                   /*copy=*/true);
}

void require(bool condition, std::string message) {
  if (!condition) {
    throw std::invalid_argument(std::move(message));
  }
}

void require_batch_sized(std::size_t size, std::size_t batch_size,
                         std::string_view field) {
  require(size == batch_size,
          std::string(field) + " must contain one value per request");
}

std::int64_t sum_i32(const std::vector<std::int32_t> &values) {
  return std::accumulate(values.begin(), values.end(), std::int64_t{0});
}

void validate_mlp_sync_counts(const ScheduleBatch &batch) {
  if (batch.global_num_tokens.has_value() !=
      batch.global_num_tokens_for_logprob.has_value()) {
    throw std::invalid_argument(
        "global token counts and logprob token counts must be paired");
  }
  if (batch.global_num_tokens) {
    require(batch.global_num_tokens->size() ==
                batch.global_num_tokens_for_logprob->size(),
            "global token-count arrays must have equal sizes");
  }
}

void validate_schedule_batch(const ScheduleBatch &batch) {
  validate_mode(batch.forward_mode);
  if (batch.global_forward_mode) {
    validate_mode(*batch.global_forward_mode);
  }

  const auto batch_size = batch.seq_lens.size();
  require_batch_sized(batch.req_pool_indices.size(), batch_size,
                      "req_pool_indices");
  if (batch.orig_seq_lens) {
    require_batch_sized(batch.orig_seq_lens->size(), batch_size,
                        "orig_seq_lens");
  }
  if (batch.mamba_track_indices) {
    require_batch_sized(batch.mamba_track_indices->size(), batch_size,
                        "mamba_track_indices");
  }
  if (batch.mamba_track_mask) {
    require_batch_sized(batch.mamba_track_mask->size(), batch_size,
                        "mamba_track_mask");
  }
  if (batch.mamba_track_seqlens) {
    require_batch_sized(batch.mamba_track_seqlens->size(), batch_size,
                        "mamba_track_seqlens");
  }
  if (batch.encoder_lens) {
    require_batch_sized(batch.encoder_lens->size(), batch_size, "encoder_lens");
  }

  if (is_idle(batch.forward_mode)) {
    require(batch_size == 0 && batch.input_ids.empty() &&
                batch.out_cache_loc.empty() && batch.num_prefill_reqs == 0,
            "IDLE ForwardBatch must not contain requests or tokens");
    return;
  }

  require(batch_size > 0, "non-IDLE ForwardBatch must contain a request");
  require(batch.num_prefill_reqs >= 0 &&
              batch.num_prefill_reqs <= static_cast<std::int64_t>(batch_size),
          "num_prefill_reqs must fit the request batch");
  if (is_decode(batch.forward_mode)) {
    require(batch.num_prefill_reqs == 0,
            "DECODE must not contain prefill rows");
  }
  if (is_mixed(batch.forward_mode)) {
    require(batch.num_prefill_reqs > 0 &&
                batch.num_prefill_reqs < static_cast<std::int64_t>(batch_size),
            "MIXED must contain both prefill and decode rows");
  }
  require(std::all_of(batch.seq_lens.begin(), batch.seq_lens.end(),
                      [](std::int64_t length) { return length >= 0; }),
          "sequence lengths must be non-negative");

  require(batch.out_cache_loc.size() == batch.input_ids.size(),
          "out_cache_loc must contain one location per input token");
  if (batch.out_cache_loc_virtual) {
    require(batch.out_cache_loc_virtual->size() == batch.out_cache_loc.size(),
            "out_cache_loc_virtual must match out_cache_loc");
  }
  if (is_decode(batch.forward_mode)) {
    require(batch.input_ids.size() == batch_size,
            "DECODE must contain one input token per request");
  }
  if (is_target_verify(batch.forward_mode) &&
      batch.input_ids.size() != batch_size) {
    require(batch.positions &&
                batch.positions->size() == batch.input_ids.size(),
            "multi-token TARGET_VERIFY requires explicit positions");
  }

  // As in init_new, extend fields are absent only on decode and idle.
  // TARGET_VERIFY may carry them but obtains positions from spec_info;
  // permit either representation at this scheduler/runner boundary.
  const bool needs_extend = !is_decode_or_idle(batch.forward_mode) &&
                            !is_target_verify(batch.forward_mode);
  if (needs_extend) {
    require(batch.extend_seq_lens.has_value() &&
                batch.extend_prefix_lens.has_value(),
            "forward mode requires extend sequence and prefix lengths");
  }
  if (batch.extend_seq_lens || batch.extend_prefix_lens) {
    require(batch.extend_seq_lens.has_value() &&
                batch.extend_prefix_lens.has_value(),
            "extend sequence and prefix lengths must be supplied together");
    require_batch_sized(batch.extend_seq_lens->size(), batch_size,
                        "extend_seq_lens");
    require_batch_sized(batch.extend_prefix_lens->size(), batch_size,
                        "extend_prefix_lens");
    const auto token_count = sum_i32(*batch.extend_seq_lens);
    require(token_count >= 0, "extend sequence lengths must be non-negative");
    require(token_count == static_cast<std::int64_t>(batch.input_ids.size()),
            "sum(extend_seq_lens) must equal the input token count");
    if (batch.extend_num_tokens) {
      require(*batch.extend_num_tokens == token_count,
              "extend_num_tokens does not match extend_seq_lens");
    }
  }
  if (batch.extend_logprob_start_lens) {
    require_batch_sized(batch.extend_logprob_start_lens->size(), batch_size,
                        "extend_logprob_start_lens");
  }
  if (batch.top_logprobs_nums) {
    require_batch_sized(batch.top_logprobs_nums->size(), batch_size,
                        "top_logprobs_nums");
  }
  if (batch.positions) {
    require(batch.positions->size() == batch.input_ids.size(),
            "positions must contain one value per input token");
  }
  validate_mlp_sync_counts(batch);
}

std::tuple<at::Tensor, at::Tensor, at::Tensor>
compute_extend_positions(const std::vector<std::int32_t> &prefix_lens,
                         const std::vector<std::int32_t> &extend_lens,
                         const at::Device &device, bool include_positions) {
  std::vector<std::int64_t> positions;
  if (include_positions) {
    positions.reserve(static_cast<std::size_t>(sum_i32(extend_lens)));
  }
  std::vector<std::int32_t> starts(extend_lens.size(), 0);
  std::vector<std::int32_t> cu_seqlens(extend_lens.size() + 1, 0);
  std::int32_t start = 0;
  for (std::size_t request = 0; request < extend_lens.size(); ++request) {
    require(prefix_lens[request] >= 0 && extend_lens[request] >= 0,
            "extend prefix and sequence lengths must be non-negative");
    starts[request] = start;
    if (include_positions) {
      for (std::int32_t offset = 0; offset < extend_lens[request]; ++offset) {
        positions.push_back(static_cast<std::int64_t>(prefix_lens[request]) +
                            offset);
      }
    }
    start += extend_lens[request];
    cu_seqlens[request + 1] = start;
  }
  return {
      include_positions ? upload(positions, at::kLong, device) : at::Tensor{},
      upload(starts, at::kInt, device), upload(cu_seqlens, at::kInt, device)};
}

} // namespace

std::string_view to_string(ForwardMode mode) {
  switch (mode) {
  case ForwardMode::EXTEND:
    return "EXTEND";
  case ForwardMode::DECODE:
    return "DECODE";
  case ForwardMode::MIXED:
    return "MIXED";
  case ForwardMode::IDLE:
    return "IDLE";
  case ForwardMode::TARGET_VERIFY:
    return "TARGET_VERIFY";
  case ForwardMode::DRAFT_EXTEND_V2:
    return "DRAFT_EXTEND_V2";
  case ForwardMode::PREBUILT:
    return "PREBUILT";
  case ForwardMode::SPLIT_PREFILL:
    return "SPLIT_PREFILL";
  case ForwardMode::DLLM_EXTEND:
    return "DLLM_EXTEND";
  }
  throw std::invalid_argument("unknown ForwardMode value");
}

bool is_prefill(ForwardMode mode, bool include_draft_extend_v2) noexcept {
  return is_extend(mode, include_draft_extend_v2);
}

bool is_extend(ForwardMode mode, bool include_draft_extend_v2) noexcept {
  return mode == ForwardMode::EXTEND || mode == ForwardMode::MIXED ||
         (include_draft_extend_v2 && mode == ForwardMode::DRAFT_EXTEND_V2) ||
         mode == ForwardMode::TARGET_VERIFY ||
         mode == ForwardMode::SPLIT_PREFILL || mode == ForwardMode::DLLM_EXTEND;
}

bool is_context_parallel_extend(ForwardMode mode,
                                bool include_draft_extend_v2) noexcept {
  return mode == ForwardMode::EXTEND || mode == ForwardMode::MIXED ||
         (include_draft_extend_v2 && mode == ForwardMode::DRAFT_EXTEND_V2);
}

bool is_decode(ForwardMode mode) noexcept {
  return mode == ForwardMode::DECODE;
}
bool is_mixed(ForwardMode mode) noexcept { return mode == ForwardMode::MIXED; }
bool is_idle(ForwardMode mode) noexcept { return mode == ForwardMode::IDLE; }
bool is_decode_or_idle(ForwardMode mode) noexcept {
  return is_decode(mode) || is_idle(mode);
}
bool is_target_verify(ForwardMode mode) noexcept {
  return mode == ForwardMode::TARGET_VERIFY;
}
bool is_draft_extend_v2(ForwardMode mode) noexcept {
  return mode == ForwardMode::DRAFT_EXTEND_V2;
}
bool is_extend_or_draft_extend_or_mixed(ForwardMode mode,
                                        bool include_draft_extend_v2) noexcept {
  return mode == ForwardMode::EXTEND || mode == ForwardMode::MIXED ||
         mode == ForwardMode::SPLIT_PREFILL ||
         (include_draft_extend_v2 && mode == ForwardMode::DRAFT_EXTEND_V2);
}
bool is_cuda_graph(ForwardMode mode) noexcept {
  return mode == ForwardMode::DECODE || mode == ForwardMode::TARGET_VERIFY ||
         mode == ForwardMode::IDLE || mode == ForwardMode::DLLM_EXTEND;
}
bool is_cpu_graph(ForwardMode mode) noexcept { return is_decode(mode); }
bool is_split_prefill(ForwardMode mode) noexcept {
  return mode == ForwardMode::SPLIT_PREFILL;
}
bool is_extend_without_speculative(ForwardMode mode) noexcept {
  return is_extend(mode) && !is_target_verify(mode);
}
bool is_prebuilt(ForwardMode mode) noexcept {
  return mode == ForwardMode::PREBUILT;
}
bool is_dllm_extend(ForwardMode mode) noexcept {
  return mode == ForwardMode::DLLM_EXTEND;
}

bool need_capture(CaptureHiddenMode mode) noexcept {
  return mode != CaptureHiddenMode::NULL_MODE;
}
bool is_full(CaptureHiddenMode mode) noexcept {
  return mode == CaptureHiddenMode::FULL;
}
bool is_last(CaptureHiddenMode mode) noexcept {
  return mode == CaptureHiddenMode::LAST;
}

ForwardBatch ForwardBatch::init_new(const ScheduleBatch &batch,
                                    const at::Device &target_device) {
  // The metadata lives on the model runner's device: a CUDA device, or the
  // host for host-only workers.
  require(target_device.is_cuda() || target_device.is_cpu(),
          "ForwardBatch metadata must be constructed on a CUDA device or the host");
  validate_schedule_batch(batch);

  ForwardBatch result;
  result.forward_mode = batch.forward_mode;
  result.batch_size = static_cast<std::int64_t>(batch.seq_lens.size());
  result.num_prefill_reqs = batch.forward_mode == ForwardMode::EXTEND
                                ? result.batch_size
                                : batch.num_prefill_reqs;
  result.seq_lens_sum = batch.seq_lens_sum.value_or(std::accumulate(
      batch.seq_lens.begin(), batch.seq_lens.end(), std::int64_t{0}));
  result.device = target_device;
  result.seq_lens_cpu = batch.seq_lens;
  result.req_pool_indices_cpu = batch.req_pool_indices;

  if (std::any_of(batch.reqs.begin(),batch.reqs.end(),[](const auto& req) { return req && req->mm_inputs; })) {
    std::array<std::vector<std::int64_t>,3> axes;
    for (std::size_t row=0; row<batch.reqs.size(); ++row) {
      const auto& mm=batch.reqs[row]->mm_inputs;
      result.mm_inputs.push_back(mm);
      const std::int64_t count=is_decode(batch.forward_mode) ? 1 : batch.extend_seq_lens->at(row);
      const std::int64_t begin=is_decode(batch.forward_mode) ? batch.seq_lens[row]-1 : batch.extend_prefix_lens->at(row);
      const auto positions=multimodal_mrope_slice(mm.get(),begin,count);
      for (std::size_t axis=0; axis<3; ++axis)
        axes[axis].insert(axes[axis].end(),positions.begin()+axis*count,positions.begin()+(axis+1)*count);
    }
    std::vector<std::int64_t> positions;
    for (const auto& axis:axes) positions.insert(positions.end(),axis.begin(),axis.end());
    result.mrope_positions=upload(positions,at::kLong,target_device).view({3,static_cast<std::int64_t>(batch.input_ids.size())});
  }

  result.input_ids_upload_source = at::empty(
      {static_cast<std::int64_t>(batch.input_ids.size())},
      at::TensorOptions().device(at::kCPU).dtype(at::kLong)
          .pinned_memory(target_device.is_cuda()));
  std::copy(batch.input_ids.begin(), batch.input_ids.end(),
            result.input_ids_upload_source.data_ptr<std::int64_t>());
  result.input_ids = result.input_ids_upload_source.to(
      target_device, /*non_blocking=*/target_device.is_cuda(), /*copy=*/true);
  result.input_ids_upload_result = result.input_ids;
  result.input_ids_upload_version = result.input_ids.is_inference()
      ? -1 : result.input_ids._version();
  result.req_pool_indices =
      upload(batch.req_pool_indices, at::kLong, target_device);
  result.seq_lens = upload(batch.seq_lens, at::kLong, target_device);
  result.out_cache_loc = upload(batch.out_cache_loc, at::kLong, target_device);
  result.orig_seq_lens =
      upload_optional(batch.orig_seq_lens, at::kInt, target_device);
  result.out_cache_loc_virtual =
      upload_optional(batch.out_cache_loc_virtual, at::kLong, target_device);

  result.mamba_track_indices_cpu = batch.mamba_track_indices;
  result.mamba_track_mask_cpu = batch.mamba_track_mask;
  result.mamba_track_seqlens_cpu = batch.mamba_track_seqlens;
  result.mamba_track_indices =
      upload_optional(batch.mamba_track_indices, at::kLong, target_device);
  result.mamba_track_mask =
      batch.mamba_track_mask
          ? upload_bool(*batch.mamba_track_mask, target_device)
          : at::Tensor{};
  result.mamba_track_seqlens =
      upload_optional(batch.mamba_track_seqlens, at::kLong, target_device);
  result.mamba_cow_src_indices =
      upload_optional(batch.mamba_cow_src_indices, at::kLong, target_device);
  result.mamba_cow_dst_indices =
      upload_optional(batch.mamba_cow_dst_indices, at::kLong, target_device);
  result.mamba_clear_indices =
      upload_optional(batch.mamba_clear_indices, at::kLong, target_device);

  if (batch.engram_history) {
    require(is_extend_without_speculative(batch.forward_mode),
            "engram_history requires a non-speculative extend batch");
    require(batch.engram_history->dim() == 2 &&
                batch.engram_history->size(0) == result.batch_size &&
                batch.engram_history->size(1) > 0 &&
                (batch.engram_history->scalar_type() == at::kInt ||
                 batch.engram_history->scalar_type() == at::kLong),
            "engram_history must be int32/int64 [requests, predecessors]");
    result.engram_history = own_optional_tensor(batch.engram_history, target_device);
  }
  result.input_embeds = own_optional_tensor(batch.input_embeds, target_device);
  result.replace_embeds =
      own_optional_tensor(batch.replace_embeds, target_device);
  result.replace_positions =
      own_optional_tensor(batch.replace_positions, target_device);
  result.token_type_ids =
      own_optional_tensor(batch.token_type_ids, target_device);
  result.encoder_lens =
      upload_optional(batch.encoder_lens, at::kLong, target_device);
  result.encoder_out_cache_loc =
      upload_optional(batch.encoder_out_cache_loc, at::kLong, target_device);

  result.return_logprob = batch.return_logprob;
  result.is_prefill_only = batch.is_prefill_only;
  result.decode_cuda_graph_token_width = batch.decode_cuda_graph_token_width;
  result.decode_cuda_graph_bucket_size = batch.decode_cuda_graph_bucket_size;
  result.decode_cuda_graph_generation = batch.decode_cuda_graph_generation;
  result.decode_cuda_graph_captured = batch.decode_cuda_graph_captured;
  result.capture_hidden_mode = batch.capture_hidden_mode;
  result.return_hidden_states_before_norm =
      batch.return_hidden_states_before_norm;
  result.top_logprobs_nums = batch.top_logprobs_nums;
  result.token_ids_logprobs = batch.token_ids_logprobs;

  result.extend_prefix_lens_cpu = batch.extend_prefix_lens;
  result.extend_seq_lens_cpu = batch.extend_seq_lens;
  result.extend_logprob_start_lens_cpu = batch.extend_logprob_start_lens;
  result.extend_seq_lens =
      upload_optional(batch.extend_seq_lens, at::kInt, target_device);
  result.extend_prefix_lens =
      upload_optional(batch.extend_prefix_lens, at::kInt, target_device);
  if (batch.extend_seq_lens) {
    result.extend_num_tokens =
        batch.extend_num_tokens.value_or(sum_i32(*batch.extend_seq_lens));
    auto [computed_positions, starts, cu_seqlens] = compute_extend_positions(
        *batch.extend_prefix_lens, *batch.extend_seq_lens, target_device,
        !batch.positions.has_value());
    result.extend_start_loc = std::move(starts);
    result.extend_cu_seqlens = std::move(cu_seqlens);
    if (computed_positions.defined()) {
      result.positions = std::move(computed_positions);
    }
  }
  result.extend_input_logprob_token_ids_cpu =
      batch.extend_input_logprob_token_ids;
  result.extend_input_logprob_token_ids_gpu = upload_optional(
      batch.extend_input_logprob_token_ids, at::kLong, target_device);

  if (is_idle(batch.forward_mode)) {
    result.positions =
        upload(std::vector<std::int64_t>{}, at::kLong, target_device);
  } else if (batch.positions) {
    result.positions = upload(*batch.positions, at::kLong, target_device);
  } else if (is_decode(batch.forward_mode) ||
             is_target_verify(batch.forward_mode)) {
    result.positions = at::clamp(result.seq_lens - 1, 0).to(at::kLong);
  }

  result.init_mlp_sync_fields(batch, static_cast<std::int64_t>(batch.input_ids.size()));
  if (batch.num_token_non_padded) {
    result.num_token_non_padded =
        upload(std::vector<std::int32_t>{*batch.num_token_non_padded}, at::kInt,
               target_device)
            .reshape({});
  }

  require(result.positions.defined(),
          "ForwardBatch position construction produced no tensor");
  return result;
}

void ForwardBatch::init_mlp_sync_fields(const ScheduleBatch &batch,
                                        std::int64_t num_input_tokens) {
  validate_mlp_sync_counts(batch);
  global_forward_mode = batch.global_forward_mode;
  is_extend_in_batch = batch.is_extend_in_batch;
  can_run_decode_cuda_graph = batch.can_run_decode_cuda_graph;
  can_run_dp_prefill_cuda_graph = batch.can_run_dp_prefill_cuda_graph;
  dp_prefill_cuda_graph_max_prefix_len = batch.dp_prefill_cuda_graph_max_prefix_len;
  global_num_tokens_cpu = batch.global_num_tokens;
  original_global_num_tokens_cpu = batch.global_num_tokens;
  global_num_tokens_gpu = upload_optional(batch.global_num_tokens, at::kLong, device);
  global_num_tokens_for_logprob_cpu = batch.global_num_tokens_for_logprob;
  global_num_tokens_for_logprob_gpu =
      upload_optional(batch.global_num_tokens_for_logprob, at::kLong, device);
  // Always retain the host count, even when the optional device scalar is
  // unused. MLP padding must not change it.
  global_num_token_non_padded_cpu = batch.global_num_token_non_padded.value_or(
      static_cast<std::int32_t>(num_input_tokens));
  global_num_token_non_padded = at::Tensor{};
  if (batch.global_num_token_non_padded) {
    global_num_token_non_padded =
        upload(std::vector<std::int32_t>{*batch.global_num_token_non_padded},
               at::kInt, device)
            .reshape({});
  }
}

void ForwardBatch::init_speculative_mlp_sync_fields(
    const std::vector<std::int64_t>& requests,
    const std::vector<std::int64_t>& logprob_requests, bool can_run_graph) {
  if (!spec_info || requests.empty() || requests.size() != logprob_requests.size())
    throw std::invalid_argument("speculative MLP sync requires a spec input and paired shard counts");
  const auto scale = [](const auto& counts, std::int64_t width) {
    if (width <= 0) throw std::invalid_argument("speculative token width must be positive");
    auto scaled = counts;
    for (auto& n : scaled) {
      if (n < 0 || n > std::numeric_limits<std::int64_t>::max() / width)
        throw std::invalid_argument("speculative shard count exceeds token range");
      n *= width;
    }
    return scaled;
  };
  auto tokens = scale(requests, spec_info->num_tokens_per_req());
  auto logprob = scale(logprob_requests, spec_info->num_tokens_for_logprob_per_req());
  global_forward_mode.reset();
  is_extend_in_batch = false;
  can_run_decode_cuda_graph = can_run_graph;
  original_global_num_tokens_cpu = requests;
  global_num_tokens_cpu = tokens;
  global_num_tokens_gpu = upload(tokens, at::kLong, device);
  global_num_tokens_for_logprob_cpu = logprob;
  global_num_tokens_for_logprob_gpu = upload(logprob, at::kLong, device);
  global_num_token_non_padded_cpu = static_cast<std::int32_t>(num_tokens());
  global_num_token_non_padded = at::Tensor{};
}

std::int64_t ForwardBatch::num_tokens() const noexcept {
  return input_ids.defined() ? input_ids.size(0) : 0;
}

at::Tensor ForwardBatch::host_input_ids() const {
  if (!input_ids.defined() || input_ids.is_inference() ||
      !input_ids_upload_result.defined() ||
      !input_ids.is_same(input_ids_upload_result) ||
      input_ids._version() != input_ids_upload_version)
    return {};
  return input_ids_upload_source;
}

bool ForwardBatch::all_tensors_on_device() const {
  const at::Tensor tensors[] = {
      input_ids,
      req_pool_indices,
      seq_lens,
      out_cache_loc,
      orig_seq_lens,
      out_cache_loc_virtual,
      positions,
      mrope_positions,
      extend_seq_lens,
      extend_prefix_lens,
      extend_start_loc,
      extend_cu_seqlens,
      extend_input_logprob_token_ids_gpu,
      mamba_track_indices,
      mamba_cache_indices,
      mamba_track_mask,
      mamba_track_seqlens,
      mamba_cow_src_indices,
      mamba_cow_dst_indices,
      mamba_clear_indices,
      engram_history,
      input_embeds,
      replace_embeds,
      replace_positions,
      token_type_ids,
      encoder_lens,
      encoder_out_cache_loc,
      global_num_tokens_gpu,
      dp_local_start_pos,
      dp_local_num_tokens,
      global_num_tokens_for_logprob_gpu,
      global_num_token_non_padded,
      num_token_non_padded,
      hidden_states,
      residual,
  };
  return std::all_of(std::begin(tensors), std::end(tensors),
                     [&](const at::Tensor &tensor) {
                       return !tensor.defined() || tensor.device() == device;
                     });
}

void ForwardBatch::mark_forward_metadata_ready(bool replan_equivalent) {
  forward_metadata_ready = true;
  forward_metadata_planned_bs = batch_size;
  forward_metadata_planned_num_tokens = num_tokens();
  forward_metadata_replan_equivalent = replan_equivalent;
}

bool ForwardBatch::needs_forward_metadata_init() const noexcept {
  if (!forward_metadata_ready) {
    return true;
  }
  if (!forward_metadata_replan_equivalent) {
    return false;
  }
  return batch_size != forward_metadata_planned_bs ||
         num_tokens() != forward_metadata_planned_num_tokens;
}

} // namespace qvac_grid
