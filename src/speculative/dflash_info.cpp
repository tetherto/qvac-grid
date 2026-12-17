#include "qvac_grid/speculative/dflash_info.h"
#include <limits>
#include <algorithm>

namespace qvac_grid {
DFlashVerifyInput::DFlashVerifyInput(at::Tensor tokens, at::Tensor pos,
    std::int64_t width)
    : draft_token(std::move(tokens)), positions(std::move(pos)),
      draft_token_num(width), num_tokens_per_req(width),
      num_tokens_for_logprob_per_req(width) {
  // DFLASH_VERIFY plans without the query-tile hint.
  plan_uniform_q_len = 0;
}

ForwardBatch dflash_verify_host_bounds(const ForwardBatch& committed,
    std::int64_t width, const at::Tensor& reserved,
    std::optional<std::int64_t> reserved_sum) {
  auto batch = committed;
  TORCH_CHECK(width > 0, "DFLASH verify requires positive block width");
  if (!committed.seq_lens_cpu.empty()) {
    batch.seq_lens_sum = 0;
    for (auto& length : batch.seq_lens_cpu) {
      TORCH_CHECK(length <= std::numeric_limits<std::int64_t>::max() - width,
          "DFLASH verify host length overflows int64");
      length += width;
      TORCH_CHECK(length >= 0 && batch.seq_lens_sum <=
          std::numeric_limits<std::int64_t>::max() - length,
          "DFLASH verify host length sum overflows int64");
      batch.seq_lens_sum += length;
    }
  } else if (reserved.defined()) {
    TORCH_CHECK(reserved.device().is_cpu() && reserved.dim() == 1 &&
        reserved.numel() == batch.batch_size && reserved_sum,
        "DFLASH reserved host lengths require one CPU length per request and their sum");
    const auto host = reserved.to(at::kLong).contiguous();
    batch.seq_lens_cpu.resize(host.numel());
    if (host.numel()) std::copy_n(host.const_data_ptr<std::int64_t>(),
        host.numel(), batch.seq_lens_cpu.begin());
    batch.seq_lens_sum = *reserved_sum;
  }
  return batch;
}

ForwardBatch DFlashVerifyInput::prepare_forward_batch(const ForwardBatch& source,
    std::shared_ptr<PagedAttentionPlan> attention_plan,
    const std::function<void(ForwardBatch&)>& prepare_mamba_track) const {
  // A paged target holds its plan here; a backend that owns its verify
  // metadata (DSA) takes the uniform width without one.
  TORCH_CHECK(draft_token_num > 0, "DFLASH verify requires a positive block width");
  auto batch = source;
  batch.input_ids = draft_token;
  batch.positions = positions;
  batch.forward_mode = is_idle(source.forward_mode) ? ForwardMode::IDLE : ForwardMode::TARGET_VERIFY;
  if (!is_idle(batch.forward_mode) && prepare_mamba_track) prepare_mamba_track(batch);
  batch.capture_hidden_mode = capture_hidden_mode;
  batch.return_hidden_states_before_norm = false;
  batch.decode_cuda_graph_token_width = draft_token_num;
  // A new verify cannot inherit an extend/decode metadata readiness receipt.
  batch.forward_metadata_ready = false;
  batch.forward_metadata_planned_bs.reset();
  batch.forward_metadata_planned_num_tokens.reset();
  batch.forward_metadata_replan_equivalent = false;
  batch.input_ids_upload_source = at::Tensor{};
  batch.input_ids_upload_result = at::Tensor{};
  auto spec = std::make_shared<DFlashVerifyInput>(*this);
  spec->plan = std::move(attention_plan);
  spec->req_pool_indices = batch.req_pool_indices;
  spec->tokens = draft_token.numel();
  spec->qo = at::arange(batch.batch_size + 1, at::TensorOptions().dtype(at::kInt)) * draft_token_num;
  spec->kv_lens = batch.seq_lens.to(at::kLong) + draft_token_num;
  if (spec->plan && spec->plan->backend().needs_cpu_seq_lens && !is_idle(batch.forward_mode)) {
    TORCH_CHECK(batch.seq_lens_cpu.size() == static_cast<std::size_t>(batch.batch_size),
        "DFLASH verify attention requires host KV lengths");
    std::vector<std::int32_t> indptr{0};
    for (const auto length : batch.seq_lens_cpu) {
      TORCH_CHECK(length >= 0 && length <= std::numeric_limits<std::int32_t>::max() - indptr.back(),
          "DFLASH verify KV indptr exceeds int32 capacity");
      indptr.push_back(indptr.back() + length);
    }
    spec->kv = at::tensor(indptr, at::kInt);
    spec->last = at::ones({batch.batch_size}, at::TensorOptions().dtype(at::kInt));
  }
  batch.spec_info = std::move(spec);
  return batch;
}
}  // namespace qvac_grid
