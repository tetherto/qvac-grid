// GlmMoeDsaForCausalLM NEXTN target verify on the shared speculative graph
// runner (EAGLE's TARGET_VERIFY CUDA graphs over DSA's static-width
// full-context metadata, as the NSA backend's capture/replay for verify).

#include "qvac_grid/models/glm_moe_dsa/glm_moe_dsa_executable_model.h"

#include "qvac_grid/distributed/nccl_group.h"
#include "qvac_grid/layers/attention/dsa_attention_backend.h"
#include "qvac_grid/model_executor/cuda_graph_input_staging.h"
#include "qvac_grid/model_executor/decode_graph_schedule.h"
#include "qvac_grid/model_executor/forward_context.h"
#include "qvac_grid/model_executor/speculative_cuda_graph_runner.h"

#include <algorithm>
#include <limits>
#include <stdexcept>

namespace qvac_grid {
namespace {
// Fixed TARGET_VERIFY inputs; the shared runner owns capture and replay.
class GlmMoeDsaVerifyInputs final : public SpeculativeGraphInput {
 public:
  GlmMoeDsaVerifyInputs(GlmMoeDsaExecutableModel& model, ModelRunner& runner, std::int64_t rows,
                        std::int64_t width, std::int64_t requests)
      : model_(model), runner_(runner), width_(width), requests_(requests) {
    batch_.forward_mode = ForwardMode::TARGET_VERIFY;
    batch_.device = runner.device();
    batch_.batch_size = rows;
    batch_.capture_hidden_mode = CaptureHiddenMode::FULL;
    batch_.can_run_decode_cuda_graph = true;
    const auto opts = at::TensorOptions().device(batch_.device);
    batch_.input_ids = at::zeros({rows * width}, opts.dtype(at::kLong));
    batch_.positions = at::zeros_like(batch_.input_ids);
    batch_.out_cache_loc = at::zeros_like(batch_.input_ids);
    batch_.req_pool_indices = at::zeros({rows}, opts.dtype(at::kLong));
    batch_.seq_lens = at::ones({rows}, opts.dtype(at::kInt));
    batch_.seq_lens_cpu.assign(rows, 1);
    batch_.req_pool_indices_cpu.assign(rows, 0);
    auto spec = std::make_shared<DsaSpecInput>();
    spec->draft_token_num = width;
    batch_.spec_info = std::move(spec);
    // Attention DP: every shard replays the same bucket (MAX_LEN rows).
    if (const auto& dp = runner.dp_attention_config()) batch_.init_dp_graph_counts(*dp, width, width);
  }
  void prepare_capture() override {
    auto& backend = *runner_.attention_backend();
    ForwardContextScope scope({backend});
    backend.init_forward_metadata_out_graph(batch_, true);
  }
  at::Tensor forward() override {
    auto& backend = *runner_.attention_backend();
    ForwardContextScope scope({backend});
    backend.init_forward_metadata_in_graph(batch_);
    output_ = model_.forward_target_verify_graph(batch_);
    return output_.next_token_logits;
  }
  void after_warmup() override { runner_.attention_backend()->on_after_cuda_graph_warmup(); }

  LogitsProcessorOutput replay(ForwardBatch& live, SpeculativeCudaGraphRunner& graphs) {
    const auto n = live.batch_size, rows = batch_.batch_size;
    // An attention-DP idle shard replays its peers' bucket over padding rows.
    const bool idle = n == 0 && runner_.dp_attention_enabled() && live.original_global_num_tokens_cpu;
    if (!is_target_verify(live.forward_mode) || !live.spec_info ||
        live.spec_info->uniform_verify_tokens() != width_ || (n <= 0 && !idle) || n > rows ||
        live.device != batch_.device || live.capture_hidden_mode != CaptureHiddenMode::FULL ||
        live.req_pool_indices_cpu.size() != static_cast<std::size_t>(n) ||
        live.seq_lens_cpu.size() != static_cast<std::size_t>(n) ||
        live.input_embeds.defined() || live.replace_embeds.defined())
      throw std::invalid_argument("GlmMoeDsa verify graph needs an unpadded fixed-width live batch");
    for (const auto& t : {live.input_ids, live.positions, live.out_cache_loc, live.req_pool_indices,
                         live.seq_lens})
      if (!t.defined() || t.device() != batch_.device || t.dim() != 1)
        throw std::invalid_argument("GlmMoeDsa verify graph needs one-dimensional device inputs");
    if (live.input_ids.scalar_type() != at::kLong || live.positions.scalar_type() != at::kLong ||
        live.out_cache_loc.scalar_type() != at::kLong ||
        live.req_pool_indices.scalar_type() != at::kLong ||
        (live.seq_lens.scalar_type() != at::kInt && live.seq_lens.scalar_type() != at::kLong) ||
        live.input_ids.numel() != n * width_ || live.positions.numel() != n * width_ ||
        live.out_cache_loc.numel() != n * width_ || live.req_pool_indices.numel() != n ||
        live.seq_lens.numel() != n)
      throw std::invalid_argument("GlmMoeDsa verify graph input dtype or shape differs from its buffers");
    for (std::int64_t i = 0; i < n; ++i)
      if (live.req_pool_indices_cpu[i] > requests_)
        throw std::invalid_argument("GlmMoeDsa verify graph request exceeds the pool");
    graphs.activate(SpeculativeCudaGraphRunner::Phase::Verify, rows);
    // Padded rows keep request row 0 (the discard row) and length 1, as at
    // capture.
    GraphInputCopyBatch copies(&runner_.package_kernels());
    copies.add_rows(batch_.input_ids, live.input_ids.contiguous());
    copies.add_rows(batch_.positions, live.positions.contiguous());
    copies.add_rows(batch_.out_cache_loc, live.out_cache_loc.contiguous());
    copies.add_rows(batch_.req_pool_indices, live.req_pool_indices.contiguous());
    copies.add_rows(batch_.seq_lens, live.seq_lens.contiguous(), 1);
    copies.copy();
    batch_.seq_lens_cpu.assign(rows, 1);
    batch_.req_pool_indices_cpu.assign(rows, 0);
    std::copy(live.seq_lens_cpu.begin(), live.seq_lens_cpu.end(), batch_.seq_lens_cpu.begin());
    std::copy(live.req_pool_indices_cpu.begin(), live.req_pool_indices_cpu.end(),
              batch_.req_pool_indices_cpu.begin());
    auto& backend = *runner_.attention_backend();
    ForwardContextScope scope({backend});
    backend.init_forward_metadata_out_graph(batch_);
    graphs.replay(SpeculativeCudaGraphRunner::Phase::Verify, rows);
    auto result = output_;
    result.next_token_logits = result.next_token_logits.narrow(0, 0, n * width_);
    result.hidden_states = result.hidden_states.narrow(0, 0, n * width_);
    return result;
  }

 private:
  GlmMoeDsaExecutableModel& model_;
  ModelRunner& runner_;
  std::int64_t width_, requests_;
  ForwardBatch batch_;
  LogitsProcessorOutput output_;
};
}  // namespace

LogitsProcessorOutput GlmMoeDsaExecutableModel::forward_target_verify_graph(ForwardBatch& batch) {
  if (!is_target_verify(batch.forward_mode) || !batch.spec_info ||
      batch.spec_info->uniform_verify_tokens() <= 0 ||
      batch.capture_hidden_mode != CaptureHiddenMode::FULL)
    throw std::invalid_argument("GlmMoeDsa target verify needs a fixed-width EAGLE window and FULL capture");
  // The graph input planned the attention metadata (out of graph at replay,
  // in graph during capture).
  auto hidden = model().forward(batch);
  return model().logits(hidden, batch);
}

void capture_glm_moe_dsa_verify(ModelRunner& runner, const std::vector<std::int64_t>& buckets,
                                std::int64_t width, std::int64_t requests) {
  auto& model = dynamic_cast<GlmMoeDsaExecutableModel&>(runner.model());
  const auto& dp = runner.dp_attention_config();
  const auto live_capacity = aligned_cuda_graph_request_capacity(
      requests, dp ? dp->topology.attn_tp_size() : 1);
  if (!runner.attention_backend() || runner.decode_graph_runner() ||
      runner.speculative_graph_runner() || buckets.empty() || buckets.front() <= 0 ||
      !std::is_sorted(buckets.begin(), buckets.end()) ||
      std::adjacent_find(buckets.begin(), buckets.end()) != buckets.end() || width <= 0 ||
      std::max(live_capacity, buckets.back()) > std::numeric_limits<std::int32_t>::max() / width)
    throw std::invalid_argument("GlmMoeDsa verify capture needs sorted unique buckets and no other graphs");
  // Eager verification (a batch above the largest bucket) shares the same
  // full-context metadata state, sized for the live request capacity.
  const auto metadata_capacity = std::max(live_capacity, buckets.back());
  runner.attention_backend()->init_cuda_graph_state(metadata_capacity, metadata_capacity * width);
  auto shared = std::make_unique<SpeculativeCudaGraphRunner>(runner.device().index());
  for (auto i = buckets.rbegin(); i != buckets.rend(); ++i)
    shared->capture(SpeculativeCudaGraphRunner::Phase::Verify, *i, runner.devices(), runner.group(),
        std::make_unique<GlmMoeDsaVerifyInputs>(model, runner, *i, width, requests),
        runner.attention_tp_group());
  runner.set_speculative_graph_runner(std::move(shared));
}

std::optional<LogitsProcessorOutput> replay_glm_moe_dsa_verify(ModelRunner& runner,
                                                               ForwardBatch& batch) {
  auto* shared = runner.speculative_graph_runner();
  if (!shared) return std::nullopt;
  const auto phase = SpeculativeCudaGraphRunner::Phase::Verify;
  // Attention DP: every shard replays the bucket of the largest shard.
  const auto bucket = shared->replay_bucket(phase,
      runner.dp_attention_enabled() ? batch.max_dp_batch_size() : batch.batch_size);
  if (!bucket) return std::nullopt;
  return dynamic_cast<GlmMoeDsaVerifyInputs&>(shared->input(phase, *bucket)).replay(batch, *shared);
}

}  // namespace qvac_grid
