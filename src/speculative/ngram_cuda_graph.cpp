#include "qvac_grid/speculative/ngram_cuda_graph.h"

#include "qvac_grid/speculative/ngram_info.h"
#include "qvac_grid/model_executor/speculative_cuda_graph_runner.h"
#include "qvac_grid/model_executor/model_runner.h"
#include "qvac_grid/model_executor/forward_context.h"

#include <numeric>
#include <algorithm>

namespace qvac_grid {
namespace {
// Capture uses reserved padding rows; replay copies only live rows and fills
// sentinels. Corpus lookup/reconstruction and acceptance remain outside the
// graph.
class NgramTargetGraphInput final : public SpeculativeGraphInput {
 public:
  NgramTargetGraphInput(ModelRunner& runner, std::int64_t bs, std::int64_t width)
      : runner_(runner), width_(width), fill_(runner.attention_backend()->get_cuda_graph_seq_len_fill_value()),
        spec_(std::make_shared<NgramVerifyInput>()) {
    const auto i64 = at::TensorOptions().device(runner.device()).dtype(at::kLong);
    batch_.forward_mode = ForwardMode::TARGET_VERIFY;
    batch_.device = runner.device();
    batch_.batch_size = bs;
    batch_.input_ids = at::zeros({bs * width}, i64);
    batch_.positions = at::zeros({bs * width}, i64);
    batch_.req_pool_indices = at::zeros({bs}, i64.dtype(at::kInt));
    batch_.seq_lens = at::full({bs}, fill_, i64);
    batch_.out_cache_loc = at::zeros({bs * width}, i64);
    batch_.mamba_cache_indices = at::full({bs}, -1, i64.dtype(at::kInt));
    // HybridLinearAttnBackend clamps padded query starts to the live token
    // count. Capture has no live requests; replay fills this scalar.
    batch_.num_token_non_padded = at::zeros({1}, i64.dtype(at::kInt));
    batch_.req_pool_indices_cpu.assign(bs, 0);
    batch_.seq_lens_cpu.assign(bs, fill_);
    batch_.seq_lens_sum = bs * fill_;
    batch_.can_run_decode_cuda_graph = true;
    spec_->draft_token_num = width;
    spec_->draft_token = batch_.input_ids;
    spec_->positions = batch_.positions;
    spec_->retrieve_next_token = at::full({bs, width}, -1, i64);
    spec_->retrieve_next_sibling = at::full({bs, width}, -1, i64);
    // Capture masks are all True; the backend owns the packed mask buffer.
    spec_->custom_mask = at::ones({bs * width * (fill_ + width)}, i64.dtype(at::kBool));
    batch_.spec_info = spec_;
    runner_.model().prepare_speculative_graph_inputs(batch_);
  }
  bool can_replay_target(const ForwardBatch& live) const override {
    const auto* spec = dynamic_cast<const NgramVerifyInput*>(live.spec_info.get());
    return spec && spec->draft_token_num == width_ && live.batch_size <= batch_.batch_size;
  }
  void prepare_capture() override { plan(); }
  at::Tensor forward() override {
    ForwardContextScope context(ForwardContext{*runner_.attention_backend()});
    runner_.attention_backend()->init_forward_metadata_in_graph(batch_);
    output_ = runner_.model().forward(batch_, 1);
    return output_.logits_output.next_token_logits;
  }
  void after_warmup() override { runner_.attention_backend()->on_after_cuda_graph_warmup(); }
  void prepare_target_replay(ForwardBatch& live) override {
    TORCH_CHECK(can_replay_target(live), "NGRAM target graph inputs differ from capture");
    runner_.model().prepare_speculative_graph_inputs(live);
    const auto bs = live.batch_size, tokens = bs * width_;
    batch_.num_token_non_padded.fill_(tokens);
    const auto copy_rows = [](at::Tensor& destination, const at::Tensor& source,
                             std::int64_t rows, std::int64_t pad) {
      destination.fill_(pad);
      destination.narrow(0, 0, rows).copy_(source);
    };
    copy_rows(batch_.input_ids, live.input_ids, tokens, 0);
    copy_rows(batch_.positions, live.positions, tokens, 0);
    copy_rows(batch_.out_cache_loc, live.out_cache_loc, tokens, 0);
    copy_rows(batch_.req_pool_indices, live.req_pool_indices, bs, 0);
    copy_rows(batch_.seq_lens, live.seq_lens, bs, fill_);
    if (live.mamba_cache_indices.defined())
      copy_rows(batch_.mamba_cache_indices, live.mamba_cache_indices, bs, -1);
    else
      batch_.mamba_cache_indices.fill_(-1);
    if (batch_.mrope_positions.defined()) {
      TORCH_CHECK(live.mrope_positions.defined(), "target graph requires prepared rotary positions");
      batch_.mrope_positions.zero_();
      batch_.mrope_positions.narrow(1, 0, tokens).copy_(live.mrope_positions);
    }
    batch_.seq_lens_cpu.assign(batch_.batch_size, fill_);
    batch_.req_pool_indices_cpu.assign(batch_.batch_size, 0);
    std::copy(live.seq_lens_cpu.begin(), live.seq_lens_cpu.end(), batch_.seq_lens_cpu.begin());
    std::copy(live.req_pool_indices_cpu.begin(), live.req_pool_indices_cpu.end(), batch_.req_pool_indices_cpu.begin());
    batch_.seq_lens_sum = std::accumulate(batch_.seq_lens_cpu.begin(), batch_.seq_lens_cpu.end(), std::int64_t{0});
    const auto& spec = static_cast<const NgramVerifyInput&>(*live.spec_info);
    copy_rows(spec_->retrieve_next_token, spec.retrieve_next_token, bs, -1);
    copy_rows(spec_->retrieve_next_sibling, spec.retrieve_next_sibling, bs, -1);
    // generate_attn_arg_prefill extends the short live mask for padded rows.
    // Packing/planning happen outside capture, into backend storage.
    spec_->custom_mask = spec.custom_mask;
    plan();
  }
  ModelRunnerOutput target_result(std::int64_t live_bs) override {
    auto result = output_;
    auto& logits = result.logits_output;
    logits.next_token_logits = logits.next_token_logits.narrow(0, 0, live_bs * width_);
    if (logits.hidden_states.defined()) logits.hidden_states = logits.hidden_states.narrow(0, 0, live_bs * width_);
    return result;
  }
 private:
  void plan() {
    runner_.attention_backend()->init_forward_metadata_out_graph(batch_);
    batch_.mark_forward_metadata_ready();
  }
  ModelRunner& runner_;
  std::int64_t width_, fill_;
  std::shared_ptr<NgramVerifyInput> spec_;
  ForwardBatch batch_;
  ModelRunnerOutput output_;
};
}  // namespace
CudaGraphInit::Verify ngram_target_graph_init(ModelRunner& runner,
    std::vector<std::int64_t> buckets, std::int64_t width) {
  CudaGraphInit::Verify result;
  result.batch_sizes = std::move(buckets);
  result.token_width = width;
  result.make_input = [&runner, width](std::int64_t bs) {
    return std::make_unique<NgramTargetGraphInput>(runner, bs, width);
  };
  return result;
}
}  // namespace qvac_grid
