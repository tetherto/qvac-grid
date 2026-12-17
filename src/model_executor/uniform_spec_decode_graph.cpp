#include "qvac_grid/model_executor/uniform_spec_decode_graph.h"
#include "qvac_grid/model_executor/cuda_graph_input_staging.h"
#include "qvac_grid/distributed/nccl_group.h"

namespace qvac_grid {
namespace {
class UniformSpecDecodeGraphInput final : public CudaGraphModel {
 public:
  UniformSpecDecodeGraphInput(ModelRunner& runner, DecodeGraphKey key,
      UniformSpecGraphConfig config)
      : runner_(runner), key_(key), config_(std::move(config)) {
    auto options = at::TensorOptions().device(runner.device()).dtype(at::kLong);
    const auto rows = key.batch_size * key.token_width;
    batch_.forward_mode = key.forward_mode;
    batch_.batch_size = key.batch_size;
    batch_.device = runner.device();
    batch_.decode_cuda_graph_token_width = key.token_width;
    batch_.can_run_decode_cuda_graph = true;
    batch_.input_ids = at::zeros({rows}, options);
    batch_.positions = at::zeros({rows}, options);
    batch_.out_cache_loc = at::zeros({rows}, options);
    batch_.req_pool_indices = at::zeros({key.batch_size}, options);
    batch_.seq_lens = at::full({key.batch_size},
        runner.attention_backend()->get_cuda_graph_seq_len_fill_value(), options);
    batch_.capture_hidden_mode = config_.capture_hidden_mode;
    if (config_.embedding_size > 0)
      batch_.input_embeds = at::zeros({rows, config_.embedding_size}, options.dtype(config_.embedding_dtype));
    batch_.global_num_token_non_padded_cpu = rows;
    batch_.num_token_non_padded = at::full({}, rows, options.dtype(at::kInt));
    spec_ = config_.make_spec
        ? config_.make_spec(batch_.input_ids, batch_.positions, key.token_width)
        : std::make_shared<PagedAttentionSpecInput>();
    TORCH_CHECK(spec_, "uniform graph requires speculative input metadata");
    if (runner.attention_backend()->creates_paged_plans())
      spec_->plan = runner.attention_backend()->create_plan(true);
    spec_->qo = at::arange(key.batch_size + 1, at::TensorOptions().dtype(at::kInt)) * key.token_width;
    spec_->req_pool_indices = batch_.req_pool_indices;
    spec_->kv_lens = batch_.seq_lens + key.token_width;
    spec_->tokens = rows;
    batch_.spec_info = spec_;
    batch_.mark_forward_metadata_ready();
  }
  AttentionBackend* attention_backend() override { return runner_.attention_backend(); }
  ForwardBatch* attention_capture_batch() override { return &batch_; }
  ForwardBatch& attention_replay_batch(ForwardBatch& live) override {
    // The runner asks for metadata before prepare_replay. Stage here so the
    // backend sees this replay's lengths/request rows, including padding.
    stage(live);
    return batch_;
  }
  at::Tensor prepare_replay(ForwardBatch&) override { return {}; }
  void restore_replay(ForwardBatch& live, const at::Tensor&) override { stage(live); }
  void prepare_capture() override {} // reserved inputs were initialized above
  void capture_barrier() override {
    if (config_.capture_group) config_.capture_group->barrier();
  }
  at::Tensor forward() override {
    output_ = runner_.forward_prepared_capture(batch_);
    return config_.embedding_size > 0 ? output_.logits_output.hidden_states
                                     : output_.logits_output.next_token_logits;
  }
  at::Tensor hidden_states() const override {
    return config_.embedding_size > 0 ? at::Tensor{} : output_.logits_output.hidden_states;
  }
 private:
  void stage(const ForwardBatch& live) {
    const auto* spec = dynamic_cast<const PagedAttentionSpecInput*>(live.spec_info.get());
    const auto rows = live.batch_size * key_.token_width;
    TORCH_CHECK(live.forward_mode == key_.forward_mode &&
        live.decode_cuda_graph_token_width == key_.token_width &&
        live.batch_size > 0 && live.batch_size <= key_.batch_size && spec &&
        live.input_ids.numel() == rows && live.positions.numel() == rows &&
        live.out_cache_loc.numel() == rows &&
        (config_.embedding_size == 0 || (live.input_embeds.defined() &&
         live.input_embeds.dim() == 2 && live.input_embeds.size(0) == rows &&
         live.input_embeds.size(1) == config_.embedding_size)) &&
        spec->req_pool_indices.numel() == live.batch_size &&
        spec->kv_lens.numel() == live.batch_size,
        "uniform speculative graph inputs do not match the captured uniform block");
    stage_graph_rows(batch_.input_ids, live.input_ids);
    stage_graph_rows(batch_.positions, live.positions);
    stage_graph_rows(batch_.out_cache_loc, live.out_cache_loc);
    if (config_.embedding_size > 0)
      stage_graph_rows(batch_.input_embeds, live.input_embeds);
    stage_graph_rows(batch_.req_pool_indices, spec->req_pool_indices);
    const auto fill = runner_.attention_backend()->get_cuda_graph_seq_len_fill_value();
    stage_graph_rows(batch_.seq_lens, live.seq_lens, fill);
    stage_graph_rows(spec_->kv_lens, spec->kv_lens, fill + key_.token_width);
    spec_->full_window_rows = spec->full_window_rows;
    // Host KV bounds (CSR backends): the captured buffers' seq_lens_cpu, padded
    // rows holding the fill value.
    if (spec->kv.defined()) {
      spec_->kv = padded_uniform_verify_host_indptr(spec->kv, key_.batch_size, fill);
      spec_->last = at::ones({key_.batch_size}, at::TensorOptions().dtype(at::kInt));
    }
    batch_.num_token_non_padded.fill_(rows);
    batch_.global_num_token_non_padded_cpu = rows;
  }
  ModelRunner& runner_;
  DecodeGraphKey key_;
  UniformSpecGraphConfig config_;
  ModelRunnerOutput output_;
  ForwardBatch batch_;
  std::shared_ptr<PagedAttentionSpecInput> spec_;
};
}  // namespace

CudaGraphInit make_uniform_spec_decode_graph_init(ModelRunner& runner,
    std::vector<std::int64_t> batch_sizes, std::int64_t width,
    UniformSpecGraphConfig config) {
  TORCH_CHECK(runner.attention_backend() && width > 0 && config.embedding_size >= 0,
      "uniform graph startup requires attention and resolved block geometry");
  CudaGraphInit init;
  init.decode.emplace();
  init.decode->forward_mode = ForwardMode::TARGET_VERIFY;
  init.decode->token_width = width;
  init.decode->batch_sizes = std::move(batch_sizes);
  init.decode->make_model = [&runner, config = std::move(config)](const DecodeGraphKey& key) {
    return std::make_unique<UniformSpecDecodeGraphInput>(runner, key, config);
  };
  return init;
}

}  // namespace qvac_grid
