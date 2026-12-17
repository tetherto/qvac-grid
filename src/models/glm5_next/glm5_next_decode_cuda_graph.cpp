#include "qvac_grid/models/glm5_next/glm5_next_executable_model.h"
#include "qvac_grid/models/glm5_next/glm5_next_decoder_layer.h"
#include "qvac_grid/model_executor/cuda_graph_input_staging.h"
#include "qvac_grid/model_executor/cuda_graph_runner.h"
#include "qvac_grid/utils/host_tensor.h"
#include "qvac_grid/distributed/nccl_group.h"
#include <algorithm>
#include <ATen/cuda/CUDAGraph.h>
#include <iostream>

namespace qvac_grid {
namespace {
// Only input staging and model metadata live here. ModelRunner's decode graph
// runner owns graph allocation, streams, warmup, capture, replay and
// invalidation; the DSA attention backend owns DSA graph plans.
class Glm5NextDecodeGraph final : public CudaGraphModel {
 public:
  Glm5NextDecodeGraph(Glm5NextExecutableModel& model, ModelRunner& runner, std::int64_t rows)
      : model_(model), runner_(runner) {
    batch_.device = runner.device();
    batch_.forward_mode = ForwardMode::DECODE;
    batch_.batch_size = rows;
    batch_.can_run_decode_cuda_graph = true;
    const auto opts = at::TensorOptions().device(batch_.device);
    batch_.input_ids = at::zeros({rows}, opts.dtype(at::kLong));
    batch_.positions = at::zeros({rows}, opts.dtype(at::kLong));
    batch_.out_cache_loc = at::zeros({rows}, opts.dtype(at::kLong));
    batch_.req_pool_indices = at::zeros({rows}, opts.dtype(at::kLong));
    batch_.seq_lens = at::ones({rows}, opts.dtype(at::kInt));
    batch_.seq_lens_cpu.assign(rows, 1);
    batch_.req_pool_indices_cpu.assign(rows, 0);
    metadata_.linear = GatedDeltaBatch::decode_step(at::full({rows}, -1, opts.dtype(at::kInt)));
    metadata_.linear.query_start_loc = at::arange(rows + 1, opts.dtype(at::kInt));
    batch_.mamba_track_mask = at::zeros({rows}, opts.dtype(at::kBool));
    batch_.mamba_track_indices = at::zeros({rows}, opts.dtype(at::kLong));
  }
  AttentionBackend* attention_backend() override { return runner_.attention_backend(); }
  ForwardBatch* attention_capture_batch() override { return &batch_; }
  ForwardBatch& attention_replay_batch(ForwardBatch& live) override {
    stage_attention(live); return batch_;
  }
  at::Tensor prepare_replay(ForwardBatch& live) override { stage_inputs(live); return {}; }
  void restore_replay(ForwardBatch& live, const at::Tensor&) override {
    stage_attention(live); stage_inputs(live);
  }
  void prepare_capture() override {
    batch_.input_ids.zero_(); batch_.positions.zero_(); batch_.out_cache_loc.zero_();
    batch_.req_pool_indices.zero_(); batch_.seq_lens.fill_(1);
    batch_.seq_lens_cpu.assign(batch_.batch_size, 1);
    batch_.req_pool_indices_cpu.assign(batch_.batch_size, 0);
    metadata_.linear.cache_indices.fill_(-1);
    batch_.mamba_track_mask.zero_();
    batch_.mamba_track_indices.zero_();
    // On-demand recapture may follow live staging. Warmup must still read
    // only padding, never advance a request's convolution or recurrence.
    attention_backend()->init_forward_metadata_out_graph(batch_, true);
  }
  at::Tensor forward() override { return model_.forward_decode_graph(batch_, metadata_); }
  void capture_barrier() override { if (auto group = runner_.group()) group->barrier(); }
  void with_capture_context(const std::function<void()>& capture) override {
    auto collectives = runner_.graph_capture();
    capture();
    collectives.finish();
  }
 private:
  void stage_attention(const ForwardBatch& live) {
    const auto n = live.batch_size;
    if (n < 0 || (n == 0 && !runner_.dp_attention_enabled()) || n > batch_.batch_size || live.seq_lens_cpu.size() != static_cast<std::size_t>(n) ||
        live.req_pool_indices_cpu.size() != static_cast<std::size_t>(n))
      throw std::invalid_argument("GLM decode graph has inconsistent live rows");
    batch_.seq_lens_cpu.assign(batch_.batch_size, 1);
    batch_.req_pool_indices_cpu.assign(batch_.batch_size, 0);
    std::copy(live.seq_lens_cpu.begin(), live.seq_lens_cpu.end(), batch_.seq_lens_cpu.begin());
    std::copy(live.req_pool_indices_cpu.begin(), live.req_pool_indices_cpu.end(), batch_.req_pool_indices_cpu.begin());
    stage_graph_rows(batch_.seq_lens, live.seq_lens.narrow(0, 0, n), 1);
    stage_graph_rows(batch_.req_pool_indices, live.req_pool_indices.narrow(0, 0, n));
  }
  void stage_inputs(const ForwardBatch& live) {
    if (live.input_embeds.defined() || live.replace_embeds.defined())
      throw std::invalid_argument("GLM decode graphs require token IDs");
    const auto n = live.batch_size;
    stage_graph_rows(batch_.input_ids, live.input_ids.narrow(0, 0, n));
    stage_graph_rows(batch_.positions, live.positions.narrow(0, 0, n));
    stage_graph_rows(batch_.out_cache_loc, live.out_cache_loc.narrow(0, 0, n));
    std::vector<std::int32_t> slots(batch_.batch_size, -1);
    std::vector<bool> mask(batch_.batch_size, false);
    std::vector<std::int64_t> dst(batch_.batch_size, 0);
    if (live.mamba_track_mask_cpu && live.mamba_track_mask_cpu->size() != static_cast<std::size_t>(n))
      throw std::invalid_argument("GLM decode graph track mask has inconsistent rows");
    if (live.mamba_track_indices_cpu && live.mamba_track_indices_cpu->size() != static_cast<std::size_t>(n))
      throw std::invalid_argument("GLM decode graph track destinations have inconsistent rows");
    for (std::int64_t i = 0; i < n; ++i) {
      slots[i] = model_.graph_recurrent_slot(live.req_pool_indices_cpu[i]);
      if (live.mamba_track_mask_cpu && (*live.mamba_track_mask_cpu)[i]) {
        if (!live.mamba_track_indices_cpu || (*live.mamba_track_indices_cpu)[i] <= 0 ||
            (*live.mamba_track_indices_cpu)[i] > model_.recurrent_state_capacity())
          throw std::invalid_argument("GLM decode graph tracked row has no destination");
        dst[i] = (*live.mamba_track_indices_cpu)[i];
        mask[i] = true;
      }
    }
    copy_host_values(metadata_.linear.cache_indices, slots, at::kInt);
    copy_host_values(batch_.mamba_track_mask, mask, at::kBool);
    copy_host_values(batch_.mamba_track_indices, dst, at::kLong);
  }
  Glm5NextExecutableModel& model_;
  ModelRunner& runner_;
  ForwardBatch batch_;
  Glm5NextForwardMetadata metadata_;
};
}  // namespace
std::int64_t Glm5NextExecutableModel::graph_recurrent_slot(std::int64_t row) const {
  if (row <= 0 || static_cast<std::size_t>(row) >= recurrent_slots_.size() || recurrent_slots_[row] <= 0)
    throw std::invalid_argument("GLM decode graph request has no recurrent slot");
  return recurrent_slots_[row];
}
std::int64_t Glm5NextExecutableModel::recurrent_state_capacity() const { return pools_.kda->capacity(); }
at::Tensor Glm5NextExecutableModel::forward_decode_graph(ForwardBatch& batch,
    const Glm5NextForwardMetadata& metadata) {
  if (!loaded_ || !bindings_.prepare_graph_attention)
    throw std::logic_error("GLM decode graph requires loaded model bindings");
  bindings_.prepare_graph_attention(batch, metadata);
  auto hidden = bindings_.embed(batch);
  for (auto& layer : bindings_.layers) hidden = layer->forward(hidden,batch);
  return bindings_.logits(hidden, batch, {}).next_token_logits;
}
CudaGraphInit::Decode Glm5NextExecutableModel::decode_graph_init(ModelRunner& runner,
    const std::vector<std::int64_t>& buckets) {
  if (buckets.empty() || !runner.attention_backend() || runner.decode_graph_runner())
    throw std::invalid_argument("GLM decode graph setup requires buckets, a backend and no existing graphs");
  CudaGraphInit::Decode init;
  init.batch_sizes = buckets;
  // The backend's static decode metadata, sized before the first capture.
  init.capture_scope = [&runner, max_bs = buckets.back()](const std::function<void()>& capture) {
    runner.attention_backend()->init_cuda_graph_state(max_bs, max_bs);
    capture();
  };
  init.make_model = [this, &runner](const DecodeGraphKey& key) -> std::unique_ptr<CudaGraphModel> {
    return std::make_unique<Glm5NextDecodeGraph>(*this, runner, key.batch_size);
  };
  init.on_captured = [](std::int64_t batch_size) {
    std::cerr << "GLM decode graph: batch=" << batch_size << '\n';
  };
  return init;
}
}  // namespace qvac_grid
