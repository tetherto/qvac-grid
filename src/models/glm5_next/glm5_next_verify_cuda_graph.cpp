#include "qvac_grid/models/glm5_next/glm5_next_executable_model.h"
#include "qvac_grid/models/glm5_next/glm5_next_decoder_layer.h"
#include "qvac_grid/mem_cache/dsa_kv_pool.h"
#include "qvac_grid/model_executor/forward_context.h"
#include "qvac_grid/utils/host_tensor.h"
#include "qvac_grid/model_executor/speculative_cuda_graph_runner.h"
#include "qvac_grid/model_executor/cuda_graph_warmup.h"
#include "qvac_grid/layers/aux_hidden_states.h"
#include "qvac_grid/model_executor/cuda_graph_input_staging.h"
#include "qvac_grid/model_executor/cuda_graph_runner.h"
#include "qvac_grid/model_executor/decode_graph_schedule.h"
#include "qvac_grid/layers/attention/dsa_attention_backend.h"
#include "qvac_grid/distributed/nccl_group.h"
#include <algorithm>
#include <iostream>
#include <limits>

namespace qvac_grid {
namespace {
const Glm5NextVerifyInput& verify_input(const ForwardBatch& b, std::int64_t width) {
  const auto* spec = dynamic_cast<const Glm5NextVerifyInput*>(b.spec_info.get());
  if (!is_target_verify(b.forward_mode) || !spec || width <= 0 ||
      spec->draft_token_num != width || b.batch_size < 0 ||
      (!b.batch_size && !b.original_global_num_tokens_cpu) ||
      b.batch_size > std::numeric_limits<std::int32_t>::max() / width ||
      b.num_tokens() != b.batch_size * width ||
      b.capture_hidden_mode != CaptureHiddenMode::FULL || b.return_logprob ||
      b.input_embeds.defined() || b.replace_embeds.defined() ||
      spec->retrieve_next_token.defined() || spec->retrieve_next_sibling.defined())
    throw std::invalid_argument("GLM target verify requires fixed-width top-k-one token IDs and FULL hidden capture");
  return *spec;
}
}

// The shared owner implements streams/capture/replay. This model adapter owns
// only fixed inputs, KDA mappings and output views.
class Glm5NextVerifyInputs final : public SpeculativeGraphInput {
 public:
  Glm5NextVerifyInputs(Glm5NextExecutableModel& model, ModelRunner& runner,
      std::int64_t rows, std::int64_t width, std::int64_t requests)
      : model_(model), runner_(runner), width_(width), requests_(requests) {
    batch_.forward_mode = ForwardMode::TARGET_VERIFY;
    batch_.device = runner.device(); batch_.batch_size = rows;
    batch_.capture_hidden_mode = CaptureHiddenMode::FULL;
    batch_.can_run_decode_cuda_graph = true;
    const auto opts = at::TensorOptions().device(batch_.device);
    batch_.input_ids = at::zeros({rows*width}, opts.dtype(at::kLong));
    batch_.positions = at::zeros_like(batch_.input_ids);
    batch_.out_cache_loc = at::zeros_like(batch_.input_ids);
    batch_.req_pool_indices = at::zeros({rows}, opts.dtype(at::kLong));
    batch_.seq_lens = at::ones({rows}, opts.dtype(at::kInt));
    batch_.seq_lens_cpu.assign(rows, 1); batch_.req_pool_indices_cpu.assign(rows, 0);
    auto spec = std::make_shared<Glm5NextVerifyInput>();
    spec->draft_token_num = width; batch_.spec_info = spec;
    if (const auto& dp = runner.dp_attention_config())
      batch_.init_dp_graph_counts(*dp, width, width);
    metadata_.linear = GatedDeltaBatch::positional_target_verify(
        at::full({rows}, -1, opts.dtype(at::kInt)), width, requests, 0);
  }
  void prepare_capture() override {
    auto& backend=*runner_.attention_backend();
    ForwardContextScope scope({backend});
    backend.init_forward_metadata_out_graph(batch_,true);
  }
  at::Tensor forward() override {
    auto& backend=*runner_.attention_backend();
    ForwardContextScope scope({backend});
    backend.init_forward_metadata_in_graph(batch_);
    output_=model_.forward_target_verify_graph(batch_,metadata_);
    return output_.logits.next_token_logits;
  }
  void after_warmup() override { runner_.attention_backend()->on_after_cuda_graph_warmup(); }
  Glm5NextTargetOutput replay(ForwardBatch& live, SpeculativeCudaGraphRunner& graphs) {
    const auto& spec = verify_input(live, width_);
    const auto n = live.batch_size, rows = batch_.batch_size;
    if (n > rows || live.device != batch_.device ||
        live.req_pool_indices_cpu.size() != static_cast<std::size_t>(n) ||
        live.seq_lens_cpu.size() != static_cast<std::size_t>(n) ||
        (spec.real_batch_size >= 0 && spec.real_batch_size != n))
      throw std::invalid_argument("GLM verify graph requires an unpadded live request batch");
    for (const auto& t : {live.input_ids, live.positions, live.out_cache_loc,
                         live.req_pool_indices, live.seq_lens})
      if (!t.defined() || t.device() != batch_.device || t.dim() != 1 || !t.is_contiguous())
        throw std::invalid_argument("GLM verify graph requires contiguous device inputs");
    if (live.input_ids.scalar_type() != at::kLong || live.positions.scalar_type() != at::kLong ||
        live.out_cache_loc.scalar_type() != at::kLong || live.req_pool_indices.scalar_type() != at::kLong ||
        (live.seq_lens.scalar_type() != at::kInt && live.seq_lens.scalar_type() != at::kLong) ||
        live.positions.numel() != n*width_ ||
        live.out_cache_loc.numel() != n*width_ || live.req_pool_indices.numel() != n || live.seq_lens.numel() != n)
      throw std::invalid_argument("GLM verify graph input dtype or shape differs from its fixed buffers");
    // Validate the entire host mapping before mutating any stable input.
    std::vector<std::int32_t> slots(rows, -1), cu(rows+1, n*width_);
    cu[0] = 0;
    for (std::int64_t i = 0; i < n; ++i) {
      if (live.req_pool_indices_cpu[i] > requests_)
        throw std::invalid_argument("GLM verify graph request exceeds pool capacity");
      slots[i] = model_.graph_recurrent_slot(live.req_pool_indices_cpu[i]);
      cu[i+1] = (i+1)*width_;
    }
    graphs.activate(SpeculativeCudaGraphRunner::Phase::Verify,batch_.batch_size);
    GraphInputCopyBatch copies(&runner_.package_kernels());
    copies.add_rows(batch_.input_ids,live.input_ids);
    copies.add_rows(batch_.positions,live.positions);
    copies.add_rows(batch_.out_cache_loc,live.out_cache_loc);
    copies.add_rows(batch_.req_pool_indices,live.req_pool_indices);
    copies.add_rows(batch_.seq_lens,live.seq_lens,1);
    copies.copy();
    batch_.seq_lens_cpu.assign(rows,1); batch_.req_pool_indices_cpu.assign(rows,0);
    std::copy(live.seq_lens_cpu.begin(), live.seq_lens_cpu.end(), batch_.seq_lens_cpu.begin());
    std::copy(live.req_pool_indices_cpu.begin(), live.req_pool_indices_cpu.end(), batch_.req_pool_indices_cpu.begin());
    metadata_.linear.cache_indices.copy_(host_tensor(slots, at::kInt, batch_.device));
    metadata_.linear.query_start_loc.copy_(host_tensor(cu, at::kInt, batch_.device));
    auto& backend = *runner_.attention_backend();
    ForwardContextScope scope({backend});
    backend.init_forward_metadata_out_graph(batch_);
    graphs.replay(SpeculativeCudaGraphRunner::Phase::Verify,batch_.batch_size);
    auto result = output_;
    result.logits.next_token_logits = result.logits.next_token_logits.narrow(0,0,n*width_);
    result.logits.hidden_states = result.logits.hidden_states.narrow(0,0,n*width_);
    if (result.topk_indices.defined()) result.topk_indices = result.topk_indices.narrow(0,0,n*width_);
    return result;
  }
 private:
  Glm5NextExecutableModel& model_;
  ModelRunner& runner_;
  std::int64_t width_, requests_;
  ForwardBatch batch_;
  Glm5NextForwardMetadata metadata_;
  Glm5NextTargetOutput output_;
};

namespace {
// An external uniform verify block (DFLASH) on the runner's decode graph
// runner: the shared owner captures/replays; this adapter stages the fixed
// inputs, the DSA host rows and GLM's model-owned KDA working slots, as
// Glm5NextDecodeGraph does for decode.
class Glm5NextUniformVerifyGraph final : public CudaGraphModel {
 public:
  Glm5NextUniformVerifyGraph(Glm5NextExecutableModel& model, ModelRunner& runner,
      std::int64_t rows, std::int64_t width, std::int64_t requests)
      : model_(model), runner_(runner), width_(width) {
    batch_.forward_mode = ForwardMode::TARGET_VERIFY;
    batch_.device = runner.device(); batch_.batch_size = rows;
    batch_.decode_cuda_graph_token_width = width;
    batch_.capture_hidden_mode = CaptureHiddenMode::FULL;
    batch_.can_run_decode_cuda_graph = true;
    const auto opts = at::TensorOptions().device(batch_.device);
    batch_.input_ids = at::zeros({rows * width}, opts.dtype(at::kLong));
    batch_.positions = at::zeros_like(batch_.input_ids);
    batch_.out_cache_loc = at::zeros_like(batch_.input_ids);
    batch_.req_pool_indices = at::zeros({rows}, opts.dtype(at::kLong));
    batch_.seq_lens = at::ones({rows}, opts.dtype(at::kInt));
    batch_.seq_lens_cpu.assign(rows, 1); batch_.req_pool_indices_cpu.assign(rows, 0);
    // nsa_backend reads only the uniform draft_token_num of a verify input.
    auto spec = std::make_shared<DsaSpecInput>();
    spec->draft_token_num = width; batch_.spec_info = spec;
    metadata_.linear = GatedDeltaBatch::positional_target_verify(
        at::full({rows}, -1, opts.dtype(at::kInt)), width, requests, 0);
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
    // Warmup and capture read only padding rows (no request's recurrence).
    batch_.input_ids.zero_(); batch_.positions.zero_(); batch_.out_cache_loc.zero_();
    batch_.req_pool_indices.zero_(); batch_.seq_lens.fill_(1);
    batch_.seq_lens_cpu.assign(batch_.batch_size, 1);
    batch_.req_pool_indices_cpu.assign(batch_.batch_size, 0);
    metadata_.linear.cache_indices.fill_(-1);
    metadata_.linear.query_start_loc.zero_();
    attention_backend()->init_forward_metadata_out_graph(batch_, true);
  }
  at::Tensor forward() override {
    output_ = model_.forward_uniform_verify_graph(batch_, metadata_);
    return output_.next_token_logits;
  }
  at::Tensor hidden_states() const override { return output_.hidden_states; }
  void capture_barrier() override { if (auto group = runner_.group()) group->barrier(); }
  void with_capture_context(const std::function<void()>& capture) override {
    // graph_capture(): TP, then the attention-TP subgroup under attention DP
    // (the same group, captured once, without it).
    auto collectives = runner_.graph_capture();
    capture();
    collectives.finish();
  }
 private:
  void stage_attention(const ForwardBatch& live) {
    const auto n = live.batch_size;
    if (!is_target_verify(live.forward_mode) || !live.spec_info ||
        live.spec_info->uniform_verify_tokens() != width_ || n < 0 || n > batch_.batch_size ||
        (n == 0 && !live.original_global_num_tokens_cpu) ||
        live.num_tokens() != n * width_ ||
        live.seq_lens_cpu.size() != static_cast<std::size_t>(n) ||
        live.req_pool_indices_cpu.size() != static_cast<std::size_t>(n))
      throw std::invalid_argument("GLM uniform verify graph has inconsistent live rows");
    batch_.seq_lens_cpu.assign(batch_.batch_size, 1);
    batch_.req_pool_indices_cpu.assign(batch_.batch_size, 0);
    std::copy(live.seq_lens_cpu.begin(), live.seq_lens_cpu.end(), batch_.seq_lens_cpu.begin());
    std::copy(live.req_pool_indices_cpu.begin(), live.req_pool_indices_cpu.end(),
              batch_.req_pool_indices_cpu.begin());
    stage_graph_rows(batch_.seq_lens, live.seq_lens.narrow(0, 0, n), 1);
    stage_graph_rows(batch_.req_pool_indices, live.req_pool_indices.narrow(0, 0, n));
  }
  void stage_inputs(const ForwardBatch& live) {
    if (live.input_embeds.defined() || live.replace_embeds.defined())
      throw std::invalid_argument("GLM uniform verify graphs require token IDs");
    const auto n = live.batch_size, rows = batch_.batch_size;
    stage_graph_rows(batch_.input_ids, live.input_ids.narrow(0, 0, n * width_));
    stage_graph_rows(batch_.positions, live.positions.narrow(0, 0, n * width_));
    stage_graph_rows(batch_.out_cache_loc, live.out_cache_loc.narrow(0, 0, n * width_));
    // Padded rows start and end at the real tokens' end (zero-length).
    std::vector<std::int32_t> slots(rows, -1), cu(rows + 1, static_cast<std::int32_t>(n * width_));
    cu[0] = 0;
    for (std::int64_t i = 0; i < n; ++i) {
      slots[i] = static_cast<std::int32_t>(model_.graph_recurrent_slot(live.req_pool_indices_cpu[i]));
      cu[i + 1] = static_cast<std::int32_t>((i + 1) * width_);
    }
    copy_host_values(metadata_.linear.cache_indices, slots, at::kInt);
    copy_host_values(metadata_.linear.query_start_loc, cu, at::kInt);
    model_.publish_verify_state_slots(metadata_.linear.cache_indices.narrow(0, 0, n),
                                      live.mamba_track_indices);
  }
  Glm5NextExecutableModel& model_;
  ModelRunner& runner_;
  std::int64_t width_;
  ForwardBatch batch_;
  Glm5NextForwardMetadata metadata_;
  LogitsProcessorOutput output_;
};
}  // namespace

CudaGraphInit::Decode Glm5NextExecutableModel::uniform_verify_graph_init(ModelRunner& runner,
    std::vector<std::int64_t> buckets, std::int64_t width, std::int64_t requests) {
  if (buckets.empty() || width <= 0 || width != verify_width_ || requests <= 0 ||
      !runner.attention_backend() || runner.decode_graph_runner() ||
      !std::is_sorted(buckets.begin(), buckets.end()) ||
      buckets.back() > std::numeric_limits<std::int32_t>::max() / width)
    throw std::invalid_argument("GLM uniform verify graphs require sorted buckets, the reserved width and a backend");
  CudaGraphInit::Decode init;
  init.forward_mode = ForwardMode::TARGET_VERIFY;
  init.token_width = width;
  init.supports_idle_verify = true;
  init.batch_sizes = std::move(buckets);
  // The attention backend's init_cuda_graph_state(max_bs, max_bs * width)
  // runs before the first capture. Under attention DP an eager verify pads
  // every shard to the aligned live request capacity, which can exceed the
  // largest bucket (as capture_glm5_next_verify sizes).
  const auto& dp = runner.dp_attention_config();
  const auto max_bs = dp ? std::max(aligned_cuda_graph_request_capacity(requests,
      dp->topology.attn_tp_size()), init.batch_sizes.back()) : init.batch_sizes.back();
  if (max_bs > std::numeric_limits<std::int32_t>::max() / width)
    throw std::invalid_argument("GLM uniform verify graph state exceeds int32 token capacity");
  init.capture_scope = [&runner, max_bs, width](
      const std::function<void()>& capture) {
    runner.attention_backend()->init_cuda_graph_state(max_bs, max_bs * width);
    capture();
  };
  init.make_model = [this, &runner, width, requests](const DecodeGraphKey& key)
      -> std::unique_ptr<CudaGraphModel> {
    return std::make_unique<Glm5NextUniformVerifyGraph>(*this, runner, key.batch_size, width, requests);
  };
  init.on_captured = [width](std::int64_t batch_size) {
    std::cerr << "GLM uniform verify graph: batch=" << batch_size << " width=" << width << '\n';
  };
  return init;
}
LogitsProcessorOutput Glm5NextExecutableModel::forward_uniform_verify_graph(ForwardBatch& batch,
    const Glm5NextForwardMetadata& metadata) {
  if (!loaded_ || !verify_width_ || !bindings_.prepare_graph_attention)
    throw std::logic_error("GLM uniform verify graph before target setup");
  bindings_.prepare_graph_attention(batch, metadata);
  // FULL capture returns the DFLASH auxiliary states with the logits.
  AuxHiddenStateList aux;
  auto* captured = dflash_capture_ && batch.capture_hidden_mode != CaptureHiddenMode::NULL_MODE
      ? &aux : nullptr;
  auto hidden = forward_layers(bindings_.embed(batch), batch, captured);
  return bindings_.logits(hidden, batch, captured ? AuxHiddenStates{aux.values} : AuxHiddenStates{});
}

void Glm5NextExecutableModel::reserve_verify(std::int64_t width) {
  if (!loaded_ || width <= 0 || pools_.dsa->descriptor().tail_extra_slots != width ||
      !bindings_.prepare_graph_attention || !bindings_.topk_indices ||
      (verify_width_ && verify_width_ != width))
    throw std::invalid_argument("GLM target verify requires loaded bindings and matching speculative tail capacity");
  if (verify_width_) return;
  // Reserve max_running_requests plus a discard row for graph padding,
  // independently of working and prefix-cache recurrent slots.
  pools_.kda->reserve_speculative(pools_.requests->size()+1, width, 1,
      !pools_.kda->kda_spec_ring().defined());
  verify_width_ = width;
}
Glm5NextTargetOutput Glm5NextExecutableModel::forward_target_verify(ForwardBatch& batch) {
  verify_input(batch, verify_width_);
  get_attn_backend().init_forward_metadata(batch);
  bindings_.prepare_attention(batch, recurrent_slots_);
  auto hidden = bindings_.embed(batch);
  for (auto& layer : bindings_.layers) hidden = layer->forward(hidden,batch);
  return {bindings_.logits(hidden,batch,{}), bindings_.topk_indices()};
}
Glm5NextTargetOutput Glm5NextExecutableModel::forward_target_verify_graph(
    ForwardBatch& batch, const Glm5NextForwardMetadata& metadata) {
  if (!loaded_ || !verify_width_) throw std::logic_error("GLM verify graph before target setup");
  verify_input(batch, verify_width_);
  bindings_.prepare_graph_attention(batch, metadata);
  auto hidden = bindings_.embed(batch);
  for (auto& layer : bindings_.layers) hidden = layer->forward(hidden,batch);
  return {bindings_.logits(hidden,batch,{}), bindings_.topk_indices()};
}
void capture_glm5_next_verify(ModelRunner& runner,
    const std::vector<std::int64_t>& buckets, std::int64_t width, std::int64_t requests) {
  auto& model=dynamic_cast<Glm5NextExecutableModel&>(runner.model());
  // Eager verify also uses full-context DSA metadata for device-resident
  // lengths. An explicit capture list can end below the live request limit.
  const auto& dp = runner.dp_attention_config();
  const auto live_capacity = aligned_cuda_graph_request_capacity(
      requests, dp ? dp->topology.attn_tp_size() : 1);
  if (!runner.attention_backend() || runner.decode_graph_runner() ||
      runner.speculative_graph_runner() || buckets.empty() || buckets.front() <= 0 ||
      !std::is_sorted(buckets.begin(),buckets.end()) ||
      std::adjacent_find(buckets.begin(),buckets.end()) != buckets.end() ||
      width <= 0 || std::max(live_capacity, buckets.back()) > std::numeric_limits<std::int32_t>::max()/width)
    throw std::invalid_argument("GLM target verify capture requires sorted unique buckets and its own backend graph state");
  model.reserve_verify(width);
  const auto metadata_capacity = std::max(live_capacity, buckets.back());
  runner.attention_backend()->init_cuda_graph_state(metadata_capacity, metadata_capacity * width);
  auto shared=std::make_unique<SpeculativeCudaGraphRunner>(runner.device().index());
  for(auto i=buckets.rbegin();i!=buckets.rend();++i)
    shared->capture(SpeculativeCudaGraphRunner::Phase::Verify,*i,runner.devices(),runner.group(),
        std::make_unique<Glm5NextVerifyInputs>(model,runner,*i,width,requests), runner.attention_tp_group());
  runner.set_speculative_graph_runner(std::move(shared));
}
Glm5NextTargetOutput replay_glm5_next_verify(ModelRunner& runner,ForwardBatch& batch) {
  auto* shared=runner.speculative_graph_runner();
  if(!shared)throw std::logic_error("target verify has no shared graph runner");
  const auto phase=SpeculativeCudaGraphRunner::Phase::Verify;
  auto bucket=shared->bucket(phase,runner.dp_attention_enabled() ? batch.max_dp_batch_size() : batch.batch_size);
  return dynamic_cast<Glm5NextVerifyInputs&>(shared->input(phase,bucket)).replay(batch,*shared);
}
}  // namespace qvac_grid
