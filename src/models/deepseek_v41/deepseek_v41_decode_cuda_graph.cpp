#include "qvac_grid/models/deepseek_v41/deepseek_v41_executable_model.h"
#include "qvac_grid/model_executor/cuda_graph_input_staging.h"
#include "qvac_grid/model_executor/cuda_graph_runner.h"
#include "qvac_grid/model_executor/model_runner.h"
#include "qvac_grid/distributed/nccl_group.h"
#include <ATen/cuda/CUDAGraph.h>
#include <algorithm>
#include <iostream>

namespace qvac_grid {
namespace {
// ModelRunner's decode graph runner owns graph streams, warmup, capture,
// replay and allocation. This adapter retains only padded inputs and
// model-owned V4.1 attention metadata.
class DeepseekV41DecodeGraph final : public CudaGraphModel {
 public:
  DeepseekV41DecodeGraph(DeepseekV41ExecutableModel& model,ModelRunner& runner,
      std::int64_t rows):model_(model),runner_(runner) {
    batch_.device=runner.device();batch_.forward_mode=ForwardMode::DECODE;
    batch_.batch_size=rows;batch_.can_run_decode_cuda_graph=true;
    const auto opts=at::TensorOptions().device(batch_.device).dtype(at::kLong);
    batch_.input_ids=at::zeros({rows},opts);
    batch_.positions=at::zeros({rows},opts);
    batch_.out_cache_loc=at::zeros({rows},opts);
    batch_.req_pool_indices=at::zeros({rows},opts);
    batch_.seq_lens=at::ones({rows},opts.dtype(at::kInt));
    batch_.seq_lens_cpu.assign(rows,1);batch_.req_pool_indices_cpu.assign(rows,0);
    metadata_=std::make_shared<DSV4LowRatioMetadata>(model_.prepare_decode_graph_metadata(batch_));
    metadata_->graph_owned=true;
  }
  void prepare_capture() override {
    batch_.input_ids.zero_();batch_.positions.zero_();batch_.out_cache_loc.zero_();
    batch_.req_pool_indices.zero_();batch_.seq_lens.fill_(1);
    batch_.seq_lens_cpu.assign(batch_.batch_size,1);
    batch_.req_pool_indices_cpu.assign(batch_.batch_size,0);
  }
  // DP decode graph: the bucket sets equal per-rank counts on this static
  // batch, whose DP facts drive the layer transports and the logits.
  ForwardBatch* attention_capture_batch() override { return &batch_; }
  at::Tensor prepare_replay(ForwardBatch& live) override { stage(live);return {}; }
  void restore_replay(ForwardBatch& live,const at::Tensor&) override { stage(live); }
  at::Tensor forward() override {
    return model_.forward_prepared(batch_,metadata_).logits_output.next_token_logits;
  }
  void after_warmup() override {
    // FlashMLA must record schedule construction against the live device
    // lengths during capture, rather than retain the padding warmup's plan.
    runner_.attention_backend()->on_after_cuda_graph_warmup();
  }
  void capture_barrier() override { runner_.group()->barrier(); }
  void with_capture_context(const std::function<void()>& capture) override {
    auto collectives=runner_.graph_capture();capture();collectives.finish();
  }
 private:
  void stage(const ForwardBatch& live) {
    const auto n=live.batch_size;
    // An idle attention-DP shard replays its peers' bucket on padding rows.
    if(n==0 && is_idle(live.forward_mode) && batch_.global_num_tokens_cpu) { prepare_capture();return; }
    if(n<=0 || n>batch_.batch_size || live.forward_mode!=ForwardMode::DECODE ||
       live.input_ids.numel()!=n || live.positions.numel()!=n ||
       live.out_cache_loc.numel()!=n || live.req_pool_indices.numel()!=n ||
       live.seq_lens_cpu.size()!=static_cast<std::size_t>(n) ||
       live.req_pool_indices_cpu.size()!=static_cast<std::size_t>(n) ||
       live.input_embeds.defined() || live.replace_embeds.defined())
      throw std::invalid_argument("V4.1 decode graph requires consistent token-ID rows");
    stage_graph_rows(batch_.input_ids,live.input_ids);
    stage_graph_rows(batch_.positions,live.positions);
    stage_graph_rows(batch_.out_cache_loc,live.out_cache_loc);
    stage_graph_rows(batch_.req_pool_indices,live.req_pool_indices);
    stage_graph_rows(batch_.seq_lens,live.seq_lens.narrow(0,0,n),1);
    batch_.seq_lens_cpu.assign(batch_.batch_size,1);
    batch_.req_pool_indices_cpu.assign(batch_.batch_size,0);
    std::copy(live.seq_lens_cpu.begin(),live.seq_lens_cpu.end(),batch_.seq_lens_cpu.begin());
    std::copy(live.req_pool_indices_cpu.begin(),live.req_pool_indices_cpu.end(),batch_.req_pool_indices_cpu.begin());
  }
  DeepseekV41ExecutableModel& model_;
  ModelRunner& runner_;
  ForwardBatch batch_;
  std::shared_ptr<DSV4LowRatioMetadata> metadata_;
};
}  // namespace
CudaGraphInit::Decode DeepseekV41ExecutableModel::decode_graph_init(ModelRunner& runner,
    const std::vector<std::int64_t>& buckets) {
  if(buckets.empty() || runner.decode_graph_runner())
    throw std::invalid_argument("V4.1 decode capture requires buckets and no existing graphs");
  CudaGraphInit::Decode init;
  init.batch_sizes=buckets;
  init.make_model=[this,&runner](const DecodeGraphKey& key)->std::unique_ptr<CudaGraphModel> {
    return std::make_unique<DeepseekV41DecodeGraph>(*this,runner,key.batch_size);
  };
  init.on_captured=[](std::int64_t batch_size) {
    std::cerr<<"V4.1 decode graph: batch="<<batch_size<<'\n';
  };
  return init;
}
}  // namespace qvac_grid
