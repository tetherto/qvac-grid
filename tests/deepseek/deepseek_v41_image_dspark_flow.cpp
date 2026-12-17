#include "qvac_grid/layers/engram_history.h"
#include "qvac_grid/multimodal/multimodal_embedding.h"
#include "qvac_grid/models/deepseek_v41/deepseek_v41_multimodal.h"
#include "qvac_grid/models/deepseek_v41/deepseek_v41_serving_model_adapter.h"
#include <iostream>
#include <numeric>

using namespace qvac_grid;
namespace {
void check(bool value,const char* message) {if(!value)throw std::runtime_error(message);}
ForwardBatch chunk(const ReqPtr& request,std::int32_t begin,std::int32_t count) {
  ScheduleBatch batch;batch.forward_mode=ForwardMode::EXTEND;batch.reqs={request};
  const auto& ids=request->origin_input_ids;
  batch.input_ids.assign(ids.begin()+begin,ids.begin()+begin+count);
  batch.req_pool_indices={1};batch.seq_lens={begin+count};
  batch.out_cache_loc.resize(count);std::iota(batch.out_cache_loc.begin(),batch.out_cache_loc.end(),begin+256);
  batch.extend_seq_lens=std::vector<std::int32_t>{count};
  batch.extend_prefix_lens=std::vector<std::int32_t>{begin};batch.extend_num_tokens=count;
  batch.engram_history=std::make_shared<at::Tensor>(
      at::tensor(engram_history_row_wide(ids,begin,3),at::kLong).view({1,3}));
  return ForwardBatch::init_new(batch,at::Device(at::kCPU));
}
void run() {
  qvac_grid::detail::DeepseekV41ServingModelAdapter adapter;
  check(adapter.image_speculative_mode("DSPARK")==ImageSpeculativeMode::PrefillOnly &&
        adapter.image_speculative_mode("EAGLE")==ImageSpeculativeMode::Unsupported &&
        adapter.image_speculative_mode("NEXTN")==ImageSpeculativeMode::Unsupported,
        "V41 enabled a speculative algorithm beyond DSPARK");
  auto mm=std::make_shared<MultimodalProcessorOutput>();mm->input_ids={7,2,2,2,9};mm->im_token_id=2;
  MultimodalDataItem image;image.set_hash((1ULL<<52)+31);image.offsets={{1,3}};
  image.feature={"float32",{3,2},std::vector<std::byte>(24)};mm->mm_items={image};
  mm->padded_input_ids=pad_mm_tokens(mm->input_ids,mm->mm_items);mm->validate();
  auto request=std::make_shared<Req>("image-dspark",mm->padded_input_ids,32);request->mm_inputs=mm;
  const auto original=request->origin_input_ids;int encoded=0;
  MultimodalEmbedding merge(1024);
  MultimodalEmbeddingHooks hooks{100,
      [](const at::Tensor& ids){return ids.to(at::kFloat).unsqueeze(1).expand({-1,2}).clone();},
      [&](std::span<const MultimodalDataItem* const> items){
        encoded+=items.size();return std::vector<at::Tensor>{at::arange(6,at::kFloat).view({3,2})+100};}};
  auto first=chunk(request,0,3);merge.prepare(first,hooks);
  check(at::equal(first.input_embeds,at::tensor({7.f,7.f,100.f,101.f,102.f,103.f}).view({3,2})),
        "first image chunk did not use shared merge");
  auto last=chunk(request,3,2);merge.prepare(last,hooks);
  check(at::equal(last.input_embeds,at::tensor({104.f,105.f,9.f,9.f}).view({2,2})) && encoded==1,
        "cached final chunk encoded again or lost image rows");
  auto predecessors=deepseek_v41_language_ids(last.engram_history,2);
  check(last.engram_history.scalar_type()==at::kLong && last.engram_history[0][2].item<std::int64_t>()==original[2] &&
        at::equal(predecessors,at::tensor({7L,2L,2L}).view({1,3})),
        "chunk predecessor history narrowed image cache sentinels");
  auto retry=chunk(request,1,3);merge.prepare(retry,hooks);
  check(encoded==1 && at::equal(retry.input_embeds,at::arange(6,at::kFloat).view({3,2})+100),
        "retraction lost the resident image span");
  // Target verify and all three draft stages use generated/noise vocabulary
  // IDs. Their auxiliary target features are already in the draft KV pool.
  auto verify=at::tensor({11L,12L,13L,14L,15L,16L});
  for(auto mode:{ForwardMode::DECODE,ForwardMode::TARGET_VERIFY,ForwardMode::IDLE}) {
    check(bypass_deepseek_v41_image_prefill(mode),"decode/verify reran image encoder");
    auto ids=deepseek_v41_model_input_ids(verify,2,mode);
    check(ids.is_same(verify) && at::equal(ids,verify),"speculative vocabulary IDs remapped");
  }
  check(!bypass_deepseek_v41_image_prefill(ForwardMode::EXTEND) && encoded==1 &&
        request->origin_input_ids==original && mm->padded_input_ids==original,
        "image prefill changed the scheduler/radix identity");
  std::cout<<"V41 image chunks/cache/retraction/wide history to vocabulary-only DSpark phases: PASS\n";
}
}
int main(){try{run();return 0;}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
