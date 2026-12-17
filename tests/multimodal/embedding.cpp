#include "qvac_grid/multimodal/multimodal_embedding.h"
#include "qvac_grid/multimodal/multimodal_processor_factory.h"
#include "qvac_grid/entrypoints/server_args.h"
#include <iostream>

using namespace qvac_grid;
namespace {
void check(bool condition,const char* message) { if (!condition) throw std::runtime_error(message); }
template<class F> void rejects(F f) {
  bool threw=false;try { f(); } catch (const std::invalid_argument&) { threw=true; }
  check(threw,"invalid multimodal input accepted");
}
std::shared_ptr<MultimodalProcessorOutput> media(std::uint64_t hash=7) {
  auto mm=std::make_shared<MultimodalProcessorOutput>();
  mm->input_ids={1,99,99,99,5};
  MultimodalDataItem item;item.set_hash(hash);item.offsets={{1,3}};
  item.feature={"float32",{3,2},std::vector<std::byte>(24)};
  mm->mm_items={item};mm->padded_input_ids=pad_mm_tokens(mm->input_ids,mm->mm_items);
  mm->mrope_positions={0,1,1,1,3,0,1,2,1,3,0,1,1,2,3};mm->mrope_position_delta=-1;
  mm->validate();return mm;
}
ForwardBatch batch(std::shared_ptr<const MultimodalProcessorOutput> mm,int begin,int count) {
  ForwardBatch b;b.forward_mode=ForwardMode::EXTEND;b.device=at::Device(at::kCPU);b.batch_size=1;
  b.mm_inputs={mm};b.extend_prefix_lens_cpu=std::vector<std::int32_t>{begin};
  b.extend_seq_lens_cpu=std::vector<std::int32_t>{count};
  std::vector<std::int64_t> ids;
  for (int i=begin;i<begin+count;++i) ids.push_back(i<5?mm->padded_input_ids[i]:8);
  b.input_ids=at::tensor(ids,at::kLong);return b;
}
void run() {
  ServerArgs args;MultimodalProcessorFactoryConfig config;
  args.base_gpu_id=3;
  check(resolve_fast_image_processing_device(args,config)==at::Device(at::kCUDA,3),"factory ignored resolved base GPU");
  check(resolve_multimodal_processor_options(args,config).processor_workers==1,"default fast CUDA workers");
  config.processing_device=at::Device(at::kCPU);
  check(resolve_multimodal_processor_options(args,config).processor_workers==2,"CPU automatic workers");
  check(resolve_multimodal_processor_options(args,config).io_workers==4,"base IO automatic workers");
  config.processing_device=at::Device(at::kCUDA,3);
  auto options=resolve_multimodal_processor_options(args,config);
  check(options.processor_workers==1,"CUDA automatic workers");
  args.mm_processor_worker_num=5;args.mm_io_worker_num=7;
  options=resolve_multimodal_processor_options(args,config);
  check(options.processor_workers==5 && options.io_workers==7,"explicit workers overridden");
  args.mm_feature_transport="cuda_ipc";rejects([&] { resolve_multimodal_processor_options(args,config); });
  args.mm_feature_transport="cpu";config.processing_device=at::Device(at::kCUDA);
  rejects([&] { resolve_multimodal_processor_options(args,config); });
  auto mm=media();
  check(multimodal_mrope_slice(mm.get(),2,5)==std::vector<std::int64_t>({1,1,3,4,5,2,1,3,4,5,1,2,3,4,5}),"M-RoPE chunk/retraction continuation");
  check(multimodal_mrope_slice(nullptr,2,2)==std::vector<std::int64_t>({2,3,2,3,2,3}),"text scalar axes");
  rejects([&] {multimodal_mrope_slice(mm.get(),-1,2);});
  int encodes=0,items_encoded=0;
  MultimodalEmbeddingHooks hooks{100,
    [](const at::Tensor& ids) {return ids.to(at::kFloat).unsqueeze(1).expand({-1,2}).clone();},
    [&](std::span<const MultimodalDataItem* const> items) {
      ++encodes;items_encoded+=items.size();std::vector<at::Tensor> result;
      for (const auto* item:items) result.push_back(at::arange(6,at::kFloat).reshape({3,2})+item->hash*10);
      return result;
    }};
  MultimodalEmbedding merge(24);
  auto first=batch(mm,0,3);merge.prepare(first,hooks);
  check(at::equal(first.input_embeds,at::tensor({1.f,1.f,70.f,71.f,72.f,73.f}).view({3,2})),"first chunk placement");
  auto second=batch(mm,3,2);merge.prepare(second,hooks);
  check(at::equal(second.input_embeds,at::tensor({74.f,75.f,5.f,5.f}).view({2,2})),"last chunk placement");
  check(encodes==1 && merge.hits()==1 && merge.cache_bytes()==24,"chunk cache reuse/budget");
  auto duplicate=batch(mm,0,5);duplicate.mm_inputs={mm,mm,nullptr};duplicate.batch_size=3;
  duplicate.extend_prefix_lens_cpu=std::vector<std::int32_t>{0,0,0};
  duplicate.extend_seq_lens_cpu=std::vector<std::int32_t>{5,5,1};
  duplicate.input_ids=at::cat({duplicate.input_ids,duplicate.input_ids,at::tensor({9L})});
  merge.clear();merge.prepare(duplicate,hooks);
  check(encodes==2 && items_encoded==2,"duplicate image encoded twice in mixed batch");
  check(at::equal(duplicate.input_embeds.narrow(0,0,5),duplicate.input_embeds.narrow(0,5,5)),"duplicate order changed");
  check(duplicate.input_embeds[-1][0].item<float>()==9.f,"mixed text row overwritten");
  auto other=batch(media(8),0,5);merge.prepare(other,hooks);check(merge.cache_bytes()==24,"cache LRU budget exceeded");
  auto retracted=batch(mm,1,3);merge.prepare(retracted,hooks);check(encodes==4,"evicted image not reconstructed for retraction");
  merge.clear();check(merge.cache_bytes()==0,"flush retained embeddings");
  MultimodalEmbedding no_cache(0);auto uncached=batch(mm,1,1);no_cache.prepare(uncached,hooks);
  check(no_cache.cache_bytes()==0,"disabled cache retained embeddings");
  // Temporal spans contain timestamp/text gaps; source features remain
  // contiguous across those spans, including a chunk starting mid-video.
  auto video=media();video->mm_items[0].modality="video";
  video->mm_items[0].offsets={{1,1},{3,4}};
  video->padded_input_ids=pad_mm_tokens(video->input_ids,video->mm_items);
  MultimodalEmbedding video_cache(24);
  auto vf=batch(video,0,3);video_cache.prepare(vf,hooks);
  check(at::equal(vf.input_embeds,at::tensor({1.f,1.f,70.f,71.f,99.f,99.f}).view({3,2})),
      "video timestamp gap overwritten");
  auto vl=batch(video,3,2);video_cache.prepare(vl,hooks);
  check(at::equal(vl.input_embeds,at::tensor({72.f,73.f,74.f,75.f}).view({2,2})),
      "video frame source offset reset across chunks");
  check(video_cache.hits()==1,"video chunks did not reuse resident embeddings");
  auto vr=batch(video,4,1);video_cache.prepare(vr,hooks);
  check(at::equal(vr.input_embeds,at::tensor({74.f,75.f}).view({1,2})),
      "video retraction used the wrong temporal slice");
  auto decode=batch(mm,5,1);decode.forward_mode=ForwardMode::DECODE;merge.prepare(decode,hooks);
  check(!decode.input_embeds.defined(),"decode reran encoder");
  auto unsupported=batch(mm,0,1);unsupported.forward_mode=ForwardMode::TARGET_VERIFY;
  rejects([&] {merge.prepare(unsupported,hooks);});
  // MIXED: a prefill chunk beside a one-token decode row of an image request
  // whose media rows were placed by an earlier extend. Only a model that opts
  // in merges it.
  auto mixed=batch(mm,0,3);mixed.forward_mode=ForwardMode::MIXED;mixed.batch_size=2;
  mixed.num_prefill_reqs=1;mixed.mm_inputs={mm,mm};
  mixed.extend_prefix_lens_cpu=std::vector<std::int32_t>{0,5};
  mixed.extend_seq_lens_cpu=std::vector<std::int32_t>{3,1};
  mixed.input_ids=at::cat({mixed.input_ids,at::tensor({8L})});
  rejects([&] {merge.prepare(mixed,hooks);});
  auto mixed_hooks=hooks;mixed_hooks.mixed=true;
  MultimodalEmbedding mixed_merge(24);mixed_merge.prepare(mixed,mixed_hooks);
  check(at::equal(mixed.input_embeds,at::tensor({1.f,1.f,70.f,71.f,72.f,73.f,8.f,8.f}).view({4,2})),
      "MIXED prefill placement or decode row embedding");
  auto broken=media();broken->mm_items[0].offsets={{1,4}};
  broken->padded_input_ids=pad_mm_tokens(broken->input_ids,broken->mm_items);
  auto bad=batch(broken,0,5);rejects([&] {merge.prepare(bad,hooks);});
  auto collision_a=media(),collision_b=media();
  std::array<std::byte,32> full{};
  collision_a->mm_items[0].set_identity(full);full.back()=std::byte{1};
  collision_b->mm_items[0].set_identity(full);
  for(auto m:{collision_a,collision_b}) m->padded_input_ids=pad_mm_tokens(m->input_ids,m->mm_items);
  check(collision_a->mm_items[0].hash==collision_b->mm_items[0].hash,
      "collision fixture needs equal scalar hints");
  MultimodalEmbedding full_cache(48);
  const int prior_items=items_encoded;
  auto ca=batch(collision_a,0,5),cb=batch(collision_b,0,5);
  full_cache.prepare(ca,hooks);full_cache.prepare(cb,hooks);
  auto again=batch(collision_a,1,1);full_cache.prepare(again,hooks);
  check(items_encoded==prior_items+2 && full_cache.hits()==1 && full_cache.cache_bytes()==48,
      "full identity was narrowed in embedding-cache lookup/dedup");
  const auto tensor=multimodal_tensor(mm->mm_items[0].feature,at::Device(at::kCPU));
  mm->mm_items[0].feature.data.clear();check(tensor.numel()==6,"transport tensor borrowed feature storage");
  std::cout << "multimodal factory, merge/cache, mixed chunks, MIXED opt-in, M-RoPE/retraction and refusals: PASS\n";
}
}
int main() {try {run();return 0;}catch(const std::exception& e) {std::cerr<<e.what()<<'\n';return 1;}}
