#include "qvac_grid/layers/attention/kda_attn_backend.h"
#include "qvac_grid/layers/attention/kda_prefill_graph.h"
#include "qvac_grid/mem_cache/hybrid_prefix_cache.h"
#include <iostream>
#include <stdexcept>
using namespace qvac_grid;
namespace {
void check(bool ok,const char* message) { if(!ok) throw std::runtime_error(message); }
void exact(const at::Tensor& a,const at::Tensor& b) { check(at::equal(a,b),"KDA pool state mismatch"); }
}
int main() {
  try {
    for(const auto width:{3,129,512}) for(const auto heads:{1,4}) {
      KDAStateDescriptor d{width,3,heads,8,16};
      MambaStatePool p(4,at::Device(at::kCPU));p.reserve_kda_layers(2,d);
      p.register_kda_layer(d);p.register_kda_layer(d);
      auto a=p.allocate();check(a.has_value(),"KDA allocation failed");
      for(std::size_t l=0;l<2;++l) {
        auto c=p.kda_convolution_state(l), s=p.kda_temporal_state(l);
        check(c.sizes()==at::IntArrayRef({5,3,width}) && c.stride(-1)==1,"KDA convolution layout differs from upstream");
        check(s.sizes()==at::IntArrayRef({5,heads,8,16}) && s.scalar_type()==at::kFloat,"KDA recurrent layout differs from upstream");
        c[a->slot].copy_(at::arange(3*width,at::kFloat).reshape({3,width})+l);
        s[a->slot].copy_(at::arange(heads*8*16,at::kFloat).reshape({heads,8,16})+l);
      }
      auto b=p.fork(*a);check(b.has_value(),"KDA prefix branch allocation failed");
      for(std::size_t l=0;l<2;++l) {
        exact(p.kda_convolution_state(l)[a->slot],p.kda_convolution_state(l)[b->slot]);
        exact(p.kda_temporal_state(l)[a->slot],p.kda_temporal_state(l)[b->slot]);
      }
      p.disown(*b);auto adopted=p.adopt(b->slot);
      check(!p.active(*b) && p.active(adopted),"KDA stale generations accepted");
      auto src=at::tensor({a->slot},at::kInt),dst=at::tensor({std::int64_t{3}},at::kInt);
      p.copy_device_slots(src,dst);
      for(std::size_t l=0;l<2;++l) exact(p.kda_temporal_state(l)[3],p.kda_temporal_state(l)[a->slot]);
      p.release(*a);auto reused=p.allocate();check(reused->slot==a->slot,"KDA slot reuse failed");
      for(std::size_t l=0;l<2;++l) {
        check(!p.kda_convolution_state(l)[reused->slot].count_nonzero().item<int>(),"reused KDA convolution not zeroed");
        check(!p.kda_temporal_state(l)[reused->slot].count_nonzero().item<int>(),"reused KDA recurrence not zeroed");
        p.kda_convolution_state(l)[0].fill_(1);p.kda_temporal_state(l)[0].fill_(2);
      }
      p.reset_padding_slot();
      for(std::size_t l=0;l<2;++l) check(!p.kda_temporal_state(l)[0].count_nonzero().item<int>(),"KDA padding reset failed");
      p.clear();check(p.available()==4,"KDA clear failed");
      p.reserve_speculative(3,4);
      auto windows=p.packed_gdn_intermediate_convolution_windows();
      check(windows.sizes()==at::IntArrayRef({2,3,4,3,width}) && windows.is_contiguous(),
          "KDA speculative windows must be dense and token-major even for chains");
      const auto& destination=p.packed_gdn_convolution();
      const auto meta=p.speculative_convolution_scatter_metadata();
      exact(meta,at::tensor(std::vector<std::int64_t>{
          reinterpret_cast<std::int64_t>(windows.data_ptr()),
          reinterpret_cast<std::int64_t>(destination.data_ptr()),destination.size(2)*destination.size(3),
          windows.stride(0),windows.stride(1),windows.stride(2),windows.stride(3),windows.stride(4),
          destination.stride(0),destination.stride(1),0,destination.size(3)},at::kLong));
      for(std::size_t l=0;l<2;++l) {
        auto conv=p.gdn_intermediate_convolution_windows(l);
        auto temporal=p.gdn_intermediate_temporal(l);
        check(temporal.sizes()==at::IntArrayRef({3,4,heads,8,16}) && temporal.scalar_type()==at::kFloat,
            "KDA speculative recurrence must retain FP32 states");
        conv[0][1].fill_(7);conv[0][2].fill_(8);
        exact(conv[0][1],at::full_like(conv[0][1],7));
        exact(p.kda_convolution_state(l),at::zeros_like(p.kda_convolution_state(l)));
      }
      p.reserve_speculative(3,4);
      check(meta.data_ptr()==p.speculative_convolution_scatter_metadata().data_ptr(),
          "same-shape reservation must preserve the cached scatter descriptor");
      bool rejected=false;try{p.reserve_speculative(3,5);}catch(const std::logic_error&){rejected=true;}
      check(rejected,"KDA speculative shape change must reject");
      MambaStatePool tree(4,at::Device(at::kCPU));tree.reserve_kda_layers(2,d);
      tree.register_kda_layer(d);tree.register_kda_layer(d);tree.reserve_speculative(3,4,2);
      check(tree.packed_gdn_intermediate_convolution_windows().sizes()==windows.sizes(),
          "KDA tree/chain scratch layout must agree");
    }
    auto track=make_kda_track_metadata({64,65,129},{0,64,128},{64,129,-1},{3,4,5},at::Device(at::kCPU));
    exact(track.chunk_indices,at::tensor({-1,1,-1},at::kLong));
    exact(track.batch_rows,at::tensor({1},at::kLong));exact(track.destinations,at::tensor({4},at::kLong));
    check(!track.checkpoint_cu_starts.defined(),"Triton tracking allocated FlashInfer metadata");
    auto fi=make_kda_track_metadata({512,257,33},{0,256,0},{257,513,-1},{3,4,0},
        at::Device(at::kCPU),256,true);
    exact(fi.batch_rows,at::tensor({0,1},at::kLong));
    exact(fi.checkpoint_cu_starts,at::tensor({0,2,3,3},at::kLong));
    exact(fi.checkpoint_indices,at::tensor({0,-1,1},at::kInt));
    bool invalid=false;
    try { (void)make_kda_track_metadata({33},{0},{33},{1},at::Device(at::kCPU),64,true); }
    catch(const std::invalid_argument&) { invalid=true; }
    check(invalid,"FlashInfer accepted a snapshot before the first checkpoint");
    check(kda_prefill_graph_request_limit(256) == kda_prefill_graph_max_seqs,
        "large request pools must respect the KDA sequence table limit");
    KDAPrefillGraphMetadata bounded(2048, true, at::Device(at::kCPU),
        kda_prefill_graph_request_limit(4));
    bounded.fill({1, 1, 1, 2045}, {0, 0, 0, 0}, at::tensor({1, 2, 3, 4}, at::kInt));
    check(bounded.max_seqs == 4 && bounded.max_chunks == 36 &&
        bounded.batch.chunk_offsets_64[4].item<int>() == 35,
        "KDA prefill scratch must cover all chunks at the local request limit");
    KDAPrefillGraphMetadata graph(1024,true,at::Device(at::kCPU),128,true);
    graph.fill({512,257},{0,256},at::tensor({1,3},at::kInt),{257,513},{5,6},3);
    check(graph.flashinfer_cache_indices[0].item<int>()==1 &&
        graph.flashinfer_cache_indices[1].item<int>()==3 &&
        graph.flashinfer_cache_indices[127].item<int>()==0,"FlashInfer padded slots differ");
    check(graph.flashinfer_cu_seqlens[128].item<std::int64_t>()==769 &&
        graph.checkpoint_cu_starts[128].item<std::int64_t>()==12,"FlashInfer padded offsets differ");
    auto mapped=at::full({16},-1,at::kInt);mapped[3]=0;mapped[11]=1;
    exact(graph.checkpoint_indices,mapped);
    for(const auto length:{129,256,257}) {
      KDAStateDescriptor d{12,3,1,4,4};
      MambaStatePool pool(8,at::Device(at::kCPU));pool.reserve_kda_layers(1,d);pool.register_kda_layer(d);
      // Level 3: the unfinished request's chunk end checkpoints its state.
      HybridPrefixCacheConfig c;c.kv_slots=1024;c.mamba_slots=8;c.enable_mamba_extra_buffer=false;
      c.hybrid_cache_checkpoints_level=3;
      HybridPrefixCache cache(c,{
          [&](auto src,auto dst){pool.copy_slot(src,dst);},[&](auto slot){pool.clear_slot(slot);}});
      std::vector<std::int64_t> key(length,7);HybridCacheRequest cold;
      cache.match(cold,key,0);cache.admit(cold);cache.prepare_extend({{&cold,0,length}});
      auto conv=pool.kda_convolution_state(0),state=pool.kda_temporal_state(0);
      conv[cold.mamba].fill_(length);state[cold.mamba].fill_(length+1);
      cache.cache_unfinished(cold,key);
      conv[cold.mamba].zero_();state[cold.mamba].zero_();
      cache.release(cold,key,false);
      HybridCacheRequest branch;check(cache.match(branch,key,length)==length,"FULL+MAMBA KDA prefix miss");
      cache.admit(branch);cache.prepare_extend({{&branch,length,0}});
      exact(conv[branch.mamba],at::full_like(conv[branch.mamba],length));
      exact(state[branch.mamba],at::full_like(state[branch.mamba],length+1));
      state[branch.mamba].zero_();conv[branch.mamba].zero_();
      cache.release(branch,key,false);
      HybridCacheRequest sibling;check(cache.match(sibling,key,length)==length,"KDA sibling prefix miss");
      cache.admit(sibling);cache.prepare_extend({{&sibling,length,0}});
      exact(state[sibling.mamba],at::full_like(state[sibling.mamba],length+1));
      exact(conv[sibling.mamba],at::full_like(conv[sibling.mamba],length));
      cache.release(sibling,key,false);check(cache.reset(),"KDA FULL+MAMBA reset failed");
      check(cache.available_mamba()==8,"KDA cache leaked recurrent slots");
    }
    std::cout<<"KDA CPU layouts/branch/copy/adopt/reuse/padding/tracking exact\n";
  } catch(const std::exception& e) {std::cerr<<e.what()<<'\n';return 1;}
}
