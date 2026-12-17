// A CUDA-free draft worker exercises the shared runner contract with real CPU
// tensors. No checkpoint, device initialization or model-name assumptions.
#include "qvac_grid/managers/draft_tp_worker.h"
#include "qvac_grid/layers/attention/attention_backend.h"
#include <torch/cuda.h>
#include <iostream>
#include <map>
using namespace qvac_grid;
namespace {
void require(bool ok) { if (!ok) throw std::runtime_error("draft runner regression"); }
template<class F> void rejects(F f) {
  try { f(); } catch (const std::logic_error&) { return; }
  throw std::runtime_error("invalid draft operation accepted");
}
struct Draft final : SpeculativeDraftModel {
  explicit Draft(int& destroyed) : destroyed(destroyed) {}
  ~Draft() override { ++destroyed; }
  int& destroyed;
  bool loaded=false, bound=false;
  std::shared_ptr<PagedAttentionKvPool> paged;
  void bind_paged_memory_pools(
      const std::vector<std::shared_ptr<PagedAttentionKvPool>>& kv,
      const std::vector<std::shared_ptr<MambaStatePool>>& state) override {
    require(loaded && !bound && kv.size()==1 && state.size()==1);
    paged=kv.front();
    auto layer=paged->register_mha_layer(2);
    paged->allocate_storage();
    require(paged->key_cache(layer).sizes()==at::IntArrayRef({17,2,4}));
    bound=true;
  }
  std::map<std::int64_t,std::int64_t> lengths;
  AttentionBackend attention;
  SpeculativeStepState state;
  SpeculativeAlgorithm algorithm() const noexcept override { return SpeculativeAlgorithm::EAGLE; }
  std::string_view architecture() const noexcept override { return "test-draft"; }
  SpeculativeDraftCapabilities capabilities() const noexcept override { return {true,true,true,true}; }
  void load_weights() override { require(!loaded);loaded=true; }
  void bind_memory_pool(std::shared_ptr<RequestToTokenPool>,std::shared_ptr<DSATokenToKVPool>) override {
    require(loaded && !bound);bound=true;
  }
  bool begin_sequence(std::int64_t s) override { begin_external_sequence(s,0);return true; }
  void begin_external_sequence(std::int64_t s,std::int64_t n) override {
    require(bound && !lengths.contains(s));lengths[s]=n;
  }
  void assign_locations(std::int64_t s,std::int64_t start,std::span<const std::int32_t> x) override {
    require(lengths.contains(s) && start<=lengths.at(s));lengths[s]=start+x.size();
  }
  bool reserve_sequence(std::int64_t s,std::int64_t n) override { return n<=lengths.at(s); }
  void truncate_sequence(std::int64_t s,std::int64_t n) override { require(n<=lengths.at(s));lengths[s]=n; }
  void end_sequence(std::int64_t s) override { require(lengths.erase(s)==1); }
  std::int64_t sequence_length(std::int64_t s) const override { return lengths.contains(s)?lengths.at(s):-1; }
  SpeculativeDraftOutput prefill(const at::Tensor&,const at::Tensor&,const at::Tensor&,std::int64_t) override { throw std::logic_error("single prefill unsupported"); }
  SpeculativeDraftOutput prefill_batch(const at::Tensor& ids,const at::Tensor&,const at::Tensor& h,
      std::span<const std::int64_t> slots,std::span<const std::int64_t>,std::span<const std::int32_t>,
      const at::Tensor& embeddings) override {
    require(loaded && bound && slots.size()==1);state={ids+4};
    return {ids+1,embeddings.defined()?embeddings:h+2};
  }
  SpeculativeDraftOutput decode(const at::Tensor&,const at::Tensor&,const at::Tensor&,std::int64_t,bool) override { throw std::logic_error("single decode unsupported"); }
  SpeculativeDraftOutput decode_batch(const at::Tensor&,const at::Tensor&,const at::Tensor&,const at::Tensor&) override { throw std::logic_error("decode unsupported"); }
  SpeculativeDraftOutput decode_graph(const at::Tensor&,const at::Tensor&,const at::Tensor&,const at::Tensor&,const SpeculativeStepState*) override { throw std::logic_error("decode unsupported"); }
  at::Tensor draft_graph(const at::Tensor& ids,const at::Tensor&,const at::Tensor&,const at::Tensor&,
      const SpeculativeStepState& carry,std::size_t n,std::span<ForwardBatch> batches) override {
    require(n==2 && batches.size()==1 && carry.size()==1);return ids+carry[0];
  }
  AttentionBackend& draft_attention_backend(std::size_t s,std::size_t n) override { require(s<n);return attention; }
  AttentionBackend& draft_extend_attention_backend() override { return attention; }
  SpeculativeStepState step_state() const override { return state; }
  SpeculativeStepState step_state_rows() const override { return state; }
  SpeculativeDraftOutput extend_graph(const at::Tensor& ids,const at::Tensor&,const at::Tensor& h,
      const at::Tensor&,const at::Tensor& selected,ForwardBatch&) override {
    state={ids+8};return {ids.index_select(0,selected)+3,h.index_select(0,selected)+5};
  }
  ForwardBatch graph_batch(ForwardMode mode,const at::Tensor& pos,const at::Tensor& slots,const at::Tensor&) const override {
    ForwardBatch b;b.forward_mode=mode;b.positions=pos;b.req_pool_indices=slots;b.batch_size=slots.numel();return b;
  }
};
}
int main(int argc, char**) {
  try {
    if (argc > 1) {
      if (!torch::cuda::is_available()) {
        std::cout << "QVAC_GRID_TEST_SKIPPED: paged draft binding needs CUDA\n"; return 0;
      }
      int destroyed=0;
      ModelRunnerConfig c;c.devices={0};c.state_slots=4;c.max_sequence_length=16;c.init_collectives=false;
      auto model=std::make_unique<Draft>(destroyed);auto* draft=model.get();
      ModelRunner runner(c,std::move(model));
      runner.initialize();
      rejects([&]{runner.bind_draft_paged_pools();});
      ModelMemoryLayout layout;layout.kv_page_size=1;layout.kv_head_dim=4;
      layout.defer_kv_storage=true;layout.external_kv_device_mapping=true;
      runner.init_memory_pool(layout,16,3);runner.bind_draft_paged_pools();
      require(draft->paged==runner.kv_pools().front());
      rejects([&]{runner.bind_draft_paged_pools();});
      runner.begin_external_sequence(2,1,0);
      runner.assign_kv_locations(2,0,std::vector<std::int32_t>{7,3,9});
      require(runner.draft_sequence_length(2)==3);
      require(runner.request_token_locations(2)[1]==3);
      runner.end_kv_sequence(2);runner.reset_state();
      require(draft->lengths.empty() && !runner.has_active_sequences());
      std::cout << "paged draft runner: profiled storage/placement/lifecycle PASS\n";return 0;
    }
    int destroyed=0;
    {
      ModelRunnerConfig c;c.devices={0};c.state_slots=4;c.init_collectives=false;
      DraftTpModelWorker worker(std::make_unique<ModelRunner>(c,std::make_unique<Draft>(destroyed)));
      auto& runner=worker.runner();
      require(runner.model().architecture()=="test-draft" && runner.architecture()=="test-draft");
      runner.initialize();runner.bind_draft_pools(nullptr,nullptr);
      worker.begin_external_sequence(2,0,3);
      worker.assign_kv_locations(2,3,std::vector<std::int32_t>{11,12});
      require(worker.kv_sequence_length(2)==5 && runner.reserve_draft_sequence(2,5));
      require(!runner.reserve_draft_sequence(2,6));
      auto ids=at::arange(2,at::kLong), hidden=at::ones({2,2},at::kFloat);
      std::vector<std::int64_t> slots{2},starts{3};std::vector<std::int32_t> lens{2};
      auto output=runner.draft_prefill(ids,ids,hidden,slots,starts,lens);
      require(at::equal(output.logits,ids+1) && at::equal(output.hidden_states,hidden+2));
      const auto embeddings=hidden*7;
      output=runner.draft_prefill(ids,ids,hidden,slots,starts,lens,embeddings);
      require(at::equal(output.hidden_states,embeddings));
      auto rows=at::tensor({2},at::kLong);
      std::vector<ForwardBatch> batches{runner.draft_graph_batch(ForwardMode::DECODE,ids,rows)};
      // Multi-step DSA replay precomputes from the same committed prefix for
      // every iteration, independently of advancing token positions.
      auto prefix=at::tensor({37},at::kInt);
      for(int step=0;step<3;++step) {
        auto metadata=runner.draft_graph_batch(ForwardMode::DECODE,rows+step,rows,{},prefix);
        require(at::equal(metadata.seq_lens,prefix) && metadata.seq_lens.data_ptr()==prefix.data_ptr());
        require(at::equal(metadata.positions,rows+step));
      }
      rejects([&]{runner.draft_graph_batch(ForwardMode::DECODE,ids,rows,{},ids);});
      rejects([&]{runner.draft_graph_batch(ForwardMode::DRAFT_EXTEND_V2,ids,rows,{},prefix);});
      require(&runner.draft_attention_backend(0,2)==&runner.draft_extend_attention_backend());
      auto chain=runner.draft_chain(ids,ids,hidden,rows,runner.draft_step_state_rows(),2,batches);
      require(at::equal(chain,ids*2+4));
      auto selected=at::tensor({1},at::kLong);
      auto batch=runner.draft_graph_batch(ForwardMode::DRAFT_EXTEND_V2,ids,rows,selected);
      output=runner.draft_extend(ids,ids,hidden,rows,selected,batch);
      require(at::equal(output.logits,at::tensor({4},at::kLong)) && at::equal(output.hidden_states,hidden.narrow(0,1,1)+5));
      require(runner.forward_pass_id()==4);
      runner.truncate_draft_sequence(2,4);require(worker.kv_sequence_length(2)==4);
      // Unsupported modes and target-only operations fail explicitly, never
      // dereference an absent ExecutableModel or silently execute another mode.
      for(auto mode:{ForwardMode::EXTEND,ForwardMode::TARGET_VERIFY,ForwardMode::IDLE}) {
        ForwardBatch bad;bad.forward_mode=mode;
        rejects([&]{worker.forward(bad);});
        rejects([&]{runner.draft_graph_batch(mode,ids,rows);});
        rejects([&]{runner.draft_extend(ids,ids,hidden,rows,selected,bad);});
      }
      rejects([&]{runner.sampler();});
      rejects([&]{runner.copy_recurrent_slot(1,2);});
      rejects([&]{runner.begin_kv_sequence(1,2);});
      runner.release_cuda_graphs();runner.reset_state();
      require(!runner.has_active_sequences() && worker.kv_sequence_length(2)==-1);
      worker.begin_external_sequence(1,0,0);worker.end_kv_sequence(1);
      require(worker.kv_sequence_length(1)==-1);worker.shutdown_collectives();
    }
    require(destroyed==1);
    std::cout << "draft runner: execution/weights/pools/attention/state/invalid modes/destruction PASS\n";
    return 0;
  } catch(const std::exception& e) { std::cerr << e.what() << '\n';return 1; }
}
