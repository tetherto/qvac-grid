// Real host SchedulerLoop/cache retraction; the worker enforces DSpark's
// live-position/session ordering contract without loading model weights.
// Also: a full pool whose space a request finishing by length (in the
// collected round or with its prefill) still holds; the next round waits
// for that release.
#include "qvac_grid/managers/scheduler_loop.h"
#include "qvac_grid/mem_cache/hybrid_prefix_cache.h"
#include "qvac_grid/mem_cache/request_to_token_pool.h"
#include <cstdlib>
#include <functional>
#include <iostream>
#include <map>
#include <memory>
#include <optional>
#include <stdexcept>
#include <vector>
using namespace qvac_grid;
namespace {
std::size_t launches{},releases{},dropped{},seeds{};
// The longest request-table row the loop placed (verify allocations included).
std::int64_t max_placed{},first_verify_row{};
bool denying{},injected{};
// Finishing-release case: once armed, the pool is full until the next cache
// release; full_insert records whether that release inserted (a finish) or
// not (a retraction or abort).
bool full_armed{},full_seen{},full_released{},full_insert{};
// Prefill (extend) forwards run.
std::size_t prefills{};
void require(bool v,const char* message){if(!v)throw std::logic_error(message);}
class Worker final:public TpModelWorker {
 public:
  explicit Worker(bool injected_features=false,bool truncate_full=false,
      bool check_penalties=false,bool overlap=true,bool accept_two=false,std::int64_t page_size=4):injected_features_(injected_features),truncate_full_(truncate_full),
      check_penalties_(check_penalties),overlap_(overlap),accept_two_(accept_two){
    info_.vocab_size=262144;info_.kv_page_size=page_size;info_.kv_page_count=64;
    info_.recurrent_state_capacity=32;info_.recurrent_chunk_size=4;info_.max_running_requests=2;
    info_.speculative.kind=Info::Speculative::Kind::kStep;
    info_.speculative.num_draft_tokens=2;info_.speculative.alloc_len_per_decode=2;
    if(injected_features_)info_.speculative.prefill_features=Info::Speculative::PrefillFeatures::ModelInjected;}
  const Info& info()const noexcept override{return info_;}
  RequestToTokenPool& request_to_token_pool()override{
    if(!request_pool_)request_pool_=std::make_shared<RequestToTokenPool>(info_.max_running_requests,128,at::kCPU);return *request_pool_;}
  ModelRunnerOutput forward(ForwardBatch& b)override{
    ++prefills;
    ModelRunnerOutput out;out.logits_output.next_token_logits=at::zeros({b.batch_size,info_.vocab_size},at::kFloat);
    out.logits_output.next_token_logits.select(1,33).fill_(1);
    require(b.capture_hidden_mode==CaptureHiddenMode::FULL,"prefill capture marker changed");
    if(injected_features_)for(std::size_t i=0;i<b.req_pool_indices_cpu.size();++i)
      injected_ends_[b.req_pool_indices_cpu[i]]=b.extend_prefix_lens_cpu->at(i)+b.extend_seq_lens_cpu->at(i);
    if(!injected_features_)b.input_embeds=b.input_ids.to(at::kFloat).unsqueeze(1)+100;
    out.logits_output.hidden_states=at::zeros({injected_features_ || truncate_full_?1:b.input_ids.numel(),1},at::kFloat);return out;}
  std::unique_ptr<Sampler::Pending> launch_sample(at::Tensor& x,const SamplingBatchInfo&)override{
    auto p=std::make_unique<Sampler::Pending>();p->host_ids=x.argmax(-1);p->token_ids=p->host_ids;return p;}
  std::vector<SampledToken> collect_sample(Sampler::Pending& p)override{
    std::vector<SampledToken> out;for(std::int64_t i=0;i<p.host_ids.numel();++i)out.push_back({33});return out;}
  void begin_external_sequence(std::int64_t s,std::int64_t,std::int64_t)override{placed_[s]=0;}
  void assign_kv_locations(std::int64_t s,std::int64_t p,std::span<const std::int32_t> x)override{placed_[s]=std::max(placed_[s],p+static_cast<std::int64_t>(x.size()));
    max_placed=std::max(max_placed,placed_[s]);}
  void end_kv_sequence(std::int64_t s)override{end_speculative_sequence(s);placed_.erase(s);}
  std::int64_t kv_sequence_length(std::int64_t s)const override{return sessions_.contains(s)?sessions_.at(s).base:0;}
  std::int64_t kv_page_table_entries()const override{return 0;}
  void copy_recurrent_slot(std::int64_t,std::int64_t)override{}
  void clear_recurrent_slot(std::int64_t)override{}
  std::optional<DecodeStep> launch_decode_step(std::span<const std::int64_t>,std::span<const std::int64_t>,std::span<const std::int64_t>,std::span<const std::int64_t>,const SamplingBatchInfo*)override{throw std::logic_error("ordinary decode");}
  void sample_decode_step(DecodeStep&,const SamplingBatchInfo&)override{}
  std::vector<SampledToken> collect_decode_step(DecodeStep&)override{throw std::logic_error("ordinary collect");}
  std::int64_t max_decode_step_batch()const override{return 0;}
  std::optional<SpeculativeStep> launch_speculative_step(std::span<const std::int64_t> slots,std::size_t,std::span<const std::int64_t>,std::int64_t)override{
    SpeculativeStep step;step.buffer=++ticket_;step.state_slots.assign(slots.begin(),slots.end());
    for(auto s:slots){auto& state=sessions_.at(s);require(state.pending<2,"two-window limit");++state.pending;}
    if(!launches)first_verify_row=max_placed;
    pending_.emplace(step.buffer,step.state_slots);++launches;return step;}
  std::vector<SpeculativeModelOutput> peek_speculative_step(const SpeculativeStep& step,std::span<const SpeculativeDecodeRequest> requests)override{
    require(pending_.contains(step.buffer),"stale ticket accepted");std::vector<SpeculativeModelOutput> out;
    for(std::size_t i=0;i<requests.size();++i){const auto& row=requests[i];const auto s=step.state_slots[i];const auto& state=sessions_.at(s);
      if(row.state_slot!=s || !state.pending || (row.remaining_generation_tokens && row.current_position!=state.base)){
        std::cerr<<"violating collection slot="<<s<<" request_slot="<<row.state_slot<<" current="<<row.current_position
          <<" host_base="<<state.base<<" in_flight="<<state.pending<<" budget="<<row.remaining_generation_tokens<<'\n';
        throw std::logic_error("live collection position differs after retraction");}
      SpeculativeModelOutput value;value.committed_tokens=1;
      // accept_two: the draft is accepted, so a verify emits two tokens
      // (within the remaining budget: acceptance is capped).
      if(accept_two_ && row.remaining_generation_tokens>1){value.committed_tokens=2;value.accepted_draft_tokens=1;}
      if(row.remaining_generation_tokens)value.token_ids.assign(static_cast<std::size_t>(value.committed_tokens),33);
      else ++dropped;out.push_back(std::move(value));}return out;}
  std::optional<SpeculativeStep> launch_speculative_step(std::span<const std::int64_t> slots,
      std::size_t drafts, std::span<const std::int64_t> tracks, std::int64_t interval,
      const SamplingBatchInfo* sampling, const std::function<void()>& barrier) override {
    require(sampling && sampling->is_all_greedy, "greedy mock lost the shared sampling contract");
    if(check_penalties_)for(std::size_t row=0;row<slots.size();++row){
      const auto count=++penalty_launches_[slots[row]];
      const auto prompt_count=overlap_?1:0;
      require(sampling->penalties.frequency.defined(),"step lost frequency penalties");
      require(sampling->penalties.frequency[row][22].item<float>()==0.25F*prompt_count &&
          sampling->penalties.frequency[row][33].item<float>()==0.25F*(count-prompt_count),
          "speculative penalty token differs from latest host-visible Req token");
    }
    if (barrier) barrier();
    return launch_speculative_step(slots, drafts, tracks, interval);
  }
  std::vector<SpeculativeModelOutput> collect_speculative_step(const SpeculativeStep& step,std::span<const SpeculativeDecodeRequest> requests)override{
    auto out=peek_speculative_step(step,requests);
    for(std::size_t i=0;i<step.state_slots.size();++i){auto& state=sessions_.at(step.state_slots[i]);state.base+=out[i].committed_tokens;--state.pending;}
    pending_.erase(step.buffer);return out;}
  std::int64_t max_speculative_step_batch()const override{return 2;}
  std::vector<SpeculativeModelOutput> speculative_decode_greedy_batch(std::span<const SpeculativeDecodeRequest>,std::size_t,std::span<const std::int64_t>,std::int64_t)override{throw std::logic_error("sync fallback");}
  void extend_speculative_sequence(std::int64_t s,std::int64_t start,const at::Tensor& ids,const at::Tensor&,const at::Tensor& hidden,const at::Tensor& tail,bool)override{
    require(!sessions_.contains(s) || sessions_.at(s).pending==0,"seed overwrote pending result");
    if(injected_features_)require(!hidden.defined() && injected_ends_.at(s)==start+ids.numel(),"model-injected full-span seed contract changed");
    else require(hidden.defined() && hidden.size(0)==ids.numel(),"full-row hidden contract changed");
    require(tail.numel()==1,"missing bonus seed");sessions_[s]={start+ids.numel(),0};++seeds;}
  void extend_speculative_batch(std::span<const SpeculativePrefillRequest> rows)override{
    for(const auto& r:rows){
      if(injected_features_)require(!r.input_embeds.defined(),"model-injected path acquired full-row embeddings");
      else require(at::equal(r.input_embeds,r.token_ids.to(at::kFloat).unsqueeze(1)+100),
          "target embeddings lost request/chunk alignment during draft handoff");
      extend_speculative_sequence(r.state_slot,r.start,r.token_ids,r.positions,r.hidden_states,r.tail_token,r.seed);}}
  void end_speculative_sequence(std::int64_t s)override{if(sessions_.contains(s))require(sessions_.at(s).pending==0,"release before drain");sessions_.erase(s);}
  DecodeGraphState decode_cuda_graph_state()const override{return {};}
  std::size_t decode_cuda_graph_node_count(const DecodeGraphKey&)const override{return 0;}
  void invalidate_decode_cuda_graphs()override{}
  bool flashinfer_allreduce_enabled()const override{return false;}
  std::uint64_t flashinfer_allreduce_calls()const override{return 0;}
  void shutdown_collectives()override{}
  bool drained()const{return sessions_.empty() && pending_.empty();}
 private:
  struct Session{std::int64_t base{},pending{};};Info info_;
  std::map<std::int64_t,Session> sessions_;std::map<std::int64_t,std::int64_t> placed_;
  std::map<std::size_t,std::vector<std::int64_t>> pending_;std::size_t ticket_{};
  bool injected_features_{},truncate_full_{};
  bool check_penalties_{},overlap_{},accept_two_{};
  std::map<std::int64_t,std::int64_t> penalty_launches_;
  std::map<std::int64_t,std::int64_t> injected_ends_;
  std::shared_ptr<RequestToTokenPool> request_pool_;
};
}
extern "C" bool real_capacity(HybridPrefixCache*,std::int64_t) asm("__real__ZN9qvac_grid17HybridPrefixCache21check_decode_capacityEl");
extern "C" bool wrap_capacity(HybridPrefixCache*,std::int64_t) asm("__wrap__ZN9qvac_grid17HybridPrefixCache21check_decode_capacityEl");
extern "C" bool wrap_capacity(HybridPrefixCache* p,std::int64_t n){
  // A full pool still fits a decode that needs no new KV.
  if(full_armed && !full_released && n>0){full_seen=true;return false;}
  if(!injected && launches>=3)denying=true;return denying?false:real_capacity(p,n);}
extern "C" std::optional<std::int32_t> real_release(HybridPrefixCache*, HybridCacheRequest&,
    const std::vector<std::int64_t>&, bool, bool)
    asm("__real__ZN9qvac_grid17HybridPrefixCache7releaseERNS_18HybridCacheRequestERKSt6vectorIlSaIlEEbb");
extern "C" std::optional<std::int32_t> wrap_release(HybridPrefixCache*, HybridCacheRequest&,
    const std::vector<std::int64_t>&, bool, bool)
    asm("__wrap__ZN9qvac_grid17HybridPrefixCache7releaseERNS_18HybridCacheRequestERKSt6vectorIlSaIlEEbb");
extern "C" std::optional<std::int32_t> wrap_release(HybridPrefixCache* self, HybridCacheRequest& row,
    const std::vector<std::int64_t>& key, bool insert, bool retain_working_slot) {
  auto slot = real_release(self, row, key, insert, retain_working_slot);
  if (full_seen && !full_released) {
    full_released = true;
    full_insert = insert;
  }
  if (denying && !insert) {
    denying = false;
    injected = true;
    ++releases;
  }
  return slot;
}
int main(){
  const auto* model=std::getenv("QVAC_GRID_TEST_RETRACTION_MODEL");if(!model)return 77;
  try{
    require(TpModelWorker::Info{}.speculative.prefill_features==TpModelWorker::Info::Speculative::PrefillFeatures::FullRows,"default full-row contract changed");
    // The DFLASH family's verify headroom (add_spec_decode_headroom_pages,
    // two pages when the pool has room) on the same retraction/recovery run.
    std::int64_t unpadded_rows[2]{};
    for(std::int64_t headroom:{std::int64_t{0},std::int64_t{2}})
    for(bool injected_features:{false,true}) {
    launches=releases=dropped=seeds=0;denying=injected=false;max_placed=first_verify_row=0;
    SchedulerLoopConfig c;c.model_directory=model;c.device=-1;c.max_sequence_length=128;c.chunked_prefill_size=64;
    c.spec_decode_headroom_pages=headroom;
    if(injected_features)c.chunked_prefill_size=4;  // one complete KV page
    c.schedule.prefill_decode_interval=0;c.schedule.max_prefill_tokens=64;c.schedule.enable_metrics=true;
    auto owned=std::make_unique<Worker>(injected_features);auto& worker=*owned;SchedulerLoop loop(std::move(owned),c);
    auto submit=[&](std::string rid,std::uint32_t first,std::int64_t count){scheduler_ipc::TokenizedGenerateReqInput r;
      r.request_id=std::move(rid);r.prompt_token_ids={first,20,21,22};r.sampling.temperature=0;r.sampling.max_new_tokens=count;r.sampling.ignore_eos=true;
      if(injected_features)r.prompt_token_ids.insert(r.prompt_token_ids.end(),{23,24,25,26});
      require(loop.submit(r),"submit refused");};
    submit("a",10,12);submit("b",11,12);std::size_t finished=0;std::uint64_t epoch=0;
    auto run=[&](std::size_t until){for(int step=0;step<128 && finished<until;++step){auto r=loop.execute_epoch({++epoch,{}},[](auto,auto){});
      if(r.output)for(const auto& reason:r.output->finish_reasons)if(reason){
        if(reason->kind!=scheduler_ipc::FinishReasonKind::Length)std::cerr<<"finish kind="<<static_cast<int>(reason->kind)<<" message="<<reason->message<<'\n';
        require(reason->kind==scheduler_ipc::FinishReasonKind::Length,"request fault");++finished;}}
      require(finished==until,"requests did not finish");};
    run(2);submit("recovery",12,4);run(3);
    for(int i=0;i<3;++i)(void)loop.execute_epoch({++epoch,{}},[](auto,auto){});
    require(releases==1 && dropped>0 && seeds>=4 && worker.drained() && loop.flush_cache(),"release/readmit/drain/reuse incomplete");
    // The first verify's KV row: headroom extends it past the draft reserve.
    if(!headroom)unpadded_rows[injected_features]=first_verify_row;
    else if(first_verify_row<=unpadded_rows[injected_features]){
      std::cerr<<"first_verify_row="<<first_verify_row<<" without headroom "<<unpadded_rows[injected_features]<<'\n';
      throw std::logic_error("verify headroom pages not allocated");}
    std::cout<<"prefill_features="<<(injected_features?"model-injected":"full-rows")<<" headroom_pages="<<headroom<<" first_verify_row="<<first_verify_row<<" actual loop retraction="<<releases<<" discarded_rows="<<dropped<<" seeds="<<seeds<<" recovery=pass\n";
    }
    launches=releases=dropped=seeds=0;denying=injected=false;
    SchedulerLoopConfig c;c.model_directory=model;c.device=-1;c.max_sequence_length=128;c.chunked_prefill_size=64;c.schedule.prefill_decode_interval=0;
    SchedulerLoop strict(std::make_unique<Worker>(false,true),c);
    scheduler_ipc::TokenizedGenerateReqInput bad;bad.request_id="bad-full";bad.prompt_token_ids={10,11,12,13};
    bad.sampling.temperature=0;bad.sampling.max_new_tokens=4;bad.sampling.ignore_eos=true;require(strict.submit(bad),"negative submit refused");
    bool refused=false;
    for(std::uint64_t epoch=1;epoch<16 && !refused;++epoch){auto result=strict.execute_epoch({epoch,{}},[](auto,auto){});
      if(result.output)for(const auto& reason:result.output->finish_reasons)if(reason)
        refused=reason->kind==scheduler_ipc::FinishReasonKind::Error && reason->message.find("speculative prefill did not return target hidden states")!=std::string::npos;}
    require(refused,"FullRows accepted truncated target hidden rows");
    std::cout<<"FullRows truncated feature rejection PASS\n";
    for(bool overlap:{false,true}){
      launches=releases=dropped=seeds=0;denying=false;injected=true;
      SchedulerLoopConfig config;config.model_directory=model;config.device=-1;
      config.max_sequence_length=128;config.chunked_prefill_size=64;
      config.schedule.prefill_decode_interval=0;config.schedule.disable_overlap_schedule=!overlap;
      SchedulerLoop penalties(std::make_unique<Worker>(false,false,true,overlap),config);
      scheduler_ipc::TokenizedGenerateReqInput request;request.request_id="penalty";
      request.prompt_token_ids={10,20,21,22};request.sampling.temperature=0;
      request.sampling.max_new_tokens=12;request.sampling.ignore_eos=true;request.sampling.frequency_penalty=0.25;
      require(penalties.submit(request),"penalty submit refused");bool finished=false;
      for(std::uint64_t epoch=1;epoch<32 && !finished;++epoch){
        auto result=penalties.execute_epoch({epoch,{}},[](auto,auto){});
        if(result.output)for(const auto& reason:result.output->finish_reasons)if(reason){
          if(reason->kind!=scheduler_ipc::FinishReasonKind::Length)std::cerr<<reason->message<<'\n';
          require(reason->kind==scheduler_ipc::FinishReasonKind::Length,"penalty snapshot regression");finished=true;}
      }
      require(finished && launches>=10,"penalty snapshot coverage incomplete");
      std::cout<<"step penalty host token overlap="<<overlap<<" PASS\n";
    }
    // No leftover speculative round: with two tokens per verify, the round
    // that may end every row is collected before the next launch and its
    // finish runs no riders-only step (two launches, no discarded row). A
    // penalized row keeps the overlap, which reads the host tokens one round
    // late: a third, discarded launch.
    for(bool penalty:{false,true}){
      launches=releases=dropped=seeds=0;denying=false;injected=true;
      SchedulerLoopConfig config;config.model_directory=model;config.device=-1;
      config.max_sequence_length=128;config.chunked_prefill_size=64;config.schedule.prefill_decode_interval=0;
      SchedulerLoop leftover(std::make_unique<Worker>(false,false,false,true,true),config);
      scheduler_ipc::TokenizedGenerateReqInput request;request.request_id="leftover";
      request.prompt_token_ids={10,20,21,22};request.sampling.temperature=0;
      request.sampling.max_new_tokens=5;request.sampling.ignore_eos=true;
      if(penalty)request.sampling.frequency_penalty=0.25;
      require(leftover.submit(request),"leftover submit refused");std::size_t tokens=0;bool finished=false;
      std::uint64_t epoch=1;
      for(;epoch<32 && !finished;++epoch){
        auto result=leftover.execute_epoch({epoch,{}},[](auto,auto){});
        if(result.output){
          for(const auto& ids:result.output->output_token_ids)tokens+=ids.size();
          for(const auto& reason:result.output->finish_reasons)if(reason){
            require(reason->kind==scheduler_ipc::FinishReasonKind::Length,"leftover finish kind");finished=true;}}
      }
      for(int i=0;i<3;++i)(void)leftover.execute_epoch({epoch++,{}},[](auto,auto){});
      if(!finished || tokens!=5 || launches!=(penalty?3U:2U) || dropped!=(penalty?1U:0U) || !leftover.is_fully_idle()){
        std::cerr<<"penalty="<<penalty<<" finished="<<finished<<" tokens="<<tokens<<" launches="<<launches<<" dropped="<<dropped<<'\n';
        throw std::logic_error("leftover speculative round");}
      std::cout<<"leftover round penalty="<<penalty<<" launches="<<launches<<" PASS\n";
    }
    // A request finishing by length holds its KV until the result of its last
    // step is processed, after the next batch is planned. Once armed, the pool
    // is full until that release: the next round of "long" neither overlaps
    // nor retracts or aborts it, and runs once the release is processed.
    struct Arrival{const char* rid;std::uint32_t max_new;std::uint64_t epoch;};
    const auto finishing_release=[&](const char* name,std::vector<Arrival> arrivals,
                                     const std::function<bool()>& arm,std::size_t expected_seeds){
      launches=releases=dropped=seeds=prefills=0;denying=false;injected=true;
      full_armed=full_seen=full_released=full_insert=false;
      SchedulerLoopConfig config;config.model_directory=model;config.device=-1;
      config.max_sequence_length=128;config.chunked_prefill_size=64;config.schedule.prefill_decode_interval=0;
      // One-token pages: every round of "long" needs new KV.
      auto owned=std::make_unique<Worker>(false,false,false,true,false,1);auto& worker=*owned;
      SchedulerLoop loop(std::move(owned),config);
      std::map<std::string,std::size_t> tokens;
      std::size_t finished=0;std::uint64_t epoch=1;
      for(;epoch<64 && finished<arrivals.size();++epoch){
        for(const auto& arrival:arrivals){
          if(arrival.epoch!=epoch)continue;
          scheduler_ipc::TokenizedGenerateReqInput request;request.request_id=arrival.rid;
          request.prompt_token_ids={10,20,21,22};request.sampling.temperature=0;
          request.sampling.max_new_tokens=arrival.max_new;request.sampling.ignore_eos=true;
          require(loop.submit(request),"finishing-release submit refused");}
        full_armed=arm();
        auto result=loop.execute_epoch({epoch,{}},[](auto,auto){});
        if(!result.output)continue;
        for(std::size_t row=0;row<result.output->request_ids.size();++row){
          tokens[result.output->request_ids[row]]+=result.output->output_token_ids[row].size();
          if(const auto& reason=result.output->finish_reasons[row]){
            if(reason->kind!=scheduler_ipc::FinishReasonKind::Length)
              std::cerr<<result.output->request_ids[row]<<" finish kind="<<static_cast<int>(reason->kind)
                       <<" message="<<reason->message<<'\n';
            require(reason->kind==scheduler_ipc::FinishReasonKind::Length,"finishing-release request fault");
            ++finished;}}
      }
      for(int i=0;i<3;++i)(void)loop.execute_epoch({epoch++,{}},[](auto,auto){});
      full_armed=false;
      bool complete=finished==arrivals.size();
      for(const auto& arrival:arrivals)complete=complete && tokens[arrival.rid]==arrival.max_new;
      if(!complete || !full_seen || !full_released || !full_insert ||
         (expected_seeds && seeds!=expected_seeds) || !worker.drained() || !loop.is_fully_idle()){
        std::cerr<<name<<": finished="<<finished<<" full_seen="<<full_seen<<" full_released="<<full_released
                 <<" finish_release="<<full_insert<<" seeds="<<seeds<<'\n';
        throw std::logic_error("finishing-release round");}
      std::cout<<"finishing release before next round ("<<name<<") launches="<<launches<<" PASS\n";
    };
    // "short" finishes in round 2 (one token from its prefill, one per round);
    // armed from the epoch after round 2 launched.
    finishing_release("verify",{{"long",8,1},{"short",3,1}},[]{return launches>=2;},2);
    // "one" (one output token) finishes with its prefill, launched while "long"
    // decodes; armed from the epoch after that prefill launched.
    finishing_release("prefill",{{"long",8,1},{"one",1,4}},[]{return prefills>=2;},0);
  }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}
