// Linked only into the Linux test worker. Production binaries have no fault
// injection. Deny one allocator capacity interval after real decode growth;
// the unmodified scheduler must drain, retract, release and readmit a request.
#include "qvac_grid/mem_cache/hybrid_prefix_cache.h"
#include "qvac_grid/models/deepseek_v4/deepseek_aot_ops.h"
#include "qvac_grid/sampling/sampler.h"
#include <ATen/ATen.h>
#include <algorithm>
#include <iostream>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <unistd.h>

using namespace qvac_grid;
namespace {
HybridPrefixCache* cache{};
HybridCacheRequest* victim{};
std::optional<std::int64_t> initial_available;
at::Tensor noise_counter, first_draw;
std::int64_t noise_at_release{};
std::size_t draws{}, draws_at_release{};
bool denying{}, released{}, readmitted{}, rng_continued{}, draw_continued{};
std::size_t capacity_calls{},delegated_calls{},denied_calls{},real_releases{},readmissions{};
void log(std::string value) {
  value="RETRACTION_FIXTURE "+value+'\n';
  if(::write(STDERR_FILENO,value.data(),value.size())!=static_cast<ssize_t>(value.size()))
    throw std::runtime_error("fixture log write failed");
}
void event(const char* name) {
  log("{\"pid\":"+std::to_string(getpid())+",\"event\":\""+name+"\"}");
}
}

extern "C" bool real_capacity(HybridPrefixCache*,std::int64_t)
    asm("__real__ZN9qvac_grid17HybridPrefixCache21check_decode_capacityEl");
extern "C" bool wrap_capacity(HybridPrefixCache* self,std::int64_t tokens)
    asm("__wrap__ZN9qvac_grid17HybridPrefixCache21check_decode_capacityEl");
extern "C" bool wrap_capacity(HybridPrefixCache* self,std::int64_t tokens) {
  ++capacity_calls;
  if(!cache)cache=self;
  if(cache!=self)throw std::logic_error("fixture expected one scheduler cache");
  if(!initial_available)initial_available=self->available_kv();
  // A page crossing after initial admission proves this is not an empty or
  // prefill-only slot reset. The workload keeps two sampled grammar rows live.
  if(!denying && !released && draws>=4 &&
      self->available_kv()<=*initial_available-2*self->config().page_size) {
    denying=true;event("capacity_denied_after_decode_growth");
  }
  if(denying){++denied_calls;return false;}
  if(released && readmitted && !rng_continued && noise_counter.defined()) {
    const auto current=noise_counter.item<std::int64_t>();
    if(current<noise_at_release)throw std::logic_error("Markov counter reset on retraction");
    if(current>noise_at_release) {
      rng_continued=true;
      log("{\"pid\":"+std::to_string(getpid())+",\"event\":\"markov_counter_continued\",\"offset\":"+std::to_string(current)+"}");
    }
  }
  ++delegated_calls;
  return real_capacity(self,tokens);
}

extern "C" std::optional<std::int32_t> real_release(HybridPrefixCache*, HybridCacheRequest&,
    const std::vector<std::int64_t>&, bool, bool)
    asm("__real__ZN9qvac_grid17HybridPrefixCache7releaseERNS_18HybridCacheRequestERKSt6vectorIlSaIlEEbb");
extern "C" std::optional<std::int32_t> wrap_release(HybridPrefixCache*, HybridCacheRequest&,
    const std::vector<std::int64_t>&, bool, bool)
    asm("__wrap__ZN9qvac_grid17HybridPrefixCache7releaseERNS_18HybridCacheRequestERKSt6vectorIlSaIlEEbb");
extern "C" std::optional<std::int32_t> wrap_release(HybridPrefixCache* self, HybridCacheRequest& row,
    const std::vector<std::int64_t>& key, bool insert, bool retain_working_slot) {
  const bool injected=denying && !insert;
  if(injected) {
    if(released || row.decode_batch_idx<=0 || !noise_counter.defined() || draws<4)
      throw std::logic_error("fixture did not reach a live speculative request");
    noise_at_release=noise_counter.item<std::int64_t>();draws_at_release=draws;
    if(noise_at_release<=0)throw std::logic_error("fixture has no serving Markov draws");
    victim=&row;
    std::ostringstream message;
    message << "{\"pid\":" << getpid()
      << ",\"event\":\"real_release\",\"committed\":" << row.kv_committed_len
      << ",\"decode_batches\":" << row.decode_batch_idx
      << ",\"markov_offset\":" << noise_at_release
      << ",\"uniform_calls\":" << draws << "}";log(message.str());
  }
  auto slot = real_release(self, row, key, insert, retain_working_slot);
  if(injected) {
    if(row.holds_kv || !row.kv.empty())throw std::logic_error("retracted KV was not released");
    denying=false;released=true;++real_releases;event("real_release_cleared_kv");
  }
  return slot;
}

extern "C" void real_admit(HybridPrefixCache*,HybridCacheRequest&)
    asm("__real__ZN9qvac_grid17HybridPrefixCache5admitERNS_18HybridCacheRequestE");
extern "C" void wrap_admit(HybridPrefixCache*,HybridCacheRequest&)
    asm("__wrap__ZN9qvac_grid17HybridPrefixCache5admitERNS_18HybridCacheRequestE");
extern "C" void wrap_admit(HybridPrefixCache* self,HybridCacheRequest& row) {
  real_admit(self,row);
  if(released && &row==victim && !readmitted) {
    readmitted=true;++readmissions;
    std::ostringstream message;
    message << "{\"pid\":" << getpid() << ",\"event\":\"same_request_readmitted\",\"capacity_calls\":"
      << capacity_calls << ",\"delegated_calls\":" << delegated_calls << ",\"denied_calls\":" << denied_calls
      << ",\"real_releases\":" << real_releases << ",\"readmissions\":" << readmissions << "}";
    log(message.str());
  }
}

extern "C" at::Tensor real_markov(const DeepseekAotOps*,const DeepseekAotOps::MarkovSampleStepArgs&)
    asm("__real__ZNK9qvac_grid14DeepseekAotOps18markov_sample_stepERKNS0_20MarkovSampleStepArgsE");
extern "C" at::Tensor wrap_markov(const DeepseekAotOps*,const DeepseekAotOps::MarkovSampleStepArgs&)
    asm("__wrap__ZNK9qvac_grid14DeepseekAotOps18markov_sample_stepERKNS0_20MarkovSampleStepArgsE");
extern "C" at::Tensor wrap_markov(const DeepseekAotOps* self,const DeepseekAotOps::MarkovSampleStepArgs& args) {
  // Retain the actual device counter while capture builds the normal graph.
  // No host read, reset or extra GPU operation is inserted into capture.
  if(!noise_counter.defined())noise_counter=args.offset;
  return real_markov(self,args);
}

extern "C" at::Tensor real_uniform(Sampler*,at::IntArrayRef)
    asm("__real__ZN9qvac_grid7Sampler7uniformEN3c108ArrayRefIlEE");
extern "C" at::Tensor wrap_uniform(Sampler*,at::IntArrayRef)
    asm("__wrap__ZN9qvac_grid7Sampler7uniformEN3c108ArrayRefIlEE");
extern "C" at::Tensor wrap_uniform(Sampler* self,at::IntArrayRef sizes) {
  auto value=real_uniform(self,sizes);++draws;
  if(!first_draw.defined())first_draw=value.flatten().narrow(0,0,std::min<std::int64_t>(5,value.numel())).clone();
  if(released && readmitted && !draw_continued && draws>draws_at_release) {
    const auto n=std::min(first_draw.numel(),value.numel());
    if(at::equal(first_draw.narrow(0,0,n),value.flatten().narrow(0,0,n)))
      throw std::logic_error("sampled verify draws restarted after retraction");
    draw_continued=true;event("sampled_verify_draws_continued");
  }
  return value;
}
