#include "qvac_grid/managers/overlap_utils.h"
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAFunctions.h>
#include <filesystem>
#include <cmath>
#include <iostream>

using namespace qvac_grid;
namespace {
template<class F> void rejects(F&& f) {
  bool rejected=false;try {f();} catch(const std::logic_error&) {rejected=true;}
  if (!rejected) throw std::runtime_error("invalid decode lifecycle was accepted");
}
void tokens(const std::vector<SampledToken>& actual,std::vector<std::int64_t> expected) {
  if (actual.size()!=expected.size()) throw std::runtime_error("sample count differs");
  for (std::size_t i=0;i<expected.size();++i)
    if (actual[i].token_id!=expected[i]) throw std::runtime_error("wrong relayed sample");
}
}
int main(int argc,char** argv) {
  if (!c10::cuda::device_count() || argc!=2 || !std::filesystem::exists(argv[1])) return 77;
  try {
    c10::cuda::CUDAGuard guard(0);const at::Device device(at::kCUDA,0);
    const std::filesystem::path manifest(argv[1]);
    auto package=std::make_shared<AotKernelPackage>(KernelManifest::from_file(manifest),manifest.parent_path());
    PackageKernels kernels(package,0);
    Sampler sampler(kernels,device,19,SamplingBackend::kPyTorch);
    OverlapDecodeRelay relay(device,5,sampler);
    ResolvedSamplingParameters params;params.top_k=1;
    std::vector<SamplingRow> sampling_rows(2);for (auto& row:sampling_rows) row.params=&params;
    SamplingBatchInfo sampling(sampling_rows,64,device,nullptr,false);
    auto logits=at::empty({2,64},at::TensorOptions().device(device).dtype(at::kFloat));
    auto forward=[&](ForwardBatch& batch) {
      if (batch.seq_lens_sum!=batch.seq_lens_cpu[0]+batch.seq_lens_cpu[1])
        throw std::runtime_error("decode metadata differs");
      logits.fill_(-100);logits.scatter_(1,(batch.input_ids+1).unsqueeze(1),100);
      ModelRunnerOutput output;output.logits_output.next_token_logits=logits;return output;
    };
    const std::vector<std::int64_t> a{1,2},b{2,1},c{1,3},positions{8,13};
    const std::vector<std::int64_t> seeds{10,20},continued{-1,-1},mixed{-1,30},tracks{-1,4};
    auto first=relay.launch(a,positions,seeds,tracks,&sampling,forward);
    auto second=relay.launch(b,positions,continued,{},nullptr,forward);
    rejects([&]{relay.collect(second);});
    rejects([&]{relay.launch(c,positions,mixed,{},nullptr,forward);});
    tokens(relay.collect(first),{11,21});
    relay.sample(second,sampling);
    rejects([&]{relay.sample(second,sampling);});
    auto third=relay.launch(c,positions,mixed,{},&sampling,forward);
    rejects([&]{relay.collect(first);});
    tokens(relay.collect(second),{22,12});tokens(relay.collect(third),{13,31});
    rejects([&]{relay.collect(third);});
    // A prefill's uncollected device sample enters through the FutureMap.
    DecodeInput input;
    input.token_ids=at::tensor(std::vector<std::int64_t>{40,50},at::kLong).to(device);
    auto host=at::full({2},-1,at::TensorOptions().dtype(at::kLong).pinned_memory(true));
    input.host_token_ids={host.narrow(0,0,1),host.narrow(0,1,1)};
    rejects([&]{relay.launch(a,positions,mixed,{},nullptr,forward,&input);});
    auto fourth=relay.launch(a,positions,continued,{},&sampling,forward,&input);
    if (!fourth.input) throw std::runtime_error("device decode input was not retained");
    if (!host.eq(-1).all().item<bool>())
      throw std::runtime_error("decode collected its prefill's host inputs");
    // Prefill collection happens after the first decode launch. The retained
    // views must see it without reseeding or changing that decode's inputs.
    host.copy_(at::tensor(std::vector<std::int64_t>{40,50},at::kLong));
    if (fourth.input->host_token_ids[1].item<std::int64_t>()!=50)
      throw std::runtime_error("decode lost its pending prefill host view");
    tokens(relay.collect(fourth),{41,51});
    auto fifth=relay.launch(b,positions,continued,{},&sampling,forward);
    tokens(relay.collect(fifth),{52,42});
    // Under Confidential Computing torch reports pinned host memory as not
    // pinned; the reusable output must not depend on Tensor::is_pinned().
    auto direct=logits.clone();
    auto direct_pending=sampler.launch(direct,sampling,at::empty({2},at::kLong),nullptr);
    tokens(sampler.collect(*direct_pending),{52,42});
    // AsyncD2HCopyWorker (Confidential Computing): the readback runs on the
    // worker's thread and stream; collect waits for it; failures surface.
    AsyncD2HCopyWorker worker(device);
    auto offloaded=logits.clone();
    auto async_pending=sampler.launch(offloaded,sampling,at::empty({2},at::kLong),nullptr,&worker);
    if (!async_pending->copy_done || async_pending->ready_event)
      throw std::runtime_error("worker readback did not replace the ready event");
    tokens(sampler.collect(*async_pending),{52,42});
    auto failed=worker.submit([]{throw std::runtime_error("copy failure");});
    bool surfaced=false;try {failed->synchronize();} catch(const std::runtime_error&) {surfaced=true;}
    if (!surfaced || !failed->query()) throw std::runtime_error("worker copy failure was not surfaced");
    // SGLANG_FORCE_CONFIDENTIAL_COMPUTE parses as a boolean.
    if (parse_confidential_compute_override(nullptr) || parse_confidential_compute_override("") ||
        !*parse_confidential_compute_override("Yes") || *parse_confidential_compute_override("0"))
      throw std::runtime_error("confidential compute override parse differs");
    bool invalid=false;try {(void)parse_confidential_compute_override("maybe");} catch(const std::invalid_argument&) {invalid=true;}
    if (!invalid) throw std::runtime_error("invalid confidential compute override was accepted");
    // Readback outlives producer temporaries and forward-stream reuse. Keep
    // several results in flight, including top-logprob allocations, then
    // collect in reverse order from another stream.
    params.return_logprobs=true;params.top_logprobs=2;
    for (auto* copy_worker : {static_cast<AsyncD2HCopyWorker*>(nullptr), &worker}) {
    std::vector<std::unique_ptr<Sampler::Pending>> pending;
    for (int i=0;i<8;++i) {
      c10::cuda::CUDAStreamGuard producer(c10::cuda::getStreamFromPool(false,0));
      SamplingBatchInfo info(sampling_rows,64,device,nullptr,false);
      auto transient=at::zeros({2,64},logits.options());
      transient.select(1,i+1).fill_(4);
      transient.select(1,i+2).fill_(2);
      pending.push_back(sampler.launch(transient,info,{},nullptr,copy_worker));
      // Recycle allocations on the producer without retaining logits or any
      // device logprob/top-k source until collection.
      transient.fill_(-99);
      for (int j=0;j<8;++j) (void)at::full({2,64},-77,logits.options());
    }
    const auto expected_logprob=4-std::log(std::exp(4.)+std::exp(2.)+62);
    for (int i=7;i>=0;--i) {
      auto result=sampler.collect(*pending[i]);
      tokens(result,{i+1,i+1});
      for (const auto& row:result) {
        if (!row.logprob || std::abs(*row.logprob-expected_logprob)>1e-5 ||
            row.top_logprobs.size()!=2 || row.top_logprobs[0].first!=i+1 ||
            row.top_logprobs[1].first!=i+2 ||
            std::abs(row.top_logprobs[0].second-expected_logprob)>1e-5 ||
            std::abs(row.top_logprobs[1].second-(expected_logprob-2))>1e-5)
          throw std::runtime_error("cross-stream sampler readback was overwritten");
      }
    }
    }
    std::cout<<"PASS: two in-flight forwards, graph-output reuse, reordered/mixed seeds, delayed sample, stale tickets, device prefill inputs, unreported-pinned host output, async D2H worker"
             <<(is_confidential_compute()?" (relay on worker)":"")<<"\n";
  } catch(const std::exception& e) {std::cerr<<e.what()<<'\n';return 1;}
}
