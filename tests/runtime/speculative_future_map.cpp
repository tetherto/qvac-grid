#include "qvac_grid/speculative/speculative_future_map.h"
#include "qvac_grid/utils/confidential_compute.h"
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAFunctions.h>
#include <iostream>
#include <stdexcept>
using namespace qvac_grid;
namespace {
void require(bool b){if(!b)throw std::runtime_error("speculative future-map assertion");}
void check_equal(const at::Tensor& x,const at::Tensor& expected){require(at::equal(x.cpu(),expected));}
template<class Error,class F>void rejects(F&& f){bool rejected=false;try{f();}catch(const Error&){rejected=true;}require(rejected);}
}
int main() {
  if(c10::cuda::device_count()==0)return 77;
  try {
    c10::cuda::CUDAGuard guard(0);const at::Device device(at::kCUDA,0);
    auto ints=at::TensorOptions().device(device).dtype(at::kLong);
    SpeculativeFutureMap future(device,5,3,3);
    future.seed(1,12,at::full({1},5,ints));future.seed(2,17,at::full({1},6,ints));
    auto slots=at::tensor({1L,2L},at::kLong).to(device);
    auto padded=future.resolve(at::tensor({1L,2L,0L},at::kLong).to(device));
    check_equal(padded.seq_lens,at::tensor({12L,17L,0L}));check_equal(padded.bonus_tokens,at::tensor({5L,6L,0L}));
    const std::vector<std::int64_t> reordered_rows{2,0,1};
    auto reordered=at::tensor(reordered_rows,at::kLong).to(device);
    auto host_seed=future.resolve_for_prepare(reordered,reordered_rows,true);
    check_equal(host_seed.seq_lens_cpu,at::tensor({17L,0L,12L}));
    check_equal(host_seed.seq_lens,host_seed.seq_lens_cpu);
    require(host_seed.seq_lens_sum==29);
    auto gpu_only=future.resolve_for_prepare(slots,{},false);
    require(!gpu_only.seq_lens_cpu.defined() && !gpu_only.seq_lens_sum);
    rejects<std::invalid_argument>([&]{future.resolve_for_prepare(slots,{},true);});
    const std::vector<std::int64_t> invalid_rows{1,5};
    rejects<std::invalid_argument>([&]{future.resolve_for_prepare(slots,invalid_rows,true);});
    auto lengths=at::tensor({14L,18L},at::kLong).to(device),bonus=at::tensor({8L,9L},at::kLong).to(device);
    auto counts=at::tensor({2,1},at::kInt).to(device),tokens=at::tensor({7L,8L,0L,9L,0L,0L}).view({2,3}).to(device);
    auto logs=at::arange(6,ints.dtype(at::kFloat)).view({2,3});
    auto top=at::arange(12,ints.dtype(at::kFloat)).view({2,3,2}),top_ids=at::arange(12,ints).view({2,3,2});
    auto first=future.publish(slots,lengths,bonus,counts,tokens,logs,top,top_ids);
    // Simulate the next graph replay overwriting every borrowed output before
    // the host collects the first result. The publication owns a snapshot.
    lengths.zero_();bonus.zero_();counts.fill_(99);tokens.fill_(77);logs.fill_(-5);top.zero_();top_ids.zero_();
    auto next=future.resolve(slots);
    check_equal(next.seq_lens,at::tensor({14L,18L}));check_equal(next.bonus_tokens,at::tensor({8L,9L}));
    auto fresh=future.resolve_for_prepare(reordered,reordered_rows,true);
    check_equal(fresh.seq_lens_cpu,at::tensor({18L,0L,14L}));
    check_equal(fresh.bonus_tokens,at::tensor({9L,0L,8L}));
    require(fresh.seq_lens_sum==32);
    // A later full-table copy cannot rewrite a retained batch's host mirror.
    check_equal(host_seed.seq_lens_cpu,at::tensor({17L,0L,12L}));
    auto second=future.publish(slots,next.seq_lens+1,next.bonus_tokens+1,
        at::ones({2},ints.dtype(at::kInt)),at::full({2,3},10,ints));
    require(first!=second);
    rejects<std::logic_error>([&]{future.publish(slots,next.seq_lens,next.bonus_tokens,counts,tokens);});
    auto old=future.peek(first);
    check_equal(old.values,at::tensor({2L,7L,8L,0L,1L,9L,0L,0L}).view({2,4}));
    check_equal(old.logprobs,at::arange(6,at::kFloat).view({2,3}));
    check_equal(old.top_values,at::arange(12,at::kFloat).view({2,3,2}));check_equal(old.top_indices,at::arange(12,at::kLong).view({2,3,2}));
    future.release(first);future.release(second);
    auto third=future.publish(slots,next.seq_lens+2,next.bonus_tokens+2,
        at::ones({2},ints.dtype(at::kInt)),at::full({2,3},11,ints));
    require(third!=first);
    rejects<std::invalid_argument>([&]{future.peek(first);});
    check_equal(old.values,at::tensor({2L,7L,8L,0L,1L,9L,0L,0L}).view({2,4}));
    auto newest=future.peek(third);require(!newest.logprobs.defined());future.release(third);
    auto fourth=future.publish(slots,next.seq_lens+3,next.bonus_tokens+3,
        at::ones({2},ints.dtype(at::kInt)),at::full({2,3},12,ints),
        at::ones({2,3},ints.dtype(at::kFloat)),at::empty({2,3,0},ints.dtype(at::kFloat)),
        at::empty({2,3,0},ints));
    auto no_top=future.peek(fourth);
    require(no_top.top_values.defined() && no_top.top_values.numel()==0 && no_top.top_indices.numel()==0);
    check_equal(no_top.logprobs,at::ones({2,3},at::kFloat));future.release(fourth);
    // A short adaptive round and a full-width round can overlap without
    // changing either publication's host stride, counts or auxiliary data.
    auto short_tokens=at::tensor({21L,22L,23L,24L}).view({2,2}).to(device);
    auto short_logs=at::full({2,2},0.5,ints.dtype(at::kFloat));
    auto short_top=at::full({2,2,1},0.25,ints.dtype(at::kFloat));
    auto short_ids=at::full({2,2,1},25,ints);
    const auto short_ticket=future.publish(slots,next.seq_lens,next.bonus_tokens,
        at::full({2},2,ints.dtype(at::kInt)),short_tokens,short_logs,short_top,short_ids);
    const auto long_ticket=future.publish(slots,next.seq_lens+3,next.bonus_tokens+3,
        at::full({2},3,ints.dtype(at::kInt)),at::full({2,3},31,ints));
    short_tokens.zero_();short_logs.zero_();short_top.zero_();short_ids.zero_();
    const auto short_result=future.peek(short_ticket);
    check_equal(short_result.values,at::tensor({2L,21L,22L,0L,2L,23L,24L,0L}).view({2,4}));
    check_equal(short_result.logprobs,at::tensor({0.5F,0.5F,0.0F,0.5F,0.5F,0.0F}).view({2,3}));
    check_equal(short_result.top_values,at::tensor({0.25F,0.25F,0.0F,0.25F,0.25F,0.0F}).view({2,3,1}));
    check_equal(short_result.top_indices,at::tensor({25L,25L,0L,25L,25L,0L}).view({2,3,1}));
    check_equal(future.peek(long_ticket).values,at::tensor({3L,31L,31L,31L,3L,31L,31L,31L}).view({2,4}));
    future.release(short_ticket);future.release(long_ticket);
    rejects<std::invalid_argument>([&]{future.publish(slots,next.seq_lens,next.bonus_tokens,
        counts,at::empty({2,4},ints));});
    rejects<std::invalid_argument>([&]{future.peek(third);});
    rejects<std::invalid_argument>([&]{future.seed(0,0,at::zeros({1},ints));});
    // Under CC the copies run on the async D2H worker into pageable memory;
    // peek still waits for them.
    if(is_confidential_compute()) {
      require(!old.values.is_pinned() && !no_top.logprobs.is_pinned());
      for(int i=0;i<64;++i) {
        const auto t=future.publish(slots,next.seq_lens+i,next.bonus_tokens+i,
            at::full({2},i%3+1,ints.dtype(at::kInt)),at::full({2,3},i,ints),
            at::full({2,3},float(i),ints.dtype(at::kFloat)));
        const auto s=future.peek(t);
        check_equal(s.values.select(1,0),at::full({2},std::int64_t(i%3+1),at::kLong));
        check_equal(s.values.narrow(1,1,3),at::full({2,3},std::int64_t(i),at::kLong));
        check_equal(s.logprobs,at::full({2,3},float(i),at::kFloat));future.release(t);
      }
    }
    std::cout<<"Future seq/bonus relay, leaf-copy ownership, two in-flight results, wraparound and padding PASS"
             <<(is_confidential_compute()?" (async D2H readback)":"")<<"\n";
  } catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}
