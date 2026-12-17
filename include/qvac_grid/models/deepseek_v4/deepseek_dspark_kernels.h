#pragma once
#include "qvac_grid/kernels/grammar_ops.h"
#include "qvac_grid/models/deepseek_v4/deepseek_aot_ops.h"
#include "qvac_grid/speculative/dspark_worker.h"

namespace qvac_grid {
// DeepSeek's packaged DSpark operators behind the shared DSparkWorker kernel
// contract (DSparkWorkerV2's Markov step, softmax and verifiers).
class DeepseekDSparkKernels final : public DSparkKernelOps {
 public:
  explicit DeepseekDSparkKernels(DeepseekAotOps& ops):ops_(ops){}
  at::Tensor markov_step(const DSparkMarkovStep& x) const override {
    DeepseekAotOps::MarkovSampleStepArgs args;
    args.base_logits=x.base_logits;args.bias=x.bias;args.temperatures=x.temperatures;
    args.key=x.key;args.offset=x.offset;args.step=x.step;args.vocab_start=x.vocab_start;
    args.gather_logits=x.gather_logits;args.gather_stacked=x.gather_stacked;args.logits_out=x.logits_out;
    args.step_dtype=at::kFloat;args.has_sampled_rows=true;
    return ops_.markov_sample_step(args);
  }
  at::Tensor dspark_softmax_temp(const at::Tensor& x,const at::Tensor& t,std::int64_t n) override {return ops_.dspark_softmax_temp(x,t,n);}
  void apply_grammar_bitmask(at::Tensor& x,const at::Tensor& mask) override {apply_token_bitmask_inplace(x,mask,ops_.kernels());}
  DSparkVerifyResult greedy(const at::Tensor& ids,const at::Tensor& logits,const at::Tensor& prefix,const Sync& sync,const at::Tensor& predict) override {
    return result(ops_.dspark_verify_greedy(ids,logits,prefix,sync,predict));
  }
  DSparkVerifyResult sampled(const at::Tensor& ids,const at::Tensor& p,const at::Tensor& q,const at::Tensor& prefix,
      const at::Tensor& u,const at::Tensor& final,const Sync& sync) override {
    return result(ops_.dspark_verify_sampled_probs(ids,p,q,prefix,u,final,sync));
  }
  DSparkVerifyResult mixed(const at::Tensor& ids,const at::Tensor& logits,const at::Tensor& p,const at::Tensor& q,
      const at::Tensor& prefix,const at::Tensor& mask,const at::Tensor& u,const at::Tensor& final,const Sync& sync,const at::Tensor& predict) override {
    return result(ops_.dspark_verify_mixed_probs(ids,logits,p,q,prefix,mask,u,final,sync,predict));
  }
 private:
  static DSparkVerifyResult result(DeepseekDsparkVerifyAotOutput x) {
    return {std::move(x.target_predict),std::move(x.correct_len),std::move(x.bonus),
        std::move(x.cap_trim_lens),std::move(x.commit_lens),std::move(x.new_seq_lens),std::move(x.out_tokens)};
  }
  DeepseekAotOps& ops_;
};
}
