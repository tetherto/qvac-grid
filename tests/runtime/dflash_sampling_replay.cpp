#include "qvac_grid/speculative/dflash_worker_v2.h"
#include "qvac_grid/kernels/reject_sampling.h"
#include "qvac_grid/kernels/package_kernels.h"
#include "qvac_grid/model_loader/safetensors.h"
#include <ATen/cuda/CUDAGraph.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAFunctions.h>
#include <cstring>
#include <iostream>

using namespace qvac_grid;
namespace {
struct Fixture {
  SafetensorsFile file;
  explicit Fixture(const std::filesystem::path& p) : file(p) {}
  at::Tensor get(const std::string& name, bool host = false) const {
    const auto& info = file.tensor(name);
    auto dtype = info.dtype == "F32" ? at::kFloat : info.dtype == "BF16" ? at::kBFloat16 :
        info.dtype == "F16" ? at::kHalf : info.dtype == "I32" ? at::kInt : at::kLong;
    auto t = at::empty(info.shape, at::TensorOptions().dtype(dtype));
    const auto data = file.data(name);
    if (data.size() != t.nbytes()) throw std::runtime_error("Fixture dtype mismatch");
    std::memcpy(t.data_ptr(), data.data(), data.size());
    return host ? t : t.to(at::Device(at::kCUDA, 0));
  }
};
void check_equal(const at::Tensor& a, const at::Tensor& b, const std::string& label) {
  if (a.scalar_type() != b.scalar_type() || a.sizes() != b.sizes() || !at::equal(a, b))
    throw std::runtime_error(label + " differs from T");
}
struct Model final : DFlashModelHooks {
  std::size_t context_layer_count() const override { return 0; }
  const DFlashContextAttention& context_attention(std::size_t) const override { throw std::logic_error("unused"); }
  at::Tensor project_target_hidden(const at::Tensor&) const override { throw std::logic_error("unused"); }
};
}
int main(int argc, char** argv) {
  if (argc != 3) return 2;
  if (!c10::cuda::device_count()) return 77;
  try {
    c10::cuda::CUDAGuard guard(0);
    const at::Device device(at::kCUDA,0);
    const std::filesystem::path manifest(argv[1]);
    auto package=std::make_shared<AotKernelPackage>(KernelManifest::from_file(manifest),manifest.parent_path());
    PackageKernels kernels(package,0);
    Model model; KVLayerView view; KVLayerRouter router(view,{});
    int comparisons=0; bool cold_checked=false;
    for (const auto& entry:std::filesystem::directory_iterator(argv[2])) {
      Fixture f(entry.path()/"0.safetensors");
      auto config=f.get("config",true);
      bool block=config[0].item<bool>(), expected_split=config[1].item<bool>();
      const bool plain = config.numel() > 2 && config[2].item<bool>();
      std::unique_ptr<Sampler> sampler;
      if (plain) sampler = std::make_unique<Sampler>(kernels, device,
          config[3].item<std::int64_t>(), SamplingBackend::kFlashInfer);
      auto c=f.get("candidates"), p=f.get("target"), u=f.get("uniforms");
      auto candidates=at::stack({c,c},-1).select(-1,0);
      auto probs=at::stack({p,p},-1).select(-1,0);
      auto uniforms=at::stack({u,u},-1).select(-1,0);
      auto final=f.get("final"), ids=f.get("ids"), q=f.get("q");
      auto bs=c.size(0), width=c.size(1), vocab=p.size(2);
      auto dense=at::zeros({bs,width-1,vocab},p.options());
      ChainSamplingInput input{at::full({bs*width},-1,c.options().dtype(at::kInt)),
          at::full({bs,width},-1,c.options().dtype(at::kInt)),
          at::full({bs},-1,c.options().dtype(at::kInt)),candidates,
          at::arange(bs*width,c.options()).view({bs,width}),uniforms,final,probs,dense};
      auto stage=[&](const Fixture& fixture) {
        candidates.copy_(fixture.get("candidates")); probs.copy_(fixture.get("target"));
        uniforms.copy_(fixture.get("uniforms")); final.copy_(fixture.get("final"));
        ids.copy_(fixture.get("ids")); q.copy_(fixture.get("q"));
        dense.zero_().scatter_(-1,ids,q);
        input.predicts.fill_(-1); input.accept_index.fill_(-1); input.accept_token_num.fill_(-1);
      };
      auto check=[&](const Fixture& fixture) {
        check_equal(input.predicts,fixture.get("predict"),"chain predictions");
        check_equal(input.accept_index,fixture.get("index"),"chain indices");
        check_equal(input.accept_token_num,fixture.get("length"),"chain acceptance");
        ++comparisons;
      };
      DFlashWorkerV2 worker(kernels,model,router,device,0,std::nullopt,1,width);
      auto logits=at::empty({bs*width,vocab},p.options());
      auto worker_check=[&](const Fixture& fixture) {
        int syncs=0;
        auto accepted=worker.accept_block_selector(candidates,logits,ids,q,
            DFlashSelectorSamplingKernelInput{probs,uniforms,final,block},
            [&](at::Tensor& t) {
              check_equal(t,fixture.get(syncs==0?"length":"bonus"),"pre-commit TP publication");
              ++syncs;
            });
        TORCH_CHECK(syncs==2,"missing sampled TP publications");
        check_equal(accepted.accept_len,fixture.get("length"),"worker accept");
        check_equal(accepted.bonus,fixture.get("bonus"),"worker bonus");
        check_equal(accepted.commit_lens,fixture.get("length")+1,"worker commits");
        auto lengths=fixture.get("length");
        auto tokens=at::zeros_like(candidates);
        tokens.slice(1,0,width-1).copy_(candidates.slice(1,1));
        for (std::int64_t row=0;row<bs;++row) {
          auto n=lengths[row].item<std::int32_t>();
          tokens[row][n].copy_(accepted.bonus[row]);
        }
        check_equal(accepted.out_tokens,tokens,"worker committed block");
        TORCH_CHECK(!accepted.new_seq_lens.defined(),"sampled lengths published too early");
        ++comparisons;
      };
      for (int version=0;version<3;++version) {
        Fixture fixture(entry.path()/(std::to_string(version)+".safetensors")); stage(fixture);
        TORCH_CHECK(chain_speculative_sampling(kernels,input,block)==expected_split,"dispatch differs from T");
        check(fixture); worker_check(fixture);
        if (plain) {
          auto raw = fixture.get("logits");
          auto logits_view = at::stack({raw, raw}, -1).select(-1, 0);
          auto temperatures = fixture.get("temperatures");
          check_equal(sampler->speculative_plain_target_probs(logits_view, temperatures, width),
              fixture.get("target"), "plain FlashInfer target probabilities");
          SpeculativeVerifySamplingInfo sampling;
          sampling.temperatures = temperatures; sampling.need_top_k = false;
          int syncs = 0;
          auto sampled = worker.accept_block_selector_sampled(candidates, logits_view,
              ids, q, sampling, *sampler, block, [&](at::Tensor& tensor) {
                check_equal(tensor, fixture.get(syncs++ == 0 ? "length" : "bonus"), "plain TP sync");
              });
          TORCH_CHECK(syncs == 2, "plain selector missed TP publications");
          check_equal(sampled.accept_len, fixture.get("length"), "plain accept");
          check_equal(sampled.bonus, fixture.get("bonus"), "plain bonus");
          check_equal(sampled.commit_lens, fixture.get("length") + 1, "plain commits");
          check_equal(sampler->uniform({7}), fixture.get("next_uniforms"), "plain RNG advancement");
          ++comparisons;
        }
      }
      C10_CUDA_CHECK(cudaDeviceSynchronize());
      auto stream=c10::cuda::getStreamFromPool(); c10::cuda::CUDAStreamGuard sg(stream);
      stage(f);
      if (expected_split && !cold_checked) {
        // Warm the classic specialization without creating split scratch on
        // this stream. A cold capture must use the classic fallback.
        launch_speculative_sampling_classic(kernels,input);
        auto predicts=input.predicts.clone(), indices=input.accept_index.clone(), lengths=input.accept_token_num.clone();
        input.predicts.fill_(-1); input.accept_index.fill_(-1); input.accept_token_num.fill_(-1);
        at::cuda::CUDAGraph cold; cold.capture_begin();
        bool split=chain_speculative_sampling(kernels,input); cold.capture_end();
        TORCH_CHECK(!split,"cold graph created uninitialized split scratch");
        cold.replay();
        check_equal(input.predicts,predicts,"cold-capture predictions");
        check_equal(input.accept_index,indices,"cold-capture indices");
        check_equal(input.accept_token_num,lengths,"cold-capture lengths");
        cold_checked=true;
      }
      chain_speculative_sampling(kernels,input,block); // warm this stream
      at::cuda::CUDAGraph graph; graph.capture_begin();
      bool split=chain_speculative_sampling(kernels,input,block); graph.capture_end();
      TORCH_CHECK(split==expected_split,"warm graph changed T dispatch");
      for (int version=0;version<3;++version) {
        Fixture fixture(entry.path()/(std::to_string(version)+".safetensors")); stage(fixture);
        graph.replay(); check(fixture);
      }
      if (plain) {
        auto raw = f.get("logits"), temperatures = f.get("temperatures");
        auto logits_view = at::stack({raw, raw}, -1).select(-1, 0);
        (void)sampler->speculative_plain_target_probs(logits_view, temperatures, width);
        at::Tensor probabilities;
        at::cuda::CUDAGraph probability_graph;
        probability_graph.capture_begin();
        probabilities = sampler->speculative_plain_target_probs(logits_view, temperatures, width);
        probability_graph.capture_end();
        for (int version=0; version<3; ++version) {
          Fixture fixture(entry.path()/(std::to_string(version)+".safetensors"));
          logits_view.copy_(fixture.get("logits"));
          temperatures.copy_(fixture.get("temperatures"));
          probability_graph.replay();
          check_equal(probabilities, fixture.get("target"), "plain graph probability replay");
          ++comparisons;
        }
      }
    }
    TORCH_CHECK(cold_checked,"missing cold split-capture case");
    std::cout<<comparisons<<" chain/selector eager and graph comparisons PASS\n";
  } catch (const std::exception& e) {std::cerr<<e.what()<<'\n';return 1;}
}
