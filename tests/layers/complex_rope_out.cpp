#include "qvac_grid/layers/rotary_embedding.h"
#include "qvac_grid/layers/attention/attention_head_padding.h"
#include "qvac_grid/models/deepseek_v4/deepseek_aot_ops.h"
#include "qvac_grid/layers/logits_processor.h"
#include <ATen/cuda/CUDAGraph.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAFunctions.h>
#include <cstdlib>
#include <iostream>

using namespace qvac_grid;
namespace {
void check(bool ok,const char* what) {if(!ok)throw std::runtime_error(what);}
}
int main() {
  const char* path=std::getenv("QVAC_GRID_TEST_DEEPSEEK_V41_PACKAGE");
  if(!path || !*path || c10::cuda::device_count()==0)return 77;
  try {
    c10::cuda::CUDAGuard guard(0);
    auto package=std::make_shared<AotKernelPackage>(
        KernelManifest::from_file(std::filesystem::path(path)/"manifest.json"),path);
    PackageKernels kernels(package,0);DeepseekAotOps ops(*package,0);
    const auto bf=at::TensorOptions().device(at::kCUDA).dtype(at::kBFloat16);
    auto stream=c10::cuda::getStreamFromPool();c10::cuda::CUDAStreamGuard streams(stream);
    auto angles=at::randn({16384,32},bf.dtype(at::kFloat));
    auto freqs=at::stack({angles.cos(),angles.sin()},-1).flatten(1);
    for(auto rows:{1,4,8,33})for(bool norm:{false,true}) {
      // Both input and output have padded row strides, including unused heads.
      auto q=at::randn({rows,16,512},bf).narrow(1,0,8);
      auto pos=at::arange(rows,bf.dtype(at::kLong))+8192;
      AttentionHeadPadding padding;
      auto out=padding.output(q,64),real=out.narrow(1,0,q.size(1));
      auto launch=[&] {complex_rope_out(kernels,q,real,freqs,pos,norm?std::optional<double>{1e-6}:std::nullopt);};
      auto verify=[&] {
        at::Tensor expected;
        if(norm)expected=ops.q_norm_rope(q.contiguous(),freqs,pos,1e-6);
        else {
          expected=q.clone();ops.rope_inplace(expected.narrow(2,448,64),freqs,pos,false);
        }
        check(at::equal(real,expected),"fused rotary output differs from pinned operation");
        check(at::count_nonzero(out.narrow(1,8,56)).item<int>()==0,"padded heads changed");
        check(padding.query(real,64).data_ptr()==out.data_ptr(),"padding did not reuse output");
      };
      launch();verify();
      at::cuda::CUDAGraph graph;graph.capture_begin();launch();graph.capture_end();
      for(auto offset:{0,8191}) {q.normal_();pos.copy_(at::arange(rows,pos.options())+offset);graph.replay();verify();}
    }
    // The shared logits processor must consume a narrowed reusable gather
    // buffer without changing any value or depending on the next gather.
    for(auto dtype:{at::kBFloat16,at::kHalf})for(auto rows:{1,4,8}) {
      auto gathered=at::randn({rows,137},bf.dtype(dtype));
      LogitsProcessor processor({.vocab_size=129},&kernels);
      auto run=[&] {return processor._get_logits(gathered,{[&](const at::Tensor&){return gathered;}});};
      auto expected=gathered.narrow(1,0,129).to(at::kFloat);
      auto output=run();check(at::equal(output,expected),"strided logits cast differs");
      LogitsProcessor capped({.vocab_size=129,.final_logit_softcapping=3.0},&kernels);
      auto fused=capped._get_logits(gathered,{[&](const at::Tensor&){return gathered;}});
      auto separate=capped._get_logits(expected,{[&](const at::Tensor&){return expected.clone();}});
      check(at::equal(fused,separate),"fused logits cast/softcap differs");
      at::cuda::CUDAGraph graph;graph.capture_begin();output=run();graph.capture_end();
      gathered.normal_();expected=gathered.narrow(1,0,129).to(at::kFloat);graph.replay();
      check(at::equal(output,expected),"captured strided logits cast differs");
      gathered.zero_();check(at::equal(output,expected),"next gather overwrote owning logits");
    }
    std::cout<<"complex rotary padded output and strided logits capture pass\n";
  }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}
