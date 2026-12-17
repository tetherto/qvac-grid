#include "qvac_grid/models/deepseek_v4/deepseek_v4_hyperconnection.h"
#include "qvac_grid/model_loader/torch_checkpoint.h"
#include <iostream>
#include <fstream>
#include <vector>
#include <ATen/cuda/CUDAEvent.h>
#include <ATen/cuda/CUDAGraph.h>
#include <c10/cuda/CUDAGuard.h>
using namespace qvac_grid;
int main(int argc,char** argv) {
  if (argc!=4 && argc!=5) return 77;
  try {
    c10::cuda::CUDAStreamGuard stream_guard(c10::cuda::getStreamFromPool());
    const bool streams=argc==5 && std::string_view(argv[4])=="--streams";
    auto package=std::make_shared<AotKernelPackage>(KernelManifest::from_file(argv[2]),argv[3]);
    PackageKernels kernels(package,0); DeepseekAotOps ops(*package,0);
    TorchCheckpoint input(argv[1]);
    auto get=[&](const std::string& key){return input.view(key).cuda();};
    if(argc==5 && !streams) {
      DeepseekHyperconnectionParams p;
      std::ifstream metadata(std::filesystem::path(argv[1])/"shape.txt");
      metadata>>p.hc_mult>>p.hidden_size>>p.rms_norm_eps>>p.hc_eps>>p.sinkhorn_iters;
      p.post_mult_value=2.0;
      if(!metadata) throw std::runtime_error("invalid HC fixture shape");
      DeepseekV4Hyperconnection hc(kernels,ops,get("fn"),get("scale"),get("base"),get("norm"),p,true,true,true);
      std::ifstream cases(std::filesystem::path(argv[1])/"cases.txt");
      std::string key; int checked=0,failed=0;
      while(cases>>key) {
        key+='.';
        auto compare=[&](const std::string& name,const at::Tensor& value) {
          auto expected=input.view(key+name),actual=value.cpu();
          const bool exact=at::equal(actual.contiguous().view(at::kByte),expected.contiguous().view(at::kByte));
          std::cout<<key<<name<<" exact="<<exact<<" max_abs="
                   <<(actual.to(at::kFloat)-expected.to(at::kFloat)).abs().max().item<float>()<<'\n';
          ++checked;failed+=!exact;
        };
        auto x=get(key+"x");
        auto stats=hc.mix_stats(x);
        compare("pre",stats.pre);compare("post",stats.post);compare("comb",stats.combine);
        auto pre=input.contains(key+"previous") ? get(key+"previous") : at::Tensor{};
        compare("input",hc.combine({x,pre}));
        // Post receives the reference coefficients too: no component chains.
        DeepseekHcTriplet reference{get(key+"pre"),get(key+"post"),get(key+"comb")};
        compare("residual",hc.post(get(key+"y"),x,reference).residual);
        if(input.contains(key+"final"))
          compare("final",deepseek_hc_final_norm(kernels,ops,
              {get(key+"final_residual"),get(key+"final_pre")},get("final_norm"),p.rms_norm_eps));
      }
      return checked && !failed ? 0 : 1;
    }
    DeepseekHyperconnectionParams p{.hc_mult=4,.hidden_size=5120,.rms_norm_eps=1e-20,.hc_eps=1e-6,.post_mult_value=2.0,.sinkhorn_iters=20};
    DeepseekV4Hyperconnection hc(kernels,ops,get("fn"),get("scale"),get("base"),get("norm"),p,true,true,true);
    int checks=0;
    // Stream rows cover the package's decode and target-verify envelopes.
    const auto row_counts=streams?std::vector<int>{1,2,8,31,32,49,64,65,96,97,128,256,512}
                                 :std::vector<int>{1,2,8,31,32,49,64,65,96,97,128,4096};
    for (auto rows:row_counts) {
      const auto& policy=hc.stats_stream_policy();
      if(streams && !policy.allows(ForwardMode::DECODE,rows) &&
         !policy.allows(ForwardMode::TARGET_VERIFY,rows))continue;
      const auto key=std::to_string(rows)+".";
      const auto x=get(key+"x"), y=get(key+"y");
      const auto compare=[&](const std::string& name,const at::Tensor& value) {
        if (!at::equal(value.cpu().view(at::kByte),input.view(key+name).view(at::kByte)))
          throw std::runtime_error("HC mismatch: "+key+name);
        ++checks;
      };
      DeepseekHcTriplet stats;
      if(streams) {
        const auto main=c10::cuda::getCurrentCUDAStream(),side=c10::cuda::getStreamFromPool();
        at::cuda::CUDAEvent fork,done;fork.record(main);fork.block(side);
        stats=hc.mix_stats(x,side);done.record(side);done.block(main);
      } else stats=hc.mix_stats(x);
      compare("pre",stats.pre); compare("post",stats.post); compare("comb",stats.combine);
      compare("first",hc.combine({x,{}}));
      auto state=hc.post(y,x,stats); compare("updated",state.residual);
      compare("next",hc.combine(state));
      compare("final",deepseek_hc_final_norm(kernels,ops,state,get("norm"),p.rms_norm_eps));
      at::cuda::CUDAGraph graph;
      at::Tensor combined;
      graph.capture_begin();
      state=hc.post(y,x,stats);combined=hc.combine(state);
      graph.capture_end();
      graph.replay();compare("updated",state.residual);compare("next",combined);
      x.copy_(get(key+"replay.x"));y.copy_(get(key+"replay.y"));
      stats.pre.copy_(get(key+"replay.pre"));stats.post.copy_(get(key+"replay.post"));
      stats.combine.copy_(get(key+"replay.comb"));
      graph.replay();compare("replay.updated",state.residual);compare("replay.next",combined);
    }
    for (auto h:streams?std::vector<int>{}:std::vector<int>{256,4096}) {
      const auto key="cache."+std::to_string(h)+".";
      auto shape=p; shape.hidden_size=h;
      auto out=ops.mhc_kernels()->post(get(key+"y"),get(key+"x"),get(key+"p"),get(key+"c"),shape,1);
      if (!at::equal(out.cpu().view(at::kByte),input.view(key+"out").view(at::kByte)))
        throw std::runtime_error("HC module cache shape collision");
      ++checks;
    }
    if(streams && checks==0)throw std::runtime_error("package has no HC stats-stream capability");
    std::cout << checks << " byte-identical hyperconnection outputs\n";
  } catch(const std::exception& e) {std::cerr<<e.what()<<'\n';return 1;}
}
