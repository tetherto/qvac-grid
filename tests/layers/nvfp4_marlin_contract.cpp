#include "qvac_grid/layers/moe/quant_methods.h"
#include "qvac_grid/layers/quantization/nvfp4_marlin.h"
#include <iostream>
using namespace qvac_grid;
namespace {
void require(bool yes, const char* msg) { if (!yes) throw std::runtime_error(msg); }
}
int main() {
  try {
    constexpr int64_t e=3, h=128, i=64;
    MoeRunnerConfig c;
    c.num_experts=c.num_local_experts=e; c.hidden_size=h;
    c.intermediate_size_per_partition=i; c.top_k=2; c.swiglu_limit=10.;
    c.num_fused_shared_experts=1; c.routed_scaling_factor=2.5;
    auto weights = [] {
      return Nvfp4MoeWeights{at::zeros({e,2*i,h/2},at::kByte),at::zeros({e,h,i/2},at::kByte),
          at::ones({e,2*i,h/16}).to(at::kFloat8_e4m3fn),at::ones({e,h,i/16}).to(at::kFloat8_e4m3fn),
          at::tensor({.125f,.125f,.25f,.25f,.5f,.5f}).view({e,2}),
          at::tensor({.0625f,.125f,.25f}),at::ones({e,2}),at::ones({e})};
    };
    int gemms=0, sums=0, repacks=0;
    MarlinMoeKernels k;
    k.marlin_repack = [&](const at::Tensor& w,int64_t sk,int64_t sn) {
      ++repacks; require(w.scalar_type()==at::kInt,"repack packed units");
      return at::zeros({sk/16,sn*2},at::kInt);
    };
    k.moe_align_single_token=[](const at::Tensor&,int64_t,at::Tensor& s,at::Tensor& eids,at::Tensor& count) {
      s.zero_();eids.zero_();count.fill_(2);
    };
    k.moe_align_block_size=[](const at::Tensor&,int64_t,int64_t,at::Tensor&,at::Tensor&,at::Tensor&,at::Tensor&,bool,bool,bool) {};
    k.marlin_moe_gemm=[&](const MarlinMoeGemmCall& call) {
      ++gemms;
      require(call.use_atomic_add && call.use_fp32_reduce && !call.c_tmp.numel(),"atomic reduction selection");
      require(call.group_size==16 && call.num_groups==call.size_k/16,"NVFP4 group size");
      require(call.global_scale.sizes()==at::IntArrayRef{e},"per-expert global scales");
      const bool down=call.mul_topk_weights;
      const auto raw=down ? at::tensor({.0625f,.125f,.25f}) : at::tensor({.125f,.25f,.5f});
      require(at::equal(call.global_scale,nvfp4_marlin_process_global_scale(raw.to(at::kBFloat16))),"global scale conversion");
      require(call.zero_inactive_output==down && call.top_k==(down?1:2),"GEMM route weighting/order");
      call.c.fill_(down?3:2);
    };
    k.silu_and_mul_with_activation_rounding=[](const at::Tensor&,at::Tensor& y,double limit) {
      require(limit==10.,"clamp forwarded"); y.fill_(1);
    };
    k.moe_sum_reduce=[&](const at::Tensor& x,double scale) {
      ++sums; require(scale==2.5,"scaling belongs to final sum"); return (x.to(at::kFloat).sum(1)*scale).to(x.scalar_type());
    };
    FusedMoE layer(c,std::make_unique<ModelOptNvFp4FusedMoEMethod>(weights(),k,at::kBFloat16,132,true));
    require(layer.omitted_resident_bytes()==0,"resident parameters must not be charged twice");
    require(!layer.w13_blockscale_swizzled.defined() && !layer.w2_blockscale_swizzled.defined(),
        "T Marlin must not allocate unused swizzled block scales");
    layer.process_weights_after_loading();
    require(!layer.w13_blockscale_swizzled.defined() && !layer.w2_blockscale_swizzled.defined(),
        "T Marlin preparation must leave unused swizzles absent");
    require(repacks==2*e,"each expert repacked once per projection");
    require(layer.workspace.scalar_type()==at::kInt && layer.workspace.numel()==132*4 &&
        layer.workspace.eq(0).all().item<bool>(),"preparation retains the device-sized Marlin workspace");
    auto x=at::ones({1,h},at::kBFloat16);
    auto y=layer.forward(x,{at::ones({1,2}),at::tensor({0,2},at::kInt).view({1,2}),{}});
    require(gemms==2 && sums==1 && y.eq(15).all().item<bool>(),"shared FusedMoE runner lifecycle");

    // The second EP rank stores three experts and receives global router IDs.
    // Expert parallelism prepares the packed prefill kernels; without a prefill
    // forward context the runner takes the expanded alignment.
    int packed_prepared = 0;
    k.prepare_packed_prefill = [&](const MoeRunnerConfig&) { ++packed_prepared; };
    k.packed_sum = [](const at::Tensor&, const at::Tensor&, const at::Tensor&, double, const at::Tensor&) {
      throw std::runtime_error("decode must not pack expert rows");
    };
    auto partitioned = c;
    partitioned.num_experts = 2 * e;
    partitioned.num_fused_shared_experts = 0;
    at::Tensor aligned_ids;
    auto align = k.moe_align_single_token;
    k.moe_align_single_token = [&](const at::Tensor& ids, int64_t block, at::Tensor& sorted,
                                   at::Tensor& expert_ids, at::Tensor& count) {
      aligned_ids = ids;
      align(ids, block, sorted, expert_ids, count);
    };
    auto mapping = at::tensor({-1, -1, -1, 0, 1, 2}, at::kInt);
    FusedMoE owner(partitioned, std::make_unique<ModelOptNvFp4FusedMoEMethod>(
        weights(), k, at::kBFloat16, 132, true), mapping);
    owner.process_weights_after_loading();
    auto global_ids = at::tensor({5, 1}, at::kInt).view({1, 2});
    owner.forward(x, {at::ones({1, 2}), global_ids, {}});
    require(at::equal(aligned_ids, at::tensor({2, -1}, at::kInt).view({1, 2})),
            "Marlin alignment must receive local IDs and drop foreign routes");
    require(repacks == 4 * e, "EP rank must repack only its local experts");
    require(packed_prepared == 1, "EP rank must prepare the packed prefill kernels once");

    // Without a clamp limit fused_marlin_moe applies silu_and_mul's fast-math
    // kernel, and the rounded clamp kernel is not required.
    auto unclamped = c;
    unclamped.swiglu_limit.reset();
    int fast = 0;
    auto plain_kernels = k;
    plain_kernels.silu_and_mul_with_activation_rounding = nullptr;
    plain_kernels.silu_and_mul = [&](const at::Tensor&, at::Tensor& y) { ++fast; y.fill_(1); };
    FusedMoE plain(unclamped, std::make_unique<ModelOptNvFp4FusedMoEMethod>(
        weights(), plain_kernels, at::kBFloat16, 132, true));
    plain.process_weights_after_loading();
    auto unclamped_y = plain.forward(x, {at::ones({1, 2}), at::tensor({0, 2}, at::kInt).view({1, 2}), {}});
    require(fast == 1 && unclamped_y.eq(15).all().item<bool>(),
            "no clamp limit must use the fast-math silu_and_mul");
    bool missing_fast = false;
    try {
      auto rounded_only = k;
      rounded_only.silu_and_mul = nullptr;
      FusedMoE invalid(unclamped, std::make_unique<ModelOptNvFp4FusedMoEMethod>(
          weights(), rounded_only, at::kBFloat16, 132, true));
    } catch (const std::invalid_argument&) { missing_fast = true; }
    require(missing_fast, "no clamp limit requires the fast-math activation kernel");
    bool rejected=false;
    try { auto bad=weights();bad.s2=at::ones({e,h,i/32}).to(at::kFloat8_e4m3fn);
      FusedMoE invalid(c,std::make_unique<ModelOptNvFp4FusedMoEMethod>(std::move(bad),k,at::kBFloat16,132,true)); }
    catch(const std::invalid_argument&) {rejected=true;}
    require(rejected,"MXFP4 scale layout cannot enter NVFP4 method");
    std::cout<<"PASS NVFP4 per-expert scale/layout/atomic/activation/combination contracts\n";
  } catch(const std::exception& error) {std::cerr<<error.what()<<'\n';return 1;}
}
