#include "qvac_grid/models/deepseek_v4/deepseek_v4_hc_projection_policy.h"
#include <cstdint>
#include <stdexcept>
#include <fstream>
#include <sstream>
#include <iostream>
using namespace qvac_grid;
// Compares the packaged mhc_projection_policy with SGLang's HC projection row dispatch.
// Without a policy, the package uses Hopper's dispatch.
int main(int argc,char** argv) {
  try {
    if(argc<2)return 77;
    std::ifstream file(argv[1]);
    if(!file)return 77;
    std::ostringstream text;text<<file.rdbuf();
    const std::string pin="999a6fa3dc7cb4f9e10d7be8fab9ce5853ae2d4d";
    using Backend=DeepseekHcProjectionPolicy::Backend;
    const auto backend=[](const DeepseekHcProjectionPolicy& p,std::int64_t rows)->int {
      const auto* r=p.select(rows);return r ? static_cast<int>(r->backend) : -1;
    };
    const auto policy=deepseek_parse_hc_projection_policy(text.str(),pin);
    const auto tf32=static_cast<int>(Backend::deepgemm_tf32),bf16=static_cast<int>(Backend::bf16x3);
    // SM103: plain below 32, bf16x3 (64 slices, BLOCK_M 64) to 256, DeepGEMM TF32
    // to 4095, bf16x3 to 65536, then TF32.
    if(!policy.plain_fused_sinkhorn || !policy.fused_combine_all_rows || backend(policy,31)!=-1 ||
       backend(policy,32)!=bf16 || policy.select(32)->block_m!=64 || policy.select(32)->slices!=64 ||
       backend(policy,256)!=bf16 || policy.select(256)->slices!=64 || backend(policy,257)!=tf32 ||
       backend(policy,4095)!=tf32 || backend(policy,4096)!=bf16 || policy.select(4096)->block_m!=128 ||
       backend(policy,65536)!=bf16 || backend(policy,65537)!=tf32 || backend(policy,1<<20)!=tf32)
      throw std::runtime_error("packaged HC projection rows differ from the expected row dispatch");
    const auto hopper=DeepseekHcProjectionPolicy::hopper();
    if(hopper.plain_fused_sinkhorn || hopper.fused_combine_all_rows || backend(hopper,31)!=-1 || backend(hopper,32)!=bf16 ||
       hopper.select(4095)->block_m!=64 || hopper.select(4096)->block_m!=128 ||
       backend(hopper,65537)!=-1 || hopper.uses(Backend::deepgemm_tf32))
      throw std::runtime_error("Hopper HC projection dispatch differs");
    int refused=0;
    try{(void)deepseek_parse_hc_projection_policy(text.str(),"other-pin");}catch(const std::exception&){++refused;}
    for(const auto invalid:{
          R"({"format_version":1,"upstream_commit":"999a6fa3dc7cb4f9e10d7be8fab9ce5853ae2d4d","plain_fused_sinkhorn":true,"ranges":[{"backend":"unknown","min_rows":32}]})",
          R"({"format_version":1,"upstream_commit":"999a6fa3dc7cb4f9e10d7be8fab9ce5853ae2d4d","plain_fused_sinkhorn":true,"ranges":[{"backend":"deepgemm_tf32_hc_prenorm","min_rows":32},{"backend":"deepgemm_tf32_hc_prenorm","min_rows":64}]})",
          R"({"format_version":1,"upstream_commit":"999a6fa3dc7cb4f9e10d7be8fab9ce5853ae2d4d","plain_fused_sinkhorn":false,"ranges":[{"backend":"hc_mix_stats_bf16x3","min_rows":16,"max_rows":64,"block_m":64}]})",
          R"({"format_version":1,"upstream_commit":"999a6fa3dc7cb4f9e10d7be8fab9ce5853ae2d4d","plain_fused_sinkhorn":true,"ranges":[{"backend":"hc_mix_stats_bf16x3","min_rows":32,"max_rows":256,"block_m":64,"slices":32}]})"})
      try{(void)deepseek_parse_hc_projection_policy(invalid,pin);}catch(const std::exception&){++refused;}
    if(refused!=5)throw std::runtime_error("invalid HC projection policy was accepted");
    // The SM100 policy uses 64 bf16x3 slices and BLOCK_M 64 up to 256 rows.
    const auto decode=deepseek_parse_hc_projection_policy(
        R"({"format_version":1,"upstream_commit":"999a6fa3dc7cb4f9e10d7be8fab9ce5853ae2d4d","plain_fused_sinkhorn":true,"ranges":[{"backend":"hc_mix_stats_bf16x3","min_rows":32,"max_rows":256,"block_m":64,"slices":64},{"backend":"deepgemm_tf32_hc_prenorm","min_rows":257}]})",pin);
    if(backend(decode,256)!=bf16 || decode.fused_combine_all_rows || decode.select(256)->slices!=64 || backend(decode,257)!=tf32 ||
       policy.select(4096)->slices!=16)
      throw std::runtime_error("HC projection slices differ");
    std::cout<<"PASS HC projection rows (package and Hopper default), decode-grid slices and five policy refusals\n";
  }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}
