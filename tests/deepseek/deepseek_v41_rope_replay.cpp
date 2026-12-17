#include "qvac_grid/models/deepseek_v41/deepseek_v41_attention.h"
#include "qvac_grid/models/deepseek_v4/deepseek_v4_attention.h"
#include "qvac_grid/model_loader/torch_checkpoint.h"
#include "qvac_grid/layers/rotary_embedding.h"
#include <iostream>
using namespace qvac_grid;
int main(int argc,char** argv) {
  if(argc!=2)return 77;
  try {
    TorchCheckpoint fixture(argv[1]);
    int checks=0;
    for(int compressed:{0,1}) {
      DeepseekV4ModelConfig c;
      c.compress_ratios={compressed};c.qk_rope_head_dim=64;c.max_position_embeddings=4096;
      c.rope_theta=10000;c.compress_rope_theta=1000000;
      c.rope_scaling_factor=16;c.rope_scaling_beta_fast=32;c.rope_scaling_beta_slow=1;
      c.rope_scaling_original_max_position_embeddings=4096;
      c.rope_scaling=json::parse(R"({"mscale":1,"mscale_all_dim":1})");
      const at::Device device(at::kCUDA,0);
      auto actual=deepseek_v41_precompute_freqs(c,0,device).cpu();
      if(!at::equal(actual,fixture.view(std::to_string(compressed))))
        throw std::runtime_error("device RoPE differs from upstream");
      auto scaling=c.rope_scaling.object();
      scaling["rope_type"]=json::Value(std::string("complex"));
      scaling["factor"]=json::Value(16.0);
      scaling["beta_fast"]=json::Value(32.0);
      scaling["beta_slow"]=json::Value(1.0);
      scaling["original_max_position_embeddings"]=json::Value(std::int64_t(compressed ? 4096 : 0));
      RotaryEmbeddingOptions o{.head_size=64,.rotary_dim=64,.max_position=4096,
          .base=compressed ? 1000000.0 : 10000.0,.is_neox_style=false,
          .rope_scaling=json::Value(std::move(scaling)),.device=device};
      auto tables=std::dynamic_pointer_cast<ComplexRotaryEmbedding>(get_rope(o));
      if(!tables || !tables->freqs_cis.is_cuda() ||
         tables->freqs_cis.scalar_type()!=at::kComplexFloat ||
         tables->freqs_cis.storage().data()!=tables->cos_sin_cache.storage().data() ||
         tables->freqs_cis.storage().nbytes()!=4096*64*sizeof(float) ||
         get_rope(o)!=tables)
        throw std::runtime_error("resident complex RoPE storage differs from upstream");
      // The separate get_rope_wrapper real cache is NPU-only and not resident
      // here; its formula stays exact for the models that use it.
      auto real_options=o;
      if(compressed) {
        auto real_scaling=o.rope_scaling.object();
        real_scaling["rope_type"]=json::Value(std::string("deepseek_yarn"));
        real_options.rope_scaling=json::Value(std::move(real_scaling));
      } else {
        real_options.rope_scaling={};
      }
      auto real=get_rope(real_options);
      if(!real || !real->cos_sin_cache.is_cuda() ||
         !at::equal(real->cos_sin_cache.cpu(),fixture.view("real."+std::to_string(compressed))))
        throw std::runtime_error("real RoPE cache differs from upstream get_rope_wrapper");
      // Invalidating the complex storage must rebuild the shared entry.
      tables->cos_sin_cache=at::empty({0});
      tables->freqs_cis=at::empty({0});
      if(get_rope(o)==tables)
        throw std::runtime_error("dead complex RoPE cache retained");
      ++checks;
    }
    std::cout<<checks<<" exact CUDA complex RoPE tables, real-cache formula, storage and cache lifetime\n";
  }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}
