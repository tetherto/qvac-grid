#include "qvac_grid/entrypoints/server_args.h"
#include <filesystem>
#include <fstream>
#include <iostream>
#include <unistd.h>
using namespace qvac_grid;
int main() {
  const auto root=std::filesystem::current_path()/("glm-lazy-defaults-"+std::to_string(getpid()));
  std::filesystem::create_directories(root/"catalog");
  struct Cleanup { std::filesystem::path path; ~Cleanup(){std::filesystem::remove_all(path);} } cleanup{root};
  try {
    std::ofstream(root/"config.json") << R"({"architectures":["Glm5NextForConditionalGeneration"],"model_type":"glm5_next","text_config":{"hidden_size":64,"num_attention_heads":8,"num_hidden_layers":8,"vocab_size":128,"max_position_embeddings":4096,"index_kpool":2,"linear_num_heads":8,"linear_head_dim":16,"linear_conv_kernel_dim":3}})";
    const auto make=[&] { ServerArgs a; a.model_path=root; a.artifact_directory=root; a.model_defaults_dir=root/"catalog"; return a; };
    auto a=make();
    bool rejected=false;
    try { resolve_server_args(a); } catch(const std::invalid_argument& e) {
      if(std::string(e.what()).find("extra_buffer_lazy is not implemented")==std::string::npos) throw;
      rejected=true;
    }
    if(!rejected) throw std::runtime_error("automatic lazy default was not selected");
    a=make(); a.disable_radix_cache=true; resolve_server_args(a);
    if(a.mamba_full_memory_ratio!=0.25) throw std::runtime_error("upstream ratio mismatch");
    a=make(); a.disable_overlap_schedule=true; resolve_server_args(a);
    if(a.mamba_radix_cache_strategy!="extra_buffer") throw std::runtime_error("overlap-disabled override eligibility mismatch");
    std::ofstream(root/"catalog/fixture.json") << R"({"schema_version":1,"entries":[{"id":"synthetic","architecture":"Glm5NextForConditionalGeneration","values":{"--mamba-radix-cache-strategy":"extra_buffer","--mamba-full-memory-ratio":0.6},"reason":"CPU precedence fixture"}]})";
    a=make(); resolve_server_args(a);
    if(a.mamba_full_memory_ratio!=0.6 || a.mamba_radix_cache_strategy!="extra_buffer") throw std::runtime_error("catalog precedence mismatch");
    a=make(); a.mamba_full_memory_ratio=0.4; a.mamba_radix_cache_strategy="extra_buffer";
    a.explicit_server_options={"--mamba-full-memory-ratio","--mamba-radix-cache-strategy"}; resolve_server_args(a);
    if(a.mamba_full_memory_ratio!=0.4 || !a.applied_model_defaults.object().empty()) throw std::runtime_error("explicit precedence mismatch");
    a=make(); a.disable_model_defaults=true;
    rejected=false;
    try { resolve_server_args(a); } catch(const std::invalid_argument& e) {
      if(std::string(e.what()).find("extra_buffer_lazy is not implemented")==std::string::npos) throw;
      rejected=true;
    }
    if(!rejected) throw std::runtime_error("catalog disable removed upstream provider");
    a=make(); a.mamba_scheduler_strategy="extra_buffer"; resolve_server_args(a);
    if(a.mamba_radix_cache_strategy!="extra_buffer") throw std::runtime_error("legacy explicit alias lost");
    a=make(); a.mamba_radix_cache_strategy="extra_buffer_lazy";
    a.explicit_server_options={"--mamba-radix-cache-strategy"};
    rejected=false;
    try { resolve_server_args(a); } catch(const std::invalid_argument& e) {
      if(std::string(e.what()).find("extra_buffer_lazy is not implemented")==std::string::npos) throw;
      rejected=true;
    }
    if(!rejected) throw std::runtime_error("explicit lazy strategy accepted");
    std::cout << "GLM upstream provider/catalog/explicit defaults and lazy rejection pass\n";
  } catch(const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
