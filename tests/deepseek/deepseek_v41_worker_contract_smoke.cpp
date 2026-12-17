#include "qvac_grid/models/deepseek_v41/deepseek_v41_model_adapter.h"
#include "qvac_grid/entrypoints/server_args.h"
#include <iostream>
#include <algorithm>
#include "qvac_grid/model_executor/serving_model_adapter.h"
using namespace qvac_grid;
int main() {
 try {
  auto entries=deepseek_v41_model_adapter_entries();
  if(entries.size()!=1)throw std::runtime_error("V4.1 target registry entries");
  auto adapter=entries[0].construct();
  if(adapter->default_tensor_parallel_size()!=8 || !adapter->has_draft_model() ||
     !adapter->sizes_kv_cache_from_memory() || !adapter->rank_worker_factory())
    throw std::runtime_error("V4.1 target/draft worker contract");
  RuntimeBackendArgs args;args.moe_runner_backend="marlin";adapter->validate_backend_args(args);
  adapter->validate_backend_args(ServerArgs{});
  args.enforce_disable_flashinfer_allreduce_fusion=true;adapter->validate_backend_args(args);
  args.moe_runner_backend="flashinfer_mxfp4";
  adapter->validate_backend_args(args);
  args.moe_runner_backend="triton";
  bool rejected=false;
  try { adapter->validate_backend_args(args); }catch(const std::invalid_argument&) {rejected=true;}
  if(!rejected)throw std::runtime_error("unsupported MoE runner accepted");
  auto serving=make_serving_model_adapter("DeepseekV41ForCausalLM");
  serving->validate_parsers("", "");
  serving->validate_parsers("deepseek-v41", "deepseekv41");
  rejected=false;
  try { serving->validate_parsers("deepseek-v41", "deepseekv4"); }catch(const std::invalid_argument&) {rejected=true;}
  if(!rejected)throw std::runtime_error("mixed DeepSeek parser formats accepted");
  ServerArgs rank;
  if (!adapter->supports_fused_indexer_prefill())
    throw std::runtime_error("V4.1 adapter lacks the fused prefill scorer");
  rank.enable_fused_indexer_prefill = true;
  rank.model_path="checkpoint";rank.manifest="manifest.json";rank.tp_size=8;
  rank.context_length=1024;rank.max_total_tokens=4096;rank.max_running_requests=4;
  rank.disable_custom_all_reduce=true;rank.enforce_disable_flashinfer_allreduce_fusion=true;
  rank.moe_runner_backend="marlin";
  rank.disable_cuda_graph=true;rank.disable_overlap_schedule=true;
  rank.schedule_policy="lpm";rank.random_seed=1234;
  const auto restored=deserialize_server_args(serialize_server_args(rank));
  if(restored.model_path!=rank.model_path || restored.manifest!=rank.manifest ||
     restored.tp_size!=8 || restored.context_length!=1024 ||
     restored.max_total_tokens!=4096 || restored.max_running_requests!=4 ||
     restored.moe_runner_backend!="marlin" || !restored.enable_fused_indexer_prefill ||
     !restored.disable_custom_all_reduce || !restored.enforce_disable_flashinfer_allreduce_fusion ||
     !restored.disable_cuda_graph || !restored.disable_overlap_schedule ||
     restored.schedule_policy!="lpm" || restored.random_seed!=rank.random_seed)
    throw std::runtime_error("V4.1 shared ServerArgs rank transport");
  std::cout<<"V4.1 target adapter, TP8 default, Marlin backend and rank transport pass\n";
 }catch(const std::exception& e) {std::cerr<<e.what()<<'\n';return 1;}
}
