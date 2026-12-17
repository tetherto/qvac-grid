#pragma once
#include "qvac_grid/model_executor/model_adapter.h"
#include "qvac_grid/layers/attention/linear_attn_backend.h"
#include "qvac_grid/models/glm5_next/glm5_next_config.h"

namespace qvac_grid {
// CUDA-free geometry and device-policy resolution. KVCacheConfigurator
// profiles resident weights, DSA/index/tails and KDA state before a
// scheduler is constructed.
struct Glm5NextRuntimeConfig {
  std::int64_t context_length = 0, page_size = 0, index_page_size = 0;
  std::int64_t local_attention_heads = 0, local_linear_heads = 0;
  std::int64_t linear_head_dim = 0, convolution_length = 0;
  std::int64_t mamba_track_interval = 0;
  std::vector<std::int64_t> dsa_layers, kda_layers;
  std::string kv_dtype = "bfloat16";
  std::string dsa_prefill_backend = "flashmla_sparse", dsa_decode_backend = "fa3";
  std::string pooled_tail_backend = "fa3";
  std::string fp4_gemm_backend = "marlin", moe_runner_backend = "marlin";
  std::string linear_prefill_backend = "triton", linear_decode_backend = "triton";
  std::string linear_verify_backend = "triton";
  bool mamba_extra_buffer = true;
  std::int64_t speculative_width = 0;
  std::int64_t replayssm_spec_cache_len = 0;
  // DFLASH: the verify width is the external draft's block; no NEXTN draft.
  bool external_draft = false;
};
// `speculative`: a speculative algorithm is configured. SM10x speculative
// serving then defaults --linear-attn-verify-backend to nv_cutedsl.
[[nodiscard]] LinearAttnBackends resolve_glm5_next_kda_backends(
    const Glm5NextConfig&, const RuntimeBackendArgs&, int device_major, int device_minor,
    bool speculative = false);
void validate_glm5_next_backend_args(const RuntimeBackendArgs&);
// The KV page size the checkpoint's DSA index pool forces.
[[nodiscard]] std::int64_t glm5_next_page_size(const Glm5NextConfig&);
[[nodiscard]] Glm5NextRuntimeConfig resolve_glm5_next_runtime_config(
    const Glm5NextConfig&, const ModelRuntimeContext&);
// Called at the rank's device boundary, before weights or pools are built.
void resolve_glm5_next_device_config(Glm5NextRuntimeConfig&, const Glm5NextConfig&,
    const RuntimeBackendArgs&, int device_major, int device_minor);
std::unique_ptr<TpModelWorker> make_glm5_next_rank_worker(
    const SchedulerProcessArguments&, std::shared_ptr<FlashinferAllreduceRendezvous>);
}  // namespace qvac_grid
