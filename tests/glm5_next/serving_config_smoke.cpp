#include "qvac_grid/models/glm5_next/glm5_next_runtime_config.h"
#include "qvac_grid/model_executor/serving_model_adapter.h"
#include "qvac_grid/model_executor/generation_runtime.h"
#include "qvac_grid/models/glm5_next/glm5_next_memory.h"
#include "qvac_grid/models/glm5_next/glm5_next_model_adapter.h"
#include <iostream>
#include <cmath>
#include <stdexcept>

using namespace qvac_grid;
namespace {
void check(bool value, const char* message) { if (!value) throw std::runtime_error(message); }
template<class F> void rejects(F f, std::string_view message = {}) {
  try { f(); } catch (const std::exception& e) {
    check(std::string(e.what()).find(message) != std::string::npos,"rejection must name the missing contract");
    return;
  }
  throw std::runtime_error("unsupported serving configuration accepted");
}
}
int main() {
  try {
    // Deliberately unlike the released checkpoint: no TP4/45-layer geometry
    // may leak into shared scheduling, storage or config resolution.
    const auto config = Glm5NextConfig::from_json(R"({"text_config":{
      "hidden_size":64,"num_attention_heads":8,"num_hidden_layers":8,
      "vocab_size":128,"max_position_embeddings":4096,"n_routed_experts":6,
      "index_kpool":2,"index_kpool_compress":true,"index_head_dim":128,"index_topk":64,"index_n_heads":4,
      "linear_num_heads":8,"linear_head_dim":16,"linear_conv_kernel_dim":3},
      "vision_config":{"num_hidden_layers":24,"hidden_size":1024,"num_heads":16}})");
    ModelRuntimeContext context;
    context.parallel.tp_size=2; context.parallel.tp_rank=1; context.parallel.local_devices={0};
    context.backend.bf16_gemm_backend = "torch";
    // resolve_server_args resolves auto before any model reads the strategy.
    context.backend.mamba_radix_cache_strategy="auto";
    rejects([&]{resolve_glm5_next_runtime_config(config,context);},"unresolved");
    context.backend.mamba_radix_cache_strategy="extra_buffer";
    auto r=resolve_glm5_next_runtime_config(config,context);
    check(glm5_next_scheduler_options(context, r).server_args.bf16_gemm_backend == "torch",
          "shared BF16 selection survives context-to-worker arguments");
    context.backend.bf16_gemm_backend = "auto";
    auto coordinator = context;
    coordinator.parallel.local_devices = {0,1};
    coordinator.parallel.validate_coordinator();
    check(resolve_glm5_next_runtime_config(config,coordinator).local_attention_heads ==
          r.local_attention_heads, "coordinator and rank resolve the same TP geometry");
    check(r.page_size==128 && r.index_page_size==64,"pooled pages derive from config");
    check(r.local_attention_heads==4 && r.local_linear_heads==4,"heads derive from TP");
    auto attention_dp = context;
    attention_dp.parallel.attn_dp_size = 2;
    const auto dp = resolve_glm5_next_runtime_config(config, attention_dp);
    check(dp.local_attention_heads==8 && dp.local_linear_heads==8,
          "attention DP uses attention-local head counts");
    auto expert_dp = attention_dp;
    expert_dp.parallel.ep_size = 2;
    expert_dp.parallel.ep_rank = 1;
    expert_dp.backend.moe_runner_backend = "humming";
    check(resolve_glm5_next_runtime_config(config, expert_dp).local_linear_heads == dp.local_linear_heads,
          "expert parallelism preserves the attention shard");
    expert_dp.parallel.attn_dp_size = 1;
    rejects([&]{resolve_glm5_next_runtime_config(config, expert_dp);}, "requires --enable-dp-attention");
    check(KVCacheConfigurator::compute_recurrent_slot_size(glm5_next_memory_layout(config,dp)) ==
          2 * KVCacheConfigurator::compute_recurrent_slot_size(glm5_next_memory_layout(config,r)),
          "attention DP recurrent pools own the larger local head shard");
    check(r.context_length==4096 && r.linear_head_dim==16 && r.convolution_length==2,"checkpoint geometry");
    check(r.dsa_layers==std::vector<std::int64_t>({3,7}) && r.kda_layers.size()==6,"compact layer maps");
    check(r.kv_dtype=="bfloat16" && r.dsa_prefill_backend=="flashmla_sparse" &&
          r.dsa_decode_backend=="fa3" && r.pooled_tail_backend=="fa3","Hopper DSA contract");
    check(r.linear_prefill_backend=="triton" && r.linear_decode_backend=="triton" &&
          r.linear_verify_backend=="triton" && r.mamba_track_interval==128,"KDA contract");
    auto sm103 = r;
    resolve_glm5_next_device_config(sm103, config, {}, 10, 3);
    check(sm103.kv_dtype=="fp8_e4m3" && sm103.dsa_prefill_backend=="trtllm" &&
          sm103.dsa_decode_backend=="trtllm" && sm103.fp4_gemm_backend=="flashinfer_cutedsl" &&
          sm103.moe_runner_backend=="flashinfer_trtllm", "SM10x device defaults");
    auto sm100 = r;
    resolve_glm5_next_device_config(sm100, config, {}, 10, 0);
    check(sm100.fp4_gemm_backend==sm103.fp4_gemm_backend && sm100.kv_dtype==sm103.kv_dtype,
          "SM100 and SM103 share upstream dispatch");
    auto hopper = r;
    resolve_glm5_next_device_config(hopper, config, {}, 9, 0);
    check(hopper.kv_dtype==r.kv_dtype && hopper.fp4_gemm_backend=="marlin" &&
          hopper.moe_runner_backend=="marlin", "Hopper dispatch retained");
    rejects([&]{resolve_glm5_next_device_config(sm103,config,{},12,0);},"package");
    RuntimeBackendArgs explicit_device;
    explicit_device.fp4_gemm_backend="marlin";
    rejects([&]{resolve_glm5_next_device_config(sm103,config,explicit_device,10,3);},"--fp4-gemm-backend");
    explicit_device.fp4_gemm_backend="flashinfer_cutedsl";
    explicit_device.kv_cache_dtype="fp8_e4m3";
    resolve_glm5_next_device_config(sm103,config,explicit_device,10,3);
    explicit_device.moe_runner_backend="marlin";
    rejects([&]{resolve_glm5_next_device_config(sm103,config,explicit_device,10,3);},"--moe-runner-backend");
    explicit_device.moe_runner_backend="flashinfer_trtllm";
    resolve_glm5_next_device_config(sm103,config,explicit_device,10,3);
    explicit_device.fp4_gemm_backend="marlin";
    explicit_device.kv_cache_dtype="bfloat16";
    rejects([&]{resolve_glm5_next_device_config(hopper,config,explicit_device,9,0);},"--moe-runner-backend");
    explicit_device.fp4_gemm_backend="auto";
    explicit_device.moe_runner_backend="humming";
    resolve_glm5_next_device_config(hopper,config,explicit_device,9,0);
    check(hopper.moe_runner_backend=="humming" && hopper.fp4_gemm_backend=="marlin",
          "Humming selects only the routed experts");
    auto blackwell_layout=glm5_next_memory_layout(config,sm103);
    check(blackwell_layout.dsa_pool->dtype==at::kFloat8_e4m3fn &&
          KVCacheConfigurator::compute_cell_size(blackwell_layout)==1156,
          "FP8 pricing uses the allocated pool dtype");
    const auto safe = Glm5NextConfig::from_json(R"({"text_config":{
      "hidden_size":64,"num_attention_heads":8,"num_hidden_layers":8,
      "linear_attn_config":{"num_heads":8,"head_dim":16,"short_conv_kernel_size":3,
        "kda_layers":[0,1,2,4,5,6],"full_attn_layers":[3,7],
        "gate_lower_bound":-5.0}}})");
    auto blackwell = resolve_glm5_next_kda_backends(safe, {}, 10, 3);
    check(blackwell.prefill=="flashinfer" && blackwell.decode=="triton" && blackwell.verify=="triton",
          "safe SM10x KDA selects FlashInfer prefill only");
    check(resolve_glm5_next_kda_backends(safe, {}, 10, 0).prefill=="flashinfer" &&
          resolve_glm5_next_kda_backends(safe, {}, 9, 0).prefill=="triton" &&
          resolve_glm5_next_kda_backends(safe, {}, 12, 0).prefill=="triton" &&
          resolve_glm5_next_kda_backends(config, {}, 10, 3).prefill=="triton",
          "KDA uses the pin's capability and safe-gate domain");
    RuntimeBackendArgs explicit_kda;
    explicit_kda.linear_attn_prefill_backend="triton";
    check(resolve_glm5_next_kda_backends(safe, explicit_kda, 10, 3).prefill=="triton",
          "explicit prefill backend overrides the device default");
    explicit_kda.linear_attn_prefill_backend="flashinfer";
    validate_glm5_next_backend_args(explicit_kda);
    rejects([&]{resolve_glm5_next_kda_backends(config,explicit_kda,10,3);},"safe-gate");
    // Speculative SM10x serving defaults verify to nv_cutedsl; explicit
    // values always win.
    check(resolve_glm5_next_kda_backends(safe, {}, 10, 3, true).verify=="nv_cutedsl" &&
          resolve_glm5_next_kda_backends(safe, {}, 10, 0, true).verify=="nv_cutedsl" &&
          resolve_glm5_next_kda_backends(config, {}, 10, 3, true).verify=="nv_cutedsl" &&
          resolve_glm5_next_kda_backends(safe, {}, 10, 3, false).verify=="triton" &&
          resolve_glm5_next_kda_backends(safe, {}, 9, 0, true).verify=="triton" &&
          resolve_glm5_next_kda_backends(safe, {}, 12, 0, true).verify=="triton",
          "speculative SM10x KDA verify defaults to nv_cutedsl");
    RuntimeBackendArgs explicit_verify;
    explicit_verify.linear_attn_verify_backend="triton";
    check(resolve_glm5_next_kda_backends(safe, explicit_verify, 10, 3, true).verify=="triton",
          "explicit triton verify overrides the speculative default");
    explicit_verify.linear_attn_verify_backend="nv_cutedsl";
    check(resolve_glm5_next_kda_backends(safe, explicit_verify, 9, 0, true).verify=="nv_cutedsl",
          "explicit nv_cutedsl is accepted (contract misses take Triton, as upstream)");
    explicit_verify.linear_attn_verify_backend="flashinfer";
    rejects([&]{validate_glm5_next_backend_args(explicit_verify);},"--linear-attn-verify-backend");
    auto speculative_sm103 = r;
    speculative_sm103.speculative_width = 4;
    resolve_glm5_next_device_config(speculative_sm103, safe, {}, 10, 3);
    check(speculative_sm103.linear_verify_backend=="nv_cutedsl" &&
          speculative_sm103.linear_prefill_backend=="flashinfer",
          "speculative SM103 device config resolves nv_cutedsl verify");
    speculative_sm103.replayssm_spec_cache_len = 16;
    resolve_glm5_next_device_config(speculative_sm103, safe, {}, 10, 3);
    check(speculative_sm103.linear_verify_backend=="nv_cutedsl", "ReplaySSM keeps the nv_cutedsl verify");
    auto speculative_hopper = r;
    speculative_hopper.speculative_width = 4;
    resolve_glm5_next_device_config(speculative_hopper, safe, {}, 9, 0);
    check(speculative_hopper.linear_verify_backend=="triton", "Hopper speculative verify stays Triton");
    auto layout=glm5_next_memory_layout(config,r);
    // Six KDA layers: three BF16 convolution channels per head and FP32
    // square recurrence. This guards against pricing the BF16 chunk scratch
    // instead of the persistent accumulator, or using global TP head counts.
    check(KVCacheConfigurator::compute_recurrent_slot_size(layout)==29184,"physical KDA state bytes");
    check(KVCacheConfigurator::compute_cell_size(layout)==2180,"latent plus pooled index bytes");
    check(layout.dsa_pool->size==0 && layout.dsa_pool->max_running_requests==0,
          "memory geometry must not carry a measured capacity");
    context.memory_fraction_static=0.8; context.max_total_tokens=512;
    context.requested_max_running_requests=2; context.backend.max_mamba_cache_size=20;
    auto sizing=glm5_next_cache_options(config,r,context,80*1024);
    auto capacity=KVCacheConfigurator(sizing).configure({10LL<<30,8LL<<30});
    check(capacity.max_total_tokens==512 && capacity.max_running_requests==2 &&
          capacity.max_mamba_cache_size==20 && capacity.mamba_ratio==5,"explicit limits and shared extra-buffer policy");
    check(sizing.omitted_resident_bytes==0 && sizing.multimodal,"actual vision residency plus VLM headroom");
    auto dflash = context;
    dflash.speculative_algorithm = "DFLASH";
    dflash.parallel.tp_size = 4;
    dflash.parallel.attn_dp_size = 4;
    dflash.enable_radix_cache = false;
    dflash.requested_max_running_requests = 12;
    dflash.backend.max_mamba_cache_size = 8;
    for (const int width : {4, 8}) {
      dflash.speculative_num_draft_tokens = width;
      const auto resolved = resolve_glm5_next_runtime_config(config, dflash);
      const auto options = glm5_next_cache_options(config, resolved, dflash, 80*1024);
      const auto pool = KVCacheConfigurator(options).configure({10LL<<30, 8LL<<30});
      check(!options.layout.draft_dsa_pool && options.eagle_draft_layers == 0 &&
          pool.max_running_requests == 2 &&
          pool.speculative_scratch_bytes == pool.recurrent_slot_bytes * 3 * width,
          "DFLASH budgets target KDA snapshots for live requests and the discard row");
      auto replay_context = dflash;
      replay_context.backend.enable_linear_replayssm_spec = true;
      const auto replay_runtime = resolve_glm5_next_runtime_config(config, replay_context);
      auto replay_options = glm5_next_cache_options(config, replay_runtime, replay_context, 80*1024);
      const auto capped = KVCacheConfigurator(replay_options).configure({10LL<<30, 8LL<<30});
      replay_options.max_running_requests = 8;
      const auto exact = KVCacheConfigurator(replay_options).configure({10LL<<30, 8LL<<30});
      const auto ring_per_row =
          KVCacheConfigurator::compute_replayssm_ring_bytes_per_request(replay_options.layout);
      check(capped.max_running_requests == 2 && ring_per_row > 0 &&
          capped.replayssm_ring_bytes == 3 * ring_per_row &&
          capped.speculative_scratch_bytes > 0 &&
          capped.speculative_scratch_bytes == exact.speculative_scratch_bytes &&
          capped.available_pool_bytes == exact.available_pool_bytes,
          "KDA replay budgets the same ring and convolution rows as the capped verifier");
    }
    auto default_context = context;
    default_context.parallel.tp_size=4; default_context.memory_fraction_static=0;
    default_context.requested_max_running_requests.reset();
    check(std::abs(glm5_next_cache_options(config,r,default_context,81559).mem_fraction_static-
          0.76475)<1e-12,"pinned MLA/VLM default reserve");
    context.memory_fraction_static=0; context.max_total_tokens=0;
    context.requested_max_running_requests.reset(); context.backend.max_mamba_cache_size=0;
    context.max_sequence_length=2048;
    context.backend.page_size=128; context.backend.mamba_track_interval=256;
    check(resolve_glm5_next_runtime_config(config,context).context_length==2048,"explicit context");
    context.backend.page_size=64;
    rejects([&]{resolve_glm5_next_runtime_config(config,context);},"--page-size");
    context.backend.page_size=0; context.backend.mamba_track_interval=64;
    rejects([&]{resolve_glm5_next_runtime_config(config,context);},"--mamba-track-interval");
    context.backend.mamba_track_interval=0; context.speculative_algorithm="EAGLE";
    rejects([&]{resolve_glm5_next_runtime_config(config,context);},"--speculative-eagle-topk");
    context.speculative_eagle_topk=2;
    rejects([&]{resolve_glm5_next_runtime_config(config,context);},"draft trees");
    context.speculative_eagle_topk=1; context.speculative_num_steps=1;
    context.speculative_num_draft_tokens=2;
    rejects([&]{resolve_glm5_next_runtime_config(config,context);},"--speculative-num-steps");
    context.speculative_num_steps=3; context.speculative_num_draft_tokens=5;
    rejects([&]{resolve_glm5_next_runtime_config(config,context);},"draft tokens");
    context.speculative_num_draft_tokens=4; context.max_running_requests=48;
    const auto spec=resolve_glm5_next_runtime_config(config,context);
    check(spec.speculative_width==4,"NEXTN chain width");
    context.memory_fraction_static=0.8;
    const auto spec_options=glm5_next_cache_options(config,spec,context,80*1024);
    check(spec_options.layout.dsa_pool->tail_extra_slots==4 &&
          spec_options.layout.draft_dsa_pool->layer_ids==std::vector<std::int64_t>{0} &&
          spec_options.layout.draft_dsa_pool->skip_topk_layers==std::vector<bool>{false} &&
          spec_options.eagle_draft_layers==1 && spec_options.speculative_num_draft_tokens==4 &&
          spec_options.max_running_requests==48,"NEXTN target/draft pricing and default cap");
    auto spec_fp8=spec;
    auto fp8_args=context.backend;
    fp8_args.kv_cache_dtype="fp8_e4m3";
    resolve_glm5_next_device_config(spec_fp8,config,fp8_args,9,0);
    check(spec_fp8.dsa_decode_backend=="flashinfer_mla_sparse" &&
          spec_fp8.dsa_prefill_backend==spec_fp8.dsa_decode_backend &&
          spec_fp8.pooled_tail_backend==spec_fp8.dsa_decode_backend,"Hopper NEXTN FP8 dispatch");
    const auto fp8_options=glm5_next_cache_options(config,spec_fp8,context,80*1024);
    check(spec_options.layout.draft_dsa_pool->dtype==spec_options.layout.dsa_pool->dtype &&
          fp8_options.layout.dsa_pool->dtype==at::kFloat8_e4m3fn &&
          fp8_options.layout.draft_dsa_pool->dtype==fp8_options.layout.dsa_pool->dtype,
          "NEXTN draft KV uses the target's resolved kv_cache_dtype");
    const auto spec_engine=glm5_next_scheduler_options(context,spec);
    check(spec_engine.server_args.speculative_algorithm=="EAGLE" &&
          spec_engine.server_args.speculative_num_steps==3 &&
          spec_engine.server_args.speculative_eagle_topk==1 &&
          spec_engine.server_args.speculative_num_draft_tokens==4,"NEXTN flags cross process boundary");
    check(spec_engine.server_args.is_multimodal,"image+NEXTN reaches the shared multimodal engine");
    context.memory_fraction_static=0;
    context.speculative_algorithm.clear(); context.backend.kv_cache_dtype="fp8_e4m3";
    resolve_glm5_next_device_config(hopper,config,context.backend,9,0);
    check(hopper.kv_dtype=="fp8_e4m3" && hopper.dsa_prefill_backend=="flashinfer_mla_sparse" &&
          hopper.dsa_decode_backend=="flashinfer_mla_sparse" && hopper.pooled_tail_backend==hopper.dsa_decode_backend,
          "explicit Hopper FP8 selects FlashInfer for pooled NoPE attention");
    rejects([&]{resolve_glm5_next_device_config(hopper,config,context.backend,8,0);},"--kv-cache-dtype");
    context.backend.kv_cache_dtype="bfloat16"; context.backend.enable_deterministic_inference=true;
    rejects([&]{resolve_glm5_next_runtime_config(config,context);},"--enable-deterministic-inference");
    context.backend.enable_deterministic_inference=false;
    // validate_mamba_no_buffer: GLM pages are 64 * index_kpool tokens.
    rejects([&]{(void)resolve_mamba_radix_cache({.strategy="no_buffer",.disable_overlap_schedule=true,
        .model={.supports_extra_buffer=true,.page_size=glm5_next_page_size(config)}});},"page size 1");
    check(glm5_next_page_size(config)==128,"index_kpool pages");
    const auto adapter=make_model_adapter("Glm5NextForConditionalGeneration");
    check(adapter->runtime_factory_id()=="glm5_next" && adapter->rank_worker_factory()!=nullptr,
          "registry and rank-worker entry");
    check(adapter->sizes_kv_cache_from_memory() && adapter->supports_eagle_draft(),"profiled pools, checkpoint NEXTN");
    adapter->validate_backend_args(RuntimeBackendArgs{});
    check(!glm5_next_scheduler_options(context,r).server_args.disable_prefill_cuda_graph,
          "default breakable prefill graphs reach the shared engine");
    rejects([&]{adapter->validate_aot_package(KernelManifest{},context.parallel);},"production-ABI");
    context.disable_cuda_graph=true; context.disable_prefill_cuda_graph=true;
    context.backend.random_seed=1234; context.backend.sampling_backend="pytorch";
    context.memory_fraction_static=0.75; context.max_total_tokens=1024;
    context.requested_max_running_requests=3; context.max_running_requests=3;
    context.backend.max_mamba_cache_size=20; context.enable_radix_cache=false;
    context.max_prefill_tokens=512; context.chunked_prefill_size=256;
    context.enable_priority_scheduling=true; context.prefill_decode_interval=0;
    context.disable_custom_all_reduce=true;
    context.schedule.disable_overlap_schedule=true;
    auto engine=glm5_next_scheduler_options(context,r);
    check(engine.server_args.is_multimodal,"ordinary GLM image admission reaches the shared engine");
    check(engine.architecture==adapter->architecture() && engine.parallel_config.tp_rank==1,
          "shared engine retains rank/model dispatch");
    check(engine.server_args.page_size==128 && engine.server_args.max_total_tokens==1024 &&
          engine.server_args.max_mamba_cache_size==20 && engine.server_args.max_running_requests==3 &&
          engine.server_args.requested_max_running_requests==3 && engine.server_args.disable_radix_cache &&
          engine.server_args.disable_custom_all_reduce,"profiled pool limits and options reach rank workers");
    check(engine.schedule.enable_priority_scheduling && engine.schedule.disable_overlap_schedule &&
          engine.schedule.disable_cuda_graph && engine.schedule.prefill_decode_interval==0 &&
          engine.schedule.mem_fraction_static==0.75 && engine.schedule.max_prefill_tokens==512 &&
          engine.random_seed==1234 && engine.sampling_backend=="pytorch","scheduler policy and sampler reach A6");
    context.disable_cuda_graph=false;
    context.schedule.disable_overlap_schedule=false;
    const auto decode_graphs=glm5_next_scheduler_options(context,r);
    check(!decode_graphs.server_args.disable_cuda_graph && decode_graphs.server_args.disable_prefill_cuda_graph &&
          !decode_graphs.schedule.disable_overlap_schedule,
          "decode graphs and overlap reach A6 while prefill capture stays explicit");
    context.enable_mixed_chunk=true;
    rejects([&]{glm5_next_scheduler_options(context,r);},"--enable-mixed-chunk");
    const auto serving=make_serving_model_adapter("Glm5NextForConditionalGeneration");
    check(serving->image_speculative_mode("NEXTN")==ImageSpeculativeMode::PrefillOnly &&
          serving->image_speculative_mode("EAGLE")==ImageSpeculativeMode::PrefillOnly &&
          serving->image_speculative_mode("DSPARK")==ImageSpeculativeMode::Unsupported,
          "GLM advertises only its supported image speculation algorithms");
    check(serving->architecture()==adapter->architecture(),"serving registration");
    check(serving->replays_server_warmup(),"upstream warmup prefix participates in the same radix cache");
    serving->validate_parsers("glm45",{});
    for (const char* tools : {"glm47","glm45","glm"}) serving->validate_parsers("glm45",tools);
    rejects([&]{serving->validate_parsers("qwen3",{});},"glm45");
    rejects([&]{serving->validate_parsers("glm45","qwen3_coder");},"glm47");
    std::cout << "component=glm5_next_serving_config\nstatus=pass\n";
    return 0;
  } catch (const std::exception& e) { std::cerr<<e.what()<<'\n'; return 1; }
}
