#include "qvac_grid/managers/overlap_utils.h"
#include "qvac_grid/layers/moe/draft_expert_policy.h"
#include "qvac_grid/layers/moe/method_config.h"
#include "qvac_grid/layers/moe/mxfp4_humming.h"
#include "qvac_grid/managers/scheduler_components/dp_attn.h"
#include "qvac_grid/models/deepseek_v41/deepseek_v41_attention.h"
#include "qvac_grid/models/deepseek_v41/deepseek_v41_deep_gemm_indexer.h"
#include "qvac_grid/models/deepseek_v41/deepseek_v41_parameters.h"
#include "qvac_grid/model_executor/runtime_options.h"
#include "qvac_grid/model_executor/decode_graph_schedule.h"
#include "qvac_grid/distributed/flashinfer_allreduce_tuning.h"
#include "qvac_grid/models/deepseek_v41/deepseek_v41_tp_model_worker.h"
#include "qvac_grid/layers/attention/vision_attention_backend.h"
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime_api.h>
#include "qvac_grid/mem_cache/kv_cache_dtype.h"
#include "qvac_grid/kernels/deep_gemm_aot.h"
#include "qvac_grid/utils/host_tensor.h"
#include "qvac_grid/kernels/flash_attention_ops.h"
#include "qvac_grid/models/deepseek_v41/deepseek_v41_engram_metadata.h"
#include "qvac_grid/models/deepseek_v4/deepseek_v4_attention.h"
#include "qvac_grid/models/deepseek_v4/deepseek_v4_cache_layout.h"
#include "qvac_grid/model_executor/memory_defaults.h"
#include "qvac_grid/observability/cuda_memory_usage.h"
#include "qvac_grid/observability/memory_trace.h"
#include "qvac_grid/mem_cache/kv_cache_configurator.h"
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAStream.h>
#include <chrono>
#include <fstream>
#include <algorithm>
#include <iostream>
#include "qvac_grid/distributed/collective_topology.h"
#include "qvac_grid/distributed/custom_all_reduce_dispatch.h"
#include "qvac_grid/distributed/dp_row_transport.h"
#include "qvac_grid/model_executor/cuda_graph_runner.h"
#include <sstream>

namespace qvac_grid {
DeepseekV41TpModelWorker::DeepseekV41TpModelWorker(Config args) {
  if(args.context<=0 || args.max_total_tokens<0 || args.max_requests<=0 ||
     args.mem_fraction_static<0 || args.mem_fraction_static>=1)
    throw std::invalid_argument("invalid V4.1 worker capacity/memory settings");
  c10::cuda::CUDAGuard guard(args.device);
  const at::Device device(at::kCUDA,args.device);
  memory_trace_phase(args.device,"worker_start");
  device_=device;dspark_=args.dspark;random_seed_=args.random_seed;dspark_graphs_=args.dspark && args.cuda_graph;
  std::ifstream f(args.checkpoint/"config.json");
  if(!f)throw std::invalid_argument("cannot open V4.1 config.json");
  std::ostringstream text;text<<f.rdbuf();
  const auto c=deepseek_v41_config_defaults(normalize_deepseek_v41_config(json::parse(text.str())));
  const auto n=[&](const char* key){return c.at(key).integer();};
  // The vision tower, aligner and VL bias are built only when
  // vision_n_layers is positive and --language-model-only is off.
  const bool language_model_only=deepseek_v41_language_model_only(c,args.language_model_only);
  if(args.context>n("max_position_embeddings"))throw std::invalid_argument("V4.1 context exceeds checkpoint limit");
  const auto reserve=args.dspark ? (args.speculative_num_draft_tokens ? args.speculative_num_draft_tokens : n("dspark_block_size")+1) : 0;
  const auto page=DeepseekV4CacheLayout::packaged_defaults().page_size;
  // The per-rank chunk (after the DP split) holds whole pages.
  if(args.chunked_prefill_size>0 && args.chunked_prefill_size%page)
    throw std::invalid_argument("chunked_prefill_size must be divisible by page_size");
  const auto physical_context=args.dspark ? ((args.context+reserve+page-1)/page)*page : args.context;
  package_=std::make_shared<AotKernelPackage>(KernelManifest::from_file(args.manifest),args.manifest.parent_path());
  package_->preflight("DeepseekV41ForCausalLM",AotKernelPackage::device_target(args.device),args.world_size);
  kernels_=std::make_shared<PackageKernels>(package_,args.device);
  if (args.fused_moe_finalize)
    Mxfp4HummingMoEMethod::prepare_grouped_finalize(*kernels_, n("hidden_size"), n("num_experts_per_tok"));
  // Reject unsupported vision before loading weights.
  if(!language_model_only && n("vision_n_layers")>0) {
    try {
      int major=0;
      C10_CUDA_CHECK(cudaDeviceGetAttribute(&major,cudaDevAttrComputeCapabilityMajor,args.device));
      const auto backend=determine_vision_attention_backend(args.mm_attention_backend,{},major);
      if(backend=="fa3")
        (void)resolve_fa3_artifact(package_->manifest(),{.architecture="DeepseekV41ForCausalLM",
            .sm_target=package_->manifest().target(),.tensor_parallel_size=args.world_size});
      else if(backend=="fa4" && !kernels_->runtime_compile_enabled())
        throw std::runtime_error("FA4 vision attention needs the run-time kernel compiler");
    } catch(const std::exception& e) {
      throw std::invalid_argument(std::string("V4.1 vision tower: kernel package ")+
          package_->manifest().target()+" cannot serve its attention ("+e.what()+
          "); restart with --language-model-only for text-only serving");
    }
  }
  // Precompile each FP8 shape's M coverage on the first local rank, with the
  // same shared policy as V4. Only DeepGEMM block-FP8 linears need it; CuTe
  // DSL MXFP8 linears use FlashInfer.
  if(args.rank==0 && deepseek_v41_fp8_gemm_runner_backend(c.at("quantization_config"),
                                                          fp8_gemm_backend(),*kernels_)!="flashinfer_cutedsl")
    kernels_->deep_gemm().set_fp8_precompile(
        deep_gemm_precompile_m_list(args.chunked_prefill_size));
  ops_=std::make_unique<DeepseekAotOps>(*package_,args.device);
  flash_=std::make_unique<FlashMlaAot>(*package_,args.device);
  ModelRunnerConfig runner;
  runner.devices={args.device};runner.rendezvous=args.rendezvous;
  runner.sampling_kernels=kernels_.get();runner.random_seed=args.random_seed;runner.sampling_backend=args.sampling_backend;
  // Attention DP within TP: the runner derives the attention-TP group and
  // synchronizes MLP batches.
  const ParallelTopology topology(args.world_size,args.attn_dp_size,args.ep_size);
  dp_attention_=topology.attn_dp_size()>1;
  enable_dp_lm_head_=args.enable_dp_lm_head;
  DeepseekV41AttentionParallel attention_parallel;
  if(dp_attention_) {
    runner.dp_attention=DpAttentionConfig{topology,args.rank,n("hidden_size")};
    // get_spec().speculative_algorithm is not None.
    runner.dp_attention->speculative=args.dspark;
    runner.dp_attention->fused_moe_finalize = args.fused_moe_finalize;
    runner.dp_attention->tbo_threshold = args.tbo_threshold;
    runner.dp_attention->tbo_chunk_size = args.chunked_prefill_size;
    attention_parallel={LinearParallelGroup{topology.attn_tp_rank(args.rank),topology.attn_tp_size()},
                        args.enable_dp_lm_head};
  } else if(args.enable_dp_lm_head) {
    throw std::invalid_argument("--enable-dp-lm-head requires attention DP");
  }
  attention_parallel.moe_runner_backend=args.moe_runner_backend;
  attention_parallel.moe_ep_size=args.ep_size;
  attention_parallel.expert_layout_prefill_switch_rows=args.moe_layout_prefill_switch_tokens;
  // The draft inherits the target's runner unless
  // --speculative-moe-runner-backend names one.
  auto draft_parallel=attention_parallel;
  draft_parallel.moe_runner_backend=resolve_speculative_moe_runner_backend(
      args.speculative_moe_runner_backend,args.moe_runner_backend);
  const std::optional<DpAttentionConfig> dp_config=runner.dp_attention;
  runner_=std::make_unique<ModelRunner>(std::move(runner));
  group_=runner_->group();
  memory_trace_phase(args.device,"model_runner_collectives");
  attention_parallel.expert_group=group_.get();
  draft_parallel.expert_group=group_.get();
  dispatch_custom_allreduce(*group_,*package_,*kernels_,collective_group_devices(*group_),
      args.disable_custom_all_reduce,"DeepSeek collective");
  // The derived attention group inherits the custom-allreduce policy.
  if(const auto& attention=runner_->attention_tp_group(); attention && attention!=group_)
    dispatch_custom_allreduce(*attention,*package_,*kernels_,collective_group_devices(*attention),
        args.disable_custom_all_reduce,"DeepSeek attention collective");
  if(args.enable_torch_symm_mem)group_->enable_torch_symm_mem();
  memory_trace_phase(args.device,"custom_all_reduce");
  logits_gatherer_=make_logits_gatherer(group_,*kernels_,args.max_requests,reserve,0);
  memory_trace_phase(args.device,"logits_gatherer");
  if(args.mem_fraction_static==0) {
    const auto capacity=device_memory_capacity_mib(args.device);
    // The resolved cuda_graph_config[decode]: max_bs is the list maximum.
    const auto decode_bs=parse_cuda_graph_batch_sizes(args.cuda_graph_batch_sizes);
    args.mem_fraction_static=default_mem_fraction_static({
        .gpu_mem_mib=capacity,
        .activation_tokens=std::max<std::int64_t>(args.chunked_prefill_size,2048),
        .tp_size=args.world_size,
        .decode_graph_max_bs=args.cuda_graph && !decode_bs.empty()
            ? *std::max_element(decode_bs.begin(),decode_bs.end()) : 0,
        // Sized from the normalized config, which has no vision tower.
        .vision=checkpoint_vision_tower_shape(c)});
  }
  const auto pre_load_available=KVCacheConfigurator::minimum_available_bytes(
      group_->devices(),group_);
  LinearParallelGroup tp{args.rank,args.world_size};
  // ModelRunner owns the TP group and the shared Sampler;
  // the model keeps its own cache, bound in alloc_memory_pool.
  // initialize() loads parameters and decoder layers (process_weights_after_loading).
  const auto load_begin_gb=available_gpu_memory_gb(args.device);
  {
    auto executable=std::make_unique<DeepseekV41ExecutableModel>(
        [&]() -> DeepseekV41Parameters& {
          const auto engram=args.engram.resolve(args.world_size,is_full_nvlink(collective_group_devices(*group_)),
              topology.attn_dp_size(),n("engram_n_heads")*(n("engram_max_ngram_size")-1));
          parameters_=std::make_unique<DeepseekV41Parameters>(c,tp,device,kernels_.get(),false,engram,group_.get(),
              attention_parallel);
          if(!language_model_only)parameters_->enable_vision(kernels_.get());
          TorchCheckpoint checkpoint(args.checkpoint);parameters_->load(checkpoint,*ops_);
          // One rank's rows in a forward: its prefill chunk, or a decode
          // step's requests and draft tokens.
          parameters_->use_engram_symmetric_exchange(
              std::max<std::int64_t>(args.chunked_prefill_size,
                  args.max_requests*std::max<std::int64_t>(1,reserve)),
              n("engram_n_heads")*(n("engram_max_ngram_size")-1));
          return *parameters_;
        },
        c,*kernels_,*ops_,tp,
        [this](at::Tensor& x){std::vector<at::Tensor> values{x};group_->all_reduce_sum(values);x=values.front();},
        [this](const at::Tensor& x){return logits_gatherer_ ? (*logits_gatherer_)(x) : group_->all_gather(x);});
    executable_=executable.get();
    ModelFactory factory;
    factory.make_model=[&](ModelRunner&)->std::unique_ptr<ExecutableModel>{return std::move(executable);};
    runner_->initialize_model(factory);
  }
  runner_->initialize();
  memory_trace_phase(args.device,"target_weights");
  if(parameters_)memory_trace_census(args.device,"target",parameters_->bindings());
  if(dp_config) {
    // One TP rank per attention-DP shard: the MoE gather and return ride the
    // custom all-reduce planes (collective; null on every rank when the
    // group or package cannot). A shard gathers at most its decode or
    // verify rows through it; larger gathers keep NCCL.
    if(topology.attn_tp_size()==1)
      dp_row_transport_=DpRowTransport::make(group_,*kernels_,n("hidden_size"),at::kBFloat16,
          args.max_requests*std::max<std::int64_t>(1,reserve));
    executable_->set_dp_attention({*dp_config,group_,runner_->attention_tp_group(),kernels_.get(),
                                   dp_row_transport_},args.enable_dp_lm_head);
    executable_->agree_prequant_input_scales(*group_,topology.attn_tp_size());
    if(args.rank==0)std::cerr<<"V4.1 attention-DP MoE row transport: "
        <<(dp_row_transport_ ? "custom all-reduce planes" : "NCCL")
        <<(dp_row_transport_&&dp_row_transport_->ring_order_verified() ? ", ring-ordered expert return" : "")<<'\n';
  }
  memory_trace_phase(args.device,"row_transport");
  // Register the fused all-reduce before graph capture for eligible MoE posts.
  if(!dp_config && args.world_size>1)
    if(auto post=DeepseekV41FusedMoePost::make(*kernels_,group_->custom_all_reduce(),
           args.world_size,n("hidden_size"),n("num_experts_per_tok"),n("hc_mult"))) {
      executable_->bind_fused_moe_post(post);
      if(args.rank==0)std::cerr<<"V4.1: fused MoE finalize + all-reduce + HC post enabled\n";
    }
  if(args.world_size>1)
    if(auto post=DeepseekV41FusedAttnPost::make(*kernels_,group_->custom_all_reduce(),
           args.world_size,n("hidden_size"),n("hc_mult"))) {
      executable_->bind_fused_attn_post(post);
      if(args.rank==0)std::cerr<<"V4.1: fused attention all-reduce + HC post + combine norm enabled\n";
    }
  // Load-end memory is profiled with empty_cache=True after layer repacking,
  // before prewarming and the KV memory profile.
  const auto load_end_gb=available_gpu_memory_gb(args.device);
  if(args.rank==0)std::cerr<<"V4.1 load weight end: avail mem="<<load_end_gb
      <<" GiB, mem usage="<<load_begin_gb-load_end_gb<<" GiB\n";
  {
    // Prewarm the MHC kernels (MHC::prewarm_post): prepare both post-kernel
    // dispatch variants before serving, using symbolic N=1.
    const auto start=std::chrono::steady_clock::now();
    DeepseekHyperconnectionParams p;
    p.hidden_size=n("hidden_size");p.hc_mult=n("hc_mult");
    const auto bf=at::TensorOptions().device(device).dtype(at::kBFloat16);
    const auto fp=bf.dtype(at::kFloat);
    auto branch=at::zeros({1,p.hidden_size},bf);
    auto residual=at::zeros({1,p.hc_mult,p.hidden_size},bf);
    auto post=at::zeros({1,p.hc_mult},fp),combine=at::zeros({1,p.hc_mult,p.hc_mult},fp);
    const auto split=mhc_post_num_h_blocks(1,p.hidden_size);
    const auto mhc=ops_->mhc_kernels();
    (void)mhc->post(branch,residual,post,combine,p,split);
    if(split!=1)(void)mhc->post(branch,residual,post,combine,p,1);
    c10::cuda::getCurrentCUDAStream(args.device).synchronize();
    std::cerr<<"V4.1 MHC post prewarm: "<<(split==1?1:2)<<" variants in "
      <<std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count()<<" s\n";
  }
  memory_trace_phase(args.device,"mhc_prewarm");
  if(auto* vision=parameters_->vision()) {
    vision->prepare_attention(*kernels_,
        {.architecture="DeepseekV41ForCausalLM",.sm_target=package_->manifest().target(),
         .tensor_parallel_size=args.world_size},args.mm_attention_backend);
  }
  DeepseekV4ModelConfig rope;
  rope.compress_ratios={0,1};rope.max_position_embeddings=n("max_position_embeddings");
  rope.qk_rope_head_dim=n("qk_rope_head_dim");
  rope.rope_theta=c.at("rope_theta").number();rope.compress_rope_theta=c.at("compress_rope_theta").number();
  const auto& scaling=c.at("rope_scaling");
  rope.rope_scaling=scaling;
  rope.rope_scaling_factor=scaling.at("factor").number();
  rope.rope_scaling_beta_fast=scaling.at("beta_fast").number();
  rope.rope_scaling_beta_slow=scaling.at("beta_slow").number();
  rope.rope_scaling_original_max_position_embeddings=scaling.at("original_max_position_embeddings").integer();
  auto uncompressed=deepseek_v41_precompute_freqs(rope,0,device),compressed=deepseek_v41_precompute_freqs(rope,1,device);
  memory_trace_phase(args.device,"rope");
  if(args.dspark) {
    // FP4 index keys are written only by the fused compressor, which needs
    // ratio-2 verify rows of at least two tokens per request.
    if(args.speculative_num_draft_tokens==1 && deepseek_v41_indexer_policy(*kernels_).deep_gemm)
      throw std::invalid_argument("V4.1 DSpark with this package's FP4 index keys needs "
                                  "--speculative-num-draft-tokens of at least 2");
    auto draft_dp = dp_config;
    if (use_tensor_parallel_humming_draft(args.moe_runner_backend,
                                          args.speculative_moe_runner_backend)) {
      draft_parallel.moe_runner_backend = "humming_tp_bf16";
      draft_parallel.moe_ep_size = 1;
      if (draft_dp)
        draft_dp->topology = ParallelTopology(args.world_size, args.attn_dp_size, 1);
      if (args.rank == 0)
        std::cerr << "DSpark draft uses tensor-parallel Humming with BF16 activations\n";
    }
    ModelRunnerConfig draft_config;
    draft_config.devices={args.device};draft_config.init_collectives=false;draft_config.group=group_;
    draft_config.random_seed=args.random_seed;
    // Target layout: the draft runs on the target's DP geometry and
    // attention-TP group.
    if(draft_dp) {
      draft_config.dp_attention=draft_dp;
      draft_config.attention_tp_group=runner_->attention_tp_group();
    }
    ModelFactory factory;
    factory.make_model=[&](ModelRunner&)->std::unique_ptr<ExecutableModel> {
      auto draft=std::make_unique<DeepseekV41DSparkModel>(c,args.checkpoint,*kernels_,*ops_,*flash_,tp,
          [this](at::Tensor& x){std::vector<at::Tensor> values{x};group_->all_reduce_sum(values);x=values.front();},
          uncompressed,args.speculative_num_draft_tokens ? args.speculative_num_draft_tokens-1 : 0,
          draft_parallel);
      draft_model_=draft.get();return draft;
    };
    initial_draft_worker_=std::make_unique<DraftTpModelWorker>(std::make_unique<ModelRunner>(std::move(draft_config),factory));
    draft_worker_=initial_draft_worker_.get();draft_worker_->runner().initialize();
    if(draft_dp)
      draft_model_->set_dp_attention({*draft_dp,group_,runner_->attention_tp_group(),kernels_.get(),
                                      dp_row_transport_});
    auto* head=dynamic_cast<ParallelLMHead*>(&parameters_->linear("lm_head"));
    if(!head)throw std::logic_error("DSpark requires target ParallelLMHead");
    draft_model_->bind_shared_vocabulary(parameters_->linear("model.embed_tokens"),*head);
    // configure_tp_shard: the Markov vocabulary gather follows the LM head's
    // group, attention TP with --enable-dp-lm-head.
    const bool attention_head=dp_attention_ && args.enable_dp_lm_head;
    const auto head_group=attention_head ? runner_->attention_tp_group() : group_;
    draft_vocab_gather_=make_vocab_gather(head_group,*kernels_,n("vocab_size")/head_group->world_size(),
        at::kFloat,true,args.max_requests);
  }
  memory_trace_phase(args.device,"dspark_draft");

  auto history=deepseek_v41_load_engram_history(*kernels_,args.checkpoint,args.max_requests+1);
  memory_trace_phase(args.device,"engram_history");
  const auto post_load_available=KVCacheConfigurator::minimum_available_bytes(
      group_->devices(),group_);
  const auto rest=profile_available_memory_gib({
      .pre_model_load_available_bytes=pre_load_available,
      .available_bytes=post_load_available,
      .mem_fraction_static=args.mem_fraction_static,
      .multimodal=parameters_->vision()!=nullptr});
  const auto available=static_cast<std::int64_t>(rest*(std::int64_t{1}<<30));
  DeepseekV41PoolOptions o;
  for(const auto& v:c.at("compress_ratios").array())o.compress_ratios.push_back(v.integer());
  for(const auto& v:c.at("kv_source_layer_ids").array())o.kv_source_layer_ids.push_back(v.integer());
  o.head_dim=n("head_dim");o.rope_dim=n("qk_rope_head_dim");o.index_head_dim=n("index_head_dim");
  o.window=n("sliding_window");
  // Packages with the SM100 FP4 indexer (kernel_dispatch "dsv41_indexer") keep
  // FP4 index keys and 128-slot index pages (DeepGEMM paged logits
  // need a 512-byte page stride); other packages use FP8 keys and 64 slots.
  const auto index_policy=deepseek_v41_indexer_policy(*kernels_);
  o.index_page_size=index_policy.index_page_size;
  o.fp4_index=index_policy.deep_gemm;
  if(args.dspark)o.speculative_num_draft_tokens=draft_model_->draft_config().gamma+1;
  // Shared create_memory_pool_configurator -> DSV4PoolConfigurator; V4.1 has
  // no swa_full_tokens_ratio override, so an unset ratio selects cap mode.
  auto sizing=deepseek_v41_pool_geometry(o);
  sizing.end_layer=n("num_hidden_layers");
  sizing.context_length=args.context;
  sizing.max_running_requests=args.max_requests;sizing.chunked_prefill_size=args.chunked_prefill_size;
  sizing.attn_dp_size=topology.attn_dp_size();
  sizing.swa_full_tokens_ratio=args.swa_full_tokens_ratio;
  sizing.disable_radix_cache=args.disable_radix_cache;sizing.disable_overlap_schedule=args.disable_overlap_schedule;
  sizing.speculative=args.dspark;
  if(args.dspark) {
    // DSpark resolves speculative_num_steps and eagle_topk to 1.
    sizing.speculative_num_steps=sizing.speculative_eagle_topk=1;
    sizing.speculative_num_draft_tokens=sizing.alloc_len_per_decode=o.speculative_num_draft_tokens;
  }
  const DSV4PoolConfigurator configurator(std::move(sizing));
  // Allocate the same target/stage geometry the shared configurator priced;
  // checkpoint entries for NEXTN are owned by the draft worker.
  o.compress_ratios=configurator.stage_compress_ratios();
  o.kv_source_layer_ids=configurator.stage_kv_source_layer_ids();
  auto pools=configurator.calculate_pool_sizes(available);
  if(args.rank==0)std::cerr<<deepseek_v4_pool_sizes_log(pools)<<'\n';
  // A user cap re-derives the pools.
  if(args.max_total_tokens && args.max_total_tokens<pools.max_total_num_tokens) {
    pools=configurator.calculate_pool_sizes_from_max_tokens(args.max_total_tokens);
    if(args.rank==0)std::cerr<<deepseek_v4_pool_sizes_log(pools)<<'\n';
  }
  pools.max_running_requests=configurator.resolve_max_num_reqs(pools.max_total_num_tokens);
  pools=configurator.finalize_with_max_running_requests(pools);
  const DeepseekV41PoolSizes sizes{.full_tokens=pools.max_total_num_tokens,
      .swa_tokens=pools.swa_max_total_num_tokens,.max_running_requests=pools.max_running_requests,
      .c2_state_rows=configurator.c2_state_rows(pools.max_running_requests)};
  if(args.rank==0)std::cerr<<"V4.1 memory profile: pre="<<pre_load_available
      <<" post="<<post_load_available<<" fraction="<<args.mem_fraction_static
      <<" pool="<<available<<" max_total_num_tokens="<<sizes.full_tokens<<'\n';
  pool_=std::make_unique<DeepseekV41KvPool>(o,sizes,device);
  memory_trace_phase(args.device,"kv_pool");
  if(args.dspark)draft_model_->bind_cache(o,sizes,device);
  memory_trace_phase(args.device,"draft_kv_pool");
  cache_=std::make_unique<DeepseekV41RequestCache>(*pool_,sizes.max_running_requests,physical_context,
      sizes.full_tokens,sizes.swa_tokens,o.page_size,device);
  memory_trace_phase(args.device,"request_cache");
  auto attention=std::make_unique<DeepseekV4AttnBackend>(*parameters_,c,*kernels_,*ops_,*flash_,*pool_,tp,o.page_size,
      std::move(uncompressed),std::move(compressed),args.decoder_swa_bounded_replay,args.dspark,args.fused_indexer_prefill);
  attention_=attention.get();
  memory_trace_phase(args.device,"attention_backend");
  executable_->bind_cache(*attention_,*pool_,std::move(history),cache_->table(),cache_->mapping());
  if(args.dspark)executable_->configure_dspark(draft_model_->draft_config().target_layers);
  runner_->configure_request_capacity(cache_->table().size(0));
  runner_->bind_request_pool(cache_->request_pool());
  runner_->alloc_memory_pool();
  if (draft_worker_) {
    draft_worker_->runner().bind_request_pool(runner_->request_pool());
    draft_worker_->runner().alloc_memory_pool();
  }
  runner_->init_attention_backends(std::move(attention));
  if (draft_worker_) draft_worker_->runner().init_attention_backends();
  memory_trace_phase(args.device,"memory_pools_and_backends");
  info_.vocab_size=n("vocab_size");info_.kv_page_size=o.page_size;
  info_.kv_page_count=sizes.full_tokens/o.page_size;info_.swa_kv_page_count=sizes.swa_tokens/o.page_size;
  info_.sliding_window_size=o.window;info_.max_running_requests=sizes.max_running_requests;
  // apply_deepseek_v4_defaults (V4.1 maps to DeepseekV4ForCausalLM): DSV4
  // attention and FP8 KV; the experts run --moe-runner-backend (DeepseekV2MoE).
  info_.mem_fraction_static=args.mem_fraction_static;
  info_.attention_backend="dsv4";info_.kv_cache_dtype="fp8_e4m3";
  // Unset or auto runs TRT-LLM experts when the package has them (the SM100/SM103
  // package), the same check the model adapter makes.
  const bool trtllm_moe=package_->manifest().find_flashinfer_module("trtllm_fused_moe")!=nullptr;
  info_.moe_runner_backend=(args.moe_runner_backend.empty() || args.moe_runner_backend=="auto") &&
      trtllm_moe ? "flashinfer_mxfp4" : args.moe_runner_backend;
  info_.prefix_cache_coverage.replay_tail_tokens =
      attention_->prefix_cache_replay_tail_tokens();
  info_.supports_input_logprobs=true;
  info_.engram_history_width=n("engram_max_ngram_size")-1;
  info_.engram_history_dtype=parameters_->vision()?at::kLong:at::kInt;
  const auto& eos=c.at("eos_token_id");
  if(eos.is_array())for(const auto& id:eos.array())info_.eos_token_ids.push_back(id.integer());
  else if(!eos.is_null())info_.eos_token_ids.push_back(eos.integer());
  if(args.dspark) {
    info_.image_speculative_mode=ImageSpeculativeMode::PrefillOnly;
    info_.speculative.kind=Info::Speculative::Kind::kDSparkRound;
    info_.speculative.num_steps=1;info_.speculative.eagle_topk=1;
    info_.speculative.num_draft_tokens=draft_model_->draft_config().gamma+1;
    info_.speculative.alloc_len_per_decode=info_.speculative.num_draft_tokens;
    // get_cuda_graph_batch_size_alignment: attention-TP aligned under DP.
    if(args.cuda_graph)
      dspark_graph_batches_=get_batch_sizes_to_capture(
          parse_cuda_graph_batch_sizes(args.cuda_graph_batch_sizes),sizes.max_running_requests,
          dp_attention_ ? topology.attn_tp_size() : 1);
  }
  // This shared workspace is initialized after KV sizing and allocation,
  // before graph warmup/capture: charging it to the KV profile would shrink
  // the effective user cap. FlashInfer all-reduce is enabled independently of
  // --disable-custom-all-reduce. Configure the shared communicator explicitly:
  // the legacy NcclGroup constructor's disable switch also suppresses its
  // FlashInfer argument.
  // Packages listing a layout in dsv41_prefer_custom_all_reduce use the custom
  // push plane instead, for plain all-reduces too.
  bool prefer_custom=false;
  if(!args.disable_custom_all_reduce && group_->custom_all_reduce()) {
    const auto& files=package_->manifest().data_files();
    if(std::any_of(files.begin(),files.end(),[](const auto& f){return f.name=="kernel_dispatch";})) {
      const auto& dispatch=kernels_->data("kernel_dispatch").object();
      if(const auto it=dispatch.find("dsv41_prefer_custom_all_reduce");it!=dispatch.end()) {
        const auto& entry=it->second.object();
        bool world=false;
        for(const auto& w:entry.at("world_sizes").array())world|=w.integer()==args.world_size;
        prefer_custom=world && entry.at("hidden_size").integer()==n("hidden_size");
      }
    }
  }
  if(args.world_size>1 && !args.enforce_disable_flashinfer_allreduce_fusion && !prefer_custom) {
    const auto* recipe=package_->manifest().find_flashinfer_module("trtllm_comm");
    if(!recipe)throw std::runtime_error("V4.1 package lacks trtllm_comm runtime recipe");
    const auto worlds=recipe->selectors.find("world_sizes"), alignment=recipe->selectors.find("element_alignment");
    if(worlds==recipe->selectors.end() || alignment==recipe->selectors.end())
      throw std::runtime_error("trtllm_comm recipe lacks collective capabilities");
    std::istringstream supported(worlds->second);std::string value;bool eligible=false;
    while(std::getline(supported,value,','))eligible|=std::stoll(value)==args.world_size;
    const auto elements=std::stoll(alignment->second);
    if(elements<=0)throw std::runtime_error("invalid trtllm_comm element alignment");
    eligible=eligible && n("hidden_size")%elements==0 &&
        cuda_peer_access_available(collective_group_devices(*group_));
    const auto preflight=eligible ? flashinfer_workspace_preflight(group_->devices(),
        kFuseAllreduceMaxBatchSize,n("hidden_size"),2) : FlashinferWorkspacePreflight{};
    const auto votes=group_->all_gather_bytes({static_cast<std::uint8_t>(eligible && preflight.proceed)});
    if(std::all_of(votes.begin(),votes.end(),[](const auto& vote){return vote.front()!=0;})) {
      group_->set_flashinfer_allreduce(kernels_->flashinfer_module("trtllm_comm").path,args.rendezvous,
          kFuseAllreduceMaxBatchSize,n("hidden_size"));
      apply_flashinfer_allreduce_tuning(*group_,*kernels_,"V4.1 collective");
    } else {
      std::cerr<<"V4.1: FlashInfer collective unavailable for this topology/workspace; using NCCL\n";
    }
  }
  CudaGraphInit graphs;
  memory_trace_phase(args.device,"flashinfer_all_reduce");
  if(args.cuda_graph && !args.dspark) {
    // get_cuda_graph_batch_size_alignment: the MoE TP gather needs a gathered
    // buffer under attention DP, so buckets align to the attention-TP size.
    const auto buckets=get_batch_sizes_to_capture(
        parse_cuda_graph_batch_sizes(args.cuda_graph_batch_sizes),sizes.max_running_requests,
        dp_attention_ ? topology.attn_tp_size() : 1);
    graphs.decode=executable_->decode_graph_init(*runner_,buckets);
    decode_graph_batches_=buckets;
  }
  if(!args.prefill_cuda_graph_bs.empty()) {
    if(dp_attention_)
      throw std::invalid_argument("V4.1 breakable prefill CUDA graphs do not support attention DP yet; "
                                  "use --cuda-graph-backend-prefill disabled");
    const auto& buckets=args.prefill_cuda_graph_bs;
    graphs.prefill=executable_->prefill_graph_init(*runner_,buckets,
        std::min({buckets.back(),sizes.full_tokens,args.context}));
  }
  runner_->init_cuda_graphs(std::move(graphs));
  memory_trace_phase(args.device,"target_cuda_graphs");
  memory_trace_blocks(args.device,"target_worker");
}
DecodeGraphState DeepseekV41TpModelWorker::decode_cuda_graph_state() const {
  const auto* graphs=dynamic_cast<CudaGraphRunner*>(runner_->decode_graph_runner());
  return graphs?graphs->state():DecodeGraphState{};
}
std::size_t DeepseekV41TpModelWorker::decode_cuda_graph_node_count(const DecodeGraphKey& key) const {
  const auto* graphs=runner_->decode_graph_runner();return graphs?graphs->node_count(key):0;
}
void DeepseekV41TpModelWorker::invalidate_decode_cuda_graphs() {
  if(auto* graphs=dynamic_cast<CudaGraphRunner*>(runner_->decode_graph_runner()))graphs->invalidate();
}
ModelRunnerOutput DeepseekV41TpModelWorker::forward(ForwardBatch& batch) {
  if(batch.forward_mode==ForwardMode::EXTEND && info_.engram_history_width && !batch.engram_history.defined())
    throw std::invalid_argument("V4.1 extend requires scheduler predecessor history");
  for(std::size_t i=0;i<batch.req_pool_indices_cpu.size();++i) {
    const auto length=cache_->length(rows_.at(batch.req_pool_indices_cpu[i]));
    const auto prefix=batch.forward_mode==ForwardMode::DECODE?batch.seq_lens_cpu.at(i)-1:
      batch.extend_prefix_lens_cpu.value().at(i);
    if(length!=prefix)throw std::invalid_argument("V4.1 batch prefix disagrees with committed request length");
  }
  auto result=runner_->forward(batch);
  for(std::size_t i=0;i<batch.req_pool_indices_cpu.size();++i)
    cache_->commit(rows_.at(batch.req_pool_indices_cpu[i]),batch.seq_lens_cpu.at(i));
  return result;
}
std::unique_ptr<Sampler::Pending> DeepseekV41TpModelWorker::launch_sample(at::Tensor& logits,const SamplingBatchInfo& info) {
  return runner_->sampler().launch(logits,info);
}
std::vector<SampledToken> DeepseekV41TpModelWorker::collect_sample(Sampler::Pending& pending) {
  return runner_->sampler().collect(pending);
}
MLPSyncBatchInfo::Exchange DeepseekV41TpModelWorker::dp_attention_device_exchange() {
  if(!dp_attention_)throw std::logic_error("V4.1 worker has no attention DP");
  return make_mlp_sync_device_exchange(group_);
}
void DeepseekV41TpModelWorker::set_dp_attention_cpu_exchange(MLPSyncBatchInfo::Exchange exchange) {
  if(!dp_attention_ || !exchange)return;
  runner_->set_tp_cpu_group(MLPSyncBatchInfo::tp_cpu_all_gather(std::move(exchange)));
}
std::optional<DecodeStep> DeepseekV41TpModelWorker::launch_decode_step(
    std::span<const std::int64_t> slots,std::span<const std::int64_t> positions,
    std::span<const std::int64_t> seeds,std::span<const std::int64_t> tracks,
    const SamplingBatchInfo* sampling) {
  if (static_cast<std::int64_t>(slots.size())>max_decode_step_batch()) return std::nullopt;
  return relay_decode_step(slots,positions,seeds,tracks,sampling,nullptr);
}
DecodeStep DeepseekV41TpModelWorker::launch_dp_decode_step(const ScheduleBatch& mlp_sync,
    std::span<const std::int64_t> slots,std::span<const std::int64_t> positions,
    std::span<const std::int64_t> seeds,std::span<const std::int64_t> tracks,
    const SamplingBatchInfo* sampling,const DecodeInput* input) {
  if(input)throw std::logic_error("V4.1 decode steps take host seeds");
  if(!dp_attention_ || static_cast<std::int64_t>(slots.size())>max_decode_step_batch())
    throw std::logic_error("synchronized DP decode step exceeds the decode graph buckets");
  return relay_decode_step(slots,positions,seeds,tracks,sampling,&mlp_sync);
}
DecodeStep DeepseekV41TpModelWorker::relay_decode_step(
    std::span<const std::int64_t> slots,std::span<const std::int64_t> positions,
    std::span<const std::int64_t> seeds,std::span<const std::int64_t> tracks,
    const SamplingBatchInfo* sampling,const ScheduleBatch* mlp_sync) {
  return runner_->decode_relay().launch(slots,positions,seeds,tracks,sampling,
      [this](ForwardBatch& batch) {
        for (std::size_t i=0;i<batch.req_pool_indices_cpu.size();++i)
          if (batch.seq_lens_cpu[i]>cache_->table().size(1))
            throw std::invalid_argument("V4.1 decode position exceeds KV capacity");
        batch.seq_lens=batch.seq_lens.to(at::kInt);
        batch.out_cache_loc=cache_->table().flatten().index_select(0,
            batch.req_pool_indices*cache_->table().size(1)+batch.positions).to(at::kLong);
        return forward(batch);
      },nullptr,mlp_sync);
}
void DeepseekV41TpModelWorker::sample_decode_step(DecodeStep& step,const SamplingBatchInfo& sampling) {
  runner_->decode_relay().sample(step,sampling);
}
std::vector<SampledToken> DeepseekV41TpModelWorker::collect_decode_step(DecodeStep& step) {
  return runner_->decode_relay().collect(step);
}

void DeepseekV41TpModelWorker::begin_external_sequence(std::int64_t slot,std::int64_t recurrent,std::int64_t prefix) {
  if(recurrent>0)unsupported();
  rows_.emplace(slot,cache_->begin(slot,prefix));
  executable_->restore_history(slot,{});
}
void DeepseekV41TpModelWorker::assign_kv_locations(std::int64_t slot,std::int64_t start,std::span<const std::int32_t> locations) {
  const KvLocationWrite write{slot,start,locations};assign_kv_locations_batch({&write,1});
}
void DeepseekV41TpModelWorker::assign_kv_locations_batch(std::span<const KvLocationWrite> writes) {
  std::vector<RequestToTokenPool::RowWrite> batch;
  for(const auto& w:writes)batch.push_back({rows_.at(w.state_slot),w.start,w.locations});
  cache_->assign(batch);
}
void DeepseekV41TpModelWorker::end_kv_sequence(std::int64_t slot) {
  // The model owns Engram history and the request cache clears the pending
  // compression state before releasing the row.
  executable_->end_sequence(slot);cache_->end(rows_.at(slot));rows_.erase(slot);
}
std::int64_t DeepseekV41TpModelWorker::kv_sequence_length(std::int64_t slot) const {return cache_->length(rows_.at(slot));}
HiCacheDevicePools DeepseekV41TpModelWorker::get_hicache_device_pools() const {
  // DSpark is the only V4.1 speculative worker; its compressed-KV draft is
  // packed.
  if(info_.speculative_enabled() && !draft_model_)
    throw std::logic_error("HiCache packed draft pool descriptors are not attached");
  HiCacheCompressedDevicePool compressed;
  compressed.infos=pool_->get_device_pool_infos();
  const auto& swa=std::get<PagedBufferInfo>(compressed.infos.front().buffer_info);
  std::vector<int> layers;
  for(std::size_t l=0;l<swa.buffers.size();++l) {
    compressed.stage_layer_ids.push_back(static_cast<std::int64_t>(l));
    layers.push_back(static_cast<int>(l));
  }
  compressed.page_size=compressed.swa_page_size=info_.kv_page_size;
  compressed.full_size=info_.kv_page_count*info_.kv_page_size;
  compressed.swa_size=info_.swa_kv_page_count*info_.kv_page_size;
  compressed.kv_cache_dtype=resolve_kv_cache_dtype(info_.kv_cache_dtype,at::kBFloat16);
  auto* pool=pool_.get();
  compressed.register_layer_transfer_counter=[pool,layers](LayerDoneCounter* counter) {
    pool->register_layer_transfer_counter(counter,layers);
  };
  if(draft_model_)compressed.packed_drafts.push_back(draft_model_->get_device_pool_infos());
  HiCacheDevicePools pools;
  pools.compressed=std::move(compressed);
  pools.kernels=kernels_;
  return pools;
}
std::int64_t DeepseekV41TpModelWorker::kv_page_table_entries() const {return (cache_->table().size(1)+info_.kv_page_size-1)/info_.kv_page_size;}
void DeepseekV41TpModelWorker::sync_kv_mapping(const SwaMappingUpdate& update,
                                               std::span<const std::int64_t> mapping) {
  cache_->sync_mapping(update, mapping);
}
}  // namespace qvac_grid
