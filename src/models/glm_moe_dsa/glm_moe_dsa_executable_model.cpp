#include "qvac_grid/models/glm_moe_dsa/glm_moe_dsa_executable_model.h"

#include "qvac_grid/kernels/aot_kernel_package.h"
#include "qvac_grid/distributed/collective_topology.h"
#include "qvac_grid/distributed/parallel_topology.h"
#include "qvac_grid/kernels/autotune_table.h"
#include "qvac_grid/kernels/deep_gemm_aot.h"
#include "qvac_grid/model_executor/cuda_graph_input_staging.h"
#include "qvac_grid/model_executor/cuda_graph_runner.h"
#include "qvac_grid/kernels/cuda_kernel_capabilities.h"
#include "qvac_grid/speculative/eagle_worker.h"
#include "qvac_grid/distributed/flashinfer_allreduce.h"
#include "qvac_grid/managers/overlap_utils.h"
#include "qvac_grid/managers/scheduler_components/dp_attn.h"
#include "qvac_grid/model_executor/decode_graph_schedule.h"
#include "qvac_grid/model_executor/forward_context.h"
#include "qvac_grid/models/glm_moe_dsa/glm_moe_dsa_draft_model.h"
#include "qvac_grid/models/glm_moe_dsa/glm_moe_dsa_eagle_backend.h"
#include "qvac_grid/managers/draft_tp_worker.h"
#include "qvac_grid/speculative/spec_info.h"
#include "qvac_grid/model_loader/torch_checkpoint.h"
#include "qvac_grid/mem_cache/dsa_kv_pool.h"
#include "qvac_grid/layers/attention/dsa_attention_backend.h"
#include "qvac_grid/layers/attention/dsa_layer_pattern.h"
#include "qvac_grid/kernels/topk_ops.h"
#include "qvac_grid/mem_cache/kv_cache_configurator.h"
#include "qvac_grid/mem_cache/allocation_sizing.h"
#include "qvac_grid/layers/logits_processor.h"
#include "qvac_grid/layers/quantization/fp8.h"
#include "qvac_grid/managers/scheduler_options.h"
#include "qvac_grid/managers/scheduler_process.h"
#include "qvac_grid/distributed/nccl_group.h"
#include "qvac_grid/distributed/dp_row_transport.h"
#include "qvac_grid/kernels/package_kernels.h"
#include "qvac_grid/sampling/sampling_backend.h"
#include "qvac_grid/entrypoints/server_args.h"
#include "qvac_grid/model_executor/memory_defaults.h"

#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime_api.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <stdexcept>

namespace qvac_grid {

// ---- ExecutableModel -------------------------------------------------------
GlmMoeDsaExecutableModel::GlmMoeDsaExecutableModel(GlmMoeDsaConfig config, Build build,
                                                   RotaryCacheReservation reservation)
    : config_(std::move(config)), vocab_size_(config_.vocab_size), build_(std::move(build)),
      rope_reservation_(std::move(reservation)) {
  if (!build_) throw std::invalid_argument("GlmMoeDsa executable model needs a module builder");
}

void GlmMoeDsaExecutableModel::load_weights() {
  if (model_) throw std::logic_error("GlmMoeDsa weights are already loaded");
  model_ = build_();
  build_ = {};
  if (!model_) throw std::logic_error("GlmMoeDsa module builder returned no model");
}

RotaryCacheReservation GlmMoeDsaExecutableModel::rotary_cache_reservation() const {
  auto reservation = rope_reservation_;
  if (model_) reservation.caches = {&model_->rope()};
  return reservation;
}

GlmMoeDsaModel& GlmMoeDsaExecutableModel::model() const {
  if (!model_) throw std::logic_error("GlmMoeDsa model used before loading");
  return *model_;
}

void GlmMoeDsaExecutableModel::bind_pools(GlmMoeDsaPools pools) {
  if (!model_ || pools_.requests || !pools.requests || !pools.dsa)
    throw std::logic_error("GlmMoeDsa binds its profiled DSA pools once, after loading");
  pools_ = std::move(pools);
  active_.assign(pools_.requests->size() + 1, false);
}

void GlmMoeDsaExecutableModel::alloc_memory_pool() {
  if (!pools_.requests) throw std::logic_error("GlmMoeDsa alloc_memory_pool requires its profiled pools");
}

ModelRunnerOutput GlmMoeDsaExecutableModel::forward(ForwardBatch& batch, std::int64_t split) {
  if (split != 1 || (batch.forward_mode != ForwardMode::EXTEND &&
                     batch.forward_mode != ForwardMode::DECODE &&
                     batch.forward_mode != ForwardMode::IDLE))
    throw std::invalid_argument("GlmMoeDsaForCausalLM supports ordinary unsplit extend/decode batches");
  ModelRunnerOutput result;
  // An attention-DP idle shard (synchronized counts) joins every layer's DP
  // gather and the logits' collectives over its padding rows.
  if (batch.forward_mode == ForwardMode::IDLE && !batch.global_num_tokens_cpu) return result;
  if (batch.prefill_cuda_graph_num_tokens > 0)
    throw std::logic_error("GlmMoeDsaForCausalLM has no prefill CUDA graphs");
  // ModelRunner planned this eager batch (init_forward_metadata).
  if (!batch.forward_metadata_ready && batch.forward_mode != ForwardMode::IDLE)
    throw std::logic_error("GlmMoeDsa eager forward requires runner-planned attention metadata");
  auto hidden = model().forward(batch);
  result.logits_output = model().logits(hidden, batch);
  result.state_updated = true;
  return result;
}

void GlmMoeDsaExecutableModel::begin_external_sequence(std::int64_t row, std::int64_t) {
  if (row <= 0 || static_cast<std::size_t>(row) >= active_.size())
    throw std::out_of_range("GlmMoeDsa request row outside the profiled pool");
  if (active_[row]) throw std::logic_error("GlmMoeDsa request row is already active");
  active_[row] = true;
}

void GlmMoeDsaExecutableModel::end_sequence(std::int64_t row) {
  if (row > 0 && static_cast<std::size_t>(row) < active_.size()) active_[row] = false;
}

void GlmMoeDsaExecutableModel::reset_state() { std::fill(active_.begin(), active_.end(), false); }

namespace {
// Decode graph inputs; ModelRunner's CudaGraphRunner owns capture/replay and
// the DSA backend owns its static decode metadata.
class GlmMoeDsaDecodeGraph final : public CudaGraphModel {
 public:
  GlmMoeDsaDecodeGraph(GlmMoeDsaExecutableModel& model, ModelRunner& runner, std::int64_t rows)
      : model_(model), runner_(runner) {
    batch_.device = runner.device();
    batch_.forward_mode = ForwardMode::DECODE;
    batch_.batch_size = rows;
    batch_.can_run_decode_cuda_graph = true;
    const auto opts = at::TensorOptions().device(batch_.device);
    batch_.input_ids = at::zeros({rows}, opts.dtype(at::kLong));
    batch_.positions = at::zeros({rows}, opts.dtype(at::kLong));
    batch_.out_cache_loc = at::zeros({rows}, opts.dtype(at::kLong));
    batch_.req_pool_indices = at::zeros({rows}, opts.dtype(at::kLong));
    batch_.seq_lens = at::ones({rows}, opts.dtype(at::kInt));
    batch_.seq_lens_cpu.assign(rows, 1);
    batch_.req_pool_indices_cpu.assign(rows, 0);
  }
  AttentionBackend* attention_backend() override { return runner_.attention_backend(); }
  ForwardBatch* attention_capture_batch() override { return &batch_; }
  ForwardBatch& attention_replay_batch(ForwardBatch& live) override {
    stage_attention(live);
    return batch_;
  }
  at::Tensor prepare_replay(ForwardBatch& live) override { stage_inputs(live); return {}; }
  void restore_replay(ForwardBatch& live, const at::Tensor&) override {
    stage_attention(live);
    stage_inputs(live);
  }
  void prepare_capture() override {
    batch_.input_ids.zero_(); batch_.positions.zero_(); batch_.out_cache_loc.zero_();
    batch_.req_pool_indices.zero_(); batch_.seq_lens.fill_(1);
    batch_.seq_lens_cpu.assign(batch_.batch_size, 1);
    batch_.req_pool_indices_cpu.assign(batch_.batch_size, 0);
    attention_backend()->init_forward_metadata_out_graph(batch_, true);
  }
  at::Tensor forward() override { return model_.forward_decode_graph(batch_); }
  void capture_barrier() override { if (auto group = runner_.group()) group->barrier(); }
  void with_capture_context(const std::function<void()>& capture) override {
    // graph_capture(): TP, then the attention-TP subgroup under attention DP.
    auto collectives = runner_.graph_capture();
    capture();
    collectives.finish();
  }
 private:
  void stage_attention(const ForwardBatch& live) {
    const auto n = live.batch_size;
    // An attention-DP idle shard replays its peers' bucket over padding rows.
    if (n < 0 || (n == 0 && !runner_.dp_attention_enabled()) || n > batch_.batch_size || live.seq_lens_cpu.size() != static_cast<std::size_t>(n) ||
        live.req_pool_indices_cpu.size() != static_cast<std::size_t>(n))
      throw std::invalid_argument("GlmMoeDsa decode graph has inconsistent live rows");
    batch_.seq_lens_cpu.assign(batch_.batch_size, 1);
    batch_.req_pool_indices_cpu.assign(batch_.batch_size, 0);
    std::copy(live.seq_lens_cpu.begin(), live.seq_lens_cpu.end(), batch_.seq_lens_cpu.begin());
    std::copy(live.req_pool_indices_cpu.begin(), live.req_pool_indices_cpu.end(),
              batch_.req_pool_indices_cpu.begin());
    stage_graph_rows(batch_.seq_lens, live.seq_lens.narrow(0, 0, n), 1);
    stage_graph_rows(batch_.req_pool_indices, live.req_pool_indices.narrow(0, 0, n));
  }
  void stage_inputs(const ForwardBatch& live) {
    if (live.input_embeds.defined() || live.replace_embeds.defined())
      throw std::invalid_argument("GlmMoeDsa decode graphs require token IDs");
    const auto n = live.batch_size;
    stage_graph_rows(batch_.input_ids, live.input_ids.narrow(0, 0, n));
    stage_graph_rows(batch_.positions, live.positions.narrow(0, 0, n));
    stage_graph_rows(batch_.out_cache_loc, live.out_cache_loc.narrow(0, 0, n));
  }
  GlmMoeDsaExecutableModel& model_;
  ModelRunner& runner_;
  ForwardBatch batch_;
};
}  // namespace

at::Tensor GlmMoeDsaExecutableModel::forward_decode_graph(ForwardBatch& batch) {
  auto hidden = model().forward(batch);
  return model().logits(hidden, batch).next_token_logits;
}

LogitsProcessorOutput GlmMoeDsaExecutableModel::forward_target_verify(ForwardBatch& batch) {
  if (!is_target_verify(batch.forward_mode) || !batch.spec_info ||
      batch.spec_info->uniform_verify_tokens() <= 0 ||
      batch.capture_hidden_mode != CaptureHiddenMode::FULL)
    throw std::invalid_argument("GlmMoeDsa target verify needs a fixed-width EAGLE window and FULL capture");
  get_attn_backend().init_forward_metadata(batch);
  auto hidden = model().forward(batch);
  return model().logits(hidden, batch);
}

CudaGraphInit::Decode GlmMoeDsaExecutableModel::decode_graph_init(ModelRunner& runner,
    const std::vector<std::int64_t>& buckets) {
  if (buckets.empty() || !runner.attention_backend() || runner.decode_graph_runner())
    throw std::invalid_argument("GlmMoeDsa decode graph setup requires buckets, a backend and no graphs");
  CudaGraphInit::Decode init;
  init.batch_sizes = buckets;
  init.capture_scope = [&runner, max_bs = buckets.back()](const std::function<void()>& capture) {
    runner.attention_backend()->init_cuda_graph_state(max_bs, max_bs);
    capture();
  };
  init.make_model = [this, &runner](const DecodeGraphKey& key) -> std::unique_ptr<CudaGraphModel> {
    return std::make_unique<GlmMoeDsaDecodeGraph>(*this, runner, key.batch_size);
  };
  return init;
}

// ---- TpModelWorker ---------------------------------------------------------
GlmMoeDsaTpModelWorker::GlmMoeDsaTpModelWorker(std::unique_ptr<ModelRunner> runner, Info info)
    : runner_(std::move(runner)), info_(std::move(info)) {
  if (!runner_ || runner_->architecture() != "GlmMoeDsaForCausalLM" ||
      info_.vocab_size != runner_->model().vocab_size() || info_.kv_page_size <= 0 ||
      info_.kv_page_count <= 0 || info_.max_running_requests == 0 || info_.recurrent_state_capacity ||
      info_.sliding_window_size || info_.speculative_enabled())
    throw std::invalid_argument("GlmMoeDsa worker requires a plain ModelRunner and a profiled DSA pool");
}
GlmMoeDsaTpModelWorker::~GlmMoeDsaTpModelWorker() = default;

void GlmMoeDsaTpModelWorker::update_runtime_info() {
  info_.memory_usage = runner_->memory_usage;
  info_.prefill_cuda_graph_bs = runner_->captured_prefill_buckets();
}
void GlmMoeDsaTpModelWorker::begin_external_sequence(std::int64_t row, std::int64_t recurrent,
                                                     std::int64_t prefix) {
  runner_->begin_external_sequence(row, recurrent, prefix);
}
void GlmMoeDsaTpModelWorker::assign_kv_locations(std::int64_t row, std::int64_t start,
                                                 std::span<const std::int32_t> locations) {
  runner_->assign_kv_locations(row, start, locations);
}
void GlmMoeDsaTpModelWorker::end_kv_sequence(std::int64_t row) { runner_->end_kv_sequence(row); }
MLPSyncBatchInfo::Exchange GlmMoeDsaTpModelWorker::dp_attention_device_exchange() {
  return make_mlp_sync_device_exchange(runner_->group());
}
DecodeStep GlmMoeDsaTpModelWorker::launch_dp_decode_step(const ScheduleBatch& mlp_sync,
    std::span<const std::int64_t> rows, std::span<const std::int64_t> positions,
    std::span<const std::int64_t> seeds, std::span<const std::int64_t> tracks,
    const SamplingBatchInfo* sampling, const DecodeInput* input) {
  return runner_->launch_decode_step(rows, positions, seeds, tracks, sampling, input, &mlp_sync);
}
std::int64_t GlmMoeDsaTpModelWorker::max_decode_step_batch() const {
  const auto state = decode_cuda_graph_state();
  return state.batch_sizes.empty() ? 0 : state.batch_sizes.back();
}
std::optional<DecodeStep> GlmMoeDsaTpModelWorker::launch_decode_step(
    std::span<const std::int64_t> rows, std::span<const std::int64_t> positions,
    std::span<const std::int64_t> seeds, std::span<const std::int64_t> tracks,
    const SamplingBatchInfo* sampling) {
  if (static_cast<std::int64_t>(rows.size()) > max_decode_step_batch()) return std::nullopt;
  return runner_->launch_decode_step(rows, positions, seeds, tracks, sampling);
}
void GlmMoeDsaTpModelWorker::sample_decode_step(DecodeStep& step, const SamplingBatchInfo& sampling) {
  runner_->decode_relay().sample(step, sampling);
}
std::vector<SampledToken> GlmMoeDsaTpModelWorker::collect_decode_step(DecodeStep& step) {
  return runner_->decode_relay().collect(step);
}
DecodeGraphState GlmMoeDsaTpModelWorker::decode_cuda_graph_state() const {
  auto* graph = static_cast<CudaGraphRunner*>(runner_->decode_graph_runner());
  return graph ? graph->state() : DecodeGraphState{};
}
std::size_t GlmMoeDsaTpModelWorker::decode_cuda_graph_node_count(const DecodeGraphKey& key) const {
  auto* graph = runner_->decode_graph_runner();
  return graph ? graph->node_count(key) : 0;
}
void GlmMoeDsaTpModelWorker::invalidate_decode_cuda_graphs() {
  if (auto* graph = static_cast<CudaGraphRunner*>(runner_->decode_graph_runner())) graph->invalidate();
}

// ---- Rank worker -----------------------------------------------------------
namespace {
GlmMoeDsaGeometry geometry_of(const GlmMoeDsaConfig& c, LinearParallelGroup tp) {
  GlmMoeDsaGeometry g;
  g.hidden_size = c.hidden_size;
  g.tp_rank = tp.rank_in_group;
  g.tp_size = tp.world_size;
  g.num_heads = c.num_attention_heads;
  g.local_heads = c.num_attention_heads / tp.world_size;
  g.q_lora_rank = c.q_lora_rank;
  g.kv_lora_rank = c.kv_lora_rank;
  g.qk_nope_head_dim = c.qk_nope_head_dim;
  g.qk_rope_head_dim = c.qk_rope_head_dim;
  g.v_head_dim = c.v_head_dim;
  g.softmax_scale = c.softmax_scale();
  g.rms_norm_eps = c.rms_norm_eps;
  g.rope_is_neox = !c.rope_interleave;
  g.index_n_heads = c.index_n_heads;
  g.index_head_dim = c.index_head_dim;
  g.index_topk = c.index_topk;
  g.indexer_rope_is_neox = !c.indexer_rope_interleave;
  g.weight_block_size = c.weight_block_size;
  return g;
}

GlmMoeDsaExecutableModel& target_of(ModelRunner& runner) {
  return dynamic_cast<GlmMoeDsaExecutableModel&>(runner.model());
}
}  // namespace

std::unique_ptr<TpModelWorker> make_glm_moe_dsa_rank_worker(
    const SchedulerProcessArguments& process, std::shared_ptr<FlashinferAllreduceRendezvous> rendezvous) {
  const auto& args = process.server_args;
  auto context = make_runtime_context(args);
  context.parallel.tp_rank = process.rank;
  context.parallel.ep_rank = ParallelTopology(context.parallel.tp_size, context.parallel.attn_dp_size,
                                              context.parallel.ep_size).moe_ep_rank(process.rank);
  context.parallel.local_devices = {process.device};
  context.parallel.validate_worker();
  const auto* manifest = std::getenv("QVAC_GRID_KERNEL_MANIFEST");
  if (!manifest || !*manifest)
    throw std::invalid_argument("QVAC_GRID_KERNEL_MANIFEST names no GlmMoeDsaForCausalLM package");
  const std::filesystem::path manifest_path(manifest);
  auto package = std::make_shared<AotKernelPackage>(KernelManifest::from_file(manifest_path),
                                                    manifest_path.parent_path());
  const auto config = GlmMoeDsaConfig::from_model_directory(context.model_directory);
  auto resolved = resolve_glm_moe_dsa_runtime_config(config, context);
  const auto width = resolved.speculative_width;
  if (!context.backend.random_seed)
    throw std::invalid_argument("GlmMoeDsa worker requires the resolved --random-seed");
  const auto device_index = context.parallel.local_devices.front();
  const at::Device device(at::kCUDA, device_index);
  int major = 0, minor = 0;
  C10_CUDA_CHECK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device_index));
  C10_CUDA_CHECK(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device_index));
  resolve_glm_moe_dsa_device_config(resolved, config, context.backend, major, minor);
  const LinearParallelGroup tp{context.parallel.tp_rank, context.parallel.tp_size};
  // Attention DP (--attn-dp-size): attention on this rank's DP shard over the
  // attention-TP group, dense/MoE TP over all ranks.
  const ParallelTopology topology(context.parallel.tp_size, context.parallel.attn_dp_size,
                                  context.parallel.ep_size);
  const bool dp_attention = topology.attn_dp_size() > 1;
  const bool enable_dp_lm_head = context.server_args && context.server_args->enable_dp_lm_head;
  if (enable_dp_lm_head && !dp_attention)
    throw std::invalid_argument("GlmMoeDsa --enable-dp-lm-head requires --attn-dp-size > 1");
  const LinearParallelGroup attn_tp = dp_attention
      ? LinearParallelGroup{topology.attn_tp_rank(context.parallel.tp_rank), topology.attn_tp_size()} : tp;

  auto kernels = std::make_shared<PackageKernels>(package, device_index);
  // The launch's chunk before attention DP split it across ranks: the MoE runs
  // over every shard's gathered rows.
  const auto launch_chunk = context.server_args && context.server_args->original_chunked_prefill_size != 0
      ? context.server_args->original_chunked_prefill_size : context.chunked_prefill_size;
  // DeepGEMM's FP8 kernels for every row count of a shape, compiled at its
  // first call on the first rank (the shared policy of DeepSeek V4); the other
  // ranks load them from the same cache.
  if (context.parallel.tp_rank == 0)
    kernels->deep_gemm().set_fp8_precompile(deep_gemm_precompile_m_list(launch_chunk));
  ModelRunnerConfig runner_config;
  runner_config.devices = context.parallel.local_devices;
  runner_config.profile_memory_before_load = true;
  runner_config.expert_location = ExpertLocationConfig{config.num_hidden_layers, config.n_routed_experts};
  runner_config.enable_torch_symm_mem = context.enable_torch_symm_mem;
  runner_config.collective_package = package.get();
  runner_config.disable_custom_all_reduce = context.disable_custom_all_reduce;
  runner_config.communication_hidden_size = config.hidden_size;
  // _flashinfer_allreduce_fusion_auto_enable: the TRT-LLM all-reduce fusion
  // workspace (FUSE_ALLREDUCE_MAX_BATCH_SIZE tokens) at TP > 1 on SM90/SM10x.
  if (resolved.flashinfer_allreduce_fusion_mnnvl &&
      !FlashinferMnnvlAllreduce::multicast_supported(device_index)) {
    // Without NVLink multicast the all-reduce and the RMSNorm run unfused.
    resolved.flashinfer_allreduce_fusion = false;
    resolved.flashinfer_allreduce_fusion_mnnvl = false;
  }
  if (resolved.flashinfer_allreduce_fusion && !resolved.flashinfer_allreduce_fusion_mnnvl) {
    runner_config.communication_module = kernels->flashinfer_module("trtllm_comm").path;
    runner_config.rendezvous = rendezvous;
    runner_config.communication_max_tokens = kFuseAllreduceMaxBatchSize;
  }
  runner_config.max_sequence_length = resolved.context_length;
  runner_config.sampling_kernels = kernels.get();
  runner_config.random_seed = *context.backend.random_seed;
  runner_config.sampling_backend = resolve_sampling_backend(context.backend.sampling_backend, false);
  if (dp_attention) {
    runner_config.dp_attention = DpAttentionConfig{topology, context.parallel.tp_rank, config.hidden_size};
    runner_config.dp_attention->speculative = width > 0;
  }
  auto runner = std::make_unique<ModelRunner>(runner_config);
  auto group = runner->group();
  std::optional<DpAttentionLogitsContext> dp_logits;
  if (dp_attention) {
    dp_logits = DpAttentionLogitsContext{*runner_config.dp_attention, group, runner->attention_tp_group()};
    // One TP rank per attention-DP shard: the MoE row gather rides the
    // custom all-reduce planes (collective; null on every rank when the group
    // or package cannot). A shard gathers at most its decode or verify rows
    // through it; larger gathers keep NCCL. Shared by the NEXTN draft.
    if (topology.attn_tp_size() == 1)
      dp_logits->row_transport = DpRowTransport::make(group, *kernels, config.hidden_size, at::kBFloat16,
          static_cast<std::int64_t>(context.requested_max_running_requests.value_or(
              context.max_running_requests)) * std::max<std::int64_t>(1, width),
          /*reduce_scatter_any_size=*/true);
    if (context.parallel.tp_rank == 0) {
      std::cerr << "GlmMoeDsa attention-DP MoE row transport: "
                << (dp_logits->row_transport ? "custom all-reduce planes" : "NCCL");
      // Routed experts over the gathered rows; the shared expert and dense
      // layers stay TP over every rank.
      if (topology.moe_ep_size() > 1)
        std::cerr << "; experts EP" << topology.moe_ep_size() << " x MoE TP" << topology.moe_tp_size()
                  << ", extend return "
                  << (topology.attn_tp_size() == 1 && topology.moe_ep_size() == topology.tp_size()
                          ? "reduce_scatterv" : "all-reduce + scatter");
      std::cerr << '\n';
    }
  }
  // The MNNVL fusion workspace replaces the TRT-LLM one; plain all-reduces
  // keep the group's custom all-reduce.
  std::shared_ptr<FlashinferMnnvlAllreduce> mnnvl;
  if (resolved.flashinfer_allreduce_fusion_mnnvl)
    mnnvl = std::make_shared<FlashinferMnnvlAllreduce>(
        kernels->flashinfer_module("trtllm_mnnvl_comm").path, device_index,
        context.parallel.tp_rank, context.parallel.tp_size, kFuseAllreduceMaxBatchSize,
        config.hidden_size, rendezvous);
  auto tuning = std::make_shared<AutotuneTable>(kernels->data("tuning"), context.parallel.local_devices);
  const auto pre = runner->pre_model_load_available_bytes();

  GlmMoeDsaModelContext model_context;
  model_context.kernels = kernels;
  model_context.tuning = tuning.get();
  model_context.device = device;
  model_context.tp = tp;
  model_context.attn_tp = attn_tp;
  model_context.dp = dp_logits;
  model_context.enable_dp_lm_head = enable_dp_lm_head;
  model_context.group = group;
  model_context.all_reduce = [group](const at::Tensor& x) {
    if (!group) return x;
    std::vector<at::Tensor> values{x};
    group->all_reduce_sum(values);
    return values.front();
  };
  model_context.fuse_allreduce = [group, mnnvl](std::int64_t tokens) {
    return group && (mnnvl || group->flashinfer_allreduce_enabled()) && tokens > 0 &&
           tokens <= kFuseAllreduceMaxBatchSize;
  };
  model_context.allreduce_residual_rmsnorm = [group, mnnvl, eps = config.rms_norm_eps](
      at::Tensor& hidden, at::Tensor& residual, const at::Tensor& gamma) {
    if (mnnvl) {
      if (!mnnvl->can_run(hidden))
        throw std::runtime_error("GlmMoeDsa: the FlashInfer MNNVL fusion workspace does not cover " +
                                 std::to_string(hidden.size(0)) + " tokens");
      auto [norm, res] = mnnvl->residual_rmsnorm(hidden, residual, gamma, eps);
      hidden = std::move(norm);
      residual = std::move(res);
      return;
    }
    std::vector<at::Tensor> h{hidden}, r{residual};
    if (!group || !group->all_reduce_residual_rmsnorm(h, r, {gamma}, eps))
      throw std::runtime_error("GlmMoeDsa: the FlashInfer all-reduce fusion workspace does not cover " +
                               std::to_string(hidden.size(0)) + " tokens");
    hidden = std::move(h.front());
    residual = std::move(r.front());
  };
  model_context.gatherer = make_logits_gatherer(group, *kernels,
      context.requested_max_running_requests.value_or(0), width, 1);
  model_context.moe_runner_backend = resolved.moe_runner_backend;
  model_context.alt_stream = c10::cuda::getStreamFromPool(false, device.index());
  model_context.context_length = resolved.context_length;
  auto& attention = model_context.attention;
  attention.geometry = geometry_of(config, attn_tp);
  attention.kv_cache_dtype = resolved.kv_cache_dtype;
  attention.prefill_backend = resolved.dsa_prefill_backend;
  attention.decode_backend = resolved.dsa_decode_backend;
  attention.page_size = resolved.page_size;
  attention.dense_prefill_kv_len_threshold = resolved.dense_prefill_kv_len_threshold;
  attention.use_gdc = cuda_arch_supports_pdl(device_index);
  attention.index_share_for_mtp_iteration = config.index_share_for_mtp_iteration;
  attention.runtime = std::make_shared<GlmMoeDsaDsaRuntime>();
  attention.runtime->topk = std::make_shared<TopkV2Ops>(*package, device_index);

  RotaryCacheReservation reservation;
  reservation.context_length = resolved.context_length;
  reservation.speculative_steps = width ? context.speculative_num_steps : 0;
  reservation.speculative_drafts = width;
  const auto directory = context.model_directory;
  auto model_context_ptr = std::make_shared<GlmMoeDsaModelContext>(model_context);
  auto build = [config, directory, model_context_ptr, kernels, tuning, tp, attn_tp, device, dp_attention,
                enable_dp_lm_head, fused = resolved.num_fused_shared_experts,
                runner = resolved.moe_runner_backend, ep = context.parallel.ep_size]() {
    GlmMoeDsaParameters::Options options;
    options.tp = tp;
    options.attn_tp = attn_tp;
    options.dp_attention = dp_attention;
    options.enable_dp_lm_head = enable_dp_lm_head;
    options.ep_size = ep;
    options.device = device;
    options.kernels = kernels.get();
    options.tuning = tuning;
    options.num_fused_shared_experts = fused;
    options.moe_runner_backend = runner;
    auto parameters = std::make_shared<GlmMoeDsaParameters>(config, options);
    TorchCheckpoint checkpoint(directory);
    (void)parameters->load(checkpoint);
    return std::make_unique<GlmMoeDsaModel>(std::move(parameters), *model_context_ptr);
  };
  ModelFactory factory;
  factory.make_model = [config, build, reservation](ModelRunner&) {
    return std::make_unique<GlmMoeDsaExecutableModel>(config, build, reservation);
  };
  runner->initialize_model(std::move(factory));
  auto& target = target_of(*runner);
  runner->initialize();

  // NEXTN (DeepseekModelNextN over the checkpoint's layer num_hidden_layers):
  // its own runner, loaded before the memory profile so the KV budget sees
  // its weights. Embedding and LM head are the target's.
  std::unique_ptr<DraftTpModelWorker> draft;
  GlmMoeDsaDraftModel* draft_model = nullptr;
  GlmMoeDsaAttentionSettings draft_attention = attention;
  if (width) {
    draft_attention.is_draft = true;
    draft_attention.speculative_width = width;
    draft_attention.runtime = std::make_shared<GlmMoeDsaDsaRuntime>();
    draft_attention.runtime->topk = attention.runtime->topk;
    auto draft_context = std::make_shared<GlmMoeDsaModelContext>(model_context);
    draft_context->attention = draft_attention;
    ModelRunnerConfig dc;
    dc.devices = context.parallel.local_devices;
    dc.state_slots = 2;
    dc.max_sequence_length = resolved.context_length;
    dc.init_collectives = false;
    dc.group = group;
    // The draft shares the target's DP geometry and attention-TP group.
    dc.dp_attention = runner_config.dp_attention;
    if (dc.dp_attention) dc.attention_tp_group = runner->attention_tp_group();
    auto draft_runner = std::make_unique<ModelRunner>(std::move(dc));
    const GlmMoeDsaModel& target_model = target.model();
    draft_runner->initialize_draft_model([&](ModelRunner&) {
      auto load = [config, directory, draft_context, kernels, tuning, tp, attn_tp, device, dp_attention,
                   &target_model, fused = resolved.draft_num_fused_shared_experts,
                   moe = resolved.moe_runner_backend, ep = context.parallel.ep_size]() {
        GlmMoeDsaParameters::Options options;
        options.tp = tp;
        options.attn_tp = attn_tp;
        options.dp_attention = dp_attention;
        // DeepseekModelNextN's MoE takes the same expert-parallel groups.
        options.ep_size = ep;
        options.device = device;
        options.kernels = kernels.get();
        options.tuning = tuning;
        options.nextn = true;
        options.num_fused_shared_experts = fused;
        options.moe_runner_backend = moe;
        auto parameters = std::make_shared<GlmMoeDsaParameters>(config, options);
        TorchCheckpoint checkpoint(directory);
        (void)parameters->load(checkpoint);
        return std::make_unique<GlmMoeDsaNextN>(std::move(parameters), *draft_context, target_model);
      };
      auto head = [&target_model](const at::Tensor& rows) { return target_model.head_logits(rows); };
      GlmMoeDsaDraftModel::DpHead dp_head;
      if (dp_attention)
        dp_head = [&target_model](const at::Tensor& rows, const ForwardBatch& batch) {
          return target_model.dp_head_logits(rows, batch);
        };
      // The draft proposes tokens from a block-FP8 copy of the LM head (half
      // the bytes each draft step streams). The target verifies every
      // proposal with its own BF16 head, so only the acceptance rate can
      // change, not the output.
      if (const auto weight = target_model.lm_head_weight();
          dp_attention && enable_dp_lm_head && weight.scalar_type() == at::kBFloat16 &&
          weight.size(0) % 128 == 0 && weight.size(1) % 128 == 0 && package_deep_gemm_scale_ue8m0(*kernels)) {
        const auto n = weight.size(0), k = weight.size(1);
        // Power-of-two scale per 128x128 block, in row chunks to bound the
        // fp32 temporaries; requant_weight_ue8m0 packs the scales.
        auto values = at::empty({n, k}, weight.options().dtype(at::kFloat8_e4m3fn));
        auto scales = at::empty({n / 128, k / 128}, weight.options().dtype(at::kFloat));
        constexpr std::int64_t kChunk = 128 * 64;
        for (std::int64_t row = 0; row < n; row += kChunk) {
          const auto rows = std::min(kChunk, n - row);
          auto blocks = weight.narrow(0, row, rows).to(at::kFloat).view({rows / 128, 128, k / 128, 128});
          auto scale = at::exp2(at::ceil(at::log2(blocks.abs().amax({1, 3}, true).clamp_min(1e-30) / 448.0)));
          values.narrow(0, row, rows).copy_((blocks / scale).to(at::kFloat8_e4m3fn).view({rows, k}));
          scales.narrow(0, row / 128, rows / 128).copy_(scale.view({rows / 128, k / 128}));
        }
        const auto [fp8, packed] = requant_weight_ue8m0(values, scales, {128, 128});
        // Compiles the kernels of the precompile row list before any capture.
        (void)deepgemm_w8a8_block_fp8_linear(*kernels, at::zeros({1, k}, weight.options()), fp8, packed, false);
        if (tp.rank_in_group == 0)
          std::cerr << "GlmMoeDsa NEXTN: draft LM head in block FP8, " << (fp8.nbytes() >> 20) << " MiB\n";
        dp_head = [fp8, packed, kernels](const at::Tensor& rows, const ForwardBatch&) {
          return deepgemm_w8a8_block_fp8_linear(*kernels, rows.contiguous(), fp8, packed, false);
        };
      }
      auto model = std::make_unique<GlmMoeDsaDraftModel>(std::move(load), std::move(head),
          draft_attention, kernels, device, config.hidden_size, width,
          runner_config.dp_attention, std::move(dp_head));
      draft_model = model.get();
      return model;
    });
    draft = std::make_unique<DraftTpModelWorker>(std::move(draft_runner));
    draft->runner().initialize();
    if (context.parallel.tp_rank == 0)
      std::cerr << "GlmMoeDsa NEXTN: steps=" << context.speculative_num_steps
                << ", draft_tokens=" << width
                << ", index_share_for_mtp_iteration=" << config.index_share_for_mtp_iteration << '\n';
  }

  // alloc_memory_pool: rank-minimum free memory, then the request and DSA pools.
  const auto post = KVCacheConfigurator::minimum_available_bytes(context.parallel.local_devices, group);
  GlmMoeDsaAttentionSettings pool_settings = attention;
  std::vector<std::int64_t> layer_ids;
  for (std::int64_t layer = 0; layer < config.num_hidden_layers; ++layer) layer_ids.push_back(layer);
  const auto skip_topk = dsa_skip_topk_layers(config.raw().object(), layer_ids, false);
  KvCacheConfiguratorOptions options;
  options.layout.dsa_pool = glm_moe_dsa_kv_pool_descriptor(pool_settings, layer_ids, skip_topk);
  options.layout.kv_page_size = resolved.page_size;
  options.layout.kv_head_dim = options.layout.dsa_pool->kv_cache_dim();
  options.layout.kv_dtype = options.layout.dsa_pool->dtype;
  options.layout.defer_kv_storage = true;
  options.context_length = resolved.context_length;
  options.page_size = resolved.page_size;
  options.mem_fraction_static = context.memory_fraction_static;
  const auto memory_mib = device_memory_capacity_mib(device_index);
  const auto graph_args = resolved_rank_server_args(context, memory_mib);
  if (options.mem_fraction_static == 0) {
    // memory_hook: the GPU-memory tier default with MLA's graph reserve.
    const auto tier = gpu_memory_tier(memory_mib, context.parallel.tp_size);
    const auto chunk = launch_chunk > 0 ? launch_chunk : launch_chunk < 0 ? 0 : tier.chunked_prefill_size;
    MemFractionInputs fraction;
    fraction.gpu_mem_mib = memory_mib;
    fraction.activation_tokens = std::max<std::int64_t>(
        chunk > 0 ? chunk : (context.max_prefill_tokens > 0 ? context.max_prefill_tokens : 16384), 2048);
    fraction.tp_size = context.parallel.tp_size;
    fraction.pp_size = context.parallel.pp_size;
    fraction.decode_graph_max_bs = decode_cuda_graph_reserve_bs(graph_args);
    fraction.attn_dp_size = context.parallel.attn_dp_size;
    fraction.dp_decode_graph_max_bs = graph_args.cuda_graph_max_bs;
    fraction.prefill_graph_buckets = prefill_cuda_graph_disabled(graph_args) ? 0
        : std::max<std::int64_t>(1, prefill_cuda_graph_bs(graph_args, true).size());
    fraction.prefill_graph_uses_mla = true;
    options.mem_fraction_static = default_mem_fraction_static(fraction);
  }
  options.max_total_tokens = context.max_total_tokens;
  options.max_running_requests = context.requested_max_running_requests.value_or(0);
  // Per DP shard: max(1, limit // attn_dp_size) requests.
  options.attn_dp_size = context.parallel.attn_dp_size;
  options.radix_cache = context.enable_radix_cache;
  options.overlap_schedule = !context.schedule.disable_overlap_schedule;
  if (width) {
    // NEXTN's one-layer DSA pool (latent rows and unpooled index keys of the
    // draft's layer 0) on the target's token slots, in the target's KV dtype.
    auto draft_pool = glm_moe_dsa_kv_pool_descriptor(pool_settings, {0}, {false});
    draft_pool.dtype = options.layout.dsa_pool->dtype;
    options.layout.draft_dsa_pool = draft_pool;
    options.eagle_draft_layers = 1;
    options.speculative_num_draft_tokens = width;
  }
  options.omitted_resident_bytes = target.model().omitted_resident_bytes(resolved.context_length,
      width ? context.speculative_num_steps : 0, width) +
      (draft_model ? draft_model->omitted_resident_bytes() : 0);
  const auto capacity = KVCacheConfigurator(options).configure({pre, post});
  auto descriptor = *options.layout.dsa_pool;
  descriptor.size = capacity.max_total_tokens;
  descriptor.max_running_requests = static_cast<std::int64_t>(capacity.max_running_requests);
  MemoryPoolBuildConfig build_config;
  build_config.device = device;
  build_config.max_running_requests = static_cast<std::int64_t>(capacity.max_running_requests);
  build_config.context_length = resolved.context_length;
  // The request table's rows carry headroom past the context (4 tokens without
  // speculation, plus the EAGLE lookahead with it); the DSA decode graphs pass
  // that row width as TRT-LLM's max_seq_len, which sizes the multi-CTA KV split.
  build_config.request_pool = std::make_shared<RequestToTokenPool>(
      build_config.max_running_requests,
      req_to_token_capacity(resolved.context_length, resolved.page_size, width, width), device);
  build_config.max_total_tokens = capacity.max_total_tokens;
  build_config.layout.dsa_pool = descriptor;
  auto built = KVCacheConfigurator::configure(build_config);
  GlmMoeDsaPools pools{built.requests, built.dsa};
  runner->configure_request_capacity(capacity.max_running_requests + 1);
  runner->bind_request_pool(pools.requests);
  target.bind_pools(pools);
  attention.runtime->pool = pools.dsa.get();
  runner->alloc_memory_pool();

  // init_attention_backends (seam (b)).
  attention.max_queries = std::max<std::int64_t>(
      static_cast<std::int64_t>(capacity.max_running_requests) * std::max<std::int64_t>(width, 1),
      context.max_prefill_tokens > 0 ? context.max_prefill_tokens : 16384);
  // dsa_backend's process-wide TRT-LLM workspace: the target and its NEXTN
  // backends share one buffer.
  if (width && (attention.decode_backend == "trtllm" || attention.prefill_backend == "trtllm"))
    attention.trtllm_workspace = at::empty({DsaAttentionOptions{}.workspace_bytes},
                                           at::TensorOptions().device(device).dtype(at::kByte));
  std::shared_ptr<DSATokenToKVPool> draft_pool;
  if (draft) {
    draft_attention.max_queries = attention.max_queries;
    draft_attention.trtllm_workspace = attention.trtllm_workspace;
    draft_model->set_attention_settings(draft_attention);
    auto descriptor = *options.layout.draft_dsa_pool;
    descriptor.size = capacity.max_total_tokens;
    descriptor.max_running_requests = static_cast<std::int64_t>(capacity.max_running_requests);
    draft_pool = std::make_shared<DSATokenToKVPool>(descriptor, device);
    draft->runner().configure_request_capacity(capacity.max_running_requests + 1);
    draft->runner().bind_draft_pools(pools.requests, draft_pool);
    draft->runner().alloc_memory_pool();
  }
  runner->init_attention_backends(make_glm_moe_dsa_attention_backend(attention, *pools.dsa,
                                                                     *pools.requests, *kernels));
  if (draft) draft->runner().init_attention_backends();

  TpModelWorker::Info info;
  info.vocab_size = config.vocab_size;
  info.eos_token_ids = config.eos_token_ids;
  info.kv_page_size = resolved.page_size;
  info.kv_page_count = capacity.max_total_tokens / resolved.page_size;
  info.max_running_requests = capacity.max_running_requests;
  info.attention_backend = resolved.attention_backend;
  info.moe_runner_backend = resolved.moe_runner_backend;
  info.kv_cache_dtype = resolved.kv_cache_dtype;
  info.memory_usage = runner->memory_usage;
  auto worker = std::make_unique<GlmMoeDsaTpModelWorker>(std::move(runner), std::move(info));
  worker->set_mem_fraction_static(options.mem_fraction_static);
  constexpr double gib = 1024.0 * 1024.0 * 1024.0;
  auto& usage = worker->runner().memory_usage;
  usage.weight_memory_usage_gb = (pre - post) / gib;
  usage.startup_available_gpu_memory_gb = pre / gib;
  usage.kv_cache_memory_usage_gb =
      (pools.dsa->memory_usage_bytes() + (draft_pool ? draft_pool->memory_usage_bytes() : 0)) / gib;

  // Decode graphs over the DSA backend. Prefill graphs are not implemented:
  // refuse them.
  const bool decode_graphs = !decode_cuda_graph_disabled(graph_args);
  if (!prefill_cuda_graph_disabled(graph_args) && !prefill_cuda_graph_bs(graph_args, true).empty())
    throw std::invalid_argument("GlmMoeDsaForCausalLM prefill CUDA graphs are not implemented; "
                                "pass --disable-prefill-cuda-graph");
  // With NEXTN the EAGLE rounds replace plain decode: capture the target's
  // verify graphs and the draft's chain/extend graphs instead
  // (EAGLEDraftCudaGraphRunner, EAGLEDraftExtendCudaGraphRunner).
  const auto requested_buckets = decode_graphs
      ? parse_cuda_graph_batch_sizes(graph_args.cuda_graph_batch_sizes) : std::vector<std::int64_t>{};
  const auto max_requests = static_cast<std::int64_t>(capacity.max_running_requests);
  // Under attention DP a bucket's rows align to attention TP.
  const auto alignment = dp_attention ? topology.attn_tp_size() : 1;
  const auto buckets = decode_graphs
      ? get_batch_sizes_to_capture(requested_buckets, max_requests, alignment) : std::vector<std::int64_t>{};
  CudaGraphInit graphs;
  if (decode_graphs && !draft)
    graphs.decode = target_of(worker->runner()).decode_graph_init(worker->runner(), buckets);
  worker->runner().init_cuda_graphs(std::move(graphs));
  std::unique_ptr<GlmMoeDsaEagleDraftWorker> eagle;
  if (draft)
    eagle = std::make_unique<GlmMoeDsaEagleDraftWorker>(worker->runner(), pools, std::move(draft),
        kernels, width, max_requests, decode_graphs);
  if (decode_graphs && eagle) {
    c10::cuda::CUDACachingAllocator::emptyCache();
    const auto before = available_device_memory_bytes(device_index);
    const auto log_phase = [&](const char* name, auto&& capture) {
      const double start = available_device_memory_bytes(device_index) / gib;
      capture();
      const double end = available_device_memory_bytes(device_index) / gib;
      if (context.parallel.tp_rank == 0)
        std::fprintf(stderr, "Capture %s CUDA graph end. mem usage=%.2f GB, avail mem=%.2f GB\n",
                     name, start - end, end);
    };
    log_phase("target verify", [&] {
      capture_glm_moe_dsa_verify(worker->runner(),
          get_batch_sizes_to_capture(requested_buckets, max_requests, alignment, width), width, max_requests);
    });
    log_phase("draft decode/extend", [&] { eagle->capture_draft_graphs(buckets); });
    worker->runner().reset_state();
    c10::cuda::CUDACachingAllocator::emptyCache();
    usage.graph_memory_usage["decode"] = (before - available_device_memory_bytes(device_index)) / gib;
  } else if (decode_graphs) {
    worker->runner().reset_state();
  }
  worker->update_runtime_info();
  std::cerr << "GlmMoeDsa memory: weights=" << usage.weight_memory_usage_gb << " GiB, fraction="
            << options.mem_fraction_static << ", cell=" << capacity.kv_cell_bytes
            << ", tokens=" << capacity.max_total_tokens
            << ", requests=" << capacity.max_running_requests << '\n';
  ServerArgs server_args;
  if (context.server_args) server_args = *context.server_args;
  if (eagle) {
    server_args.speculative_algorithm = context.speculative_algorithm;
    server_args.speculative_num_steps = context.speculative_num_steps;
    server_args.speculative_eagle_topk = context.speculative_eagle_topk;
    server_args.speculative_num_draft_tokens = context.speculative_num_draft_tokens;
    return create_worker(server_args, std::move(worker), std::move(eagle));
  }
  return create_worker(server_args, std::move(worker));
}

}  // namespace qvac_grid
