#include "qvac_grid/speculative/dflash_worker_v2.h"
#include "qvac_grid/model_executor/uniform_spec_decode_graph.h"
#include "qvac_grid/speculative/dflash_tokenizer.h"
#include "qvac_grid/speculative/dflash_embedding.h"
#include "qvac_grid/speculative/draft_worker_common.h"
#include "qvac_grid/speculative/spec_tp_sync.h"
#include "qvac_grid/speculative/target_runtime.h"
#include "qvac_grid/speculative/grammar_tree.h"
#include "qvac_grid/kernels/grammar_ops.h"
#include "qvac_grid/entrypoints/server_args.h"
#include "qvac_grid/kernels/reject_sampling.h"
#include "qvac_grid/kernels/dflash_ops.h"
#include "qvac_grid/kernels/kv_cache_prefix.h"
#include "qvac_grid/mem_cache/kv_cache_dtype.h"
#include "qvac_grid/entrypoints/dflash_server_args.h"
#include "qvac_grid/layers/attention/attention_backend.h"
#include "qvac_grid/model_executor/model_runner.h"
#include "qvac_grid/managers/draft_tp_worker.h"
#include "qvac_grid/layers/attention/paged_attention_backend.h"
#include "qvac_grid/layers/vocab_parallel_embedding.h"
#include "qvac_grid/distributed/nccl_group.h"
#include "qvac_grid/utils/host_tensor.h"
#include "qvac_grid/managers/overlap_utils.h"
#include "qvac_grid/sampling/sampling_batch_info.h"
#include "qvac_grid/speculative/speculative_future_map.h"
#include "qvac_grid/model_executor/speculative_decoding.h"
#include <c10/core/InferenceMode.h>
#include <limits>
#include <numeric>
#include <algorithm>
#include <iostream>
#include <fstream>
#include <iterator>
#include <iomanip>
#include <sstream>
#include <cctype>
#include <cstdlib>

namespace qvac_grid {
namespace {
std::pair<at::Tensor, at::Tensor> sample_selector_chain(
    const PackageKernels& kernels, const at::Tensor& candidates,
    const at::Tensor& dense, const DFlashSelectorSamplingKernelInput& in) {
  auto buffers = get_or_create_dflash_chain_verify_buffers(
      candidates.size(0), candidates.size(1), candidates.device());
  chain_speculative_sampling(kernels, {buffers.predicts, buffers.accept_index,
      buffers.accept_token_num, candidates, buffers.retrieve_index, in.uniforms,
      in.final_uniforms, in.target_probs, dense}, in.block_verification);
  auto row = at::arange(candidates.size(0), candidates.options().dtype(at::kLong));
  auto pos = buffers.accept_index.index({row, buffers.accept_token_num.to(at::kLong)}).to(at::kLong);
  return {buffers.accept_token_num, buffers.predicts.index({pos}).to(at::kLong)};
}

DFlashModelHooks& initialize_dflash_draft(DraftTpModelWorker* draft,
    ModelRunner& target, const DFlashWorkerStartup& options) {
  TORCH_CHECK(draft, "DFLASH requires a draft TpModelWorker");
  TORCH_CHECK(draft->runner().device() == target.device(),
      "DFLASH draft runner must use the target's local device");
  TORCH_CHECK(options.block_size > 0 && options.max_position_hint > 0 &&
      options.draft_compact_page_size > 0, "DFLASH requires resolved startup geometry");
  TORCH_CHECK(!options.draft_window_size || *options.draft_window_size >= options.block_size,
      "--speculative-draft-window-size must be >= --speculative-num-draft-tokens (block_size)");
  draft->runner().initialize();
  return draft->runner().model().dflash_model_hooks();
}

// The vocabulary group of a target embedding: its bound communicator, else
// the runner group whose rank and size it was partitioned over.
std::shared_ptr<NcclGroup> embedding_table_group(const VocabParallelEmbedding& embedding,
    const ModelRunner& target) {
  const auto& partition = embedding.tp_group();
  if (partition.communicator) return partition.communicator;
  for (const auto& group : {target.attention_tp_group(), target.group()})
    if (group && group->world_size() == partition.world_size &&
        group->rank() == partition.rank_in_group)
      return group;
  if (partition.world_size == 1) return nullptr;
  throw std::invalid_argument("DFLASH dp-attention embedding table has no matching vocabulary group");
}

// Low load means at most one live request
// per attention shard on average. All ranks see the same pre-verify counts.
bool use_low_load_dp_graphs(const SpeculativeDpStep& step) {
  const auto requests = std::accumulate(step.num_tokens.begin(), step.num_tokens.end(), std::int64_t{0});
  return requests > 0 && requests <= static_cast<std::int64_t>(step.num_tokens.size());
}

// Binds a round's synchronized DP counts for the phases of one launch.
struct RoundDpScope {
  const SpeculativeDpStep*& slot;
  RoundDpScope(const SpeculativeDpStep*& s, const std::optional<SpeculativeDpStep>& step) : slot(s) {
    slot = step ? &*step : nullptr;
  }
  ~RoundDpScope() { slot = nullptr; }
};
}  // namespace

LinearParallelGroup dflash_draft_tp_group(const std::shared_ptr<NcclGroup>& tp_group,
    const std::shared_ptr<NcclGroup>& attention_tp_group, bool attention_dp) {
  if (attention_dp) {
    if (!attention_tp_group)
      throw std::invalid_argument("DFLASH with dp attention requires the target's attention-TP group");
    return {attention_tp_group->rank(), attention_tp_group->world_size(), attention_tp_group};
  }
  return tp_group ? LinearParallelGroup{tp_group->rank(), tp_group->world_size()} : LinearParallelGroup{};
}

bool dflash_dp_draft_graph_eligible(const SpeculativeDpStep& step,
    std::int64_t local_requests, std::int64_t shard_capacity) {
  if (local_requests <= 0 || step.num_tokens.empty()) return false;
  if (use_low_load_dp_graphs(step)) return true;
  // Draft completion on the busiest shard gates the collective target verify.
  // Keep the eager draft on every shard once a dense round reaches that limit.
  return std::ranges::max(step.num_tokens) < shard_capacity;
}

bool dflash_dp_verify_graph_vote(const SpeculativeDpStep& step, bool is_extend_in_batch,
    bool supports_idle_verify) {
  if (!step.can_run_decode_cuda_graph || is_extend_in_batch || step.num_tokens.empty()) return false;
  const auto [low, high] = std::minmax_element(step.num_tokens.begin(), step.num_tokens.end());
  // An idle shard replays its peers' bucket over discard rows, at any load:
  // one drained shard must not push every other shard to eager verify.
  return *high > 0 && (*low > 0 || supports_idle_verify);
}

ForwardBatch dflash_idle_verify_batch(at::Device device, std::int64_t block_size) {
  TORCH_CHECK(block_size > 0, "DFLASH idle verify requires the configured block size");
  const auto empty = [&] { return at::empty({0}, at::TensorOptions().device(device).dtype(at::kLong)); };
  ForwardBatch idle;
  idle.device = device;
  idle.forward_mode = ForwardMode::IDLE;
  idle.batch_size = 0;
  idle.input_ids = empty();
  idle.positions = empty();
  idle.out_cache_loc = empty();
  idle.req_pool_indices = empty();
  idle.seq_lens = empty();
  idle.seq_lens_sum = 0;
  DFlashVerifyInput input(empty(), empty(), block_size);
  auto verify = input.prepare_forward_batch(idle, nullptr, {});
  verify.can_run_decode_cuda_graph = false;
  return verify;
}

bool dflash_draft_graph_capture(const DFlashDraftGraphConfig& config,
    const std::function<double()>& available_memory_gb,
    const std::function<void(const std::string&)>& warning) {
  bool capture = config.capture_decode_cuda_graph;
  if (capture && config.platform_out_of_tree && !config.platform_graph_capture) {
    capture = false;
    warning("Disable DFLASH draft cuda graph because " + config.platform_name +
        " does not support device graph capture.");
  }
  if (config.target_dp_enabled && !(config.is_cuda && config.single_rank_draft) && capture) {
    capture = false;
    if (config.target_tp_rank == 0)
      warning("Disable DFLASH draft cuda graph because dp attention is enabled (draft runs eager).");
  }
  if (config.is_cuda && capture) {
    const double available = available_memory_gb();
    if (available < 1.0) {
      capture = false;
      std::ostringstream message;
      message << "Disable DFLASH draft cuda graph because only " << std::fixed
              << std::setprecision(2) << available
              << " GB GPU memory is available after target backend initialization.";
      warning(message.str());
    }
  }
  return capture;
}

struct DFlashWorkerV2::StartupBundle {
  std::unique_ptr<DraftTpModelWorker> worker;
  DFlashWorkerStartup options;
};

std::string dflash_selector_capture_reason(const std::optional<std::string>& setting,
    std::int64_t width, bool has_head, bool supported,
    const std::function<void(const std::string&)>& warning) {
  bool eager = false;
  if (setting) {
    auto value = *setting;
    std::transform(value.begin(), value.end(), value.begin(),
        [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    if (value == "true" || value == "1" || value == "yes" || value == "y") eager = true;
    else if (value != "false" && value != "0" && value != "no" && value != "n")
      warning("Invalid value for SGLANG_DFLASH_EAGER_DRAFT_SAMPLER: \"" + value +
          "\" is not a valid boolean value, using default \"False\"");
  }
  if (eager) return "SGLANG_DFLASH_EAGER_DRAFT_SAMPLER=1";
  if (width <= 1) return "block_size<=1";
  if (!has_head) return "no target lm_head";
  if (!supported) return "unsupported quantized lm_head";
  return {};
}

DFlashWorkerV2::StartupBundle DFlashWorkerV2::build_startup(ModelRunner& target,
    const ServerArgs& args, const AotKernelPackage& package, DraftModelOptions execution,
    Tokenizer* tokenizer, bool use_quant_head,
    std::function<at::Tensor(const at::Tensor&)> gather_candidates) {
  TORCH_CHECK(target.stage() == ModelRunner::Stage::kInitialized,
      "DFLASH construction requires loaded target weights before pool allocation");
  TORCH_CHECK(!args.speculative_draft_model_path.empty(),
      "DFLASH speculative decoding requires setting --speculative-draft-model-path.");
  TORCH_CHECK(!args.speculative_dflash_draft_kv_ring,
      "DFLASH draft KV ring storage/lifecycle is not implemented");
  TORCH_CHECK(args.page_size > 0 && !args.speculative_draft_attention_backend.empty(),
      "DFLASH construction requires resolved page size and draft attention backend");
  const auto path = args.speculative_draft_model_path / "config.json";
  std::ifstream file(path);
  TORCH_CHECK(file, "cannot open draft configuration: ", path.string());
  const auto hf_config = json::parse(
      std::string(std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()));
  const auto config = parse_dflash_draft_config(hf_config);
  execution.kv_dtype = resolve_kv_cache_dtype(resolve_dflash_draft_kv_cache_dtype(args, hf_config),
      execution.linear.params_dtype);
  const auto width = args.speculative_num_draft_tokens
      ? static_cast<std::int64_t>(args.speculative_num_draft_tokens)
      : config.resolve_block_size(16).value();
  if (args.speculative_num_draft_tokens && config.block_size && *config.block_size != width)
    std::cerr << "DFLASH block size mismatch: using speculative_num_draft_tokens=" << width
              << " but draft config block_size=" << *config.block_size << ".\n";

  ModelRunnerConfig rc;
  rc.devices = target.devices();
  rc.init_collectives = false;
  rc.group = target.group();
  rc.state_slots = target.state_slots();
  rc.max_sequence_length = target.max_sequence_length();
  execution.checkpoint = args.speculative_draft_model_path;
  execution.target_vocab_size = target.model().vocab_size();
  execution.block_size = width;
  execution.page_size = 0;
  execution.max_total_tokens = 0;
  execution.linear.device = target.device();
  // rc.group stays the target's process TP group; the draft's partitions and
  // reductions follow its linear group, so its heads and KV layout do too.
  execution.linear.tp_group = dflash_draft_tp_group(target.group(),
      target.attention_tp_group(), target.dp_attention_config().has_value());
  execution.kernel_selection.tensor_parallel_size = execution.linear.tp_group.world_size;
  execution.attention.attention_backend = args.speculative_draft_attention_backend;
  execution.attention.draft_attention_backend = args.speculative_draft_attention_backend;
  execution.attention.prefill_attention_backend.clear();
  execution.attention.decode_attention_backend.clear();
  execution.deterministic = args.enable_deterministic_inference;
  DFlashWorkerStartup options;
  options.draft_model_path = args.speculative_draft_model_path;
  options.mask_token = config.mask_token;
  options.mask_token_id = config.mask_token_id;
  options.target_tokenizer = tokenizer;
  options.max_position_hint = target.max_sequence_length();
  options.block_size = width;
  options.draft_window_size = args.speculative_draft_window_size;
  options.draft_compact_page_size = args.page_size;
  options.use_quant_head = use_quant_head;
  options.block_verification = args.speculative_use_block_verification;
  options.gather_candidates = std::move(gather_candidates);
  return {build_draft_tp_worker(std::move(rc), std::move(execution), package),
          std::move(options)};
}

DFlashWorkerV2::DFlashWorkerV2(const PackageKernels& kernels, ModelRunner& target,
    const ServerArgs& args, const AotKernelPackage& package, DraftModelOptions execution,
    Tokenizer* tokenizer, bool use_quant_head,
    std::function<at::Tensor(const at::Tensor&)> gather_candidates)
    : DFlashWorkerV2(kernels, target, build_startup(target, args, package,
          std::move(execution), tokenizer, use_quant_head, std::move(gather_candidates))) {}

DFlashWorkerV2::DFlashWorkerV2(const PackageKernels& kernels, ModelRunner& target,
    StartupBundle startup)
    : DFlashWorkerV2(kernels, target, std::move(startup.worker), startup.options) {}

DFlashWorkerV2::DFlashWorkerV2(const PackageKernels& kernels, ModelRunner& target,
    std::unique_ptr<DraftTpModelWorker> draft, const DFlashWorkerStartup& options)
    : draft_worker_(std::move(draft)), target_model_runner_(&target),
      // TP sync over attention TP, the TP group without DP.
      tp_sync_(std::make_unique<SpecTpSync>(target.attention_tp_group())),
      kernels_(kernels), draft_model_(initialize_dflash_draft(draft_worker_.get(), target, options)),
      device_(target.device()), max_position_hint_(options.max_position_hint),
      draft_window_size_(options.draft_window_size),
      draft_compact_page_size_(options.draft_compact_page_size), block_size_(options.block_size) {
  target.model().set_speculative_draft_layout(draft_model_runner().model().draft_memory_layout());
  TORCH_CHECK(target.spec_aux_config().dflash_use_aux_hidden_state,
      "DFLASH target runner requires auxiliary hidden-state configuration");
  draft_model_.set_block_size(block_size_);
  mask_token_id_ = resolve_dflash_mask_token_id(options.mask_token,
      options.mask_token_id, target.model().vocab_size(), options.target_tokenizer);
  merge_dflash_trained_mask_embedding(options.draft_model_path, mask_token_id_,
      target.model().get_input_embeddings());
  if (target.dp_attention_config()) {
    // Gather the full embedding table before pools so their sizing sees it.
    const auto& embedding = target.model().get_input_embeddings();
    full_embed_ = gather_vocab_parallel_table(embedding,
        embedding_table_group(embedding, target).get());
  }
  // The selector head gathers on the draft scope's group (attention TP).
  auto gather = options.gather_candidates;
  if (!gather && target.attention_tp_group()) {
    gather = [group = target.attention_tp_group()](const at::Tensor& values) {
      return group->all_gather(values);
    };
  }
  draft_model_.bind_target_lm_head(target.model().lm_head(), options.use_quant_head, gather);
  use_quant_head_ = options.use_quant_head;
  block_verification_ = options.block_verification;
  block_pos_offsets_ = at::arange(block_size_, at::TensorOptions().device(device_).dtype(at::kLong));
  init_fused_kv_helper();
}

namespace {
ModelRunner& staged_target_runner(const std::unique_ptr<TpModelWorker>& target) {
  TORCH_CHECK(target, "DFLASH serving requires a target worker");
  return target->model_runner();
}
}  // namespace

DFlashWorkerV2::DFlashWorkerV2(std::unique_ptr<TpModelWorker> target,
    const PackageKernels& kernels, const ServerArgs& args, const AotKernelPackage& package,
    DraftModelOptions execution, Tokenizer* tokenizer)
    : DFlashWorkerV2(kernels, staged_target_runner(target), args, package,
          std::move(execution), tokenizer) {
  target_ = std::move(target);
}

DFlashWorkerV2::~DFlashWorkerV2() {
  // Captures can borrow worker scratch; release them before member teardown.
  if (draft_worker_) draft_worker_->runner().release_cuda_graphs();
}

TpModelWorker& DFlashWorkerV2::target_worker() const {
  TORCH_CHECK(target_, "DFLASH component worker has no owned target worker");
  return *target_;
}

// After the scheduler's target/draft phases. Decode allocation: steps and top-k
// are one, so a round reserves one block; prefill context is written by the
// worker's own forward.
void DFlashWorkerV2::finish_startup() {
  auto& target = target_worker();
  TORCH_CHECK(target_model_runner_ && router_ && !future_,
      "DFLASH serving startup requires allocated pools, once");
  info_ = target.info();
  info_.speculative.kind = Info::Speculative::Kind::kStep;
  info_.speculative.num_steps = 1;
  info_.speculative.eagle_topk = 1;
  info_.speculative.num_draft_tokens = block_size_;
  info_.speculative.alloc_len_per_decode = block_size_;
  info_.speculative.prefill_features = Info::Speculative::PrefillFeatures::ModelInjected;
  // Image requests are not attached to DFLASH serving (rejected, TODO),
  // whatever image mode the verifying target reports.
  info_.image_speculative_mode = ImageSpeculativeMode::Unsupported;
  const auto backends = spec_v2_attn_backends();
  needs_cpu_seq_lens_ = decide_needs_cpu_seq_lens(backends);
  target_accepts_bounds_ = backends[0] &&
      (!backends[0]->needs_cpu_seq_lens || backends[0]->verify_accepts_seq_len_bounds);
  draft_needs_cpu_seq_lens_ = !backends[1] || backends[1]->needs_cpu_seq_lens;
  if (backends[1]) draft_read_window_ = backends[1]->uniform_verify_window();
  if (!target_model_runner_->group() || target_model_runner_->group()->rank() == 0)
    std::cerr << "DFLASH committed lengths: " << (!needs_cpu_seq_lens_ ? "device only"
        : target_accepts_bounds_ && (!draft_needs_cpu_seq_lens_ || draft_read_window_)
            ? "device only once past the draft window" : "read back every step") << '\n';
  const auto slots = target_model_runner_->state_slots();
  future_ = std::make_unique<SpeculativeFutureMap>(device_, slots,
      static_cast<std::int64_t>(info_.max_running_requests), block_size_);
  sessions_.assign(static_cast<std::size_t>(slots), Session{});
  prepare_kernels();
}

// Kernel prewarm: the verify round's launches whose run-time Triton keys follow
// the batch or token count, compiled here rather than at the first served batch
// that reaches them.
void DFlashWorkerV2::prepare_kernels() {
  const auto max_requests = static_cast<std::int64_t>(info_.max_running_requests);
  if (max_requests <= 0 || block_size_ <= 0) return;
  auto& target = *target_model_runner_;
  for (const auto& [kernel, key] : dflash_step_warmup_keys(target.request_pool()->req_to_token(),
                                                          max_requests, block_size_, mask_token_id_))
    kernels_.prepare_triton(kernel, key);
  // Context writes: prompt chunks and verified blocks into every draft
  // context layer, the blocks through the prefix-valid store.
  if (fused_kv_helper_)
    fused_kv_helper_->prepare_kernels(
        std::max(target.max_sequence_length(), max_requests * block_size_));
  for (std::size_t i = 0; i < draft_model_.context_layer_count(); ++i) {
    const auto [key, value] =
        router_->layer(draft_model_.context_attention(i).descriptor().layer_id).kv();
    prepare_set_kv_buffer_prefix_valid(kernels_, key, value, max_requests, block_size_);
  }
  if (need_mamba_verify_commit_)
    if (auto* backend = target.attention_backend())
      backend->prepare_mamba_verify_commit(max_requests);
}

void DFlashWorkerV2::set_device_timer(std::shared_ptr<DeviceTimer> timer) {
  draft_worker().set_device_timer(timer);
  target_worker().set_device_timer(std::move(timer));
}

void DFlashWorkerV2::invalidate_decode_cuda_graphs() {
  draft_model_runner().release_cuda_graphs();
  target_worker().invalidate_decode_cuda_graphs();
}

void DFlashWorkerV2::shutdown_collectives() {
  draft_model_runner().release_cuda_graphs();
  target_worker().shutdown_collectives();
}

// The extend branch: the target forward with FULL capture, then the prompt
// context write into the draft KV at the target's locations (full-context
// drafts share the request table). Sampling and the seed of the next draft
// input follow in extend_speculative_batch.
ModelRunnerOutput DFlashWorkerV2::forward(ForwardBatch& batch) {
  auto& target = target_worker();
  const bool idle = is_idle(batch.forward_mode);
  const bool dp = target_model_runner_ && target_model_runner_->dp_attention_config();
  if (idle && !dp) return target.forward(batch);
  TORCH_CHECK(idle || (is_extend(batch.forward_mode) && !is_mixed(batch.forward_mode)),
      "DFLASH decode runs through speculative steps only");
  // Under attention DP the target pads its MLP-synchronized rows and trims
  // the hidden states back to the local tokens, leaving out_cache_loc padded:
  // the context write takes the local locations and positions.
  const auto local_locations = batch.out_cache_loc;
  const auto local_positions = batch.positions;
  const auto mode = batch.capture_hidden_mode;
  batch.capture_hidden_mode = CaptureHiddenMode::FULL;
  auto output = target.forward(batch);
  batch.capture_hidden_mode = mode;
  if (idle) {
    // An idle DP rank runs the FULL-capture target prefill to stay in its
    // peers' collectives, then skips the draft KV materialization.
    output.logits_output.hidden_states = at::Tensor{};
    return output;
  }
  TORCH_CHECK(output.logits_output.hidden_states.defined(),
      "DFLASH requires target aux hidden capture for prefill, but got None. "
      "Make sure the target model has DFlash layers-to-capture configured.");
  const auto& locations = dp ? local_locations : batch.out_cache_loc;
  TORCH_CHECK(locations.defined(), "DFLASH prefill expected out_cache_loc, but got None.");
  TORCH_CHECK(!draft_window_size_,
      "DFLASH compact draft window serving is not attached; omit --speculative-draft-window-size");
  append_target_hidden_to_draft_kv_by_loc(output.logits_output.hidden_states,
      locations, dp ? local_positions : batch.positions);
  output.logits_output.hidden_states = at::Tensor{};
  return output;
}

std::optional<DecodeStep> DFlashWorkerV2::launch_decode_step(std::span<const std::int64_t>,
    std::span<const std::int64_t>, std::span<const std::int64_t>, std::span<const std::int64_t>,
    const SamplingBatchInfo*) {
  throw std::logic_error("DFLASH decode runs through speculative steps only");
}

void DFlashWorkerV2::extend_speculative_sequence(std::int64_t slot, std::int64_t start,
    const at::Tensor& ids, const at::Tensor&, const at::Tensor&, const at::Tensor& tail, bool) {
  TORCH_CHECK(future_, "DFLASH prefill seed requires finished worker startup");
  if (slot <= 0 || slot >= static_cast<std::int64_t>(sessions_.size()) || ids.numel() < 1 ||
      start < 0 || !tail.defined() || tail.numel() != 1)
    throw std::invalid_argument("invalid DFLASH prefill seed");
  auto& session = sessions_[static_cast<std::size_t>(slot)];
  if (session.in_flight) throw std::logic_error("DFLASH prefill cannot overwrite an in-flight request");
  const auto length = start + ids.numel();
  if (target_worker().kv_sequence_length(slot) < length)
    throw std::logic_error("DFLASH seed exceeds placed prefill");
  future_->seed(slot, length, tail.to(device_, at::kLong).view({1}));
  session = {true, length, 0};
}

void DFlashWorkerV2::extend_speculative_batch(std::span<const SpeculativePrefillRequest> rows) {
  for (const auto& row : rows)
    extend_speculative_sequence(row.state_slot, row.start, row.token_ids, row.positions,
        row.hidden_states, row.tail_token, row.seed);
}

void DFlashWorkerV2::end_speculative_sequence(std::int64_t slot) {
  if (slot <= 0 || slot >= static_cast<std::int64_t>(sessions_.size()))
    throw std::invalid_argument("invalid DFLASH end slot");
  auto& session = sessions_[static_cast<std::size_t>(slot)];
  if (session.in_flight) throw std::logic_error("DFLASH request released with pending results");
  session = {};
}

void DFlashWorkerV2::end_kv_sequence(std::int64_t slot) {
  if (future_) end_speculative_sequence(slot);
  target_worker().end_kv_sequence(slot);
}

std::vector<SpeculativeModelOutput> DFlashWorkerV2::speculative_decode_greedy_batch(
    std::span<const SpeculativeDecodeRequest>, std::size_t, std::span<const std::int64_t>, std::int64_t) {
  throw std::logic_error("DFLASH runs shared speculative steps");
}

std::optional<SpeculativeStep> DFlashWorkerV2::launch_speculative_step(
    std::span<const std::int64_t> slots, std::size_t drafts,
    std::span<const std::int64_t> tracks, std::int64_t interval) {
  return launch_speculative_step(slots, drafts, tracks, interval, nullptr, {});
}

// The decode branch for one scheduler round. The scheduler has reserved and
// placed one block per round; committed lengths and bonus tokens come from the
// device relay (FutureMap), with a host copy only when an attention backend
// plans from host lengths.
std::optional<SpeculativeStep> DFlashWorkerV2::launch_speculative_step(
    std::span<const std::int64_t> slots, std::size_t drafts,
    std::span<const std::int64_t> tracks, std::int64_t interval,
    const SamplingBatchInfo* sampling, const std::function<void()>& grammar_barrier) {
  TORCH_CHECK(future_, "DFLASH serving step requires finished worker startup");
  const auto dp_step = std::exchange(dp_step_, std::nullopt);
  const RoundDpScope round_scope(round_dp_, dp_step);
  if (!dp_step && target_model_runner_->dp_attention_config())
    throw std::logic_error("a DFLASH step under attention DP requires its synchronized shard counts");
  if (dp_step && slots.empty()) {
    // An IDLE batch: one eager IDLE target verify joins the peers' collectives;
    // the draft is shard-local.
    idle_verify();
    return std::nullopt;
  }
  const auto bs = static_cast<std::int64_t>(slots.size());
  if (slots.empty() || slots.size() > info_.max_running_requests ||
      // The step API counts draft tokens without the block's anchor.
      drafts != static_cast<std::size_t>(block_size_ - 1) ||
      (!tracks.empty() && tracks.size() != slots.size()) || (sampling && sampling->size() != bs))
    throw std::invalid_argument("invalid DFLASH step launch");
  std::vector<std::int64_t> placed;
  placed.reserve(slots.size());
  // Committed lengths only grow from host_base, so a row past the window here
  // is past it on the device too.
  bool full_window = draft_read_window_.has_value();
  for (const auto slot : slots) {
    if (slot <= 0 || slot >= static_cast<std::int64_t>(sessions_.size()))
      throw std::invalid_argument("invalid DFLASH request slot");
    const auto& session = sessions_[static_cast<std::size_t>(slot)];
    if (!session.active || session.in_flight >= 2)
      throw std::logic_error("DFLASH step is unseeded or already has two pending results");
    const auto length = target_worker().kv_sequence_length(slot);
    if (length < session.host_base + block_size_ * (session.in_flight + 1)) {
      // Peers already launched this step's collectives: no row may drop out.
      if (dp_step) throw std::logic_error("a DP-attention speculative step could not reserve its KV");
      return std::nullopt;
    }
    placed.push_back(length);
    full_window = full_window && session.host_base >= *draft_read_window_ + block_size_;
  }
  const bool read_lengths = needs_cpu_seq_lens_ &&
      !(target_accepts_bounds_ && (!draft_needs_cpu_seq_lens_ || full_window));
  const std::vector<std::int64_t> host_slots(slots.begin(), slots.end());
  auto indices = host_tensor(host_slots, at::kLong, device_);
  auto next = future_->resolve_for_prepare(indices, host_slots, read_lengths);
  ForwardBatch committed;
  committed.device = device_;
  committed.batch_size = bs;
  committed.forward_mode = ForwardMode::DECODE;
  committed.req_pool_indices = indices;
  committed.req_pool_indices_cpu = host_slots;
  committed.seq_lens = next.seq_lens;
  auto input = make_draft_input_v2(next.bonus_tokens, next.seq_lens);
  if (next.seq_lens_cpu.defined()) {
    const auto host = next.seq_lens_cpu.to(at::kLong).contiguous();
    committed.seq_lens_cpu.assign(host.const_data_ptr<std::int64_t>(),
        host.const_data_ptr<std::int64_t>() + bs);
    committed.seq_lens_sum = *next.seq_lens_sum;
  } else {
    // Device-only backends plan from the placed bound (nxt_kv_lens). The verify
    // adds its width to it; the committed length plus that width always fits.
    const auto limit = target_model_runner_->request_pool()->max_context_length() - block_size_;
    for (auto& length : placed) length = std::min(length, limit);
    input.nxt_kv_lens_cpu = at::tensor(placed, at::kLong);
    input.nxt_kv_lens_sum = std::accumulate(placed.begin(), placed.end(), std::int64_t{0});
  }
  ResolvedSamplingParameters greedy;
  greedy.temperature = 0.0F;
  greedy.top_k = 1;
  std::unique_ptr<SamplingBatchInfo> default_sampling;
  if (!sampling) {
    const std::vector<SamplingRow> rows(slots.size(), SamplingRow{&greedy, -1, nullptr});
    default_sampling = std::make_unique<SamplingBatchInfo>(rows, info_.vocab_size, device_, nullptr, false);
    sampling = default_sampling.get();
  }
  if (!sampling->is_all_greedy && sampling->top_ks.defined()) {
    const auto top_ks = sampling->top_ks.to(at::kCPU, at::kLong).contiguous();
    const std::span<const std::int64_t> values(top_ks.const_data_ptr<std::int64_t>(), bs);
    input.max_top_k = std::max(*std::max_element(values.begin(), values.end()), std::int64_t{1});
    input.uniform_top_k_value = std::all_of(values.begin(), values.end(),
        [&](auto k) { return k == values.front(); }) ? std::optional(values.front()) : std::nullopt;
  }
  // The decode branch writes no mamba track checkpoints.
  DFlashDecodeInput decode;
  decode.grammar_barrier = grammar_barrier;
  decode.full_draft_window = full_window;
  auto completed = forward_decode_batch(committed, input, decode, *sampling,
      target_model_runner_->sampler(), block_verification_);
  const auto& accepted = completed.acceptance;
  // With return_logprob, compute_spec_logprobs (chain stride = block size) over
  // the (adjusted) verify logits and every block position.
  std::int64_t top_k = 0;
  bool return_logprob = false;
  for (const auto* params : sampling->params)
    if (params->return_logprobs) {
      return_logprob = true;
      top_k = std::max<std::int64_t>(top_k, std::min<std::int64_t>(params->top_logprobs, info_.vocab_size));
    }
  auto& logits_output = completed.target_output.logits_output;
  if (return_logprob)
    compute_spec_logprobs(completed.target_output, accepted.out_tokens.reshape({-1}),
        block_size_, sampling, top_k, &target_model_runner_->package_kernels());
  const auto ticket = future_->publish(indices, accepted.new_seq_lens, accepted.bonus,
      accepted.commit_lens, accepted.out_tokens.view({bs, -1}),
      return_logprob ? logits_output.next_token_logprobs : at::Tensor{},
      return_logprob && top_k > 0 ? logits_output.next_token_top_logprobs_val : at::Tensor{},
      return_logprob && top_k > 0 ? logits_output.next_token_top_logprobs_idx : at::Tensor{});
  SpeculativeStep step;
  step.state_slots = host_slots;
  step.buffer = ticket;
  step.verify_width = block_size_;
  step.track_slots.assign(tracks.begin(), tracks.end());
  step.track_interval = interval;
  pending_slots_[ticket % pending_slots_.size()] = step.state_slots;
  for (const auto slot : slots) {
    ++sessions_[static_cast<std::size_t>(slot)].in_flight;
  }
  for (const auto* params : sampling->params) {
    step.return_logprobs.push_back(params->return_logprobs);
    step.top_logprobs.push_back(params->top_logprobs);
  }
  return step;
}

std::vector<SpeculativeModelOutput> DFlashWorkerV2::peek_speculative_step(
    const SpeculativeStep& step, std::span<const SpeculativeDecodeRequest> requests) {
  TORCH_CHECK(future_, "DFLASH result collection requires finished worker startup");
  const auto snapshot = future_->peek(step.buffer);
  if (requests.size() != step.state_slots.size() ||
      pending_slots_[step.buffer % pending_slots_.size()] != step.state_slots)
    throw std::invalid_argument("invalid DFLASH result collection");
  const auto stride = block_size_ + 1;
  const auto* data = snapshot.values.const_data_ptr<std::int64_t>();
  std::vector<SpeculativeModelOutput> outputs;
  outputs.reserve(requests.size());
  for (std::size_t i = 0; i < requests.size(); ++i) {
    const auto& request = requests[i];
    const auto slot = step.state_slots[i];
    const auto& session = sessions_.at(static_cast<std::size_t>(slot));
    if (request.state_slot != slot || !session.active || session.in_flight < 1 ||
        (request.remaining_generation_tokens && request.current_position != session.host_base))
      throw std::logic_error("DFLASH step collected out of order");
    const auto* row = data + static_cast<std::int64_t>(i) * stride;
    const auto committed = row[0];
    if (committed <= 0 || committed > block_size_)
      throw std::runtime_error("invalid DFLASH GPU acceptance count");
    std::vector<std::uint32_t> tokens;
    tokens.reserve(static_cast<std::size_t>(committed));
    for (std::int64_t j = 0; j < committed; ++j)
      tokens.push_back(static_cast<std::uint32_t>(row[j + 1]));
    const auto accepted = finalize_greedy_speculation(tokens,
        static_cast<std::size_t>(committed - 1), request.remaining_generation_tokens,
        request.stop_token_ids, request.ignore_eos, request.generated_tokens_before,
        request.min_new_tokens);
    SpeculativeModelOutput output{accepted.emitted_tokens,
        accepted.accepted_draft_tokens, accepted.stopped, false, false, committed};
    if (snapshot.logprobs.defined() && step.return_logprobs[i]) {
      output.logprobs = snapshot.logprobs[static_cast<std::int64_t>(i)];
      const auto k = snapshot.top_values.defined()
          ? std::min(step.top_logprobs[i], snapshot.top_values.size(2)) : std::int64_t{0};
      if (k > 0) {
        output.top_values = snapshot.top_values[static_cast<std::int64_t>(i)].narrow(1, 0, k);
        output.top_indices = snapshot.top_indices[static_cast<std::int64_t>(i)].narrow(1, 0, k);
      }
    }
    outputs.push_back(std::move(output));
  }
  return outputs;
}

std::vector<SpeculativeModelOutput> DFlashWorkerV2::collect_speculative_step(
    const SpeculativeStep& step, std::span<const SpeculativeDecodeRequest> requests) {
  auto outputs = peek_speculative_step(step, requests);
  const auto snapshot = future_->peek(step.buffer);
  const auto* data = snapshot.values.const_data_ptr<std::int64_t>();
  auto& target = target_model_runner_->model();
  std::vector<std::int64_t> consumed;
  for (std::size_t i = 0; i < outputs.size(); ++i) {
    auto& session = sessions_.at(static_cast<std::size_t>(step.state_slots[i]));
    session.host_base += outputs[i].committed_tokens;
    --session.in_flight;
    // The block's anchor and accepted drafts are the verify inputs it kept.
    const auto* row = data + static_cast<std::int64_t>(i) * (block_size_ + 1);
    consumed.assign(1, static_cast<std::int64_t>(requests[i].current_token));
    consumed.insert(consumed.end(), row + 1, row + row[0]);
    target.speculative_tokens_committed(step.state_slots[i], session.host_base, consumed);
  }
  future_->release(step.buffer);
  pending_slots_[step.buffer % pending_slots_.size()].clear();
  return outputs;
}

DraftTpModelWorker& DFlashWorkerV2::draft_worker() const {
  TORCH_CHECK(draft_worker_, "DFLASH component worker has no owned draft runner");
  return *draft_worker_;
}
ModelRunner& DFlashWorkerV2::draft_model_runner() const { return draft_worker().runner(); }

HiCacheDevicePools DFlashWorkerV2::get_hicache_device_pools() const {
  auto pools = target_worker().get_hicache_device_pools();
  // The file backend derives legacy keys and writer ranks from the FULL
  // pool. A replicated MLA target would publish only rank zero's MHA draft.
  if (!std::holds_alternative<HiCacheMHADevicePool>(pools.full))
    throw std::logic_error("DFLASH HiCache requires an MHA target pool for its MHA draft sidecar");
  const auto& draft = draft_model_runner().kv_pools();
  if (draft.size() != 1)
    throw std::logic_error("HiCache requires the DFLASH draft's single-rank KV pool");
  // Windowing can change the draft request table, but its persistent KV still
  // uses the target allocator's token indices.
  pools.full_draft = draft.front();
  return pools;
}

std::array<AttentionBackend*, 2> DFlashWorkerV2::spec_v2_attn_backends() const {
  TORCH_CHECK(target_model_runner_, "DFLASH backend enumeration requires a target runner");
  return {target_model_runner_->attention_backend(), draft_model_runner().attention_backend()};
}
DFlashSelectorHooks* DFlashWorkerV2::selector() const {
  return dynamic_cast<DFlashSelectorHooks*>(&draft_model_);
}

void DFlashWorkerV2::alloc_memory_pool() {
  TORCH_CHECK(target_model_runner_ && !router_, "DFLASH draft pools require one startup allocation");
  auto& runner = draft_model_runner();
  const auto& target = *target_model_runner_;
  // Runner-owned paged pools report their geometry; a model-owned target
  // cache (DSA) publishes the same token capacity in the worker's info.
  const bool runner_pools = !target.kv_pools().empty();
  const auto page = runner_pools ? target.kv_page_size() : target_worker().info().kv_page_size;
  const auto pages = runner_pools ? target.kv_page_count() : target_worker().info().kv_page_count;
  TORCH_CHECK(target.request_pool() && page > 0 && pages > 0,
      "DFLASH draft pool allocation requires allocated target pools");
  runner.configure_request_capacity(target.state_slots());
  runner.model().configure_draft_capacity(pages * page, page);
  if (!draft_window_size_) runner.bind_request_pool(target_model_runner_->request_pool());
  runner.alloc_memory_pool();
  TORCH_CHECK(runner.kv_pools().size() == 1,
      "DFLASH paged draft requires one rank-local KV pool");
  router_ = &runner.kv_pools().front()->layer_router(&kernels_);
}

void DFlashWorkerV2::init_attention_backends() {
  TORCH_CHECK(router_, "DFLASH attention initialization requires draft pools");
  draft_model_runner().init_attention_backends();
  // A verify commit is needed when the target is recurrent and its backend has
  // the commit hook. Recurrent state lives in the runner's pools or, with no
  // runner pools, in the model's own pool (bound to its hybrid backend); the
  // typed capability distinguishes the base no-op from the hook.
  const auto* backend = target_model_runner_->attention_backend();
  const auto& pools = target_model_runner_->state_pools();
  const bool recurrent = std::any_of(pools.begin(), pools.end(), [](const auto& pool) {
    return pool && (pool->gdn_layer_count() || pool->ple_layer_count());
  });
  need_mamba_verify_commit_ = backend && backend->supports_mamba_verify_commit() &&
      (recurrent || pools.empty());
}

bool DFlashWorkerV2::can_capture_draft_cuda_graph(const DFlashDraftGraphConfig& config) const {
  TORCH_CHECK(tp_sync_ && draft_model_runner().stage() == ModelRunner::Stage::kAttentionBackends,
      "DFLASH graph eligibility requires initialized draft attention backends");
  auto resolved = config;
  const auto& attention_group = target_model_runner_->attention_tp_group();
  resolved.single_rank_draft = attention_group && attention_group->world_size() == 1;
  resolved.target_tp_rank = target_model_runner_->group() ? target_model_runner_->group()->rank() : 0;
  return dflash_draft_graph_capture(resolved, [&] {
    return tp_sync_->available_memory_gb(SpecTpSyncSite::DFLASH_MEM,
        device_.index(), config.target_dp_enabled ? attention_group : draft_model_runner().group());
  }, [](const std::string& message) { std::cerr << message << '\n'; });
}

void DFlashWorkerV2::init_cuda_graphs(const DFlashDraftGraphConfig& config,
    std::vector<std::int64_t> batches, bool sampling_enabled) {
  auto& runner = draft_model_runner();
  CudaGraphInit init;
  if (can_capture_draft_cuda_graph(config)) {
    TORCH_CHECK(!batches.empty(), "DFLASH capture requires resolved decode batch sizes");
    maybe_init_selector_capture_tail(*std::max_element(batches.begin(), batches.end()), sampling_enabled);
    const auto [hidden, dtype] = draft_model_.input_embedding_geometry();
    init = make_draft_decode_graph_init(runner, std::move(batches), block_size_, hidden, dtype,
        config.target_dp_enabled ? target_model_runner_->attention_tp_group() : runner.group());
  }
  runner.init_cuda_graphs(std::move(init));
  if (config.target_dp_enabled && !config.is_npu && selector()) {
    // Warm the eager selector for rounds above the draft replay limit.
    const auto [hidden, dtype] = draft_model_.input_embedding_geometry();
    propose_selector_block(*selector(),
        at::zeros({block_size_, hidden}, at::TensorOptions().device(device_).dtype(dtype)),
        1, at::zeros({1}, at::TensorOptions().device(device_).dtype(at::kLong)),
        nullptr, sampling_enabled);
  }
}

void DFlashWorkerV2::init_selector_capture_tail(std::int64_t max_bs, bool enabled) {
  auto& runner = draft_model_runner();
  TORCH_CHECK(runner.stage() == ModelRunner::Stage::kAttentionBackends && !draft_sampler_,
      "DFLASH selector capture tail requires one initialization before graphs");
  auto* hooks = selector();
  TORCH_CHECK(hooks, "DFLASH selector capture tail requires a selector draft");
  auto sampler = std::make_unique<SelectorDraftSampler>(*hooks, block_size_, max_bs, device_, enabled);
  runner.capture_tail_hooks.push_back(make_draft_sampler_capture_hook(
      [ptr = sampler.get()](const at::Tensor& hidden, const at::Tensor& ids) { (*ptr)(hidden, ids); }));
  draft_sampler_ = std::move(sampler);
}

bool DFlashWorkerV2::maybe_init_selector_capture_tail(std::int64_t max_bs, bool enabled) {
  TORCH_CHECK(selector() && target_model_runner_, "DFLASH selector capture requires an owned worker");
  const auto* value = std::getenv("SGLANG_DFLASH_EAGER_DRAFT_SAMPLER");
  // The typed target contract guarantees a head at construction. The dense
  // predicate checks dtype only; shape validation belongs to head execution.
  const auto* weight = target_model_runner_->model().lm_head().parameter("weight");
  const bool dense = weight && weight->data.defined() &&
      (weight->data.scalar_type() == at::kHalf || weight->data.scalar_type() == at::kBFloat16 ||
       weight->data.scalar_type() == at::kFloat);
  const auto reason = dflash_selector_capture_reason(
      value ? std::optional<std::string>(value) : std::nullopt,
      block_size_, true, dense || use_quant_head_,
      [](const std::string& message) { std::cerr << message << '\n'; });
  const bool rank_zero = !target_model_runner_->group() || target_model_runner_->group()->rank() == 0;
  if (!reason.empty()) {
    if (rank_zero) std::clog << "DFLASH draft greedy head kept eager (reason=" << reason << ").\n";
    return false;
  }
  if (rank_zero) std::clog << "DFLASH selector decode folded into the draft cuda graph "
      "(sampling_enabled=" << (enabled ? "True" : "False") << ").\n";
  init_selector_capture_tail(max_bs, enabled);
  return true;
}

DFlashAcceptOutput DFlashWorkerV2::accept_block_selector(
    const at::Tensor& candidates, const at::Tensor& logits,
    const at::Tensor& ids, const at::Tensor& q, const DFlashSelectorAccept& accept,
    const std::function<void(at::Tensor&)>& sync) {
  auto [lengths, bonus] = dflash_selector_sampling_accept(
      draft_probs_buf_, candidates, logits, ids, q, accept);
  if (sync) { sync(lengths); sync(bonus); }
  else if (tp_sync_) {
    tp_sync_->sync(SpecTpSyncSite::DFLASH_SELECTOR, lengths);
    tp_sync_->sync(SpecTpSyncSite::DFLASH_SELECTOR, bonus);
  }
  auto [tokens, commits] = dflash_commit_accept(candidates, lengths, bonus);
  // The sampled branch leaves new_seq_lens to completion after TP sync.
  return {lengths, commits, bonus, tokens, {}};
}

DFlashAcceptOutput DFlashWorkerV2::accept_block_selector(
    const at::Tensor& candidates, const at::Tensor& logits,
    const at::Tensor& ids, const at::Tensor& q,
    const DFlashSelectorSamplingKernelInput& in,
    const std::function<void(at::Tensor&)>& sync) {
  return accept_block_selector(candidates, logits, ids, q,
      [&](const at::Tensor& c, const at::Tensor&, const at::Tensor& dense) {
        return sample_selector_chain(kernels_, c, dense, in);
      },sync);
}

DFlashAcceptOutput DFlashWorkerV2::accept_block_selector_sampled(
    const at::Tensor& candidates, const at::Tensor& logits,
    const at::Tensor& ids, const at::Tensor& q, const SpeculativeVerifySamplingInfo& sampling,
    Sampler& sampler, bool block_verification,
    const std::function<void(at::Tensor&)>& sync) {
  return accept_block_selector(candidates, logits, ids, q,
      [&](const at::Tensor& c, const at::Tensor& target, const at::Tensor& dense) {
        const auto bs = c.size(0), width = c.size(1);
        auto probs = !sampling.need_top_k && !sampling.need_top_p
            ? sampler.speculative_plain_target_probs(target, sampling.temperatures, width)
            : sampler.build_speculative_verify_target_probs(target, sampling, width);
        // Draw gamma coins then one final coin per request, even in block
        // verification. Do not use seeded EAGLE's per-token verify coins here.
        auto uniforms = sampler.uniform({bs, width - 1});
        auto final = sampler.uniform({bs});
        return sample_selector_chain(kernels_, c, dense,
            {probs, uniforms, final, block_verification});
      }, sync);
}

DFlashVerifyCompletionOutput DFlashWorkerV2::forward_decode_greedy(
    const ForwardBatch& committed, const DFlashDraftInputV2& input,
    const DFlashDecodeInput& in) {
  return forward_decode(committed, input, in, nullptr, nullptr, nullptr, false);
}

DFlashVerifyCompletionOutput DFlashWorkerV2::forward_decode_selector(
    const ForwardBatch& committed, const DFlashDraftInputV2& input,
    const DFlashDecodeInput& in, const DFlashSelectorSamplingInfo& sampling,
    const SpeculativeVerifySamplingInfo& target_sampling, Sampler& sampler, bool block_verification) {
  return forward_decode(committed, input, in, &sampling, &target_sampling, &sampler, block_verification);
}

GenerationBatchResult DFlashWorkerV2::forward_batch_generation(
    ScheduleBatch& scheduled, const ForwardBatch& batch,
    const SamplingBatchInfo& sampling, Sampler& sampler,
    const DFlashGenerationInput& in) {
  GenerationBatchResult result;
  if (is_extend(batch.forward_mode) || batch.is_extend_in_batch) {
    if (in.wait_for_fused_hicache_load) in.wait_for_fused_hicache_load();
    auto completed = forward_prefill(batch, sampling, in.prefill);
    result.can_run_cuda_graph = completed.target_output.can_run_graph;
    result.target_output = std::move(completed.target_output);
    result.next_token_ids = std::move(completed.next_token_ids);
    result.new_seq_lens = std::move(completed.new_seq_lens);
    result.next_draft_input = std::make_shared<DFlashDraftInputV2>(
        std::move(completed.next_draft_input));
    result.pending_sample = std::move(completed.pending_sample);
    return result;
  }
  if (!scheduled.spec_info)
    scheduled.spec_info = std::make_shared<DFlashDraftInputV2>(
        DFlashDraftInputV2::create_idle_input(device_));
  const auto* draft_input = dynamic_cast<const DFlashDraftInputV2*>(scheduled.spec_info.get());
  TORCH_CHECK(draft_input,
      "DFLASH spec-v2 expected DFlashDraftInputV2 state on the running batch.");
  result.speculative_num_draft_tokens = block_size_;
  // Under attention DP the round's synchronized counts (set_speculative_dp_step)
  // drive the target verify; an idle shard joins with an eager IDLE verify.
  std::optional<SpeculativeDpStep> dp_step;
  if (in.attn_dp_enabled) {
    dp_step = std::exchange(dp_step_, std::nullopt);
    TORCH_CHECK(dp_step, "DFLASH dp-attention decode requires the round's synchronized shard counts");
  }
  const RoundDpScope round_scope(round_dp_, dp_step);
  if (is_idle(batch.forward_mode)) {
    const auto ids = at::empty({0}, at::TensorOptions().device(device_).dtype(at::kLong));
    if (dp_step) idle_verify();
    result.next_token_ids = ids;
    result.accept_lens = at::empty({0}, ids.options().dtype(at::kInt));
    auto next = make_draft_input_v2(at::empty_like(ids), at::empty_like(ids));
    result.new_seq_lens = next.new_seq_lens;
    if (in.decode.on_publish) in.decode.on_publish(result.new_seq_lens);
    result.next_draft_input = std::make_shared<DFlashDraftInputV2>(std::move(next));
    return result;
  }
  auto completed = forward_decode_batch(batch, *draft_input, in.decode,
      sampling, sampler, block_verification_);
  result.can_run_cuda_graph = completed.target_output.can_run_graph;
  result.target_output = std::move(completed.target_output);
  result.next_token_ids = completed.acceptance.out_tokens.reshape({-1});
  result.accept_lens = std::move(completed.acceptance.commit_lens);
  result.new_seq_lens = std::move(completed.acceptance.new_seq_lens);
  result.next_draft_input = std::make_shared<DFlashDraftInputV2>(
      std::move(completed.next_draft_input));
  return result;
}

DFlashVerifyCompletionOutput DFlashWorkerV2::forward_decode_batch(
    const ForwardBatch& committed, const DFlashDraftInputV2& input,
    const DFlashDecodeInput& in, const SamplingBatchInfo& sampling,
    Sampler& sampler, bool block_verification) {
  DFlashSelectorSamplingInfo draft_sampling{
      sampling.temperatures, sampling.top_ks, sampling.is_all_greedy};
  SpeculativeVerifySamplingInfo target_sampling;
  target_sampling.temperatures = sampling.temperatures;
  target_sampling.top_ks = sampling.top_ks;
  target_sampling.top_ps = sampling.top_ps;
  target_sampling.need_top_k = sampling.need_top_k_sampling;
  target_sampling.need_top_p = sampling.need_top_p_sampling;
  target_sampling.has_sampling_seed = sampling.sampling_seed.defined();
  target_sampling.max_top_k = input.max_top_k;
  target_sampling.uniform_top_k_value = input.uniform_top_k_value;

  auto adjustments = dflash_verify_sampling_snapshot(sampling);
  // copy_for_forward removes the live orchestrator in both scheduling modes.
  // The verify utility does not read the remaining additive/scaling fields. The
  // worker builds the chain mask below and clears the prefill mask before these
  // adjustments, so no stale mask or dense-penalty fallback is supplied.
  auto decode = in;
  decode.sampling_info = &adjustments;
  decode.grammars = sampling.grammars;
  // Native SamplingBatchInfo omits parameter tensors for an all-greedy batch;
  // the selector's existing null-info branch supplies the same unit temps and
  // greedy mask without adding device uploads or consuming different RNG.
  return forward_decode(committed, input, decode,
      sampling.is_all_greedy ? nullptr : &draft_sampling,
      &target_sampling, &sampler, block_verification);
}

DFlashVerifyCompletionOutput DFlashWorkerV2::forward_decode(
    const ForwardBatch& committed, const DFlashDraftInputV2& input,
    const DFlashDecodeInput& in, const DFlashSelectorSamplingInfo* sampling,
    const SpeculativeVerifySamplingInfo* target_sampling, Sampler* sampler, bool block_verification) {
  TORCH_CHECK(target_model_runner_ && router_, "DFLASH decode requires initialized worker pools");
  TORCH_CHECK(is_decode(committed.forward_mode) && committed.batch_size > 0,
      "DFLASH eager decode composition requires a nonempty decode batch");
  auto* draft_selector = selector();
  TORCH_CHECK(draft_selector, "DFLASH selector decode requires a selector draft");
  auto& target = *target_model_runner_;
  auto& draft = draft_model_runner();
  TORCH_CHECK(target.attention_backend() && draft.attention_backend(),
      "DFLASH decode requires initialized attention backends");
  const auto& table = target.request_pool()->req_to_token();
  auto block = prepare_draft_block(input.bonus_tokens, committed.seq_lens,
      committed.req_pool_indices, table, mask_token_id_);
  at::Tensor embeds;
  if (full_embed_.defined()) {
    // Full-table lookup: peers are idle or look up other IDs, so a borrowed
    // vocabulary-parallel lookup cannot reduce across them.
    embeds = at::embedding(full_embed_, block.ids.flatten());
  } else {
    embeds = target.model().get_input_embeddings().forward(block.ids.flatten());
    if (target.group() && target.group()->world_size() > 1) {
      std::vector<at::Tensor> shards{embeds};
      target.group()->all_reduce_sum(shards);
      embeds = shards.front();
    }
  }
  if (in.noise_embed_scale != 1.0) embeds = embeds * in.noise_embed_scale;

  DFlashDraftForwardInput df;
  df.block = block; df.input_embeds = embeds; df.prefix_lens = committed.seq_lens;
  df.req_pool_indices = committed.req_pool_indices;
  if (!committed.seq_lens_cpu.empty())
    df.batch_seq_lens_cpu = at::tensor(committed.seq_lens_cpu, at::kLong);
  df.nxt_kv_lens_cpu = input.nxt_kv_lens_cpu;
  df.nxt_kv_lens_sum = input.nxt_kv_lens_sum;
  df.allocated_lens = in.allocated_lens;
  df.target_req_to_token = table;
  df.full_to_swa = in.full_to_swa;
  df.use_compact_draft_cache = draft_window_size_.has_value();
  df.full_window = in.full_draft_window;
  df.can_run_decode_cuda_graph = draft.decode_graph_runner() &&
      (!round_dp_ || dflash_dp_draft_graph_eligible(*round_dp_, committed.batch_size, max_speculative_step_batch()));
  auto draft_batch = prepare_draft_forward(draft, df,
      draft.attention_backend()->create_plan(false));
  auto proposed = forward_selector_draft(draft, draft_batch, block,
      *draft_selector, sampling, sampler != nullptr);

  std::optional<GrammarTree> grammar_tree;
  if (std::any_of(in.grammars.begin(), in.grammars.end(), [](auto* grammar) { return grammar != nullptr; }))
    grammar_tree.emplace(GrammarTree::from_linear_chain(proposed.draft_tokens));
  const auto prefix = need_mamba_verify_commit_
      ? committed.seq_lens.clone() : committed.seq_lens;
  auto verify = prepare_target_verify(committed, proposed.draft_tokens,
      block.positions.flatten(), block.verify_cache_locs,
      target.attention_backend()->creates_paged_plans()
          ? std::shared_ptr<PagedAttentionPlan>(target.attention_backend()->create_plan(false)) : nullptr,
      in.prepare_mamba_track,
      input.nxt_kv_lens_cpu, input.nxt_kv_lens_sum);
  auto output = round_dp_ ? run_verify_dp(target, verify) : forward_target_verify(target, verify);
  at::Tensor grammar_mask;
  std::optional<DFlashVerifySamplingInfo> verify_sampling;
  if (grammar_tree) {
    if (in.grammar_barrier) in.grammar_barrier();
    grammar_mask = build_speculative_chain_grammar_mask(grammar_tree->resolve(),
        in.grammars, output.logits_output.next_token_logits.size(1), device_);
    if (grammar_mask.defined() && in.sampling_info) {
      // Building the chain mask clears the extend stage's leftover mask before
      // adjustments. Keep the borrowed sampling snapshot unmodified.
      verify_sampling = *in.sampling_info;
      verify_sampling->has_grammar_mask = false;
    }
  }
  DFlashVerifyCompletionInput completion;
  completion.candidates = proposed.draft_tokens;
  completion.prefix_lens = prefix;
  completion.positions = verify.positions;
  completion.draft_cache_locs = block.verify_cache_locs.flatten();
  if (in.full_to_swa.defined())
    completion.swa_cache_locs = in.full_to_swa.index_select(0, completion.draft_cache_locs.to(at::kLong));
  completion.req_pool_indices = committed.req_pool_indices;
  completion.target_attention_backend = target.attention_backend();
  completion.need_mamba_verify_commit = need_mamba_verify_commit_;
  completion.mamba_track_indices = in.mamba_track_indices;
  completion.mamba_track_interval = in.mamba_track_interval;
  completion.sampling_info = verify_sampling ? &*verify_sampling : in.sampling_info;
  if (grammar_mask.defined())
    completion.apply_grammar_mask = [&](at::Tensor& logits) {
      apply_token_bitmask_inplace(logits, grammar_mask, kernels_);
    };
  else completion.apply_grammar_mask = in.apply_grammar_mask;
  completion.sync_target_predict = in.sync_target_predict;
  completion.on_publish = in.on_publish;
  if (proposed.q_rows.defined())
    return complete_verify_selector(std::move(output), completion,
        proposed.candidate_ids, proposed.q_rows, *target_sampling,
        *sampler, block_verification);
  return complete_verify_greedy(std::move(output), completion);
}

DFlashPrefillCompletionOutput DFlashWorkerV2::forward_prefill(
    const ForwardBatch& source, const SamplingBatchInfo& sampling,
    const DFlashPrefillInput& in) {
  TORCH_CHECK(target_model_runner_ && router_, "DFLASH prefill requires initialized worker pools");
  TORCH_CHECK((is_extend(source.forward_mode) && source.batch_size > 0) ||
      (is_idle(source.forward_mode) && source.is_extend_in_batch),
      "DFLASH prefill dispatch requires extend or an idle prefill rank");
  // The target runs with a FULL capture override. Keep the caller's batch
  // metadata intact and use the existing target runner and sampler.
  auto batch = source;
  batch.capture_hidden_mode = CaptureHiddenMode::FULL;
  auto target = target_model_runner_->forward(batch);
  auto pending = target_model_runner_->sampler().launch(
      target.logits_output.next_token_logits, sampling);
  DFlashPrefillCompletionInput completion;
  static_cast<DFlashPrefillInput&>(completion) = in;
  completion.next_token_ids = pending->token_ids;
  auto result = complete_prefill(std::move(target), batch, completion);
  result.pending_sample = std::move(pending);
  return result;
}

DFlashPrefillCompletionOutput DFlashWorkerV2::complete_prefill(
    ModelRunnerOutput target, const ForwardBatch& batch,
    const DFlashPrefillCompletionInput& in) {
  auto ids = in.next_token_ids;
  if (in.sync_target_ids) in.sync_target_ids(ids);
  else if (tp_sync_) tp_sync_->sync(SpecTpSyncSite::DFLASH_TARGET, ids);
  const auto lengths = batch.seq_lens;
  if (in.on_publish) in.on_publish(lengths);
  // Idle DP ranks participated in target prefill, but have no extend
  // metadata. Return early without consuming their captures.
  if (is_idle(batch.forward_mode))
    return {std::move(target), std::move(ids), lengths,
        DFlashDraftInputV2::create_idle_input(device_)};
  TORCH_CHECK(target.logits_output.hidden_states.defined(),
      "DFLASH requires target aux hidden capture for prefill, but got None. "
      "Make sure the target model has DFlash layers-to-capture configured.");
  TORCH_CHECK(batch.extend_seq_lens_cpu && batch.extend_prefix_lens_cpu,
      "DFLASH expected extend_lens / prefix_lens to be populated in extend mode, but got None.");
  TORCH_CHECK(batch.out_cache_loc.defined(),
      "DFLASH prefill expected out_cache_loc, but got None.");
  // init_new already computed these extend positions from the same host
  // prefix/extend lengths. Keep its owner rather than duplicate preparation.
  append_target_hidden_to_draft_kv_by_loc(target.logits_output.hidden_states,
      in.draft_cache_locs, batch.positions, {}, {}, in.swa_cache_locs);
  target.logits_output.hidden_states = at::Tensor{};
  auto next = make_draft_input_v2(ids, lengths);
  return {std::move(target), std::move(ids), lengths, std::move(next)};
}

ForwardBatch DFlashWorkerV2::prepare_target_verify(const ForwardBatch& committed,
    const at::Tensor& tokens, const at::Tensor& positions,
    const at::Tensor& locations, std::shared_ptr<PagedAttentionPlan> plan,
    const std::function<void(ForwardBatch&)>& prepare_mamba_track,
    const at::Tensor& reserved, std::optional<std::int64_t> reserved_sum) const {
  auto batch = dflash_verify_host_bounds(committed, block_size_, reserved, reserved_sum);
  batch.out_cache_loc = locations.flatten();
  DFlashVerifyInput verify(tokens.reshape({-1}), positions, block_size_);
  return verify.prepare_forward_batch(batch, std::move(plan), prepare_mamba_track);
}

CudaGraphInit DFlashWorkerV2::target_cuda_graph_init(std::vector<std::int64_t> batches) {
  TORCH_CHECK(target_model_runner_, "DFLASH target capture requires a bound runner");
  UniformSpecGraphConfig config;
  config.capture_group = target_model_runner_->group();
  config.capture_hidden_mode = CaptureHiddenMode::FULL;
  config.make_spec = [](const at::Tensor& ids, const at::Tensor& positions, std::int64_t width) {
    return std::make_shared<DFlashVerifyInput>(ids, positions, width);
  };
  // The target keeps its own graphs (the prefill graph runner) and its decode
  // runner captures TARGET_VERIFY.
  auto init = target_model_runner_->model().cuda_graph_init();
  init.decode = make_uniform_spec_decode_graph_init(*target_model_runner_, std::move(batches),
      block_size_, std::move(config)).decode;
  return init;
}

ModelRunnerOutput DFlashWorkerV2::forward_target_verify(ModelRunner& runner, ForwardBatch& batch) {
  if (is_idle(batch.forward_mode)) return runner.forward(batch);
  TORCH_CHECK(is_target_verify(batch.forward_mode) &&
      std::dynamic_pointer_cast<DFlashVerifyInput>(batch.spec_info),
      "DFLASH target dispatch requires its prepared verify input");
  auto* backend = runner.attention_backend();
  TORCH_CHECK(backend, "DFLASH target runner has no attention backend");
  const auto* graphs = runner.decode_graph_runner();
  batch.can_run_decode_cuda_graph = graphs && graphs->can_run_graph(batch);
  if (batch.can_run_decode_cuda_graph) {
    // Replay stages its own stable metadata. Do not prepare a second eager
    // plan whose tensors the captured forward never consumes.
    batch.mark_forward_metadata_ready();
    return runner.forward_prepared(batch);
  }
  if (batch.needs_forward_metadata_init()) {
    backend->init_forward_metadata(batch);
    batch.mark_forward_metadata_ready();
  }
  return runner.forward_prepared(batch);
}

bool DFlashWorkerV2::supports_dp_speculation() const noexcept {
  if (!supports_dp_attention() || !target_model_runner_ ||
      !target_model_runner_->dp_attention_config())
    return false;
  const auto* backend = target_model_runner_->attention_backend();
  return backend && !backend->creates_paged_plans();
}

void DFlashWorkerV2::set_speculative_dp_step(SpeculativeDpStep step) {
  if (!supports_dp_speculation() || dp_step_ || step.num_tokens.empty() ||
      step.num_tokens.size() != step.num_tokens_for_logprob.size())
    throw std::logic_error("DP speculative step requires attention DP and one count per shard");
  dp_step_ = std::move(step);
}

ModelRunnerOutput DFlashWorkerV2::run_verify_dp(ModelRunner& runner, ForwardBatch& batch) {
  TORCH_CHECK(round_dp_, "DFLASH dp-attention verify requires the round's synchronized counts");
  const auto& dp = runner.dp_attention_config();
  auto* backend = runner.attention_backend();
  TORCH_CHECK(dp && backend, "DFLASH dp-attention verify requires the target's DP geometry and backend");
  TORCH_CHECK(batch.spec_info && batch.spec_info->num_tokens_per_req() == block_size_,
      "DFLASH dp-attention verify requires its prepared block input");
  const auto* graphs = runner.decode_graph_runner();
  batch.init_speculative_mlp_sync_fields(round_dp_->num_tokens, round_dp_->num_tokens_for_logprob,
      dflash_dp_verify_graph_vote(*round_dp_, batch.is_extend_in_batch,
          graphs && graphs->supports_idle_verify()));
  if (batch.can_run_decode_cuda_graph && graphs && graphs->can_run_graph(batch)) {
    // All shards replay the same bucket. An idle shard stages only discard
    // rows and receives empty live logits and hidden states.
    batch.forward_mode = ForwardMode::TARGET_VERIFY;
    return forward_target_verify(runner, batch);
  }
  // Eager: prepare_mlp_sync_batch, then the attention plan of the padded batch,
  // forward, post_forward_mlp_sync_batch. Backends read the vote as a planned
  // replay; an eager forward drops it.
  batch.can_run_decode_cuda_graph = false;
  const auto* custom = runner.group() ? runner.group()->custom_all_reduce() : nullptr;
  batch.prepare_mlp_sync_batch(*dp, backend->get_cuda_graph_seq_len_fill_value(),
      &runner.package_kernels(), custom ? custom->layout().max_size : 0);
  // A hybrid target relabels an idle shard to TARGET_VERIFY over its padding
  // rows; with none (SUM_LEN) it forwards IDLE, whose collectives match.
  if (!batch.batch_size) batch.forward_mode = ForwardMode::IDLE;
  else if (!is_idle(batch.forward_mode)) backend->init_forward_metadata(batch);
  batch.mark_forward_metadata_ready();
  auto output = runner.forward_prepared(batch);
  batch.post_forward_mlp_sync_batch(output.logits_output);
  return output;
}

void DFlashWorkerV2::idle_verify() {
  TORCH_CHECK(target_model_runner_ && target_model_runner_->attention_backend(),
      "DFLASH idle DP verify requires initialized target attention backend");
  auto verify = dflash_idle_verify_batch(device_, block_size_);
  (void)run_verify_dp(*target_model_runner_, verify);
}

void DFlashWorkerV2::adjust_verify_logits(
    at::Tensor& logits, const DFlashVerifyCompletionInput& in) {
  if (in.sampling_info && !in.target_predict.defined())
    apply_dflash_verify_logits_adjustments(logits, in.sampling_info, block_size_);
  if (in.apply_grammar_mask) in.apply_grammar_mask(logits);
}

DFlashVerifyCompletionOutput DFlashWorkerV2::complete_verify_greedy(
    ModelRunnerOutput target, const DFlashVerifyCompletionInput& in) {
  auto& logits = target.logits_output.next_token_logits;
  adjust_verify_logits(logits, in);
  auto accepted = accept_block_greedy(in.candidates, logits, in.prefix_lens,
      in.target_predict, in.sync_target_predict);
  return finish_verify(std::move(target), in, std::move(accepted));
}

DFlashVerifyCompletionOutput DFlashWorkerV2::complete_verify_selector(
    ModelRunnerOutput target, const DFlashVerifyCompletionInput& in,
    const at::Tensor& ids, const at::Tensor& q, const SpeculativeVerifySamplingInfo& sampling,
    Sampler& sampler, bool block_verification) {
  // A resolved target argmax takes precedence over selector sampling.
  if (in.target_predict.defined())
    return complete_verify_greedy(std::move(target), in);
  auto& logits = target.logits_output.next_token_logits;
  adjust_verify_logits(logits, in);
  auto accepted = accept_block_selector_sampled(in.candidates, logits, ids, q,
      sampling, sampler, block_verification, in.sync_target_predict);
  return finish_verify(std::move(target), in, std::move(accepted));
}

DFlashVerifyCompletionOutput DFlashWorkerV2::finish_verify(
    ModelRunnerOutput target, const DFlashVerifyCompletionInput& in,
    DFlashAcceptOutput accepted) {
  if (!accepted.new_seq_lens.defined())
    accepted.new_seq_lens = in.prefix_lens + accepted.commit_lens.to(in.prefix_lens.scalar_type());
  if (in.need_mamba_verify_commit) {
    TORCH_CHECK(in.target_attention_backend, "DFLASH recurrent verify requires target attention backend");
    update_target_mamba_state_after_verify(*in.target_attention_backend, true,
        in.prefix_lens, accepted.new_seq_lens, accepted.commit_lens,
        in.mamba_track_indices, in.mamba_track_interval, in.req_pool_indices);
  }
  if (in.on_publish) in.on_publish(accepted.new_seq_lens);
  auto hidden = target.logits_output.hidden_states;
  TORCH_CHECK(hidden.defined(), "DFLASH verify requires target hidden states, but got None.");
  hidden = hidden.view({in.candidates.size(0), block_size_, -1});
  append_target_hidden_to_draft_kv_by_loc(hidden.reshape({-1, hidden.size(-1)}),
      in.draft_cache_locs, in.positions, in.draft_cache_locs.view(in.candidates.sizes()),
      accepted.commit_lens, in.swa_cache_locs);
  target.logits_output.hidden_states = at::Tensor{};
  auto next = make_draft_input_v2(accepted.bonus, accepted.new_seq_lens);
  return {std::move(target), std::move(accepted), std::move(next)};
}

ForwardBatch DFlashWorkerV2::prepare_draft_forward(ModelRunner& runner,
    const DFlashDraftForwardInput& in, std::shared_ptr<PagedAttentionPlan> plan) {
  const auto bs = in.req_pool_indices.numel();
  TORCH_CHECK(block_size_ > 0 && bs > 0 && plan,
      "DFLASH draft forward requires a nonempty prepared block and attention plan");
  const auto& block = in.block;
  auto host = block.seq_lens_cpu;
  at::Tensor prefix;
  std::int64_t sum;
  if (in.use_compact_draft_cache) {
    prefix = compute_compact_draft_seq_lens(in.prefix_lens);
    fill_compact_seq_lens_cpu_bound(in.batch_seq_lens_cpu, in.nxt_kv_lens_cpu, host);
    rebuild_compact_draft_cache(runner.request_pool()->req_to_token(),
        in.target_req_to_token, in.req_pool_indices, in.prefix_lens, prefix,
        block.verify_cache_locs, bs, block_size_, in.full_to_swa);
    sum = host.sum().item<std::int64_t>();
  } else {
    prefix = in.prefix_lens;
    if (in.batch_seq_lens_cpu.defined()) {
      host.copy_(in.batch_seq_lens_cpu); host.add_(block_size_);
      sum = host.sum().item<std::int64_t>();
    } else if (in.nxt_kv_lens_cpu.defined()) {
      TORCH_CHECK(in.nxt_kv_lens_sum, "DFLASH reserved host lengths require their sum");
      host.copy_(in.nxt_kv_lens_cpu); sum = *in.nxt_kv_lens_sum;
    } else {
      TORCH_CHECK(in.allocated_lens.size() == static_cast<std::size_t>(bs),
          "DFLASH draft forward requires one allocated length per request");
      for (std::int64_t row = 0; row < bs; ++row)
        host[row].fill_(in.allocated_lens[row]);
      sum = host.sum().item<std::int64_t>();
    }
  }
  ForwardBatch batch;
  batch.forward_mode = ForwardMode::TARGET_VERIFY;
  batch.batch_size = bs; batch.device = device_;
  batch.input_ids = block.ids.flatten();
  batch.req_pool_indices = in.req_pool_indices;
  batch.seq_lens = prefix;
  batch.out_cache_loc = block.verify_cache_locs.flatten();
  batch.seq_lens_sum = sum;
  auto host_i64 = host.to(at::kCPU, at::kLong).contiguous();
  batch.seq_lens_cpu.assign(host_i64.data_ptr<std::int64_t>(),
      host_i64.data_ptr<std::int64_t>() + bs);
  batch.positions = block.positions.flatten();
  batch.input_embeds = in.input_embeds;
  batch.capture_hidden_mode = CaptureHiddenMode::NULL_MODE;
  batch.global_num_token_non_padded_cpu = bs * block_size_;
  if (in.enable_num_token_non_padded)
    batch.num_token_non_padded = at::full({}, bs * block_size_,
        at::TensorOptions().device(device_).dtype(at::kInt));
  batch.can_run_decode_cuda_graph = in.can_run_decode_cuda_graph;
  batch.decode_cuda_graph_token_width = block_size_;
  auto spec = make_draft_block_spec_info(block_size_, device_);
  spec->plan = std::move(plan);
  spec->qo = at::arange(bs + 1, at::TensorOptions().device(at::kCPU).dtype(at::kInt)) * block_size_;
  spec->req_pool_indices = in.req_pool_indices;
  spec->kv_lens = prefix.to(at::kLong) + block_size_;
  spec->tokens = bs * block_size_;
  spec->full_window_rows = in.full_window ? bs : 0;
  batch.spec_info = std::move(spec);
  return batch;
}

DFlashDraftForwardOutput DFlashWorkerV2::forward_selector_draft(ModelRunner& runner,
    ForwardBatch& batch, const DFlashDraftBlock& block, DFlashSelectorHooks& selector,
    const DFlashSelectorSamplingInfo* info, bool enabled, SelectorDraftSampler* sampler) {
  auto* backend = runner.attention_backend();
  TORCH_CHECK(backend, "DFLASH draft runner has no attention backend");
  auto* graphs = runner.decode_graph_runner();
  const bool replay = batch.can_run_decode_cuda_graph && graphs && graphs->can_run_graph(batch);
  at::Tensor hidden;
  if (replay) {
    sampler = draft_sampler_.get();
    if (sampler) sampler->stage_sampling_params(batch.batch_size, info);
    hidden = graphs->execute_unplanned(batch);
  } else {
    backend->init_forward_metadata(batch);
    batch.mark_forward_metadata_ready();
    auto result = sampler ? runner.forward_prepared_capture(batch) : runner.forward_prepared(batch);
    hidden = result.logits_output.hidden_states;
  }
  TORCH_CHECK(hidden.defined(), "DFLASH draft model returned no hidden states.");
  DFlashSelectorOutput proposal;
  const auto bs = batch.batch_size;
  if (sampler) {
    proposal.tokens = sampler->out.narrow(0, 0, bs * (block_size_ - 1)).view({bs, block_size_ - 1});
    if (enabled && info && !info->is_all_greedy) {
      proposal.candidate_ids = sampler->candidate_out.narrow(0, 0, bs);
      proposal.q_rows = sampler->q_out.narrow(0, 0, bs);
    }
  } else {
    proposal = propose_selector_block(selector, hidden, bs, block.ids.select(1, 0), info, enabled);
  }
  auto tokens = block.tokens;
  tokens.select(1, 0).copy_(block.ids.select(1, 0));
  tokens.slice(1, 1).copy_(proposal.tokens);
  return {hidden, tokens, proposal.candidate_ids, proposal.q_rows};
}

void DFlashWorkerV2::update_target_mamba_state_after_verify(AttentionBackend& backend,
    bool needed, const at::Tensor& before, const at::Tensor& after,
    const at::Tensor& commit_lens, const at::Tensor& track_ids,
    std::int64_t interval, const at::Tensor& req_pool_indices) {
  if (!needed) return;
  const auto last = commit_lens.to(at::kLong) - 1;
  at::Tensor track_steps;
  if (track_ids.defined()) {
    // Floor division, including negative sentinel lengths.
    const auto pre_grid = at::floor_divide(before, interval);
    const auto post_grid = at::floor_divide(after, interval);
    const auto crossing = pre_grid.ne(post_grid);
    const auto step = (post_grid * interval - before - 1).clamp_min(0);
    const auto can_track = crossing.logical_and(step.lt(commit_lens.to(step.scalar_type())));
    track_steps = at::where(can_track, step.to(at::kLong), at::full_like(step, -1, at::kLong));
  }
  backend.update_mamba_state_after_mtp_verify(last, track_ids, track_steps,
      req_pool_indices.slice(0, 0, commit_lens.size(0)));
}

namespace {
at::Tensor selector_greedy_mask(std::int64_t bs, const DFlashSelectorSamplingInfo* info,
    const at::Device& device) {
  return info ? info->top_ks.le(1).view({-1})
              : at::ones({bs}, at::TensorOptions().device(device).dtype(at::kBool));
}
}

std::pair<at::Tensor, at::Tensor> dflash_selector_lattice(DFlashSelectorHooks& model,
    const at::Tensor& hidden, const at::Tensor& anchors) {
  auto [ids, unary] = model.compute_candidates(hidden.reshape({-1, hidden.size(-1)}));
  ids = ids.view({hidden.size(0), hidden.size(1), -1});
  return {ids, model.build_selector_lattice(ids, unary.view({hidden.size(0), hidden.size(1), -1}), hidden, anchors)};
}

SelectorDraftSampler::SelectorDraftSampler(DFlashSelectorHooks& model, std::int64_t block,
    std::int64_t max_bs, at::Device device, bool enabled)
    : model_(model), block_size_(block), sampling_enabled_(enabled) {
  const auto gamma = block - 1, k = model.selector_top_k();
  const auto options = at::TensorOptions().device(device);
  out = at::empty({max_bs * gamma}, options.dtype(at::kLong));
  temperatures = at::ones({max_bs}, options.dtype(at::kFloat));
  greedy_mask = at::ones({max_bs}, options.dtype(at::kBool));
  uniforms = at::empty({max_bs, gamma}, options.dtype(at::kFloat));
  candidate_out = at::empty({max_bs, gamma, k}, options.dtype(at::kLong));
  q_out = at::empty({max_bs, gamma, k}, options.dtype(at::kFloat));
}

void SelectorDraftSampler::stage_sampling_params(std::int64_t bs, const DFlashSelectorSamplingInfo* info) {
  auto temps = temperatures.slice(0, 0, bs), greedy = greedy_mask.slice(0, 0, bs);
  if (!info || !sampling_enabled_) {
    temps.fill_(1.0); greedy.fill_(true); return;
  }
  at::clamp_min_out(temps, info->temperatures.view({-1}).slice(0, 0, bs).to(at::kFloat), 1e-5);
  greedy.copy_(selector_greedy_mask(bs, info, greedy.device()));
}

void SelectorDraftSampler::operator()(const at::Tensor& hidden, const at::Tensor& input_ids) {
  const auto bs = hidden.size(0) / block_size_;
  auto ids = input_ids.view({bs, block_size_});
  auto hs = hidden.view({bs, block_size_, -1}).slice(1, 1);
  auto [candidates, scores] = dflash_selector_lattice(model_, hs, ids.select(1, 0));
  auto [tokens, q] = model_.sample_selector_path(candidates, scores,
      uniforms.slice(0, 0, bs).uniform_(), temperatures.slice(0, 0, bs), greedy_mask.slice(0, 0, bs));
  out.slice(0, 0, tokens.numel()).copy_(tokens.reshape({-1}));
  candidate_out.slice(0, 0, bs).copy_(candidates);
  q_out.slice(0, 0, bs).copy_(q);
}

DFlashSelectorOutput DFlashWorkerV2::propose_selector_block(DFlashSelectorHooks& model,
    const at::Tensor& hidden, std::int64_t bs, const at::Tensor& anchors,
    const DFlashSelectorSamplingInfo* info, bool enabled) {
  TORCH_CHECK(hidden.defined(), "DFLASH selector draft returned no hidden states.");
  auto hs = hidden.view({bs, block_size_, -1}).slice(1, 1);
  const auto n = hs.size(1);
  auto [ids, scores] = dflash_selector_lattice(model, hs, anchors);
  const auto options = at::TensorOptions().device(hs.device());
  auto temps = !info || !enabled ? at::ones({bs}, options.dtype(at::kFloat))
      : info->temperatures.view({-1}).to(at::kFloat).clamp_min(1e-5);
  auto greedy = !enabled ? at::ones({bs}, options.dtype(at::kBool)) : selector_greedy_mask(bs, info, hs.device());
  auto [tokens, q] = model.sample_selector_path(ids, scores,
      at::rand({bs, n}, options.dtype(at::kFloat)), temps, greedy);
  const bool sampled = enabled && info && !info->is_all_greedy;
  return {tokens.view({bs, n}), sampled ? ids : at::Tensor{}, sampled ? q : at::Tensor{}};
}

void DFlashWorkerV2::ensure_draft_block_buffers(std::int64_t bs) {
  auto cap = draft_block_buffers_.ids.defined() ? draft_block_buffers_.ids.size(0) : 0;
  if (cap >= bs) return;
  auto new_cap = std::max(bs, cap > 0 ? cap * 2 : bs);
  auto options = at::TensorOptions().device(device_).dtype(at::kLong);
  draft_block_buffers_ = {at::empty({new_cap, block_size_}, options),
      at::empty({new_cap, block_size_}, options), at::empty({new_cap, block_size_}, options),
      at::empty({new_cap, block_size_}, options), at::empty({new_cap}, options.dtype(at::kInt)),
      at::empty({new_cap}, options.device(at::kCPU).dtype(at::kInt))};
}

DFlashDraftBlock DFlashWorkerV2::prepare_draft_block(const at::Tensor& bonus,
    const at::Tensor& prefix, const at::Tensor& reqs, const at::Tensor& table,
    std::int64_t mask_token_id) {
  TORCH_CHECK(block_size_ > 0, "DFLASH preparation requires the configured block size");
  auto bs = prefix.numel();
  ensure_draft_block_buffers(bs);
  TORCH_CHECK(draft_block_buffers_.ids.defined(), "DFLASH draft buffers are not initialized");
  auto& b = draft_block_buffers_;
  DFlashDraftBlock result{b.ids.slice(0, 0, bs), b.positions.slice(0, 0, bs),
      b.verify_cache_locs.slice(0, 0, bs), b.tokens.slice(0, 0, bs),
      b.end.slice(0, 0, bs), b.seq_lens_cpu.slice(0, 0, bs)};
  if (use_triton_prepare_block_) {
    try {
      prepare_dflash_draft_block_unchecked(kernels_, bonus.view({-1}), prefix.view({-1}),
          reqs.view({-1}), table, result.ids, result.positions, result.verify_cache_locs, mask_token_id);
      return result;
    } catch (const std::exception& e) {
      use_triton_prepare_block_ = false;
      std::cerr << "DFLASH Triton prepare_block failed; falling back to eager path: " << e.what() << '\n';
    }
  }
  result.ids.fill_(mask_token_id);
  result.ids.select(1, 0).copy_(bonus);
  at::add_out(result.positions, prefix.unsqueeze(1), block_pos_offsets_);
  auto locs = assign_extend_cache_locs(kernels_, reqs, table, prefix, prefix + block_size_, bs, block_size_);
  result.verify_cache_locs.copy_(locs.view({bs, block_size_}));
  return result;
}

std::pair<at::Tensor, at::Tensor> dflash_commit_accept(const at::Tensor& candidates,
    const at::Tensor& accept, const at::Tensor& bonus) {
  auto out = at::empty_like(candidates, candidates.options().dtype(at::kLong));
  out.slice(1, 0, -1).copy_(candidates.slice(1, 1));
  out.select(1, out.size(1) - 1).fill_(0);
  out.scatter_(1, accept.to(at::kLong).unsqueeze(1), bonus.unsqueeze(1));
  return {out, accept.to(at::kInt) + 1};
}

at::Tensor dflash_chain_accept_indices(const at::Tensor& commit, std::int64_t block_size) {
  auto options = commit.options().dtype(at::kLong);
  auto steps = at::arange(block_size, options);
  auto flat = at::arange(commit.numel(), options).unsqueeze(1) * block_size + steps;
  return at::where(steps < commit.unsqueeze(1), flat, -1);
}

void DFlashWorkerV2::ensure_accept_bonus_buffers(std::int64_t bs, std::int64_t block_size) {
  if (accept_bonus_buffer_cap_ >= bs) return;
  auto cap = std::max(bs, accept_bonus_buffer_cap_ > 0 ? accept_bonus_buffer_cap_ * 2 : bs);
  auto options = at::TensorOptions().device(device_);
  accept_len_buf_ = at::empty({cap}, options.dtype(at::kInt));
  for (std::size_t i = 0; i < 2; ++i) {
    commit_lens_bufs_[i] = at::empty({cap}, options.dtype(at::kInt));
    bonus_id_bufs_[i] = at::empty({cap}, options.dtype(at::kLong));
    out_tokens_bufs_[i] = at::empty({cap, block_size}, options.dtype(at::kLong));
    new_seq_lens_bufs_[i] = at::empty({cap}, options.dtype(at::kLong));
  }
  accept_bonus_buffer_cap_ = cap;
}

DFlashAcceptOutput DFlashWorkerV2::next_accept_bonus_buffers(std::int64_t bs, std::int64_t block_size) {
  ensure_accept_bonus_buffers(bs, block_size);
  TORCH_CHECK(accept_len_buf_.defined(), "DFLASH accept buffer is not initialized");
  auto slot = accept_bonus_buffer_slot_;
  accept_bonus_buffer_slot_ = (slot + 1) % 2;
  return {accept_len_buf_.slice(0, 0, bs), commit_lens_bufs_[slot].slice(0, 0, bs),
      bonus_id_bufs_[slot].slice(0, 0, bs), out_tokens_bufs_[slot].slice(0, 0, bs),
      new_seq_lens_bufs_[slot].slice(0, 0, bs)};
}

DFlashAcceptOutput DFlashWorkerV2::accept_block_greedy(const at::Tensor& candidates,
    const at::Tensor& logits, const at::Tensor& prefix, at::Tensor predict,
    const std::function<void(at::Tensor&)>& sync) {
  TORCH_CHECK(block_size_ > 0 && candidates.dim() == 2 && candidates.size(1) == block_size_,
      "DFLASH acceptance requires the configured block size");
  auto bs = candidates.size(0), block = block_size_;
  if (!predict.defined()) predict = at::argmax(logits, -1);
  predict = predict.view({bs, block});
  if (sync) sync(predict);
  else if (tp_sync_) tp_sync_->sync(SpecTpSyncSite::DFLASH_ACCEPT_GREEDY, predict);
  if (use_triton_accept_bonus_) {
    try {
      auto result = next_accept_bonus_buffers(bs, block);
      compute_dflash_accept_bonus_triton_unchecked(kernels_, candidates, predict,
          result.accept_len, result.commit_lens, result.bonus, result.out_tokens,
          prefix, result.new_seq_lens);
      return result;
    } catch (const std::exception& e) {
      use_triton_accept_bonus_ = false;
      std::cerr << "DFLASH Triton accept/bonus failed; falling back to eager path: " << e.what() << '\n';
    }
  }
  auto [accept, bonus] = compute_dflash_correct_drafts_and_bonus(kernels_, candidates, predict);
  auto [out, commit] = dflash_commit_accept(candidates, accept, bonus);
  return {accept, commit, bonus, out, {}};
}

DFlashWorkerV2::DFlashWorkerV2(const PackageKernels& kernels, DFlashModelHooks& model,
    KVLayerRouter& router, at::Device device, std::int64_t max_position_hint,
    std::optional<std::int64_t> draft_window_size, std::int64_t draft_compact_page_size,
    std::int64_t block_size)
    : kernels_(kernels), draft_model_(model), router_(&router), device_(device),
      max_position_hint_(max_position_hint), draft_window_size_(draft_window_size),
      draft_compact_page_size_(draft_compact_page_size), block_size_(block_size) {
  if (block_size_ > 0) block_pos_offsets_ = at::arange(block_size_, at::TensorOptions().device(device_).dtype(at::kLong));
}

at::Tensor DFlashWorkerV2::compute_compact_draft_seq_lens(const at::Tensor& seq_lens) const {
  TORCH_CHECK(draft_window_size_, "DFLASH compact cache requires a draft window");
  auto visible = at::clamp_max(seq_lens.to(device_, at::kInt), *draft_window_size_);
  if (draft_compact_page_size_ <= 1) return visible;
  auto lens = seq_lens.to(at::kLong);
  auto start = lens - visible.to(at::kLong);
  auto aligned = start - at::remainder(start, draft_compact_page_size_);
  return (lens - aligned).to(at::kInt);
}

void DFlashWorkerV2::compute_compact_draft_seq_lens_host(const at::Tensor& host,
    at::Tensor out) const {
  TORCH_CHECK(draft_window_size_, "DFLASH compact cache requires a draft window");
  auto bound = *draft_window_size_ + (draft_compact_page_size_ > 1 ? draft_compact_page_size_ : 0);
  out.copy_(at::clamp_max(host.to(at::kCPU, at::kLong), bound).to(at::kInt));
}

void DFlashWorkerV2::fill_compact_seq_lens_cpu_bound(const at::Tensor& batch,
    const at::Tensor& next, at::Tensor out) const {
  if (batch.defined()) compute_compact_draft_seq_lens_host(batch, out);
  else if (next.defined()) compute_compact_draft_seq_lens_host(next, out);
  else {
    TORCH_CHECK(draft_window_size_, "DFLASH compact cache requires a draft window");
    out.fill_(*draft_window_size_ + (draft_compact_page_size_ > 1 ? draft_compact_page_size_ : 0));
  }
}

at::Tensor DFlashWorkerV2::gather_req_to_token_masked(const at::Tensor& table,
    at::Tensor reqs, const at::Tensor& positions, at::Tensor mask,
    const std::string& context) const {
  TORCH_CHECK(positions.dim() == 2, context, " expected 2D positions");
  TORCH_CHECK(mask.sizes() == positions.sizes(), context, " mask/position shape mismatch");
  reqs = reqs.to(at::kLong);
  mask = mask.to(at::kBool);
  if (table.size(1) <= 0) {
    TORCH_CHECK(!mask.any().item<bool>(), context, " req_to_token table is empty but gather mask is non-empty");
    return at::empty({0}, at::TensorOptions().device(device_).dtype(at::kLong));
  }
  auto safe_positions = positions.masked_fill(at::logical_not(mask), 0);
  return table.index({reqs.unsqueeze(1), safe_positions}).index({mask}).to(at::kLong);
}

at::Tensor DFlashWorkerV2::gather_req_to_token_segments(const at::Tensor& table,
    at::Tensor reqs, const at::Tensor& start, at::Tensor lengths) const {
  lengths = lengths.to(at::kLong);
  if (!lengths.numel()) return at::empty({0}, at::TensorOptions().device(device_).dtype(at::kLong));
  auto max_len = lengths.max().item<std::int64_t>();
  if (max_len <= 0) return at::empty({0}, at::TensorOptions().device(device_).dtype(at::kLong));
  reqs = reqs.to(at::kLong);
  auto offsets = at::arange(max_len, at::TensorOptions().device(device_).dtype(at::kLong)).unsqueeze(0);
  auto positions = start.defined() ? start.to(at::kLong).unsqueeze(1) + offsets : offsets.expand({reqs.size(0), -1});
  auto mask = offsets < lengths.unsqueeze(1);
  return gather_req_to_token_masked(table, reqs, positions, mask, "DFLASH req_to_token segment gather");
}

void DFlashWorkerV2::rebuild_compact_draft_cache(const at::Tensor& draft,
    const at::Tensor& target, const at::Tensor& reqs, const at::Tensor& prefix,
    const at::Tensor& draft_prefix, const at::Tensor& verify, std::int64_t bs,
    std::int64_t block, const at::Tensor& full_to_swa) {
  auto start = prefix.to(at::kLong) - draft_prefix.to(at::kLong);
  rebuild_compact_draft_req_to_token(kernels_, draft, target, reqs, start,
      draft_prefix, verify, bs, block, full_to_swa);
}

void DFlashWorkerV2::init_fused_kv_helper() {
  fused_kv_helper_.reset();
  use_fused_kv_materialize_ = false;
  if (!draft_model_.context_layer_count() || !draft_model_.supports_fused_context_kv()) return;
  try {
    std::vector<FusedKVMaterializeLayer> layers;
    for (std::size_t i = 0; i < draft_model_.context_layer_count(); ++i) {
      auto layer = draft_model_.context_attention(i).fused_context_kv_layer();
      if (!layer) return;
      layers.push_back(std::move(*layer));
    }
    const auto& first = layers.front();
    fused_kv_helper_ = std::make_unique<FusedKVMaterializeHelper>(kernels_, layers,
        first.rotary, first.num_kv_heads, first.head_dim, device_, max_position_hint_);
    use_fused_kv_materialize_ = true;
  } catch (const std::exception& e) {
    std::cerr << "DFLASH fused KV initialization failed, falling back to sequential path: " << e.what() << '\n';
  }
}

void DFlashWorkerV2::write_layer_kv(std::size_t i, at::Tensor key, at::Tensor value,
    const at::Tensor& loc, const at::Tensor& loc_2d, const at::Tensor& commit,
    const at::Tensor& swa) {
  const auto& attn = draft_model_.context_attention(i).descriptor();
  const bool prefix = loc_2d.defined() && commit.defined();
  TORCH_CHECK(router_, "DFLASH context writes require allocated draft pools");
  auto windows = layer_window_locs(*router_, attn.layer_id,
      swa.defined() && prefix ? swa.view_as(loc_2d) : swa);
  KVWriteLoc write_loc(prefix ? loc_2d : loc, {}, true, std::move(windows));
  auto layer = router_->layer(attn.layer_id);
  KVCacheScale ks = attn.k_scale, vs = attn.v_scale;
  if (layer.key().scalar_type() == at::kFloat8_e4m3fn) {
    if (prefix) {
      // Keep scaled operands in FP32 through the E4M3 conversion, as in the
      // ordinary store, rather than rounding the division to the input dtype.
      // Unit scale needs no intermediate allocation.
      if (attn.k_scale.defined()) key = key.to(at::kFloat);
      else ks = 1.;
      if (attn.v_scale.defined()) value = value.to(at::kFloat);
      else vs = 1.;
    } else {
      key = quantize_e4m3_cache_row(key, attn.k_scale);
      value = quantize_e4m3_cache_row(value, attn.v_scale);
    }
  }
  if (prefix) layer.store_prefix(kernels_, attn, write_loc, commit, key, value, ks, vs);
  else layer.store(attn, write_loc, key, value, ks, vs);
}

void DFlashWorkerV2::append_target_hidden_fused(const at::Tensor& hidden,
    const at::Tensor& positions, const at::Tensor& loc, const at::Tensor& loc_2d,
    const at::Tensor& commit, const at::Tensor& swa) {
  if (!fused_kv_helper_) throw std::runtime_error("DFLASH fused KV helper is not initialized.");
  fused_kv_helper_->materialize(hidden, positions,
      [&](std::int64_t i, const at::Tensor& key, const at::Tensor& value) {
        write_layer_kv(i, key, value, loc, loc_2d, commit, swa);
      });
}

void DFlashWorkerV2::append_target_hidden_sequential(const at::Tensor& hidden,
    const at::Tensor& positions, const at::Tensor& loc, const at::Tensor& swa) {
  for (std::size_t i = 0; i < draft_model_.context_layer_count(); ++i) {
    const auto& attn = draft_model_.context_attention(i);
    auto h = draft_model_.prepare_context_hidden_for_kv(i, hidden);
    auto [k, v] = attn.kv_proj_only(h);
    k = attn.apply_k_rope(positions, attn.apply_k_norm(k));
    const auto& desc = attn.descriptor();
    write_layer_kv(i, k.view({-1, desc.tp_k_head_num, desc.head_dim}),
        v.view({-1, desc.tp_k_head_num, desc.head_dim}), loc, {}, {}, swa);
  }
}

void DFlashWorkerV2::append_target_hidden_to_draft_kv_by_loc(at::Tensor hidden,
    at::Tensor loc, at::Tensor positions, at::Tensor loc_2d, at::Tensor commit, at::Tensor swa) {
  if (!hidden.defined()) throw std::runtime_error("DFLASH missing target hidden context features.");
  if (!hidden.numel()) return;
  if (hidden.dim() != 2) throw std::invalid_argument("DFLASH target_hidden must be 2D.");
  if (loc.dim() != 1) throw std::invalid_argument("DFLASH cache_loc must be 1D.");
  if (positions.dim() != 1) throw std::invalid_argument("DFLASH positions must be 1D.");
  auto tokens = hidden.size(0);
  if (tokens > loc.numel()) {
    if (!logged_padding_trim_) {
      std::cerr << "DFLASH target_hidden has " << tokens - loc.numel()
                << " trailing padding row(s); trimming to cache_loc length=" << loc.numel() << '\n';
      logged_padding_trim_ = true;
    }
    hidden = hidden.slice(0, 0, loc.numel()); tokens = loc.numel();
  }
  if (loc.numel() != tokens) throw std::invalid_argument("DFLASH cache_loc length mismatch.");
  if (positions.numel() != tokens) throw std::invalid_argument("DFLASH positions length mismatch.");
  if (loc_2d.defined()) {
    if (loc_2d.dim() != 2) throw std::invalid_argument("DFLASH cache_loc_2d must be 2D.");
    if (loc_2d.numel() != tokens) throw std::invalid_argument("DFLASH cache_loc_2d size mismatch.");
    if (!commit.defined()) throw std::invalid_argument("DFLASH cache_loc_2d requires commit_lens for prefix-valid writes.");
  }
  if (swa.defined() && swa.sizes() != loc.sizes())
    throw std::invalid_argument("DFLASH full and window cache locations must have matching shapes.");
  loc = loc.to(device_, at::kLong, true);
  positions = positions.to(device_, at::kLong, true);
  hidden = hidden.to(device_, hidden.scalar_type(), true);
  if (swa.defined()) swa = swa.to(device_, at::kLong, true);
  if (loc_2d.defined()) loc_2d = loc_2d.to(device_, at::kLong, true);
  if (commit.defined()) commit = commit.to(device_, at::kInt, true);
  c10::InferenceMode inference;
  auto context = draft_model_.project_target_hidden(hidden);
  if (loc_2d.defined()) {
    if (loc_2d.size(0) != commit.size(0))
      throw std::invalid_argument("DFLASH cache_loc_2d batch size mismatch.");
    if (!commit.size(0)) return;
  }
  if (use_fused_kv_materialize_ && fused_kv_helper_) {
    try {
      append_target_hidden_fused(context, positions, loc, loc_2d, commit, swa);
      return;
    } catch (const std::exception& e) {
      // A failed fused helper is retired permanently and the same write retries
      // through the per-layer path. This is not an alternate serving backend.
      std::cerr << "DFLASH fused KV append failed; falling back to per-layer path: " << e.what() << '\n';
      use_fused_kv_materialize_ = false; fused_kv_helper_.reset();
    }
  }
  if (!loc_2d.defined()) {
    append_target_hidden_sequential(context, positions, loc, swa);
    return;
  }
  for (std::size_t i = 0; i < draft_model_.context_layer_count(); ++i) {
    const auto& attn = draft_model_.context_attention(i);
    auto h = draft_model_.prepare_context_hidden_for_kv(i, context);
    auto [k, v] = attn.kv_proj_only(h);
    k = attn.apply_k_rope(positions, attn.apply_k_norm(k));
    const auto& desc = attn.descriptor();
    write_layer_kv(i, k.view({-1, desc.tp_k_head_num, desc.head_dim}),
        v.view({-1, desc.tp_k_head_num, desc.head_dim}), loc, loc_2d, commit, swa);
  }
}
}  // namespace qvac_grid
