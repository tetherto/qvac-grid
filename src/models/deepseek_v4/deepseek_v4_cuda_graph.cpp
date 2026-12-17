#include "qvac_grid/models/deepseek_v4/deepseek_v4_attn_backend.h"
#include "qvac_grid/model_executor/forward_context.h"
#include "qvac_grid/layers/logits_processor.h"
#include "qvac_grid/models/deepseek_v4/deepseek_v4_cuda_graph.h"
#include "qvac_grid/models/deepseek_v4/deepseek_v4_executable_model.h"

#include <ATen/cuda/CUDAGraph.h>
#include <c10/cuda/CUDACachingAllocator.h>

#include <algorithm>
#include <stdexcept>
#include <utility>

namespace qvac_grid {

// Device writes of at most this many host scalars use fill kernels instead
// of one host-to-device copy.
constexpr std::size_t kDeviceScalarWriteLimit = 4;

// A model-local key/input handle, never a capture owner. Compression regime,
// row grouping and sampled/greedy separation are existing DSpark specializations.
struct DeepseekV4CudaGraphRunner::PhaseGraph {
  PhaseGraph(DeepseekV4CudaGraphRunner& owner, bool draft, bool sampled,
             const DSV4AttnMetadata& metadata)
      : owner(owner), draft(draft), key(2 * (metadata.batch_size * 32 +
          metadata.c128_graph_regime * 8 + metadata.c4_phase + 1) + (sampled ? 1 : 0)) {}
  struct Input final : SpeculativeGraphInput {
    std::function<at::Tensor()> work;
    std::function<void()> cleanup;
    void prepare_capture() override {}
    at::Tensor forward() override { return work(); }
    void after_warmup() override { cleanup(); }
  };
  auto phase() const { return draft ? SpeculativeCudaGraphRunner::Phase::Draft : SpeculativeCudaGraphRunner::Phase::Verify; }
  void capture(const std::function<at::Tensor()>& work) {
    auto input = std::make_unique<Input>();
    input->work = work;
    at::Tensor noise = draft ? owner.draft_model().draft_noise().offset.clone() : at::Tensor{};
    auto prefix = owner.prefix_lens_.clone();
    auto metadata = (draft ? owner.draft_attention_backend_ : owner.attention_backend_)->forward_metadata;
    input->cleanup = [this, noise, prefix, metadata] {
      if (noise.defined()) owner.draft_model().draft_noise().offset.copy_(noise);
      owner.prefix_lens_.copy_(prefix);
      auto& backend = *(draft ? owner.draft_attention_backend_ : owner.attention_backend_);
      backend.forward_metadata = metadata;
      backend.on_after_cuda_graph_warmup();
    };
    owner.phase_graphs(draft).capture(phase(), key, {owner.device_index_}, {}, std::move(input));
  }
  void replay() { owner.phase_graphs(draft).replay(phase(), key); }
  const at::Tensor& output() const { return owner.phase_graphs(draft).output(phase(), key); }
  std::size_t node_count() const { return owner.phase_graphs(draft).node_count(phase(), key); }
  void synchronize() const { c10::cuda::getCurrentCUDAStream(owner.device_index_).synchronize(); }
  DeepseekV4CudaGraphRunner& owner;
  bool draft;
  std::int64_t key;
};

struct DeepseekV4CudaGraphRunner::DraftEntry {
  explicit DraftEntry(DeepseekV4CudaGraphRunner& owner, bool sampled,
                      DSV4AttnMetadata metadata)
      : metadata(attention_metadata->core), graph(owner, true, sampled, metadata) {
    this->metadata = std::move(metadata);
    anchor = at::zeros(
        {this->metadata.batch_size},
        this->metadata.positions_causal.options().dtype(at::kLong));
    temperatures = at::ones(
        {this->metadata.batch_size},
        this->metadata.positions_causal.options().dtype(at::kFloat));
    greedy_mask = at::zeros(
        {this->metadata.batch_size},
        this->metadata.positions_causal.options().dtype(at::kInt));
  }

  std::shared_ptr<DSV4BackendMetadata> attention_metadata = std::make_shared<DSV4BackendMetadata>();
  DSV4AttnMetadata& metadata;
  at::Tensor anchor;
  at::Tensor temperatures;
  at::Tensor greedy_mask;
  at::Tensor corrected_logits;
  at::Tensor draft_hidden;
  PhaseGraph graph;
};

struct DeepseekV4CudaGraphRunner::TargetEntry {
  explicit TargetEntry(DeepseekV4CudaGraphRunner& owner, bool sampled,
                       DSV4AttnMetadata metadata)
      : metadata(attention_metadata->core), graph(owner, false, sampled, metadata) {
    this->metadata = std::move(metadata);
    input_ids = at::zeros(
        {this->metadata.graph_bucket},
        this->metadata.positions_causal.options().dtype(at::kLong));
  }

  std::shared_ptr<DSV4BackendMetadata> attention_metadata = std::make_shared<DSV4BackendMetadata>();
  DSV4AttnMetadata& metadata;
  at::Tensor input_ids;
  at::Tensor target_hidden;
  at::Tensor logits;
  at::Tensor greedy_tokens;
  at::Tensor commit_lens;
  DeepseekDsparkVerifyAotOutput verify;
  PhaseGraph graph;
};

// Only static model inputs, backend warmup policy, and auxiliary outputs live
// here. CudaGraphBucket owns capture, replay, and destruction before buffers.
struct DeepseekV4CudaGraphRunner::DecodeModel final : CudaGraphModel {
  DecodeModel(DeepseekV4CudaGraphRunner& owner, DSV4AttnMetadata metadata)
      : owner(owner), metadata(attention_metadata->core) {
    this->metadata = std::move(metadata);
    this->metadata.forward_mode = ForwardMode::DECODE;
    input_ids = at::zeros({this->metadata.graph_bucket},
        this->metadata.positions_causal.options().dtype(at::kLong));
    commit_lens = at::ones({this->metadata.batch_size},
        this->metadata.positions_causal.options().dtype(at::kInt));
    // The capture ForwardBatch over the static inputs; the bucket adds the DP
    // token counts it captures with.
    capture_batch.forward_mode = ForwardMode::DECODE;
    capture_batch.batch_size = this->metadata.batch_size;
    capture_batch.input_ids = input_ids;
    capture_batch.device = input_ids.device();
  }

  ForwardBatch* attention_capture_batch() override { return &capture_batch; }
  at::Tensor prepare_replay(ForwardBatch& batch) override {
    ForwardContextScope attention_context({*owner.attention_backend_});
    at::Tensor tokens = batch.input_ids;
    if (requests) {
      auto live = requests(batch);
      auto prefixes = batch.seq_lens_cpu;
      // Attention DP: an idle shard replays its peers' bucket on padding
      // rows only (their seq_lens hold the backend's value, 1).
      if (live.size() != static_cast<std::size_t>(batch.batch_size) ||
          prefixes.size() != live.size() || (live.empty() && !dp))
        throw std::invalid_argument("decode graph requires live request slots and sequence lengths");
      for (auto& prefix : prefixes) --prefix;
      const std::int64_t padding_prefix = prefixes.empty() ? 0 : prefixes.back();
      while (live.size() < static_cast<std::size_t>(metadata.batch_size)) {
        auto padding = owner.cache_->allocate_padding_request();
        if (!padding || !owner.cache_->reserve(*padding, padding_prefix + 1, false))
          throw std::runtime_error("decode graph padding pool is exhausted");
        live.push_back(*padding);
        prefixes.push_back(padding_prefix);
      }
      bool changed = false;
      for (std::size_t i = 0; i < live.size(); ++i)
        changed |= live[i].request.slot != owner.requests_[i].request.slot;
      owner.rebind_requests(std::move(live));
      if (changed) metadata.request_slots.copy_(owner.request_slots_.view(
          {metadata.batch_size, owner.config_->dspark_block_size + 1}).select(1, 0), true);
      owner.prepare_decode_inputs(prefixes, false);
      if (batch.batch_size == 0)
        tokens = at::zeros({metadata.batch_size}, input_ids.options());
      else if (batch.batch_size < metadata.batch_size)
        tokens = at::cat({tokens, tokens.narrow(0, batch.batch_size - 1, 1)
            .expand({metadata.batch_size - batch.batch_size})}, 0);
    }
    owner.select_attention_metadata(attention_metadata);
    input_ids.copy_(tokens.view({metadata.batch_size}), true);
    return {};
  }
  void prepare_capture() override {
    owner.init_attention_metadata(attention_metadata);
    if (requests) {
      ++owner.capture_count_;
      ++owner.decode_state_.capture_count;
    }
  }
  void finish_replay(ForwardBatch&) override {
    if (!requests) return;  // Standalone callers consume auxiliary outputs themselves.
    if (owner.draft_) owner.draft_model().inject_target_hidden_graph(
        target_hidden, metadata, commit_lens, *owner.cache_, owner.requests_);
    ++owner.replay_count_;
    ++owner.decode_state_.replay_count;
    owner.decode_state_.last_key = metadata.batch_size;
    if (replayed) replayed(owner.state());
  }
  void capture_barrier() override {
    if (owner.capture_barrier_) owner.capture_barrier_();
  }
  // Startup uses reserved capture requests. Warmup leaves input IDs unchanged.
  void restore_replay(ForwardBatch&, const at::Tensor&) override {}
  void after_warmup() override {
    // Release the warmup output before cleanup. These auxiliary views are
    // needed only after capture/replay, not across warmups.
    target_hidden = at::Tensor{};
    logits = at::Tensor{};
    c10::cuda::CUDACachingAllocator::emptyCache();
    owner.attention_backend_->forward_metadata = attention_metadata;
    owner.attention_backend_->on_after_cuda_graph_warmup();
  }
  at::Tensor forward() override {
    ForwardContextScope attention_context({*owner.attention_backend_});
    owner.record_attention_metadata(attention_metadata);
    if (dp) {
      // DP decode graph: the bucket's static MLP-synchronized batch
      // (equal per-rank counts) drives the layer transports and logits.
      const DeepseekV4LayerCall call = dp->dp_layer_call(capture_batch);
      auto output = owner.target_->forward_target_verify(
          input_ids, metadata, call, *owner.cache_, owner.requests_);
      target_hidden = output.dspark_target_hidden;
      const LogitsMetadata logits_metadata = LogitsMetadata::from_forward_batch(capture_batch);
      logits = owner.target_->logits(output.hidden_states, owner.all_gather_, &logits_metadata);
      return logits;
    }
    auto output = owner.target_->forward_target_verify(
        input_ids, metadata, owner.all_reduce_, *owner.cache_, owner.requests_);
    target_hidden = output.dspark_target_hidden;
    logits = owner.target_->logits(output.hidden_states, owner.all_gather_);
    return logits;
  }

  DeepseekV4CudaGraphRunner& owner;
  std::shared_ptr<DSV4BackendMetadata> attention_metadata = std::make_shared<DSV4BackendMetadata>();
  DSV4AttnMetadata& metadata;
  at::Tensor input_ids, commit_lens, target_hidden, logits;
  ForwardBatch capture_batch;
  DecodeRequests requests;
  std::function<void(const DeepseekV4GraphState&)> replayed;
  // Attention DP: the target adapter that binds the layer transports.
  const DeepseekV4ExecutableModel* dp = nullptr;
};

std::unique_ptr<CudaGraphModel> DeepseekV4CudaGraphRunner::make_decode_model(
    const std::vector<std::int64_t>& prefixes, DecodeRequests requests,
    std::function<void(const DeepseekV4GraphState&)> replayed,
    const DeepseekV4ExecutableModel* dp_attention) {
  if (dp_attention && (!dp_attention->dp_attention() || draft_))
    throw std::invalid_argument("DeepSeek DP decode graphs require attention DP without DSpark");
  prepare_decode_inputs(prefixes, false);
  auto model = std::make_unique<DecodeModel>(*this,
      make_dsv4_attn_metadata_batch(*config_, *cache_, requests_, prefixes, 1));
  model->requests = std::move(requests);
  model->replayed = std::move(replayed);
  model->dp = dp_attention;
  return model;
}

struct DeepseekV4CudaGraphRunner::DecodeEntry {
  DecodeEntry(DeepseekV4CudaGraphRunner& owner,
              std::vector<std::int64_t> prefixes) {
    const auto rows = static_cast<std::int64_t>(owner.requests_.size());
    key = {ForwardMode::DECODE, 1, rows, 0};
    runner = std::make_unique<CudaGraphRunner>(
        std::vector<std::int64_t>{rows}, owner.pool_,
        [this, &owner, prefixes = std::move(prefixes)](
            const DecodeGraphKey& key, c10::MempoolId_t pool) {
          auto adapter = std::make_unique<DecodeModel>(owner,
              make_dsv4_attn_metadata_batch(*owner.config_, *owner.cache_,
                                           owner.requests_, prefixes, 1));
          model = adapter.get();
          return std::make_unique<CudaGraphBucket>(
              key, std::vector<int>{owner.device_index_}, pool, std::move(adapter));
        }, std::vector<int>{owner.device_index_});
  }
  std::size_t node_count() const {
    return runner->node_count(key);
  }
  // Non-owning view for request-slot rebind and post-replay draft injection.
  // The bucket owns the adapter; this entry is removed at invalidation.
  DecodeModel* model{};
  DecodeGraphKey key;
  std::unique_ptr<CudaGraphRunner> runner;
};

DeepseekV4CudaGraphRunner::DeepseekV4CudaGraphRunner(
    DeepseekV4ForCausalLM& target,
    DeepseekV4ForCausalLMDSpark* draft,
    DeepseekAotOps& ops,
    const DeepseekV4ModelConfig& config,
    DeepseekV4TokenToKvPool& cache,
    DeepseekV4RequestAllocation request,
    DeepseekV4ForCausalLM::AllReduce all_reduce,
    DeepseekV4ForCausalLM::AllGather all_gather,
    int device_index,
    std::vector<std::int64_t> request_buckets,
    bool pooled_dspark_state,
    bool device_progression,
    std::function<void()> capture_barrier, c10::MempoolId_t pool)
    : DeepseekV4CudaGraphRunner(
          target, draft, ops, config, cache,
          std::vector<DeepseekV4RequestAllocation>{std::move(request)},
          std::move(all_reduce), std::move(all_gather), device_index,
          std::move(request_buckets), pooled_dspark_state,
          device_progression, std::move(capture_barrier), pool) {}

DeepseekV4CudaGraphRunner::DeepseekV4CudaGraphRunner(
    DeepseekV4ForCausalLM& target,
    DeepseekV4ForCausalLMDSpark* draft,
    DeepseekAotOps& ops,
    const DeepseekV4ModelConfig& config,
    DeepseekV4TokenToKvPool& cache,
    std::vector<DeepseekV4RequestAllocation> requests,
    DeepseekV4ForCausalLM::AllReduce all_reduce,
    DeepseekV4ForCausalLM::AllGather all_gather,
    int device_index,
    std::vector<std::int64_t> request_buckets,
    bool pooled_dspark_state,
    bool device_progression,
    std::function<void()> capture_barrier, c10::MempoolId_t pool)
    : target_(&target), draft_(draft), ops_(&ops), config_(&config), cache_(&cache),
      requests_(std::move(requests)), all_reduce_(std::move(all_reduce)),
      all_gather_(std::move(all_gather)),
      capture_barrier_(std::move(capture_barrier)), device_index_(device_index),
      pool_(pool == c10::MempoolId_t{0, 0} ? at::cuda::graph_pool_handle() : pool),
      prefix_lens_(at::zeros(
          {static_cast<std::int64_t>(requests_.size())},
          cache.storage().swa_buffer(0).options().dtype(at::kLong))),
      host_prefix_lens_(at::empty(
          {static_cast<std::int64_t>(requests_.size())},
          at::TensorOptions().device(at::kCPU).dtype(at::kLong)
              .pinned_memory(true))),
      request_buckets_(std::move(request_buckets)),
      pooled_dspark_state_(pooled_dspark_state),
      device_progression_(device_progression) {
  attention_backend_ = make_dsv4_attention_backend(ops, config, cache);
  draft_attention_backend_ = make_dsv4_attention_backend(ops, config, cache, true);
  if (!all_reduce_ || !all_gather_ || device_index_ < 0 ||
      requests_.empty() || requests_.size() > 256 || request_buckets_.empty() ||
      std::any_of(requests_.begin(), requests_.end(),
                  [&](const auto& request) { return !cache_->active(request); })) {
    throw std::invalid_argument("invalid DeepSeek CUDA graph runner");
  }
  std::vector<std::int64_t> slots;
  slots.reserve(requests_.size() * (config.dspark_block_size + 1));
  for (const auto& request : requests_) {
    slots.insert(slots.end(), config.dspark_block_size + 1,
                 request.request.slot);
  }
  request_slots_ = at::tensor(
      slots, at::TensorOptions().device(at::kCPU).dtype(at::kLong))
      .to(cache.storage().swa_buffer(0).device());
  std::sort(request_buckets_.begin(), request_buckets_.end());
  // The capture list need not start at 1: attention DP aligns it to the
  // attention-TP size.
  if (request_buckets_.front() < 1 || request_buckets_.back() > 256 ||
      std::adjacent_find(request_buckets_.begin(), request_buckets_.end()) !=
          request_buckets_.end()) {
    throw std::invalid_argument("invalid DeepSeek CUDA graph buckets");
  }
  // The draft's graph step logits: one buffer for every bucket's draft graph,
  // allocated before the first capture.
  if (draft_) draft_->reserve_graph_step_logits(request_buckets_.back());
}

void DeepseekV4CudaGraphRunner::bind_execution(ModelRunner& target,
    DeepseekV4ExecutableModel& target_model, ModelRunner& draft,
    DeepseekV4DSparkExecutableModel& draft_model) {
  if (!draft_entries_.empty() || !target_entries_.empty() ||
      !sampled_draft_entries_.empty() || !sampled_target_entries_.empty())
    throw std::logic_error("DSpark execution must be bound before capture");
  target_runner_ = &target; draft_runner_ = &draft;
  target_executable_ = &target_model; draft_executable_ = &draft_model;
  for (auto* runner : {&target, &draft})
    if (!runner->speculative_graph_runner())
      runner->set_speculative_graph_runner(std::make_unique<SpeculativeCudaGraphRunner>(device_index_, pool_));
}
SpeculativeCudaGraphRunner& DeepseekV4CudaGraphRunner::phase_graphs(bool draft) {
  if (auto* runner = draft ? draft_runner_ : target_runner_)
    return *runner->speculative_graph_runner();
  auto& standalone = draft ? standalone_draft_graphs_ : standalone_target_graphs_;
  if (!standalone) standalone = std::make_unique<SpeculativeCudaGraphRunner>(device_index_, pool_);
  return *standalone;
}
DSparkProposal DeepseekV4CudaGraphRunner::propose(const at::Tensor& anchors,
    const DSV4AttnMetadata& metadata, const at::Tensor& logits,
    const at::Tensor& temperatures, const at::Tensor& greedy, bool unpooled, std::int64_t prefix) {
  if (draft_runner_) {
    draft_runner_->attention_backend()->forward_metadata = get_attn_backend().forward_metadata;
    return draft_executable_->propose(*draft_runner_, anchors, metadata, requests_,
        temperatures, greedy, logits, true, unpooled, prefix);
  }
  if (temperatures.defined()) return draft_model().propose_sampled_block(
      anchors, metadata, *cache_, requests_, temperatures, greedy, all_reduce_, all_gather_, logits);
  if (unpooled) return draft_model().propose_greedy_block(
      anchors, prefix, metadata, all_reduce_, all_gather_, logits);
  return draft_model().propose_greedy_block(anchors, metadata, *cache_, requests_, all_reduce_, all_gather_, logits);
}
DeepseekV4ModelOutput DeepseekV4CudaGraphRunner::verify(const at::Tensor& ids,
    const DSV4AttnMetadata& metadata) {
  if (target_runner_) {
    target_runner_->attention_backend()->forward_metadata = get_attn_backend().forward_metadata;
    return target_executable_->run(*target_runner_, ForwardMode::TARGET_VERIFY,
        ids, {}, requests_, &metadata, nullptr, 0, 1, true);
  }
  return target_->forward_target_verify(ids, metadata, all_reduce_, *cache_, requests_);
}

namespace {

// Each draft graph key is warmed eagerly right before capturing it,
// mid-startup and lazily.  The worker sets DSparkDraftNoise::offset once
// after its startup capture (set_draft_noise_offset); a warm-up must leave
// the counter as it found it, so the following replay draws the noise a
// served round would.
// (A warm-up that throws fails the capture, and with it the startup.)
class DraftNoiseWarmup final {
 public:
  explicit DraftNoiseWarmup(const DeepseekV4ForCausalLMDSpark& draft)
      : offset_(draft.draft_noise().offset), saved_(offset_.clone()) {}
  void restore() const { offset_.copy_(saved_); }

 private:
  at::Tensor offset_;
  at::Tensor saved_;
};

}  // namespace

DSV4AttnMetadata DeepseekV4CudaGraphRunner::make_metadata(
    std::int64_t prefix_length) const {
  if (requests_.size() != 1) {
    throw std::logic_error("single-request metadata on batched graph runner");
  }
  return make_dsv4_attn_metadata(
      *config_, *cache_, requests_.front(), prefix_length,
      config_->dspark_block_size + 1, config_->dspark_block_size + 1);
}

DSV4AttnMetadata DeepseekV4CudaGraphRunner::make_metadata(
    const std::vector<std::int64_t>& prefix_lengths) const {
  return make_dsv4_attn_metadata_batch(
      *config_, *cache_, requests_, prefix_lengths,
      config_->dspark_block_size + 1);
}

void DeepseekV4CudaGraphRunner::select_attention_metadata(
    const std::shared_ptr<DSV4BackendMetadata>& metadata) const {
  auto input = std::make_shared<DSV4MetadataInput>();
  input->metadata = metadata;
  ForwardBatch batch;
  batch.forward_mode = metadata->core.forward_mode;
  batch.spec_info = std::move(input);
  auto& backend = has_forward_context() ? get_attn_backend() : *attention_backend_;
  backend.init_forward_metadata_out_graph(batch);
}

void DeepseekV4CudaGraphRunner::record_attention_metadata(
    const std::shared_ptr<DSV4BackendMetadata>& metadata, bool copy_prefix) const {
  auto input = std::make_shared<DSV4MetadataInput>();
  input->metadata = metadata;
  if (copy_prefix) input->prefix_lens = prefix_lens_;
  ForwardBatch batch;
  batch.forward_mode = metadata->core.forward_mode;
  batch.spec_info = std::move(input);
  auto& backend = has_forward_context() ? get_attn_backend() : *attention_backend_;
  if (backend.forward_metadata != metadata)
    throw std::logic_error("DeepSeek graph metadata was not selected before capture");
  backend.init_forward_metadata_in_graph(batch);
}

void DeepseekV4CudaGraphRunner::init_attention_metadata(
    const std::shared_ptr<DSV4BackendMetadata>& metadata, bool copy_prefix) const {
  select_attention_metadata(metadata);
  record_attention_metadata(metadata, copy_prefix);
}

void DeepseekV4CudaGraphRunner::init_eager_attention_metadata(
    DSV4AttnMetadata& metadata, bool copy_prefix) const {
  auto owned = std::make_shared<DSV4BackendMetadata>();
  owned->core = metadata;
  init_attention_metadata(owned, copy_prefix);
  metadata = owned->core;
}

DeepseekV4CudaGraphRunner::~DeepseekV4CudaGraphRunner() { invalidate(); }

DeepseekV4ForCausalLMDSpark& DeepseekV4CudaGraphRunner::draft_model() const {
  if (!draft_) throw std::logic_error("DSpark was not enabled for this graph runner");
  return *draft_;
}

bool DeepseekV4CudaGraphRunner::graph_enabled_for(
    const DSV4AttnMetadata& metadata) const {
  return metadata.batch_size == static_cast<std::int64_t>(requests_.size()) &&
      metadata.block_size == config_->dspark_block_size + 1 &&
      metadata.graph_bucket == metadata.batch_size * metadata.block_size &&
      metadata.c4_phase >= -1 && metadata.c4_phase < 4 &&
      metadata.c128_graph_regime >= 0 &&
      metadata.c128_graph_regime < 2 &&
      std::binary_search(request_buckets_.begin(), request_buckets_.end(),
                         metadata.batch_size);
}

DSparkProposal DeepseekV4CudaGraphRunner::execute_draft(
    const at::Tensor& anchor_token, std::int64_t prefix_length,
    const DSV4AttnMetadata& metadata) {
  ForwardContextScope attention_context({*draft_attention_backend_});
  if (!graph_enabled_for(metadata)) {
    ++eager_fallback_count_;
    ++draft_state_.eager_fallback_count;
    draft_state_.last_key = -1;
    draft_state_.last_fallback_reason = "ineligible_metadata";
    init_eager_attention_metadata(const_cast<DSV4AttnMetadata&>(metadata), false);
    if (requests_.size() == 1 && !pooled_dspark_state_) {
      return propose(anchor_token, metadata, at::Tensor{}, {}, {}, true, prefix_length);
    }
    return propose(anchor_token, metadata, at::Tensor{});
  }
  const std::int64_t key = metadata.batch_size * 32 +
      metadata.c128_graph_regime * 8 + metadata.c4_phase + 1;
  draft_state_.last_key = key;
  prefix_lens_.copy_(metadata.prefix_lens);
  auto found = draft_entries_.find(key);
  if (found == draft_entries_.end() && !capture_enabled_) {
    ++eager_fallback_count_;
    ++draft_state_.eager_fallback_count;
    draft_state_.last_fallback_reason = "uncaptured_key";
    init_eager_attention_metadata(const_cast<DSV4AttnMetadata&>(metadata), false);
    if (requests_.size() == 1 && !pooled_dspark_state_) {
      return propose(anchor_token, metadata, at::Tensor{}, {}, {}, true, prefix_length);
    }
    return propose(anchor_token, metadata, at::Tensor{});
  }
  if (found == draft_entries_.end()) {
    try {
      auto entry = std::make_unique<DraftEntry>(
          *this, false, metadata);
      found = draft_entries_.emplace(key, std::move(entry)).first;
    } catch (const std::exception& error) {
      throw std::runtime_error(
          std::string("DSpark graph entry: ") + error.what());
    }
    DraftEntry* entry = found->second.get();
    const ModelCaptureMode capture_mode;
    entry->anchor.copy_(anchor_token.view({metadata.batch_size}), true);
    // Warm every graph bucket eagerly before capture so cuBLAS, DeepGEMM,
    // TileLang, FlashMLA and NCCL have created their persistent
    // handles/workspaces outside capture.
    init_attention_metadata(entry->attention_metadata);
    const at::Tensor step_logits =
        draft_model().graph_step_logits(metadata.batch_size);
    const DraftNoiseWarmup noise(draft_model());
    if (requests_.size() == 1 && !pooled_dspark_state_) {
      (void)propose(entry->anchor, entry->metadata, step_logits, {}, {}, true, prefix_length);
    } else {
      (void)propose(entry->anchor, entry->metadata, step_logits);
    }
    noise.restore();
    // Reclaim inactive eager scratch after warmup so capture has room beside
    // the fixed long-context cache.
    c10::cuda::CUDACachingAllocator::emptyCache();
    // Never capture the warm-up's FlashMLA schedule; the capture records its
    // own scheduler pass.
    get_attn_backend().forward_metadata = entry->attention_metadata;
    get_attn_backend().on_after_cuda_graph_warmup();
    try {
      ++capture_count_;
      ++draft_state_.capture_count;
      entry->graph.capture([&]() {
        record_attention_metadata(entry->attention_metadata);
        DSparkProposal proposal = requests_.size() == 1 && !pooled_dspark_state_
            ? propose(entry->anchor, entry->metadata, step_logits, {}, {}, true, prefix_length)
            : propose(entry->anchor, entry->metadata, step_logits);
        entry->corrected_logits = proposal.corrected_logits;
        entry->draft_hidden = proposal.draft_hidden;
        return proposal.draft_tokens;
      });
    } catch (const std::exception& error) {
      throw std::runtime_error(
          std::string("DSpark graph capture: ") + error.what());
    }
    select_attention_metadata(entry->attention_metadata);
    entry->graph.replay();
    ++replay_count_;
    ++draft_state_.replay_count;
  } else {
    found->second->anchor.copy_(
        anchor_token.view({metadata.batch_size}), true);
    select_attention_metadata(found->second->attention_metadata);
    found->second->graph.replay();
    ++replay_count_;
    ++draft_state_.replay_count;
  }
  return {
      .draft_tokens = found->second->graph.output(),
      .corrected_logits = found->second->corrected_logits,
      .draft_hidden = found->second->draft_hidden,
  };
}

DSparkProposal DeepseekV4CudaGraphRunner::execute_draft(
    const at::Tensor& anchor_token, std::int64_t prefix_length) {
  ForwardContextScope attention_context({*draft_attention_backend_});
  const std::int64_t regime =
      prefix_length + config_->dspark_block_size + 1 < 128
          ? 0
          : (prefix_length >= 128 ? 1 : -1);
  const std::int64_t key =
      32 + regime * 8 + prefix_length % 4 + 1;
  draft_state_.last_key = key;
  prefix_lens_.fill_(prefix_length);
  if (!draft_entries_.contains(key)) {
    DSV4AttnMetadata metadata = make_metadata(prefix_length);
    return execute_draft(anchor_token, prefix_length, metadata);
  }
  DraftEntry* entry = draft_entries_.at(key).get();
  entry->anchor.copy_(anchor_token.view({1}), true);
  select_attention_metadata(entry->attention_metadata);
  entry->graph.replay();
  ++replay_count_;
  ++draft_state_.replay_count;
  return {
      .draft_tokens = entry->graph.output(),
      .corrected_logits = entry->corrected_logits,
      .draft_hidden = entry->draft_hidden,
  };
}

DSparkProposal DeepseekV4CudaGraphRunner::execute_draft(
    const at::Tensor& anchor_tokens,
    const std::vector<std::int64_t>& prefix_lengths) {
  ForwardContextScope attention_context({*draft_attention_backend_});
  if (prefix_lengths.size() != requests_.size() || prefix_lengths.empty())
    throw std::invalid_argument("invalid batched DSpark graph prefix lengths");
  const std::int64_t phase = prefix_lengths.front() % 4;
  const bool same_phase = std::all_of(
      prefix_lengths.begin(), prefix_lengths.end(),
      [&](std::int64_t value) { return value % 4 == phase; });
  const bool short_regime = std::all_of(
      prefix_lengths.begin(), prefix_lengths.end(), [&](std::int64_t value) {
        return value + config_->dspark_block_size + 1 < 128;
      });
  const bool long_regime = std::all_of(
      prefix_lengths.begin(), prefix_lengths.end(),
      [](std::int64_t value) { return value >= 128; });
  const std::int64_t regime =
      short_regime ? 0 : (long_regime ? 1 : -1);
  const std::int64_t key =
      static_cast<std::int64_t>(requests_.size()) * 32 +
      regime * 8 + (same_phase ? phase : -1) + 1;
  draft_state_.last_key = key;
  if (draft_entries_.contains(key)) {
    std::copy(prefix_lengths.begin(), prefix_lengths.end(),
              host_prefix_lens_.data_ptr<std::int64_t>());
    prefix_lens_.copy_(host_prefix_lens_, true);
    DraftEntry* entry = draft_entries_.at(key).get();
    entry->anchor.copy_(anchor_tokens.view({entry->metadata.batch_size}), true);
    select_attention_metadata(entry->attention_metadata);
    entry->graph.replay();
    ++replay_count_;
    ++draft_state_.replay_count;
    return {
        .draft_tokens = entry->graph.output(),
        .corrected_logits = entry->corrected_logits,
        .draft_hidden = entry->draft_hidden,
    };
  }
  DSV4AttnMetadata metadata = make_metadata(prefix_lengths);
  return execute_draft(
      anchor_tokens, prefix_lengths.empty() ? 0 : prefix_lengths.front(),
      metadata);
}

DSparkProposal DeepseekV4CudaGraphRunner::execute_draft_device(
    const at::Tensor& anchor_tokens,
    const std::vector<std::int64_t>& initial_prefix_lengths) {
  ForwardContextScope attention_context({*draft_attention_backend_});
  if (!device_progression_ ||
      initial_prefix_lengths.size() != requests_.size())
    throw std::invalid_argument("invalid device-resident DSpark draft state");
  if (!device_progression_initialized_) {
    std::copy(initial_prefix_lengths.begin(), initial_prefix_lengths.end(),
              host_prefix_lens_.data_ptr<std::int64_t>());
    prefix_lens_.copy_(host_prefix_lens_, true);
    device_progression_initialized_ = true;
  }
  const bool short_regime = std::all_of(
      initial_prefix_lengths.begin(), initial_prefix_lengths.end(),
      [&](std::int64_t value) {
        return value + config_->dspark_block_size + 1 < 128;
      });
  const bool long_regime = std::all_of(
      initial_prefix_lengths.begin(), initial_prefix_lengths.end(),
      [](std::int64_t value) { return value >= 128; });
  const std::int64_t regime =
      short_regime ? 0 : (long_regime ? 1 : -1);
  const std::int64_t key =
      static_cast<std::int64_t>(requests_.size()) * 32 + regime * 8;
  draft_state_.last_key = key;
  if (!draft_entries_.contains(key)) {
    DSV4AttnMetadata metadata = make_metadata(initial_prefix_lengths);
    metadata.c4_phase = -1;
    return execute_draft(anchor_tokens, initial_prefix_lengths.front(),
                         metadata);
  }
  DraftEntry* entry = draft_entries_.at(key).get();
  entry->anchor.copy_(anchor_tokens.view({entry->metadata.batch_size}), true);
  select_attention_metadata(entry->attention_metadata);
  entry->graph.replay();
  ++replay_count_;
  ++draft_state_.replay_count;
  return {
      .draft_tokens = entry->graph.output(),
      .corrected_logits = entry->corrected_logits,
      .draft_hidden = entry->draft_hidden,
  };
}

DSparkProposal DeepseekV4CudaGraphRunner::execute_sampled_draft(
    const at::Tensor& anchor_tokens, const at::Tensor& temperatures,
    const at::Tensor& greedy_mask, const DSV4AttnMetadata& metadata) {
  ForwardContextScope attention_context({*draft_attention_backend_});
  if (anchor_tokens.numel() != metadata.batch_size ||
      temperatures.numel() != metadata.batch_size ||
      greedy_mask.numel() != metadata.batch_size) {
    throw std::invalid_argument("invalid sampled DSpark graph inputs");
  }
  if (!graph_enabled_for(metadata) || metadata.c128_graph_regime < 0) {
    ++eager_fallback_count_;
    ++draft_state_.eager_fallback_count;
    draft_state_.last_key = -1;
    draft_state_.last_fallback_reason = "ineligible_sampled_metadata";
    return propose(anchor_tokens, metadata, {}, temperatures, greedy_mask);
  }
  const std::int64_t key = metadata.batch_size * 32 +
      metadata.c128_graph_regime * 8 + metadata.c4_phase + 1;
  draft_state_.last_key = key;
  prefix_lens_.copy_(metadata.prefix_lens);
  auto found = sampled_draft_entries_.find(key);
  if (found == sampled_draft_entries_.end() && !capture_enabled_) {
    ++eager_fallback_count_;
    ++draft_state_.eager_fallback_count;
    draft_state_.last_fallback_reason = "uncaptured_sampled_key";
    return propose(anchor_tokens, metadata, {}, temperatures, greedy_mask);
  }
  if (found == sampled_draft_entries_.end()) {
    auto entry = std::make_unique<DraftEntry>(*this, true, metadata);
    DraftEntry* raw = entry.get();
    const ModelCaptureMode capture_mode;
    raw->anchor.copy_(anchor_tokens.view({metadata.batch_size}), true);
    raw->temperatures.copy_(temperatures.view({metadata.batch_size}), true);
    raw->greedy_mask.copy_(greedy_mask.view({metadata.batch_size}), true);
    init_attention_metadata(raw->attention_metadata);
    const at::Tensor step_logits =
        draft_model().graph_step_logits(metadata.batch_size);
    const DraftNoiseWarmup noise(draft_model());
    (void)propose(raw->anchor, raw->metadata, step_logits, raw->temperatures, raw->greedy_mask);
    noise.restore();
    c10::cuda::CUDACachingAllocator::emptyCache();
    // Never capture the warm-up's FlashMLA schedule; the capture records its
    // own scheduler pass.
    get_attn_backend().forward_metadata = raw->attention_metadata;
    get_attn_backend().on_after_cuda_graph_warmup();
    ++capture_count_;
    ++draft_state_.capture_count;
    raw->graph.capture([&]() {
      record_attention_metadata(raw->attention_metadata);
      DSparkProposal proposal = propose(raw->anchor, raw->metadata, step_logits, raw->temperatures, raw->greedy_mask);
      raw->corrected_logits = proposal.corrected_logits;
      raw->draft_hidden = proposal.draft_hidden;
      return proposal.draft_tokens;
    });
    select_attention_metadata(raw->attention_metadata);
    raw->graph.replay();
    ++replay_count_;
    ++draft_state_.replay_count;
    found = sampled_draft_entries_.emplace(key, std::move(entry)).first;
  } else {
    DraftEntry* entry = found->second.get();
    entry->anchor.copy_(anchor_tokens.view({metadata.batch_size}), true);
    entry->temperatures.copy_(temperatures.view({metadata.batch_size}), true);
    entry->greedy_mask.copy_(greedy_mask.view({metadata.batch_size}), true);
    select_attention_metadata(entry->attention_metadata);
    entry->graph.replay();
    ++replay_count_;
    ++draft_state_.replay_count;
  }
  return {
      .draft_tokens = found->second->graph.output(),
      .corrected_logits = found->second->corrected_logits,
      .draft_hidden = found->second->draft_hidden,
  };
}

DeepseekV4TargetGraphOutput
DeepseekV4CudaGraphRunner::execute_target_verify(
    const at::Tensor& verify_ids, const DSV4AttnMetadata& metadata) {
  ForwardContextScope attention_context({*attention_backend_});
  // Device-resident greedy verify misses the captured graph and forwards
  // eagerly with metadata that only has shapes. The compressor plans are
  // filled by refresh; without them the verify forward aborts the worker.
  const auto refresh_eager = [&] {
    init_eager_attention_metadata(const_cast<DSV4AttnMetadata&>(metadata), false);
  };
  if (!graph_enabled_for(metadata)) {
    ++eager_fallback_count_;
    ++target_state_.eager_fallback_count;
    target_state_.last_key = -1;
    target_state_.last_fallback_reason = "ineligible_metadata";
    refresh_eager();
    DeepseekV4ModelOutput output = verify(verify_ids, metadata);
    at::Tensor logits = target_->logits(output.hidden_states, all_gather_);
    DeepseekDsparkVerifyAotOutput verify = ops_->dspark_verify_greedy(
        verify_ids.view({metadata.batch_size, metadata.block_size}),
        logits, metadata.prefix_lens);
    if (requests_.size() == 1 && !pooled_dspark_state_) {
      draft_model().inject_target_hidden_graph(
          output.dspark_target_hidden, metadata.positions_causal,
          verify.commit_lens);
    } else {
      draft_model().inject_target_hidden_graph(
          output.dspark_target_hidden, metadata, verify.commit_lens,
          *cache_, requests_);
    }
    return {
        .logits = logits,
        .dspark_target_hidden = output.dspark_target_hidden,
        .verify = std::move(verify),
        .target_hidden_injected = true,
    };
  }
  const std::int64_t key = metadata.batch_size * 32 +
      metadata.c128_graph_regime * 8 + metadata.c4_phase + 1;
  target_state_.last_key = key;
  prefix_lens_.copy_(metadata.prefix_lens);
  auto found = target_entries_.find(key);
  if (found == target_entries_.end() && !capture_enabled_) {
    ++eager_fallback_count_;
    ++target_state_.eager_fallback_count;
    target_state_.last_fallback_reason = "uncaptured_key";
    refresh_eager();
    DeepseekV4ModelOutput output = verify(verify_ids, metadata);
    at::Tensor logits = target_->logits(output.hidden_states, all_gather_);
    DeepseekDsparkVerifyAotOutput verify = ops_->dspark_verify_greedy(
        verify_ids.view({metadata.batch_size, metadata.block_size}),
        logits, metadata.prefix_lens);
    if (requests_.size() == 1 && !pooled_dspark_state_) {
      draft_model().inject_target_hidden_graph(
          output.dspark_target_hidden, metadata.positions_causal,
          verify.commit_lens);
    } else {
      draft_model().inject_target_hidden_graph(
          output.dspark_target_hidden, metadata, verify.commit_lens,
          *cache_, requests_);
    }
    return {
        .logits = logits,
        .dspark_target_hidden = output.dspark_target_hidden,
        .verify = std::move(verify),
        .target_hidden_injected = true,
    };
  }
  if (found == target_entries_.end()) {
    auto entry = std::make_unique<TargetEntry>(
        *this, false, metadata);
    entry->input_ids.copy_(verify_ids, true);
    TargetEntry* raw = entry.get();
    const ModelCaptureMode capture_mode;
    // Load the epilogue cubins and initialize every target
    // operator before capture. Module loading is intentionally forbidden in
    // the serving graph.
    {
      init_attention_metadata(raw->attention_metadata);
      DeepseekV4ModelOutput warm = verify(raw->input_ids, raw->metadata);
      at::Tensor warm_logits = target_->logits(warm.hidden_states, all_gather_);
      DeepseekDsparkVerifyAotOutput warm_verify = ops_->dspark_verify_greedy(
          raw->input_ids.view(
              {raw->metadata.batch_size, raw->metadata.block_size}),
          warm_logits, raw->metadata.prefix_lens);
      if (requests_.size() == 1 && !pooled_dspark_state_) {
        draft_model().inject_target_hidden_graph(
            warm.dspark_target_hidden, raw->metadata.positions_causal,
            warm_verify.commit_lens);
      } else {
        draft_model().inject_target_hidden_graph(
            warm.dspark_target_hidden, raw->metadata,
            warm_verify.commit_lens, *cache_, requests_);
      }
    }
    c10::cuda::CUDACachingAllocator::emptyCache();
    // Never capture the warm-up's FlashMLA schedule; the capture records its
    // own scheduler pass.
    get_attn_backend().forward_metadata = raw->attention_metadata;
    get_attn_backend().on_after_cuda_graph_warmup();
    ++capture_count_;
    ++target_state_.capture_count;
    raw->graph.capture([&]() {
      record_attention_metadata(raw->attention_metadata);
      DeepseekV4ModelOutput output = verify(raw->input_ids, raw->metadata);
      raw->target_hidden = output.dspark_target_hidden;
      raw->logits = target_->logits(output.hidden_states, all_gather_);
      raw->verify = ops_->dspark_verify_greedy(
          raw->input_ids.view(
              {raw->metadata.batch_size, raw->metadata.block_size}),
          raw->logits, raw->metadata.prefix_lens);
      if (requests_.size() == 1 && !pooled_dspark_state_) {
        draft_model().inject_target_hidden_graph(
            raw->target_hidden, raw->metadata.positions_causal,
            raw->verify.commit_lens);
      } else {
        draft_model().inject_target_hidden_graph(
            raw->target_hidden, raw->metadata, raw->verify.commit_lens,
            *cache_, requests_);
      }
      // The verifier publishes the next sequence lengths on device.
      // The next draft graph consumes this stable buffer directly.
      if (device_progression_)
        prefix_lens_.copy_(raw->verify.new_seq_lens);
      return raw->verify.out_tokens;
    });
    select_attention_metadata(raw->attention_metadata);
    raw->graph.replay();
    ++replay_count_;
    ++target_state_.replay_count;
    found = target_entries_.emplace(key, std::move(entry)).first;
  } else {
    found->second->input_ids.copy_(verify_ids, true);
    select_attention_metadata(found->second->attention_metadata);
    found->second->graph.replay();
    ++replay_count_;
    ++target_state_.replay_count;
  }
  return {
      .logits = found->second->logits,
      .dspark_target_hidden = found->second->target_hidden,
      .verify = found->second->verify,
      .target_hidden_injected = true,
  };
}

DeepseekV4TargetGraphOutput
DeepseekV4CudaGraphRunner::execute_target_verify(
    const at::Tensor& verify_ids, std::int64_t prefix_length) {
  ForwardContextScope attention_context({*attention_backend_});
  const std::int64_t regime =
      prefix_length + config_->dspark_block_size + 1 < 128
          ? 0
          : (prefix_length >= 128 ? 1 : -1);
  const std::int64_t key =
      32 + regime * 8 + prefix_length % 4 + 1;
  target_state_.last_key = key;
  prefix_lens_.fill_(prefix_length);
  if (!target_entries_.contains(key)) {
    DSV4AttnMetadata metadata = make_metadata(prefix_length);
    return execute_target_verify(verify_ids, metadata);
  }
  TargetEntry* entry = target_entries_.at(key).get();
  entry->input_ids.copy_(verify_ids, true);
  select_attention_metadata(entry->attention_metadata);
  entry->graph.replay();
  ++replay_count_;
  ++target_state_.replay_count;
  return {
      .logits = entry->logits,
      .dspark_target_hidden = entry->target_hidden,
      .verify = entry->verify,
      .target_hidden_injected = true,
  };
}

DeepseekV4TargetGraphOutput
DeepseekV4CudaGraphRunner::execute_target_verify(
    const at::Tensor& verify_ids,
    const std::vector<std::int64_t>& prefix_lengths) {
  ForwardContextScope attention_context({*attention_backend_});
  if (prefix_lengths.size() != requests_.size() || prefix_lengths.empty())
    throw std::invalid_argument("invalid batched target graph prefix lengths");
  const std::int64_t phase = prefix_lengths.front() % 4;
  const bool same_phase = std::all_of(
      prefix_lengths.begin(), prefix_lengths.end(),
      [&](std::int64_t value) { return value % 4 == phase; });
  const bool short_regime = std::all_of(
      prefix_lengths.begin(), prefix_lengths.end(), [&](std::int64_t value) {
        return value + config_->dspark_block_size + 1 < 128;
      });
  const bool long_regime = std::all_of(
      prefix_lengths.begin(), prefix_lengths.end(),
      [](std::int64_t value) { return value >= 128; });
  const std::int64_t regime =
      short_regime ? 0 : (long_regime ? 1 : -1);
  const std::int64_t key =
      static_cast<std::int64_t>(requests_.size()) * 32 +
      regime * 8 + (same_phase ? phase : -1) + 1;
  target_state_.last_key = key;
  if (target_entries_.contains(key)) {
    std::copy(prefix_lengths.begin(), prefix_lengths.end(),
              host_prefix_lens_.data_ptr<std::int64_t>());
    prefix_lens_.copy_(host_prefix_lens_, true);
    TargetEntry* entry = target_entries_.at(key).get();
    entry->input_ids.copy_(verify_ids, true);
    select_attention_metadata(entry->attention_metadata);
    entry->graph.replay();
    ++replay_count_;
    ++target_state_.replay_count;
    return {
        .logits = entry->logits,
        .dspark_target_hidden = entry->target_hidden,
        .verify = entry->verify,
        .target_hidden_injected = true,
    };
  }
  DSV4AttnMetadata metadata = make_metadata(prefix_lengths);
  return execute_target_verify(verify_ids, metadata);
}

DeepseekV4TargetGraphOutput
DeepseekV4CudaGraphRunner::execute_target_verify_device(
    const at::Tensor& verify_ids,
    const std::vector<std::int64_t>& initial_prefix_lengths) {
  ForwardContextScope attention_context({*attention_backend_});
  if (!device_progression_ ||
      initial_prefix_lengths.size() != requests_.size())
    throw std::invalid_argument("invalid device-resident DSpark verify state");
  const bool short_regime = std::all_of(
      initial_prefix_lengths.begin(), initial_prefix_lengths.end(),
      [&](std::int64_t value) {
        return value + config_->dspark_block_size + 1 < 128;
      });
  const bool long_regime = std::all_of(
      initial_prefix_lengths.begin(), initial_prefix_lengths.end(),
      [](std::int64_t value) { return value >= 128; });
  const std::int64_t regime =
      short_regime ? 0 : (long_regime ? 1 : -1);
  const std::int64_t key =
      static_cast<std::int64_t>(requests_.size()) * 32 + regime * 8;
  target_state_.last_key = key;
  if (!target_entries_.contains(key)) {
    DSV4AttnMetadata metadata = make_metadata(initial_prefix_lengths);
    metadata.c4_phase = -1;
    return execute_target_verify(verify_ids, metadata);
  }
  TargetEntry* entry = target_entries_.at(key).get();
  entry->input_ids.copy_(verify_ids, true);
  select_attention_metadata(entry->attention_metadata);
  entry->graph.replay();
  ++replay_count_;
  ++target_state_.replay_count;
  return {
      .logits = entry->logits,
      .dspark_target_hidden = entry->target_hidden,
      .verify = entry->verify,
      .target_hidden_injected = true,
  };
}

DeepseekV4TargetGraphOutput
DeepseekV4CudaGraphRunner::execute_sampled_target_verify(
    const at::Tensor& verify_ids, const DSV4AttnMetadata& metadata) {
  ForwardContextScope attention_context({*attention_backend_});
  // Sampled eager fallbacks arrive with compressor plans already prepared.
  auto supplied = std::make_shared<DSV4BackendMetadata>();
  supplied->core = metadata;
  select_attention_metadata(supplied);
  if (verify_ids.numel() != metadata.graph_bucket)
    throw std::invalid_argument("invalid sampled target graph input count");
  if (!graph_enabled_for(metadata) || metadata.c128_graph_regime < 0) {
    ++eager_fallback_count_;
    ++target_state_.eager_fallback_count;
    target_state_.last_key = -1;
    target_state_.last_fallback_reason = "ineligible_sampled_metadata";
    DeepseekV4ModelOutput output = verify(verify_ids, metadata);
    return {
        .logits = target_->logits(output.hidden_states, all_gather_),
        .dspark_target_hidden = output.dspark_target_hidden,
        .verify = {},
    };
  }
  const std::int64_t key = metadata.batch_size * 32 +
      metadata.c128_graph_regime * 8 + metadata.c4_phase + 1;
  target_state_.last_key = key;
  prefix_lens_.copy_(metadata.prefix_lens);
  auto found = sampled_target_entries_.find(key);
  if (found == sampled_target_entries_.end() && !capture_enabled_) {
    ++eager_fallback_count_;
    ++target_state_.eager_fallback_count;
    target_state_.last_fallback_reason = "uncaptured_sampled_key";
    DeepseekV4ModelOutput output = verify(verify_ids, metadata);
    return {
        .logits = target_->logits(output.hidden_states, all_gather_),
        .dspark_target_hidden = output.dspark_target_hidden,
        .verify = {},
    };
  }
  if (found == sampled_target_entries_.end()) {
    auto entry = std::make_unique<TargetEntry>(*this, true, metadata);
    TargetEntry* raw = entry.get();
    const ModelCaptureMode capture_mode;
    raw->input_ids.copy_(verify_ids, true);
    init_attention_metadata(raw->attention_metadata);
    DeepseekV4ModelOutput warm = verify(raw->input_ids, raw->metadata);
    (void)target_->logits(warm.hidden_states, all_gather_);
    c10::cuda::CUDACachingAllocator::emptyCache();
    // Never capture the warm-up's FlashMLA schedule; the capture records its
    // own scheduler pass.
    get_attn_backend().forward_metadata = raw->attention_metadata;
    get_attn_backend().on_after_cuda_graph_warmup();
    ++capture_count_;
    ++target_state_.capture_count;
    raw->graph.capture([&]() {
      record_attention_metadata(raw->attention_metadata);
      DeepseekV4ModelOutput output = verify(raw->input_ids, raw->metadata);
      raw->target_hidden = output.dspark_target_hidden;
      raw->logits = target_->logits(output.hidden_states, all_gather_);
      return raw->logits;
    });
    select_attention_metadata(raw->attention_metadata);
    raw->graph.replay();
    ++replay_count_;
    ++target_state_.replay_count;
    found = sampled_target_entries_.emplace(key, std::move(entry)).first;
  } else {
    found->second->input_ids.copy_(verify_ids, true);
    select_attention_metadata(found->second->attention_metadata);
    found->second->graph.replay();
    ++replay_count_;
    ++target_state_.replay_count;
  }
  return {
      .logits = found->second->logits,
      .dspark_target_hidden = found->second->target_hidden,
      .verify = {},
  };
}

void DeepseekV4CudaGraphRunner::prepare_decode_inputs(
    const std::vector<std::int64_t>& prefix_lengths, bool device_prefix_progression) {
  if (device_prefix_progression) {
    if (!device_progression_)
      throw std::invalid_argument(
          "target decode device progression is disabled");
    if (!device_progression_initialized_) {
      std::copy(prefix_lengths.begin(), prefix_lengths.end(),
                host_prefix_lens_.data_ptr<std::int64_t>());
      prefix_lens_.copy_(host_prefix_lens_, true);
      device_progression_initialized_ = true;
    } else {
      prefix_lens_.add_(1);
    }
  } else if (prefix_lengths.size() <= kDeviceScalarWriteLimit) {
    // A few rows: write the lengths with device fills (the values ride in
    // the launches) instead of a host-to-device copy, which costs several
    // times a small kernel between two decode graphs.
    for (std::size_t row = 0; row < prefix_lengths.size(); ++row)
      prefix_lens_.select(0, static_cast<std::int64_t>(row)).fill_(prefix_lengths[row]);
  } else {
    std::copy(prefix_lengths.begin(), prefix_lengths.end(),
              host_prefix_lens_.data_ptr<std::int64_t>());
    prefix_lens_.copy_(host_prefix_lens_, true);
  }
  for (std::size_t row = 0; row < requests_.size(); ++row) {
    const std::int64_t prefix = prefix_lengths[row];
    if (cache_->sequence_length(requests_[row]) != prefix) continue;
    if (cache_->reserved_length(requests_[row]) < prefix + 1 &&
        !cache_->reserve(requests_[row], prefix + 1, false)) {
      throw std::runtime_error("DeepSeek decode graph cache is exhausted");
    }
    cache_->commit(requests_[row], prefix + 1);
  }
}

at::Tensor DeepseekV4CudaGraphRunner::execute_decode(
    const at::Tensor& token_ids,
    const std::vector<std::int64_t>& prefix_lengths,
    bool device_prefix_progression,
    bool return_greedy_tokens) {
  ForwardContextScope attention_context({*attention_backend_});
  if (prefix_lengths.size() != requests_.size() || prefix_lengths.empty() ||
      token_ids.numel() != static_cast<std::int64_t>(requests_.size())) {
    throw std::invalid_argument("invalid target decode graph inputs");
  }
  // DecodePlan reads live GPU sequence/slot data. Phase
  // and C128 boundary changes do not select a different graph.
  const std::int64_t key = static_cast<std::int64_t>(requests_.size());
  decode_state_.last_key = key;
  prepare_decode_inputs(prefix_lengths, device_prefix_progression);
  auto found = decode_entries_.find(key);
  if (found == decode_entries_.end() && !capture_enabled_) {
    ++eager_fallback_count_;
    ++decode_state_.eager_fallback_count;
    decode_state_.last_fallback_reason = "uncaptured_key";
    DSV4AttnMetadata metadata = make_dsv4_attn_metadata_batch(
        *config_, *cache_, requests_, prefix_lengths, 1);
    metadata.forward_mode = ForwardMode::DECODE;
    init_eager_attention_metadata(metadata);
    DeepseekV4ModelOutput output = target_->forward_target_verify(
        token_ids.view({metadata.batch_size}), metadata, all_reduce_,
        *cache_, requests_);
    at::Tensor logits = target_->logits(output.hidden_states, all_gather_);
    at::Tensor commit_lens = at::ones(
        {metadata.batch_size},
        metadata.positions_causal.options().dtype(at::kInt));
    if (draft_) draft_model().inject_target_hidden_graph(
        output.dspark_target_hidden, metadata, commit_lens, *cache_,
        requests_);
    return return_greedy_tokens ? logits.argmax(-1) : logits;
  }
  ForwardBatch batch;
  batch.forward_mode = ForwardMode::DECODE;
  batch.batch_size = static_cast<std::int64_t>(requests_.size());
  batch.input_ids = token_ids;
  if (found == decode_entries_.end()) {
    auto entry = std::make_unique<DecodeEntry>(*this, prefix_lengths);
    (void)entry->runner->execute_unplanned(batch);
    found = decode_entries_.emplace(key, std::move(entry)).first;
    ++capture_count_;
    ++decode_state_.capture_count;
  } else {
    (void)found->second->runner->execute_unplanned(batch);
  }
  ++replay_count_;
  ++decode_state_.replay_count;
  const auto& model = *found->second->model;
  // Draft injection stays outside the graph. Capturing the one-token store
  // with the verify kernels deadlocks the NCCL streams.
  if (draft_) draft_model().inject_target_hidden_graph(
      model.target_hidden, model.metadata, model.commit_lens, *cache_, requests_);
  // Ordinary serving samples these logits through ModelRunner's Sampler.
  // Only legacy greedy callers request an argmax here; recording one in the
  // model graph makes every normal serving step sample the vocabulary twice.
  return return_greedy_tokens ? model.logits.argmax(-1) : model.logits;
}

DeepseekV4GraphState DeepseekV4CudaGraphRunner::state() const {
  const auto nodes = [](const auto& entries) {
    std::int64_t result = 0;
    for (const auto& [_, entry] : entries)
      result += static_cast<std::int64_t>(entry->graph.node_count());
    return result;
  };
  std::int64_t decode_nodes = 0;
  for (const auto& [_, entry] : decode_entries_)
    decode_nodes += static_cast<std::int64_t>(entry->node_count());
  return {
      .request_buckets = request_buckets_,
      .captured_draft_graphs =
          static_cast<std::int64_t>(
              draft_entries_.size() + sampled_draft_entries_.size()),
      .captured_target_graphs =
          static_cast<std::int64_t>(
              target_entries_.size() + sampled_target_entries_.size() +
              decode_entries_.size()),
      .replay_count = replay_count_,
      .eager_fallback_count = eager_fallback_count_,
      .capture_count = capture_count_,
      .node_count =
          nodes(draft_entries_) + nodes(target_entries_) +
          nodes(sampled_draft_entries_) + nodes(sampled_target_entries_) +
          decode_nodes,
      .draft = draft_state_,
      .target_verify = target_state_,
      .decode = decode_state_,
  };
}

void DeepseekV4CudaGraphRunner::rebind_request(
    DeepseekV4RequestAllocation request) {
  rebind_requests({std::move(request)});
}

void DeepseekV4CudaGraphRunner::rebind_requests(
    std::vector<DeepseekV4RequestAllocation> requests) {
  if (requests.size() != requests_.size() ||
      std::any_of(requests.begin(), requests.end(),
                  [&](const auto& request) { return !cache_->active(request); }))
    throw std::invalid_argument("invalid DeepSeek CUDA graph rebind");
  bool slots_changed = false;
  for (std::size_t index = 0; index < requests.size(); ++index) {
    slots_changed |= requests[index].request.slot != requests_[index].request.slot;
    if (requests[index].request.generation !=
        requests_[index].request.generation)
      device_progression_initialized_ = false;
  }
  requests_ = std::move(requests);
  if (!slots_changed) return;
  std::vector<std::int64_t> slots;
  slots.reserve(requests_.size() * (config_->dspark_block_size + 1));
  for (const auto& request : requests_)
    slots.insert(slots.end(), config_->dspark_block_size + 1,
                 request.request.slot);
  request_slots_.copy_(at::tensor(
      slots, at::TensorOptions().device(at::kCPU).dtype(at::kLong)), true);
  const auto update = [&](auto& entries) {
    for (auto& [_, entry] : entries)
      entry->metadata.request_slots.copy_(request_slots_, true);
  };
  update(draft_entries_);
  update(target_entries_);
  update(sampled_draft_entries_);
  update(sampled_target_entries_);
  std::vector<std::int64_t> decode_slots;
  decode_slots.reserve(requests_.size());
  for (const auto& request : requests_)
    decode_slots.push_back(request.request.slot);
  const at::Tensor decode_slot_tensor = at::tensor(
      decode_slots, at::TensorOptions().device(at::kCPU).dtype(at::kLong))
      .to(request_slots_.device());
  for (auto& [_, entry] : decode_entries_)
    entry->model->metadata.request_slots.copy_(decode_slot_tensor, true);
}

void DeepseekV4CudaGraphRunner::synchronize() const {
  for (const auto& [_, entry] : draft_entries_)
    entry->graph.synchronize();
  for (const auto& [_, entry] : target_entries_)
    entry->graph.synchronize();
  for (const auto& [_, entry] : sampled_draft_entries_)
    entry->graph.synchronize();
  for (const auto& [_, entry] : sampled_target_entries_)
    entry->graph.synchronize();
  for (const auto& [_, entry] : decode_entries_)
    entry->runner->synchronize();
}

void DeepseekV4CudaGraphRunner::invalidate() {
  synchronize();
  standalone_target_graphs_.reset();
  standalone_draft_graphs_.reset();
  target_entries_.clear();
  draft_entries_.clear();
  sampled_target_entries_.clear();
  sampled_draft_entries_.clear();
  decode_entries_.clear();
  replay_count_ = 0;
  eager_fallback_count_ = 0;
  capture_count_ = 0;
  draft_state_ = {};
  target_state_ = {};
  decode_state_ = {};
}

}  // namespace qvac_grid
