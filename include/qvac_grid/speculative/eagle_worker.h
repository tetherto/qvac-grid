#pragma once

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAEvent.h>

#include <array>
#include <map>
#include <tuple>
#include <memory>
#include <functional>
#include <optional>
#include <span>
#include <vector>

#include "qvac_grid/managers/async_d2h_copy_worker.h"
#include "qvac_grid/managers/tp_worker.h"
#include "qvac_grid/model_executor/speculative_cuda_graph_runner.h"
#include "qvac_grid/model_executor/model_runner.h"
#include "qvac_grid/managers/draft_tp_worker.h"
#include "qvac_grid/layers/vocab_parallel_embedding.h"
#include "qvac_grid/speculative/adaptive_spec_params.h"
#include "qvac_grid/speculative/eagle_sample.h"

#include <filesystem>

namespace qvac_grid {

class SpeculativeAotOps;
class Sampler;
class PackageKernels;
class EagleWorkerBackend;
class EagleWorker;

// --speculative-adaptive: the backend has built the initial runtime state;
// verify_width is then the widest candidate's (max steps + 1).
struct EagleAdaptiveConfig {
  std::filesystem::path config;
  std::int64_t initial_steps = 0;
  std::optional<std::vector<std::int64_t>> cuda_graph_bs;
  // "acceptance" or "cost"; a cost table recorded for this GPU, otherwise one
  // measured from the captured graphs at startup.
  std::string policy = "acceptance";
  std::optional<SpeculativeCostTable> costs;
};
struct EagleStepConfig {
  EagleWorkerBackend* backend;
  SpeculativeAotOps* ops;
  at::Device device;
  std::vector<int> devices;
  std::int64_t state_slots, verify_width;
  Sampler* sampler;
  const PackageKernels* kernels;
  std::optional<EagleAdaptiveConfig> adaptive = std::nullopt;
};
struct EagleSeed {
  std::int64_t slot, length;
  at::Tensor tail;
  SpeculativeDraftOutput output;
  SpeculativeStepState state;
};
struct SamplingBatchInfo;

struct EagleVerifyInput {
  at::Tensor candidates, retrieve_index, retrieve_next_token, retrieve_next_sibling;
  std::vector<std::int64_t> seq_lens;
  std::int64_t num_steps = 0;
  at::Tensor positions;
};
struct EagleAcceptance {
  at::Tensor predict, accept_index, accept_lens;
};

// Model-specific draft execution and cache commits. Sampling and step order
// belong to the shared worker.
class EagleDraftWorker {
 public:
  virtual ~EagleDraftWorker() = default;
  virtual void attach(EagleWorker&) {}
  virtual std::optional<EagleStepConfig> step_config() { return std::nullopt; }
  virtual void begin_sequence(std::int64_t, std::int64_t) {}
  virtual void assign_locations(std::int64_t, std::int64_t, std::span<const std::int32_t>) {}
  virtual void prepare_step(std::span<const std::int64_t>) {}
  virtual std::vector<EagleSeed> extend_prefill(std::span<const SpeculativePrefillRequest>) {
    throw std::logic_error("draft worker does not support stepped prefill");
  }
  SpeculativeCudaGraphRunner& graphs(int device) {
    if (!draft_worker_) throw std::logic_error("draft worker has no ModelRunner");
    if (!draft_worker_->runner().speculative_graph_runner())
      draft_worker_->runner().set_speculative_graph_runner(std::make_unique<SpeculativeCudaGraphRunner>(device));
    return *draft_worker_->runner().speculative_graph_runner();
  }
  // Draft-side ModelRunner.init_cuda_graphs: the verify/draft graph runners,
  // after the target's graphs.
  virtual void init_cuda_graphs() {}
  virtual void clear_cache_pool() { if (draft_worker_) draft_worker_->runner().reset_state(); }
  virtual void release_graphs() { if (draft_worker_) draft_worker_->runner().release_cuda_graphs(); }
 protected:
  void set_draft_worker(std::unique_ptr<DraftTpModelWorker> runner) {
    if(!runner || draft_worker_) throw std::logic_error("draft ModelRunner already installed or null");
    draft_worker_=std::move(runner);
  }
  ModelRunner& draft_runner() const {
    if (!draft_worker_) throw std::logic_error("draft worker has no TpModelWorker");
    return draft_worker_->runner();
  }
 public:
  virtual void end_sequence(std::int64_t) = 0;
  virtual const PackageKernels& kernels() const = 0;
  virtual Sampler& sampler() = 0;
 private:
  std::unique_ptr<DraftTpModelWorker> draft_worker_;
};

struct EagleForwardOutput {
  at::Tensor logits;
  at::Tensor hidden_states;
  SpeculativeStepState step_state;
};

// The model/runner boundary of EagleWorker. Position encoding, attention
// metadata and auxiliary cache state stay behind this adapter. Shared runners
// own model-independent graph capture and replay.
// The worker owns the proposal chain, acceptance and overlapped step lifecycle.
class EagleWorkerBackend {
public:
  virtual ~EagleWorkerBackend() = default;
  virtual std::int64_t eagle_max_batch() const = 0;
  virtual bool eagle_sequence_ready(std::int64_t slot) const = 0;
  virtual std::int64_t eagle_recurrent_slot(std::int64_t slot) const = 0;
  virtual bool eagle_reserve(std::int64_t slot, std::int64_t length) = 0;
  // `host_bases` holds each row's committed length when
  // eagle_needs_host_bases() is true, and is empty otherwise.
  virtual at::Tensor
  eagle_draft(const at::Tensor &seeds, const at::Tensor &bases,
              const at::Tensor &hidden, const at::Tensor &slots,
              const SpeculativeStepState &state, std::size_t drafts,
              std::span<const std::int64_t> host_bases) = 0;
  // True for a backend that builds the step's attention metadata from host
  // KV lengths (an attention backend with needs_cpu_seq_lens). The worker
  // then reads the committed lengths from the in-flight step's acceptance
  // readback, so the backend never waits for that step's draft extend.
  virtual bool eagle_needs_host_bases() const { return false; }
  // Tree topology is optional; a missing value denotes the linear chain.
  virtual std::optional<EagleVerifyInput> eagle_verify_input() const { return std::nullopt; }
  virtual at::Tensor eagle_positions(const at::Tensor &positions) const = 0;
  virtual EagleForwardOutput
  eagle_verify(const at::Tensor &candidates, const at::Tensor &positions,
               const at::Tensor &slots, const at::Tensor &recurrent_slots) = 0;
  virtual void eagle_commit_device(const SpeculativeStep &step,
                                   const at::Tensor &recurrent_index,
                                   const at::Tensor &recurrent_long,
                                   const at::Tensor &candidates,
                                   const at::Tensor &accepted_steps,
                                   const at::Tensor &accept_lens,
                                   const at::Tensor &bases,
                                   const at::Tensor &accept_index) = 0;
  virtual EagleForwardOutput eagle_extend(const at::Tensor &predicts,
                                          const at::Tensor &positions,
                                          const at::Tensor &hidden,
                                          const at::Tensor &slots,
                                          const at::Tensor &select_index) = 0;
  virtual void eagle_commit_host(const SpeculativeStep &step, std::size_t row,
                                 std::int64_t previous_length,
                                 std::int64_t committed, std::int64_t keep,
                                 std::span<const std::int64_t> verified) = 0;
  virtual void eagle_sync_acceptance(at::Tensor&, at::Tensor&, at::Tensor&) {}
  // DP attention (EAGLE on MLP-synchronized batches): the step's synchronized
  // counts for the draft-prefill, draft, verify and extend forwards launched
  // next (null afterwards). An idle shard runs every phase's collectives on
  // zero rows (an IDLE batch through each phase).
  virtual bool eagle_supports_dp() const { return false; }
  virtual void eagle_set_dp_step(const SpeculativeDpStep*) {}
  virtual void eagle_idle(std::size_t /*drafts*/) {
    throw std::logic_error("this EAGLE backend has no DP-attention idle step");
  }
  // Rank 0's values for a device tensor on every TP rank (SpecTpSync.sync);
  // a single-rank backend keeps its own.
  virtual void eagle_broadcast(at::Tensor&) {}
  virtual void eagle_abort(std::int64_t slot) noexcept = 0;
  // Adaptive speculation: draft, verify and extend graphs, plans and inputs for
  // one chain length, captured only for the given decode buckets.
  virtual void eagle_build_runtime_state(std::int64_t /*steps*/,
      const std::optional<std::vector<std::int64_t>>& /*cuda_graph_bs*/) {
    throw std::logic_error("this EAGLE backend does not implement adaptive speculation");
  }
  virtual void eagle_apply_runtime_state(std::int64_t /*steps*/) {
    throw std::logic_error("this EAGLE backend does not implement adaptive speculation");
  }
  // Mean milliseconds of one captured round (draft, verify, extend graphs)
  // of a built state at a captured batch size; nullopt when not captured.
  virtual std::optional<double> eagle_graph_round_ms(std::int64_t /*steps*/, std::int64_t /*batch*/) {
    return std::nullopt;
  }
};

// Ownership: wrap the target worker and own its draft. The backend constructor
// retains Qwen4Exp's existing step path.
class EagleWorker final : public TpModelWorker, private AdaptiveSpecWorker {
public:
  RequestToTokenPool& request_to_token_pool() override { return target_->request_to_token_pool(); }
  void clear_cache_pool() override { target_->clear_cache_pool(); draft_->clear_cache_pool(); }
  EagleWorker(std::unique_ptr<TpModelWorker> target,
                   std::unique_ptr<EagleDraftWorker> draft);
  ~EagleWorker() override;
  const Info& info() const noexcept override { return step_info_ ? *step_info_ : target_->info(); }
  TpModelWorker& target_worker() const { return *target_; }
  EagleDraftWorker& draft_worker() const { return *draft_; }
  void set_device_timer(std::shared_ptr<DeviceTimer> t) override { target_->set_device_timer(std::move(t)); }
  // The scheduler's cache setup reads the target's pools; the target decides
  // whether its draft pools pack.
  HiCacheDevicePools get_hicache_device_pools() const override { return target_->get_hicache_device_pools(); }
  ModelRunnerOutput forward(ForwardBatch& b) override { return target_->forward(b); }
  // DP attention: the target's hooks; speculation through the backend.
  bool supports_dp_attention() const noexcept override {
    return target_ && target_->supports_dp_attention();
  }
  bool require_mlp_tp_gather() const noexcept override {
    return !target_ || target_->require_mlp_tp_gather();
  }
  MLPSyncBatchInfo::Exchange dp_attention_device_exchange() override {
    return target_->dp_attention_device_exchange();
  }
  void set_dp_attention_cpu_exchange(MLPSyncBatchInfo::Exchange e) override {
    if (target_) target_->set_dp_attention_cpu_exchange(std::move(e));
  }
  const PrefillCudaGraphRunner* prefill_cuda_graph_runner() const noexcept override {
    return target_ ? target_->prefill_cuda_graph_runner() : nullptr;
  }
  bool supports_dp_speculation() const noexcept override {
    return backend_ && supports_dp_attention() && backend_->eagle_supports_dp();
  }
  void set_speculative_dp_step(SpeculativeDpStep step) override;
  bool speculative_draft_cuda_graph_vote(std::span<const std::int64_t>) const override;
  std::unique_ptr<Sampler::Pending> launch_sample(at::Tensor& l, const SamplingBatchInfo& s) override { return target_->launch_sample(l, s); }
  std::vector<SampledToken> collect_sample(Sampler::Pending& p) override { return target_->collect_sample(p); }
  void begin_external_sequence(std::int64_t, std::int64_t, std::int64_t) override;
  void assign_kv_locations(std::int64_t, std::int64_t, std::span<const std::int32_t>) override;
  void assign_kv_locations_batch(std::span<const KvLocationWrite>) override;
  void end_kv_sequence(std::int64_t s) override { end_speculative_sequence(s); target_->end_kv_sequence(s); }
  std::int64_t kv_sequence_length(std::int64_t s) const override { return target_->kv_sequence_length(s); }
  std::int64_t kv_page_table_entries() const override { return target_->kv_page_table_entries(); }
  void copy_recurrent_slot(std::int64_t s, std::int64_t t) override { target_->copy_recurrent_slot(s,t); }
  void clear_recurrent_slot(std::int64_t s) override { target_->clear_recurrent_slot(s); }
  void sync_kv_mapping(const SwaMappingUpdate& update, std::span<const std::int64_t> mapping) override {
    target_->sync_kv_mapping(update, mapping);
  }
  std::optional<DecodeStep> launch_decode_step(std::span<const std::int64_t> s, std::span<const std::int64_t> p,
      std::span<const std::int64_t> t, std::span<const std::int64_t> k, const SamplingBatchInfo* a) override { return target_->launch_decode_step(s,p,t,k,a); }
  void sample_decode_step(DecodeStep& s, const SamplingBatchInfo& a) override { target_->sample_decode_step(s,a); }
  std::vector<SampledToken> collect_decode_step(DecodeStep& s) override { return target_->collect_decode_step(s); }
  std::int64_t max_decode_step_batch() const override { return target_->max_decode_step_batch(); }
  std::optional<SpeculativeStep> launch_speculative_step(std::span<const std::int64_t> s, std::size_t n,
      std::span<const std::int64_t> t, std::int64_t i) override { return launch_speculative_step(s,n,t,i,nullptr,{}); }
  std::optional<SpeculativeStep> launch_speculative_step(std::span<const std::int64_t> s, std::size_t n,
      std::span<const std::int64_t> t, std::int64_t i, const SamplingBatchInfo* a,
      const std::function<void()>& barrier) override;
  std::vector<SpeculativeModelOutput> peek_speculative_step(const SpeculativeStep& s,
      std::span<const SpeculativeDecodeRequest> r) override { return backend_ ? peek(s,r) : target_->peek_speculative_step(s,r); }
  std::vector<SpeculativeModelOutput> collect_speculative_step(const SpeculativeStep& s,
      std::span<const SpeculativeDecodeRequest> r) override { return backend_ ? collect(s,r) : target_->collect_speculative_step(s,r); }
  std::int64_t max_speculative_step_batch() const override { return backend_ ? max_batch() : target_->max_speculative_step_batch(); }
  std::vector<SpeculativeModelOutput> speculative_decode_greedy_batch(std::span<const SpeculativeDecodeRequest> r,
      std::size_t n, std::span<const std::int64_t> t, std::int64_t i) override;
  void extend_speculative_sequence(std::int64_t s, std::int64_t b, const at::Tensor& t,
      const at::Tensor& p, const at::Tensor& h, const at::Tensor& tail, bool seed) override;
  void extend_speculative_batch(std::span<const SpeculativePrefillRequest>) override;
  void end_speculative_sequence(std::int64_t) override;
  void truncate_kv_sequence(std::int64_t s, std::int64_t l) override { target_->truncate_kv_sequence(s,l); }
  DecodeGraphState decode_cuda_graph_state() const override { return target_->decode_cuda_graph_state(); }
  std::size_t decode_cuda_graph_node_count(const DecodeGraphKey& k) const override { return target_->decode_cuda_graph_node_count(k); }
  void invalidate_decode_cuda_graphs() override { target_->invalidate_decode_cuda_graphs(); }
  bool flashinfer_allreduce_enabled() const override { return target_->flashinfer_allreduce_enabled(); }
  std::uint64_t flashinfer_allreduce_calls() const override { return target_->flashinfer_allreduce_calls(); }
  void shutdown_collectives() override;

  EagleWorker(EagleWorkerBackend &backend, SpeculativeAotOps *ops,
              at::Device device, std::vector<int> devices,
              std::int64_t state_slots, std::int64_t verify_width,
              Sampler *sampler = nullptr, const PackageKernels *kernels = nullptr);

  bool active(std::int64_t slot) const;
  std::int64_t in_flight(std::int64_t slot) const;
  void clear(std::int64_t slot);
  void seed(std::int64_t slot, std::int64_t length, const at::Tensor &tail_token,
            const SpeculativeDraftOutput &output, SpeculativeStepState state);
  std::int64_t max_batch() const;
  std::optional<SpeculativeStep>
  launch(std::span<const std::int64_t> slots, std::size_t num_draft_tokens,
         std::span<const std::int64_t> track_slots = {},
         std::int64_t track_interval = 0,
         const SamplingBatchInfo *sampling = nullptr,
         const std::function<void()> &grammar_barrier = {});
  std::vector<SpeculativeModelOutput>
  peek(const SpeculativeStep &step,
       std::span<const SpeculativeDecodeRequest> requests) const;
  std::vector<SpeculativeModelOutput>
  collect(const SpeculativeStep &step,
          std::span<const SpeculativeDecodeRequest> requests);
  std::vector<SpeculativeModelOutput>
  decode_batch(std::span<const SpeculativeDecodeRequest> requests,
               std::size_t num_draft_tokens,
               std::span<const std::int64_t> track_slots = {},
               std::int64_t track_interval = 0);

private:
  explicit EagleWorker(EagleStepConfig);
  // AdaptiveSpecWorker.
  std::int64_t speculative_num_steps() const override { return active_width_ - 1; }
  void build_adaptive_runtime_state(std::int64_t steps, std::int64_t draft_tokens,
      const std::optional<std::vector<std::int64_t>>& cuda_graph_bs) override;
  void apply_runtime_state(std::int64_t steps) override;
  struct Session {
    bool active = false;
    std::int64_t host_base = 0;
    std::int64_t in_flight = 0;
    // The newest launched step's acceptance row of this session: its buffer
    // and the row's offset (int64 elements) in acceptance_host_.
    std::size_t step_buffer = 0;
    std::int64_t step_entry = 0;
    at::Tensor seed_token_tensor;
    at::Tensor seed_hidden_states;
    SpeculativeStepState seed_step_state;
  };
  // Each session's committed length: its host base plus the accepted tokens
  // of its step still in flight, read once that step's readback lands.
  std::vector<std::int64_t> committed_host_lengths(std::span<Session *const> sessions) const;
  // Per verify width: adaptive steps change it between rounds.
  const EagleSampleBuffers& batch_state(std::int64_t width) const;
  std::tuple<at::Tensor, at::Tensor, at::Tensor>
  verify(const at::Tensor &candidates, const at::Tensor &logits,
         const at::Tensor &bases, const SamplingBatchInfo *sampling,
         const std::optional<EagleVerifyInput>& tree) const;

  // Target pools and collectives outlive the draft and its graphs.
  std::unique_ptr<TpModelWorker> target_;
  std::unique_ptr<EagleDraftWorker> draft_;
  std::optional<Info> step_info_;
  EagleWorkerBackend *backend_ = nullptr;
  SpeculativeAotOps *ops_ = nullptr;
  Sampler *sampler_ = nullptr;
  const PackageKernels *kernels_ = nullptr;
  at::Device device_{at::kCPU};
  std::vector<int> devices_;
  std::int64_t state_slots_ = 0;
  // Widest verify (KV reservation, buffers); active_width_ is this round's.
  std::int64_t verify_width_ = 0, active_width_ = 0;
  std::unique_ptr<AdaptiveController> adaptive_;
  std::vector<Session> sessions_;
  mutable std::map<std::int64_t, EagleSampleBuffers> batch_states_;
  std::array<at::Tensor, 2> acceptance_host_;
  std::array<at::cuda::CUDAEvent, 2> acceptance_ready_;
  // Recorded after the acceptance readback is issued, before the step's
  // commit and draft extend.
  std::array<at::cuda::CUDAEvent, 2> acceptance_copied_;
  std::vector<std::unique_ptr<at::cuda::CUDAEvent>> peer_ready_;
  std::array<bool, 2> buffer_busy_{};
  std::size_t next_buffer_ = 0;
  at::Tensor seq_len_, last_token_;
  // Under Confidential Computing the step readback (accept lengths, tokens,
  // logprobs) runs on the async D2H copy worker.
  std::array<std::shared_ptr<HostCopyDone>, 2> acceptance_copy_done_;
  std::unique_ptr<AsyncD2HCopyWorker> async_d2h_worker_;
  // DP attention: the next launch's or draft prefill's synchronized counts.
  std::optional<SpeculativeDpStep> dp_step_;
};

} // namespace qvac_grid
