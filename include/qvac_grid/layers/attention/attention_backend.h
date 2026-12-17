#pragma once

#include "qvac_grid/model_executor/forward_batch.h"
#include "qvac_grid/speculative/spec_info.h"

#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>

namespace qvac_grid {

class RadixAttention;
class PagedAttentionPlan;
class PackageKernels;
class MambaStatePool;
// Per-forward resolved destinations, not request IDs. Tensor handles keep
// captured metadata alive; the runner owns their pool.
struct ForwardStateSlots {
  at::Tensor working, track, ring;
};
struct AttentionMetadata { virtual ~AttentionMetadata() = default; };
struct IndexerMetadata { virtual ~IndexerMetadata() = default; };
struct VerifyMask { virtual ~VerifyMask() = default; };
struct AttentionSpecInput : SpecInput {
  virtual ~AttentionSpecInput() = default;
  // Uniform linear verification, independent of the proposal algorithm.
  // Zero retains an existing caller's separately prepared metadata.
  virtual std::int64_t uniform_verify_tokens() const { return 0; }
  // A uniform verifier projects every token.
  virtual std::int64_t num_tokens_per_req() const noexcept { return uniform_verify_tokens(); }
  virtual std::int64_t num_tokens_for_logprob_per_req() const noexcept { return num_tokens_per_req(); }
  virtual bool is_draft_input() const noexcept { return false; }
  // write_mtp_seed: optional selected prefill rows exported independently of
  // whether attention consumes indexer output.
  at::Tensor dsa_seed_topk_capture;
  at::Tensor dsa_seed_topk_select;
};

// Typed extension point for backend-specific forward arguments. Persistent
// request state belongs to pools, never to the layer or this argument object.
struct AttentionForwardArgs {
  virtual ~AttentionForwardArgs() = default;
  // Linear-attention backends trim MLP padding themselves; RadixAttention keeps
  // such calls physical.
  [[nodiscard]] virtual bool trims_padded_rows() const { return false; }
  // Narrows per-row operands to the real rows together with the queries.
  // Argument types carrying per-row tensors override this.
  [[nodiscard]] virtual std::unique_ptr<AttentionForwardArgs> with_real_rows(std::int64_t) const {
    throw std::invalid_argument("attention arguments cannot be narrowed to MLP-padded real rows");
  }
  // RadixAttention.forward's `"k_rope" in kwargs`: K then holds only the
  // non-RoPE part, viewed with v_head_dim instead of qk_head_dim.
  [[nodiscard]] virtual bool has_k_rope() const { return false; }
};

enum class SharedReadEnds { PRE_REPLAY, IN_REPLAY, POST_REPLAY, UNKNOWN };

// Host planning and graph-recordable metadata preparation have deliberately
// separate hooks.
class AttentionBackend {
 public:
  virtual ~AttentionBackend() = default;
  virtual std::unique_ptr<PagedAttentionPlan> create_plan(bool cuda_graph);
  // Whether speculative callers hold create_plan's paged plan. Backends that
  // own their verify metadata (DSA) take uniform verify inputs without one.
  virtual bool creates_paged_plans() const { return false; }
  virtual void init_forward_metadata(ForwardBatch& batch) {
    init_forward_metadata_out_graph(batch, false);
    init_forward_metadata_in_graph(batch);
  }
  virtual void init_forward_metadata_out_graph(ForwardBatch&, bool = false) {}
  virtual void init_forward_metadata_in_graph(ForwardBatch&) {}
  virtual void init_cuda_graph_state(std::int64_t, std::int64_t) {
    unsupported("init_cuda_graph_state");
  }
  virtual std::int64_t get_cuda_graph_seq_len_fill_value() const {
    unsupported("get_cuda_graph_seq_len_fill_value");
  }
  virtual void on_after_cuda_graph_warmup() {}
  virtual void validate_elastic_cuda_graph_recapture() const {}
  virtual std::shared_ptr<AttentionMetadata>
  init_forward_metadata_for_breakable_cuda_graph_capture(ForwardBatch&) {
    unsupported("breakable CUDA graph capture metadata");
  }
  virtual void prepare_forward_metadata_for_breakable_cuda_graph_replay(
      const std::shared_ptr<AttentionMetadata>&, ForwardBatch&,
      ForwardBatch* = nullptr) {
    unsupported("breakable CUDA graph replay metadata");
  }
  virtual std::optional<std::int64_t> late_layer_num_tokens(const ForwardBatch&) const {
    return std::nullopt;
  }
  virtual IndexerMetadata* get_indexer_metadata(std::int64_t, ForwardBatch&) {
    return nullptr;
  }
  virtual VerifyMask* verify_mask() { return nullptr; }
  virtual void update_verify_buffers_to_fill_after_draft(
      AttentionSpecInput&, std::optional<std::int64_t>) {
    unsupported("update_verify_buffers_to_fill_after_draft");
  }
  virtual at::Tensor forward(const at::Tensor& q, const at::Tensor& k,
      const at::Tensor& v, const RadixAttention& layer, ForwardBatch& batch,
      bool save_kv_cache = true, const AttentionForwardArgs* args = nullptr);
  virtual at::Tensor forward_decode(const at::Tensor&, const at::Tensor&,
      const at::Tensor&, const RadixAttention&, ForwardBatch&, bool,
      const AttentionForwardArgs*) { unsupported("forward_decode"); }
  virtual at::Tensor forward_extend(const at::Tensor&, const at::Tensor&,
      const at::Tensor&, const RadixAttention&, ForwardBatch&, bool,
      const AttentionForwardArgs*) { unsupported("forward_extend"); }
  virtual bool support_triton() const { return true; }
  // Optional hybrid-linear hook. Backends without recurrent state have no
  // commit work.
  virtual bool supports_mamba_verify_commit() const { return false; }
  virtual void update_mamba_state_after_mtp_verify(
      const at::Tensor&, const at::Tensor&, const at::Tensor&,
      const at::Tensor& = {}, const ForwardStateSlots* = nullptr) {}
  // Compiles the run-time kernel specializations the commit above launches
  // for 1 to max_requests verified requests, before serving.
  virtual void prepare_mamba_verify_commit(std::int64_t /*max_requests*/) {}
  virtual SharedReadEnds shared_read_ends(ForwardMode mode) const {
    return is_decode(mode) || is_target_verify(mode)
        ? SharedReadEnds::IN_REPLAY : SharedReadEnds::UNKNOWN;
  }
  virtual std::span<AttentionBackend* const> children() const { return {}; }

  std::string prefill_attention_backend_str, decode_attention_backend_str;
  std::shared_ptr<AttentionMetadata> forward_metadata;
  bool supports_ragged_verify_graph = false;
  bool supports_dcp_target_verify = false;
  bool folds_encoder_swa_replay = false;
  bool needs_cpu_seq_lens = true;
  // TARGET_VERIFY reads seq_lens_cpu only as an upper bound (capacity checks,
  // page-table width): the placed KV lengths serve in place of the committed.
  bool verify_accepts_seq_len_bounds = false;
  // The sliding window of a uniform verify's KV reads, if the backend has one.
  virtual std::optional<std::int64_t> uniform_verify_window() const { return std::nullopt; }
  bool use_captured_forward_metadata_for_breakable_cuda_graph = false;

  // Legacy hooks; production backends use the init_forward_metadata hooks above.
  virtual bool supports(ForwardMode) const noexcept { return false; }
  virtual void initialize_forward_metadata(ForwardBatch& batch) {
    init_forward_metadata(batch);
  }
 protected:
  [[noreturn]] static void unsupported(std::string_view hook) {
    throw std::logic_error("attention backend does not implement " + std::string(hook));
  }
};

// Linear backends that can capture extend expose stable per-bucket metadata
// separately from ordinary eager planning.
class MambaAttnBackendBase : public AttentionBackend {
 public:
  void bind_state_pool(const PackageKernels&, MambaStatePool&);
  void set_forward_state_slots(ForwardStateSlots);
  ForwardStateSlots forward_state_slots(std::int64_t, const at::Tensor&) const;
  const PackageKernels& state_kernels() const;
  MambaStatePool& state_pool() const;
  bool has_state_pool() const noexcept { return state_kernels_ && state_pool_; }
  // The bound pool's ReplaySSM spec-verify ring is reserved: verify metadata
  // carries the rows' ring rows.
  bool replayssm_request_ring() const;
  virtual bool supports_prefill_graph_extend() const { return false; }
  virtual bool prefill_graph_extend_active() const { return false; }
  virtual std::shared_ptr<AttentionMetadata> init_prefill_graph_metadata(ForwardBatch&) {
    unsupported("init_prefill_graph_metadata");
  }
  virtual void refresh_prefill_graph_metadata(
      const std::shared_ptr<AttentionMetadata>&, ForwardBatch&) {
    unsupported("refresh_prefill_graph_metadata");
  }
 private:
  const PackageKernels* state_kernels_ = nullptr;
  MambaStatePool* state_pool_ = nullptr;
  std::optional<ForwardStateSlots> state_slots_;
};

}  // namespace qvac_grid
