#pragma once

#include "qvac_grid/layers/attention/attention_backend.h"

#include <functional>
#include <any>
#include <typeindex>
#include <unordered_map>
#include <vector>

namespace qvac_grid {

struct AttentionBackendSelection {
  std::string attention_backend;
  std::string prefill_attention_backend;
  std::string decode_attention_backend;
  bool is_draft_worker = false;
  std::string draft_attention_backend;
};
struct ResolvedAttentionBackendStr {
  std::string prefill, decode;
  bool is_draft_override = false;
};
ResolvedAttentionBackendStr resolve_attention_backend_strs(
    const AttentionBackendSelection& args);

// Configuration predicates are supplied by the model config/adapter. Shared
// resolution never inspects architecture names or constructs model classes.
struct AttentionBackendConfig {
  bool hybrid_gdn = false;
  bool hybrid_kda = false;
  bool use_mla_backend = false;
  bool qsa = false;
  bool is_draft_worker = false;
  bool speculative = false;
  bool dllm = false;
  bool breakable_prefill = false;
  std::string speculative_attention_mode = "prefill";
  std::vector<std::int64_t> full_attention_layer_ids;
};

class HybridAttnBackend final : public AttentionBackend {
 public:
  HybridAttnBackend(std::unique_ptr<AttentionBackend> prefill,
      std::unique_ptr<AttentionBackend> decode, const AttentionBackendConfig& config);
  AttentionBackend& select_backend(ForwardMode mode) const;
  AttentionBackend& target_verify_backend() const;
  std::unique_ptr<PagedAttentionPlan> create_plan(bool cuda_graph) override;
  bool creates_paged_plans() const override;
  std::optional<std::int64_t> uniform_verify_window() const override;
  void init_forward_metadata(ForwardBatch&) override;
  void init_forward_metadata_out_graph(ForwardBatch&, bool) override;
  void init_forward_metadata_in_graph(ForwardBatch&) override;
  void init_cuda_graph_state(std::int64_t, std::int64_t) override;
  std::int64_t get_cuda_graph_seq_len_fill_value() const override;
  void validate_elastic_cuda_graph_recapture() const override;
  VerifyMask* verify_mask() override;
  void update_verify_buffers_to_fill_after_draft(
      AttentionSpecInput&, std::optional<std::int64_t>) override;
  IndexerMetadata* get_indexer_metadata(std::int64_t, ForwardBatch&) override;
  at::Tensor forward(const at::Tensor&, const at::Tensor&, const at::Tensor&,
      const RadixAttention&, ForwardBatch&, bool, const AttentionForwardArgs*) override;
  at::Tensor forward_decode(const at::Tensor&, const at::Tensor&, const at::Tensor&,
      const RadixAttention&, ForwardBatch&, bool, const AttentionForwardArgs*) override;
  at::Tensor forward_extend(const at::Tensor&, const at::Tensor&, const at::Tensor&,
      const RadixAttention&, ForwardBatch&, bool, const AttentionForwardArgs*) override;
  SharedReadEnds shared_read_ends(ForwardMode) const override;
  std::span<AttentionBackend* const> children() const override { return children_; }
 private:
  std::unique_ptr<AttentionBackend> prefill_, decode_;
  AttentionBackendConfig config_;
  std::vector<AttentionBackend*> children_;
};

class HybridLinearAttnBackend final : public AttentionBackend {
 public:
  HybridLinearAttnBackend(std::unique_ptr<AttentionBackend> full,
      std::unique_ptr<AttentionBackend> linear, std::vector<std::int64_t> full_layers,
      bool breakable_prefill = false);
  AttentionBackend& full_attention_backend() const { return *full_; }
  AttentionBackend& backend_for_layer(std::int64_t layer_id) const;
  std::unique_ptr<PagedAttentionPlan> create_plan(bool cuda_graph) override;
  bool creates_paged_plans() const override;
  void init_forward_metadata(ForwardBatch&) override;
  void init_forward_metadata_out_graph(ForwardBatch&, bool) override;
  void init_forward_metadata_in_graph(ForwardBatch&) override;
  void init_cuda_graph_state(std::int64_t, std::int64_t) override;
  std::int64_t get_cuda_graph_seq_len_fill_value() const override;
  void on_after_cuda_graph_warmup() override;
  std::shared_ptr<AttentionMetadata>
  init_forward_metadata_for_breakable_cuda_graph_capture(ForwardBatch&) override;
  void prepare_forward_metadata_for_breakable_cuda_graph_replay(
      const std::shared_ptr<AttentionMetadata>&, ForwardBatch&,
      ForwardBatch* = nullptr) override;
  bool linear_extend_in_graph() const;
  bool supports_mamba_verify_commit() const override { return true; }
  void update_mamba_state_after_mtp_verify(
      const at::Tensor& last_correct_step_indices,
      const at::Tensor& mamba_track_indices, const at::Tensor& mamba_steps_to_track,
      const at::Tensor& req_pool_indices = {},
      const ForwardStateSlots* state_slots = nullptr) override;
  void prepare_mamba_verify_commit(std::int64_t max_requests) override;
  VerifyMask* verify_mask() override;
  void update_verify_buffers_to_fill_after_draft(
      AttentionSpecInput&, std::optional<std::int64_t>) override;
  at::Tensor forward(const at::Tensor&, const at::Tensor&, const at::Tensor&,
      const RadixAttention&, ForwardBatch&, bool, const AttentionForwardArgs*) override;
  at::Tensor forward_decode(const at::Tensor&, const at::Tensor&, const at::Tensor&,
      const RadixAttention&, ForwardBatch&, bool, const AttentionForwardArgs*) override;
  at::Tensor forward_extend(const at::Tensor&, const at::Tensor&, const at::Tensor&,
      const RadixAttention&, ForwardBatch&, bool, const AttentionForwardArgs*) override;
  IndexerMetadata* get_indexer_metadata(std::int64_t, ForwardBatch&) override;
  SharedReadEnds shared_read_ends(ForwardMode) const override;
  std::span<AttentionBackend* const> children() const override { return children_; }
 private:
  std::unique_ptr<AttentionBackend> full_, linear_;
  std::vector<std::int64_t> full_layers_;
  std::vector<AttentionBackend*> children_;
};

// The runner fields consumed by the backend factories.
// Parameters are copied for construction; pools and kernels retain their owners.
class AttentionBackendContext final {
 public:
  template <class T> AttentionBackendContext& bind(T parameters) {
    parameters_.insert_or_assign(std::type_index(typeid(T)), std::move(parameters));
    return *this;
  }
  template <class T> const T& get(std::string_view backend) const {
    const auto it = parameters_.find(std::type_index(typeid(T)));
    if (it == parameters_.end())
      throw std::invalid_argument("attention backend '" + std::string(backend) +
          "' requires construction parameters for its pools and kernels");
    return std::any_cast<const T&>(it->second);
  }
 private:
  std::unordered_map<std::type_index, std::any> parameters_;
};

class AttentionBackendRegistry final {
 public:
  using Factory = std::function<std::unique_ptr<AttentionBackend>(const AttentionBackendContext&)>;
  void register_backend(std::string name, Factory factory);
  std::vector<std::string> names() const;
  std::unique_ptr<AttentionBackend> create(std::string_view name,
      const AttentionBackendContext& = {}) const;
  std::unique_ptr<AttentionBackend> build(const ResolvedAttentionBackendStr&,
      const AttentionBackendConfig&, const AttentionBackendContext& = {}) const;
 private:
  std::unordered_map<std::string, Factory> factories_;
};

std::unique_ptr<AttentionBackend> attn_backend_wrapper(
    std::unique_ptr<AttentionBackend> full, const AttentionBackendConfig& config,
    const AttentionBackendRegistry&, const AttentionBackendContext&);

// One process-wide catalog. Backend implementations register constructors once;
// families supply configuration and resources, never private name catalogs.
const AttentionBackendRegistry& attention_backend_registry();
void register_qsa_attention_backend(AttentionBackendRegistry&);
void register_compressed_attention_backend(AttentionBackendRegistry&);

// draft_utils.DraftBackendFactory: draft override, mode-specific selection,
// and one independent attention child per executed draft step. Unregistered
// backend families are rejected by the registry.
class DraftBackendFactory final {
 public:
  DraftBackendFactory(const AttentionBackendRegistry& registry,
      AttentionBackendSelection selection, std::int64_t steps,
      std::string speculative_attention_mode = "prefill",
      AttentionBackendContext context = {})
      : registry_(registry), selection_(std::move(selection)), steps_(steps),
        mode_(std::move(speculative_attention_mode)), context_(std::move(context)) {}
  std::vector<std::unique_ptr<AttentionBackend>> create_decode_backends() const;
  std::unique_ptr<AttentionBackend> create_draft_extend_backend() const;
 private:
  std::unique_ptr<AttentionBackend> create(bool decode) const;
  const AttentionBackendRegistry& registry_;
  AttentionBackendSelection selection_;
  std::int64_t steps_;
  std::string mode_;
  AttentionBackendContext context_;
};

}  // namespace qvac_grid
