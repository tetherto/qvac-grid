#include "qvac_grid/layers/attention/attention_registry.h"
#include "qvac_grid/layers/radix_attention.h"
#include "qvac_grid/layers/attention/paged_attention_backend.h"
#include "qvac_grid/layers/attention/flashattention_backend.h"
#include "qvac_grid/layers/attention/dsa_attention_backend.h"
#include "qvac_grid/layers/attention/gdn_attn_backend.h"
#include "qvac_grid/layers/attention/kda_attn_backend.h"
#include "qvac_grid/layers/attention/gdn_attention_metadata.h"
#include "qvac_grid/layers/attention/gdn_replayssm_spec.h"
#include "qvac_grid/mem_cache/mamba_state_pool.h"

#include <algorithm>
#include <utility>

namespace qvac_grid {

ResolvedAttentionBackendStr resolve_attention_backend_strs(const AttentionBackendSelection& args) {
  if (args.is_draft_worker && !args.draft_attention_backend.empty())
    return {args.draft_attention_backend, args.draft_attention_backend, true};
  const auto prefill = args.prefill_attention_backend.empty()
      ? args.attention_backend : args.prefill_attention_backend;
  const auto decode = args.decode_attention_backend.empty()
      ? args.attention_backend : args.decode_attention_backend;
  if (prefill.empty() || decode.empty() || prefill == "auto" || decode == "auto")
    throw std::invalid_argument("attention backend auto resolution requires an implemented platform default; specify --attention-backend");
  return {prefill, decode, false};
}

HybridAttnBackend::HybridAttnBackend(std::unique_ptr<AttentionBackend> prefill,
    std::unique_ptr<AttentionBackend> decode, const AttentionBackendConfig& config)
    : prefill_(std::move(prefill)), decode_(std::move(decode)), config_(config),
      children_{prefill_.get(), decode_.get()} {
  if (!prefill_ || !decode_) throw std::invalid_argument("hybrid attention requires both backends");
  if (config_.speculative_attention_mode != "decode" && config_.speculative_attention_mode != "prefill")
    throw std::invalid_argument("unsupported speculative attention mode: " + config_.speculative_attention_mode);
  needs_cpu_seq_lens = decode_->needs_cpu_seq_lens ||
      (config_.speculative_attention_mode == "prefill" && prefill_->needs_cpu_seq_lens);
  verify_accepts_seq_len_bounds = target_verify_backend().verify_accepts_seq_len_bounds;
  supports_ragged_verify_graph = target_verify_backend().supports_ragged_verify_graph;
}
AttentionBackend& HybridAttnBackend::target_verify_backend() const {
  return config_.speculative_attention_mode == "decode" ? *decode_ : *prefill_;
}
std::unique_ptr<PagedAttentionPlan> HybridAttnBackend::create_plan(bool graph) {
  return target_verify_backend().create_plan(graph);
}
std::optional<std::int64_t> HybridAttnBackend::uniform_verify_window() const {
  return target_verify_backend().uniform_verify_window();
}
bool HybridAttnBackend::creates_paged_plans() const {
  return target_verify_backend().creates_paged_plans();
}
AttentionBackend& HybridAttnBackend::select_backend(ForwardMode mode) const {
  if (is_decode_or_idle(mode)) return *decode_;
  if (is_target_verify(mode)) return target_verify_backend();
  return *prefill_;
}
void HybridAttnBackend::init_forward_metadata(ForwardBatch& b) { select_backend(b.forward_mode).init_forward_metadata(b); }
void HybridAttnBackend::init_forward_metadata_out_graph(ForwardBatch& b, bool capture) { select_backend(b.forward_mode).init_forward_metadata_out_graph(b, capture); }
void HybridAttnBackend::init_forward_metadata_in_graph(ForwardBatch& b) { select_backend(b.forward_mode).init_forward_metadata_in_graph(b); }
void HybridAttnBackend::init_cuda_graph_state(std::int64_t bs, std::int64_t tokens) {
  decode_->init_cuda_graph_state(bs, tokens);
  if (config_.dllm || (config_.speculative && config_.speculative_attention_mode == "prefill"))
    prefill_->init_cuda_graph_state(bs, tokens);
}
std::int64_t HybridAttnBackend::get_cuda_graph_seq_len_fill_value() const {
  return (config_.dllm ? prefill_ : decode_)->get_cuda_graph_seq_len_fill_value();
}
void HybridAttnBackend::validate_elastic_cuda_graph_recapture() const {
  (config_.dllm ? prefill_ : decode_)->validate_elastic_cuda_graph_recapture();
}
VerifyMask* HybridAttnBackend::verify_mask() { return target_verify_backend().verify_mask(); }
void HybridAttnBackend::update_verify_buffers_to_fill_after_draft(AttentionSpecInput& info, std::optional<std::int64_t> bs) {
  target_verify_backend().update_verify_buffers_to_fill_after_draft(info, bs);
}
IndexerMetadata* HybridAttnBackend::get_indexer_metadata(std::int64_t id, ForwardBatch& b) {
  return select_backend(b.forward_mode).get_indexer_metadata(id, b);
}
at::Tensor HybridAttnBackend::forward(const at::Tensor& q, const at::Tensor& k, const at::Tensor& v,
    const RadixAttention& layer, ForwardBatch& b, bool save, const AttentionForwardArgs* args) {
  return select_backend(b.forward_mode).forward(q, k, v, layer, b, save, args);
}
SharedReadEnds HybridAttnBackend::shared_read_ends(ForwardMode mode) const {
  return select_backend(mode).shared_read_ends(mode);
}
at::Tensor HybridAttnBackend::forward_decode(const at::Tensor& q, const at::Tensor& k, const at::Tensor& v,
    const RadixAttention& layer, ForwardBatch& b, bool save, const AttentionForwardArgs* args) {
  return decode_->forward_decode(q, k, v, layer, b, save, args);
}
at::Tensor HybridAttnBackend::forward_extend(const at::Tensor& q, const at::Tensor& k, const at::Tensor& v,
    const RadixAttention& layer, ForwardBatch& b, bool save, const AttentionForwardArgs* args) {
  return select_backend(b.forward_mode).forward_extend(q, k, v, layer, b, save, args);
}

HybridLinearAttnBackend::HybridLinearAttnBackend(std::unique_ptr<AttentionBackend> full,
    std::unique_ptr<AttentionBackend> linear, std::vector<std::int64_t> full_layers,
    bool breakable_prefill)
    : full_(std::move(full)), linear_(std::move(linear)), full_layers_(std::move(full_layers)),
      children_{full_.get(), linear_.get()} {
  if (!full_ || !linear_) throw std::invalid_argument("hybrid linear attention requires both backends");
  const auto* mamba = dynamic_cast<const MambaAttnBackendBase*>(linear_.get());
  if (!mamba) throw std::invalid_argument("hybrid linear attention requires MambaAttnBackendBase");
  use_captured_forward_metadata_for_breakable_cuda_graph = breakable_prefill &&
      mamba->supports_prefill_graph_extend() &&
      !full_->use_captured_forward_metadata_for_breakable_cuda_graph;
  needs_cpu_seq_lens = full_->needs_cpu_seq_lens || linear_->needs_cpu_seq_lens;
  verify_accepts_seq_len_bounds =
      (!full_->needs_cpu_seq_lens || full_->verify_accepts_seq_len_bounds) &&
      (!linear_->needs_cpu_seq_lens || linear_->verify_accepts_seq_len_bounds);
  supports_ragged_verify_graph = full_->supports_ragged_verify_graph && linear_->supports_ragged_verify_graph;
}
AttentionBackend& HybridLinearAttnBackend::backend_for_layer(std::int64_t id) const {
  return std::find(full_layers_.begin(), full_layers_.end(), id) != full_layers_.end() ? *full_ : *linear_;
}
std::unique_ptr<PagedAttentionPlan> HybridLinearAttnBackend::create_plan(bool graph) {
  return full_->create_plan(graph);
}
bool HybridLinearAttnBackend::creates_paged_plans() const { return full_->creates_paged_plans(); }
void HybridLinearAttnBackend::init_forward_metadata(ForwardBatch& b) {
  if (is_draft_extend_v2(b.forward_mode)) {
    full_->init_forward_metadata(b);
    return;
  }
  for (auto* child : children_) child->init_forward_metadata(b);
}
void HybridLinearAttnBackend::init_forward_metadata_out_graph(ForwardBatch& b, bool capture) {
  for (auto* child : children_) child->init_forward_metadata_out_graph(b, capture);
}
void HybridLinearAttnBackend::init_forward_metadata_in_graph(ForwardBatch& b) {
  for (auto* child : children_) child->init_forward_metadata_in_graph(b);
}
void HybridLinearAttnBackend::init_cuda_graph_state(std::int64_t bs, std::int64_t tokens) {
  for (auto* child : children_) child->init_cuda_graph_state(bs, tokens);
}
std::int64_t HybridLinearAttnBackend::get_cuda_graph_seq_len_fill_value() const { return full_->get_cuda_graph_seq_len_fill_value(); }
void HybridLinearAttnBackend::on_after_cuda_graph_warmup() {
  for (auto* child : children_) child->on_after_cuda_graph_warmup();
}
bool HybridLinearAttnBackend::linear_extend_in_graph() const {
  return static_cast<const MambaAttnBackendBase&>(*linear_).prefill_graph_extend_active();
}
void HybridLinearAttnBackend::update_mamba_state_after_mtp_verify(
    const at::Tensor& last_correct, const at::Tensor& track_ids,
    const at::Tensor& track_steps, const at::Tensor&,
    const ForwardStateSlots* explicit_slots) {
  auto& linear = static_cast<MambaAttnBackendBase&>(*linear_);
  const auto count = last_correct.size(0);
  const auto slots = explicit_slots ? *explicit_slots : linear.forward_state_slots(count, track_ids);
  auto& pool = linear.state_pool();
  at::Tensor track;
  if (track_ids.defined()) {
    TORCH_CHECK(slots.track.defined(), "verify state slots have no checkpoint slots");
    track = slots.track.slice(0, 0, count);
  }
  // ReplaySSM-GDN: the verify appended this window's drafts to the compact
  // request ring and wrote no snapshots. Fold every accepted window, so
  // `temporal` is the committed state after each step. Chain layout only.
  if (pool.replayssm_spec_reserved()) {
    if (count == 0) return;
    TORCH_CHECK(slots.ring.defined(),
        "the GDN ReplaySSM commit needs the ring rows its verify resolved");
    commit_gdn_replayssm_after_verify(linear.state_kernels(), pool,
        slots.working.slice(0, 0, count), slots.ring.slice(0, 0, count), last_correct + 1,
        last_correct, /*fold_every_commit=*/true, /*max_spec_len=*/0, track,
        track.defined() ? track_steps : at::Tensor());
    return;
  }
  // Existing pools provide per-step snapshots (PP1); commit_verify_states
  // also rolls the PLE side states.
  TORCH_CHECK(pool.speculative_reserved(), "per-draft recurrent snapshots are not allocated");
  commit_verify_states(linear.state_kernels(), pool, slots.working.slice(0, 0, count),
      VerifyCommitSteps{last_correct, track_steps}, track);
}
void HybridLinearAttnBackend::prepare_mamba_verify_commit(std::int64_t max_requests) {
  auto& linear = static_cast<MambaAttnBackendBase&>(*linear_);
  // The ReplaySSM ring commit takes its own kernels.
  if (!linear.has_state_pool() || linear.state_pool().replayssm_spec_reserved()) return;
  prepare_commit_verify_states(linear.state_kernels(), linear.state_pool(), max_requests);
}
std::shared_ptr<AttentionMetadata>
HybridLinearAttnBackend::init_forward_metadata_for_breakable_cuda_graph_capture(ForwardBatch& b) {
  full_->init_forward_metadata(b);
  const bool plain_extend = is_extend(b.forward_mode) &&
      !is_target_verify(b.forward_mode) && !is_draft_extend_v2(b.forward_mode);
  if (!plain_extend) {
    if (!is_draft_extend_v2(b.forward_mode)) linear_->init_forward_metadata(b);
    return nullptr;
  }
  return static_cast<MambaAttnBackendBase&>(*linear_).init_prefill_graph_metadata(b);
}
void HybridLinearAttnBackend::prepare_forward_metadata_for_breakable_cuda_graph_replay(
    const std::shared_ptr<AttentionMetadata>& captured, ForwardBatch& b, ForwardBatch*) {
  full_->init_forward_metadata(b);
  if (captured)
    static_cast<MambaAttnBackendBase&>(*linear_).refresh_prefill_graph_metadata(captured, b);
  else if (!is_draft_extend_v2(b.forward_mode))
    linear_->init_forward_metadata(b);
}
VerifyMask* HybridLinearAttnBackend::verify_mask() { return full_->verify_mask(); }
void HybridLinearAttnBackend::update_verify_buffers_to_fill_after_draft(AttentionSpecInput& info, std::optional<std::int64_t> bs) {
  for (auto* child : children_) child->update_verify_buffers_to_fill_after_draft(info, bs);
}
at::Tensor HybridLinearAttnBackend::forward(const at::Tensor& q, const at::Tensor& k, const at::Tensor& v,
    const RadixAttention& layer, ForwardBatch& b, bool save, const AttentionForwardArgs* args) {
  auto& backend = backend_for_layer(layer.layer_id);
  // Linear layers dispatch on the logical mode; full attention still consumes
  // the physical extend layout.
  if (&backend == linear_.get() && b.logical_forward_mode() != b.forward_mode &&
      is_decode(b.logical_forward_mode()))
    return backend.forward_decode(q, k, v, layer, b, save, args);
  return backend.forward(q, k, v, layer, b, save, args);
}
at::Tensor HybridLinearAttnBackend::forward_decode(const at::Tensor& q, const at::Tensor& k, const at::Tensor& v,
    const RadixAttention& layer, ForwardBatch& b, bool save, const AttentionForwardArgs* args) {
  return backend_for_layer(layer.layer_id).forward_decode(q, k, v, layer, b, save, args);
}
at::Tensor HybridLinearAttnBackend::forward_extend(const at::Tensor& q, const at::Tensor& k, const at::Tensor& v,
    const RadixAttention& layer, ForwardBatch& b, bool save, const AttentionForwardArgs* args) {
  return backend_for_layer(layer.layer_id).forward_extend(q, k, v, layer, b, save, args);
}
IndexerMetadata* HybridLinearAttnBackend::get_indexer_metadata(std::int64_t id, ForwardBatch& b) {
  return full_->get_indexer_metadata(id, b);
}
SharedReadEnds HybridLinearAttnBackend::shared_read_ends(ForwardMode mode) const {
  return std::max(full_->shared_read_ends(mode), linear_->shared_read_ends(mode));
}

void AttentionBackendRegistry::register_backend(std::string name, Factory factory) {
  if (name.empty() || !factory) throw std::invalid_argument("attention backend registration needs a name and factory");
  factories_.insert_or_assign(std::move(name), std::move(factory));
}
std::vector<std::string> AttentionBackendRegistry::names() const {
  std::vector<std::string> result;
  for (const auto& [name, factory] : factories_) result.push_back(name);
  std::sort(result.begin(), result.end());
  return result;
}
const AttentionBackendRegistry& attention_backend_registry() {
  static const auto registry = [] {
    AttentionBackendRegistry result;
    register_paged_attention_backends(result);
    register_flashattention_backend(result);
    register_dsa_attention_backend(result);
    register_compressed_attention_backend(result);
    register_qsa_attention_backend(result);
    register_gdn_attention_backend(result);
    register_kda_attention_backend(result);
    return result;
  }();
  return registry;
}
std::unique_ptr<AttentionBackend> AttentionBackendRegistry::create(std::string_view name,
    const AttentionBackendContext& context) const {
  const auto it = factories_.find(std::string(name));
  if (it == factories_.end())
    throw std::invalid_argument("attention backend '" + std::string(name) + "' is not implemented by this runtime");
  auto result = it->second(context);
  if (!result) throw std::logic_error("attention backend factory returned null: " + std::string(name));
  return result;
}
std::unique_ptr<AttentionBackend> attn_backend_wrapper(std::unique_ptr<AttentionBackend> full,
    const AttentionBackendConfig& config, const AttentionBackendRegistry& registry,
    const AttentionBackendContext& context) {
  if (config.hybrid_gdn && config.hybrid_kda)
    throw std::invalid_argument("hybrid attention requires one linear backend");
  if (!config.hybrid_gdn && !config.hybrid_kda) return full;
  if (config.hybrid_gdn && config.use_mla_backend)
    throw std::invalid_argument("hybrid_gdn can only be used with non-MLA models");
  auto linear = registry.create(config.hybrid_kda ? "kda" : "gdn", context);
  if (config.hybrid_gdn && config.qsa) full = registry.create("qsa", context);
  return std::make_unique<HybridLinearAttnBackend>(std::move(full), std::move(linear),
      config.is_draft_worker ? std::vector<std::int64_t>{0} : config.full_attention_layer_ids,
      config.breakable_prefill);
}
std::unique_ptr<AttentionBackend> AttentionBackendRegistry::build(const ResolvedAttentionBackendStr& names,
    const AttentionBackendConfig& config, const AttentionBackendContext& context) const {
  std::unique_ptr<AttentionBackend> full;
  for (const auto& name : {names.prefill, names.decode})
    if (!factories_.contains(name))
      throw std::invalid_argument("attention backend '" + name + "' is not implemented by this runtime");
  // QSA replaces the dense child in the hybrid wrapper. It has no reachable
  // dense operation, so do not construct an unused dense backend or placeholder.
  if (!(config.hybrid_gdn && config.qsa)) {
    if (!names.is_draft_override && names.prefill != names.decode)
      full = std::make_unique<HybridAttnBackend>(create(names.prefill, context), create(names.decode, context), config);
    else
      full = create(names.prefill, context);
  }
  auto result = attn_backend_wrapper(std::move(full), config, *this, context);
  result->prefill_attention_backend_str = names.prefill;
  result->decode_attention_backend_str = names.decode;
  return result;
}

std::unique_ptr<AttentionBackend> DraftBackendFactory::create(bool decode) const {
  auto selection = selection_;
  selection.is_draft_worker = true;
  const auto names = resolve_attention_backend_strs(selection);
  const auto& name = decode ? names.decode : names.prefill;
  auto backend = registry_.create(name, context_);
  backend->prefill_attention_backend_str = name;
  backend->decode_attention_backend_str = name;
  return backend;
}
std::vector<std::unique_ptr<AttentionBackend>> DraftBackendFactory::create_decode_backends() const {
  std::vector<std::unique_ptr<AttentionBackend>> backends;
  for (std::int64_t step = 0; step + 1 < steps_; ++step)
    backends.push_back(create(true));
  return backends;
}
std::unique_ptr<AttentionBackend> DraftBackendFactory::create_draft_extend_backend() const {
  if (mode_ != "prefill" && mode_ != "decode")
    throw std::invalid_argument("unsupported speculative attention mode: " + mode_);
  return create(mode_ == "decode");
}

}  // namespace qvac_grid
