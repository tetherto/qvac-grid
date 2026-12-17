// NEXTN draft execution for the shared EAGLE worker, eager or under the
// worker's draft/extend CUDA graphs.

#include "qvac_grid/models/glm_moe_dsa/glm_moe_dsa_draft_model.h"

#include "qvac_grid/layers/attention/attention_backend.h"
#include "qvac_grid/layers/attention/dsa_attention_backend.h"
#include "qvac_grid/mem_cache/dsa_kv_pool.h"
#include "qvac_grid/mem_cache/request_to_token_pool.h"
#include "qvac_grid/model_executor/decode_graph_schedule.h"
#include "qvac_grid/model_executor/forward_context.h"
#include "qvac_grid/kernels/package_kernels.h"
#include "qvac_grid/utils/host_tensor.h"

#include <algorithm>
#include <limits>
#include <stdexcept>

namespace qvac_grid {

GlmMoeDsaDraftModel::GlmMoeDsaDraftModel(Load load, Head head, GlmMoeDsaAttentionSettings settings,
    std::shared_ptr<PackageKernels> kernels, at::Device device, std::int64_t hidden_size,
    std::int64_t width, std::optional<DpAttentionConfig> dp, DpHead dp_head)
    : load_(std::move(load)), head_(std::move(head)), settings_(std::move(settings)),
      kernels_(std::move(kernels)), device_(device), hidden_size_(hidden_size), width_(width),
      dp_(std::move(dp)), dp_head_(std::move(dp_head)) {
  if (!load_ || !head_ || !kernels_ || !settings_.runtime || !settings_.runtime->topk ||
      hidden_size_ <= 0 || width_ < 2 || static_cast<bool>(dp_) != static_cast<bool>(dp_head_))
    throw std::invalid_argument("GlmMoeDsa NEXTN draft needs a loader, the target head, the DSA "
                                "runtime and a verify width of at least two");
}

GlmMoeDsaDraftModel::~GlmMoeDsaDraftModel() = default;

void GlmMoeDsaDraftModel::load_weights() {
  if (nextn_) throw std::logic_error("GlmMoeDsa NEXTN weights are already loaded");
  nextn_ = load_();
  load_ = {};
  if (!nextn_) throw std::logic_error("GlmMoeDsa NEXTN loader returned no module");
}

std::int64_t GlmMoeDsaDraftModel::omitted_resident_bytes() const {
  return nextn_ ? nextn_->omitted_resident_bytes() : 0;
}

void GlmMoeDsaDraftModel::set_attention_settings(GlmMoeDsaAttentionSettings settings) {
  if (extend_backend_) throw std::logic_error("GlmMoeDsa NEXTN attention settings precede pool binding");
  if (settings.runtime != settings_.runtime)
    throw std::invalid_argument("GlmMoeDsa NEXTN attention settings must keep the draft's DSA runtime");
  settings_ = std::move(settings);
}

std::unique_ptr<AttentionBackend> GlmMoeDsaDraftModel::make_backend() {
  auto settings = settings_;
  settings.max_queries = std::max(settings.max_queries, graph_request_capacity_ * width_);
  auto backend = make_glm_moe_dsa_attention_backend(settings, *pool_, *requests_, *kernels_);
  // Draft lengths stay on the device (EAGLE v2 overlap): every speculative
  // forward takes DSA's full-context metadata buckets.
  backend->init_cuda_graph_state(graph_request_capacity_, graph_request_capacity_ * width_);
  return backend;
}

void GlmMoeDsaDraftModel::bind_memory_pool(std::shared_ptr<RequestToTokenPool> requests,
                                           std::shared_ptr<DSATokenToKVPool> pool) {
  if (!nextn_ || extend_backend_ || !requests || !pool ||
      requests->req_to_token().device() != device_ ||
      requests->size() > pool->descriptor().max_running_requests ||
      pool->descriptor().layer_ids != std::vector<std::int64_t>{0})
    throw std::invalid_argument("GlmMoeDsa NEXTN binds its profiled one-layer DSA pool once, after loading");
  requests_ = std::move(requests);
  pool_ = std::move(pool);
  settings_.runtime->pool = pool_.get();
  graph_request_capacity_ = aligned_cuda_graph_request_capacity(
      requests_->size(), dp_ ? dp_->topology.attn_tp_size() : 1);
  lengths_.assign(requests_->size() + 1, -1);
  mapped_ = lengths_;
  extend_backend_ = make_backend();
}

std::size_t GlmMoeDsaDraftModel::slot_index(std::int64_t slot) const {
  if (!extend_backend_) throw std::logic_error("GlmMoeDsa NEXTN operation before pool binding");
  if (slot <= 0 || slot > requests_->size())
    throw std::invalid_argument("GlmMoeDsa NEXTN request row exceeds the shared pool");
  return static_cast<std::size_t>(slot);
}

bool GlmMoeDsaDraftModel::begin_sequence(std::int64_t) {
  throw std::invalid_argument("GlmMoeDsa NEXTN requires scheduler-owned external KV placement");
}

void GlmMoeDsaDraftModel::begin_external_sequence(std::int64_t slot, std::int64_t prefix) {
  const auto i = slot_index(slot);
  if (lengths_[i] >= 0 || prefix < 0 || prefix > requests_->max_context_length())
    throw std::invalid_argument("GlmMoeDsa NEXTN row is active or its prefix exceeds the context");
  lengths_[i] = mapped_[i] = prefix;
}

void GlmMoeDsaDraftModel::assign_locations(std::int64_t slot, std::int64_t start,
                                           std::span<const std::int32_t> locations) {
  const auto i = slot_index(slot);
  const auto slots = pool_->get_key_buffer(0).size(0);
  if (lengths_[i] < 0 || start < 0 || start > mapped_[i] ||
      locations.size() > static_cast<std::size_t>(requests_->max_context_length() - start) ||
      std::any_of(locations.begin(), locations.end(), [&](auto v) { return v <= 0 || v >= slots; }))
    throw std::invalid_argument("GlmMoeDsa NEXTN KV placement is not contiguous or exceeds its slots");
  // The target writes req_to_token; the draft reads the same table.
  mapped_[i] = std::max(mapped_[i], start + static_cast<std::int64_t>(locations.size()));
}

bool GlmMoeDsaDraftModel::reserve_sequence(std::int64_t slot, std::int64_t length) {
  const auto i = slot_index(slot);
  if (lengths_[i] < 0 || length < 0)
    throw std::invalid_argument("GlmMoeDsa NEXTN reserve on an inactive row or a negative length");
  return length <= mapped_[i];
}

void GlmMoeDsaDraftModel::truncate_sequence(std::int64_t slot, std::int64_t length) {
  const auto i = slot_index(slot);
  if (lengths_[i] < 0 || length < 0 || length > mapped_[i])
    throw std::invalid_argument("GlmMoeDsa NEXTN truncation exceeds the scheduler placement");
  lengths_[i] = length;
}

void GlmMoeDsaDraftModel::end_sequence(std::int64_t slot) {
  const auto i = slot_index(slot);
  lengths_[i] = mapped_[i] = -1;
}

std::int64_t GlmMoeDsaDraftModel::sequence_length(std::int64_t slot) const {
  return lengths_[slot_index(slot)];
}

SpeculativeDraftOutput GlmMoeDsaDraftModel::forward(ForwardBatch& batch, const at::Tensor& ids,
    const at::Tensor& hidden, AttentionBackend& backend, const at::Tensor& carry,
    const at::Tensor& select) {
  if (!nextn_) throw std::logic_error("GlmMoeDsa NEXTN forward before weight loading");
  if (ids.dim() != 1 || ids.scalar_type() != at::kLong || ids.device() != device_ ||
      hidden.sizes() != at::IntArrayRef({ids.numel(), hidden_size_}) ||
      hidden.scalar_type() != at::kBFloat16 || hidden.device() != device_ ||
      (batch.positions.defined() && batch.positions.numel() != ids.numel()))
    throw std::invalid_argument("GlmMoeDsa NEXTN needs device token ids and aligned BF16 hidden rows");
  ForwardContextScope scope({backend});
  if (dp_step_) return forward_dp(batch, ids, hidden, backend, carry, select);
  batch.input_ids = ids;
  backend.init_forward_metadata_in_graph(batch);
  // index_share_for_mtp_iteration: the NEXTN layer reuses a carried top-k and
  // runs its indexer only without one; otherwise it runs it every forward.
  const bool share = settings_.index_share_for_mtp_iteration;
  at::Tensor topk = share ? carry : at::Tensor();
  auto normalized = nextn_->forward(batch, hidden.contiguous(), topk);
  topk_rows_ = share ? topk : at::Tensor();
  auto chosen = select.defined() ? normalized.index_select(0, select) : normalized;
  topk_last_ = topk_rows_.defined()
      ? (select.defined() ? topk_rows_.index_select(0, select) : topk_rows_) : at::Tensor();
  // Under attention DP (graph capture) the head reads the captured counts.
  return {dp_head_ ? dp_head_(chosen, batch) : head_(chosen), chosen};
}

void GlmMoeDsaDraftModel::set_dp_step(const SpeculativeDpStep* step) {
  if (step && !dp_) throw std::logic_error("GlmMoeDsa NEXTN has no attention DP geometry");
  dp_step_ = step;
}

SpeculativeDraftOutput GlmMoeDsaDraftModel::forward_dp(ForwardBatch& batch, const at::Tensor& ids,
    const at::Tensor& hidden, AttentionBackend& backend, const at::Tensor& carry,
    const at::Tensor& select) {
  // An eager phase on the synchronized round: the batch takes every shard's
  // counts, pads to its MLP-synchronized rows (prepare_mlp_sync_batch), plans
  // its DSA metadata over the padded rows and restores afterwards.
  const auto logical = ids.numel();
  batch.input_ids = ids;
  if (!batch.spec_info) batch.spec_info = std::make_shared<DsaDraftInput>();
  const bool prefill = batch.is_extend_in_batch || batch.forward_mode == ForwardMode::EXTEND;
  if (prefill) {
    ScheduleBatch sync;
    sync.is_extend_in_batch = true;
    sync.global_num_tokens = dp_step_->num_tokens;
    sync.global_num_tokens_for_logprob = dp_step_->num_tokens_for_logprob;
    batch.init_mlp_sync_fields(sync, logical);
  } else {
    batch.init_speculative_mlp_sync_fields(dp_step_->num_tokens, dp_step_->num_tokens_for_logprob, false);
  }
  const bool draft_extend = is_draft_extend_v2(batch.forward_mode);
  // resolve_draft_extend_seq_len_fill_value: width + the unpooled index row.
  const auto fill = draft_extend ? batch.spec_info->num_tokens_per_req() + 1
                                 : backend.get_cuda_graph_seq_len_fill_value();
  batch.prepare_mlp_sync_batch(*dp_, fill, kernels_.get());
  const auto pad = [](const at::Tensor& value, std::int64_t rows, int tail) {
    if (!value.defined() || value.size(0) >= rows) return value;
    auto shape = value.sizes().vec();
    shape.front() = rows - value.size(0);
    return at::cat({value, at::full(shape, tail, value.options())});
  };
  if (draft_extend) {
    auto& spec = static_cast<DsaSpecInput&>(*batch.spec_info);
    spec.num_accept_tokens = pad(spec.num_accept_tokens, batch.batch_size, spec.draft_token_num);
  }
  if (!is_idle(batch.forward_mode)) {
    // Live draft lengths are on the device: full-context DSA metadata, as
    // the single-shard eager phases plan it.
    batch.can_run_decode_cuda_graph = !prefill;
    backend.init_forward_metadata(batch);
  }
  const bool share = settings_.index_share_for_mtp_iteration;
  const auto rows = batch.num_tokens();
  at::Tensor topk = share ? pad(carry, rows, -1) : at::Tensor();
  auto normalized = nextn_->forward(batch, pad(hidden.contiguous(), rows, 0).contiguous(), topk);
  auto real = normalized.narrow(0, 0, logical);
  topk_rows_ = share && topk.defined() ? topk.narrow(0, 0, logical) : at::Tensor();
  auto chosen = select.defined() ? real.index_select(0, select) : real;
  topk_last_ = topk_rows_.defined()
      ? (select.defined() ? topk_rows_.index_select(0, select) : topk_rows_) : at::Tensor();
  // The eager draft extend projects its whole window, then selects the
  // accepted rows (the graph bakes one row per request into its counts).
  auto logits = dp_head_(draft_extend ? real : chosen, batch);
  if (draft_extend) logits = logits.index_select(0, select);
  LogitsProcessorOutput restored;
  batch.post_forward_mlp_sync_batch(restored);
  return {logits, chosen};
}

void GlmMoeDsaDraftModel::forward_idle(ForwardMode phase, std::int64_t width, AttentionBackend& backend) {
  if (!dp_step_) throw std::logic_error("GlmMoeDsa NEXTN idle phase needs a synchronized DP round");
  auto b = ForwardBatch::init_new(ScheduleBatch{}, device_);
  b.is_extend_in_batch = phase == ForwardMode::EXTEND;
  auto spec = std::make_shared<DsaDraftInput>();
  spec->draft_token_num = width;
  b.spec_info = std::move(spec);
  auto hidden = at::empty({0, hidden_size_}, b.input_ids.options().dtype(at::kBFloat16));
  // Padding replaces b.input_ids: keep an owning handle to the logical ids.
  const auto ids = b.input_ids;
  (void)forward(b, ids, hidden, backend);
}

SpeculativeDraftOutput GlmMoeDsaDraftModel::prefill(const at::Tensor& ids, const at::Tensor& positions,
    const at::Tensor& hidden, std::int64_t slot) {
  const std::int64_t start = lengths_[slot_index(slot)];
  if (ids.numel() > std::numeric_limits<std::int32_t>::max())
    throw std::invalid_argument("GlmMoeDsa NEXTN prefill exceeds int32 rows");
  const std::int32_t count = static_cast<std::int32_t>(ids.numel());
  return prefill_batch(ids, positions, hidden, {&slot, 1}, {&start, 1}, {&count, 1});
}

SpeculativeDraftOutput GlmMoeDsaDraftModel::prefill_batch(const at::Tensor& ids,
    const at::Tensor& positions, const at::Tensor& hidden, std::span<const std::int64_t> slots,
    std::span<const std::int64_t> starts, std::span<const std::int32_t> counts,
    const at::Tensor& input_embeds) {
  if (slots.empty() || slots.size() != starts.size() || slots.size() != counts.size() ||
      ids.dim() != 1 || positions.sizes() != ids.sizes() || positions.scalar_type() != at::kLong ||
      positions.device() != device_)
    throw std::invalid_argument("GlmMoeDsa NEXTN prefill needs packed request-major tokens and positions");
  if (input_embeds.defined())
    throw std::invalid_argument("GlmMoeDsaForCausalLM is text-only: the NEXTN prefill takes token ids");
  ScheduleBatch sb;
  sb.forward_mode = ForwardMode::EXTEND;
  sb.req_pool_indices.assign(slots.begin(), slots.end());
  sb.extend_seq_lens = std::vector<std::int32_t>(counts.begin(), counts.end());
  sb.extend_prefix_lens = std::vector<std::int32_t>{};
  std::int64_t total = 0;
  std::vector<std::int64_t> selected;
  for (std::size_t i = 0; i < slots.size(); ++i) {
    const auto row = slot_index(slots[i]);
    if (lengths_[row] != starts[i] || starts[i] < 0 || counts[i] <= 0 ||
        starts[i] > std::numeric_limits<std::int32_t>::max() ||
        !reserve_sequence(slots[i], starts[i] + counts[i]))
      throw std::invalid_argument("GlmMoeDsa NEXTN prefill is unplaced or discontinuous");
    sb.seq_lens.push_back(starts[i] + counts[i]);
    sb.extend_prefix_lens->push_back(static_cast<std::int32_t>(starts[i]));
    total += counts[i];
    selected.push_back(total - 1);
  }
  if (total != ids.numel())
    throw std::invalid_argument("GlmMoeDsa NEXTN packed prefill count differs from its token rows");
  sb.input_ids.assign(total, 0);
  sb.out_cache_loc.assign(total, 0);
  auto b = ForwardBatch::init_new(sb, device_);
  b.input_ids = ids;
  b.positions = positions;
  const auto last = host_tensor(selected, at::kLong, device_);
  auto rows = at::repeat_interleave(b.req_pool_indices, b.extend_seq_lens, 0, total);
  b.out_cache_loc = requests_->req_to_token().index({rows.to(at::kLong), positions}).to(at::kLong);
  // Under attention DP the forward plans the padded batch.
  if (!dp_step_) extend_backend_->init_forward_metadata(b);
  auto output = forward(b, ids, hidden, *extend_backend_, {}, last);
  for (std::size_t i = 0; i < slots.size(); ++i) lengths_[slots[i]] = starts[i] + counts[i];
  return output;
}

SpeculativeDraftOutput GlmMoeDsaDraftModel::decode(const at::Tensor&, const at::Tensor&,
    const at::Tensor&, std::int64_t, bool) {
  throw std::logic_error("GlmMoeDsa NEXTN drafts through the shared EAGLE chain (draft_graph)");
}
SpeculativeDraftOutput GlmMoeDsaDraftModel::decode_batch(const at::Tensor&, const at::Tensor&,
    const at::Tensor&, const at::Tensor&) {
  throw std::logic_error("GlmMoeDsa NEXTN drafts through the shared EAGLE chain (draft_graph)");
}
SpeculativeDraftOutput GlmMoeDsaDraftModel::decode_graph(const at::Tensor&, const at::Tensor&,
    const at::Tensor&, const at::Tensor&, const SpeculativeStepState*) {
  throw std::logic_error("GlmMoeDsa NEXTN drafts through the shared EAGLE chain (draft_graph)");
}

ForwardBatch GlmMoeDsaDraftModel::graph_batch(ForwardMode mode, const at::Tensor& pos,
    const at::Tensor& slots, const at::Tensor& select) const {
  if (!extend_backend_) throw std::logic_error("GlmMoeDsa NEXTN graph batch before pool binding");
  const bool extend = is_draft_extend_v2(mode);
  const auto n = slots.numel(), width = extend ? width_ : 1;
  if ((!is_decode(mode) && !extend) || slots.dim() != 1 || n <= 0 || n > graph_request_capacity_ ||
      (slots.scalar_type() != at::kInt && slots.scalar_type() != at::kLong) || slots.device() != device_ ||
      pos.sizes() != at::IntArrayRef({n * width}) || pos.scalar_type() != at::kLong ||
      pos.device() != device_ ||
      (extend && (!select.defined() || select.sizes() != at::IntArrayRef({n}) ||
                  select.scalar_type() != at::kLong || select.device() != device_)))
    throw std::invalid_argument("GlmMoeDsa NEXTN graph input shape, mode or device is unsupported");
  ForwardBatch b;
  b.forward_mode = mode;
  b.device = device_;
  b.batch_size = n;
  b.input_ids = at::zeros_like(pos);
  b.positions = pos;
  b.req_pool_indices = slots.to(at::kLong);
  b.seq_lens = (pos.view({n, width}).select(1, width - 1) + 1).to(at::kInt);
  // Host copies describe capture padding only; full-context tables and every
  // live length come from the device tensors.
  b.req_pool_indices_cpu.assign(n, 0);
  b.seq_lens_cpu.assign(n, width);
  b.can_run_decode_cuda_graph = true;
  auto rows = at::repeat_interleave(b.req_pool_indices, width, 0);
  b.out_cache_loc = requests_->req_to_token().index({rows, pos}).to(at::kLong);
  if (extend) {
    auto spec = std::make_shared<DsaDraftInput>();
    spec->draft_token_num = width;
    spec->num_accept_tokens = (select.remainder(width) + 1).to(at::kInt);
    b.spec_info = std::move(spec);
  }
  return b;
}

AttentionBackend& GlmMoeDsaDraftModel::draft_attention_backend(std::size_t step, std::size_t drafts) {
  if (!extend_backend_) throw std::logic_error("GlmMoeDsa NEXTN backend before pool binding");
  if (drafts < 2 || drafts + 1 != static_cast<std::size_t>(width_) || step >= drafts - 1)
    throw std::invalid_argument("GlmMoeDsa NEXTN draft steps differ from the reserved speculative width");
  // NativeSparseAttnMultiStepBackend: one backend per draft step.
  while (decode_backends_.size() < drafts - 1) decode_backends_.push_back(make_backend());
  return *decode_backends_[step];
}

AttentionBackend& GlmMoeDsaDraftModel::draft_extend_attention_backend() {
  if (!extend_backend_) throw std::logic_error("GlmMoeDsa NEXTN backend before pool binding");
  return *extend_backend_;
}

at::Tensor GlmMoeDsaDraftModel::draft_graph(const at::Tensor& seed, const at::Tensor& positions,
    const at::Tensor& hidden, const at::Tensor& slots, const SpeculativeStepState& carry,
    std::size_t drafts, std::span<ForwardBatch> batches) {
  const auto n = slots.numel();
  if (drafts < 1 || drafts + 1 != static_cast<std::size_t>(width_) || batches.size() != drafts - 1 ||
      seed.sizes() != at::IntArrayRef({n}) || seed.scalar_type() != at::kLong ||
      seed.device() != device_ ||
      positions.sizes() != at::IntArrayRef({static_cast<std::int64_t>(drafts - 1) * n}) ||
      carry.size() > 1)
    throw std::invalid_argument("GlmMoeDsa NEXTN chain needs a top-k-one seed and per-step metadata");
  auto chain = at::empty({n, static_cast<std::int64_t>(drafts)}, seed.options());
  chain.select(1, 0).copy_(seed);
  auto current = seed;
  auto states = hidden;
  auto reused = carry.empty() ? at::Tensor() : carry.front();
  for (std::size_t step = 0; step + 1 < drafts; ++step) {
    auto& b = batches[step];
    b.positions = positions.narrow(0, static_cast<std::int64_t>(step) * n, n);
    auto output = forward(b, current, states, draft_attention_backend(step, drafts), reused);
    // index_share_for_mtp_iteration without a seed: the first step's top-k
    // serves the remaining steps.
    if (!reused.defined()) reused = topk_rows_;
    current = output.logits.argmax(-1).to(at::kLong);
    states = output.hidden_states;
    chain.select(1, static_cast<std::int64_t>(step) + 1).copy_(current);
  }
  return chain.reshape({-1});
}

SpeculativeStepState GlmMoeDsaDraftModel::step_state() const {
  return topk_last_.defined() ? SpeculativeStepState{topk_last_} : SpeculativeStepState{};
}

SpeculativeStepState GlmMoeDsaDraftModel::step_state_rows() const {
  return topk_rows_.defined() ? SpeculativeStepState{topk_rows_} : SpeculativeStepState{};
}

SpeculativeDraftOutput GlmMoeDsaDraftModel::extend_graph(const at::Tensor& ids,
    const at::Tensor& positions, const at::Tensor& hidden, const at::Tensor& slots,
    const at::Tensor& select, ForwardBatch& batch) {
  if (!is_draft_extend_v2(batch.forward_mode) || batch.batch_size != slots.numel() ||
      positions.sizes() != ids.sizes() || select.sizes() != slots.sizes() ||
      ids.numel() != batch.batch_size * width_)
    throw std::invalid_argument("GlmMoeDsa NEXTN draft extend needs a fixed-width verified window");
  batch.positions = positions;
  return forward(batch, ids, hidden, draft_extend_attention_backend(), {}, select);
}

}  // namespace qvac_grid
