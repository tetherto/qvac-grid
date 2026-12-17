#include "qvac_grid/layers/attention/gdn_attn_backend.h"
#include "qvac_grid/layers/attention/attention_registry.h"
#include "qvac_grid/layers/attention/gdn_backend_core.h"

#include <algorithm>

namespace qvac_grid {
namespace {
struct GDNVerifyMetadata final : AttentionMetadata {
  GatedDeltaBatch batch;
  at::Tensor track_indices;
};
}
at::Tensor GDNAttnBackend::verify_scratch_rows(std::int64_t batch_size,
                                               const at::TensorOptions& options) const {
  // Verify row i owns scratch row i; rows past the request capacity clamp
  // onto the capacity row, which must then exist.
  if (has_state_pool() && state_pool().speculative_reserved())
    TORCH_CHECK(std::min(batch_size - 1, request_capacity_) < state_pool().speculative_rows(),
        "recurrent verify batch of ", batch_size, " rows exceeds the ",
        state_pool().speculative_rows(), " speculative scratch rows");
  return at::arange(batch_size, options).clamp_max(request_capacity_);
}
void GDNAttnBackend::init_forward_metadata_out_graph(ForwardBatch& batch, bool capture) {
  const auto width = batch.spec_info ? batch.spec_info->uniform_verify_tokens() : 0;
  if ((!capture && !batch.can_run_decode_cuda_graph) || !is_target_verify(batch.forward_mode) || width <= 0)
    return;
  TORCH_CHECK(resolve_state_ && request_capacity_ > 0,
      "recurrent verify capture requires the runner's state resolver and capacity");
  auto slots = resolve_state_(batch.req_pool_indices);
  auto& saved = verify_graph_metadata_[{batch.batch_size, width}];
  if (!saved) {
    auto metadata = std::make_shared<GDNVerifyMetadata>();
    metadata->batch = GatedDeltaBatch::target_verify_step(at::empty_like(slots), width,
        verify_scratch_rows(batch.batch_size, slots.options()));
    metadata->batch.backend = this;
    saved = std::move(metadata);
  }
  const auto metadata = std::static_pointer_cast<GDNVerifyMetadata>(saved);
  const auto live_rows = batch.global_num_token_non_padded_cpu.value_or(batch.num_tokens()) / width;
  TORCH_CHECK(live_rows >= 0 && live_rows <= batch.batch_size,
      "uniform recurrent verify has invalid unpadded rows");
  metadata->batch.cache_indices.copy_(slots);
  metadata->batch.cache_indices.slice(0, live_rows).fill_(-1);
  if (replayssm_request_ring()) {
    // The ReplaySSM ring indices: the request rows, padding rows -1.
    auto& ring = metadata->batch.replay_indices;
    if (!ring.defined()) ring = at::empty_like(metadata->batch.cache_indices);
    ring.copy_(batch.req_pool_indices.slice(0, 0, batch.batch_size));
    ring.slice(0, live_rows).fill_(-1);
  }
  metadata->batch.query_start_loc.copy_(
      (at::arange(batch.batch_size + 1, slots.options()) * width).clamp_max(live_rows * width));
  if (batch.mamba_track_indices.defined()) {
    if (!metadata->track_indices.defined()) metadata->track_indices = at::empty_like(batch.mamba_track_indices);
    metadata->track_indices.copy_(batch.mamba_track_indices);
  }
  forward_metadata = saved;
  set_forward_state_slots({metadata->batch.cache_indices, metadata->track_indices,
                           metadata->batch.replay_indices});
}
void GDNAttnBackend::init_forward_metadata_in_graph(ForwardBatch& batch) {
  const auto width = batch.spec_info ? batch.spec_info->uniform_verify_tokens() : 0;
  if (!is_target_verify(batch.forward_mode) || width == 0) return;
  TORCH_CHECK(width > 0 && batch.num_tokens() == batch.batch_size * width,
      "uniform recurrent verify requires one complete block per request");
  // Graph metadata is refreshed in-place before replay; capture consumes those
  // same buffers.
  if (batch.can_run_decode_cuda_graph) {
    TORCH_CHECK(verify_graph_metadata_.contains({batch.batch_size, width}),
        "recurrent verify graph metadata was not staged before capture");
    return;
  }
  TORCH_CHECK(resolve_state_ && request_capacity_ > 0,
      "recurrent verify requires the runner's state resolver and capacity");
  auto slots = resolve_state_(batch.req_pool_indices);
  TORCH_CHECK(slots.dim() == 1 && slots.numel() == batch.batch_size &&
      slots.device() == batch.input_ids.device() && slots.scalar_type() == at::kInt,
      "recurrent verify requires int32 working slots on the input device");
  auto metadata = std::make_shared<GDNVerifyMetadata>();
  metadata->batch = GatedDeltaBatch::target_verify_step(slots, width,
      verify_scratch_rows(batch.batch_size, slots.options()));
  metadata->batch.backend = this;
  // A request-scoped ReplaySSM ring is indexed by the forward's request rows.
  if (replayssm_request_ring())
    metadata->batch.replay_indices =
        batch.req_pool_indices.slice(0, 0, batch.batch_size).to(at::kInt);
  // Ordinary DFlash decode supplies no track indices. Preserve that absence;
  // a checkpoint destination is already a physical slot in the native pool.
  set_forward_state_slots({slots, batch.mamba_track_indices, metadata->batch.replay_indices});
  metadata->track_indices = batch.mamba_track_indices;
  forward_metadata = std::move(metadata);
}
const GatedDeltaBatch& GDNAttnBackend::verify_metadata() const {
  const auto metadata = std::dynamic_pointer_cast<GDNVerifyMetadata>(forward_metadata);
  TORCH_CHECK(metadata, "recurrent verify metadata has not been prepared");
  return metadata->batch;
}
void register_gdn_attention_backend(AttentionBackendRegistry& registry) {
  registry.register_backend("gdn", [](const AttentionBackendContext& context) {
    const auto& p = context.get<GDNAttentionBackendParameters>("gdn");
    if (!p.kernels) return std::make_unique<GDNAttnBackend>();
    return std::make_unique<GDNAttnBackend>(
        std::make_unique<GDNKernelDispatcher>(*p.kernels, p.backends, p.geometry));
  });
}
at::Tensor GDNAttnBackend::forward_decode(const at::Tensor& q, const at::Tensor&,
    const at::Tensor&, const RadixAttention&, ForwardBatch&, bool,
    const AttentionForwardArgs* raw) {
  const auto* args = dynamic_cast<const GDNForwardArgs*>(raw);
  if (!args) throw std::invalid_argument("GDN attention requires layer and recurrent metadata");
  const auto& layer = args->layer;
  auto result = GDNBackendCore(layer.kernels_, layer.config_, layer.conv_weight_,
      layer.a_log_, layer.dt_bias_).forward_core(dispatcher_ ? *dispatcher_ : layer.dispatcher_, &layer.tuning_,
      q, args->ba, args->batch, layer.layer_state(args->pool, args->batch.target_verify),
      {.strided_verify_qkv = true});
  args->z = result.z;
  return result.core;
}
at::Tensor GDNAttnBackend::forward_extend(const at::Tensor& q, const at::Tensor& k,
    const at::Tensor& v, const RadixAttention& layer, ForwardBatch& batch, bool save,
    const AttentionForwardArgs* raw) {
  return forward_decode(q, k, v, layer, batch, save, raw);
}

}  // namespace qvac_grid
