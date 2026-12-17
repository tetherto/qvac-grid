#include "qvac_grid/layers/attention/attention_backend.h"
#include "qvac_grid/layers/radix_attention.h"
#include "qvac_grid/layers/attention/paged_attention_backend.h"
#include "qvac_grid/mem_cache/mamba_state_pool.h"

namespace qvac_grid {
void MambaAttnBackendBase::bind_state_pool(const PackageKernels& kernels, MambaStatePool& pool) {
  state_kernels_ = &kernels;
  state_pool_ = &pool;
}
void MambaAttnBackendBase::set_forward_state_slots(ForwardStateSlots slots) {
  state_slots_ = std::move(slots);
}
ForwardStateSlots MambaAttnBackendBase::forward_state_slots(
    std::int64_t count, const at::Tensor& track_ids) const {
  TORCH_CHECK(state_slots_, "no forward has prepared its state slots");
  at::Tensor track;
  if (track_ids.defined()) {
    TORCH_CHECK(state_slots_->track.defined(),
        "the forward was prepared without the checkpoint slots its commit writes");
    track = state_slots_->track.slice(0, 0, count);
  }
  return {state_slots_->working.slice(0, 0, count), track,
      state_slots_->ring.defined() ? state_slots_->ring.slice(0, 0, count) : at::Tensor{}};
}
const PackageKernels& MambaAttnBackendBase::state_kernels() const {
  TORCH_CHECK(state_kernels_, "recurrent backend has no bound kernel package");
  return *state_kernels_;
}
MambaStatePool& MambaAttnBackendBase::state_pool() const {
  TORCH_CHECK(state_pool_, "recurrent backend has no bound state pool");
  return *state_pool_;
}
bool MambaAttnBackendBase::replayssm_request_ring() const {
  return state_pool_ && state_pool_->replayssm_spec_reserved();
}

std::unique_ptr<PagedAttentionPlan> AttentionBackend::create_plan(bool) {
  unsupported("speculative paged attention plan");
}

at::Tensor AttentionBackend::forward(const at::Tensor& q, const at::Tensor& k,
    const at::Tensor& v, const RadixAttention& layer, ForwardBatch& batch,
    bool save_kv_cache, const AttentionForwardArgs* args) {
  if (is_idle(batch.forward_mode))
    return at::empty({q.size(0), layer.tp_q_head_num * layer.v_head_dim}, q.options());
  if (is_decode(batch.forward_mode))
    return forward_decode(q, k, v, layer, batch, save_kv_cache, args);
  return forward_extend(q, k, v, layer, batch, save_kv_cache, args);
}

}  // namespace qvac_grid
