#pragma once

#include <ATen/ATen.h>
#include "qvac_grid/managers/cache_controller.h"
#include "qvac_grid/layers/attention/gdn_replayssm_ring.h"
#include "qvac_grid/layers/attention/gdn_verify_tuples.h"
#include "qvac_grid/layers/attention/kda_replayssm_ring.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <set>
#include <span>
#include <vector>

namespace qvac_grid {

struct MambaStateBufferInfo;

// KDA's token-major convolution window and FP32 recurrent matrix. Dimensions
// come from a model's configuration, independently of its architecture name.
struct KDAStateDescriptor {
  std::int64_t convolution_width, convolution_length;
  std::int64_t value_heads, value_dimension, key_dimension;
  at::ScalarType convolution_dtype = at::kBFloat16;
  at::ScalarType temporal_dtype = at::kFloat;
};

struct MambaStateAllocation {
  std::int64_t slot = -1;
  std::uint64_t generation = 0;

  bool operator==(const MambaStateAllocation&) const = default;
};

// Slot-granular active-state pool for linear attention and its per-request
// sibling state. Slot zero is permanently reserved as the harmless CUDA-graph
// padding target.
class MambaStatePool final {
 public:
  MambaStatePool(std::int64_t capacity, at::Device device);

  MambaStatePool(const MambaStatePool&) = delete;
  MambaStatePool& operator=(const MambaStatePool&) = delete;
  MambaStatePool(MambaStatePool&&) = delete;
  MambaStatePool& operator=(MambaStatePool&&) = delete;

  void register_layer_transfer_counter(LayerDoneCounter* counter,
                                       std::vector<int> state_layers,
                                       std::vector<int> side_layers = {});
  void capture_layer_wait(std::size_t state_layer) const;
  const LayerTransferBinding& layer_transfer_binding() const { return state_transfer_; }
  // Checkpoints only, never speculative intermediate storage. Returned tensors
  // alias and retain pool storage.
  [[nodiscard]] MambaStateBufferInfo get_device_buffer_info() const;

  void reserve_kda_layers(std::int64_t layers, const KDAStateDescriptor& descriptor);
  std::size_t register_kda_layer(const KDAStateDescriptor& descriptor);
  [[nodiscard]] const at::Tensor& kda_convolution_state(std::size_t layer) const;
  [[nodiscard]] const at::Tensor& kda_temporal_state(std::size_t layer) const;

  // Reserve layer-major backing tensors before model construction.  Layer
  // registration then returns slot-major views into these tensors, preserving
  // the existing layer API while allowing speculative state movement to be
  // issued once across every layer.
  void reserve_gdn_layers(
      std::int64_t layers, std::int64_t conv_width,
      std::int64_t conv_window, std::int64_t value_heads,
      std::int64_t value_dimension, std::int64_t key_dimension,
      at::ScalarType conv_dtype = at::kBFloat16,
      at::ScalarType temporal_dtype = at::kFloat);
  void reserve_ple_layers(
      std::int64_t layers, std::int64_t conv_width,
      std::int64_t conv_window,
      at::ScalarType dtype = at::kBFloat16);

  std::size_t register_gdn_layer(
      std::int64_t conv_width, std::int64_t conv_window,
      std::int64_t value_heads, std::int64_t value_dimension,
      std::int64_t key_dimension,
      at::ScalarType conv_dtype = at::kBFloat16,
      at::ScalarType temporal_dtype = at::kFloat);
  std::size_t register_ple_layer(
      std::int64_t conv_width, std::int64_t conv_window,
      std::int64_t eos_token_id,
      at::ScalarType dtype = at::kBFloat16);

  // Speculative state for TARGET_VERIFY: the state after each verified token,
  // indexed by verify row (not by slot). GDN keeps per-step SSM states and
  // deduplicated per-step convolution windows; PLE keeps deduplicated per-step
  // short-convolution windows. KDA uses dense [rows, steps, window, channels]
  // windows, including chains. After acceptance the step at accept_len - 1 is
  // scattered into the request's slot.
  // topk=-1 denotes an irregular tree, independently of corpus BFS breadth.
  // intermediate_temporal=false skips the per-step SSM states (under
  // --enable-linear-replayssm-spec the ring owns rollback); the convolution
  // windows stay.
  void reserve_speculative(std::int64_t rows, std::int64_t steps,
                           std::int64_t topk = 1,
                           bool intermediate_temporal = true);
  // ReplaySSM spec-verify ring for every GDN layer, after reserve_speculative:
  // `rows` request rows (the speculative rows), `cache_len` positions (a power
  // of two, at least 16 and at least `draft_tokens`, the widest verify window),
  // `key_heads` rank-local key heads. Cursors start at zero.
  void reserve_replayssm_spec(std::int64_t rows, std::int64_t cache_len,
                              std::int64_t key_heads, std::int64_t draft_tokens);
  [[nodiscard]] bool replayssm_spec_reserved() const noexcept {
    return replayssm_d_.defined();
  }
  // The lossless GDN tuple verify (gdn_verify_tuples.h) in place of the
  // per-step SSM snapshots, after reserve_speculative(rows, steps, 1,
  // /*intermediate_temporal=*/false): FP32 u [L, rows, steps, HV, V],
  // k [L, rows, steps, HV, K] and g [L, rows, steps, HV] for every GDN layer.
  // A linear draft chain only; not with KDA layers or the ReplaySSM ring.
  void reserve_verify_tuples();
  [[nodiscard]] bool verify_tuples_reserved() const noexcept {
    return verify_tuples_.defined();
  }
  [[nodiscard]] const GDNVerifyTuples& packed_gdn_verify_tuples() const noexcept {
    return verify_tuples_;
  }
  [[nodiscard]] GDNVerifyTuples gdn_verify_tuples(std::size_t layer) const;
  [[nodiscard]] const KDAReplaySSMRing& kda_spec_ring() const noexcept { return kda_ring_; }
  // Packed over layers ([layers, rows, ...]) or one layer's views.
  [[nodiscard]] GDNReplaySSMRing replayssm_spec_ring() const;
  [[nodiscard]] GDNReplaySSMRing replayssm_spec_ring(std::size_t layer) const;
  // A request row starting a new request restarts its cursors, on the current
  // stream. No-op without the ring.
  void reset_replayssm_spec_row(std::int64_t row);
  [[nodiscard]] bool speculative_reserved() const noexcept {
    return speculative_steps_ > 0;
  }
  [[nodiscard]] std::int64_t speculative_rows() const noexcept {
    return speculative_rows_;
  }
  [[nodiscard]] std::int64_t speculative_steps() const noexcept {
    return speculative_steps_;
  }
  // Per layer: [rows, steps, value_heads, value_dim, key_dim].
  [[nodiscard]] at::Tensor gdn_intermediate_temporal(std::size_t layer) const;
  // Per layer, views over the deduplicated windows: [rows, steps, width,
  // window], step t reading columns t .. t + window - 1. For KDA the last
  // two axes are [window, channels] and every step has separate storage.
  [[nodiscard]] at::Tensor gdn_intermediate_convolution_windows(
      std::size_t layer) const;
  // Per layer, the deduplicated storage itself: [rows, width, steps +
  // window - 1].
  [[nodiscard]] at::Tensor ple_intermediate_convolution(
      std::size_t layer) const;
  // All layers, for the commit scatter.
  [[nodiscard]] const at::Tensor& packed_gdn_convolution() const noexcept {
    return packed_gdn_convolution_;
  }
  [[nodiscard]] const at::Tensor& packed_gdn_temporal() const noexcept {
    return packed_gdn_temporal_;
  }
  [[nodiscard]] const at::Tensor& packed_ple_convolution() const noexcept {
    return packed_ple_convolution_;
  }
  [[nodiscard]] const at::Tensor& packed_gdn_intermediate_temporal()
      const noexcept {
    return speculative_gdn_temporal_;
  }
  [[nodiscard]] at::Tensor packed_gdn_intermediate_convolution_windows() const;
  // Pinned convolution scatter metadata, owned by the pool whose fixed
  // allocations it describes. Constructed before capture, reused at commit.
  [[nodiscard]] const at::Tensor& speculative_convolution_scatter_metadata() const;
  [[nodiscard]] at::Tensor packed_ple_intermediate_convolution_windows() const;
  // The same descriptor for the PLE short-convolution windows (undefined
  // without PLE layers).
  [[nodiscard]] const at::Tensor& speculative_ple_convolution_scatter_metadata() const;
  // PLE n-gram state on the device: int64 [slots, C] context of each recurrent
  // slot and its per-step verify snapshots [rows, steps, C]. The PLE layer that
  // owns both binds them; commit scatters step -> slot.
  void bind_ngram_context(at::Tensor context, at::Tensor intermediate);
  [[nodiscard]] const at::Tensor& ngram_context() const noexcept { return ngram_context_; }
  [[nodiscard]] const at::Tensor& ngram_intermediate_context() const noexcept {
    return ngram_intermediate_context_;
  }

  [[nodiscard]] std::optional<MambaStateAllocation> allocate();
  // Take ownership of a slot another allocator chose (the prefix cache's
  // working slot), keeping its state.
  [[nodiscard]] MambaStateAllocation adopt(std::int64_t slot);
  // Give an adopted slot back without clearing it: its state may stay in
  // the prefix cache.
  void disown(const MambaStateAllocation& allocation);
  [[nodiscard]] std::optional<MambaStateAllocation> fork(
      const MambaStateAllocation& source);
  void copy(const MambaStateAllocation& source,
            const MambaStateAllocation& target);
  // Copy and clear for slots the prefix cache owns (HybridPrefixCache
  // allocates them, not this pool's free list): every layer's GDN and PLE
  // state, and the PLE n-gram history (cleared to the EOS token).
  void copy_slot(std::int64_t source, std::int64_t target);
  void clear_slot(std::int64_t slot);
  // CUDA-graph padding uses slot zero without making it allocatable.
  void reset_padding_slot();
  // The host-side state (PLE n-gram histories) of slot `source` into
  // `target`, slots the prefix cache owns.
  void copy_host_slot(std::int64_t source, std::int64_t target);
  void copy_host_state(const MambaStateAllocation& source,
                       const MambaStateAllocation& target);
  // Copies every layer's state between batched slot index tensors. When
  // source/destination sets are disjoint (e.g. live-to-checkpoint slots),
  // bound the temporal gather scratch.
  // The default retains snapshot semantics for overlapping sets.
  void copy_device_slots(const at::Tensor& source_indices,
                         const at::Tensor& target_indices,
                         bool disjoint = false);
  void release(const MambaStateAllocation& allocation);
  void clear();

  [[nodiscard]] bool active(
      const MambaStateAllocation& allocation) const noexcept;
  [[nodiscard]] bool slot_active(std::int64_t slot) const noexcept;

  [[nodiscard]] const at::Tensor& gdn_convolution_state(
      std::size_t layer) const;
  [[nodiscard]] const at::Tensor& gdn_temporal_state(
      std::size_t layer) const;
  [[nodiscard]] const at::Tensor& ple_convolution_state(
      std::size_t layer) const;
  // Each slot's PLE n-gram context. The PLE plans its lookups on the host, so
  // this registered slot state is host-resident; HiCache moves it with the
  // slot's checkpoint.
  [[nodiscard]] std::span<std::array<std::int64_t, 2>> ple_histories(
      std::size_t layer);
  [[nodiscard]] std::span<const std::array<std::int64_t, 2>> ple_histories(
      std::size_t layer) const;

  [[nodiscard]] std::int64_t capacity() const noexcept { return capacity_; }
  [[nodiscard]] std::int64_t slot_count() const noexcept {
    return capacity_ + 1;
  }
  [[nodiscard]] std::int64_t available() const noexcept {
    return static_cast<std::int64_t>(free_slots_.size());
  }
  [[nodiscard]] std::int64_t used() const noexcept {
    return capacity_ - available();
  }
  [[nodiscard]] std::size_t gdn_layer_count() const noexcept {
    return gdn_layers_.size();
  }
  [[nodiscard]] std::size_t ple_layer_count() const noexcept {
    return ple_layers_.size();
  }
  [[nodiscard]] const at::Device& device() const noexcept { return device_; }

 private:
  LayerTransferBinding state_transfer_, side_transfer_;
  struct GdnLayerStorage {
    at::Tensor convolution;
    at::Tensor temporal;
  };

  struct PleLayerStorage {
    at::Tensor convolution;
    std::int64_t eos_token_id = 0;
    at::Tensor histories;  // CPU int64 [slots, 2]
    std::span<std::array<std::int64_t, 2>> history_rows() const;
  };

  void validate_active(const MambaStateAllocation& allocation) const;
  [[nodiscard]] const GdnLayerStorage& gdn_layer(std::size_t index) const;
  [[nodiscard]] const PleLayerStorage& ple_layer(std::size_t index) const;
  [[nodiscard]] PleLayerStorage& ple_layer(std::size_t index);

  std::int64_t capacity_;
  at::Device device_;
  std::set<std::int64_t> free_slots_;
  std::vector<std::uint64_t> generations_;
  std::vector<bool> active_;
  at::Tensor packed_gdn_convolution_;
  at::Tensor packed_gdn_temporal_;
  at::Tensor packed_ple_convolution_;
  std::vector<GdnLayerStorage> gdn_layers_;
  std::vector<PleLayerStorage> ple_layers_;
  std::int64_t speculative_rows_ = 0;
  std::int64_t speculative_steps_ = 0;
  std::int64_t speculative_topk_ = 1;
  at::Tensor speculative_gdn_temporal_;     // [L, rows, steps, HV, V, K]
  GDNVerifyTuples verify_tuples_;           // or the tuples standing in for it
  // topk 1: [L, rows, width, steps + w - 1]; tree: [L, rows, steps, width, w].
  at::Tensor speculative_gdn_convolution_;
  at::Tensor speculative_convolution_scatter_metadata_;
  at::Tensor speculative_ple_convolution_;  // [Lp, rows, width, steps + w - 1]
  at::Tensor speculative_ple_convolution_scatter_metadata_;
  at::Tensor ngram_context_, ngram_intermediate_context_;
  // ReplaySSM spec-verify ring (all layers) and its request cursors.
  KDAReplaySSMRing kda_ring_;
  at::Tensor replayssm_d_, replayssm_k_, replayssm_g_, replayssm_d_low_, replayssm_k_low_;
  at::Tensor replayssm_write_pos_, replayssm_cache_base_, replayssm_is_flush_;
  bool kda_layout_ = false;
};

}  // namespace qvac_grid
