#include "qvac_grid/mem_cache/mamba_state_pool.h"
#include "qvac_grid/utils/host_tensor.h"
#include "qvac_grid/model_executor/hicache_graph_events.h"
#include "qvac_grid/mem_cache/host_pool_payload.h"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace qvac_grid {
namespace {

std::int64_t require_positive(std::int64_t value, const char* name) {
  if (value <= 0) {
    throw std::invalid_argument(std::string(name) + " must be positive");
  }
  return value;
}

void copy_temporal_slots(at::Tensor& temporal, std::int64_t slot_axis,
                         const at::Tensor& source, const at::Tensor& target,
                         bool disjoint) {
  if (temporal.numel() == 0) return;
  // Cap each gather at 64 MiB, or one whole slot if larger. Sizes are metadata
  // only, including in capture.
  constexpr std::int64_t chunk_bytes = 64 * 1024 * 1024;
  const auto slot_bytes = static_cast<std::int64_t>(temporal.element_size()) *
                         (temporal.numel() / temporal.size(slot_axis));
  const auto step = disjoint ? std::max<std::int64_t>(1, chunk_bytes / slot_bytes)
                             : target.numel();
  for (std::int64_t start = 0; start < target.numel(); start += step) {
    const auto count = std::min(step, target.numel() - start);
    temporal.index_copy_(slot_axis, target.narrow(0, start, count),
                         temporal.index_select(slot_axis, source.narrow(0, start, count)));
  }
}

}  // namespace

MambaStatePool::MambaStatePool(std::int64_t capacity, at::Device device)
    : capacity_(require_positive(capacity, "Mamba state capacity")),
      device_(std::move(device)),
      generations_(static_cast<std::size_t>(capacity_ + 1), 0),
      active_(static_cast<std::size_t>(capacity_ + 1), false) {
  for (std::int64_t slot = 1; slot <= capacity_; ++slot) {
    free_slots_.insert(slot);
  }
}

void MambaStatePool::register_layer_transfer_counter(LayerDoneCounter* counter,
    std::vector<int> state_layers, std::vector<int> side_layers) {
  LayerTransferBinding states, sides;
  states.bind(counter, std::move(state_layers), gdn_layer_count());
  sides.bind(counter, std::move(side_layers), ple_layer_count());
  state_transfer_ = std::move(states);
  side_transfer_ = std::move(sides);
}

void MambaStatePool::capture_layer_wait(std::size_t layer) const {
  HiCacheGraphEvents::capture_layer_wait(state_transfer_, layer);
}

std::span<std::array<std::int64_t, 2>>
MambaStatePool::PleLayerStorage::history_rows() const {
  static_assert(sizeof(std::array<std::int64_t, 2>) == 2 * sizeof(std::int64_t));
  return {reinterpret_cast<std::array<std::int64_t, 2>*>(histories.data_ptr<std::int64_t>()),
          static_cast<std::size_t>(histories.size(0))};
}

MambaStateBufferInfo MambaStatePool::get_device_buffer_info() const {
  if (gdn_layers_.empty())
    throw std::logic_error("HiCache requires registered recurrent checkpoint storage");
  if (packed_ple_convolution_.defined() &&
      packed_ple_convolution_.size(0) != static_cast<std::int64_t>(ple_layers_.size()))
    throw std::logic_error("HiCache PLE layers are not fully registered");
  MambaStateBufferInfo result;
  if (packed_gdn_temporal_.defined() && packed_gdn_convolution_.defined()) {
    if (packed_gdn_temporal_.size(0) != static_cast<std::int64_t>(gdn_layers_.size()))
      throw std::logic_error("HiCache recurrent layers are not fully registered");
    result.temporal = packed_gdn_temporal_;
    result.conv = {packed_gdn_convolution_};
  } else if (gdn_layers_.size() == 1) {
    result.temporal = gdn_layers_.front().temporal.unsqueeze(0);
    result.conv = {gdn_layers_.front().convolution.unsqueeze(0)};
  } else {
    // Stacking here would snapshot mutable device state instead of describing
    // it. Production multi-layer pools reserve their packed storage first.
    throw std::logic_error("HiCache requires packed recurrent checkpoint storage");
  }
  // Registered slot siblings follow in registration order, short convolution
  // windows then n-gram contexts.
  for (const auto& layer : ple_layers_)
    result.extra_checkpoint_buffers.push_back(layer.convolution);
  for (const auto& layer : ple_layers_)
    result.extra_checkpoint_buffers.push_back(layer.histories);
  return result;
}

void MambaStatePool::reserve_kda_layers(std::int64_t layers,
                                      const KDAStateDescriptor& d) {
  if (d.temporal_dtype != at::kFloat)
    throw std::invalid_argument("KDA temporal state must be float32");
  // The packed storage and slot lifecycle are shared. Only conv axes differ.
  reserve_gdn_layers(layers, d.convolution_length, d.convolution_width,
                    d.value_heads, d.value_dimension, d.key_dimension,
                    d.convolution_dtype, d.temporal_dtype);
  kda_layout_ = true;
}

std::size_t MambaStatePool::register_kda_layer(const KDAStateDescriptor& d) {
  if (!kda_layout_)
    throw std::logic_error("reserve KDA storage before registering KDA layers");
  return register_gdn_layer(d.convolution_length, d.convolution_width,
                           d.value_heads, d.value_dimension, d.key_dimension,
                           d.convolution_dtype, d.temporal_dtype);
}

const at::Tensor& MambaStatePool::kda_convolution_state(std::size_t layer) const {
  // Static prefill graphs read this pool directly, without the attention
  // backend. Record the external dependency at the common read boundary.
  capture_layer_wait(layer);
  state_transfer_.wait(layer);
  if (!kda_layout_) throw std::logic_error("pool has no KDA state descriptor");
  return gdn_layer(layer).convolution;
}

const at::Tensor& MambaStatePool::kda_temporal_state(std::size_t layer) const {
  capture_layer_wait(layer);
  state_transfer_.wait(layer);
  if (!kda_layout_) throw std::logic_error("pool has no KDA state descriptor");
  return gdn_layer(layer).temporal;
}

void MambaStatePool::reserve_gdn_layers(
    std::int64_t layers, std::int64_t conv_width,
    std::int64_t conv_window, std::int64_t value_heads,
    std::int64_t value_dimension, std::int64_t key_dimension,
    at::ScalarType conv_dtype, at::ScalarType temporal_dtype) {
  layers = require_positive(layers, "GDN layer count");
  conv_width = require_positive(conv_width, "GDN convolution width");
  conv_window = require_positive(conv_window, "GDN convolution window");
  value_heads = require_positive(value_heads, "GDN value heads");
  value_dimension = require_positive(value_dimension, "GDN value dimension");
  key_dimension = require_positive(key_dimension, "GDN key dimension");
  if (!gdn_layers_.empty() || packed_gdn_convolution_.defined() ||
      packed_gdn_temporal_.defined()) {
    throw std::logic_error("GDN state storage was already initialized");
  }
  packed_gdn_convolution_ = at::zeros(
      {layers, slot_count(), conv_width, conv_window},
      at::TensorOptions().device(device_).dtype(conv_dtype));
  packed_gdn_temporal_ = at::zeros(
      {layers, slot_count(), value_heads, value_dimension, key_dimension},
      at::TensorOptions().device(device_).dtype(temporal_dtype));
}

void MambaStatePool::reserve_ple_layers(
    std::int64_t layers, std::int64_t conv_width,
    std::int64_t conv_window, at::ScalarType dtype) {
  layers = require_positive(layers, "PLE layer count");
  conv_width = require_positive(conv_width, "PLE convolution width");
  conv_window = require_positive(conv_window, "PLE convolution window");
  if (!ple_layers_.empty() || packed_ple_convolution_.defined()) {
    throw std::logic_error("PLE state storage was already initialized");
  }
  packed_ple_convolution_ = at::zeros(
      {layers, slot_count(), conv_width, conv_window},
      at::TensorOptions().device(device_).dtype(dtype));
}

std::size_t MambaStatePool::register_gdn_layer(
    std::int64_t conv_width, std::int64_t conv_window,
    std::int64_t value_heads, std::int64_t value_dimension,
    std::int64_t key_dimension, at::ScalarType conv_dtype,
    at::ScalarType temporal_dtype) {
  conv_width = require_positive(conv_width, "GDN convolution width");
  conv_window = require_positive(conv_window, "GDN convolution window");
  value_heads = require_positive(value_heads, "GDN value heads");
  value_dimension = require_positive(value_dimension, "GDN value dimension");
  key_dimension = require_positive(key_dimension, "GDN key dimension");
  if (packed_gdn_convolution_.defined()) {
    const std::int64_t layer = static_cast<std::int64_t>(gdn_layers_.size());
    if (layer >= packed_gdn_convolution_.size(0) ||
        packed_gdn_convolution_.sizes().slice(2) !=
            at::IntArrayRef({conv_width, conv_window}) ||
        packed_gdn_temporal_.sizes().slice(2) !=
            at::IntArrayRef(
                {value_heads, value_dimension, key_dimension}) ||
        packed_gdn_convolution_.scalar_type() != conv_dtype ||
        packed_gdn_temporal_.scalar_type() != temporal_dtype) {
      throw std::invalid_argument("GDN layer does not match reserved storage");
    }
    gdn_layers_.push_back({packed_gdn_convolution_.select(0, layer),
                           packed_gdn_temporal_.select(0, layer)});
  } else {
    const auto conv_options =
        at::TensorOptions().device(device_).dtype(conv_dtype);
    const auto temporal_options =
        at::TensorOptions().device(device_).dtype(temporal_dtype);
    gdn_layers_.push_back(
        {at::zeros({slot_count(), conv_width, conv_window}, conv_options),
         at::zeros({slot_count(), value_heads, value_dimension, key_dimension},
                   temporal_options)});
  }
  return gdn_layers_.size() - 1;
}

std::size_t MambaStatePool::register_ple_layer(
    std::int64_t conv_width, std::int64_t conv_window,
    std::int64_t eos_token_id, at::ScalarType dtype) {
  conv_width = require_positive(conv_width, "PLE convolution width");
  conv_window = require_positive(conv_window, "PLE convolution window");
  if (eos_token_id < 0) {
    throw std::invalid_argument("PLE EOS token must be non-negative");
  }
  PleLayerStorage storage;
  if (packed_ple_convolution_.defined()) {
    const std::int64_t layer = static_cast<std::int64_t>(ple_layers_.size());
    if (layer >= packed_ple_convolution_.size(0) ||
        packed_ple_convolution_.sizes().slice(2) !=
            at::IntArrayRef({conv_width, conv_window}) ||
        packed_ple_convolution_.scalar_type() != dtype) {
      throw std::invalid_argument("PLE layer does not match reserved storage");
    }
    storage.convolution = packed_ple_convolution_.select(0, layer);
  } else {
    storage.convolution = at::zeros(
        {slot_count(), conv_width, conv_window},
        at::TensorOptions().device(device_).dtype(dtype));
  }
  storage.eos_token_id = eos_token_id;
  storage.histories = at::full({slot_count(), 2}, eos_token_id,
                               at::TensorOptions().dtype(at::kLong));
  ple_layers_.push_back(std::move(storage));
  return ple_layers_.size() - 1;
}

std::optional<MambaStateAllocation> MambaStatePool::allocate() {
  if (free_slots_.empty()) return std::nullopt;
  const std::int64_t slot = *free_slots_.begin();
  const std::size_t index = static_cast<std::size_t>(slot);
  if (generations_[index] == std::numeric_limits<std::uint64_t>::max()) {
    throw std::overflow_error("Mamba state generation exhausted");
  }
  free_slots_.erase(free_slots_.begin());
  ++generations_[index];
  active_[index] = true;
  clear_slot(slot);
  return MambaStateAllocation{slot, generations_[index]};
}

void MambaStatePool::disown(const MambaStateAllocation& allocation) {
  validate_active(allocation);
  active_[static_cast<std::size_t>(allocation.slot)] = false;
  free_slots_.insert(allocation.slot);
}

MambaStateAllocation MambaStatePool::adopt(std::int64_t slot) {
  if (slot <= 0 || slot > capacity_) throw std::out_of_range("Mamba state slot is out of range");
  const std::size_t index = static_cast<std::size_t>(slot);
  if (active_[index]) throw std::logic_error("Mamba state slot is already owned");
  if (generations_[index] == std::numeric_limits<std::uint64_t>::max()) {
    throw std::overflow_error("Mamba state generation exhausted");
  }
  free_slots_.erase(slot);
  ++generations_[index];
  active_[index] = true;
  return MambaStateAllocation{slot, generations_[index]};
}

std::optional<MambaStateAllocation> MambaStatePool::fork(
    const MambaStateAllocation& source) {
  validate_active(source);
  auto target = allocate();
  if (!target) return std::nullopt;
  try {
    copy(source, *target);
  } catch (...) {
    release(*target);
    throw;
  }
  return target;
}

void MambaStatePool::copy(const MambaStateAllocation& source,
                          const MambaStateAllocation& target) {
  validate_active(source);
  validate_active(target);
  copy_slot(source.slot, target.slot);
}

void MambaStatePool::copy_slot(std::int64_t source, std::int64_t target) {
  if (source <= 0 || source > capacity_ || target <= 0 || target > capacity_) {
    throw std::out_of_range("Mamba state slot is out of range");
  }
  if (source == target) return;
  // The deferred COW waits for the state transfer part before reading the
  // whole source slot. A device-visible checkpoint may still be loading after
  // an earlier request in this admission batch materialized it.
  state_transfer_.wait_for_part();
  side_transfer_.wait_for_part();
  if (packed_gdn_convolution_.defined()) {
    packed_gdn_convolution_.select(1, target)
        .copy_(packed_gdn_convolution_.select(1, source));
    packed_gdn_temporal_.select(1, target)
        .copy_(packed_gdn_temporal_.select(1, source));
  } else {
    for (GdnLayerStorage& layer : gdn_layers_) {
      layer.convolution.select(0, target)
          .copy_(layer.convolution.select(0, source));
      layer.temporal.select(0, target)
          .copy_(layer.temporal.select(0, source));
    }
  }
  if (packed_ple_convolution_.defined()) {
    packed_ple_convolution_.select(1, target)
        .copy_(packed_ple_convolution_.select(1, source));
  } else {
    for (PleLayerStorage& layer : ple_layers_) {
      layer.convolution.select(0, target)
          .copy_(layer.convolution.select(0, source));
    }
  }
  for (PleLayerStorage& layer : ple_layers_) {
    const auto rows = layer.history_rows();
    rows[static_cast<std::size_t>(target)] = rows[static_cast<std::size_t>(source)];
  }
}

void MambaStatePool::copy_host_slot(std::int64_t source, std::int64_t target) {
  if (source <= 0 || source > capacity_ || target <= 0 || target > capacity_) {
    throw std::out_of_range("Mamba state slot is out of range");
  }
  for (PleLayerStorage& layer : ple_layers_) {
    const auto rows = layer.history_rows();
    rows[static_cast<std::size_t>(target)] = rows[static_cast<std::size_t>(source)];
  }
}

void MambaStatePool::copy_host_state(const MambaStateAllocation& source,
                                     const MambaStateAllocation& target) {
  validate_active(source);
  validate_active(target);
  if (source.slot == target.slot) return;
  for (PleLayerStorage& layer : ple_layers_) {
    const auto rows = layer.history_rows();
    rows[static_cast<std::size_t>(target.slot)] = rows[static_cast<std::size_t>(source.slot)];
  }
}

void MambaStatePool::copy_device_slots(const at::Tensor& source_indices,
                                       const at::Tensor& target_indices,
                                       bool disjoint) {
  if (source_indices.dim() != 1 || source_indices.numel() <= 0 ||
      target_indices.sizes() != source_indices.sizes() ||
      source_indices.scalar_type() != at::kInt ||
      target_indices.scalar_type() != at::kInt ||
      source_indices.device() != device_ || target_indices.device() != device_) {
    throw std::invalid_argument("invalid graph Mamba state-copy indices");
  }
  const at::Tensor source = source_indices.to(at::kLong);
  const at::Tensor target = target_indices.to(at::kLong);
  if (packed_gdn_convolution_.defined()) {
    packed_gdn_convolution_.index_copy_(
        1, target, packed_gdn_convolution_.index_select(1, source));
    copy_temporal_slots(packed_gdn_temporal_, 1, source, target, disjoint);
  } else {
    for (GdnLayerStorage& layer : gdn_layers_) {
      layer.convolution.index_copy_(
          0, target, layer.convolution.index_select(0, source));
      copy_temporal_slots(layer.temporal, 0, source, target, disjoint);
    }
  }
  if (packed_ple_convolution_.defined()) {
    packed_ple_convolution_.index_copy_(
        1, target, packed_ple_convolution_.index_select(1, source));
  } else {
    for (PleLayerStorage& layer : ple_layers_) {
      layer.convolution.index_copy_(
          0, target, layer.convolution.index_select(0, source));
    }
  }
}

void MambaStatePool::release(const MambaStateAllocation& allocation) {
  validate_active(allocation);
  clear_slot(allocation.slot);
  active_[static_cast<std::size_t>(allocation.slot)] = false;
  free_slots_.insert(allocation.slot);
}

void MambaStatePool::clear() {
  if (packed_gdn_convolution_.defined()) {
    packed_gdn_convolution_.zero_();
    packed_gdn_temporal_.zero_();
  } else {
    for (GdnLayerStorage& layer : gdn_layers_) {
      layer.convolution.zero_();
      layer.temporal.zero_();
    }
  }
  if (packed_ple_convolution_.defined()) {
    packed_ple_convolution_.zero_();
  } else {
    for (PleLayerStorage& layer : ple_layers_)
      layer.convolution.zero_();
  }
  for (PleLayerStorage& layer : ple_layers_) layer.histories.fill_(layer.eos_token_id);
  std::fill(active_.begin(), active_.end(), false);
  free_slots_.clear();
  for (std::int64_t slot = 1; slot <= capacity_; ++slot) {
    free_slots_.insert(slot);
  }
}

bool MambaStatePool::active(
    const MambaStateAllocation& allocation) const noexcept {
  return allocation.slot > 0 && allocation.slot <= capacity_ &&
         active_[static_cast<std::size_t>(allocation.slot)] &&
         generations_[static_cast<std::size_t>(allocation.slot)] ==
             allocation.generation;
}

bool MambaStatePool::slot_active(std::int64_t slot) const noexcept {
  return slot > 0 && slot <= capacity_ &&
         active_[static_cast<std::size_t>(slot)];
}

namespace {

// The per-step windows of a deduplicated [..., width, steps + window - 1]
// buffer: step t is columns t .. t + window - 1.
at::Tensor convolution_windows(const at::Tensor& storage, std::int64_t steps,
                               std::int64_t window) {
  const std::int64_t d = storage.dim();
  std::vector<std::int64_t> sizes(storage.sizes().begin(),
                                  storage.sizes().end() - 2);
  std::vector<std::int64_t> strides(storage.strides().begin(),
                                    storage.strides().end() - 2);
  sizes.insert(sizes.end(), {steps, storage.size(d - 2), window});
  strides.insert(strides.end(), {storage.stride(d - 1), storage.stride(d - 2),
                                 storage.stride(d - 1)});
  return storage.as_strided(sizes, strides);
}

}  // namespace

void MambaStatePool::reserve_speculative(std::int64_t rows,
                                         std::int64_t steps,
                                         std::int64_t topk,
                                         bool intermediate_temporal) {
  rows = require_positive(rows, "speculative verify rows");
  steps = require_positive(steps, "speculative verify steps");
  if (topk != -1) topk = require_positive(topk, "speculative top-k");
  if (speculative_steps_ > 0) {
    if (rows != speculative_rows_ || steps != speculative_steps_ ||
        topk != speculative_topk_ ||
        intermediate_temporal != speculative_gdn_temporal_.defined())
      throw std::logic_error("speculative state was reserved with another shape");
    return;
  }
  if (!packed_gdn_temporal_.defined())
    throw std::logic_error("reserve the GDN layers before speculative state");
  const auto& temporal = packed_gdn_temporal_;
  // Under --enable-linear-replayssm-spec the verify never writes per-draft
  // snapshots and the commit never reads them.
  if (intermediate_temporal)
    speculative_gdn_temporal_ = at::zeros(
        {temporal.size(0), rows, steps, temporal.size(2), temporal.size(3),
         temporal.size(4)},
        temporal.options());
  const auto& convolution = packed_gdn_convolution_;
  speculative_gdn_convolution_ =
      // KDA keeps dense token-major windows even for chains: the
      // convolution/verify kernels transpose their last two axes.
      topk != 1 || kda_layout_
          ? at::zeros({convolution.size(0), rows, steps,
                       convolution.size(2), convolution.size(3)},
                      convolution.options())
          : at::zeros({convolution.size(0), rows, convolution.size(2),
                       steps + convolution.size(3) - 1},
                      convolution.options());
  if (packed_ple_convolution_.defined()) {
    const auto& ple = packed_ple_convolution_;
    speculative_ple_convolution_ = at::zeros(
        {ple.size(0), rows, ple.size(2), steps + ple.size(3) - 1},
        ple.options());
  }
  speculative_rows_ = rows;
  speculative_steps_ = steps;
  speculative_topk_ = topk;
  // Addresses and strides never change after this reservation. Rebuilding with
  // a pageable .to(device) at every acceptance would synchronize the serving
  // stream and serialize the overlapped round.
  const auto src = packed_gdn_intermediate_convolution_windows();
  const auto& dst = packed_gdn_convolution_;
  const std::vector<std::int64_t> descriptor{
      reinterpret_cast<std::int64_t>(src.data_ptr()),
      reinterpret_cast<std::int64_t>(dst.data_ptr()),
      dst.size(2) * dst.size(3),
      src.stride(0), src.stride(1), src.stride(2), src.stride(3), src.stride(4),
      dst.stride(0), dst.stride(1), 0, dst.size(3)};
  speculative_convolution_scatter_metadata_ = host_tensor(descriptor, at::kLong, device_);
  if (speculative_ple_convolution_.defined()) {
    const auto ple_src = packed_ple_intermediate_convolution_windows();
    const auto& ple_dst = packed_ple_convolution_;
    const std::vector<std::int64_t> ple{
        reinterpret_cast<std::int64_t>(ple_src.data_ptr()),
        reinterpret_cast<std::int64_t>(ple_dst.data_ptr()),
        ple_dst.size(2) * ple_dst.size(3),
        ple_src.stride(0), ple_src.stride(1), ple_src.stride(2), ple_src.stride(3),
        ple_src.stride(4), ple_dst.stride(0), ple_dst.stride(1), 0, ple_dst.size(3)};
    speculative_ple_convolution_scatter_metadata_ = host_tensor(ple, at::kLong, device_);
  }
}

const at::Tensor& MambaStatePool::speculative_ple_convolution_scatter_metadata() const {
  if (!speculative_reserved())
    throw std::logic_error("speculative state was not reserved");
  return speculative_ple_convolution_scatter_metadata_;
}

void MambaStatePool::bind_ngram_context(at::Tensor context, at::Tensor intermediate) {
  if (!speculative_reserved() || !context.defined() || !intermediate.defined() ||
      context.dim() != 2 || intermediate.dim() != 3 ||
      context.scalar_type() != at::kLong || intermediate.scalar_type() != at::kLong ||
      context.device() != device_ || intermediate.device() != device_ ||
      intermediate.size(0) < speculative_rows_ || intermediate.size(1) != speculative_steps_ ||
      intermediate.size(2) != context.size(1))
    throw std::invalid_argument("n-gram context must match the reserved speculative state");
  ngram_context_ = std::move(context);
  ngram_intermediate_context_ = std::move(intermediate);
}

const at::Tensor& MambaStatePool::speculative_convolution_scatter_metadata() const {
  if (!speculative_reserved())
    throw std::logic_error("speculative state was not reserved");
  return speculative_convolution_scatter_metadata_;
}

at::Tensor MambaStatePool::gdn_intermediate_temporal(std::size_t layer) const {
  if (!speculative_reserved())
    throw std::logic_error("speculative state was not reserved");
  if (!speculative_gdn_temporal_.defined())
    throw std::logic_error("per-step recurrent snapshots are not allocated "
                           "(the tuple verify or --enable-linear-replayssm-spec)");
  return speculative_gdn_temporal_.select(0, static_cast<std::int64_t>(layer));
}

void MambaStatePool::reserve_verify_tuples() {
  if (verify_tuples_.defined())
    throw std::logic_error("GDN verify tuples were already reserved");
  if (!packed_gdn_temporal_.defined() || !speculative_reserved())
    throw std::logic_error("reserve the GDN layers and speculative state before the verify tuples");
  // check_linear_lossless_verify: one linear chain with the GDN scalar gate,
  // replacing (not adding to) the snapshots, never beside the ReplaySSM ring.
  if (speculative_topk_ != 1)
    throw std::invalid_argument("the GDN tuple verify requires a linear draft chain "
                                "(--speculative-eagle-topk 1), got top-k " +
                                std::to_string(speculative_topk_));
  if (kda_layout_)
    throw std::invalid_argument("the GDN tuple verify supports GDN layers only, not KDA");
  if (replayssm_spec_reserved() || kda_ring_.defined())
    throw std::invalid_argument("the GDN tuple verify and --enable-linear-replayssm-spec "
                                "are mutually exclusive");
  if (speculative_gdn_temporal_.defined())
    throw std::logic_error("the GDN tuple verify replaces the per-step snapshots; reserve "
                           "the speculative state without them");
  const auto& temporal = packed_gdn_temporal_;  // [layers, slots, HV, V, K]
  // FP32 whatever the state dtype: the replay sees exactly the values the
  // verify kernel computed.
  const auto fp32 = temporal.options().dtype(at::kFloat);
  const std::vector<std::int64_t> shape{temporal.size(0), speculative_rows_,
                                        speculative_steps_, temporal.size(2)};
  auto with = [&](std::int64_t last) {
    auto sizes = shape;
    sizes.push_back(last);
    return at::zeros(sizes, fp32);
  };
  verify_tuples_ = {with(temporal.size(3)), with(temporal.size(4)), at::zeros(shape, fp32)};
}

GDNVerifyTuples MambaStatePool::gdn_verify_tuples(std::size_t layer) const {
  if (!verify_tuples_.defined())
    throw std::logic_error("GDN verify tuples were not reserved");
  return verify_tuples_.layer(static_cast<std::int64_t>(layer));
}

void MambaStatePool::reserve_replayssm_spec(std::int64_t rows, std::int64_t cache_len,
                                            std::int64_t key_heads,
                                            std::int64_t draft_tokens) {
  rows = require_positive(rows, "ReplaySSM ring rows");
  key_heads = require_positive(key_heads, "ReplaySSM key heads");
  if (replayssm_spec_reserved() || kda_ring_.defined())
    throw std::logic_error("ReplaySSM ring was already reserved");
  if (verify_tuples_.defined())
    throw std::invalid_argument("--enable-linear-replayssm-spec and the GDN tuple verify "
                                "are mutually exclusive");
  if (!packed_gdn_temporal_.defined() || !speculative_reserved())
    throw std::logic_error("reserve the GDN layers and speculative state before the ReplaySSM ring");
  if (rows < speculative_rows_)
    throw std::invalid_argument("ReplaySSM ring has fewer rows than the speculative state");
  // The GDN verify writes its window at ring positions
  // [write_pos, write_pos + T); the compact commit reduces over the whole ring
  // with tl.dot, which needs at least 16 positions.
  if (cache_len <= 0 || (cache_len & (cache_len - 1)) != 0)
    throw std::invalid_argument("spec-verify ring length --linear-replayssm-cache-len "
                                "must be a power of two, got " + std::to_string(cache_len));
  const std::int64_t min_len = std::max<std::int64_t>(16, draft_tokens);
  if (cache_len < min_len)
    throw std::invalid_argument("spec-verify ring too small: --linear-replayssm-cache-len " +
        std::to_string(cache_len) + " < " + std::to_string(min_len) +
        " (at least 16 and the draft tokens, " + std::to_string(draft_tokens) + ")");
  const auto& temporal = packed_gdn_temporal_;  // [layers, slots, HV, V, K]
  const auto& convolution = packed_gdn_convolution_;
  const std::int64_t layers = temporal.size(0), hv = temporal.size(2);
  const std::int64_t v_dim = temporal.size(3), k_dim = temporal.size(4);
  if (hv % key_heads != 0)
    throw std::invalid_argument("ReplaySSM key heads must divide the value heads");
  // Compact d/k records follow the activation (convolution) dtype; g is fp32.
  const auto ring = convolution.options();
  if (kda_layout_) {
    TORCH_CHECK(key_heads == hv && temporal.scalar_type() == at::kFloat &&
        !speculative_gdn_temporal_.defined() && speculative_topk_ == 1,
        "KDA replay requires an FP32 checkpoint, positional chain scratch and equal key/value heads");
    kda_ring_ = {at::empty({layers, rows, hv, cache_len, v_dim}, ring),
                 at::empty({layers, rows, key_heads, cache_len, k_dim}, ring),
                 at::empty({layers, rows, hv, cache_len, k_dim}, ring.dtype(at::kFloat)),
                 at::empty({layers, rows, hv, cache_len}, ring.dtype(at::kFloat))};
    return;
  }
  replayssm_d_ = at::zeros({layers, rows, hv, cache_len, v_dim}, ring);
  replayssm_k_ = at::zeros({layers, rows, key_heads, cache_len, k_dim}, ring);
  replayssm_g_ = at::zeros({layers, rows, hv, cache_len}, ring.dtype(at::kFloat));
  // Low parts of compact D and normalized K for a 16-bit ring.
  if (convolution.scalar_type() != at::kFloat) {
    replayssm_d_low_ = at::zeros_like(replayssm_d_);
    replayssm_k_low_ = at::zeros_like(replayssm_k_);
  }
  const auto cursors = at::TensorOptions().device(device_);
  replayssm_write_pos_ = at::zeros({rows}, cursors.dtype(at::kInt));
  replayssm_cache_base_ = at::zeros({rows}, cursors.dtype(at::kInt));
  replayssm_is_flush_ = at::zeros({rows}, cursors.dtype(at::kChar));
}

GDNReplaySSMRing MambaStatePool::replayssm_spec_ring() const {
  if (!replayssm_spec_reserved())
    throw std::logic_error("ReplaySSM ring was not reserved");
  return {replayssm_d_, replayssm_k_, replayssm_g_, replayssm_d_low_, replayssm_k_low_,
          replayssm_write_pos_, replayssm_cache_base_, replayssm_is_flush_};
}

GDNReplaySSMRing MambaStatePool::replayssm_spec_ring(std::size_t layer) const {
  auto ring = replayssm_spec_ring();
  const auto index = static_cast<std::int64_t>(layer);
  if (index >= ring.d.size(0)) throw std::out_of_range("ReplaySSM ring layer is out of range");
  ring.d = ring.d.select(0, index);
  ring.k = ring.k.select(0, index);
  ring.g = ring.g.select(0, index);
  if (ring.d_low.defined()) {
    ring.d_low = ring.d_low.select(0, index);
    ring.k_low = ring.k_low.select(0, index);
  }
  return ring;
}

void MambaStatePool::reset_replayssm_spec_row(std::int64_t row) {
  if (!replayssm_spec_reserved()) return;
  if (row < 0 || row >= replayssm_write_pos_.size(0))
    throw std::out_of_range("ReplaySSM ring row is out of range");
  // fill_ enqueues on the current stream without a host synchronization.
  replayssm_write_pos_.select(0, row).fill_(0);
  replayssm_cache_base_.select(0, row).fill_(0);
  replayssm_is_flush_.select(0, row).fill_(0);
}

at::Tensor MambaStatePool::packed_gdn_intermediate_convolution_windows() const {
  if (!speculative_reserved())
    throw std::logic_error("speculative state was not reserved");
  if (speculative_gdn_convolution_.dim() == 5)
    return speculative_gdn_convolution_;
  return convolution_windows(speculative_gdn_convolution_, speculative_steps_,
                             packed_gdn_convolution_.size(3));
}

at::Tensor MambaStatePool::gdn_intermediate_convolution_windows(
    std::size_t layer) const {
  return packed_gdn_intermediate_convolution_windows().select(
      0, static_cast<std::int64_t>(layer));
}

at::Tensor MambaStatePool::packed_ple_intermediate_convolution_windows() const {
  if (!speculative_reserved() || !speculative_ple_convolution_.defined())
    throw std::logic_error("speculative PLE state was not reserved");
  return convolution_windows(speculative_ple_convolution_, speculative_steps_,
                             packed_ple_convolution_.size(3));
}

at::Tensor MambaStatePool::ple_intermediate_convolution(
    std::size_t layer) const {
  if (!speculative_reserved() || !speculative_ple_convolution_.defined())
    throw std::logic_error("speculative PLE state was not reserved");
  return speculative_ple_convolution_.select(0, static_cast<std::int64_t>(layer));
}

const at::Tensor& MambaStatePool::gdn_convolution_state(
    std::size_t layer_index) const {
  state_transfer_.wait(layer_index);
  return gdn_layer(layer_index).convolution;
}

const at::Tensor& MambaStatePool::gdn_temporal_state(
    std::size_t layer_index) const {
  state_transfer_.wait(layer_index);
  return gdn_layer(layer_index).temporal;
}

const at::Tensor& MambaStatePool::ple_convolution_state(
    std::size_t layer_index) const {
  side_transfer_.wait(layer_index);
  return ple_layer(layer_index).convolution;
}

std::span<std::array<std::int64_t, 2>> MambaStatePool::ple_histories(
    std::size_t layer_index) {
  return ple_layer(layer_index).history_rows();
}

std::span<const std::array<std::int64_t, 2>>
MambaStatePool::ple_histories(std::size_t layer_index) const {
  return ple_layer(layer_index).history_rows();
}

void MambaStatePool::validate_active(
    const MambaStateAllocation& allocation) const {
  if (!active(allocation)) {
    throw std::logic_error("stale or inactive Mamba state allocation");
  }
}

void MambaStatePool::clear_slot(std::int64_t slot) {
  if (slot <= 0 || slot > capacity_) {
    throw std::out_of_range("Mamba state slot is out of range");
  }
  if (packed_gdn_convolution_.defined()) {
    packed_gdn_convolution_.select(1, slot).zero_();
    packed_gdn_temporal_.select(1, slot).zero_();
  } else {
    for (GdnLayerStorage& layer : gdn_layers_) {
      layer.convolution.select(0, slot).zero_();
      layer.temporal.select(0, slot).zero_();
    }
  }
  if (packed_ple_convolution_.defined()) {
    packed_ple_convolution_.select(1, slot).zero_();
  } else {
    for (PleLayerStorage& layer : ple_layers_)
      layer.convolution.select(0, slot).zero_();
  }
  for (PleLayerStorage& layer : ple_layers_)
    layer.history_rows()[static_cast<std::size_t>(slot)] = {layer.eos_token_id, layer.eos_token_id};
}

void MambaStatePool::reset_padding_slot() {
  if (packed_gdn_convolution_.defined()) {
    packed_gdn_convolution_.select(1, 0).zero_();
    packed_gdn_temporal_.select(1, 0).zero_();
  } else {
    for (GdnLayerStorage& layer : gdn_layers_) {
      layer.convolution.select(0, 0).zero_();
      layer.temporal.select(0, 0).zero_();
    }
  }
  if (packed_ple_convolution_.defined()) {
    packed_ple_convolution_.select(1, 0).zero_();
  } else {
    for (PleLayerStorage& layer : ple_layers_)
      layer.convolution.select(0, 0).zero_();
  }
  for (PleLayerStorage& layer : ple_layers_)
    layer.history_rows()[0] = {layer.eos_token_id, layer.eos_token_id};
}

const MambaStatePool::GdnLayerStorage& MambaStatePool::gdn_layer(
    std::size_t index) const {
  if (index >= gdn_layers_.size()) {
    throw std::out_of_range("GDN state layer is out of range");
  }
  return gdn_layers_[index];
}

const MambaStatePool::PleLayerStorage& MambaStatePool::ple_layer(
    std::size_t index) const {
  if (index >= ple_layers_.size()) {
    throw std::out_of_range("PLE state layer is out of range");
  }
  return ple_layers_[index];
}

MambaStatePool::PleLayerStorage& MambaStatePool::ple_layer(
    std::size_t index) {
  if (index >= ple_layers_.size()) {
    throw std::out_of_range("PLE state layer is out of range");
  }
  return ple_layers_[index];
}

}  // namespace qvac_grid
