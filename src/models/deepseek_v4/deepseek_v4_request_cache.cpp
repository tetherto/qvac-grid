#include "qvac_grid/models/deepseek_v4/deepseek_v4_request_cache.h"

#include "qvac_grid/mem_cache/swa_token_to_kv_pool_allocator.h"
#include "qvac_grid/mem_cache/kv_cache_configurator.h"

#include <algorithm>
#include <cstring>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace qvac_grid {

// Mapping updates of at most this many entries use device fills instead of
// page uploads.
constexpr std::size_t kDeviceScalarWriteLimit = 4;

DeepseekV4PoolSizes DeepseekV4TokenToKvPool::make_sizes(
    const DeepseekV4ModelConfig& config, std::int64_t max_requests,
    std::int64_t page_count,
    std::int64_t speculative_num_draft_tokens, std::int64_t swa_page_count) {
  const DeepseekV4CacheLayout layout = DeepseekV4CacheLayout::from_config(
      config, speculative_num_draft_tokens);
  const std::int64_t request_slots = max_requests + 1;
  // DSV4PoolConfigurator sizes the SWA pool; there is no derived default.
  if (swa_page_count <= 0)
    throw std::invalid_argument("DeepSeek V4 pool requires a positive SWA page count");
  const std::int64_t swa_pages = swa_page_count;
  // Each buffer keeps one page more than its token count: page 0 is the
  // padding sink, full pages are 1..page_count and SWA pages 1..swa_pages,
  // as SWATokenToKVPoolAllocator hands them out. C4 compressor state rows
  // are SWA page * ring + offset, C128 rows request slot * ring + offset.
  return {
      .full_tokens = page_count * layout.page_size,
      .swa_tokens = swa_pages * layout.swa_page_size,
      .c4_tokens = page_count * layout.c4_page_size,
      .c128_tokens = page_count * layout.c128_page_size,
      .c4_state_rows = swa_pages * layout.c4_state_ring_size,
      .c128_state_rows = request_slots * layout.c128_state_ring_size,
  };
}

DeepseekV4TokenToKvPool::DeepseekV4TokenToKvPool(
    const DeepseekV4ModelConfig& config, std::int64_t max_requests,
    std::int64_t max_context_length, std::int64_t page_count,
    std::int64_t speculative_num_draft_tokens, at::Device device,
    std::int64_t swa_page_count)
    : config_(config),
      max_requests_(max_requests),
      max_context_length_(max_context_length),
      page_count_(page_count),
      swa_page_count_(swa_page_count),
      device_(device),
      // Rows also hold the KV a speculative verify allocates ahead of the
      // committed length (two verify windows, rounded up to a page) beyond
      // the context length.
      request_pool_(KVCacheConfigurator::configure(MemoryPoolBuildConfig{
          .device = device, .max_running_requests = max_requests,
          .context_length = (max_context_length + 2 * speculative_num_draft_tokens + 511) /
                               256 * 256}).requests),
      storage_(config,
               make_sizes(config, max_requests, page_count,
                          speculative_num_draft_tokens, swa_page_count_),
               speculative_num_draft_tokens, device),
      index_keys_(static_cast<std::size_t>(
          config.num_hidden_layers * (max_requests + 1))),
      index_scales_(static_cast<std::size_t>(
          config.num_hidden_layers * (max_requests + 1))) {
  if (max_requests <= 0 || max_context_length <= 0 || page_count <= 0) {
    throw std::invalid_argument("invalid DeepSeek request-cache capacity");
  }
  if (config.unified_kv) {
    throw std::invalid_argument(
        "DeepSeek unified KV (a per-request SWA ring) is not supported: "
        "SWA KV lives at the allocator's SWA locations");
  }
  const std::int64_t page = storage_.layout().page_size;
  if (page != 256 || storage_.layout().swa_page_size != page) {
    throw std::invalid_argument("DeepSeek V4 paged SWA needs page size 256");
  }
  max_pages_ = (request_pool_->max_context_length() + page - 1) / page;
  // SWATokenToKVPoolAllocator's mapping: size_full + page_size entries, 0
  // meaning no SWA peer, then a trailing -1.
  const std::int64_t entries = page_count * page + page + 1;
  host_mapping_.assign(static_cast<std::size_t>(entries), 0);
  host_mapping_.back() = -1;
  full_to_swa_index_mapping_ = at::zeros(
      {entries}, at::TensorOptions().device(device).dtype(at::kLong));
  full_to_swa_index_mapping_.narrow(0, entries - 1, 1).fill_(-1);
  rows_.resize(static_cast<std::size_t>(max_requests + 1));
  rows_.front().padding = true;
}

std::optional<DeepseekV4RequestAllocation>
DeepseekV4TokenToKvPool::allocate_request() {
  auto requests = request_pool_->allocate_rows(1);
  if (!requests) return std::nullopt;
  const RequestSlotAllocation request = requests->front();
  rows_[static_cast<std::size_t>(request.slot)] = Row{.owns_request = true, .claimed = true};
  return DeepseekV4RequestAllocation{request};
}

std::optional<DeepseekV4RequestAllocation>
DeepseekV4TokenToKvPool::claim_request(std::int64_t slot,
                                       std::int64_t written_length) {
  if (written_length < 0 || written_length > request_pool_->max_context_length())
    throw std::invalid_argument("invalid DeepSeek claimed row length");
  auto& state = rows_.at(static_cast<std::size_t>(slot));
  if (state.claimed) return std::nullopt;
  bool owns = false;
  std::optional<RequestSlotAllocation> request;
  if (request_pool_->active({slot, request_pool_->generations().at(slot)}))
    request = request_pool_->allocation(slot);
  else { request = request_pool_->allocate_row(slot); owns = true; }
  if (!request) return std::nullopt;
  state = Row{.length = written_length, .owns_request = owns, .claimed = true};
  return DeepseekV4RequestAllocation{*request};
}

std::optional<DeepseekV4RequestAllocation>
DeepseekV4TokenToKvPool::allocate_padding_request() {
  // ReqToTokenPool already reserves row zero. Graph padding borrows that
  // sink; it must never consume a scheduler request lease.
  return DeepseekV4RequestAllocation{RequestSlotAllocation{0, 0}};
}

void DeepseekV4TokenToKvPool::assign_locations(
    const DeepseekV4RequestAllocation& allocation, std::int64_t start,
    std::span<const std::int32_t> locations) {
  const LocationWrite write{allocation, start, locations};
  assign_locations(std::span<const LocationWrite>(&write, 1));
}

void DeepseekV4TokenToKvPool::assign_locations(
    std::span<const LocationWrite> writes) {
  std::vector<RequestToTokenPool::RowWrite> rows;
  rows.reserve(writes.size());
  for (const LocationWrite& write : writes) {
    Row& state = row(write.allocation);
    if (state.padding)
      throw std::invalid_argument("cannot assign live locations to the graph sink");
    if (write.start < 0 ||
        write.start > static_cast<std::int64_t>(state.locations.size()))
      throw std::invalid_argument("DeepSeek row locations must be contiguous");
    const std::int64_t end =
        write.start + static_cast<std::int64_t>(write.locations.size());
    if (end > request_pool_->max_context_length())
      throw std::out_of_range("DeepSeek row locations exceed the row");
    rows.push_back({write.allocation.request, write.start, write.locations});
  }
  // Validate every row before the device write, then update the host copies.
  // Production rows are written by SchedulerLoop; component-owned rows still
  // use the same shared pool write boundary.
  std::vector<RequestToTokenPool::RowWrite> owned;
  for (const auto& write : rows)
    if (rows_.at(write.allocation.slot).owns_request) owned.push_back(write);
  if (!owned.empty()) request_pool_->write(owned);
  for (const LocationWrite& write : writes) {
    Row& state = row(write.allocation);
    const std::int64_t end =
        write.start + static_cast<std::int64_t>(write.locations.size());
    if (end > static_cast<std::int64_t>(state.locations.size()))
      state.locations.resize(static_cast<std::size_t>(end));
    std::copy(write.locations.begin(), write.locations.end(),
              state.locations.begin() + write.start);
  }
}

void DeepseekV4TokenToKvPool::sync_mapping(
    SWATokenToKVPoolAllocator& allocator) {
  sync_mapping(allocator.take_mapping_update(), allocator.full_to_swa_index_mapping());
}

void DeepseekV4TokenToKvPool::sync_mapping(
    const SwaMappingUpdate& update,
    std::span<const std::int64_t> mapping) {
  const auto& pages = update.pages;
  if (!update.reset && pages.empty()) return;
  const std::int64_t page = storage_.layout().page_size;
  if (static_cast<std::int64_t>(mapping.size()) !=
      static_cast<std::int64_t>(host_mapping_.size()))
    throw std::invalid_argument(
        "DeepSeek pool and SWA allocator mappings differ in size");
  const auto entries = static_cast<std::int64_t>(mapping.size());
  if (update.reset) {
    std::fill(host_mapping_.begin(), host_mapping_.end() - 1, 0);
    full_to_swa_index_mapping_.narrow(0, 0, entries - 1).zero_();
  }
  if (pages.empty()) return;
  const at::TensorOptions staging_options =
      at::TensorOptions().dtype(at::kLong).pinned_memory(
          full_to_swa_index_mapping_.is_cuda());
  // A page's entries; the last page holds the trailing -1 and is partial.
  const auto page_end = [&](std::int64_t index) {
    return std::min<std::int64_t>((index + 1) * page, entries);
  };
  bool partial = false;
  // The entries that changed (the device holds host_mapping_ until now).
  std::vector<std::pair<std::int64_t, std::int64_t>> changed;
  for (const std::int64_t index : pages) {
    if (index < 0 || index * page >= entries)
      throw std::out_of_range("DeepSeek mapping page outside the mapping");
    partial |= (index + 1) * page > entries;
    for (std::int64_t entry = index * page; entry < page_end(index); ++entry) {
      const auto at = static_cast<std::size_t>(entry);
      if (host_mapping_[at] != mapping[at]) {
        if (changed.size() <= kDeviceScalarWriteLimit) changed.emplace_back(entry, mapping[at]);
        host_mapping_[at] = mapping[at];
      }
    }
  }
  if (changed.size() <= kDeviceScalarWriteLimit && full_to_swa_index_mapping_.is_cuda()) {
    // A decode step's few new entries: device fills (the values ride in the
    // launches) instead of uploading whole pages.
    for (const auto& [entry, value] : changed)
      full_to_swa_index_mapping_.select(0, entry).fill_(value);
    return;
  }
  // Maximal runs of consecutive pages.
  std::vector<std::pair<std::int64_t, std::int64_t>> runs;
  for (std::size_t first = 0; first < pages.size();) {
    std::size_t last = first;
    while (last + 1 < pages.size() && pages[last + 1] == pages[last] + 1) ++last;
    runs.emplace_back(pages[first] * page, page_end(pages[last]));
    first = last + 1;
  }
  if (runs.size() == 1 || partial) {
    // Each run is one pinned upload on the current stream (the caching host
    // allocator keeps the staging buffer until the copy ran).
    for (const auto& [begin, end] : runs) {
      const std::int64_t count = end - begin;
      at::Tensor staging = at::empty({count}, staging_options);
      std::memcpy(staging.data_ptr<std::int64_t>(), mapping.data() + begin,
                  static_cast<std::size_t>(count) * sizeof(std::int64_t));
      full_to_swa_index_mapping_.narrow(0, begin, count)
          .copy_(staging, /*non_blocking=*/true);
    }
    return;
  }
  // Several runs of whole pages (a decode step's rows): one upload of the
  // page indices and their entries, then one scatter by page, so a step's
  // mapping entries take one device op.
  const auto count = static_cast<std::int64_t>(pages.size());
  at::Tensor staging = at::empty({count * (page + 1)}, staging_options);
  std::int64_t* data = staging.data_ptr<std::int64_t>();
  for (std::int64_t slot = 0; slot < count; ++slot) {
    const std::int64_t index = pages[static_cast<std::size_t>(slot)];
    data[slot] = index;
    std::memcpy(data + count + slot * page, mapping.data() + index * page,
                static_cast<std::size_t>(page) * sizeof(std::int64_t));
  }
  const at::Tensor device_staging =
      staging.to(full_to_swa_index_mapping_.device(), /*non_blocking=*/true);
  full_to_swa_index_mapping_.narrow(0, 0, (entries / page) * page)
      .view({entries / page, page})
      .index_copy_(0, device_staging.narrow(0, 0, count),
                   device_staging.narrow(0, count, count * page).view({count, page}));
}

std::optional<std::vector<std::int32_t>> DeepseekV4TokenToKvPool::reserve(
    const DeepseekV4RequestAllocation& allocation,
    std::int64_t target_length, bool return_all_locations) {
  validate_active(allocation);
  if (target_length < 0 || target_length > request_pool_->max_context_length())
    return std::nullopt;
  Row& state = row(allocation);
  const auto assigned = static_cast<std::int64_t>(state.locations.size());
  if (assigned < target_length) {
    if (state.padding) {
      // The device's reserved row is permanently zero, including its page
      // table tail. No write through the live-lease interface is needed.
      state.locations.resize(static_cast<std::size_t>(target_length), 0);
    } else if (!reserve_hook_ || !reserve_hook_(allocation, target_length) ||
               static_cast<std::int64_t>(row(allocation).locations.size()) <
                   target_length) {
      return std::nullopt;
    }
  }
  if (!return_all_locations) return std::vector<std::int32_t>{};
  const Row& updated = row(allocation);
  return std::vector<std::int32_t>(
      updated.locations.begin(), updated.locations.begin() + target_length);
}

void DeepseekV4TokenToKvPool::commit(
    const DeepseekV4RequestAllocation& allocation,
    std::int64_t target_length) {
  Row& state = row(allocation);
  if (target_length < 0 ||
      target_length > static_cast<std::int64_t>(state.locations.size()))
    throw std::invalid_argument(
        "DeepSeek commit exceeds the row's assigned locations");
  state.length = target_length;
}

void DeepseekV4TokenToKvPool::truncate(
    const DeepseekV4RequestAllocation& allocation,
    std::int64_t target_length) {
  Row& state = row(allocation);
  if (target_length < 0 ||
      target_length > static_cast<std::int64_t>(state.locations.size()))
    throw std::invalid_argument("invalid DeepSeek truncation");
  state.length = target_length;
}

void DeepseekV4TokenToKvPool::discard_speculative_suffix(
    const DeepseekV4RequestAllocation& allocation, std::int64_t begin,
    std::int64_t end) {
  validate_active(allocation);
  if (begin < 0 || end < begin || end > reserved_length(allocation)) {
    throw std::invalid_argument("invalid DeepSeek speculative suffix range");
  }
}

void DeepseekV4TokenToKvPool::release(
    const DeepseekV4RequestAllocation& allocation) {
  validate_active(allocation);
  if (allocation.request.slot == 0) return;  // borrowed sink, not a lease
  auto& state = rows_.at(allocation.request.slot);
  if (state.owns_request) request_pool_->release_rows({allocation.request});
  state = Row{};
}

void DeepseekV4TokenToKvPool::clear() {
  request_pool_->clear();
  for (Row& state : rows_) state = Row{};
  rows_.front().padding = true;
  std::fill(host_mapping_.begin(), host_mapping_.end(), 0);
  host_mapping_.back() = -1;
  full_to_swa_index_mapping_.zero_();
  full_to_swa_index_mapping_
      .narrow(0, full_to_swa_index_mapping_.numel() - 1, 1)
      .fill_(-1);
}

bool DeepseekV4TokenToKvPool::active(
    const DeepseekV4RequestAllocation& allocation) const noexcept {
  return allocation.request == RequestSlotAllocation{0, 0} ||
         (request_pool_->active(allocation.request) &&
          rows_[static_cast<std::size_t>(allocation.request.slot)].claimed);
}

std::int64_t DeepseekV4TokenToKvPool::sequence_length(
    const DeepseekV4RequestAllocation& allocation) const {
  return row(allocation).length;
}

std::int64_t DeepseekV4TokenToKvPool::reserved_length(
    const DeepseekV4RequestAllocation& allocation) const {
  return static_cast<std::int64_t>(row(allocation).locations.size());
}

std::vector<std::int32_t> DeepseekV4TokenToKvPool::page_ids(
    const DeepseekV4RequestAllocation& allocation) const {
  const Row& state = row(allocation);
  const std::int64_t page = storage_.layout().page_size;
  std::vector<std::int32_t> pages;
  pages.reserve((state.locations.size() + static_cast<std::size_t>(page) - 1) /
                static_cast<std::size_t>(page));
  for (std::size_t position = 0; position < state.locations.size();
       position += static_cast<std::size_t>(page))
    pages.push_back(static_cast<std::int32_t>(state.locations[position] / page));
  return pages;
}

at::Tensor DeepseekV4TokenToKvPool::swa_locations(
    const DeepseekV4RequestAllocation& allocation,
    const at::Tensor& logical_positions) const {
  validate_active(allocation);
  if (logical_positions.device() != device_ || logical_positions.dim() != 1 ||
      (logical_positions.scalar_type() != at::kInt &&
       logical_positions.scalar_type() != at::kLong)) {
    throw std::invalid_argument("invalid DeepSeek SWA logical positions");
  }
  const at::Tensor physical =
      request_pool_->req_to_token()
          .select(0, allocation.request.slot)
          .index_select(0, logical_positions.to(at::kLong))
          .to(at::kLong);
  return full_to_swa_index_mapping_.index_select(0, physical).to(at::kInt);
}

std::int32_t DeepseekV4TokenToKvPool::swa_location(
    const DeepseekV4RequestAllocation& allocation,
    std::int64_t logical_position) const {
  const Row& state = row(allocation);
  if (logical_position < 0 ||
      logical_position >= static_cast<std::int64_t>(state.locations.size()))
    return -1;
  const std::int64_t swa = host_mapping_.at(static_cast<std::size_t>(
      state.locations[static_cast<std::size_t>(logical_position)]));
  return swa == 0 && !state.padding ? -1 : static_cast<std::int32_t>(swa);
}

at::Tensor DeepseekV4TokenToKvPool::compressed_locations(
    const DeepseekV4RequestAllocation& allocation,
    const at::Tensor& completed_logical_positions,
    std::int64_t compression_ratio) const {
  validate_active(allocation);
  if ((compression_ratio != 4 && compression_ratio != 128) ||
      completed_logical_positions.device() != device_ ||
      completed_logical_positions.dim() != 1 ||
      (completed_logical_positions.scalar_type() != at::kInt &&
       completed_logical_positions.scalar_type() != at::kLong)) {
    throw std::invalid_argument("invalid DeepSeek compressed positions");
  }
  const at::Tensor full =
      request_pool_->req_to_token()
          .select(0, allocation.request.slot)
          .index_select(0, completed_logical_positions.to(at::kLong))
          .to(at::kLong);
  const at::Tensor compressed = at::floor_divide(full, compression_ratio);
  const at::Tensor boundary =
      at::remainder(completed_logical_positions.to(at::kLong) + 1,
                    compression_ratio)
          .eq(0);
  return at::where(boundary, compressed, at::zeros_like(compressed))
      .to(at::kLong);
}

std::int64_t DeepseekV4TokenToKvPool::compressed_location(
    const DeepseekV4RequestAllocation& allocation,
    std::int64_t logical_position, std::int64_t compression_ratio) const {
  const Row& state = row(allocation);
  if ((compression_ratio != 4 && compression_ratio != 128) ||
      logical_position < 0 ||
      logical_position >= static_cast<std::int64_t>(state.locations.size())) {
    throw std::invalid_argument("invalid DeepSeek compressed position");
  }
  if ((logical_position + 1) % compression_ratio != 0) return 0;
  return state.locations[static_cast<std::size_t>(logical_position)] /
         compression_ratio;
}

at::Tensor DeepseekV4TokenToKvPool::compressed_page_table(
    const DeepseekV4RequestAllocation& allocation) const {
  const Row& state = row(allocation);
  const std::int64_t page = storage_.layout().page_size;
  const std::int64_t pages =
      (static_cast<std::int64_t>(state.locations.size()) + page - 1) / page;
  return at::floor_divide(request_pool_->req_to_token()
                              .select(0, allocation.request.slot)
                              .narrow(0, 0, pages * page)
                              .view({pages, page})
                              .select(1, 0),
                          page)
      .unsqueeze(0);
}

at::Tensor DeepseekV4TokenToKvPool::attention_state(
    std::int64_t layer_id, const DeepseekV4RequestAllocation& allocation) {
  validate_active(allocation);
  const std::int64_t ratio =
      storage_.layout().target_layers.at(static_cast<std::size_t>(layer_id))
          .compression_ratio;
  if (ratio != 128) {
    throw std::logic_error(
        "only DeepSeek C128 compressor state is per request (C4 state is at "
        "the SWA locations)");
  }
  const std::int64_t ring = storage_.layout().c128_state_ring_size;
  at::Tensor rows = storage_.attention_state_buffer(layer_id).narrow(
      0, allocation.request.slot * ring, ring);
  return rows.view({ring / ratio, ratio, rows.size(1)});
}

at::Tensor DeepseekV4TokenToKvPool::attention_state_pool(
    std::int64_t layer_id) {
  const std::int64_t ratio =
      storage_.layout().target_layers.at(static_cast<std::size_t>(layer_id))
          .compression_ratio;
  if (ratio != 4 && ratio != 128) {
    throw std::logic_error("FULL DeepSeek layer has no attention state pool");
  }
  at::Tensor rows = storage_.attention_state_buffer(layer_id);
  return rows.view({rows.size(0) / ratio, ratio, rows.size(1)});
}

at::Tensor DeepseekV4TokenToKvPool::indexer_state_pool(
    std::int64_t layer_id) {
  at::Tensor rows = storage_.indexer_state_buffer(layer_id);
  return rows.view({rows.size(0) / 4, 4, rows.size(1)});
}

at::Tensor DeepseekV4TokenToKvPool::index_keys(
    std::int64_t layer_id, const DeepseekV4RequestAllocation& allocation) {
  validate_active(allocation);
  if (storage_.layout().target_layers.at(static_cast<std::size_t>(layer_id))
          .compression_ratio != 4) {
    throw std::logic_error("only DeepSeek C4 layers own index keys");
  }
  const std::size_t index =
      request_layer_index(layer_id, allocation.request.slot);
  if (!index_keys_[index].defined()) {
    const std::int64_t length = ((max_context_length_ + 3) / 4 + 63) / 64 * 64;
    index_keys_[index] = at::zeros(
        {length, config_.index_head_dim},
        at::TensorOptions().device(device_).dtype(at::kFloat8_e4m3fn));
  }
  return index_keys_[index];
}

at::Tensor DeepseekV4TokenToKvPool::index_scales(
    std::int64_t layer_id, const DeepseekV4RequestAllocation& allocation) {
  validate_active(allocation);
  if (storage_.layout().target_layers.at(static_cast<std::size_t>(layer_id))
          .compression_ratio != 4) {
    throw std::logic_error("only DeepSeek C4 layers own index scales");
  }
  const std::size_t index =
      request_layer_index(layer_id, allocation.request.slot);
  if (!index_scales_[index].defined()) {
    const std::int64_t length = ((max_context_length_ + 3) / 4 + 63) / 64 * 64;
    index_scales_[index] = at::zeros(
        {length}, at::TensorOptions().device(device_).dtype(at::kFloat));
  }
  return index_scales_[index];
}

void DeepseekV4TokenToKvPool::validate_active(
    const DeepseekV4RequestAllocation& allocation) const {
  if (!active(allocation)) {
    throw std::logic_error("DeepSeek request allocation is stale");
  }
}

DeepseekV4TokenToKvPool::Row& DeepseekV4TokenToKvPool::row(
    const DeepseekV4RequestAllocation& allocation) {
  validate_active(allocation);
  return rows_[static_cast<std::size_t>(allocation.request.slot)];
}

const DeepseekV4TokenToKvPool::Row& DeepseekV4TokenToKvPool::row(
    const DeepseekV4RequestAllocation& allocation) const {
  validate_active(allocation);
  return rows_[static_cast<std::size_t>(allocation.request.slot)];
}

std::size_t DeepseekV4TokenToKvPool::request_layer_index(
    std::int64_t layer_id, std::int64_t request_slot) const {
  if (layer_id < 0 || layer_id >= config_.num_hidden_layers ||
      request_slot < 0 || request_slot > max_requests_) {
    throw std::out_of_range("DeepSeek request-layer index is out of range");
  }
  return static_cast<std::size_t>(layer_id * (max_requests_ + 1) +
                                  request_slot);
}

}  // namespace qvac_grid
