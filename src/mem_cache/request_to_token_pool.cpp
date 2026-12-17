#include "qvac_grid/mem_cache/request_to_token_pool.h"
#include "qvac_grid/utils/confidential_compute.h"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

namespace qvac_grid {

// Writes of at most this many locations use device fills instead of one
// host-to-device copy.
constexpr std::int64_t kDeviceScalarWriteLimit = 4;
namespace {

std::int64_t require_positive(std::int64_t value, const char* name) {
  if (value <= 0) {
    throw std::invalid_argument(std::string(name) + " must be positive");
  }
  return value;
}

}  // namespace

RequestSlotLease::RequestSlotLease(RequestToTokenPool* pool,
                                   RequestSlotAllocation allocation)
    : pool_(pool), allocation_(allocation) {}

RequestSlotLease::RequestSlotLease(RequestSlotLease&& other) noexcept
    : pool_(std::exchange(other.pool_, nullptr)),
      allocation_(other.allocation_) {}

RequestSlotLease& RequestSlotLease::operator=(
    RequestSlotLease&& other) noexcept {
  if (this == &other) return *this;
  release_noexcept();
  pool_ = std::exchange(other.pool_, nullptr);
  allocation_ = other.allocation_;
  return *this;
}

RequestSlotLease::~RequestSlotLease() { release_noexcept(); }

std::int64_t RequestSlotLease::slot() const {
  if (!pool_) throw std::logic_error("request-slot lease is not active");
  return allocation_.slot;
}

std::uint64_t RequestSlotLease::generation() const {
  if (!pool_) throw std::logic_error("request-slot lease is not active");
  return allocation_.generation;
}

bool RequestSlotLease::valid() const noexcept {
  return pool_ && pool_->active(allocation_);
}

void RequestSlotLease::write(std::int64_t start,
                             const std::vector<std::int32_t>& token_locations) {
  if (!pool_) throw std::logic_error("request-slot lease is not active");
  pool_->write(allocation_, start, token_locations);
}

void RequestSlotLease::cancel() {
  if (!pool_) return;
  pool_->release_rows({allocation_});
  pool_ = nullptr;
}

void RequestSlotLease::release_noexcept() noexcept {
  if (!pool_) return;
  try {
    pool_->release_rows({allocation_});
  } catch (...) {
  }
  pool_ = nullptr;
}

RequestToTokenPool::RequestToTokenPool(std::int64_t size,
                                       std::int64_t max_context_length,
                                       at::Device device)
    : size_(require_positive(size, "request-pool size")),
      max_context_length_(
          require_positive(max_context_length, "maximum context length")),
      req_to_token_(
          at::zeros({size_ + 1, max_context_length_},
                    at::TensorOptions().device(device).dtype(at::kInt))),
      generations_(static_cast<std::size_t>(size_ + 1), 0),
      active_(static_cast<std::size_t>(size_ + 1), false),
      mapped_(static_cast<std::size_t>(size_ + 1) *
                  static_cast<std::size_t>(max_context_length_),
              false),
      written_lengths_(static_cast<std::size_t>(size_ + 1), 0) {
  free_slots_.reserve(static_cast<std::size_t>(size_));
  for (std::int64_t slot = 1; slot <= size_; ++slot) {
    free_slots_.push_back(slot);
  }
}

std::optional<std::vector<RequestSlotAllocation>>
RequestToTokenPool::allocate_rows(std::size_t count) {
  if (count > free_slots_.size()) return std::nullopt;
  if (count == 0) return std::vector<RequestSlotAllocation>{};

  const std::size_t begin = free_slots_.size() - count;
  for (std::size_t index = begin; index < free_slots_.size(); ++index) {
    const std::int64_t slot = free_slots_[index];
    if (generations_[static_cast<std::size_t>(slot)] ==
        std::numeric_limits<std::uint64_t>::max()) {
      throw std::overflow_error("request-slot generation overflow");
    }
  }

  std::vector<RequestSlotAllocation> result;
  result.reserve(count);
  for (std::size_t index = begin; index < free_slots_.size(); ++index) {
    const std::int64_t slot = free_slots_[index];
    const std::size_t offset = static_cast<std::size_t>(slot);
    active_[offset] = true;
    ++generations_[offset];
    result.push_back({slot, generations_[offset]});
  }
  free_slots_.erase(free_slots_.begin() + static_cast<std::ptrdiff_t>(begin),
                    free_slots_.end());
  return result;
}

std::optional<RequestSlotAllocation> RequestToTokenPool::allocate_row(
    std::int64_t slot) {
  const auto found = std::find(free_slots_.begin(), free_slots_.end(), slot);
  if (found == free_slots_.end()) return std::nullopt;
  const std::size_t offset = static_cast<std::size_t>(slot);
  if (generations_[offset] == std::numeric_limits<std::uint64_t>::max()) {
    throw std::overflow_error("request-slot generation overflow");
  }
  free_slots_.erase(found);
  active_[offset] = true;
  ++generations_[offset];
  return RequestSlotAllocation{slot, generations_[offset]};
}

std::optional<RequestSlotLease> RequestToTokenPool::allocate() {
  auto rows = allocate_rows(1);
  if (!rows) return std::nullopt;
  return RequestSlotLease(this, rows->front());
}

void RequestToTokenPool::release_rows(
    const std::vector<RequestSlotAllocation>& allocations) {
  std::vector<bool> seen(static_cast<std::size_t>(size_ + 1), false);
  for (const RequestSlotAllocation& allocation : allocations) {
    validate_active(allocation);
    const std::size_t slot = static_cast<std::size_t>(allocation.slot);
    if (seen[slot]) {
      throw std::invalid_argument(
          "request-slot release contains a duplicate slot");
    }
    seen[slot] = true;
  }

  for (const RequestSlotAllocation& allocation : allocations) {
    const std::size_t slot = static_cast<std::size_t>(allocation.slot);
    const auto length = written_lengths_[slot];
    if (length > 0)
      req_to_token_.select(0, allocation.slot).narrow(0, 0, length).zero_();
    const std::size_t row_begin =
        slot * static_cast<std::size_t>(max_context_length_);
    for (std::int64_t position = 0; position < length;
         ++position) {
      const std::size_t offset = row_begin + static_cast<std::size_t>(position);
      if (mapped_[offset]) {
        mapped_[offset] = false;
        --mapped_token_count_;
      }
    }
    written_lengths_[slot] = 0;
    active_[slot] = false;
    free_slots_.push_back(allocation.slot);
  }
}

void RequestToTokenPool::write(
    const RequestSlotAllocation& allocation, std::int64_t start,
    const std::vector<std::int32_t>& token_locations) {
  const RowWrite row{allocation, start, token_locations};
  write(std::span<const RowWrite>(&row, 1));
}

void RequestToTokenPool::write(std::span<const RowWrite> writes) {
  std::int64_t total = 0;
  for (const RowWrite& row : writes) {
    validate_active(row.allocation);
    if (row.start < 0 || static_cast<std::size_t>(row.start) + row.token_locations.size() >
                             static_cast<std::size_t>(max_context_length_)) {
      throw std::out_of_range("request-to-token write exceeds context capacity");
    }
    if (std::any_of(row.token_locations.begin(), row.token_locations.end(),
                    [](std::int32_t location) { return location < 0; })) {
      throw std::invalid_argument("token locations must be non-negative");
    }
    total += static_cast<std::int64_t>(row.token_locations.size());
  }
  if (total == 0) return;

  // CUDA uploads use pinned memory to avoid waiting for queued stream work.
  // CPU pools need no upload and must not initialize a CUDA allocator.
  const bool pinned = req_to_token_.is_cuda();
  const auto host_options = at::TensorOptions().device(at::kCPU).pinned_memory(
      pinned && is_pin_memory_available(req_to_token_.device()));
  std::size_t nonempty = 0;
  for (const RowWrite& row : writes) nonempty += row.token_locations.empty() ? 0 : 1;
  if (pinned && total <= kDeviceScalarWriteLimit) {
    // A decode step's few locations: device fills (the values ride in the
    // launches) cost less than a host-to-device copy.
    for (const RowWrite& row : writes) {
      const at::Tensor destination = req_to_token_.select(0, row.allocation.slot);
      for (std::size_t index = 0; index < row.token_locations.size(); ++index)
        destination.select(0, row.start + static_cast<std::int64_t>(index))
            .fill_(row.token_locations[index]);
    }
  } else if (nonempty == 1) {
    // One contiguous run: copy it straight into the row.
    const RowWrite& row = *std::find_if(writes.begin(), writes.end(), [](const RowWrite& w) {
      return !w.token_locations.empty();
    });
    const auto count = static_cast<std::int64_t>(row.token_locations.size());
    at::Tensor values = at::empty({count}, host_options.dtype(at::kInt));
    std::copy(row.token_locations.begin(), row.token_locations.end(),
              values.data_ptr<std::int32_t>());
    req_to_token_.select(0, row.allocation.slot)
        .narrow(0, row.start, count)
        .copy_(values, /*non_blocking=*/true);
  } else {
    // Every row in one upload: flat req_to_token offsets (int64) followed by
    // the locations (int32), then one scatter.
    const std::int64_t index_bytes = total * static_cast<std::int64_t>(sizeof(std::int64_t));
    const std::int64_t value_bytes = total * static_cast<std::int64_t>(sizeof(std::int32_t));
    at::Tensor staging = at::empty({index_bytes + value_bytes}, host_options.dtype(at::kByte));
    auto* indices = reinterpret_cast<std::int64_t*>(staging.data_ptr<std::uint8_t>());
    auto* values = reinterpret_cast<std::int32_t*>(staging.data_ptr<std::uint8_t>() + index_bytes);
    std::int64_t offset = 0;
    for (const RowWrite& row : writes) {
      const std::int64_t base = row.allocation.slot * max_context_length_ + row.start;
      for (std::size_t index = 0; index < row.token_locations.size(); ++index, ++offset) {
        indices[offset] = base + static_cast<std::int64_t>(index);
        values[offset] = row.token_locations[index];
      }
    }
    const at::Tensor device_staging = staging.to(req_to_token_.device(), /*non_blocking=*/true);
    req_to_token_.view({-1}).index_put_(
        {device_staging.narrow(0, 0, index_bytes).view(at::kLong)},
        device_staging.narrow(0, index_bytes, value_bytes).view(at::kInt));
  }

  for (const RowWrite& row : writes) {
    if (!row.token_locations.empty()) {
      auto& length = written_lengths_[static_cast<std::size_t>(row.allocation.slot)];
      length = std::max(length, row.start +
                                   static_cast<std::int64_t>(row.token_locations.size()));
    }
    const std::size_t row_begin = static_cast<std::size_t>(row.allocation.slot) *
                                  static_cast<std::size_t>(max_context_length_);
    for (std::size_t index = 0; index < row.token_locations.size(); ++index) {
      const std::size_t offset = row_begin + static_cast<std::size_t>(row.start) + index;
      if (!mapped_[offset]) {
        mapped_[offset] = true;
        ++mapped_token_count_;
      }
    }
  }
}

void RequestToTokenPool::write(
    const RequestSlotAllocation& allocation, std::int64_t start,
    const at::Tensor& token_locations) {
  validate_active(allocation);
  if (start < 0 || token_locations.dim() != 1 ||
      token_locations.scalar_type() != at::kInt ||
      token_locations.device() != req_to_token_.device() ||
      start + token_locations.numel() > max_context_length_) {
    throw std::invalid_argument("invalid tensor request-to-token write");
  }
  if (token_locations.numel() == 0) return;
  req_to_token_.select(0, allocation.slot)
      .narrow(0, start, token_locations.numel())
      .copy_(token_locations);
  auto& length = written_lengths_[static_cast<std::size_t>(allocation.slot)];
  length = std::max(length, start + token_locations.numel());
  const std::size_t row_begin =
      static_cast<std::size_t>(allocation.slot) *
      static_cast<std::size_t>(max_context_length_);
  for (std::int64_t index = 0; index < token_locations.numel(); ++index) {
    const std::size_t offset =
        row_begin + static_cast<std::size_t>(start + index);
    if (!mapped_[offset]) {
      mapped_[offset] = true;
      ++mapped_token_count_;
    }
  }
}

void RequestToTokenPool::truncate(
    const RequestSlotAllocation& allocation, std::int64_t target_length) {
  validate_active(allocation);
  if (target_length < 0 || target_length > max_context_length_) {
    throw std::out_of_range("request-to-token truncation exceeds capacity");
  }
  const std::size_t slot = static_cast<std::size_t>(allocation.slot);
  const std::size_t row_begin =
      slot * static_cast<std::size_t>(max_context_length_);
  const auto length = written_lengths_[slot];
  for (std::int64_t position = target_length;
       position < length; ++position) {
    const std::size_t offset =
        row_begin + static_cast<std::size_t>(position);
    if (mapped_[offset]) {
      mapped_[offset] = false;
      --mapped_token_count_;
    }
  }
  if (target_length < length) {
    req_to_token_.select(0, allocation.slot)
        .narrow(0, target_length, length - target_length)
        .zero_();
    written_lengths_[slot] = target_length;
  }
}

void RequestToTokenPool::clear() {
  req_to_token_.zero_();
  free_slots_.clear();
  for (std::int64_t slot = 1; slot <= size_; ++slot) {
    free_slots_.push_back(slot);
  }
  std::fill(active_.begin(), active_.end(), false);
  std::fill(mapped_.begin(), mapped_.end(), false);
  std::fill(written_lengths_.begin(), written_lengths_.end(), 0);
  mapped_token_count_ = 0;
}

bool RequestToTokenPool::active(
    const RequestSlotAllocation& allocation) const noexcept {
  if (allocation.slot <= 0 || allocation.slot > size_) return false;
  const std::size_t slot = static_cast<std::size_t>(allocation.slot);
  return active_[slot] && generations_[slot] == allocation.generation;
}

RequestSlotAllocation RequestToTokenPool::allocation(std::int64_t slot) const {
  if (slot <= 0 || slot > size_)
    throw std::out_of_range("request slot is outside the allocatable range");
  const RequestSlotAllocation result{slot, generations_[static_cast<std::size_t>(slot)]};
  validate_active(result);
  return result;
}

void RequestToTokenPool::validate_active(
    const RequestSlotAllocation& allocation) const {
  if (allocation.slot <= 0 || allocation.slot > size_) {
    throw std::out_of_range("request slot is outside the allocatable range");
  }
  const std::size_t slot = static_cast<std::size_t>(allocation.slot);
  if (!active_[slot]) {
    throw std::logic_error("request slot is not active");
  }
  if (generations_[slot] != allocation.generation) {
    throw std::logic_error("request-slot allocation is stale");
  }
}

}  // namespace qvac_grid
