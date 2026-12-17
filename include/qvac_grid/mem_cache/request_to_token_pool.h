#pragma once

#include <ATen/ATen.h>

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

namespace qvac_grid {

struct RequestSlotAllocation {
  std::int64_t slot = -1;
  std::uint64_t generation = 0;

  bool operator==(const RequestSlotAllocation&) const = default;
};

class RequestToTokenPool;

class RequestSlotLease final {
 public:
  RequestSlotLease() = default;
  RequestSlotLease(const RequestSlotLease&) = delete;
  RequestSlotLease& operator=(const RequestSlotLease&) = delete;
  RequestSlotLease(RequestSlotLease&& other) noexcept;
  RequestSlotLease& operator=(RequestSlotLease&& other) noexcept;
  ~RequestSlotLease();

  std::int64_t slot() const;
  std::uint64_t generation() const;
  bool valid() const noexcept;

  void write(std::int64_t start,
             const std::vector<std::int32_t>& token_locations);
  void cancel();

 private:
  friend class RequestToTokenPool;
  RequestSlotLease(RequestToTokenPool* pool, RequestSlotAllocation allocation);
  void release_noexcept() noexcept;

  RequestToTokenPool* pool_ = nullptr;
  RequestSlotAllocation allocation_;
};

class RequestToTokenPool final {
 public:
  RequestToTokenPool(std::int64_t size, std::int64_t max_context_length,
                     at::Device device);
  RequestToTokenPool(const RequestToTokenPool&) = delete;
  RequestToTokenPool& operator=(const RequestToTokenPool&) = delete;
  RequestToTokenPool(RequestToTokenPool&&) = delete;
  RequestToTokenPool& operator=(RequestToTokenPool&&) = delete;

  // Row zero is reserved for harmless CUDA-graph padding.
  std::optional<std::vector<RequestSlotAllocation>> allocate_rows(
      std::size_t count);
  std::optional<RequestSlotLease> allocate();
  // The free row `slot` (a row a caller leased elsewhere and mirrors here);
  // nullopt when it is taken.
  std::optional<RequestSlotAllocation> allocate_row(std::int64_t slot);
  void release_rows(const std::vector<RequestSlotAllocation>& allocations);
  void write(const RequestSlotAllocation& allocation, std::int64_t start,
             const std::vector<std::int32_t>& token_locations);
  void write(const RequestSlotAllocation& allocation, std::int64_t start,
             const at::Tensor& token_locations);
  // Several rows' writes as one upload.
  struct RowWrite {
    RequestSlotAllocation allocation;
    std::int64_t start = 0;
    std::span<const std::int32_t> token_locations;
  };
  void write(std::span<const RowWrite> writes);
  void truncate(const RequestSlotAllocation& allocation,
                std::int64_t target_length);
  void clear();

  std::int64_t size() const noexcept { return size_; }
  std::int64_t max_context_length() const noexcept {
    return max_context_length_;
  }
  std::size_t available_size() const noexcept { return free_slots_.size(); }
  std::size_t used_size() const noexcept {
    return static_cast<std::size_t>(size_) - free_slots_.size();
  }
  std::size_t mapped_token_count() const noexcept {
    return mapped_token_count_;
  }
  std::size_t mapping_capacity() const noexcept {
    return static_cast<std::size_t>(size_) *
           static_cast<std::size_t>(max_context_length_);
  }
  bool active(const RequestSlotAllocation& allocation) const noexcept;
  // Borrow the scheduler-owned row without allocating or releasing it.
  RequestSlotAllocation allocation(std::int64_t slot) const;
  const at::Tensor& req_to_token() const noexcept { return req_to_token_; }
  const std::vector<std::uint64_t>& generations() const noexcept {
    return generations_;
  }

 private:
  friend class RequestSlotLease;
  void validate_active(const RequestSlotAllocation& allocation) const;

  std::int64_t size_;
  std::int64_t max_context_length_;
  at::Tensor req_to_token_;
  std::vector<std::int64_t> free_slots_;
  std::vector<std::uint64_t> generations_;
  std::vector<bool> active_;
  std::vector<bool> mapped_;
  // Only the written span can contain mappings; context capacity is not a
  // sequence length. Bounds cleanup without changing zeroed-row semantics.
  std::vector<std::int64_t> written_lengths_;
  std::size_t mapped_token_count_ = 0;
};

}  // namespace qvac_grid
