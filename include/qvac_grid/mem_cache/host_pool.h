#pragma once

// HostKVCache index allocation contract. Typed pools add payload storage and
// DMA methods; this base owns indices only.
#include "qvac_grid/mem_cache/host_backing.h"
#include <deque>
#include <optional>
#include <string>

namespace qvac_grid {

using HostIndices = std::shared_ptr<const std::vector<std::int64_t>>;

class HostKVCache {
 public:
  // Finished physical size/page geometry; logical indices widen by dcp_size.
  // Host RAM sizing and payload allocation belong to typed pool construction.
  HostKVCache(std::int64_t size, std::int64_t page_size, std::int64_t dcp_size = 1);
  virtual ~HostKVCache() = default;
  HostKVCache(const HostKVCache&) = delete;
  HostKVCache& operator=(const HostKVCache&) = delete;

  virtual HostIndices alloc(std::int64_t need_size);
  virtual std::int64_t free(HostIndices indices);
  virtual void clear();
  virtual std::int64_t available_size() const;
  virtual std::shared_ptr<SharedPageEnvelopeHostBacking> shared_allocation_domain() const {
    return {};
  }
  std::int64_t logical_size() const { return logical_size_; }
  std::int64_t logical_page_size() const { return logical_page_size_; }
  // Names a page byte format of the pool's own in storage keys. The static
  // typed pools have none.
  std::optional<std::string> storage_format_tag;

  // Abstract page IO, as the raw bytes storage backends move:
  // get_dummy_flat_data_page() size, get_data_page(index, flat=True) and
  // set_from_flat_data_page(index, page). Payload pools override; this
  // index-only ledger has no payload and throws std::logic_error.
  virtual std::int64_t flat_data_page_bytes() const;
  virtual void get_data_page(std::int64_t index, std::span<std::byte> page) const;
  virtual void set_from_flat_data_page(std::int64_t index, std::span<const std::byte> page);
  // get_dummy_flat_data_page(): the zeroed buffer a storage read fills before
  // set_from_flat_data_page. `owner` keeps `bytes` alive. Payload pools return
  // a CPU tensor (pinned when the pool is, so the CUDA host caching allocator
  // reuses one faulted block across reads); this ledger returns a plain buffer
  // of flat_data_page_bytes().
  struct DummyFlatDataPage {
    std::shared_ptr<void> owner;
    std::span<std::byte> bytes;
  };
  virtual DummyFlatDataPage get_dummy_flat_data_page_bytes() const;

 protected:
  // Derived state pools share another pool's indices and own no free list.
  enum class IndexOwnership { Owned, Borrowed, Logical };
  HostKVCache(std::int64_t size, std::int64_t page_size, std::int64_t dcp_size,
              IndexOwnership ownership);

 private:
  void merge_release_slots();
  const std::int64_t logical_size_, logical_page_size_;
  const IndexOwnership ownership_;
  mutable std::recursive_mutex mutex_;
  std::vector<std::int64_t> free_slots_;
  std::size_t free_begin_ = 0;
  std::deque<HostIndices> release_slots_;
  std::int64_t num_release_slots_ = 0;
  std::vector<bool> slot_used_;
};

// Compressed side pools derive their FULL indices from this anchor, which owns
// no payload or registration. DCP never widens its indices. The logical ledger
// has no liveness bitmap.
class LogicalHostPool final : public HostKVCache {
 public:
  LogicalHostPool(std::int64_t size, std::int64_t page_size,
                  std::string layout = "layer_first")
      : HostKVCache(size, page_size, 1, IndexOwnership::Logical),
        layout_(std::move(layout)) {}
  const std::string& layout() const { return layout_; }
  std::int64_t get_size_per_token() const { return 0; }
  std::int64_t get_ksize_per_token() const { return 0; }
  // Empty uint8 pages; storage objects are zero-byte presence markers.
  std::int64_t flat_data_page_bytes() const override { return 0; }
  void get_data_page(std::int64_t index, std::span<std::byte> page) const override;
  void set_from_flat_data_page(std::int64_t index, std::span<const std::byte> page) override;

 private:
  std::string layout_;
};

}  // namespace qvac_grid
