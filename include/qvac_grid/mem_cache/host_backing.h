#pragma once

// SharedPageEnvelopeHostBacking's allocation and transfer-lifetime domain.
// The pool assembler supplies the sized, registered allocation. This class
// does not choose a host allocator, register CUDA memory, or size host RAM.
#include <cstddef>
#include <cstdint>
#include <condition_variable>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <thread>
#include <vector>

namespace qvac_grid {

class HostTransferEvent {
 public:
  virtual ~HostTransferEvent() = default;
  virtual bool query() = 0;
  virtual void synchronize() = 0;
};

struct HostPageEnvelope {
  std::string name;
  std::int64_t page_size;
  std::int64_t page_bytes;
  enum class Grow { Up, Down } grow = Grow::Up;
};

class SharedPageEnvelopeHostBacking {
 public:
  using Indices = std::vector<std::int64_t>;
  struct Request { std::string name; std::int64_t size; };

  // owner must own the whole byte range (including registration lifetime).
  // Pool names and geometry come from shared pool descriptors, not models.
  SharedPageEnvelopeHostBacking(std::shared_ptr<void> owner,
                               std::span<std::byte> bytes,
                               std::span<const HostPageEnvelope> pools);
  ~SharedPageEnvelopeHostBacking();
  SharedPageEnvelopeHostBacking(const SharedPageEnvelopeHostBacking&) = delete;
  SharedPageEnvelopeHostBacking& operator=(const SharedPageEnvelopeHostBacking&) = delete;

  void retain(const std::string& name);
  void release(const std::string& name);
  void destroy_if_unused();
  void set_peer_write_gate(std::function<bool()> gate);
  bool peer_writes_gated() const;

  // Nested leases belong to the calling thread. A transfer hands its lease
  // to a finish event; one key represents an ordered transfer stream.
  void acquire_layout();
  void release_layout(std::shared_ptr<HostTransferEvent> event = {},
                      std::optional<std::uintptr_t> transfer_key = {});

  std::optional<Indices> alloc(const std::string& name, std::int64_t size);
  std::optional<std::vector<Indices>> alloc_many(std::span<const Request> requests);
  bool can_fit_many_then(std::span<const Request> requests,
                         std::span<const Request> following, bool empty = false) const;
  std::int64_t free(const std::string& name, std::span<const std::int64_t> indices);
  void clear(const std::string& name);
  std::int64_t available_size(const std::string& name) const;
  std::int64_t free_bytes() const;
  Indices translate_indices(const std::string& name,
                            std::span<const std::int64_t> indices) const;
  std::int64_t translate_index(const std::string& name, std::int64_t index) const;
  // Caller holds a layout lease through all uses of the returned view.
  std::span<std::byte> page_buffer(const std::string& name);

 private:
  struct Side {
    HostPageEnvelope geometry;
    std::int64_t page_num, watermark;
    std::map<std::int64_t, std::int64_t> free_extents;
    std::map<std::int64_t, std::int64_t> logical_to_physical, physical_to_logical;
    std::set<std::int64_t> holes;
  };
  using Counts = std::map<std::string, std::int64_t>;
  Side& side(const std::string& name);
  const Side& side(const std::string& name) const;
  Counts counts(std::span<const Request> requests) const;
  static std::int64_t logical_free(const Side& side);
  static Indices page_ids(const Side& side, std::span<const std::int64_t> indices);
  static Indices expand(std::span<const std::int64_t> pages, std::int64_t page_size);
  bool can_reserve(const Counts& counts) const;
  bool can_fit(const Counts& live, const Counts& available, const Counts& requested) const;
  void compact(std::unique_lock<std::recursive_mutex>& lock);
  void begin_compaction(std::unique_lock<std::recursive_mutex>& lock);
  void finish_compaction();
  void prune_events();
  void check_live() const;

  std::shared_ptr<void> owner_;
  std::span<std::byte> bytes_;
  std::int64_t capacity_;
  std::map<std::string, Side> sides_;
  std::vector<std::string> order_;
  mutable std::recursive_mutex mutex_;
  std::condition_variable_any condition_;
  std::map<std::thread::id, std::size_t> depths_;
  std::map<std::uintptr_t, std::shared_ptr<HostTransferEvent>> events_;
  std::set<std::string> users_;
  std::function<bool()> peer_write_gate_;
  bool compacting_ = false;
};

}  // namespace qvac_grid
