#include "qvac_grid/mem_cache/host_backing.h"

#include <algorithm>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <utility>

namespace qvac_grid {
namespace {
using I = std::int64_t;
I checked_add(I a, I b) {
  if (b < 0 || a > std::numeric_limits<I>::max() - b)
    throw std::overflow_error("HiCache host page count overflow");
  return a + b;
}
}

SharedPageEnvelopeHostBacking::SharedPageEnvelopeHostBacking(
    std::shared_ptr<void> owner, std::span<std::byte> bytes,
    std::span<const HostPageEnvelope> pools)
    : owner_(std::move(owner)), bytes_(bytes), capacity_(0) {
  if (!owner_ || bytes.empty() || bytes.size() > std::numeric_limits<I>::max() ||
      pools.empty() || pools.size() > 2)
    throw std::invalid_argument("HiCache backing requires an owned region and one or two pools");
  for (const auto& p : pools) {
    if (p.name.empty() || p.page_size <= 0 || p.page_bytes <= 0 ||
        static_cast<I>(bytes.size()) % p.page_bytes != 0 ||
        (p.grow != HostPageEnvelope::Grow::Up && p.grow != HostPageEnvelope::Grow::Down))
      throw std::invalid_argument("HiCache backing must contain whole pages of every pool");
    const I n = static_cast<I>(bytes.size()) / p.page_bytes;
    if (n == 0 || n > std::numeric_limits<I>::max() / p.page_size)
      throw std::invalid_argument("HiCache host token capacity is invalid");
    Side s{p, n, p.grow == HostPageEnvelope::Grow::Up ? 0 : n - 1,
           {{0, n}}, {}, {}, {}};
    if (!sides_.emplace(p.name, std::move(s)).second)
      throw std::invalid_argument("HiCache host pool names must be unique");
    order_.push_back(p.name);
  }
  if (pools.size() == 2 && pools[0].grow == pools[1].grow)
    throw std::invalid_argument("HiCache host pools must grow from opposite ends");
  capacity_ = static_cast<I>(bytes.size());
}

SharedPageEnvelopeHostBacking::~SharedPageEnvelopeHostBacking() {
  // A failed completion cannot authorize freeing memory still used by a copy.
  // Destruction requires quiescent callers; explicit destroy permits errors
  // to be handled before reaching this noexcept lifetime boundary.
  for (auto& [key, event] : events_) event->synchronize();
}

void SharedPageEnvelopeHostBacking::check_live() const {
  if (!owner_) throw std::runtime_error("HiCache host backing has been destroyed");
}
auto SharedPageEnvelopeHostBacking::side(const std::string& name) -> Side& {
  return const_cast<Side&>(std::as_const(*this).side(name));
}
auto SharedPageEnvelopeHostBacking::side(const std::string& name) const -> const Side& {
  check_live();
  auto it = sides_.find(name);
  if (it == sides_.end()) throw std::invalid_argument("Unknown HiCache host pool: " + name);
  return it->second;
}
void SharedPageEnvelopeHostBacking::retain(const std::string& name) {
  std::lock_guard lock(mutex_);
  side(name);
  if (!users_.insert(name).second) throw std::runtime_error("HiCache host pool already attached");
}
void SharedPageEnvelopeHostBacking::release(const std::string& name) {
  {
    std::lock_guard lock(mutex_);
    users_.erase(name);
  }
  destroy_if_unused();
}
void SharedPageEnvelopeHostBacking::destroy_if_unused() {
  std::unique_lock lock(mutex_);
  if (!users_.empty() || !owner_) return;
  begin_compaction(lock);
  bytes_ = {};
  owner_.reset();
  finish_compaction();
}
void SharedPageEnvelopeHostBacking::set_peer_write_gate(std::function<bool()> gate) {
  std::lock_guard lock(mutex_);
  peer_write_gate_ = std::move(gate);
}
bool SharedPageEnvelopeHostBacking::peer_writes_gated() const {
  std::lock_guard lock(mutex_);
  return bool(peer_write_gate_);
}
void SharedPageEnvelopeHostBacking::prune_events() {
  for (auto it = events_.begin(); it != events_.end();) {
    bool done = false;
    try { done = it->second->query(); } catch (...) { /* not proof of completion */ }
    if (done) it = events_.erase(it); else ++it;
  }
}
void SharedPageEnvelopeHostBacking::acquire_layout() {
  std::unique_lock lock(mutex_);
  check_live();
  auto id = std::this_thread::get_id();
  if (auto it = depths_.find(id); it != depths_.end()) { ++it->second; return; }
  prune_events();
  condition_.wait(lock, [this] { return !compacting_; });
  check_live();
  depths_[id] = 1;
}
void SharedPageEnvelopeHostBacking::release_layout(
    std::shared_ptr<HostTransferEvent> event, std::optional<std::uintptr_t> key) {
  std::lock_guard lock(mutex_);
  auto it = depths_.find(std::this_thread::get_id());
  if (it == depths_.end()) throw std::runtime_error("HiCache layout released without acquire");
  prune_events();
  if (event) {
    auto identity = key.value_or(reinterpret_cast<std::uintptr_t>(event.get()));
    events_[identity] = std::move(event);
  }
  if (--it->second == 0) { depths_.erase(it); condition_.notify_all(); }
}
void SharedPageEnvelopeHostBacking::begin_compaction(std::unique_lock<std::recursive_mutex>& lock) {
  if (depths_.contains(std::this_thread::get_id()))
    throw std::runtime_error("Cannot compact HiCache while holding a layout lease");
  condition_.wait(lock, [this] { return !compacting_; });
  compacting_ = true;
  condition_.wait(lock, [this] { return depths_.empty(); });
  try {
    for (auto& [key, event] : events_) event->synchronize();
    events_.clear();
  } catch (...) {
    // Keep the events and allocation alive on a failed wait.
    finish_compaction();
    throw;
  }
}
void SharedPageEnvelopeHostBacking::finish_compaction() {
  compacting_ = false;
  condition_.notify_all();
}
I SharedPageEnvelopeHostBacking::logical_free(const Side& s) {
  I n = 0;
  for (auto [start, end] : s.free_extents) n += end - start;
  return n;
}
auto SharedPageEnvelopeHostBacking::counts(std::span<const Request> requests) const -> Counts {
  Counts result;
  for (auto& name : order_) result[name] = 0;
  for (auto& request : requests) {
    const auto& s = side(request.name);
    if (request.size < 0 || request.size % s.geometry.page_size)
      throw std::invalid_argument("HiCache allocation must contain whole pages");
    result[request.name] = checked_add(result[request.name], request.size / s.geometry.page_size);
  }
  return result;
}
bool SharedPageEnvelopeHostBacking::can_reserve(const Counts& requested) const {
  I low = 0, high = capacity_, extension = 0;
  for (auto& [name, s] : sides_) {
    const I n = requested.at(name);
    if (n > logical_free(s)) return false;
    if (s.geometry.grow == HostPageEnvelope::Grow::Up) low = s.watermark * s.geometry.page_bytes;
    else high = (s.watermark + 1) * s.geometry.page_bytes;
    I pages = std::max<I>(0, n - static_cast<I>(s.holes.size()));
    const I bytes = pages * s.geometry.page_bytes;
    if (bytes > capacity_ - extension) return false;
    extension += bytes;
  }
  return extension <= std::max<I>(0, high - low);
}
bool SharedPageEnvelopeHostBacking::can_fit(
    const Counts& live, const Counts& available, const Counts& requested) const {
  I remaining = capacity_;
  for (auto& [name, s] : sides_) {
    const I n = requested.at(name);
    if (n > available.at(name)) return false;
    const I pages = live.at(name) + n;
    if (pages > remaining / s.geometry.page_bytes) return false;
    remaining -= pages * s.geometry.page_bytes;
  }
  return true;
}
void SharedPageEnvelopeHostBacking::compact(std::unique_lock<std::recursive_mutex>& lock) {
  begin_compaction(lock);
  try {
    for (auto& name : order_) {
      auto& s = side(name);
      const bool down = s.geometry.grow == HostPageEnvelope::Grow::Down;
      std::vector<std::pair<I, I>> live(s.physical_to_logical.begin(), s.physical_to_logical.end());
      if (down) std::reverse(live.begin(), live.end());
      I target = down ? s.page_num - 1 : 0;
      // Build mappings before moving bytes, so allocation failures cannot
      // leave partially changed mappings.
      std::map<I, I> l2p, p2l;
      for (auto [source, logical] : live) {
        l2p.emplace(logical, target); p2l.emplace(target, logical);
        target += down ? -1 : 1;
      }
      for (auto [source, logical] : live) {
        const I dest = l2p.at(logical);
        if (source != dest)
          std::memmove(bytes_.data() + dest * s.geometry.page_bytes,
                       bytes_.data() + source * s.geometry.page_bytes, s.geometry.page_bytes);
      }
      s.logical_to_physical.swap(l2p); s.physical_to_logical.swap(p2l);
      s.holes.clear(); s.watermark = target;
    }
  } catch (...) { finish_compaction(); throw; }
  finish_compaction();
}
auto SharedPageEnvelopeHostBacking::expand(std::span<const I> pages, I size) -> Indices {
  Indices result;
  for (I page : pages) for (I offset = 0; offset < size; ++offset) result.push_back(page * size + offset);
  return result;
}
auto SharedPageEnvelopeHostBacking::alloc(const std::string& name, I size) -> std::optional<Indices> {
  const Request request{name, size};
  auto result = alloc_many(std::span(&request, 1));
  if (!result) return {};
  return std::move(result->front());
}
auto SharedPageEnvelopeHostBacking::alloc_many(std::span<const Request> requests)
    -> std::optional<std::vector<Indices>> {
  std::unique_lock lock(mutex_);
  check_live();
  auto requested = counts(requests);
  if (!can_reserve(requested)) {
    Counts live, available;
    for (auto& [name, s] : sides_) { live[name] = s.logical_to_physical.size(); available[name] = logical_free(s); }
    if (!can_fit(live, available, requested) || (peer_write_gate_ && !peer_write_gate_())) return {};
    compact(lock);
    if (!can_reserve(requested)) throw std::runtime_error("HiCache compaction did not create planned capacity");
  }
  // All capacities are checked before mutation, including repeated requests
  // for a side. Consume pages in request order.
  std::vector<Indices> result;
  for (auto& request : requests) {
    auto& s = side(request.name);
    Indices pages;
    const I count = request.size / s.geometry.page_size;
    for (I i = 0; i < count; ++i) {
      auto extent = s.free_extents.begin();
      const I logical = extent->first, end = extent->second;
      s.free_extents.erase(extent);
      if (logical + 1 < end) s.free_extents.emplace(logical + 1, end);
      I physical;
      const bool down = s.geometry.grow == HostPageEnvelope::Grow::Down;
      if (!s.holes.empty()) {
        auto hole = down ? std::prev(s.holes.end()) : s.holes.begin();
        physical = *hole; s.holes.erase(hole);
      } else { physical = s.watermark; s.watermark += down ? -1 : 1; }
      s.logical_to_physical.emplace(logical, physical);
      s.physical_to_logical.emplace(physical, logical);
      pages.push_back(logical);
    }
    result.push_back(expand(pages, s.geometry.page_size));
  }
  return result;
}
bool SharedPageEnvelopeHostBacking::can_fit_many_then(
    std::span<const Request> requests, std::span<const Request> following, bool empty) const {
  std::lock_guard lock(mutex_);
  auto first = counts(requests), second = counts(following);
  Counts live, available;
  for (auto& [name, s] : sides_) {
    live[name] = empty ? 0 : s.logical_to_physical.size();
    available[name] = empty ? s.page_num : logical_free(s);
  }
  if (!can_fit(live, available, first)) return false;
  for (auto& [name, count] : first) { live[name] += count; available[name] -= count; }
  return can_fit(live, available, second);
}
auto SharedPageEnvelopeHostBacking::page_ids(const Side& s, std::span<const I> indices) -> Indices {
  const I size = s.geometry.page_size;
  if (indices.size() % size) throw std::invalid_argument("HiCache indices must contain whole pages");
  Indices pages;
  for (std::size_t i = 0; i < indices.size(); i += size) {
    if (indices[i] < 0 || indices[i] % size || indices[i] / size >= s.page_num)
      throw std::invalid_argument("HiCache host page index out of range or unaligned");
    for (I j = 0; j < size; ++j)
      if (indices[i + j] != indices[i] + j)
        throw std::invalid_argument("HiCache host pages must be contiguous");
    pages.push_back(indices[i] / size);
  }
  return pages;
}
I SharedPageEnvelopeHostBacking::free(const std::string& name, std::span<const I> indices) {
  std::lock_guard lock(mutex_);
  auto& s = side(name);
  const auto pages = page_ids(s, indices);
  if (std::set<I>(pages.begin(), pages.end()).size() != pages.size())
    throw std::invalid_argument("HiCache host pages cannot be freed twice");
  for (I p : pages) if (!s.logical_to_physical.contains(p))
    throw std::invalid_argument("HiCache host page is not allocated");
  for (I p : pages) {
    const I physical = s.logical_to_physical.at(p);
    s.logical_to_physical.erase(p); s.physical_to_logical.erase(physical); s.holes.insert(physical);
    I start = p, end = p + 1;
    auto after = s.free_extents.lower_bound(p);
    if (after != s.free_extents.end() && after->first == end) {
      end = after->second; after = s.free_extents.erase(after);
    }
    if (after != s.free_extents.begin()) {
      auto before = std::prev(after);
      if (before->second == start) { start = before->first; s.free_extents.erase(before); }
    }
    s.free_extents.emplace(start, end);
  }
  if (s.geometry.grow == HostPageEnvelope::Grow::Up) {
    while (s.watermark > 0 && s.holes.erase(s.watermark - 1)) --s.watermark;
  } else {
    while (s.watermark + 1 < s.page_num && s.holes.erase(s.watermark + 1)) ++s.watermark;
  }
  return indices.size();
}
void SharedPageEnvelopeHostBacking::clear(const std::string& name) {
  std::unique_lock lock(mutex_);
  std::map<I, I> extents{{0, side(name).page_num}};
  begin_compaction(lock);
  auto& s = side(name);
  s.free_extents.swap(extents); s.logical_to_physical.clear(); s.physical_to_logical.clear(); s.holes.clear();
  s.watermark = s.geometry.grow == HostPageEnvelope::Grow::Up ? 0 : s.page_num - 1;
  finish_compaction();
}
I SharedPageEnvelopeHostBacking::free_bytes() const {
  std::lock_guard lock(mutex_);
  check_live();
  I remaining = capacity_;
  for (auto& [name, s] : sides_) remaining -= static_cast<I>(s.logical_to_physical.size()) * s.geometry.page_bytes;
  return remaining;
}
I SharedPageEnvelopeHostBacking::available_size(const std::string& name) const {
  std::lock_guard lock(mutex_);
  const auto& s = side(name);
  return std::min(logical_free(s), free_bytes() / s.geometry.page_bytes) * s.geometry.page_size;
}
auto SharedPageEnvelopeHostBacking::translate_indices(const std::string& name, std::span<const I> indices) const -> Indices {
  std::lock_guard lock(mutex_);
  const auto& s = side(name);
  auto pages = page_ids(s, indices);
  for (auto& p : pages) p = s.logical_to_physical.at(p);
  return expand(pages, s.geometry.page_size);
}
I SharedPageEnvelopeHostBacking::translate_index(const std::string& name, I index) const {
  std::lock_guard lock(mutex_);
  const auto& s = side(name);
  if (index < 0) throw std::invalid_argument("HiCache host index must be nonnegative");
  return s.logical_to_physical.at(index / s.geometry.page_size) * s.geometry.page_size + index % s.geometry.page_size;
}
std::span<std::byte> SharedPageEnvelopeHostBacking::page_buffer(const std::string& name) {
  std::lock_guard lock(mutex_);
  const auto& s = side(name);
  if (!depths_.contains(std::this_thread::get_id()))
    throw std::runtime_error("HiCache host buffer requires a layout lease");
  return bytes_.first(s.page_num * s.geometry.page_bytes);
}
}  // namespace qvac_grid
