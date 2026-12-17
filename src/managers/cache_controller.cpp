#include "qvac_grid/managers/cache_controller.h"
#include <algorithm>
#include <atomic>
#include <limits>
#include <stdexcept>

namespace qvac_grid {
void wait_for_layer_loads(const LayerTransferBinding& pool) {
  auto* counter = pool.counter();
  if (!counter || counter->consumer_index() < 0) return;
  for (int layer = 0; layer < counter->num_layers(); ++layer) counter->wait_until(layer);
}
namespace {

std::int64_t next_operation_id() {
  static std::atomic<std::int64_t> counter{0};
  auto value = counter.load(std::memory_order_relaxed);
  for (;;) {
    if (value == std::numeric_limits<std::int64_t>::max())
      throw std::overflow_error("CacheOperation id exhausted");
    if (counter.compare_exchange_weak(value, value + 1, std::memory_order_relaxed)) return value;
  }
}

std::shared_ptr<CacheEvent> new_event(const CacheEventFactory& make_event) {
  auto event = make_event();
  if (!event) throw std::invalid_argument("Cache event factory returned no event");
  return event;
}

HostIndices concatenate(std::span<const HostIndices> parts, bool skip_missing) {
  auto result = std::make_shared<std::vector<std::int64_t>>();
  bool present = false;
  for (const auto& part : parts) {
    if (!part) {
      if (skip_missing) continue;
      throw std::invalid_argument("CacheOperation requires primary indices");
    }
    present = true;
    result->insert(result->end(), part->begin(), part->end());
  }
  return present ? result : HostIndices{};
}

std::optional<std::vector<PoolTransfer>> merge_pool_transfers(
    std::span<const CacheOperation::Ptr> ops) {
  using Key = std::pair<std::string, std::optional<std::string>>;
  std::map<Key, std::size_t> positions;
  std::vector<std::vector<const PoolTransfer*>> groups;
  for (const auto& op : ops) {
    if (!op->pool_transfers) continue;
    for (const auto& transfer : *op->pool_transfers) {
      const Key key{transfer.name, transfer.indices_from_pool};
      const auto [it, inserted] = positions.emplace(key, groups.size());
      if (inserted) groups.emplace_back();
      groups[it->second].push_back(&transfer);
    }
  }
  if (groups.empty()) return {};
  std::vector<PoolTransfer> result;
  result.reserve(groups.size());
  for (const auto& group : groups) {
    std::vector<HostIndices> hosts, devices;
    std::vector<std::string> keys;
    for (const auto* transfer : group) {
      hosts.push_back(transfer->host_indices);
      devices.push_back(transfer->device_indices);
      if (transfer->keys) keys.insert(keys.end(), transfer->keys->begin(), transfer->keys->end());
    }
    const auto& first = *group.front();
    result.push_back({first.name, concatenate(hosts, true), concatenate(devices, true),
                      first.indices_from_pool, {}, first.hit_policy});
    if (!keys.empty()) result.back().keys = std::move(keys);
  }
  return result;
}

}  // namespace

LayerLoadingEvent::LayerLoadingEvent(int num_layers, const CacheEventFactory& make_event) {
  if (num_layers <= 0 || !make_event)
    throw std::invalid_argument("LayerLoadingEvent requires layers and an event factory");
  load_events_.reserve(num_layers);
  for (int i = 0; i < num_layers; ++i) load_events_.push_back(new_event(make_event));
  start_event_ = new_event(make_event);
}

void LayerLoadingEvent::complete(int layer_index) { load_events_.at(layer_index)->record(); }
void LayerLoadingEvent::wait(int layer_index) { load_events_.at(layer_index)->wait(); }
const std::shared_ptr<CacheEvent>& LayerLoadingEvent::finish_event() const {
  return load_events_.back();
}

LayerDoneCounter::LayerDoneCounter(int num_layers, const CacheEventFactory& make_event) {
  events_.reserve(num_counters);
  for (int i = 0; i < num_counters; ++i) events_.emplace_back(num_layers, make_event);
}
int LayerDoneCounter::update_producer() {
  producer_index_ = (producer_index_ + 1) % num_counters;
  if (!events_[producer_index_].finish_event()->query())
    throw std::logic_error("Producer finish event should be ready before being reused.");
  return producer_index_;
}
void LayerDoneCounter::set_consumer(int index) {
  if (index < -1 || index >= num_counters) throw std::out_of_range("Invalid layer consumer index");
  consumer_index_ = index;
}
void LayerDoneCounter::wait_until(int threshold) {
  if (consumer_index_ >= 0) events_[consumer_index_].wait(threshold);
}
void LayerDoneCounter::reset() { producer_index_ = consumer_index_ = -1; }
LayerLoadingEvent& LayerDoneCounter::event(int index) { return events_.at(index); }
const LayerLoadingEvent& LayerDoneCounter::event(int index) const { return events_.at(index); }

void LayerTransferBinding::bind(LayerDoneCounter* counter, std::vector<int> layers,
                                std::size_t count) {
  if (counter && (layers.size() != count || std::any_of(layers.begin(), layers.end(),
      [counter](int layer) { return layer < 0 || layer >= counter->num_layers(); })))
    throw std::invalid_argument("HiCache layer route does not cover the device pool");
  if (!counter) layers.clear();
  last_layer_ = layers.empty() ? -1 : *std::max_element(layers.begin(), layers.end());
  layers_ = std::move(layers);
  counter_ = counter;
}

CacheOperation::CacheOperation(HostIndices host, HostIndices device, std::int64_t node,
                               std::optional<std::int64_t> p,
                               std::optional<std::vector<PoolTransfer>> transfers)
    : host_indices(std::move(host)), device_indices(std::move(device)), node_ids{node},
      pool_transfers(std::move(transfers)), id(next_operation_id()), priority(p.value_or(id)) {}

CacheOperation::Ptr CacheOperation::merge_ops(std::span<const Ptr> ops) {
  if (ops.empty()) throw std::invalid_argument("Cannot merge empty CacheOperation list");
  for (const auto& op : ops)
    if (!op) throw std::invalid_argument("Cannot merge null CacheOperation");
  if (ops.size() == 1) return ops.front();
  std::vector<HostIndices> hosts, devices;
  std::vector<std::int64_t> nodes;
  auto priority = ops.front()->priority;
  for (const auto& op : ops) {
    hosts.push_back(op->host_indices);
    devices.push_back(op->device_indices);
    nodes.insert(nodes.end(), op->node_ids.begin(), op->node_ids.end());
    priority = std::min(priority, op->priority);
  }
  auto merged = std::make_shared<CacheOperation>(concatenate(hosts, false),
      concatenate(devices, false), -1, priority, merge_pool_transfers(ops));
  merged->node_ids = std::move(nodes);
  return merged;
}

}  // namespace qvac_grid
