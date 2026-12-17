#include "qvac_grid/managers/cache_controller.h"
#include <atomic>
#include <iostream>
#include <stdexcept>
#include <thread>

using namespace qvac_grid;
using I = std::int64_t;
void check(bool ok) { if (!ok) throw std::runtime_error("cache controller check failed"); }
template<class F> void rejects(F f) {
  bool rejected = false;
  try { f(); } catch (const std::exception&) { rejected = true; }
  check(rejected);
}
HostIndices indices(std::initializer_list<I> v) {
  return std::make_shared<const std::vector<I>>(v);
}
struct Event final : CacheEvent {
  bool ready = true;
  int records = 0, waits = 0, synchronizes = 0;
  void record() override { ++records; ready = false; }
  void wait() override { ++waits; }
  bool query() override { return ready; }
  void synchronize() override { ++synchronizes; ready = true; }
};

int main() {
  try {
    auto a = std::make_shared<CacheOperation>(indices({3,1}), indices({8,5}), 7, 100);
    auto b = std::make_shared<CacheOperation>(indices({9}), indices({2}), 4, -2);
    auto c = std::make_shared<CacheOperation>(indices({}), indices({}), 9);
    check(c->priority == c->id && *b < *a);
    std::vector<CacheOperation::Ptr> ops{a};
    check(CacheOperation::merge_ops(ops) == a);
    rejects([] { CacheOperation::merge_ops({}); });
    rejects([] { std::vector<CacheOperation::Ptr> v{nullptr}; CacheOperation::merge_ops(v); });
    a->pool_transfers = std::vector<PoolTransfer>{
        {"swa", indices({6}), indices({7}), {}, std::vector<std::string>{"a"}, PoolHitPolicy::TrailingPages},
        {"side", {}, {}, "swa"}, {"side", {}, {}, "kv"}};
    b->pool_transfers = std::vector<PoolTransfer>{
        {"swa", {}, indices({9}), {}, std::vector<std::string>{"b"}},
        {"side", indices({1}), {}, "swa"}};
    ops = {a,b,c};
    auto merged = CacheOperation::merge_ops(ops);
    check(*merged->host_indices == std::vector<I>({3,1,9}));
    check(*merged->device_indices == std::vector<I>({8,5,2}));
    check(merged->node_ids == std::vector<I>({7,4,9}) && merged->priority == -2);
    check(merged->pool_transfers->size() == 3);
    const auto& transfers = *merged->pool_transfers;
    check(transfers[0].hit_policy == PoolHitPolicy::TrailingPages);
    check(*transfers[0].keys == std::vector<std::string>({"a","b"}));
    check(*transfers[0].device_indices == std::vector<I>({7,9}));
    check(transfers[1].host_indices && !transfers[1].device_indices);
    check(transfers[1].indices_from_pool == "swa" && transfers[2].indices_from_pool == "kv");
    std::vector<PoolTransfer> source{a->pool_transfers->front(), b->pool_transfers->front()};
    auto combined = merge_source_transfers(source, "swa");
    check(!combined->host_indices && *combined->keys == std::vector<std::string>({"a","b"}));
    source[1].keys.reset();
    check(!merge_source_transfers(source, "swa")->keys);
    check(a->pool_transfers->front().keys->size() == 1);  // originals unchanged
    ops = {merged,b};
    auto nested = CacheOperation::merge_ops(ops);
    check(nested->node_ids == std::vector<I>({7,4,9,4}));
    ops.clear(); a.reset(); b.reset(); c.reset(); merged.reset();
    check(*nested->host_indices == std::vector<I>({3,1,9,9}));

    std::vector<std::shared_ptr<Event>> events;
    auto factory = [&]() { auto e = std::make_shared<Event>(); events.push_back(e); return e; };
    rejects([&] { LayerDoneCounter count(0, factory); });
    rejects([] { LayerDoneCounter count(2, [] { return std::shared_ptr<CacheEvent>{}; }); });
    std::weak_ptr<CacheEvent> failed_event;
    int created = 0;
    rejects([&] {
      LayerDoneCounter count(2, [&]() -> std::shared_ptr<CacheEvent> {
        if (++created == 3) throw std::runtime_error("event creation failed");
        auto e = std::make_shared<Event>(); failed_event = e; return e;
      });
    });
    check(failed_event.expired());
    LayerDoneCounter count(2, factory);
    check(events.size() == 9 && count.producer_index() == -1);
    count.wait_until(0);
    check(events[0]->waits == 0);
    check(count.update_producer() == 0);
    count.event(0).start_event()->record();
    count.event(0).complete(0); count.event(0).complete(1);
    count.set_consumer(0); count.wait_until(1);
    check(events[1]->waits == 1 && events[1]->synchronizes == 0);
    check(count.update_producer() == 1 && count.update_producer() == 2);
    rejects([&] { count.update_producer(); });
    check(count.producer_index() == 0);  // Advances before reuse is checked.
    events[1]->ready = true;
    count.reset(); check(count.consumer_index() == -1 && count.update_producer() == 0);
    check(events[0]->records == 1 && events[1]->waits == 1);  // reset preserves events
    rejects([&] { count.set_consumer(3); });
    rejects([&] { count.event(0).complete(-1); });
    rejects([&] { count.event(0).wait(2); });
    auto start = count.event(0).start_event(), finish = count.event(0).finish_event();
    std::weak_ptr<CacheEvent> retained;
    {
      auto e = std::make_shared<Event>(); retained = e;
      HiCacheAck ack{start, e, {1,2}, 4, true, std::map<std::string,I>{{"kv",4},{"mamba",1}}, 256};
      e.reset(); check(!retained.expired() && ack.num_bytes == 256 && ack.node_ids.size() == 2);
      check(ack.num_tokens_by_pool->at("mamba") == 1);
    }
    check(retained.expired());

    // Process-wide creation order remains unique across rank-independent CPU threads.
    std::mutex mutex;
    std::set<I> ids;
    std::vector<std::thread> threads;
    for (int t = 0; t < 8; ++t) threads.emplace_back([&] {
      for (int i = 0; i < 1000; ++i) {
        CacheOperation op(indices({}), indices({}), -1);
        std::lock_guard lock(mutex); ids.insert(op.id);
      }
    });
    for (auto& t : threads) t.join();
    check(ids.size() == 8000);
    std::cout << "cache controller state smoke passed\n";
  } catch (const std::exception& error) { std::cerr << error.what() << '\n'; return 1; }
}
