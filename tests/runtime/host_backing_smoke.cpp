#include "qvac_grid/mem_cache/host_backing.h"
#include <atomic>
#include <chrono>
#include <future>
#include <iostream>
#include <stdexcept>

using namespace qvac_grid;
using B = SharedPageEnvelopeHostBacking;
using namespace std::chrono_literals;
void require(bool value, const char* message) { if (!value) throw std::runtime_error(message); }
template<class F> void rejects(F&& f) {
  try { f(); } catch (const std::exception&) { return; }
  throw std::runtime_error("expected rejection");
}
struct Event : HostTransferEvent {
  bool done = false, fail_query = false, fail_sync = false;
  int waits = 0;
  std::function<void()> on_wait;
  bool query() override {
    if (fail_query) throw std::runtime_error("query failed");
    return done;
  }
  void synchronize() override {
    ++waits;
    if (on_wait) on_wait();
    if (fail_sync) throw std::runtime_error("wait failed");
    done = true;
  }
};
int main() {
  try {
    auto storage = std::make_shared<std::vector<std::byte>>(64);
    std::vector<HostPageEnvelope> pools{{"full", 2, 8, HostPageEnvelope::Grow::Up},
                                      {"state", 1, 16, HostPageEnvelope::Grow::Down}};
    B b(storage, *storage, pools);
    b.retain("full"); b.retain("state");
    rejects([&] { b.retain("full"); });
    rejects([&] { b.alloc("missing", 1); });
    rejects([&] { b.alloc("full", 1); });
    rejects([&] { b.alloc("full", -2); });
    rejects([&] { b.release_layout(); });
    rejects([&] { b.page_buffer("full"); });
    auto a = *b.alloc("full", 8);
    auto state = *b.alloc("state", 1);
    b.acquire_layout();
    auto raw = b.page_buffer("full");
    std::fill(raw.begin() + 16, raw.begin() + 24, std::byte{42});
    std::fill(raw.begin() + 48, raw.begin() + 64, std::byte{99});
    auto event = std::make_shared<Event>();
    event->fail_query = true;
    event->on_wait = [&] { require((*storage)[16] == std::byte{42}, "moved before transfer fence"); };
    b.acquire_layout();
    b.release_layout(event);
    rejects([&] { b.clear("full"); });
    b.release_layout();
    // Fragment the up side. Grow-down needs 32 bytes; only compaction fits.
    b.free("full", std::span(a).first(4));
    bool peer_done = false;
    b.set_peer_write_gate([&] { return peer_done; });
    require(!b.alloc("state", 2), "compacted across a peer write");
    require(event->waits == 0, "peer gate waited for event");
    peer_done = true;
    auto next = b.alloc("state", 2);
    require(next.has_value() && event->waits == 1, "compaction did not fence");
    require(b.translate_index("full", 4) == 0, "logical page did not survive compaction");
    require((*storage)[0] == std::byte{42} && (*storage)[48] == std::byte{99}, "payload corrupted");
    rejects([&] { b.free("full", B::Indices{4, 5, 4, 5}); });
    rejects([&] { b.free("full", B::Indices{4, 7}); });
    require(b.free_bytes() == 0, "invalid free mutated capacity");

    // Event query failures retain the fence; a failed wait retains ownership
    // and metadata until a later successful explicit drain.
    auto failure = std::make_shared<Event>(); failure->fail_sync = true;
    b.acquire_layout(); b.release_layout(failure);
    rejects([&] { b.clear("full"); });
    require(b.free_bytes() == 0, "failed fence cleared live pages");
    failure->fail_sync = false;
    b.clear("full"); require(failure->waits == 2, "failed fence was discarded");

    // Clear and last-user destruction wait for another thread's layout lease.
    b.acquire_layout();
    std::promise<void> entered;
    auto cleared = std::async(std::launch::async, [&] { entered.set_value(); b.clear("state"); });
    entered.get_future().wait();
    require(cleared.wait_for(20ms) == std::future_status::timeout, "clear ignored layout lease");
    b.release_layout(); cleared.get();
    require(b.free_bytes() == 64, "clear leaked host pages");
    b.release("full");
    b.acquire_layout();
    std::promise<void> releasing;
    auto released = std::async(std::launch::async, [&] { releasing.set_value(); b.release("state"); });
    releasing.get_future().wait();
    require(released.wait_for(20ms) == std::future_status::timeout, "destroy ignored layout lease");
    b.release_layout(); released.get();
    rejects([&] { b.alloc("full", 2); });
    b.destroy_if_unused();

    // Ordered stream keys replace older events; completed events prune.
    B c(storage, *storage, pools);
    auto old = std::make_shared<Event>(), latest = std::make_shared<Event>();
    c.acquire_layout(); c.release_layout(old, 7);
    c.acquire_layout(); c.release_layout(latest, 7);
    c.clear("full");
    require(old->waits == 0 && latest->waits == 1, "stream event replacement");
    auto completed = std::make_shared<Event>(); completed->done = true;
    c.acquire_layout(); c.release_layout(completed);
    c.acquire_layout(); c.release_layout(); c.clear("full");
    require(completed->waits == 0, "completed event not pruned");
    std::cout << "PASS host backing payload, pressure, peer gate, nested/cross-thread leases, events and teardown\n";
  } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
