// Separate rank processes, production scheduler sockets and real cache receipts.
#include "qvac_grid/distributed/cpu_group.h"
#include "qvac_grid/constrained/grammar_sync.h"
#include "hicache_test_controller.h"
#include <array>
#include <limits>
#include <numeric>
#include <thread>
#include <iostream>
#include <sys/wait.h>
#include <unistd.h>

using namespace qvac_grid;
using namespace hicache_test;
using namespace std::chrono_literals;
namespace ipc = scheduler_ipc;

int run_rank(int rank, int world, int failure, const std::string& gather_endpoint,
             const std::vector<std::string>& reply_endpoints) {
  try {
    ipc::Context context;
    ipc::Socket gather(context, rank == 0 ? ipc::SocketType::Pull : ipc::SocketType::Push);
    std::vector<ipc::Socket> sockets;
    if (rank == 0) {
      gather.bind(gather_endpoint);
      for (const auto& endpoint : reply_endpoints) {
        sockets.emplace_back(context, ipc::SocketType::Push);
        sockets.back().bind(endpoint);
      }
    } else {
      gather.connect(gather_endpoint);
      sockets.emplace_back(context, ipc::SocketType::Pull);
      sockets.back().connect(reply_endpoints.at(rank - 1));
    }
    std::vector<ipc::Socket*> replies;
    for (auto& socket : sockets) replies.push_back(&socket);
    CpuGroup group(rank, world, &gather, replies, failure ? 300ms : 5s);
    if (failure) {
      // Mismatched lengths or a missing rank must not publish a partial MIN.
      std::vector<I> values(rank == 1 && failure == 1 ? 2 : 1, 7);
      if (rank == 1 && failure == 2) { std::this_thread::sleep_for(600ms); return 0; }
      bool failed = false;
      try {
        if (failure == 3 && rank == 1) {
          std::array<double, 1> ratios{7.0}; group.all_reduce_min(ratios);
        } else group.all_reduce_min(values);
      } catch (const std::runtime_error&) { failed = true; }
      check(failed && std::all_of(values.begin(), values.end(), [](I v) { return v == 7; }), "failed collective published counts");
      failed = false;
      try { group.all_reduce_min(values); } catch (const std::runtime_error&) { failed = true; }
      check(failed, "failed CPU group was reused");
      return 0;
    }
    auto grammar = make_grammar_sync(rank, world, &gather, replies, 5s);
    for (int round = 0; round < 64; ++round) {
      if (rank == round % world) std::this_thread::sleep_for(1ms);
      std::array<I, 6> values{rank, -rank, I{1} << 40, -(I{1} << 40),
                             std::numeric_limits<I>::min(), std::numeric_limits<I>::max()};
      group.all_reduce_min(values);
      check(values == std::array<I, 6>{0, 1-world, I{1} << 40, -(I{1} << 40),
              std::numeric_limits<I>::min(), std::numeric_limits<I>::max()}, "signed MIN differs");
      group.all_reduce_min(std::span<I>{});
      std::array<double, 4> ratios{2.0 - rank * 0.125, -double(rank),
                                  1e-200 * (rank + 1), 1e200 * (rank + 1)};
      group.all_reduce_min(ratios);
      check(ratios == std::array<double, 4>{2.0 - (world - 1) * 0.125,
              double(1-world), 1e-200, 1e200}, "float64 MIN differs");
      // The two protocols share scheduler sockets but keep independent rounds.
      std::vector<std::uint8_t> states{std::uint8_t(rank == round % world ? 0 : 1)};
      grammar(states);
      check(states == std::vector<std::uint8_t>{0}, "grammar/HiCache frames crossed");
    }

    auto full = std::make_shared<HostKVCache>(64, 1);
    auto owner = std::make_unique<Controller>(); auto* cc = owner.get();
    owner->device["kv"] = full;
    owner->group = std::make_shared<HostPoolGroup>(std::vector<PoolEntry>{
        {"kv", std::make_shared<HostKVCache>(64, 1), true, {}}});
    UnifiedRadixCache::AllocatorPort port;
    port.free_kv = [full](const auto& v) { full->free(ids(v)); };
    port.available_size = [full] { return full->available_size(); };
    CacheInitParams params; params.tree_components = {ComponentType::FULL};
    UnifiedRadixCache cache(port, params);
    bool divergent = false;
    int reductions = 0;
    UnifiedRadixCache::HiCacheEventSync sync;
    sync.tp_world_size = world;
    sync.all_reduce = [&](std::span<I> values) {
      ++reductions;
      if (divergent && rank == world - 1) {
        values[values.size()-2] = 1;
        values.back() = -1;
      }
      group.all_reduce_min(values);
    };
    cache.set_hicache_event_sync(std::move(sync));
    cache.check_hicache_events(); // Feature off: no collective, even with a group.
    check(reductions == 0, "feature-off cache entered a collective");
    cache.init_hicache(std::move(owner), "write_through"); // Must retain startup binding.
    for (int round = 0; round < 32; ++round) {
      std::vector<I> key(16); std::iota(key.begin(), key.end(), 100 + round * 16);
      const auto slots = full->alloc(16);
      cache.insert(key, std::vector<std::int32_t>(slots->begin(), slots->end()), {}, 0);
      cache.flush_pending_backups();
      if (rank != round % world) cc->wa.front().finish_event->synchronize();
      cache.check_hicache_events();
      check(cache.transfers_in_flight(), "lagging peer did not retain receipt");
      check(cache.evict(EvictParams{.num_tokens=16}).num_tokens_evicted == 0, "source lock retired early");
      check(cache.evict_host(16) == 0, "pending host slots reclaimed");
      cc->wa.front().finish_event->synchronize();
      cache.check_hicache_events();
      check(!cache.transfers_in_flight(), "agreed receipts not retired");
      check(cache.evict(EvictParams{.num_tokens=16}).num_tokens_evicted == 16, "completed source not demoted");
      check(cache.evict_host(16) == 16, "completed host copy not reclaimed");
    }
    divergent = true;
    bool rejected = false;
    try { cache.check_hicache_events(); } catch (const std::runtime_error&) { rejected = true; }
    check(rejected, "peer digest mismatch was accepted");
    // Ensure the final result reaches every peer before rank zero closes ZMQ.
    if (rank == 0) {
      for (int i = 1; i < world; ++i) check(gather.poll(5s) && gather.receive_bytes().has_value(), "missing receipt");
    } else {
      std::array<std::byte, 1> receipt{};
      check(gather.send_bytes(receipt), "receipt send failed");
      std::this_thread::sleep_for(10ms);
    }
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "CPU group rank " << rank << ": " << error.what() << '\n';
    return 1;
  }
}

// CustomCpuGroupFactory: two groups reduce on separate threads; a freed set
// is reused once every rank closed it.
int run_factory_rank(int rank, int world, const std::vector<std::string>& gathers,
                     const std::vector<std::string>& replies, const std::string& receipts) {
  try {
    ipc::Context context;
    // Peers confirm their last replies before rank 0 closes (ZMQ linger 0).
    // The receipt path connects first, so a peer's receipt never waits on a
    // late bind while its sender exits.
    ipc::Socket receipt(context, rank == 0 ? ipc::SocketType::Pull : ipc::SocketType::Push);
    if (rank == 0) receipt.bind(receipts);
    else receipt.connect(receipts);
    std::vector<CpuGroupEndpoints> reserved;
    for (std::size_t g = 0; g < gathers.size(); ++g) {
      CpuGroupEndpoints set{rank, world, &context, gathers[g], {}, 5s};
      for (int peer = 1; peer < world; ++peer)
        set.reply_endpoints.push_back(replies[g * (world - 1) + peer - 1]);
      reserved.push_back(std::move(set));
    }
    CustomCpuGroupFactory factory(std::move(reserved));
    const auto pair = [&](CustomCpuGroup& x, CustomCpuGroup& y, I base) {
      std::array<I, 2> a{base + rank, -rank}, b{base - rank, rank};
      std::thread first([&] { x.all_reduce_min(a); });
      std::thread second([&] { y.all_reduce_min(b); });
      first.join();
      second.join();
      check(a == std::array<I, 2>{base, 1 - world} && b == std::array<I, 2>{base + 1 - world, 0},
            "custom group reductions differ");
    };
    auto hits = factory.create(), completion = factory.create();
    pair(*hits, *completion, 100);
    hits.reset();
    std::array<I, 1> barrier{rank};
    completion->all_reduce_min(barrier);  // every rank has closed set 0
    auto reused = factory.create(), last = factory.create();
    bool exhausted = false;
    try { (void)factory.create(); } catch (const std::runtime_error&) { exhausted = true; }
    check(exhausted, "factory created more groups than reserved");
    pair(*reused, *last, 200);
    if (rank == 0) {
      for (int i = 1; i < world; ++i)
        check(receipt.poll(5s) && receipt.receive_bytes().has_value(), "missing receipt");
    } else {
      std::array<std::byte, 1> byte{};
      check(receipt.send_bytes(byte), "receipt send failed");
      std::this_thread::sleep_for(100ms);
    }
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "custom group rank " << rank << ": " << error.what() << '\n';
    return 1;
  }
}

bool factory_processes() {
  constexpr int world = 3, sets = 3;
  std::vector<ipc::IpcEndpoint> endpoints;
  std::vector<std::string> gathers, replies;
  for (int g = 0; g < sets; ++g) {
    endpoints.push_back(ipc::IpcEndpoint::unique("qvac-grid-custom-group"));
    gathers.push_back(endpoints.back().endpoint());
    for (int peer = 1; peer < world; ++peer) {
      endpoints.push_back(ipc::IpcEndpoint::unique("qvac-grid-custom-reply"));
      replies.push_back(endpoints.back().endpoint());
    }
  }
  const auto receipts = ipc::IpcEndpoint::unique("qvac-grid-custom-receipt");
  std::vector<pid_t> children;
  for (int rank = 0; rank < world; ++rank) {
    const auto pid = ::fork();
    if (pid < 0) throw std::runtime_error("fork failed");
    if (pid == 0) std::_Exit(run_factory_rank(rank, world, gathers, replies, receipts.endpoint()));
    children.push_back(pid);
  }
  bool passed = true;
  for (auto pid : children) {
    int status = 0;
    passed &= ::waitpid(pid, &status, 0) == pid && WIFEXITED(status) && WEXITSTATUS(status) == 0;
  }
  return passed;
}

int main() {
  CpuGroup identity(0, 1, nullptr, {}, 1s);
  std::array<I, 2> values{7, -9}; identity.all_reduce_min(values);
  check(values == std::array<I, 2>{7, -9}, "TP1 is not identity");
  bool passed = true;
  for (int failure : {0, 1, 2, 3}) {
    const int world = failure ? 2 : 3;
    const auto gather = ipc::IpcEndpoint::unique("qvac-grid-hicache-cpu");
    std::vector<ipc::IpcEndpoint> endpoints;
    std::vector<std::string> replies;
    for (int i = 1; i < world; ++i) {
      endpoints.push_back(ipc::IpcEndpoint::unique("qvac-grid-hicache-reply"));
      replies.push_back(endpoints.back().endpoint());
    }
    std::vector<pid_t> children;
    for (int rank = 0; rank < world; ++rank) {
      const auto pid = ::fork();
      if (pid < 0) throw std::runtime_error("fork failed");
      if (pid == 0) std::_Exit(run_rank(rank, world, failure, gather.endpoint(), replies));
      children.push_back(pid);
    }
    for (auto pid : children) {
      int status = 0;
      passed &= ::waitpid(pid, &status, 0) == pid && WIFEXITED(status) && WEXITSTATUS(status) == 0;
    }
  }
  passed &= factory_processes();
  std::cout << "HiCache CPU-group processes/receipt retention/failure/custom groups: "
            << (passed ? "pass" : "FAIL") << '\n';
  return passed ? 0 : 1;
}
