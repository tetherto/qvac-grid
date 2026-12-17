// HiCache controller storage half (storage workers and hybrid overrides)
// with CPU host pools and the `file` backend: backup, restart and prefetch
// round trip, partial/miss/cancelled prefetches, a trailing-page sidecar,
// reset/detach/reattach, extra-config parsing, and TP2 MIN agreement over
// dedicated IPC groups (two ranks as threads).
#include "qvac_grid/managers/cache_controller_storage.h"
#include "qvac_grid/distributed/cpu_group.h"
#include "qvac_grid/mem_cache/host_pool_payload.h"
#include "qvac_grid/mem_cache/storage_hash.h"

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <numeric>
#include <thread>
#include <unistd.h>

using namespace qvac_grid;
using namespace std::chrono_literals;
using I = std::int64_t;
namespace fs = std::filesystem;
namespace ipc = scheduler_ipc;

namespace {
constexpr I kPage = 4;

void check(bool ok, const std::string& what) {
  if (!ok) throw std::runtime_error("hicache controller storage smoke: " + what);
}
template <class F> void rejects(F f, const std::string& what) {
  bool rejected = false;
  try { f(); } catch (const std::exception&) { rejected = true; }
  check(rejected, what + " was accepted");
}
HostTensorAllocator allocator = [](at::IntArrayRef dims, at::ScalarType dtype, std::optional<I>) {
  return at::empty(dims, at::TensorOptions().dtype(dtype));
};
std::shared_ptr<MHATokenToKVPoolHost> mha(I size) {
  auto pool = std::make_shared<MHATokenToKVPoolHost>(size, kPage, MHAHostGeometry{2, 2, 8, at::kBFloat16},
                                                     "layer_first", allocator);
  for (const auto& b : pool->get_hybrid_pool_buffer()) b.copy_(at::randn(b.sizes()).to(b.scalar_type()));
  return pool;
}
std::shared_ptr<HostPoolGroup> group(std::shared_ptr<HostKVCache> kv,
                                     std::shared_ptr<HostKVCache> swa = nullptr) {
  std::vector<PoolEntry> entries{{"kv", std::move(kv), true, {}}};
  if (swa) entries.push_back({"swa", std::move(swa), false, {}});
  return std::make_shared<HostPoolGroup>(std::move(entries));
}
HiCacheStorageConfig config(const fs::path& dir, I tp_rank = 0, I tp_size = 1) {
  HiCacheStorageConfig c;
  c.tp_rank = tp_rank;
  c.tp_size = tp_size;
  c.model_name = "org/model";
  c.extra_config = StorageExtraConfig{{"file_storage_path", json::Value(dir.string())}};
  return c;
}
std::vector<I> tokens(I n, I base = 100) {
  std::vector<I> t(static_cast<std::size_t>(n));
  std::iota(t.begin(), t.end(), base);
  return t;
}
std::vector<std::string> hashes(const std::vector<I>& t) {
  return mem_cache::get_storage_hash_str(t, std::nullopt, std::nullopt, std::nullopt, kPage);
}
template <class Q> auto take(Q& queue, const std::string& what) {
  auto item = queue.get(20s);
  check(item.has_value() && *item, "timed out waiting for " + what);
  return *item;
}
bool same_page(const MHATokenToKVPoolHost& a, I ai, const MHATokenToKVPoolHost& b, I bi) {
  return at::equal(a.get_data_page(ai, false), b.get_data_page(bi, false));
}

struct Prefetched {
  CacheControllerStorage::PrefetchPtr op;
  std::vector<std::shared_ptr<PrefetchAck>> acks;
};
// Scheduler side of one prefetch: drain the hit, allocate, run the IO and
// collect acks until completed_req.
Prefetched run_prefetch(CacheControllerStorage& storage, const std::string& rid, std::vector<I> t,
                        std::optional<std::vector<PoolTransfer>> pools = {}, bool terminate = false) {
  auto op = storage.prefetch(rid, std::move(t), std::nullopt, std::nullopt, std::nullopt, std::move(pools));
  auto hit = take(storage.prefetch_hit_queue(), "hit " + rid);
  check(hit == op, "hit queue returned another operation");
  Prefetched result{op, {}};
  if (op->storage_hit_count == 0) return result;
  auto [host, len] = storage.allocate_storage_hit(*op, op->storage_hit_count, false, 0, {});
  check(host && len == op->storage_hit_count, "hit allocation");
  op->host_indices = host;
  if (terminate) storage.terminate_prefetch(*op);
  storage.prefetch_buffer().put(op);
  for (;;) {
    auto ack = take(storage.ack_prefetch_queue(), "ack " + rid);
    check(ack->operation == op && ack->rid == rid, "ack for another operation");
    result.acks.push_back(ack);
    if (ack->completed_req.value_or(false)) break;
  }
  return result;
}

void config_parsing(const fs::path& dir) {
  auto parsed = parse_storage_backend_extra_config(
      R"({"prefetch_threshold": 512, "prefetch_timeout_base": 2, "hicache_storage_pass_prefix_keys": true, "file_storage_path": "/x"})");
  check(parsed.prefetch_threshold == 512 && parsed.prefetch_timeout_base == 2.0 &&
            parsed.prefetch_timeout_per_ki_token == 0.25 && parsed.hicache_storage_pass_prefix_keys &&
            parsed.extra_config.size() == 1 && parsed.extra_config.contains("file_storage_path"),
        "inline extra config");
  check(parse_storage_backend_extra_config(std::nullopt).prefetch_threshold == 256, "default extra config");
  const auto file = dir / "extra.json";
  std::ofstream(file) << R"({"prefetch_timeout_per_ki_token": 0.5})";
  check(parse_storage_backend_extra_config("@" + file.string()).prefetch_timeout_per_ki_token == 0.5,
        "@file extra config");
  rejects([] { (void)parse_storage_backend_extra_config(R"({"prefetch_threshold": 1.5})"); }, "float threshold");
  rejects([] { (void)parse_storage_backend_extra_config(R"({"prefetch_timeout_base": "1"})"); }, "string timeout");
  rejects([] { (void)parse_storage_backend_extra_config(R"({"hicache_storage_pass_prefix_keys": 1})"); },
          "int prefix-keys flag");
  rejects([] { (void)parse_storage_backend_extra_config("[1]"); }, "non-object extra config");
  std::ofstream(dir / "extra.toml") << "a = 1\n";
  rejects([&] { (void)parse_storage_backend_extra_config("@" + (dir / "extra.toml").string()); }, "TOML file");
  std::ofstream(dir / "extra.ini") << "a = 1\n";
  rejects([&] { (void)parse_storage_backend_extra_config("@" + (dir / "extra.ini").string()); }, "unknown format");
}

void single_rank(const fs::path& dir) {
  auto source = mha(64);
  auto writer_group = group(source);
  CacheControllerStorage writer(writer_group, kPage);
  check(writer.dead_storage_workers().empty() && !writer.enable_storage(), "detached state");
  rejects([&] { (void)writer.prefetch("x", tokens(4)); }, "prefetch without storage");
  writer.attach_storage_backend("file", config(dir), 2);
  rejects([&] { writer.attach_storage_backend("file", config(dir)); }, "double attach");
  check(writer.prefetch_threshold() == kPage && writer.prefetch_capacity_limit() == 32 &&
            !writer.backup_skip(), "attach parameters");

  // Backup 3 pages (write_storage -> backup worker -> ack).
  const auto t = tokens(12);
  const auto h = hashes(t);
  auto host = writer_group->alloc(12);
  const auto id = writer.write_storage(host, t, h);
  auto backed = take(writer.ack_backup_queue(), "backup ack");
  check(backed->id == id && backed->completed_tokens == 12, "backup completed tokens");
  for (const auto& key : h) check(fs::exists(dir / (key + "_org-model_0_1.bin")), "page object " + key);

  // A restarted rank: fresh pools read the pages back.
  auto target = mha(64);
  for (const auto& b : target->get_hybrid_pool_buffer()) b.zero_();
  auto reader_group = group(target);
  CacheControllerStorage reader(reader_group, kPage);
  reader.attach_storage_backend("file", config(dir));
  check(reader.prefetch_threshold() == 256, "default threshold");
  auto full = run_prefetch(reader, "full", tokens(16));
  check(full.op->storage_hit_count == 12 && full.op->hash_value == h &&
            full.op->all_hash_values->size() == 4, "hit stops at the first missing page");
  check(full.acks.size() == 2 && full.acks[0]->completed_tokens == 12 &&
            !full.acks[0]->pool_hits && full.acks[1]->completed_req == true,
        "one batch ack, no sidecar ack, then completion");
  for (I p = 0; p < 3; ++p)
    check(same_page(*source, host->at(p * kPage), *target, full.op->host_indices->at(p * kPage)),
          "page bytes round trip");
  check(full.op->query_pool_hit_pages == std::map<std::string, I>{{"kv", 3}}, "pool verdicts");

  auto miss = run_prefetch(reader, "miss", tokens(8, 900));
  check(miss.op->storage_hit_count == 0 && miss.op->hash_value.empty(), "miss");

  auto cancelled = run_prefetch(reader, "cancel", tokens(12), {}, true);
  check(cancelled.acks.size() == 2 && cancelled.acks[0]->completed_tokens == 0 &&
            cancelled.acks[1]->completed_req == true, "cancelled transfer still acks");
  auto [done, kept] = reader.terminate_prefetch(*cancelled.op);
  check(done == 0 && kept.size() == 3, "terminate returns completion and hashes");

  // Host bounce bookkeeping.
  const auto before = reader_group->available_size();
  reader.free_prefetch_host_buffers(*cancelled.op, cancelled.op->host_indices);
  check(reader_group->available_size() == before + 12, "free prefetch host buffers");
  reader.append_host_mem_release(full.op->host_indices);
  check(reader.host_mem_release_queue().qsize() == 3, "release split per page");
  reader.prefetch_tokens_occupied = 32;
  check(reader.prefetch_rate_limited(), "rate limited at half the host pool");
  auto partial_op = reader.prefetch("partial", tokens(12));
  (void)take(reader.prefetch_hit_queue(), "partial hit");
  auto drained = reader_group->alloc(reader_group->available_size() - 8);
  auto [none, none_len] = reader.allocate_storage_hit(*partial_op, 12, false, 0, {});
  check(!none && none_len == 12, "full allocation fails without eviction");
  I evicted = 0;
  auto [part, part_len] = reader.allocate_storage_hit(*partial_op, 12, true, 4,
                                                      [&](I n) { evicted = n; return I{0}; });
  check(evicted == 12 && part && part_len == 8 && part->size() == 8, "partial allocation");

  // Reset with queued work clears the queues and restarts the workers.
  reader.append_host_mem_release(part);
  reader.reset();
  check(reader.host_mem_release_queue().empty() && reader.prefetch_tokens_occupied == 0 &&
            reader.dead_storage_workers().empty(), "reset clears");
  reader_group->free(drained);
  check(run_prefetch(reader, "after-reset", tokens(12)).op->storage_hit_count == 12, "usable after reset");
  // A stop wakes every worker: no reset waits out a 1 s queue poll (the
  // sync worker re-checks the IO worker's liveness when it exits).
  for (int i = 0; i < 20; ++i) {
    const auto start = std::chrono::steady_clock::now();
    reader.reset();
    check(std::chrono::steady_clock::now() - start < 500ms, "reset does not wait out a queue poll");
  }

  // Detach is idempotent; re-attach starts fresh workers.
  reader.detach_storage_backend();
  reader.detach_storage_backend();
  check(!reader.enable_storage() && reader.dead_storage_workers().empty(), "detached");
  check(!reader.clear_storage_backend(), "clear needs storage");
  reader.attach_storage_backend("file", config(dir));
  check(run_prefetch(reader, "reattach", tokens(12)).op->storage_hit_count == 12, "usable after reattach");
  rejects([&] {
    auto c = config(dir);
    c.dcp_size = 2;
    CacheControllerStorage other(group(mha(16)), kPage);
    other.attach_storage_backend("file", c);
  }, "DCP storage");
  rejects([&] {
    CacheControllerStorage other(group(mha(16)), kPage);
    other.attach_storage_backend("mooncake", config(dir));
  }, "unported backend");
  check(reader.clear_storage_backend() && fs::is_empty(dir), "clear storage");
}

void trailing_sidecar(const fs::path& dir) {
  // KV anchor plus an independent window pool keeping the last two pages.
  auto kv = mha(64), swa = mha(32);
  auto writer_group = group(kv, swa);
  CacheControllerStorage writer(writer_group, kPage);
  writer.attach_storage_backend("file", config(dir));
  check(writer.extra_host_mem_release_queues().size() == 1, "sidecar release queue");
  const auto t = tokens(12, 500);
  const auto h = hashes(t);
  auto host = writer_group->alloc(12);
  auto window = writer_group->alloc(8, std::string("swa"));
  PoolTransfer swa_write{"swa", window, {}, {}, std::vector<std::string>{h[1], h[2]},
                         PoolHitPolicy::TrailingPages};
  (void)writer.write_storage(host, t, h, std::nullopt, std::vector<PoolTransfer>{swa_write});
  auto backed = take(writer.ack_backup_queue(), "sidecar backup ack");
  check(backed->completed_tokens == 12 && backed->pool_storage_result.extra_pool_hit_pages.at("swa") == 2,
        "sidecar backup");

  auto kv2 = mha(64), swa2 = mha(32);
  for (const auto& b : swa2->get_hybrid_pool_buffer()) b.zero_();
  auto reader_group = group(kv2, swa2);
  CacheControllerStorage reader(reader_group, kPage);
  reader.attach_storage_backend("file", config(dir));
  auto read_window = reader_group->alloc(8, std::string("swa"));
  PoolTransfer swa_read{"swa", read_window, {}, {}, std::vector<std::string>{"", ""},
                        PoolHitPolicy::TrailingPages};
  auto got = run_prefetch(reader, "swa", tokens(12, 500), std::vector<PoolTransfer>{swa_read});
  check(got.op->storage_hit_count == 12, "trailing restorable hit");
  check(got.acks.size() == 3 && got.acks[1]->pool_hits &&
            got.acks[1]->pool_hits->at("swa") == 2 && got.acks[1]->pool_hits->at("kv") == 0,
        "sidecar ack reduced over the pool schema");
  const auto& read = got.op->pool_transfers->front();
  check(read.keys == std::vector<std::string>({h[1], h[2]}), "trailing keys re-aligned to the hit");
  for (I p = 0; p < 2; ++p)
    check(same_page(*swa, window->at(p * kPage), *swa2, read.host_indices->at(p * kPage)),
          "window bytes round trip");
  // A shorter request: the window ends at page 2 of 3, whose prefix (pages
  // 0,1) was never stored for the window, so no prefix is restorable.
  auto short_window = reader_group->alloc(8, std::string("swa"));
  auto shorter = run_prefetch(reader, "swa-short", tokens(8, 500),
      std::vector<PoolTransfer>{{"swa", short_window, {}, {}, std::vector<std::string>{"", ""},
                                 PoolHitPolicy::TrailingPages}});
  check(shorter.op->storage_hit_count == 0, "no restorable trailing prefix");
}

int rank_main(int rank, const fs::path& dir, const std::vector<std::vector<std::string>>& endpoints) {
  ipc::Context context;
  int calls = 0;
  auto factory = [&]() -> StorageAllReduceMin {
    const auto& set = endpoints.at(static_cast<std::size_t>(calls++ % 2));
    auto group = std::make_shared<CustomCpuGroup>(CpuGroupEndpoints{
        rank, 2, &context, set.front(), {set.begin() + 1, set.end()}, 10s});
    return [group](std::span<I> values) { group->all_reduce_min(values); };
  };
  auto source = mha(64);
  auto pools = group(source);
  CacheControllerStorage storage(pools, kPage, factory);
  storage.attach_storage_backend("file", config(dir, rank, 2));
  // Rank 1 stores one page fewer; both ranks must agree on the shorter hit.
  const auto t = tokens(12, 700);
  const auto h = hashes(t);
  const I stored = rank == 0 ? 12 : 8;
  auto host = pools->alloc(stored);
  (void)storage.write_storage(host, t, std::vector<std::string>(h.begin(), h.begin() + stored / kPage));
  check(take(storage.ack_backup_queue(), "TP2 backup")->completed_tokens == stored, "TP2 backup");
  auto got = run_prefetch(storage, "tp2", t);
  check(got.op->storage_hit_count == 8 && got.op->hash_value.size() == 2, "TP2 MIN hit");
  check(got.acks.front()->completed_tokens == 8, "TP2 MIN completion");
  storage.detach_storage_backend();
  return 0;
}

void two_ranks(const fs::path& dir) {
  std::vector<ipc::IpcEndpoint> owned;
  std::vector<std::vector<std::string>> endpoints(2);
  for (auto& set : endpoints)
    for (int i = 0; i < 2; ++i) {
      owned.push_back(ipc::IpcEndpoint::unique("qvac-grid-hicache-storage-test"));
      set.push_back(owned.back().endpoint());
    }
  std::exception_ptr errors[2];
  std::thread ranks[2];
  for (int r = 0; r < 2; ++r)
    ranks[r] = std::thread([&, r] {
      try { rank_main(r, dir, endpoints); } catch (...) { errors[r] = std::current_exception(); }
    });
  for (auto& thread : ranks) thread.join();
  for (auto& error : errors)
    if (error) std::rethrow_exception(error);
}
}  // namespace

int main() {
  try {
    const char* tmp = std::getenv("TMPDIR");
    if (tmp == nullptr) {
      std::cout << "QVAC_GRID_TEST_SKIPPED: a workspace TMPDIR is required\n";
      return 77;
    }
    ::unsetenv("SGLANG_HICACHE_FILE_BACKEND_STORAGE_DIR");
    const fs::path root = fs::path(tmp) / ("hicache_controller_storage_" + std::to_string(::getpid()));
    fs::remove_all(root);
    for (const auto* sub : {"config", "single", "sidecar", "tp2"}) fs::create_directories(root / sub);
    config_parsing(root / "config");
    single_rank(root / "single");
    trailing_sidecar(root / "sidecar");
    two_ranks(root / "tp2");
    fs::remove_all(root);
    std::cout << "HiCache controller storage smoke passed\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
