// HiCache `file` storage scenarios, one JSON scenario per line; torch-free.
#include "qvac_grid/utils/json.h"
#include "qvac_grid/mem_cache/hicache_storage.h"
#include "qvac_grid/mem_cache/storage/backend_factory.h"
#include "qvac_grid/mem_cache/storage/lru_file_evictor.h"
#include "qvac_grid/common/sha256.h"
#include <cstdio>
#include <cstdlib>
#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include <sys/stat.h>
#include <sys/time.h>

using namespace qvac_grid;
namespace fs = std::filesystem;

// Fake payload pool: one byte page per page-start index.
class BytePool final : public HostKVCache {
 public:
  BytePool(std::int64_t page_size, std::int64_t dcp, std::int64_t page_bytes, std::string seed)
      : HostKVCache(1024 * page_size, page_size, dcp), page_bytes_(page_bytes), seed_(std::move(seed)) {}
  std::int64_t flat_data_page_bytes() const override { return page_bytes_; }
  void get_data_page(std::int64_t index, std::span<std::byte> page) const override {
    const auto data = bytes(index);
    if (page.size() != data.size()) throw std::invalid_argument("page size");
    std::copy(data.begin(), data.end(), page.begin());
  }
  void set_from_flat_data_page(std::int64_t index, std::span<const std::byte> page) override {
    if (static_cast<std::int64_t>(page.size()) != page_bytes_) throw std::invalid_argument("page size");
    pages_[index].assign(page.begin(), page.end());
  }
  std::vector<std::byte> bytes(std::int64_t index) const {
    if (const auto it = pages_.find(index); it != pages_.end()) return it->second;
    std::vector<std::byte> data(static_cast<std::size_t>(page_bytes_));
    for (std::size_t i = 0; i < data.size(); ++i)
      data[i] = static_cast<std::byte>((index * 131 + static_cast<std::int64_t>(i) * 7 +
                                        static_cast<std::int64_t>(seed_.size())) & 255);
    return data;
  }
  const std::map<std::int64_t, std::vector<std::byte>>& written() const { return pages_; }

 private:
  std::int64_t page_bytes_;
  std::string seed_;
  std::map<std::int64_t, std::vector<std::byte>> pages_;
};

std::string hex_of(std::span<const std::byte> data) {
  return sha256_hex(std::string_view(reinterpret_cast<const char*>(data.data()), data.size()));
}
std::string q(const std::string& s) { return json::quote_string(s); }
std::string fmt(double v) {
  char buf[64];
  std::snprintf(buf, sizeof(buf), "%.17g", v);
  return buf;
}
template <typename T, typename F>
std::string list(const T& values, F f) {
  std::string out = "[";
  bool first = true;
  for (const auto& v : values) { out += (first ? "" : ",") + f(v); first = false; }
  return out + "]";
}
std::vector<std::string> strings(const json::Value& v) {
  std::vector<std::string> out;
  for (const auto& s : v.array()) out.push_back(s.string());
  return out;
}

std::string listing(const std::string& dir) {
  std::vector<std::string> rows;
  for (const auto& entry : fs::directory_iterator(dir)) {
    const auto name = entry.path().filename().string();
    std::ifstream in(entry.path(), std::ios::binary);
    std::string data((std::istreambuf_iterator<char>(in)), {});
    rows.push_back("[" + q(name) + "," + std::to_string(data.size()) + "," + q(sha256_hex(data)) + "]");
  }
  std::sort(rows.begin(), rows.end());
  return list(rows, [](const auto& r) { return r; });
}

HiCacheStorageConfig make_config(const json::Value& c) {
  HiCacheStorageConfig config;
  config.tp_rank = c.at("tp_rank").integer();
  config.tp_size = c.at("tp_size").integer();
  config.pp_rank = c.at("pp_rank").integer();
  config.pp_size = c.at("pp_size").integer();
  config.attn_cp_rank = c.at("attn_cp_rank").integer();
  config.attn_cp_size = c.at("attn_cp_size").integer();
  config.is_mla_model = c.at("is_mla_model").boolean();
  if (!c.at("model_name").is_null()) config.model_name = c.at("model_name").string();
  if (!c.at("extra_config").is_null()) config.extra_config = c.at("extra_config").object();
  config.dcp_size = c.at("dcp_size").integer();
  config.dcp_rank = c.at("dcp_rank").integer();
  if (!c.at("logical_page_size").is_null()) config.logical_page_size = c.at("logical_page_size").integer();
  if (!c.at("rank_replicated").is_null()) config.rank_replicated = c.at("rank_replicated").boolean();
  return config;
}

PoolTransfer transfer(const json::Value& t) {
  PoolTransfer result;
  result.name = t.at("name").string();
  if (!t.at("keys").is_null()) result.keys = strings(t.at("keys"));
  result.hit_policy = t.at("policy").string() == "trailing_pages" ? PoolHitPolicy::TrailingPages
                    : t.at("policy").string() == "block_groups" ? PoolHitPolicy::BlockGroups
                                                                 : PoolHitPolicy::AllPages;
  if (!t.at("host").is_null()) {
    auto host = std::make_shared<std::vector<std::int64_t>>();
    for (const auto& i : t.at("host").array()) host->push_back(i.integer());
    result.host_indices = host;
  }
  return result;
}

std::string run(const json::Value& s) {
  const std::string dir = s.at("dir").string();
  if (s.at("env_dir").boolean()) ::setenv("SGLANG_HICACHE_FILE_BACKEND_STORAGE_DIR", dir.c_str(), 1);
  else ::unsetenv("SGLANG_HICACHE_FILE_BACKEND_STORAGE_DIR");
  std::unique_ptr<HiCacheStorage> backend;
  try {
    // Build (and validate) the storage config before calling the factory.
    const auto config = make_config(s.at("config"));
    config.validate();
    backend = StorageBackendFactory::create_backend(s.at("backend").string(), config, nullptr);
  } catch (const std::invalid_argument& e) {
    return std::string("{\"error\":") + q(e.what()) + "}";
  }
  auto* file = dynamic_cast<HiCacheFile*>(backend.get());
  std::map<std::string, std::shared_ptr<BytePool>> pools;
  for (const auto& p : s.at("pools").array()) {
    auto pool = std::make_shared<BytePool>(p.at("page").integer(), p.at("dcp").integer(),
                                           p.at("bytes").integer(), p.at("name").string());
    pools[p.at("name").string()] = pool;
    backend->register_mem_host_pool_v2(pool, p.at("name").string());
  }
  const auto evictor = [&] {
    const auto& e = file->evictor();
    return "[" + std::string(e.enabled() ? "true" : "false") + "," + std::to_string(e.max_size_bytes()) +
           "," + std::to_string(e.min_free_bytes()) + "," + fmt(e.eviction_ratio()) + "," +
           std::to_string(e.total_bytes()) + "," +
           list(e.entries(), [](const auto& kv) { return "[" + q(kv.first) + "," + std::to_string(kv.second) + "]"; }) + "]";
  };
  std::string out = "{\"config\":[" + q(file->config_suffix()) + "," + q(file->tp_config_suffix()) + "," +
                    (file->enable_metadata_cache() ? "true" : "false") + "],\"ops\":[";
  bool first = true;
  for (const auto& op : s.at("ops").array()) {
    const auto kind = op.at("op").string();
    std::string result;
    try {
      if (kind == "set") {
        std::vector<std::byte> data(op.at("size").integer());
        for (std::size_t i = 0; i < data.size(); ++i)
          data[i] = static_cast<std::byte>((op.at("fill").integer() + static_cast<std::int64_t>(i)) & 255);
        result = backend->set(op.at("key").string(), data) ? "true" : "false";
      } else if (kind == "get") {
        std::vector<std::byte> data(op.at("size").integer());
        result = backend->get(op.at("key").string(), data) ? q(hex_of(data)) : "null";
      } else if (kind == "exists") {
        result = backend->exists(op.at("key").string()) ? "true" : "false";
      } else if (kind == "batch_exists") {
        result = std::to_string(backend->batch_exists(strings(op.at("keys"))));
      } else if (kind == "exists_v2") {
        std::vector<PoolTransfer> transfers;
        for (const auto& t : op.at("transfers").array()) transfers.push_back(transfer(t));
        const auto r = backend->batch_exists_v2(strings(op.at("keys")), &transfers);
        result = "[" + std::to_string(r.kv_hit_pages) + "," +
                 list(r.extra_pool_hit_pages, [](const auto& kv) { return "[" + q(kv.first) + "," + std::to_string(kv.second) + "]"; }) +
                 "," + list(*r.restorable_prefix_pages, [](auto p) { return std::to_string(p); }) + "]";
      } else if (kind == "get_v2" || kind == "set_v2") {
        std::vector<PoolTransfer> transfers;
        for (const auto& t : op.at("transfers").array()) transfers.push_back(transfer(t));
        const auto r = kind == "get_v2" ? backend->batch_get_v2(transfers) : backend->batch_set_v2(transfers);
        result = list(r, [](const auto& kv) {
          return "[" + q(kv.first) + "," + list(kv.second, [](bool b) { return std::string(b ? "true" : "false"); }) + "]";
        });
      } else if (kind == "clear") {
        result = backend->clear() ? "true" : "false";
      } else if (kind == "truncate" || kind == "unlink") {
        std::vector<std::string> existing;
        for (const auto& entry : fs::directory_iterator(dir))
          if (entry.path().filename().string().ends_with(".bin"))
            existing.push_back(entry.path().filename().string());
        std::sort(existing.begin(), existing.end());
        if (!existing.empty()) {
          const auto path = dir + "/" + existing[op.at("pick").integer() % existing.size()];
          if (kind == "truncate") fs::resize_file(path, op.at("size").integer());
          else fs::remove(path);
        }
        result = "null";
      } else if (kind == "pool") {
        const auto& pool = *pools.at(op.at("name").string());
        result = list(pool.written(), [](const auto& kv) { return "[" + std::to_string(kv.first) + "," + q(hex_of(kv.second)) + "]"; });
      } else {
        throw std::runtime_error("unknown op " + kind);
      }
    } catch (const std::invalid_argument& e) {
      result = std::string("{\"error\":") + q(e.what()) + "}";
    } catch (const std::out_of_range& e) {
      result = "{\"error\":\"KeyError\"}";
    }
    out += (first ? "" : ",") + std::string("[") + result + "," + listing(dir) + "," + evictor() + "]";
    first = false;
  }
  return out + "]}";
}

int main() {
  std::string line;
  while (std::getline(std::cin, line)) std::cout << run(json::parse(line)) << '\n';
  return 0;
}
