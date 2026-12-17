// HiCache `file` storage with typed host pools: byte page bridge, round trip
// through the backend, corrupt objects and factory/environment rejections.
#include "qvac_grid/mem_cache/hicache_storage.h"
#include "qvac_grid/mem_cache/host_pool_payload.h"
#include "qvac_grid/mem_cache/storage/backend_factory.h"
#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <unistd.h>

using namespace qvac_grid;
using I = std::int64_t;
namespace fs = std::filesystem;

void check(bool ok, const char* what) {
  if (!ok) throw std::runtime_error(std::string("hicache storage smoke: ") + what);
}
template <class F> void rejects(F f, const char* what) {
  bool rejected = false;
  try { f(); } catch (const std::exception&) { rejected = true; }
  check(rejected, what);
}
HostTensorAllocator allocator = [](at::IntArrayRef dims, at::ScalarType dtype, std::optional<I>) {
  return at::empty(dims, at::TensorOptions().dtype(dtype));
};

std::vector<std::byte> tensor_bytes(const at::Tensor& t) {
  const auto flat = t.contiguous().view(at::kByte).reshape({-1});
  const auto* p = static_cast<const std::byte*>(flat.data_ptr());
  return {p, p + flat.numel()};
}

int main() {
  try {
    const char* tmp = std::getenv("TMPDIR");
    if (tmp == nullptr) {
      std::cout << "QVAC_GRID_TEST_SKIPPED: a workspace TMPDIR is required\n";
      return 77;
    }
    ::unsetenv("SGLANG_HICACHE_FILE_BACKEND_STORAGE_DIR");
    const fs::path dir = fs::path(tmp) / ("hicache_storage_smoke_" + std::to_string(::getpid()));
    fs::remove_all(dir);
    for (const auto* layout : {"layer_first", "page_first", "page_first_direct"}) {
      auto src = std::make_shared<MHATokenToKVPoolHost>(16, 4, MHAHostGeometry{3, 2, 8, at::kBFloat16},
                                                        layout, allocator);
      auto dst = std::make_shared<MHATokenToKVPoolHost>(16, 4, MHAHostGeometry{3, 2, 8, at::kBFloat16},
                                                        layout, allocator);
      for (const auto& b : src->get_hybrid_pool_buffer()) b.copy_(at::randn(b.sizes()).to(b.scalar_type()));
      for (const auto& b : dst->get_hybrid_pool_buffer()) b.zero_();
      const HostKVCache& base = *src;
      check(base.flat_data_page_bytes() == 2 * 3 * 4 * 2 * 8 * 2, "MHA flat page bytes");
      std::vector<std::byte> page(base.flat_data_page_bytes());
      base.get_data_page(4, page);
      check(page == tensor_bytes(src->get_data_page(4, true)), "MHA byte page equals T flat page");
      // The dummy flat data page: storage reads fill the pool's zeroed (pinned
      // when the pool is; unpinned here) page, not a fresh vector.
      check(!src->pin_memory(), "pools are unpinned unless the assembler pins them");
      const auto dummy = base.get_dummy_flat_data_page_bytes();
      const auto* dummy_tensor = static_cast<const at::Tensor*>(dummy.owner.get());
      check(dummy.bytes.size() == page.size() &&
                static_cast<const void*>(dummy.bytes.data()) == dummy_tensor->data_ptr() &&
                std::all_of(dummy.bytes.begin(), dummy.bytes.end(), [](std::byte b) { return b == std::byte{0}; }),
            "dummy page is the pool's zeroed tensor");

      HiCacheStorageConfig config;
      config.model_name = "org/model";
      config.extra_config = StorageExtraConfig{{"file_storage_path", json::Value(dir.string())}};
      auto backend = StorageBackendFactory::create_backend("file", config, src);
      backend->register_mem_host_pool_v2(src, "kv");
      auto host = std::make_shared<std::vector<I>>();
      for (I i = 4; i < 12; ++i) host->push_back(i);
      PoolTransfer t{"kv", host, {}, {}, std::vector<std::string>{"a", "b"}};
      check(backend->batch_set_v2({t}).at("kv") == std::vector<bool>{true, true}, "set pages");
      check(fs::file_size(dir / "a_org-model_0_1.bin") == page.size(), "object size");
      auto reader = StorageBackendFactory::create_backend("file", config, dst);
      reader->register_mem_host_pool_v2(dst, "kv");
      check(reader->batch_exists_v2({"a", "b", "c"}).kv_hit_pages == 2, "existing prefix");
      check(reader->batch_get_v2({t}).at("kv") == std::vector<bool>{true, true}, "get pages");
      check(at::equal(src->get_data_page(4, false), dst->get_data_page(4, false)) &&
                at::equal(src->get_data_page(8, false), dst->get_data_page(8, false)),
            "pages round trip through files");
      fs::resize_file(dir / "b_org-model_0_1.bin", 7);
      check(reader->batch_get_v2({t}).at("kv") == std::vector<bool>{true, false}, "short object rejected");
      check(backend->clear() && fs::is_empty(dir), "clear");
    }
    // LogicalHostPool pages are zero-byte presence markers.
    auto logical = std::make_shared<LogicalHostPool>(16, 4);
    check(logical->flat_data_page_bytes() == 0, "logical page bytes");
    check(logical->get_dummy_flat_data_page_bytes().bytes.empty(), "logical dummy page is empty");
    HiCacheStorageConfig config;
    config.extra_config = StorageExtraConfig{{"file_storage_path", json::Value(dir.string())}};
    auto backend = StorageBackendFactory::create_backend("file", config, logical);
    backend->register_mem_host_pool_v2(logical, "kv");
    auto host = std::make_shared<std::vector<I>>(std::vector<I>{0, 1, 2, 3});
    check(backend->batch_set_v2({{"kv", host, {}, {}, std::vector<std::string>{"z"}}}).at("kv")[0],
          "logical marker");
    check(fs::file_size(dir / "z__0_1.bin") == 0, "zero-byte marker");
    rejects([&] { (void)HostKVCache(8, 1).flat_data_page_bytes(); }, "index-only pool page IO");
    rejects([&] { (void)StorageBackendFactory::create_backend("mooncake", config, logical); }, "unported backend");
    rejects([&] { (void)StorageBackendFactory::create_backend("bogus", config, logical); }, "unknown backend");
    ::setenv("SGLANG_HICACHE_FILE_BACKEND_MAX_SIZE", "1G", 1);
    rejects([&] { (void)StorageBackendFactory::create_backend("file", config, logical); }, "behavior env");
    ::unsetenv("SGLANG_HICACHE_FILE_BACKEND_MAX_SIZE");
    HiCacheStorageConfig no_path;
    rejects([&] { (void)StorageBackendFactory::create_backend("file", no_path, logical); },
            "no default storage directory");
    fs::remove_all(dir);
    std::cout << "HiCache storage smoke passed\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
