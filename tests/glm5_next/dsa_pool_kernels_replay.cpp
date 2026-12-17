#include "qvac_grid/mem_cache/dsa_kv_pool.h"
#include "qvac_grid/kernels/aot_kernel_package.h"
#include "qvac_grid/kernels/package_kernels.h"
#include "qvac_grid/model_loader/torch_checkpoint.h"
#include <ATen/cuda/CUDAGraph.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAFunctions.h>

#include <cstdlib>
#include <iostream>

using namespace qvac_grid;
int main() {
  try {
    const auto* manifest = std::getenv("QVAC_GRID_TEST_DSA_MANIFEST");
    const auto* fixture_dir = std::getenv("QVAC_GRID_TEST_DSA_POOL_FIXTURE");
    if (!manifest || !fixture_dir) {
      std::cout << "QVAC_GRID_TEST_SKIPPED: DSA manifest and fixture required\n";
      return 77;
    }
    const c10::cuda::CUDAGuard guard(0);
    const at::Device device(at::kCUDA, 0);
    auto package = std::make_shared<AotKernelPackage>(KernelManifest::from_file(manifest),
        std::filesystem::path(manifest).parent_path());
    PackageKernels kernels(package, 0);
    TorchCheckpoint fixture(fixture_dir);
    int count = 0;
    for (; fixture.contains("case" + std::to_string(count) + ".meta"); ++count) {
      const auto prefix = "case" + std::to_string(count) + ".";
      const auto meta = fixture.load(prefix + "meta", at::kCPU).contiguous();
      const auto* m = meta.const_data_ptr<std::int64_t>();
      DsaKvPoolDescriptor d;
      d.size = m[0]; d.page_size = m[1]; d.kv_lora_rank = m[2]; d.index_kpool = m[3];
      d.index_head_dim = 128; d.index_kpool_compress = d.index_kpool > 1;
      d.max_running_requests = 4; d.layer_ids = {17};
      DSATokenToKVPool pool(d, device);
      const auto get = [&](const std::string& name) { return fixture.load(prefix + name, device); };
      auto loc = get("loc"), idx_loc = get("index_loc"), key = get("key");
      auto idx_key = get("index_key"), scale = get("scale");
      const auto check = [&] {
        for (auto pair : {std::pair{pool.get_key_buffer(17), get("expected_kv")},
                          std::pair{pool.get_index_k_with_scale_buffer(17), get("expected_index")}})
          if (!at::equal(pair.first.contiguous().view(at::kByte), pair.second.contiguous().view(at::kByte)))
            throw std::runtime_error("DSA cache write differs from pinned upstream: " + prefix);
      };
      const auto write = [&] {
        pool.set_mla_kv_buffer(kernels, 17, loc, key, true);
        pool.set_index_k_scale_buffer(kernels, 17, idx_loc, idx_key, scale);
      };
      // Cover both PDL and ordinary launches, including the target runtime
      // skip-index argument before all constexpr strides and block width.
      pool.set_mla_kv_buffer(kernels, 17, loc.to(at::kInt), key, false);
      pool.set_index_k_scale_buffer(kernels, 17, idx_loc, idx_key, scale);
      check();
      pool.get_key_buffer(17).zero_(); pool.get_index_k_with_scale_buffer(17).zero_();
      write(); check();
      c10::cuda::device_synchronize();
      const auto capture_stream = c10::cuda::getStreamFromPool(false, 0);
      const c10::cuda::CUDAStreamGuard capture_guard(capture_stream);
      at::cuda::CUDAGraph graph;
      graph.capture_begin(at::cuda::graph_pool_handle(), cudaStreamCaptureModeThreadLocal);
      write();
      graph.capture_end();
      pool.get_key_buffer(17).zero_(); pool.get_index_k_with_scale_buffer(17).zero_();
      graph.replay(); check();
      // Addresses stay fixed while source rows and locations change on replay.
      key.zero_(); idx_key.zero_(); scale.zero_();
      graph.replay(); capture_stream.synchronize();
      if (pool.get_key_buffer(17).count_nonzero().item<std::int64_t>() ||
          pool.get_index_k_with_scale_buffer(17).count_nonzero().item<std::int64_t>())
        throw std::runtime_error("DSA graph replay did not read updated cache-write inputs");
    }
    if (!count) throw std::runtime_error("empty DSA cache-write fixture");
    std::cout << "PASS " << count << " exact upstream NoPE/index writes and CUDA graph replays\n";
    return 0;
  } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
