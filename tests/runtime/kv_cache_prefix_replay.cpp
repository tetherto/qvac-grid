#include "qvac_grid/kernels/kv_cache_prefix.h"
#include "qvac_grid/mem_cache/paged_attention_kv_pool.h"
#include "qvac_grid/kernels/package_kernels.h"
#include "qvac_grid/layers/radix_attention.h"
#include "qvac_grid/mem_cache/kv/router.h"
#include "qvac_grid/model_loader/safetensors.h"
#include <ATen/cuda/CUDAGraph.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAFunctions.h>
#include <cstring>
#include <iostream>

using namespace qvac_grid;
namespace {
struct Fixture {
  SafetensorsFile file;
  explicit Fixture(const std::filesystem::path& path) : file(path) {}
  at::Tensor get(const std::string& name) const {
    const auto& info = file.tensor(name);
    const auto dtype = info.dtype == "BF16" ? at::kBFloat16 : info.dtype == "F16" ? at::kHalf :
        info.dtype == "F32" ? at::kFloat : info.dtype == "U8" ? at::kByte : at::kLong;
    auto host = at::empty(info.shape, at::TensorOptions().dtype(dtype));
    const auto bytes = file.data(name);
    if (bytes.size() != host.nbytes()) throw std::runtime_error("fixture dtype mismatch");
    std::memcpy(host.data_ptr(), bytes.data(), bytes.size());
    return host.to(at::Device(at::kCUDA, 0));
  }
};
at::Tensor strided(const at::Tensor& x) { return at::stack({x, x}, -1).select(-1, 0); }
void check_equal(const at::Tensor& a, const at::Tensor& b) {
  if (a.scalar_type() != b.scalar_type() || a.sizes() != b.sizes() ||
      !at::equal(a.contiguous().view(at::kByte), b.contiguous().view(at::kByte)))
    throw std::runtime_error("prefix KV cache differs from T");
}
}
int main(int argc, char** argv) {
  if (argc != 3) return 2;
  if (!c10::cuda::device_count()) return 77;
  try {
    c10::cuda::CUDAGuard guard(0);
    const std::filesystem::path manifest(argv[1]);
    auto package = std::make_shared<AotKernelPackage>(KernelManifest::from_file(manifest), manifest.parent_path());
    PackageKernels kernels(package, 0);
    for (const auto& entry : std::filesystem::directory_iterator(argv[2])) {
     for (int route_mode = 0; route_mode < 4; ++route_mode) {
      Fixture f(entry.path());
      auto metadata = f.get("metadata").cpu();
      const auto heads = metadata[0].item<std::int64_t>(), dim = metadata[1].item<std::int64_t>();
      const bool conversion = metadata.numel() > 2;
      const bool ordinary = metadata.numel() > 4 && metadata[4].item<std::int64_t>() == 1;
      if (ordinary && route_mode == 0) continue;
      const auto mode = conversion ? metadata[2].item<std::int64_t>() : 0;
      auto k = strided(f.get("v0.k")), v = strided(f.get("v0.v"));
      if (ordinary) {
        // The store-cache kernel supports row-strided QKV slices, with
        // contiguous head dimensions (prefix writes also accept inner strides).
        k = at::stack({f.get("v0.k"), f.get("v0.k")}, 1).select(1, 0);
        v = at::stack({f.get("v0.v"), f.get("v0.v")}, 1).select(1, 0);
      }
      auto loc = strided(f.get("v0.loc")), commit = strided(f.get("v0.commit"));
      const auto dtype = !conversion ? k.scalar_type() : metadata[3].item<std::int64_t>() == 0
          ? at::kFloat8_e4m3fn : at::kBFloat16;
      PagedAttentionKvPool pool(8, 128, 1, 128, dim, k.device(), dtype);
      auto layer = pool.register_mha_layer(heads);
      RadixAttention attn(heads, dim, 1.0, heads, route_mode == 1 ? 0 : 17);
      auto& plain = pool.layer_router(&kernels);
      auto& view = plain.view("full");
      KVLayerRouter composite(view, {{"owner", &view, {}}, {"window", &view, {{17, 0}}}},
          route_mode == 2 ? "window" : "owner");
      KVCacheScale ks, vs;
      if (conversion && mode) {
        const auto scales = f.get("scales").cpu();
        const double kh = scales[0].item<double>(), vh = scales[1].item<double>();
        attn.k_scale = at::scalar_tensor(kh, k.options().dtype(at::kFloat));
        attn.v_scale = at::scalar_tensor(vh, v.options().dtype(at::kFloat));
        attn.k_scale_float = kh; attn.v_scale_float = vh;
        if (mode == 1) { ks = kh; vs = vh; }
        else if (mode == 2) { ks = attn.k_scale.cpu(); vs = attn.v_scale.cpu(); }
        else if (mode == 3) { ks = attn.k_scale; vs = attn.v_scale; }
        else if (mode == 4) { ks = attn.k_scale.clone(); vs = attn.v_scale.clone(); }
        else { ks = attn.k_scale.reshape({1}); vs = attn.v_scale.reshape({1}); }
      }
      const auto reset = [&] { pool.key_cache(layer).fill_(7); pool.value_cache(layer).fill_(11); };
      const auto load = [&](int version) {
        const auto p = "v" + std::to_string(version) + ".";
        k.copy_(f.get(p + "k")); v.copy_(f.get(p + "v"));
        loc.copy_(f.get(p + "loc")); commit.copy_(f.get(p + "commit"));
      };
      const auto check = [&](int version) {
        const auto p = "v" + std::to_string(version) + ".";
        const auto expected = [&](const std::string& name) {
          auto x = f.get(p + name);
          return conversion && dtype == at::kFloat8_e4m3fn ? x.view(dtype) : x;
        };
        check_equal(pool.key_cache(layer), expected("expected_k"));
        check_equal(pool.value_cache(layer), expected("expected_v"));
        if (conversion) {
          check_equal(k, f.get(p + "after_k")); check_equal(v, f.get(p + "after_v"));
        }
      };
      const auto run = [&] {
        if (route_mode) {
          const auto dense_loc = ordinary ? loc.contiguous().flatten() : loc.contiguous();
          auto route = route_mode == 1 ? plain.layer(0) : composite.layer(17);
          auto bundle = route_mode == 1 ? KVWriteLoc(dense_loc, {}, true) :
              KVWriteLoc(at::zeros_like(dense_loc), dense_loc, true,
                  WindowWriteLocs{{"window", dense_loc}});
          if (ordinary) route.store(attn, bundle, k, v, ks, vs);
          else route.store_prefix(kernels, attn, bundle, commit, k, v, ks, vs);
        } else if (conversion) pool.set_kv_buffer_prefix_valid(kernels, attn, layer, loc, commit, k, v, ks, vs);
        else pool.store_prefix(kernels, layer, loc, commit, k, v);
      };
      reset(); run(); check(0); load(1); run(); check(1);
      // Host metadata is converted before launch; kernels see only device
      // i64/i32.
      reset(); load(0);
      if (ordinary) run();
      else if (conversion) pool.set_kv_buffer_prefix_valid(kernels, attn, layer,
          loc.cpu().to(at::kInt), commit.cpu(), k, v, ks, vs);
      else pool.store_prefix(kernels, layer, loc.cpu().to(at::kInt), commit.cpu(), k, v);
      check(0);
      C10_CUDA_CHECK(cudaDeviceSynchronize());
      auto stream = c10::cuda::getStreamFromPool(); c10::cuda::CUDAStreamGuard sg(stream);
      run();
      at::cuda::CUDAGraph graph;
      graph.capture_begin(); run(); graph.capture_end();
      reset();
      for (int version = 0; version < 2; ++version) { load(version); graph.replay(); check(version); }
      for (int invalid = 0; invalid < 3; ++invalid) {
        bool rejected = false;
        try {
          pool.store_prefix(kernels, layer, invalid == 0 ? loc.flatten() : loc,
              invalid == 1 ? commit.unsqueeze(0) : commit,
              invalid == 2 ? at::empty({loc.numel() + 1, heads, dim}, k.options()) : k, v);
        } catch (const std::invalid_argument&) { rejected = true; }
        if (!rejected) throw std::runtime_error("invalid prefix metadata was accepted");
      }
      std::cout << entry.path().filename() << " route=" << route_mode << " exact eager/metadata/replay PASS" << std::endl;
     }
    }
  } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
  return 0;
}
