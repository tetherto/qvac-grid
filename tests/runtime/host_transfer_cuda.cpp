// SGLang's real direct operators; test library path is explicit and required.
#include "qvac_grid/mem_cache/host_pool_transfer.h"
#include "qvac_grid/mem_cache/host_allocator.h"
#include "qvac_grid/mem_cache/hybrid_pool_assembler.h"
#include "qvac_grid/utils/json.h"
#include "qvac_grid/kernels/package_kernels.h"
#include <ATen/Parallel.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime_api.h>
#include <dlfcn.h>
#include <iostream>

using namespace qvac_grid;
using I = std::int64_t;
using Tensors = std::vector<at::Tensor>;

void check(bool v) { if (!v) throw std::runtime_error("Host transfer check failed"); }
at::Tensor ints(const std::vector<I>& v) { return at::tensor(v, at::TensorOptions().dtype(at::kLong)); }
at::Tensor data(at::IntArrayRef shape, at::ScalarType type, int offset) {
  I n = 1;
  for (auto s : shape) n *= s;
  return (at::arange(n, at::TensorOptions().dtype(at::kLong)).remainder(97) + offset)
      .reshape(shape).to(at::Device(at::kCUDA, 0), type);
}
void emit(const Tensors& tensors) {
  std::cout << '[';
  bool first = true;
  for (const auto& t : tensors) {
    if (!first) std::cout << ',';
    first = false;
    auto bytes = t.to(at::kCPU).contiguous().view(at::kByte).reshape({-1});
    std::cout << '[';
    const auto* p = bytes.data_ptr<std::uint8_t>();
    for (I i = 0; i < bytes.numel(); ++i) std::cout << (i ? "," : "") << unsigned(p[i]);
    std::cout << ']';
  }
  std::cout << ']';
}

void replay(const json::Value& c) {
  const bool single = c.object().contains("payload");
  const bool index = single && c.at("payload").string() == "index";
  const int dcp = single ? c.at("dcp").integer() : 1;
  const int rank = single ? c.at("rank").integer() : 0;
  const bool kernel = c.object().contains("backend") && c.at("backend").string() == "kernel";
  const bool resolved = c.object().contains("resolved") && c.at("resolved").boolean();
  const int width = c.object().contains("width") ? c.at("width").integer() : 8;
  const int groups = c.object().contains("groups") ? c.at("groups").integer() : 1;
  const int slots = c.object().contains("slots") ? c.at("slots").integer() : 12;
  const int layers = c.at("layers").integer(), page = c.at("page").integer();
  const bool mamba = c.at("mamba").boolean(), strided = c.at("strided").boolean();
  const int drafts = c.at("drafts").integer();
  const auto layout = c.at("layout").string();
  const auto type = c.at("dtype").string() == "float32" ? at::kFloat :
      c.at("dtype").string() == "float16" ? at::kHalf : at::kBFloat16;
  auto allocate = [allocator = make_mmap_host_allocator()](at::IntArrayRef shape, at::ScalarType dtype, auto granularity) {
    auto tensor = allocator(shape, dtype, granularity);
    tensor.fill_(-1);
    return tensor;
  };
  // Logical capacity excludes the padding slot; construction adds it. All
  // fixture page sizes divide twelve. One budget covers every pool.
  HostMemoryBudgetScope budget(1LL << 30);
  HostPoolConstruction construction;
  construction.sizing.device_capacity = slots - 1;
  construction.sizing.host_to_device_ratio = 1.0;
  construction.allocate = allocate;
  Tensors device, bases, host_buffers;
  std::vector<int> slot_axes;
  std::shared_ptr<const L2PoolBinding> pool;
  if (single) {
    std::shared_ptr<PackageKernels> kernels;
    if (resolved) {
      const auto directory = std::filesystem::path(std::getenv("QVAC_GRID_TEST_MHA_KERNEL_PACKAGE"));
      auto package = std::make_shared<AotKernelPackage>(
          KernelManifest::from_file(directory / "manifest.json"), directory);
      package->preflight(package->manifest().architectures().front(), AotKernelPackage::device_target(0), 1);
      kernels = std::make_shared<PackageKernels>(package, 0);
    }
    LayerTransferBufferInfo info;
    info.target_layer_num = layers;
    info.layer_sharded = c.at("sharded").boolean();
    info.dcp_size = dcp; info.dcp_rank = rank;
    std::vector<int> owned;
    for (const auto& id : c.at("owned").array()) owned.push_back(id.integer());
    for (int i = 0; i < drafts; ++i) owned.push_back(layers + i);
    for (std::size_t slot = 0; slot < owned.size(); ++slot) {
      const int rows = index ? slots / page : slots;
      // Index pages are [pages, packed bytes], unlike MLA's head axis.
      const std::vector<I> shape = index ? std::vector<I>{rows * (strided ? 2 : 1), width}
          : std::vector<I>{rows * (strided ? 2 : 1), 1, width};
      auto base = data(shape, index ? at::kByte : type, slot * 7);
      auto t = strided ? base.slice(0, 0, base.size(0), 2) : base;
      info.buffers.push_back(t);
      info.layer_mapping.emplace(owned[slot], slot);
      bases.push_back(base); device.push_back(t); slot_axes.push_back(0);
    }
    if (index) {
      auto host = std::make_shared<DSAIndexerPoolHost>(slots, page,
          IndexHostGeometry{static_cast<I>(owned.size()), width}, layout, allocate, dcp);
      host_buffers = host->get_hybrid_pool_buffer();
      if (resolved) {
        auto selected = make_mla_transfer_kernels(kernels, width, 1, layout, !strided,
                                                 info.layer_sharded, true);
        pool = make_index_kernel_l2_binding(host, std::move(info), std::move(selected));
      } else pool = kernel ? make_index_c10_l2_binding(host, std::move(info)) :
                      make_index_direct_l2_binding(host, std::move(info));
    } else {
      auto host = std::make_shared<MLATokenToKVPoolHost>(slots, page,
          MLAHostGeometry{static_cast<I>(owned.size()), width, type}, layout, allocate, dcp);
      host_buffers = host->get_hybrid_pool_buffer();
      if (resolved) {
        auto selected = make_mla_transfer_kernels(kernels, width * info.buffers[0].element_size(),
                                                 page, layout, !strided, info.layer_sharded);
        pool = make_mla_kernel_l2_binding(host, std::move(info), std::move(selected));
      } else pool = kernel ? make_mla_c10_l2_binding(host, std::move(info)) :
                      make_mla_direct_l2_binding(host, std::move(info));
    }
  } else if (!mamba) {
    MHATransferBufferInfo info;
    info.target_layer_num = layers;
    for (int kv = 0; kv < 2; ++kv)
      for (int l = 0; l < layers + drafts; ++l) {
        auto base = data({slots * (strided ? 2 : 1), 2, width}, type, kv * 100 + l * 7);
        auto t = strided ? base.slice(0, 0, base.size(0), 2) : base;
        (kv ? info.v_buffers : info.k_buffers).push_back(t);
        bases.push_back(base); device.push_back(t);
        slot_axes.push_back(0);
      }
    auto host = build_mha_host_pool(construction, page,
        MHAHostGeometry{layers + drafts, 2, width, type, groups}, layout);
    check(host->logical_size() == slots);
    host_buffers = {host->kv_buffer()};
    if (resolved) {
      const auto directory = std::filesystem::path(std::getenv("QVAC_GRID_TEST_MHA_KERNEL_PACKAGE"));
      auto package = std::make_shared<AotKernelPackage>(
          KernelManifest::from_file(directory / "manifest.json"), directory);
      package->preflight(package->manifest().architectures().front(), AotKernelPackage::device_target(0), 1);
      auto kernels = std::make_shared<PackageKernels>(package, 0);
      auto selected = make_mha_transfer_kernels(kernels,
          (2 / groups) * width * info.k_buffers[0].element_size(), page, layout, !strided);
      pool = make_mha_kernel_l2_binding(host, info, std::move(selected));
      kernels.reset(); package.reset();
    } else pool = kernel ? make_mha_c10_l2_binding(host, info) : make_mha_direct_l2_binding(host, info);
  } else {
    auto make_info = [&](int count, int offset) {
      MambaStateBufferInfo info;
      const int width = c.at("empty").boolean() ? 0 : 8;
      for (int comp = 0; comp < 2; ++comp) {
        auto base = data({count, 12 * (strided ? 2 : 1), comp ? (kernel ? 8 : 7) : width},
                         comp ? type : at::kFloat, offset + comp * 100);
        auto t = strided ? base.slice(1, 0, base.size(1), 2) : base;
        if (comp) info.conv.push_back(t); else info.temporal = t;
        bases.push_back(base); device.push_back(t);
        slot_axes.push_back(1);
      }
      auto side = data({12, 3}, at::kLong, offset + 200);
      info.extra_checkpoint_buffers.push_back(side);
      bases.push_back(side); device.push_back(side);
      slot_axes.push_back(0);
      return info;
    };
    auto target = make_info(layers, 0);
    std::vector<MambaStateBufferInfo> draft_infos;
    for (int i = 0; i < drafts; ++i) draft_infos.push_back(make_info(1, 300 + i * 10));
    auto host = build_mamba_host_pool(construction, target, layout, draft_infos);
    check(host->logical_size() == 12);
    host_buffers = host->get_hybrid_pool_buffer();
    if (kernel) {
      const auto directory = std::filesystem::path(std::getenv("QVAC_GRID_TEST_MAMBA_KERNEL_PACKAGE"));
      auto package = std::make_shared<AotKernelPackage>(
          KernelManifest::from_file(directory / "manifest.json"), directory);
      package->preflight(package->manifest().architectures().front(),
                         AotKernelPackage::device_target(0), 1);
      auto kernels = std::make_shared<PackageKernels>(package, 0);
      pool = make_mamba_kernel_l2_binding(host, make_mamba_transfer_kernels(kernels));
      // The binding must retain the package through completion.
      kernels.reset(); package.reset();
    } else {
      pool = make_mamba_direct_l2_binding(host);
    }
  }
  std::vector<I> hs, ds, restored;
  std::vector<int> pages{2, 0, 4};
  if (c.object().contains("many_pages") && c.at("many_pages").boolean()) {
    pages.clear();
    for (int i = 0; i < 65; ++i) pages.push_back(i);
  }
  const int last = pages.size() > 3 ? 66 : 4;
  if (!c.at("zero").boolean())
    for (int p : pages)
      for (int j = 0; j < page * dcp; ++j) {
        hs.push_back(p * page * dcp + j);
        ds.push_back((last - p) * page * dcp + j);
        restored.push_back((last + 1 - p) * page * dcp + j);
      }
  auto hi = ints(hs), di = ints(ds), ri = ints(restored);
  if (kernel) { di = di.cuda(); ri = ri.cuda(); }
  auto expected_di = di.cpu(), expected_ri = ri.cpu();
  if (single) {
    if (index) {
      expected_di = at::floor_divide(expected_di.slice(0, 0, expected_di.numel(), page * dcp), page * dcp);
      expected_ri = at::floor_divide(expected_ri.slice(0, 0, expected_ri.numel(), page * dcp), page * dcp);
    } else {
      expected_di = at::floor_divide(expected_di.slice(0, rank, expected_di.numel(), dcp), dcp);
      expected_ri = at::floor_divide(expected_ri.slice(0, rank, expected_ri.numel(), dcp), dcp);
    }
    bool rejected = false;
    try { pool->prepare_transfer_indices(hi, di, kernel ? "direct" : "kernel"); }
    catch (const std::invalid_argument&) { rejected = true; }
    check(rejected);
    if (index && page * dcp > 1 && hi.numel()) {
      rejected = false;
      try { pool->prepare_transfer_indices(hi.slice(0, 1), di, kernel ? "kernel" : "direct"); }
      catch (const std::invalid_argument&) { rejected = true; }
      check(rejected);
    }
  }
  Tensors expected;
  for (std::size_t i = 0; i < device.size(); ++i) {
    auto original = device[i].to(at::kCPU);
    auto after = at::full(original.sizes(), -2, original.options());
    after.index_copy_(slot_axes[i], expected_ri, original.index_select(slot_axes[i], expected_di));
    expected.push_back(after);
  }
  L2TransferEngine engine(kernel ? "kernel" : "direct", 0);
  auto finish = engine.submit_device_to_host({{pool, hi, di, {}, false, {}}});
  finish.finish_event->synchronize();
  for (auto& b : bases) b.fill_(-2);
  // Ownership stays with the binding and engine, including draft descriptors.
  auto loading = std::vector<L2Transfer>{{pool, hi, ri, {}, false, {}}};
  for (int i = 0; i < drafts; ++i)
    loading.push_back({pool, hi, ri, [layers, i](int l) -> std::optional<int> {
      return l == layers - 1 ? std::optional<int>(layers + i) : std::nullopt;
    }, true, {}});
  LayerDoneCounter events(layers, [] { return make_cuda_cache_event(); });
  auto& event = events.event(events.update_producer());
  event.start_event()->record();
  finish = engine.submit_host_to_device(loading, layers, event.start_event(),
                                       [&](int l) { event.complete(l); });
  events.set_consumer(0);
  events.wait_until(layers - 1);
  c10::cuda::getCurrentCUDAStream().synchronize();
  finish.finish_event->synchronize();
  for (std::size_t i = 0; i < device.size(); ++i) {
    check(at::equal(device[i].to(at::kCPU), expected[i]));
    if (strided && bases[i].sizes() != device[i].sizes()) {
      auto padding = bases[i].slice(slot_axes[i], 1, bases[i].size(slot_axes[i]), 2);
      check(padding.eq(-2).all().item<bool>());
    }
  }
  std::cout << "{\"host\":"; emit(host_buffers);
  std::cout << ",\"device\":"; emit(device);
  std::cout << ",\"bases\":"; emit(bases);
  std::cout << "}\n";
}

int main() {
  const char* library = std::getenv("QVAC_GRID_TEST_HICACHE_C10_LIBRARY");
  int count = 0;
  if (!library || cudaGetDeviceCount(&count) != cudaSuccess || count == 0) {
    std::cout << "QVAC_GRID_TEST_SKIPPED: CUDA and upstream C10 library required\n";
    return 77;
  }
  // Process lifetime matches production package handles; unload only at exit.
  if (!dlopen(library, RTLD_NOW | RTLD_GLOBAL)) { std::cerr << dlerror() << '\n'; return 1; }
  try {
    c10::cuda::CUDAGuard guard(0);
    at::set_num_threads(1);
    std::string line;
    while (std::getline(std::cin, line)) {
      const auto c = json::parse(line);
      const bool reject = c.object().contains("reject") && c.at("reject").boolean();
      try {
        replay(c);
        if (reject) throw std::runtime_error("Expected upstream transfer rejection");
      } catch (const std::invalid_argument&) {
        if (!reject) throw;
        std::cout << "{\"rejected\":true}\n";
      }
    }
    return 0;
  } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
