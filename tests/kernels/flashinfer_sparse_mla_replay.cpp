#include "qvac_grid/layers/attention/flashinfer_sparse_mla.h"
#include "qvac_grid/mem_cache/dsa_kv_pool.h"
#include <ATen/cuda/CUDAGraph.h>
#include <c10/cuda/CUDAGuard.h>
#include <cmath>
#include <iostream>

using namespace qvac_grid;

// FlashInfer's planner has room for 16,384 work items. Exercise a prefill
// spanning two schedules with different physical indices and live lengths.
static void check_chunked_replay(const PackageKernels& kernels, const at::TensorOptions& opts) {
  constexpr int rows = 16385, dim = 512;
  FlashInferSparseMla attention(kernels, 1, dim, 2);
  const auto plan = attention.plan(rows);
  if (plan.size() != 2) throw std::runtime_error("expected a two-chunk sparse MLA plan");
  const auto boundary = plan.front().rows;
  auto query = at::zeros({rows, 1, dim}, opts);
  auto cache = at::tensor({1.f, 3.f, 7.f}, opts.dtype(at::kFloat))
                   .view({3, 1, 1}).expand({3, 1, dim}).contiguous().to(at::kFloat8_e4m3fn);
  auto first = at::arange(rows, opts.dtype(at::kInt)).ge(boundary).to(at::kInt);
  auto slots = at::stack({first, first + 1}, 1);
  auto lengths = first + 1;
  attention.update(plan, lengths);
  at::cuda::CUDAGraph graph;
  graph.capture_begin();
  auto output = attention.forward(plan, query, cache, slots, 1., 1.);
  graph.capture_end();
  const auto check = [&](int prefix, int suffix) {
    graph.replay();
    if (!output.narrow(0, 0, boundary).eq(prefix).all().item<bool>() ||
        !output.narrow(0, boundary, rows - boundary).eq(suffix).all().item<bool>())
      throw std::runtime_error("sparse MLA graph misaddressed a chunk's slots or lengths");
  };
  // Zero queries give uniform attention over the selected slots.
  check(1, 5);
  attention.update(plan, 3 - lengths);
  check(2, 3);
}

int main(int argc, char** argv) {
  try {
    if (argc != 3) throw std::invalid_argument("usage: flashinfer_sparse_mla_replay MANIFEST DEVICE");
    const at::Device device(at::kCUDA, std::stoi(argv[2]));
    c10::cuda::CUDAGuard guard(device);
    c10::cuda::CUDAStreamGuard stream(c10::cuda::getStreamFromPool(false, device.index()));
    auto package = std::make_shared<AotKernelPackage>(KernelManifest::from_file(argv[1]),
        std::filesystem::path(argv[1]).parent_path());
    if (package->manifest().target() != "sm90") {
      std::cout << "QVAC_GRID_TEST_SKIPPED: requires the SM90 sparse MLA package\n";
      return 0;
    }
    PackageKernels kernels(package, device.index());
    constexpr int heads = 16, dim = 512, width = 2051, rows = 4;
    constexpr double kv_scale = 0.5;
    const auto sm_scale = 1.0 / std::sqrt(dim);
    const auto opts = at::TensorOptions().device(device).dtype(at::kBFloat16);
    at::manual_seed(151);
    auto q = at::randn({heads, rows + 1, dim}, opts).transpose(0, 1).narrow(0, 1, rows);
    DsaKvPoolDescriptor desc;
    desc.index_kpool = 4;
    desc.index_kpool_compress = true;
    desc.page_size = desc.index_kpool * 64;
    desc.size = ((width * 2 + desc.page_size - 1) / desc.page_size) * desc.page_size;
    desc.kv_lora_rank = dim;
    desc.index_head_dim = 128;
    desc.max_running_requests = rows;
    desc.layer_ids = {0};
    desc.dtype = at::kFloat8_e4m3fn;
    DSATokenToKVPool pool(desc, device);
    auto latent = at::randn({width * 2, 1, dim}, opts);
    auto loc = at::arange(1, latent.size(0) + 1, opts.dtype(at::kLong));
    const auto& cache = pool.get_key_buffer(0);
    // Outside the E4M3 range, the reference writer saturates both signs.
    auto extremes = at::full_like(latent[0], 1024);
    extremes.slice(-1, 0, dim / 2).neg_();
    latent[0].copy_(extremes);
    for (double scale : {1.0, kv_scale}) {
      pool.set_mla_kv_buffer(kernels, 0, loc, latent, true, scale);
      auto expected = latent.to(at::kFloat).div_(scale).clamp_(-448, 448).to(at::kFloat8_e4m3fn);
      if (!at::equal(cache.narrow(0, 1, loc.numel()).view(at::kByte), expected.view(at::kByte)))
        throw std::runtime_error("FP8 cache write differs from scaled saturating conversion");
    }
    auto dequant = cache.to(at::kBFloat16).mul_(kv_scale).squeeze(1);
    auto all_slots = at::randint(2, latent.size(0) + 1, {rows, width}, opts.dtype(at::kInt));
    auto slots = at::empty_like(all_slots);
    FlashInferSparseMla attention(kernels, heads, dim, width);
    auto plan = attention.plan(rows);
    const auto prepare = [&](const std::vector<int>& counts) {
      auto lengths = at::tensor(counts, at::TensorOptions().dtype(at::kInt)).to(device);
      auto columns = at::arange(width, lengths.options());
      slots.copy_(at::where(columns < lengths.unsqueeze(1), all_slots, -1));
      attention.update(plan, lengths);
    };
    const auto reference = [&](const at::Tensor& output, const std::vector<int>& counts) {
      for (int i = 0; i < rows; ++i) {
        auto ids = slots[i].narrow(0, 0, counts[i]).to(at::kLong);
        auto kv = dequant.index_select(0, ids).to(at::kFloat);
        auto scores = q[i].to(at::kFloat).matmul(kv.t()).mul_(sm_scale);
        auto expected = scores.softmax(-1).matmul(kv).to(at::kBFloat16);
        // A single selected slot must reproduce its BF16 value exactly.
        if (counts[i] == 1 ? !at::equal(output[i], expected) :
            !at::allclose(output[i].to(at::kFloat), expected.to(at::kFloat), 0.015, 0.003))
          throw std::runtime_error("FlashInfer sparse MLA BF16 reference mismatch at length " +
              std::to_string(counts[i]));
      }
    };
    const std::vector<int> initial{1, 64, 2048, width};
    prepare(initial);
    const auto run = [&] { return attention.forward(plan, q, cache, slots, sm_scale, kv_scale); };
    auto packed = attention.forward(plan, q.contiguous(), cache, slots, sm_scale, kv_scale);
    auto strided = run();
    if (!strided.is_contiguous() || !at::equal(strided, packed))
      throw std::runtime_error("sparse MLA strided queries differ from packed queries");
    reference(strided, initial);
    at::cuda::CUDAGraph graph;
    graph.capture_begin();
    auto output = run();
    graph.capture_end();
    for (const auto& counts : {std::vector<int>{2049, 1, 65, 2050}, initial}) {
      prepare(counts);
      graph.replay();
      reference(output, counts);
    }
    check_chunked_replay(kernels, opts);
    std::cout << "PASS BF16 reference on the same E4M3 cache, non-unit scale, split KV, changed and restored graph lengths, multi-chunk replay\n";
  } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
