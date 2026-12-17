// FlashMlaAot (sgl-flash-mla 1.0.0's csrc_legacy built AOT) against the
// kernels SGLang runs on SM90: tools/upstream_reference/
// flash_mla_legacy_fixture.py calls flash_mla_interface's
// flash_mla_with_kvcache and flash_mla_sparse_fwd with use_legacy=True
// (sgl-flash-mla 1.0.0's _C_legacy build) on DeepSeek V4 inputs (V4 584-byte
// SWA and compressed caches, 64 query heads, attention sink) and saves inputs
// and outputs. Sparse decode (output, logsumexp) and sparse prefill (output,
// lse; also with every row's indices permuted) must be bit-identical.
//
//   flash_mla_legacy_smoke MANIFEST ARTIFACT_DIR DEVICE FIXTURE

#include "qvac_grid/kernels/aot_kernel_package.h"
#include "qvac_grid/kernels/flash_mla_aot.h"
#include "qvac_grid/models/deepseek_v4/deepseek_v4_attn_backend.h"
#include "qvac_grid/model_executor/forward_context.h"
#include "qvac_grid/layers/radix_attention.h"
#include "qvac_grid/model_loader/kernel_manifest.h"
#include "qvac_grid/model_loader/safetensors.h"

#include <ATen/ATen.h>
#include <c10/cuda/CUDAGuard.h>

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {

constexpr std::int64_t kTokenBytes = 584;

at::Tensor load(const qvac_grid::SafetensorsFile& file, const std::string& name,
                const at::Device& device) {
  const qvac_grid::TensorInfo& info = file.tensor(name);
  at::ScalarType type;
  if (info.dtype == "BF16") type = at::kBFloat16;
  else if (info.dtype == "F32") type = at::kFloat;
  else if (info.dtype == "I32") type = at::kInt;
  else if (info.dtype == "U8") type = at::kByte;
  else throw std::runtime_error("unexpected fixture dtype " + info.dtype);
  at::Tensor host = at::empty(info.shape, at::TensorOptions().dtype(type));
  const auto bytes = file.data(name);
  if (bytes.size() != static_cast<std::size_t>(host.nbytes()))
    throw std::runtime_error("fixture size mismatch for " + name);
  std::memcpy(host.data_ptr(), bytes.data(), bytes.size());
  return host.to(device);
}

// Dense copies: a size-1 dimension may keep a non-unit stride under
// contiguous(), which a byte view rejects.
at::Tensor dense(const at::Tensor& t) { return at::empty(t.sizes(), t.options()).copy_(t); }

bool same_bytes(const at::Tensor& a, const at::Tensor& b) {
  return a.sizes() == b.sizes() && a.scalar_type() == b.scalar_type() &&
         at::equal(dense(a).view(at::kByte), dense(b).view(at::kByte));
}

// The pool's page buffer as the backend hands it to FlashMLA.
at::Tensor cache_view(const at::Tensor& pages, std::int64_t page) {
  return pages.narrow(1, 0, page * kTokenBytes).view({pages.size(0), page, 1, kTokenBytes});
}

}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc != 5)
      throw std::invalid_argument(
          "usage: flash_mla_legacy_smoke MANIFEST ARTIFACT_DIR DEVICE FIXTURE");
    const char* ptx_jit = std::getenv("CUDA_DISABLE_PTX_JIT");
    if (!ptx_jit || std::string(ptx_jit) != "1")
      throw std::runtime_error("CUDA_DISABLE_PTX_JIT=1 is required");
    const int device_index = std::stoi(argv[3]);
    c10::cuda::CUDAGuard guard(device_index);
    const at::Device device(at::kCUDA, device_index);
    qvac_grid::AotKernelPackage package(qvac_grid::KernelManifest::from_file(argv[1]), argv[2]);
    qvac_grid::FlashMlaAot flash_mla(package, device_index);
    const qvac_grid::SafetensorsFile fixture(argv[4]);
    const double scale = 1.0 / std::sqrt(512.0);
    int cases = 0;
    int failures = 0;
    for (int index = 0; fixture.tensors().contains("decode" + std::to_string(index) + ".q");
         ++index, ++cases) {
      const std::string prefix = "decode" + std::to_string(index) + ".";
      const auto get = [&](const std::string& name) { return load(fixture, prefix + name, device); };
      const at::Tensor q = get("q");
      const at::Tensor pages = get("pages");
      at::Tensor extra_cache, extra_indices, extra_lengths, extra_pages;
      if (fixture.tensors().contains(prefix + "extra_pages")) {
        extra_pages = get("extra_pages");
        const auto page = get("extra_page").cpu().item<std::int32_t>();
        extra_cache = cache_view(extra_pages, page);
        extra_indices = get("extra_indices");
        extra_lengths = get("extra_lengths");
      }
      const auto result = flash_mla.sparse_decode(
          q, cache_view(pages, 256), get("indices"), get("lengths"), get("sink"), at::Tensor{},
          at::Tensor{}, extra_cache, extra_indices, extra_lengths, 512, scale);
      std::string mismatch;
      if (!same_bytes(result.output, get("out"))) mismatch += " out";
      if (!same_bytes(result.logsumexp, get("lse"))) mismatch += " lse";
      qvac_grid::DeepseekV4AttnBackend backend;
      qvac_grid::ForwardContextScope context({backend});
      qvac_grid::ForwardBatch batch;
      batch.forward_mode = qvac_grid::ForwardMode::TARGET_VERIFY;
      qvac_grid::RadixAttention layer(q.size(2), q.size(3), scale, 1, 0, 512);
      qvac_grid::FlashMlaSparseDecodeResult dispatched;
      qvac_grid::DSV4AttentionArgs args;
      args.kernels = &flash_mla;
      args.paged = true;
      args.kv = cache_view(pages, 256);
      args.indices = get("indices");
      args.lengths = get("lengths");
      args.sink = get("sink");
      args.extra_cache = extra_cache;
      args.extra_indices = extra_indices;
      args.extra_lengths = extra_lengths;
      args.scheduler = &dispatched.scheduler_metadata;
      args.splits = &dispatched.num_splits;
      args.logsumexp = &dispatched.logsumexp;
      dispatched.output = layer.forward(q, {}, {}, batch, true, &args);
      if (!same_bytes(dispatched.output, result.output)) mismatch += " backend_out";
      if (!dispatched.logsumexp.defined() ||
          !same_bytes(dispatched.logsumexp, result.logsumexp)) mismatch += " backend_lse";
      std::cout << "decode " << index << " tokens=" << q.size(0)
                << " extra_topk=" << (extra_indices.defined() ? extra_indices.size(-1) : 0)
                << (mismatch.empty() ? ": identical" : ": DIFFERS:") << mismatch << '\n';
      failures += !mismatch.empty();
    }
    for (int index = 0; fixture.tensors().contains("prefill" + std::to_string(index) + ".q");
         ++index, ++cases) {
      const std::string prefix = "prefill" + std::to_string(index) + ".";
      const auto get = [&](const std::string& name) { return load(fixture, prefix + name, device); };
      const at::Tensor q = get("q");
      const at::Tensor kv = get("kv");
      const at::Tensor sink = get("sink");
      const at::Tensor lengths = get("lengths");
      const auto result =
          flash_mla.sparse_prefill(q, kv, get("indices"), scale, 512, sink, lengths);
      const auto permuted =
          flash_mla.sparse_prefill(q, kv, get("permuted_indices"), scale, 512, sink, lengths);
      std::string mismatch;
      if (result.size() < 3) throw std::runtime_error("sparse_prefill returned too few outputs");
      if (!same_bytes(result[0], get("out"))) mismatch += " out";
      if (!same_bytes(result[2], get("lse"))) mismatch += " lse";
      if (!same_bytes(permuted[0], get("out_permuted"))) mismatch += " out_permuted";
      qvac_grid::DeepseekV4AttnBackend backend;
      qvac_grid::ForwardContextScope context({backend});
      qvac_grid::ForwardBatch batch;
      batch.forward_mode = qvac_grid::ForwardMode::EXTEND;
      qvac_grid::RadixAttention layer(q.size(1), q.size(2), scale, 1, 0, 512);
      std::vector<at::Tensor> dispatched;
      qvac_grid::DSV4AttentionArgs args;
      args.kernels = &flash_mla;
      args.kv = kv;
      args.indices = get("indices");
      args.lengths = lengths;
      args.sink = sink;
      args.prefill_result = &dispatched;
      const auto output = layer.forward(q, {}, {}, batch, true, &args);
      if (!same_bytes(output, result.front())) mismatch += " backend_out";
      if (dispatched.size() != result.size()) {
        mismatch += " backend_statistics_count";
      } else {
        for (std::size_t i = 0; i < result.size(); ++i)
          if (!same_bytes(dispatched[i], result[i])) mismatch += " backend_statistics";
      }
      std::cout << "prefill " << index << " rows=" << q.size(0) << " kv=" << kv.size(0)
                << " topk=" << get("indices").size(-1)
                << (mismatch.empty() ? ": identical" : ": DIFFERS:") << mismatch << '\n';
      failures += !mismatch.empty();
    }
    if (cases == 0) throw std::runtime_error("the fixture has no cases");
    std::cout << "flash_mla_legacy_smoke: " << cases - failures << "/" << cases
              << " cases bit-identical to sgl-flash-mla _C_legacy\n";
    return failures == 0 ? 0 : 1;
  } catch (const std::exception& error) {
    std::cerr << "flash_mla_legacy_smoke: FAIL: " << error.what() << '\n';
    return 1;
  }
}
