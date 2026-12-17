// DeepSeek V4 prefill C4 top-k against SGLang:
// tools/upstream_reference/dsv4_topk_v2_dual_fixture.py runs plan_topk_v2
// and topk_transform_paged_v2 with out_raw_indices (DUAL_OUTPUT) on
// prefill-shaped logits and saves inputs and outputs. The kernel's output
// order (and, among scores tied at the 512th value, which keys it keeps)
// follows its atomics, so two of its runs differ there. DeepseekAotOps's
// plan_topk_v2 and topk_transform_c4_v2_dual must select the same score
// multiset per row as the fixture, write page indices that are the page-table
// transform of the raw indices, and select the same scores with an identity
// page table (the native prefill passes one). It reports how many rows also
// match the fixture's set and order, and whether the v1 transform selects the
// same scores.
//
//   dsv4_topk_v2_dual_smoke MANIFEST ARTIFACT_DIR DEVICE FIXTURE

#include "qvac_grid/kernels/aot_kernel_package.h"
#include "qvac_grid/models/deepseek_v4/deepseek_aot_ops.h"
#include "qvac_grid/model_loader/kernel_manifest.h"
#include "qvac_grid/model_loader/safetensors.h"

#include <ATen/ATen.h>
#include <c10/cuda/CUDAGuard.h>

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>

namespace {

at::Tensor load(const qvac_grid::SafetensorsFile& file, const std::string& name,
                const at::Device& device) {
  const qvac_grid::TensorInfo& info = file.tensor(name);
  at::ScalarType type;
  if (info.dtype == "F32") type = at::kFloat;
  else if (info.dtype == "I32") type = at::kInt;
  else throw std::runtime_error("unexpected fixture dtype " + info.dtype);
  at::Tensor host = at::empty(info.shape, at::TensorOptions().dtype(type));
  const auto bytes = file.data(name);
  if (bytes.size() != static_cast<std::size_t>(host.nbytes()))
    throw std::runtime_error("fixture size mismatch for " + name);
  std::memcpy(host.data_ptr(), bytes.data(), bytes.size());
  return host.to(device);
}

}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc != 5)
      throw std::invalid_argument(
          "usage: dsv4_topk_v2_dual_smoke MANIFEST ARTIFACT_DIR DEVICE FIXTURE");
    const char* ptx_jit = std::getenv("CUDA_DISABLE_PTX_JIT");
    if (!ptx_jit || std::string(ptx_jit) != "1")
      throw std::runtime_error("CUDA_DISABLE_PTX_JIT=1 is required");
    const int device_index = std::stoi(argv[3]);
    c10::cuda::CUDAGuard guard(device_index);
    const at::Device device(at::kCUDA, device_index);
    qvac_grid::AotKernelPackage package(qvac_grid::KernelManifest::from_file(argv[1]), argv[2]);
    qvac_grid::DeepseekAotOps ops(package, device_index);
    const qvac_grid::SafetensorsFile fixture(argv[4]);
    int cases = 0;
    int failures = 0;
    for (; fixture.tensors().contains("case" + std::to_string(cases) + ".scores"); ++cases) {
      const std::string prefix = "case" + std::to_string(cases) + ".";
      const auto get = [&](const char* name) { return load(fixture, prefix + name, device); };
      const at::Tensor scores = get("scores");
      const at::Tensor lens = get("lens");
      const at::Tensor page_table = get("page_table");
      const std::int64_t rows = scores.size(0);
      at::Tensor plan = at::empty({rows + 1, 2}, lens.options());
      ops.plan_topk_v2(lens, plan);
      const auto [pages, raw] = ops.topk_transform_c4_v2_dual(scores, lens, page_table, plan, 64);
      const at::Tensor identity =
          at::arange(page_table.size(1), lens.options()).repeat({rows, 1}).contiguous();
      const auto identity_raw =
          ops.topk_transform_c4_v2_dual(scores, lens, identity, plan, 64).second;
      const at::Tensor upstream_raw = get("raw_indices");
      const at::Tensor upstream_pages = get("page_indices");
      // The kernel's output order, and among tied scores at the 512th value
      // the selected keys, follow its atomics: two of its runs differ
      // there. What is fixed is each row's selected score multiset, and the
      // set wherever the 512th value is not tied.
      const auto sorted = [](const at::Tensor& t) { return std::get<0>(t.sort(1)); };
      const auto selected_scores = [&](const at::Tensor& indices) {
        return sorted(at::where(indices.ge(0),
                                scores.gather(1, indices.clamp_min(0).to(at::kLong)),
                                at::full({}, -std::numeric_limits<float>::infinity(),
                                         scores.options())));
      };
      const auto mapped = [&](const at::Tensor& indices, const at::Tensor& table) {
        const at::Tensor clamped = indices.clamp_min(0).to(at::kLong);
        const at::Tensor physical =
            table.to(at::kLong).gather(1, at::floor_divide(clamped, 64)) * 64 +
            at::remainder(clamped, 64);
        return at::where(indices.ge(0), physical.to(at::kInt), indices);
      };
      std::string mismatch;
      if (!at::equal(selected_scores(raw), selected_scores(upstream_raw)))
        mismatch += " selected_scores";
      if (!at::equal(mapped(raw, page_table), pages)) mismatch += " page_transform";
      if (!at::equal(mapped(upstream_raw, page_table), upstream_pages))
        mismatch += " upstream_page_transform";
      if (!at::equal(selected_scores(identity_raw), selected_scores(raw)))
        mismatch += " identity_raw";
      const auto same_set =
          sorted(raw).eq(sorted(upstream_raw)).all(1).sum().item<std::int64_t>();
      const auto same_order = raw.eq(upstream_raw).all(1).sum().item<std::int64_t>();
      // The pre-335f6aab2 prefill kernel (v1) on the same logits.
      const at::Tensor v1 = ops.topk_transform_c4(scores, lens, identity, 64);
      const auto v1_scores =
          at::equal(selected_scores(v1), selected_scores(upstream_raw)) ? "same" : "different";
      std::cout << "case " << cases << " rows=" << rows
                << " max_len=" << lens.max().item<std::int32_t>()
                << (mismatch.empty() ? ": identical selection" : ": DIFFERS:") << mismatch
                << " (vs upstream: same set " << same_set << "/" << rows << ", same order "
                << same_order << "/" << rows << "; v1 selected scores " << v1_scores
                << ")\n";
      failures += !mismatch.empty();
    }
    if (cases == 0) throw std::runtime_error("the fixture has no cases");
    std::cout << "dsv4_topk_v2_dual_smoke: " << cases - failures << "/" << cases
              << " cases select upstream's scores\n";
    return failures == 0 ? 0 : 1;
  } catch (const std::exception& error) {
    std::cerr << "dsv4_topk_v2_dual_smoke: FAIL: " << error.what() << '\n';
    return 1;
  }
}
