// Humming MXFP4 MoE (--moe-runner-backend humming) against SGLang:
// tools/upstream_reference/humming_moe_fixture.py prepares random MXFP4
// experts with prepare_humming_moe_layer and runs its HummingRunnerCore
// indexed GEMM (the humming-kernels release, routed scaling in
// moe_fused_mul_sum) several times per case. The native
// Mxfp4HummingMoEMethod, behind the shared FusedMoE, prepares the same
// checkpoint tensors (kernels compiled by the sidecar) and, eagerly and
// replayed from a CUDA graph, must reproduce every case bitwise where the
// recorded runs agree. Where they do not (stream-K tiles split into more
// than three slices reduce with unordered BF16 atomics), every element must
// lie within the recorded run-to-run range widened by twice the largest
// recorded elementwise spread, and no more than twice as many elements may
// differ from the first recorded run as in any one recorded run.
//
//   humming_moe_smoke MANIFEST ARTIFACT_DIR DEVICE FIXTURE

#include "qvac_grid/kernels/aot_kernel_package.h"
#include "qvac_grid/layers/quantization/fp8.h"
#include "qvac_grid/model_loader/kernel_manifest.h"
#include "qvac_grid/layers/moe/fused_moe.h"
#include "qvac_grid/kernels/package_kernels.h"
#include "qvac_grid/model_loader/safetensors.h"

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAGraph.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>

namespace {

at::Tensor load(const qvac_grid::SafetensorsFile& file, const std::string& name) {
  static const std::map<std::string, at::ScalarType> dtypes{
      {"U8", at::kByte}, {"I32", at::kInt}, {"I64", at::kLong}, {"F32", at::kFloat},
      {"F64", at::kDouble}, {"BF16", at::kBFloat16}};
  const qvac_grid::TensorInfo& info = file.tensor(name);
  const auto dtype = dtypes.find(info.dtype);
  if (dtype == dtypes.end()) throw std::runtime_error("unexpected fixture dtype " + info.dtype);
  at::Tensor host = at::empty(info.shape, at::TensorOptions().dtype(dtype->second));
  const auto bytes = file.data(name);
  if (bytes.size() != static_cast<std::size_t>(host.nbytes()))
    throw std::runtime_error("fixture size mismatch for " + name);
  std::memcpy(host.data_ptr(), bytes.data(), bytes.size());
  return host;
}

struct Reference {
  at::Tensor out, lo, hi;  // float
  std::int64_t differing_runs = 0;
  std::int64_t differing_elements = -1;  // most elements one recorded run changed against the first
  float spread = 0;  // the largest elementwise max - min over the recorded runs
};

Reference reference(const qvac_grid::SafetensorsFile& fixture, const std::string& prefix) {
  Reference ref;
  ref.out = load(fixture, prefix + "out").to(at::kFloat);
  if (!fixture.tensors().contains(prefix + "lo")) {
    ref.lo = ref.hi = ref.out;
    return ref;
  }
  ref.lo = load(fixture, prefix + "lo").to(at::kFloat);
  ref.hi = load(fixture, prefix + "hi").to(at::kFloat);
  ref.differing_runs = load(fixture, prefix + "differing_runs")[0].item<std::int64_t>();
  if (fixture.tensors().contains(prefix + "differing_elements"))
    ref.differing_elements = load(fixture, prefix + "differing_elements")[0].item<std::int64_t>();
  ref.spread = (ref.hi - ref.lo).max().item<float>();
  return ref;
}

float max_diff(const at::Tensor& a, const at::Tensor& b) {
  return (a.to(at::kFloat) - b.to(at::kFloat)).abs().max().item<float>();
}

// Empty when `got` matches: bitwise if the recorded runs agreed. Otherwise
// every element must lie inside the recorded run-to-run range widened by
// twice the largest recorded elementwise spread, and `got` may differ from
// the first recorded run in at most twice as many elements as one recorded
// run does (a systematic error moves nearly every element). The widening is
// absolute: the atomics reorder BF16 additions of split-K partials, whose
// rounding follows the partials' magnitude, not the summed element's, so an
// element that reproduced in every recorded run can move as far as any
// other. Sixteen recorded runs sample, not bound, that order; the factor two
// covers the orders they missed.
std::string mismatch(const at::Tensor& got, const Reference& ref) {
  if (ref.differing_runs == 0) {
    if (at::equal(got.to(at::kFloat), ref.out)) return {};
    return "differs from upstream (reproducible) by max |diff| " + std::to_string(max_diff(got, ref.out));
  }
  const at::Tensor value = got.to(at::kFloat);
  const float widen = 2 * ref.spread;
  const at::Tensor inside = (value >= ref.lo - widen) & (value <= ref.hi + widen);
  const std::int64_t changed = value.ne(ref.out).sum().item<std::int64_t>();
  std::string error;
  if (!inside.all().item<bool>()) {
    error = std::to_string((~inside).sum().item<std::int64_t>()) +
            " elements outside upstream's run-to-run range widened by twice its spread " +
            std::to_string(ref.spread) + " (max |diff| vs upstream's first run " +
            std::to_string(max_diff(got, ref.out)) + ")";
    const at::Tensor where = (~inside).flatten().nonzero().flatten();
    for (std::int64_t i = 0; i < std::min<std::int64_t>(where.numel(), 3); ++i) {
      const std::int64_t at_index = where[i].item<std::int64_t>();
      error += "; [" + std::to_string(at_index) + "] native " +
               std::to_string(value.flatten()[at_index].item<float>()) + " upstream " +
               std::to_string(ref.lo.flatten()[at_index].item<float>()) + ".." +
               std::to_string(ref.hi.flatten()[at_index].item<float>());
    }
  }
  if (ref.differing_elements >= 0 && changed > 2 * std::max<std::int64_t>(ref.differing_elements, 1))
    error += (error.empty() ? "" : "; ") + std::to_string(changed) +
             " elements differ from upstream's first run, upstream's own runs at most " +
             std::to_string(ref.differing_elements);
  return error;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc != 5)
      throw std::invalid_argument("usage: humming_moe_smoke MANIFEST ARTIFACT_DIR DEVICE FIXTURE");
    const char* ptx_jit = std::getenv("CUDA_DISABLE_PTX_JIT");
    if (!ptx_jit || std::string(ptx_jit) != "1")
      throw std::runtime_error("CUDA_DISABLE_PTX_JIT=1 is required");
    const int device_index = std::stoi(argv[3]);
    c10::cuda::CUDAGuard guard(device_index);
    const at::Device device(at::kCUDA, device_index);
    qvac_grid::AotKernelPackage package(qvac_grid::KernelManifest::from_file(argv[1]), argv[2]);
    const qvac_grid::PackageKernels kernels(
        std::shared_ptr<const qvac_grid::AotKernelPackage>(&package, [](const auto*) {}), device_index);
    if (!kernels.runtime_compile_enabled()) {
      std::cout << "SKIP: the package does not compile kernels at run time\n";
      return 77;
    }
    const qvac_grid::SafetensorsFile fixture(argv[4]);
    const at::Tensor shape = load(fixture, "config");
    const at::Tensor scalars = load(fixture, "scalars");
    const auto hidden = shape[0].item<std::int64_t>(), intermediate = shape[1].item<std::int64_t>();
    const auto experts = shape[2].item<std::int64_t>(), top_k = shape[3].item<std::int64_t>();
    qvac_grid::MoeRunnerConfig runner;
    runner.num_experts = runner.num_local_experts = experts;
    runner.hidden_size = hidden;
    runner.intermediate_size_per_partition = intermediate;
    runner.top_k = top_k;
    runner.swiglu_limit = scalars[0].item<double>();
    runner.routed_scaling_factor = scalars[1].item<double>();
    runner.inplace = false;
    qvac_grid::Fp8Config quant(true, "dynamic", {}, std::nullopt, {});
    quant.is_fp4_experts = true;
    qvac_grid::MoeMethodConfig binding;
    binding.runner_backend = "humming";
    binding.kernels = &kernels;
    binding.device = device;
    binding.mxfp4 = {load(fixture, "w13").to(device), load(fixture, "w2").to(device),
                     load(fixture, "s13").to(device).view(at::kFloat8_e8m0fnu),
                     load(fixture, "s2").to(device).view(at::kFloat8_e8m0fnu)};
    qvac_grid::FusedMoE moe(runner, &quant, "experts", std::move(binding));
    moe.process_weights_after_loading();
    int cases = 0, failures = 0, replays = 0;
    for (; fixture.tensors().contains("case" + std::to_string(cases) + ".hidden"); ++cases) {
      const std::string prefix = "case" + std::to_string(cases) + ".";
      const at::Tensor x = load(fixture, prefix + "hidden").to(device);
      const at::Tensor ids = load(fixture, prefix + "ids").to(device);
      const at::Tensor weights = load(fixture, prefix + "weights").to(device);
      const Reference expected = reference(fixture, prefix);
      const qvac_grid::StandardTopKOutput routing{weights, ids, {}};
      bool eager_ok = true;
      float native_diff = 0;
      for (int run = 0; run < 3 && eager_ok; ++run) {
        const at::Tensor eager = moe.forward(x, routing).cpu();
        native_diff = std::max(native_diff, max_diff(eager, expected.out));
        const std::string error = mismatch(eager, expected);
        if (!error.empty()) {
          ++failures;
          eager_ok = false;
          std::cerr << "case " << cases << " (" << x.size(0) << " tokens): eager run " << run << ' ' << error
                    << '\n';
        }
      }
      std::cout << "case " << cases << " (" << x.size(0) << " tokens): upstream runs differing from its first: "
                << expected.differing_runs << " (at most " << expected.differing_elements
                << " elements), upstream spread " << expected.spread
                << ", native max |diff| vs upstream's first run " << native_diff << '\n';
      if (!eager_ok) continue;
      // The same forward captured once and replayed on fresh routing buffers.
      const at::Tensor static_x = x.clone(), static_ids = ids.clone(), static_weights = weights.clone();
      at::cuda::CUDAStream stream = at::cuda::getStreamFromPool(false, device_index);
      at::Tensor graph_out;
      at::cuda::CUDAGraph graph;
      {
        c10::cuda::CUDAStreamGuard stream_guard(stream);
        (void)moe.forward(static_x, {static_weights, static_ids, {}});  // warm on the capture stream
        stream.synchronize();
        graph.capture_begin();
        graph_out = moe.forward(static_x, {static_weights, static_ids, {}});
        graph.capture_end();
      }
      for (int replay = 0; replay < 2; ++replay) {
        graph_out.fill_(0);
        graph.replay();
        ++replays;
        const std::string error = mismatch(graph_out.cpu(), expected);
        if (!error.empty()) {
          ++failures;
          std::cerr << "case " << cases << ": graph replay " << replay << ' ' << error << '\n';
        }
      }
    }
    if (cases == 0) throw std::runtime_error("fixture has no cases");
    std::cout << "humming MoE: " << cases << " cases, " << replays << " graph replays, "
              << failures << " mismatches against upstream\n";
    return failures ? 1 : 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
