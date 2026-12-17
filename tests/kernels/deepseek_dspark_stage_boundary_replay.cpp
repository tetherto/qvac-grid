// The DSpark draft stages' unfused mHC boundaries (DeepseekV4Hyperconnection
// ::pre_then_norm: DeepGEMM hc prenorm, TileLang mhc_pre_big_fuse without the
// norm, FlashInfer CuTe RMSNorm; the standalone mhc_post between attention and
// FFN), the draft's hc head (dspark_hc_head) and DeepseekAotOps::rms_norm
// against the fixture
// tools/upstream_reference/dspark_stage_boundary_fixture.py writes from
// SGLang: every output bit-identical.
#include "qvac_grid/kernels/aot_kernel_package.h"
#include "qvac_grid/layers/hyperconnection/package_mhc_kernels.h"
#include "qvac_grid/layers/norm/rms_norm.h"
#include "qvac_grid/kernels/deep_gemm_aot.h"
#include "qvac_grid/models/deepseek_v4/deepseek_aot_ops.h"
#include "qvac_grid/models/deepseek_v4/deepseek_v4_dspark.h"
#include "qvac_grid/models/deepseek_v4/deepseek_v4_hyperconnection.h"
#include "qvac_grid/model_loader/kernel_manifest.h"
#include "qvac_grid/kernels/package_kernels.h"
#include "qvac_grid/model_loader/safetensors.h"

#include <ATen/ATen.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime_api.h>

#include <cstdlib>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {

at::Tensor load(const qvac_grid::SafetensorsFile& file, const std::string& name,
                const at::Device& device) {
  const qvac_grid::TensorInfo& info = file.tensor(name);
  at::ScalarType type;
  if (info.dtype == "BF16") type = at::kBFloat16;
  else if (info.dtype == "F32") type = at::kFloat;
  else if (info.dtype == "I64") type = at::kLong;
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
    if (argc != 5) {
      throw std::invalid_argument(
          "usage: deepseek_dspark_stage_boundary_replay MANIFEST ARTIFACT_DIR DEVICE FIXTURE");
    }
    const char* ptx_jit = std::getenv("CUDA_DISABLE_PTX_JIT");
    if (ptx_jit == nullptr || std::string(ptx_jit) != "1")
      throw std::runtime_error("CUDA_DISABLE_PTX_JIT=1 is required");
    const at::Device device(at::kCUDA, std::stoi(argv[3]));
    c10::cuda::CUDAGuard guard(device);
    qvac_grid::AotKernelPackage package(
        qvac_grid::KernelManifest::from_file(argv[1]), argv[2]);
    qvac_grid::DeepseekAotOps ops(package, device.index());
    qvac_grid::PackageKernels kernels(
        std::shared_ptr<const qvac_grid::AotKernelPackage>(&package, [](const auto*) {}),
        device.index());
    const auto mhc = qvac_grid::make_package_mhc_kernels(kernels);
    const qvac_grid::SafetensorsFile fixture(argv[4]);
    int sms = 0;
    if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device.index()) !=
        cudaSuccess)
      throw std::runtime_error("cannot query the SM count");
    const qvac_grid::DeepseekHyperconnectionParams params{
        .hc_mult = 4, .hidden_size = 4096, .rms_norm_eps = 1e-6, .hc_eps = 1e-6,
        .post_mult_value = qvac_grid::kDeepseekV4MhcPostMultValue, .sinkhorn_iters = 20};
    int checks = 0;
    const auto check = [&](const at::Tensor& actual, const std::string& name) {
      const at::Tensor expected = load(fixture, name, device);
      if (actual.scalar_type() != expected.scalar_type() ||
          actual.sizes() != expected.sizes() ||
          !at::equal(actual.contiguous().reshape({-1}).view(at::kByte),
                     expected.contiguous().reshape({-1}).view(at::kByte))) {
        throw std::runtime_error(
            name + " differs from upstream (max abs diff " +
            std::to_string((actual.to(at::kFloat) - expected.to(at::kFloat))
                               .abs().max().item<float>()) + ")");
      }
      ++checks;
    };
    // pre_then_norm with the fixture's parameters.
    const auto read = [&](const std::string& kind, const at::Tensor& residual) {
      const at::Tensor fn = load(fixture, kind + ".fn", device);
      const std::int64_t splits = qvac_grid::deepseek_v4_mhc_pre_num_splits(
          residual.size(0), params.hc_mult * params.hidden_size, sms);
      // The shared package mHC kernels: hc_pre(norm=None), then RMSNorm.
      auto mixed = mhc->pre(residual, fn, load(fixture, kind + ".scale", device),
                            load(fixture, kind + ".base", device), at::Tensor(), splits, params);
      mixed.layer_input = mhc->norm(mixed.layer_input, load(fixture, kind + ".norm", device),
                                    params.rms_norm_eps);
      return mixed;
    };
    const at::Tensor rows = load(fixture, "rows", at::kCPU);
    for (std::int64_t i = 0; i < rows.numel(); ++i) {
      const std::string prefix = "rows" + std::to_string(rows[i].item<std::int64_t>()) + ".";
      const at::Tensor residual = load(fixture, prefix + "residual", device);
      const auto attention = read("attn", residual);
      check(attention.post, prefix + "attn.post");
      check(attention.combine, prefix + "attn.comb");
      check(attention.layer_input, prefix + "attn.input");
      // The standalone mhc_post (hc_post): small batches split the hidden
      // dimension (a5117beb1).
      const at::Tensor after = mhc->post(
          load(fixture, prefix + "branch", device), residual, attention.post, attention.combine,
          params, qvac_grid::mhc_post_num_h_blocks(residual.size(0), params.hidden_size));
      check(after, prefix + "after_attention");
      const auto ffn = read("ffn", after);
      check(ffn.post, prefix + "ffn.post");
      check(ffn.combine, prefix + "ffn.comb");
      check(ffn.layer_input, prefix + "ffn.input");
    }
    for (const int t : {5, 6, 30, 48}) {
      const std::string prefix = "head" + std::to_string(t) + ".";
      check(qvac_grid::dspark_hc_head(load(fixture, prefix + "input", device),
                                      load(fixture, "head.fn", device),
                                      load(fixture, "head.scale", device),
                                      load(fixture, "head.base", device), 1e-6, 1e-6),
            prefix + "output");
    }
    for (const int t : {1, 6, 40, 300}) {
      const std::string prefix = "rmsnorm" + std::to_string(t) + ".";
      check(qvac_grid::rms_norm(ops.kernels(), load(fixture, prefix + "input", device),
                         load(fixture, "attn.norm", device), params.rms_norm_eps),
            prefix + "output");
    }
    std::cout << "deepseek_dspark_stage_boundary_replay: PASS " << checks
              << " bit-exact checks against upstream mhc_pre/mhc_post/hc_head_torch/RMSNorm\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "deepseek_dspark_stage_boundary_replay: FAIL: " << error.what() << '\n';
    return 1;
  }
}
