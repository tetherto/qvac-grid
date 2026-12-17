// The DSpark draft block's SWA keys (DeepseekAotOps::
// build_dspark_swa_page_indices: the _window_gather_kernel and
// _swa_page_indices_kernel Triton kernels) against the fixture
// tools/upstream_reference/dspark_swa_indices_fixture.py writes from SGLang:
// indices and lengths bit-identical.
#include "qvac_grid/kernels/aot_kernel_package.h"
#include "qvac_grid/models/deepseek_v4/deepseek_aot_ops.h"
#include "qvac_grid/model_loader/kernel_manifest.h"
#include "qvac_grid/model_loader/safetensors.h"

#include <ATen/ATen.h>
#include <c10/cuda/CUDAGuard.h>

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
  if (info.dtype == "I32") type = at::kInt;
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
          "usage: deepseek_dspark_swa_indices_replay MANIFEST ARTIFACT_DIR DEVICE FIXTURE");
    }
    const char* ptx_jit = std::getenv("CUDA_DISABLE_PTX_JIT");
    if (ptx_jit == nullptr || std::string(ptx_jit) != "1")
      throw std::runtime_error("CUDA_DISABLE_PTX_JIT=1 is required");
    const at::Device device(at::kCUDA, std::stoi(argv[3]));
    c10::cuda::CUDAGuard guard(device);
    qvac_grid::AotKernelPackage package(
        qvac_grid::KernelManifest::from_file(argv[1]), argv[2]);
    qvac_grid::DeepseekAotOps ops(package, device.index());
    const qvac_grid::SafetensorsFile fixture(argv[4]);
    const at::Tensor req_to_token = load(fixture, "req_to_token", device);
    const at::Tensor full_to_swa = load(fixture, "full_to_swa", device);
    const at::Tensor valid_from = load(fixture, "valid_from", device);
    const std::int64_t window = load(fixture, "swa_window", at::kCPU).item<std::int64_t>();
    const std::int64_t cases = load(fixture, "cases", at::kCPU).item<std::int64_t>();
    int checks = 0;
    for (std::int64_t c = 0; c < cases; ++c) {
      const std::string k = "case" + std::to_string(c) + ".";
      const std::int64_t block = load(fixture, k + "block", at::kCPU).item<std::int64_t>();
      const at::Tensor expected = load(fixture, k + "indices", device);
      const at::Tensor expected_lengths = load(fixture, k + "lengths", device);
      at::Tensor indices = at::full(expected.sizes(), 7, expected.options());
      at::Tensor lengths = at::full(expected_lengths.sizes(), 7, expected_lengths.options());
      ops.build_dspark_swa_page_indices(
          req_to_token, full_to_swa, load(fixture, k + "request_slots", device),
          load(fixture, k + "seq_lens_causal", device), load(fixture, k + "out_loc", device),
          valid_from, block, window, indices, lengths);
      if (!at::equal(indices, expected) || !at::equal(lengths, expected_lengths)) {
        throw std::runtime_error(k + " differs from upstream (" +
                                 std::to_string(indices.ne(expected).sum().item<std::int64_t>()) +
                                 " index entries, " +
                                 std::to_string(lengths.ne(expected_lengths).sum().item<std::int64_t>()) +
                                 " lengths)");
      }
      checks += 2;
    }
    std::cout << "deepseek_dspark_swa_indices_replay: PASS " << checks
              << " bit-exact checks against upstream get_dspark_swa_page_indices\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "deepseek_dspark_swa_indices_replay: FAIL: " << error.what() << '\n';
    return 1;
  }
}
