#include "qvac_grid/kernels/batch_invariant_ops.h"
#include "qvac_grid/models/qwen4_exp/qwen_package_kernels.h"
#include "qvac_grid/model_executor/runtime_options.h"
#include "qvac_grid/model_loader/safetensors.h"
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAGraph.h>
#include <c10/cuda/CUDAGuard.h>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
namespace {

at::Tensor load(const qvac_grid::SafetensorsFile& file, const std::string& name,
                const at::Device& device) {
  const qvac_grid::TensorInfo& info = file.tensor(name);
  at::ScalarType type;
  if (info.dtype == "F16") type = at::kHalf;
  else if (info.dtype == "BF16") type = at::kBFloat16;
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
    if (argc != 4) throw std::invalid_argument("usage: batch_invariant_smoke MANIFEST DEVICE FIXTURE");
    const at::Device device(at::kCUDA, std::stoi(argv[2]));
    c10::cuda::CUDAGuard guard(device);
    auto& kernels = qvac_grid::qwen_package_kernels(device.index(), argv[1]);
    const qvac_grid::SafetensorsFile fixture(argv[3]);
    qvac_grid::set_deterministic_inference(true);
    namespace bi = qvac_grid::batch_invariant;
    int checks = 0;
    const auto check = [&](const at::Tensor& actual, const std::string& name) {
      const auto expected = load(fixture, name, device);
      // Compare storage bytes, not a tolerance (or torch.equal's dtype conversion).
      if (actual.scalar_type() != expected.scalar_type() || actual.sizes() != expected.sizes() ||
          !at::equal(actual.contiguous().reshape({-1}).view(at::kByte), expected.contiguous().reshape({-1}).view(at::kByte)))
        throw std::runtime_error("bit-exact differential failed: " + name);
      ++checks;
    };
    for (int i = 0; fixture.tensors().contains("case" + std::to_string(i) + ".input"); ++i) {
      const std::string prefix = "case" + std::to_string(i) + ".";
      auto input = load(fixture, prefix + "input", device);
      auto weight = load(fixture, prefix + "weight", device);
      check(bi::log_softmax(input, -1, &kernels), prefix + "logsoftmax");
      check(bi::mean(input, {-1}, true, &kernels), prefix + "mean");
      check(bi::mean(input, {-1}, false, &kernels, at::kFloat), prefix + "mean_dtype");
      check(bi::rms_norm(input, {input.size(-1)}, weight, 1e-6, &kernels), prefix + "rms");
      check(bi::rms_norm(input, {input.size(-1)}, std::nullopt, std::nullopt, &kernels),
            prefix + "rms_default");
      // Same row alone versus embedded in each tested batch, independently of oracle.
      auto alone = input.narrow(0, 0, 1);
      for (auto pair : {std::make_pair(bi::log_softmax(input, -1, &kernels), bi::log_softmax(alone, -1, &kernels)),
                        std::make_pair(bi::mean(input, {-1}, true, &kernels), bi::mean(alone, {-1}, true, &kernels)),
                        std::make_pair(bi::rms_norm(input, {input.size(-1)}, weight, 1e-6, &kernels),
                                       bi::rms_norm(alone, {input.size(-1)}, weight, 1e-6, &kernels))}) {
        if (!at::equal(pair.first.narrow(0, 0, 1), pair.second))
          throw std::runtime_error("batch invariance failed: " + prefix);
        ++checks;
      }
    }
    for (int projection : {0, 1}) {
      for (int rows : {1, 16, 257}) {
        const auto prefix = "linear" + std::to_string(projection) + "_" + std::to_string(rows) + ".";
        const auto input = load(fixture, prefix + "input", device);
        const auto weight = load(fixture, prefix + "weight", device);
        check(bi::linear(input, weight, &kernels), prefix + "output");
      }
    }
    for (int projection : {0, 1, 2, 3}) {
      for (int rows : {1, 16, 257}) {
        const auto prefix = "biased" + std::to_string(projection) + "_" + std::to_string(rows) + ".";
        const auto input = load(fixture, prefix + "input", device);
        const auto weight = load(fixture, prefix + "weight", device);
        const auto bias = load(fixture, prefix + "bias", device);
        check(bi::linear(input, weight, &kernels, bias), prefix + "output");
      }
    }
    for (auto dtype : {"bfloat16", "float16", "float32"}) {
      for (int rows : {1, 16, 257}) {
        const auto prefix = std::string("persistent_torch.") + dtype + "_" +
            std::to_string(rows) + ".";
        const auto x = load(fixture, prefix + "input", device);
        const auto b = load(fixture, prefix + "right", device);
        const auto w = load(fixture, prefix + "weight", device);
        const auto bias = load(fixture, prefix + "bias", device);
        check(bi::mm(x, b, &kernels), prefix + "mm");
        check(bi::linear(x, w, &kernels, bias), prefix + "addmm");
      }
    }
    for (int width : {128, 1025, 5120}) {
      for (int rows : {1, 17}) {
        const auto prefix = "fused_rms_" + std::to_string(width) + "_" + std::to_string(rows) + ".";
        const auto x = load(fixture, prefix + "input", device);
        const auto residual = load(fixture, prefix + "residual", device);
        const auto weight = load(fixture, prefix + "weight", device);
        bi::prepare_rms_norm(kernels, x.scalar_type(), width, 1e-6, true);
        check(bi::rms_norm(x, {width}, weight, 1e-6, &kernels), prefix + "rms");
        const auto [out, updated] = bi::fused_add_rms_norm(x, residual, weight, 1e-6, kernels);
        check(out, prefix + "output");
        check(updated, prefix + "updated");
      }
    }
    for (auto dtype : {"float16", "bfloat16", "float32"}) {
      const std::string prefix = std::string("strided") + dtype + ".";
      auto packed = load(fixture, prefix + "input", device);
      auto storage = at::empty({packed.size(0), packed.size(1), packed.size(2)*2}, packed.options());
      auto input = storage.slice(2, 0, storage.size(2), 2);
      input.copy_(packed);
      check(bi::mean(input, {1}, false, &kernels), prefix + "mean");
      check(bi::mean(input, {1, 2}, true, &kernels), prefix + "multi");
      check(bi::mean(input, {}, false, &kernels), prefix + "all");
      check(bi::log_softmax(input, -1, &kernels), prefix + "logsoftmax");
    }
    {
      const auto stream = c10::cuda::getStreamFromPool(false, device.index());
      const c10::cuda::CUDAStreamGuard stream_guard(stream);
      auto input = load(fixture, "case7.input", device);
      auto projected = load(fixture, "biased0_16.input", device);
      const auto weight = load(fixture, "biased0_16.weight", device);
      auto bias = load(fixture, "biased0_16.bias", device);
      const auto compute = [&]() {
        return std::vector<at::Tensor>{bi::log_softmax(input, -1, &kernels),
            bi::mean(input, {-1}, true, &kernels),
            bi::rms_norm(input, {input.size(-1)}, std::nullopt, std::nullopt, &kernels),
            bi::linear(projected, weight, &kernels, bias)};
      };
      (void)compute();  // Compile and populate the default-weight cache before capture.
      stream.synchronize();
      at::cuda::CUDAGraph graph;
      graph.capture_begin(at::cuda::graph_pool_handle(), cudaStreamCaptureModeThreadLocal);
      auto captured = compute();
      graph.capture_end();
      input.mul_(0.5);
      projected.mul_(0.5);
      bias.add_(0.25);
      const auto expected = compute();
      graph.replay();
      stream.synchronize();
      for (std::size_t i = 0; i < expected.size(); ++i) {
        if (!at::equal(captured[i], expected[i]))
          throw std::runtime_error("batch-invariant graph replay differs from eager");
        ++checks;
      }
    }
    qvac_grid::set_deterministic_inference(false);
    auto input = load(fixture, "case0.input", device);
    if (!at::equal(bi::log_softmax(input, -1, nullptr), at::log_softmax(input, -1)) ||
        !at::equal(bi::mean(input, {-1}, true, nullptr), input.mean(-1, true)))
      throw std::runtime_error("ordinary-mode dispatch changed");
    {
      const auto x = load(fixture, "biased0_16.input", device);
      const auto w = load(fixture, "biased0_16.weight", device);
      const auto bias = load(fixture, "biased0_16.bias", device);
      if (!at::equal(bi::linear(x, w, nullptr, bias), at::linear(x, w, bias)))
        throw std::runtime_error("ordinary biased linear dispatch changed");
      ++checks;
    }
    std::cout << "bit_exact_checks=" << checks << " status=pass\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
