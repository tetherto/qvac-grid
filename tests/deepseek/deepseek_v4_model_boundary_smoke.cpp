#include "qvac_grid/models/deepseek_v4/deepseek_v4_model_config.h"
#include "qvac_grid/models/deepseek_v4/deepseek_v4_weight_loader.h"
#include "qvac_grid/models/deepseek_v4/deepseek_v4_weight_schema.h"

#include <ATen/ATen.h>
#include <c10/cuda/CUDAGuard.h>

#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

const qvac_grid::DeepseekV4WeightSlice& find_slice(
    const qvac_grid::DeepseekV4WeightLoadPlan& plan, std::string_view name) {
  for (const auto& slice : plan.weights) {
    if (slice.checkpoint_name == name) return slice;
  }
  throw std::runtime_error("missing DeepSeek boundary tensor: " +
                           std::string(name));
}

std::uint64_t fnv1a(const at::Tensor& tensor) {
  const at::Tensor bytes = tensor.cpu().contiguous().view(at::kByte).flatten();
  const auto* data = bytes.const_data_ptr<std::uint8_t>();
  std::uint64_t hash = 14695981039346656037ULL;
  for (std::int64_t index = 0; index < bytes.numel(); ++index) {
    hash ^= data[index];
    hash *= 1099511628211ULL;
  }
  return hash;
}

at::Tensor reference_tensor(
    const std::filesystem::path& directory, std::string_view name,
    at::IntArrayRef shape, at::ScalarType dtype, const at::Device& device) {
  const std::filesystem::path path =
      directory / (std::string(name) + ".bin");
  std::ifstream input(path, std::ios::binary | std::ios::ate);
  if (!input) throw std::runtime_error("could not open " + path.string());
  const std::streamsize size = input.tellg();
  input.seekg(0);
  std::vector<std::uint8_t> bytes(static_cast<std::size_t>(size));
  if (size != 0 &&
      !input.read(reinterpret_cast<char*>(bytes.data()), size))
    throw std::runtime_error("could not read " + path.string());
  const std::int64_t elements =
      std::accumulate(shape.begin(), shape.end(), std::int64_t{1},
                      std::multiplies<>());
  if (size != elements * static_cast<std::int64_t>(c10::elementSize(dtype)))
    throw std::runtime_error("invalid reference byte count for " +
                             std::string(name));
  return at::from_blob(
             bytes.data(), {size},
             at::TensorOptions().device(at::kCPU).dtype(at::kByte))
      .clone()
      .view(dtype)
      .reshape(shape)
      .to(device);
}

void compare_reference(
    std::string_view name, const at::Tensor& actual,
    const std::filesystem::path& directory, double max_tolerance,
    double mean_tolerance) {
  const at::Tensor expected = reference_tensor(
      directory, name, actual.sizes(), actual.scalar_type(), actual.device());
  const at::Tensor error =
      (actual.to(at::kFloat) - expected.to(at::kFloat)).abs();
  const double maximum = error.max().item<double>();
  const double mean = error.mean().item<double>();
  std::cout << name << "_reference_max_abs_error=" << maximum << "\n"
            << name << "_reference_mean_abs_error=" << mean << "\n";
  if (maximum > max_tolerance || mean > mean_tolerance)
    throw std::runtime_error(
        "DeepSeek model-boundary upstream reference mismatch: " +
        std::string(name));
}

}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc != 4 && argc != 5)
      throw std::runtime_error(
          "usage: deepseek_v4_model_boundary_smoke MODEL DEVICE TP_SIZE "
          "[UPSTREAM_REFERENCE_DIRECTORY]");
    if (!std::getenv("CUDA_DISABLE_PTX_JIT") ||
        std::string(std::getenv("CUDA_DISABLE_PTX_JIT")) != "1")
      throw std::runtime_error("CUDA_DISABLE_PTX_JIT=1 is required");
    const std::filesystem::path model(argv[1]);
    const int device_index = std::stoi(argv[2]);
    const std::int64_t tp_size = std::stoll(argv[3]);
    if (tp_size != 4)
      throw std::runtime_error("DeepSeek boundary fixture requires TP4");
    c10::cuda::CUDAGuard guard(device_index);
    const at::Device device(at::kCUDA, device_index);
    const auto config =
        qvac_grid::DeepseekV4ModelConfig::from_model_directory(model);
    const auto schema =
        qvac_grid::DeepseekV4WeightSchema::from_model_directory(model);
    const at::Tensor token_ids = at::tensor(
        {1, 32319, 32320, 64639, 64640, 96959, 96960, 129279},
        at::TensorOptions().device(device).dtype(at::kLong));
    at::Tensor embeddings = at::zeros(
        {token_ids.numel(), config.hidden_size},
        at::TensorOptions().device(device).dtype(at::kBFloat16));
    std::vector<at::Tensor> local_logits;
    local_logits.reserve(static_cast<std::size_t>(tp_size));

    at::Tensor hidden =
        at::sin(at::arange(
                    3 * config.hidden_size,
                    at::TensorOptions().device(device).dtype(at::kFloat)) *
                0.0003)
            .to(at::kBFloat16)
            .reshape({3, config.hidden_size})
            .contiguous();
    at::Tensor normalized;
    for (std::int64_t rank = 0; rank < tp_size; ++rank) {
      qvac_grid::DeepseekV4WeightLoader loader(
          model, config, schema, rank, tp_size);
      const auto plan = loader.plan();
      at::Tensor embedding =
          loader.load(find_slice(plan, "embed.weight"), device);
      const std::int64_t local_vocab = embedding.size(0);
      const std::int64_t begin = rank * local_vocab;
      const at::Tensor selected =
          at::nonzero(token_ids.ge(begin).logical_and(
                          token_ids.lt(begin + local_vocab)))
              .flatten();
      if (selected.numel() != 0) {
        const at::Tensor local_ids =
            token_ids.index_select(0, selected) - begin;
        embeddings.index_copy_(
            0, selected, embedding.index_select(0, local_ids));
      }
      embedding = at::Tensor{};

      if (rank == 0) {
        const at::Tensor norm =
            loader.load(find_slice(plan, "norm.weight"), device)
                .to(at::kFloat);
        const at::Tensor hidden_fp32 = hidden.to(at::kFloat);
        normalized =
            (hidden_fp32 *
             at::rsqrt(hidden_fp32.square().mean(-1, true) +
                       config.rms_norm_eps) *
             norm)
                .to(at::kBFloat16)
                .contiguous();
      }
      at::Tensor head = loader.load(find_slice(plan, "head.weight"), device);
      local_logits.push_back(at::matmul(normalized, head.t()).contiguous());
    }
    at::Tensor logits = at::cat(local_logits, 1).to(at::kFloat).contiguous();

    std::cout << "component=deepseek_v4_model_boundary\n"
              << "tp_size=" << tp_size << "\n"
              << "embedding_fnv1a=" << fnv1a(embeddings) << "\n"
              << "normalized_fnv1a=" << fnv1a(normalized) << "\n"
              << "logits_fnv1a=" << fnv1a(logits) << "\n"
              << "embedding_sum=" << embeddings.to(at::kFloat).sum().item<double>()
              << "\n"
              << "logits_sum=" << logits.sum().item<double>() << "\n";

    if (argc == 5) {
      const std::filesystem::path reference(argv[4]);
      compare_reference("embeddings", embeddings, reference, 0.0, 0.0);
      compare_reference("normalized", normalized, reference, 0.0, 0.0);
      compare_reference("logits", logits, reference, 0.0, 0.0);
    }
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "deepseek_v4_model_boundary_smoke: FAIL: "
              << error.what() << '\n';
    return 1;
  }
}
