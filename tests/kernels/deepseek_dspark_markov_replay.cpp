// Native DSpark Markov draft block (dspark_draft_markov_block, the
// MarkovSampleStep Triton kernels compiled at run time, DraftNoise) against
// the fixture tools/upstream_reference/dspark_markov_fixture.py writes from
// SGLang: identical draft tokens, bit-identical fp32 step
// logits and the same noise offset after every block.  Rank 0 of the TP
// group runs the block; the other ranks' vocabulary shards are emulated in
// the gather exactly as the fixture emulates them.
#include "qvac_grid/kernels/aot_kernel_package.h"
#include "qvac_grid/models/deepseek_v4/deepseek_aot_ops.h"
#include "qvac_grid/models/deepseek_v4/deepseek_v4_dspark.h"
#include "qvac_grid/model_loader/kernel_manifest.h"
#include "qvac_grid/model_loader/safetensors.h"

#include <ATen/ATen.h>
#include <c10/cuda/CUDAGuard.h>

#include <cstdlib>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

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

bool same_bytes(const at::Tensor& actual, const at::Tensor& expected) {
  return actual.scalar_type() == expected.scalar_type() &&
         actual.sizes() == expected.sizes() &&
         at::equal(actual.contiguous().reshape({-1}).view(at::kByte),
                   expected.contiguous().reshape({-1}).view(at::kByte));
}

}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc != 5) {
      throw std::invalid_argument(
          "usage: deepseek_dspark_markov_replay MANIFEST ARTIFACT_DIR DEVICE FIXTURE");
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
    const at::Tensor w1 = load(fixture, "w1", device);
    const at::Tensor w2 = load(fixture, "w2", device);
    const std::int64_t vocab = w1.size(0);
    int checks = 0;
    for (const std::string name :
         {"greedy1", "sampled1", "mixed3", "mixed8", "ties2", "whole2"}) {
      const std::string prefix = name + ".";
      const at::Tensor meta = load(fixture, prefix + "meta", at::kCPU);
      const auto* m = meta.const_data_ptr<std::int64_t>();
      const std::int64_t world = m[0], batch = m[1], gamma = m[2];
      const std::uint64_t seed = static_cast<std::uint64_t>(m[3]);
      if (qvac_grid::dspark_draft_noise_key(seed) != m[4])
        throw std::runtime_error(name + ": draft_noise_key differs from upstream");
      const std::int64_t local = vocab / world;
      std::vector<at::Tensor> bases;
      for (std::int64_t rank = 0; rank < world; ++rank)
        bases.push_back(load(fixture, prefix + "base" + std::to_string(rank), device));
      const at::Tensor anchors = load(fixture, prefix + "anchors", device);
      const at::Tensor temperatures = load(fixture, prefix + "step_temperatures", device);
      qvac_grid::DSparkDraftNoise noise{
          .key = qvac_grid::dspark_draft_noise_key(seed),
          .offset = load(fixture, prefix + "offset", device)};
      // The step the block is on and its previous tokens, for the emulated
      // ranks of the gather.
      at::Tensor previous;
      std::int64_t step = -1;
      const at::Tensor local_w2 = w2.narrow(0, 0, local).contiguous();
      const auto step_bias = [&](const at::Tensor& tokens) {
        previous = tokens;
        ++step;
        return qvac_grid::dspark_markov_step_bias(w1, local_w2, tokens);
      };
      const auto gather = [&](const at::Tensor& rank0) {
        std::vector<at::Tensor> parts{rank0};
        for (std::int64_t rank = 1; rank < world; ++rank) {
          const at::Tensor bias = qvac_grid::dspark_markov_step_bias(
              w1, w2.narrow(0, rank * local, local), previous);
          parts.push_back(bases[rank].view({batch, gamma, local}).select(1, step)
                              .to(at::kFloat) + bias.to(at::kFloat));
        }
        return at::cat(parts, 1);
      };
      const qvac_grid::DSparkMarkovShard shard{
          .vocab_size = vocab, .vocab_start = 0, .rank = 0, .world_size = world};
      for (int block = 0; block < 2; ++block) {
        step = -1;
        const std::string tag = prefix + "block" + std::to_string(block) + ".";
        auto [tokens, step_logits] = qvac_grid::dspark_draft_markov_block(
            ops, shard, step_bias, bases[0], gamma, anchors, temperatures, noise,
            at::empty({batch, gamma, vocab}, temperatures.options()),
            [](at::Tensor&) {}, gather);
        const at::Tensor expected_tokens = load(fixture, tag + "tokens", device);
        if (!at::equal(tokens, expected_tokens)) {
          std::cerr << name << " block " << block << " native tokens\n"
                    << tokens.cpu() << "\nupstream\n" << expected_tokens.cpu() << '\n';
          throw std::runtime_error(tag + "tokens differ from upstream");
        }
        if (!same_bytes(step_logits, load(fixture, tag + "step_logits", device)))
          throw std::runtime_error(tag + "step logits differ from upstream");
        if (!at::equal(noise.offset, load(fixture, tag + "offset", device)))
          throw std::runtime_error(tag + "noise offset differs from upstream");
        checks += 3;
      }
    }
    std::cout << "deepseek_dspark_markov_replay: PASS " << checks
              << " bit-exact checks against upstream draft_markov_block\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "deepseek_dspark_markov_replay: FAIL: " << error.what() << '\n';
    return 1;
  }
}
