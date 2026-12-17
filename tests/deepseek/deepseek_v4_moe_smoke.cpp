#include "qvac_grid/kernels/aot_kernel_package.h"
#include "qvac_grid/kernels/deep_gemm_aot.h"
#include "qvac_grid/kernels/package_kernels.h"
#include "qvac_grid/models/deepseek_v4/deepseek_aot_ops.h"
#include "qvac_grid/models/deepseek_v4/deepseek_v4_model_config.h"
#include "qvac_grid/models/deepseek_v4/deepseek_v4_moe.h"
#include "qvac_grid/models/deepseek_v4/deepseek_v4_weights.h"
#include "qvac_grid/model_loader/kernel_manifest.h"
#include "qvac_grid/model_executor/multi_device_cuda_graph.h"

#include <ATen/ATen.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime_api.h>

#include <cstdlib>
#include <cstdint>
#include <memory>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {
std::uint64_t hash(const at::Tensor& value) {
  at::Tensor bytes = value.cpu().contiguous().view(at::kByte).flatten();
  const auto* data = bytes.const_data_ptr<std::uint8_t>();
  std::uint64_t result = 14695981039346656037ULL;
  for (std::int64_t i = 0; i < bytes.numel(); ++i) {
    result ^= data[i];
    result *= 1099511628211ULL;
  }
  return result;
}

void require_exact(const at::Tensor& actual, const at::Tensor& expected,
                   const char* context) {
  if (hash(actual) == hash(expected)) return;
  throw std::runtime_error(
      std::string(context) + ": differing_elements=" +
      std::to_string(actual.ne(expected).sum().item<std::int64_t>()) +
      " max_abs=" + std::to_string(
          (actual.to(at::kFloat) - expected.to(at::kFloat))
              .abs().max().item<float>()));
}

// Two independent Marlin calls may disagree in a few rounding steps. The
// alignment places an expert's rows with atomics, so a row can land in a
// different block of that expert, and the block decides where the GEMM splits
// its K reduction. With one alignment the runner is exact (checked below);
// across calls each BF16 element stays within two units in the last place and
// almost every element is bitwise equal.
void require_same_up_to_alignment(const at::Tensor& actual,
                                  const at::Tensor& expected,
                                  const char* context) {
  if (hash(actual) == hash(expected)) return;
  const at::Tensor a = actual.to(at::kFloat), e = expected.to(at::kFloat);
  const at::Tensor magnitude = at::maximum(a.abs(), e.abs()).clamp_min(1e-30);
  const at::Tensor ulp = at::exp2(at::floor(at::log2(magnitude)) - 7);
  const float ulps = ((a - e).abs() / ulp).max().item<float>();
  const std::int64_t differing = actual.ne(expected).sum().item<std::int64_t>();
  if (ulps <= 2.0f && differing * 1000 <= actual.numel()) return;
  throw std::runtime_error(
      std::string(context) + ": differing_elements=" + std::to_string(differing) +
      " of " + std::to_string(actual.numel()) + " max_ulps=" + std::to_string(ulps));
}
}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc != 5 && argc != 6)
      throw std::runtime_error(
          "usage: deepseek_v4_moe_smoke MODEL MANIFEST ARTIFACT_DIR DEVICE [TOKENS]");
    if (!std::getenv("CUDA_DISABLE_PTX_JIT") ||
        std::string(std::getenv("CUDA_DISABLE_PTX_JIT")) != "1")
      throw std::runtime_error("CUDA_DISABLE_PTX_JIT=1 is required");
    const int device = std::stoi(argv[4]);
    const std::int64_t tokens = argc == 6 ? std::stoll(argv[5]) : 5;
    if (tokens <= 0) throw std::runtime_error("TOKENS must be positive");
    c10::cuda::CUDAGuard guard(device);
    auto config = qvac_grid::DeepseekV4ModelConfig::from_model_directory(argv[1]);
    config.moe_runner_backend = "marlin";
    qvac_grid::DeepseekV4Weights weights(argv[1], config, 0, 4,
                                   at::Device(at::kCUDA, device));
    weights.load_target(1);
    qvac_grid::AotKernelPackage package(qvac_grid::KernelManifest::from_file(argv[2]), argv[3]);
    package.preflight("DeepseekV4ForCausalLM", "sm90", 4);
    qvac_grid::DeepseekAotOps ops(package, device);
    // DeepGEMM kernels are compiled by the PackageKernels sidecar.
    qvac_grid::PackageKernels deep_gemm_kernels(
        std::shared_ptr<const qvac_grid::AotKernelPackage>(&package, [](const auto*) {}), device);
    qvac_grid::DeepGemmAot& deep_gemm = deep_gemm_kernels.deep_gemm();
    const at::Tensor raw_w13_e0 = weights.tensor(
        "model.layers.0.mlp.experts.gate_up_proj.weight").select(0, 0).clone();
    const at::Tensor raw_w2_e0 = weights.tensor(
        "model.layers.0.mlp.experts.down_proj.weight").select(0, 0).clone();
    const at::Tensor raw_s13_e0 = weights.tensor(
        "model.layers.0.mlp.experts.gate_up_proj.weight_scale_inv")
                                       .select(0, 0)
                                       .clone();
    const at::Tensor raw_s2_e0 = weights.tensor(
        "model.layers.0.mlp.experts.down_proj.weight_scale_inv")
                                      .select(0, 0)
                                      .clone();
    qvac_grid::DeepseekV2MoE moe(weights, config, ops, deep_gemm, 0, 4);
    const auto options = at::TensorOptions().device(at::kCUDA, device);
    at::Tensor input = at::cos(
        at::arange(tokens * config.hidden_size, options.dtype(at::kFloat)) *
        0.0007)
        .to(at::kBFloat16).reshape({tokens, config.hidden_size}).contiguous();
    at::Tensor input_ids = tokens == 5
        ? at::tensor({9419, 1, 7, 1024, 129279}, options.dtype(at::kLong))
        : at::full({tokens}, 9419, options.dtype(at::kLong));
    const auto routing = moe.route(input, input_ids);
    const auto production = moe.routed_experts(input, routing);
    const auto comparison = moe.routed_experts_trace(input, routing);
    require_same_up_to_alignment(production, comparison.output,
                                 "FusedMoE dispatch differs from direct Marlin runner");
    require_exact(moe.routed_experts_trace(input, routing, &comparison).output,
                  comparison.output,
                  "Marlin runner differs on a replayed alignment");
    if (tokens != 5) {
      // Capture two independent calls on the same module. Marlin's reduction
      // locks and temporary tensors must belong to each graph, and replay must
      // consume new activations. Hold routing fixed to isolate the expert
      // runner independently of the gate GEMM.
      qvac_grid::MultiDeviceCudaGraph graph({device});
      qvac_grid::MultiDeviceCudaGraph other_graph({device});
      at::Tensor other_input = input.clone();
      {
        const qvac_grid::ModelCaptureMode capture_mode;
        graph.capture([&] {
          return moe.routed_experts(input, routing);
        }, true);
        other_graph.capture([&] {
          return moe.routed_experts(other_input, routing);
        }, true);
      }
      for (int replay = 0; replay < 3; ++replay) {
        graph.activate_streams();
        input.mul_(-0.75);
        graph.replay();
        graph.synchronize();
        const auto eager = moe.routed_experts(input, routing);
        require_same_up_to_alignment(graph.output(), eager,
                                     "FusedMoE graph replay differs from eager");
        graph.restore_streams();
        other_graph.replay();
        other_graph.synchronize();
        require_same_up_to_alignment(other_graph.output(), production,
                                     "FusedMoE independent graph output differs from eager");
      }
      const cudaError_t status = cudaDeviceSynchronize();
      if (status != cudaSuccess)
        throw std::runtime_error(std::string("DeepSeek route CUDA failure: ") +
                                 cudaGetErrorString(status));
      std::cout << "component=deepseek_v4_route tokens=" << tokens
                << " router_sum=" << routing.logits.sum().item<float>()
                << " weights_sum=" << routing.weights.sum().item<float>()
                << " ids_sum=" << routing.ids.sum().item<std::int64_t>()
                << '\n';
      return 0;
    }
    const at::Tensor shared = moe.shared_expert(input);
    const auto routed_trace = moe.routed_experts_trace(input, routing);
    const at::Tensor& routed = routed_trace.output;
    const auto aligned_count =
        routed_trace.num_tokens_post_padded[0].item<std::int32_t>();
    if (routing.logits.sizes() != at::IntArrayRef({5, 256}) ||
        routing.ids.sizes() != at::IntArrayRef({5, 6}) ||
        shared.sizes() != at::IntArrayRef({5, config.hidden_size}) ||
        routed.sizes() != at::IntArrayRef({5, config.hidden_size}))
      throw std::runtime_error("DeepSeek MoE component shape mismatch");
    if (cudaDeviceSynchronize() != cudaSuccess)
      throw std::runtime_error("DeepSeek MoE component failed");
    if (hash(routing.logits) != 13290181651541153142ULL ||
        hash(routing.weights) != 3759028233209691127ULL ||
        hash(routing.ids) != 9627333104727136885ULL ||
        hash(shared) != 6733292646869166046ULL ||
        hash(routed) != 2319876503177202272ULL ||
        hash(routed_trace.gate_up) != 8038856205401561514ULL ||
        hash(routed_trace.activated) != 16404376266142073738ULL ||
        hash(routed_trace.down) != 11953106788477168608ULL ||
        hash(raw_w13_e0) != 15192233574596267747ULL ||
        hash(raw_w2_e0) != 7260525454930606371ULL ||
        hash(raw_s13_e0) != 15709856489936886677ULL ||
        hash(raw_s2_e0) != 7434808891994335413ULL ||
        hash(moe.routed_w13().select(0, 0)) != 139579134181153430ULL ||
        hash(moe.routed_w2().select(0, 0)) != 6839141585024681551ULL ||
        hash(moe.routed_w13_scale().select(0, 0)) !=
            2373634888822180391ULL ||
        hash(moe.routed_w2_scale().select(0, 0)) !=
            1793745165133102299ULL)
      throw std::runtime_error("DeepSeek MoE numerical fixture mismatch");
    std::cout << "component=deepseek_v4_moe_frontend\n"
              << "router_sum=" << routing.logits.sum().item<float>() << "\n"
              << "weights_sum=" << routing.weights.sum().item<float>() << "\n"
              << "shared_sum=" << shared.to(at::kFloat).sum().item<float>() << "\n"
              << "routed_sum=" << routed.to(at::kFloat).sum().item<float>() << "\n"
              << "router_fnv1a=" << hash(routing.logits) << "\n"
              << "weights_fnv1a=" << hash(routing.weights) << "\n"
              << "ids_fnv1a=" << hash(routing.ids) << "\n"
              << "shared_fnv1a=" << hash(shared) << "\n"
              << "routed_fnv1a=" << hash(routed) << "\n"
              << "routed_gate_up_fnv1a=" << hash(routed_trace.gate_up) << "\n"
              << "routed_activated_fnv1a=" << hash(routed_trace.activated) << "\n"
              << "routed_down_fnv1a=" << hash(routed_trace.down) << "\n"
              << "align_sorted_fnv1a=" << hash(routed_trace.sorted_token_ids) << "\n"
              << "align_experts_fnv1a=" << hash(routed_trace.expert_ids) << "\n"
              << "align_count_fnv1a=" << hash(routed_trace.num_tokens_post_padded) << "\n"
              << "align_count=" << aligned_count << "\n"
              << "align_sorted_used_fnv1a="
              << hash(routed_trace.sorted_token_ids.narrow(0, 0, aligned_count)) << "\n"
              << "align_experts_used_fnv1a="
              << hash(routed_trace.expert_ids.narrow(0, 0, aligned_count / 8)) << "\n"
              << "raw_w13_e0_fnv1a=" << hash(raw_w13_e0) << "\n"
              << "raw_w2_e0_fnv1a=" << hash(raw_w2_e0) << "\n"
              << "raw_s13_e0_fnv1a=" << hash(raw_s13_e0) << "\n"
              << "raw_s2_e0_fnv1a=" << hash(raw_s2_e0) << "\n"
              << "w13_e0_fnv1a=" << hash(moe.routed_w13().select(0, 0)) << "\n"
              << "w2_e0_fnv1a=" << hash(moe.routed_w2().select(0, 0)) << "\n"
              << "s13_e0_fnv1a=" << hash(moe.routed_w13_scale().select(0, 0)) << "\n"
              << "s2_e0_fnv1a=" << hash(moe.routed_w2_scale().select(0, 0)) << "\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "deepseek_v4_moe_smoke: FAIL: " << error.what() << '\n';
    return 1;
  }
}
