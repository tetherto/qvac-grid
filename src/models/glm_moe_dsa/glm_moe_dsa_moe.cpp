// GlmMoeDsaForCausalLM routed experts: DeepseekV2MoE's FusedMoE with
// Fp8Config's flashinfer_trtllm block-FP8 method (DeepSeekFp8, fused
// DeepSeekV3 routing), over the model's loaded FusedMoE-layout tensors.

#include "qvac_grid/layers/quantization/fp8.h"
#include "qvac_grid/layers/moe/fp8_flashinfer_trtllm.h"
#include "qvac_grid/layers/moe/method_config.h"
#include "qvac_grid/layers/moe/expert_partition.h"
#include "qvac_grid/models/glm_moe_dsa/glm_moe_dsa_seams.h"
#include "qvac_grid/kernels/kernel_backend_defaults.h"

#include <c10/cuda/CUDAException.h>
#include <cuda_runtime_api.h>

#include <stdexcept>
#include <tuple>

namespace qvac_grid {
namespace {
// BF16 [E, M, K] -> e4m3 [E, M, K] with fp32 [E, M/128, K/128] block scales
// (dequantization multipliers, as a block-FP8 checkpoint's weight_scale_inv),
// one expert at a time.
std::pair<at::Tensor, at::Tensor> block_fp8(const at::Tensor& w) {
  const auto e = w.size(0), m = w.size(1), k = w.size(2);
  if (w.scalar_type() != at::kBFloat16 || m % 128 || k % 128)
    throw std::invalid_argument("GlmMoeDsa BF16 experts need [E, M, K] BF16 with M and K multiples of 128");
  auto values = at::empty({e, m, k}, w.options().dtype(at::kFloat8_e4m3fn));
  auto scales = at::empty({e, m / 128, k / 128}, w.options().dtype(at::kFloat));
  for (std::int64_t i = 0; i < e; ++i) {
    const auto blocks = w.select(0, i).to(at::kFloat).view({m / 128, 128, k / 128, 128});
    const auto scale = blocks.abs().amax({1, 3}, true).clamp_min(1e-12) / 448.0;
    values.select(0, i).copy_((blocks / scale).to(at::kFloat8_e4m3fn).view({m, k}));
    scales.select(0, i).copy_(scale.view({m / 128, k / 128}));
  }
  return {values, scales};
}
}  // namespace

std::unique_ptr<FusedMoE> make_glm_moe_dsa_experts(const GlmMoeDsaMoeSpec& spec,
    GlmMoeDsaExpertWeights weights, TopKConfig& routing, const PackageKernels& kernels,
    const AutotuneTable*, const at::Device& device) {
  if (spec.moe_runner_backend != "flashinfer_trtllm")
    throw std::invalid_argument("GlmMoeDsaForCausalLM: --moe-runner-backend " + spec.moe_runner_backend +
                                " has no block-FP8 MoE method (flashinfer_trtllm only)");
  if (spec.bf16_experts) {
    // The NVFP4 checkpoint's NEXTN layer: the draft's experts on the
    // block-FP8 method (the target verifies every draft token).
    std::tie(weights.w13_weight, weights.w13_weight_scale_inv) = block_fp8(weights.w13_weight);
    std::tie(weights.w2_weight, weights.w2_weight_scale_inv) = block_fp8(weights.w2_weight);
  }
  // Fp8BlockFlashinferTrtllmMoEMethod does not port the fused shared slot.
  if (spec.num_fused_shared_experts)
    throw std::invalid_argument("GlmMoeDsaForCausalLM: fused shared experts are not ported for the "
                                "block-FP8 TRT-LLM MoE");
  // Under expert parallelism (moe_ep_size = EP, moe_tp_size = TP / EP) the
  // rank holds a contiguous block of routed experts; the fused router selects
  // over every expert and the kernel runs the block at its local offset.
  const ExpertPartition partition(spec.n_routed_experts,
      ParallelTopology(spec.tp_size, 1, spec.ep_size), spec.tp_rank);
  MoeRunnerConfig config;
  config.num_experts = partition.total;
  config.num_local_experts = partition.count;
  config.local_expert_offset = partition.first;
  config.hidden_size = spec.hidden_size;
  config.intermediate_size_per_partition = spec.moe_intermediate_size / partition.tp_size;
  config.top_k = spec.top_k;
  config.layer_id = spec.layer_id;
  config.routing_method_type = spec.routing_method_type;
  config.routed_scaling_factor = spec.routed_scaling_factor;
  config.inplace = false;
  MoeMethodConfig binding;
  binding.runner_backend = spec.moe_runner_backend;
  binding.kernels = &kernels;
  binding.device = device;
  binding.tp_rank = partition.tp_rank;
  binding.tp_size = partition.tp_size;
  const auto prefix = (spec.is_nextn ? std::string("model.decoder") :
                       "model.layers." + std::to_string(spec.layer_id)) + ".mlp.experts";
  if (spec.nvfp4) {
    // ModelOptNvFp4TrtllmMoEMethod through the checkpoint's mixed config,
    // over the model's loaded storage; the input scales take the maximum over
    // every expert, as with all experts local.
    if (!spec.quant_config) throw std::invalid_argument("GlmMoeDsa NVFP4 experts need the ModelOpt config");
    const auto local = partition.count;
    const auto f32 = at::TensorOptions().device(device).dtype(at::kFloat);
    binding.nvfp4 = Nvfp4MoeWeights{weights.w13_weight, weights.w2_weight, weights.w13_weight_scale_inv,
        weights.w2_weight_scale_inv, weights.w13_weight_scale_2, weights.w2_weight_scale_2,
        at::ones({local, 2}, f32), at::ones({local}, f32)};
    int sms = 0, major = 0;
    C10_CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device.index()));
    C10_CUDA_CHECK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device.index()));
    binding.num_sms = sms;
    binding.supports_bf16_atomic_add = major >= 9;
    auto experts = std::make_unique<FusedMoE>(config, spec.quant_config, prefix, std::move(binding),
                                              partition.mapping(device));
    experts->w13_input_scale.fill_(weights.w13_input_scale.max());
    experts->w2_input_scale.fill_(weights.w2_input_scale.max());
    experts->process_weights_after_loading();
    routing.apply_routed_scaling_factor_on_output = modelopt_nvfp4_router_scales_output(spec.moe_runner_backend);
    routing.output_format = experts->topk_output_format();
    return experts;
  }
  // Only used while the quant method is selected.
  const Fp8Config quant(true, "dynamic", {}, spec.weight_block_size, {});
  auto experts = std::make_unique<FusedMoE>(config, &quant, prefix, std::move(binding),
                                            partition.mapping(device));
  // The model loaded these in the method's layout ([up; gate] w13 rows for
  // TRT-LLM, fp32 block scales); replace the method's empty storage.
  const auto adopt = [](at::Tensor& slot, at::Tensor value, const char* name) {
    if (!slot.defined() || slot.sizes() != value.sizes() || slot.scalar_type() != value.scalar_type())
      throw std::invalid_argument(std::string("GlmMoeDsa expert tensor layout differs from the method's: ") + name);
    slot = std::move(value);
  };
  adopt(experts->w13_weight, std::move(weights.w13_weight), "w13_weight");
  adopt(experts->w13_weight_scale, std::move(weights.w13_weight_scale_inv), "w13_weight_scale");
  adopt(experts->w2_weight, std::move(weights.w2_weight), "w2_weight");
  adopt(experts->w2_weight_scale, std::move(weights.w2_weight_scale_inv), "w2_weight_scale");
  experts->process_weights_after_loading();
  // The kernel's fused router takes n_group/topk_group, renormalization,
  // the correction bias and routed_scaling_factor (applied on its output).
  routing.output_format = experts->topk_output_format();
  return experts;
}

}  // namespace qvac_grid
