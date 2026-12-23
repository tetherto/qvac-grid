#include "qvac_grid/layers/moe/quant_methods.h"

#include <stdexcept>
#include "qvac_grid/kernels/package_kernels.h"
namespace qvac_grid {
namespace {
void validate(const MoeRunnerConfig& c) {
  if (c.activation != "silu" || !c.is_gated || c.apply_router_weight_on_input ||
      c.silu_mul_keep_fp32 || c.num_fused_shared_experts || c.routed_scaling_factor)
    throw std::invalid_argument("MoE kernel adapter requires unscaled gated SiLU with output router weighting");
}
}

void Fp8MoEMethod::create_weights(FusedMoE& layer) {
  if (!source_) {
    const auto& b = layer.method_config();
    const auto runner = resolve_moe_runner_backend("fp8", false, b.runner_backend, b.capability);
    if (runner != "triton")
      throw std::invalid_argument("Fp8MoEMethod: missing runner/package for --moe-runner-backend " + runner);
    if (b.source) source_.emplace(*b.source);
  }
  if (!source_) throw std::invalid_argument("Fp8MoEMethod: checkpoint weight source is missing");
  validate(layer.config());
  core_ = std::make_unique<TritonRunnerCore>(source_->checkpoint, source_->prefix,
      source_->module_path, source_->device, source_->first_expert,
      layer.config().num_local_experts, layer.config(), source_->kernels,
      true, source_->verify_width, source_->weights);
  core_->bind_weights(layer);
}
void Fp8MoEMethod::create_moe_runner(FusedMoE&, const MoeRunnerConfig& config) {
  MoeRunnerFunctions functions;
  functions.pre_permute = [](const StandardDispatchOutput& input, const MoeQuantInfo&,
                              const MoeRunnerConfig&) {
    auto result = std::make_unique<TritonRunnerInput>();
    result->input = input;
    return result;
  };
  functions.post_permute = [](const RunnerOutput& output, const MoeQuantInfo&,
                               const MoeRunnerConfig&) {
    return StandardCombineInput{dynamic_cast<const TritonRunnerOutput&>(output).output};
  };
  runner_ = std::make_unique<MoeRunner>("triton", config, std::move(functions), std::move(core_));
}
StandardCombineInput Fp8MoEMethod::apply(FusedMoE&, const StandardDispatchOutput& input) {
  return runner_->run(input, quant_);
}
void ModelOptNvFp4FusedMoEMethod::create_weights(FusedMoE& layer) {
  if (deferred_) {
    const auto& b = layer.method_config();
    const auto runner = resolve_moe_runner_backend("modelopt_fp4", false, b.runner_backend, b.capability);
    if (runner == "marlin") {
      marlin_weights_ = b.nvfp4; marlin_kernels_ = b.marlin;
      activation_dtype_ = b.activation_dtype; num_sms_ = b.num_sms;
      bf16_atomic_add_ = b.supports_bf16_atomic_add;
      if (!marlin_weights_.w13.defined() && b.source) {
        bind_marlin_source(layer, b);
      } else if (!marlin_weights_.w13.defined()) {
        const auto& c = layer.config();
        const auto e = c.num_local_experts, h = c.hidden_size,
            i = c.intermediate_size_per_partition;
        const auto options = at::TensorOptions().device(b.device);
        // The Marlin runner skips unused swizzled block scales.
        marlin_weights_.w13 = at::empty({e,2*i,h/2},options.dtype(at::kByte));
        marlin_weights_.w2 = at::empty({e,h,i/2},options.dtype(at::kByte));
        marlin_weights_.s13 = at::empty({e,2*i,h/16},options.dtype(at::kFloat8_e4m3fn));
        marlin_weights_.s2 = at::empty({e,h,i/16},options.dtype(at::kFloat8_e4m3fn));
        marlin_weights_.g13 = at::empty({e,2},options.dtype(at::kFloat));
        marlin_weights_.g2 = at::empty({e},options.dtype(at::kFloat));
        marlin_weights_.input13 = at::ones({e,2},options.dtype(at::kFloat));
        marlin_weights_.input2 = at::ones({e},options.dtype(at::kFloat));
      }
    } else if (runner == "flashinfer_cutlass" && b.source) {
      if (b.source) source_.emplace(*b.source);
      // Prefer the source's package: a shared kernel (KernelManifest::kernel_path)
      // is not in the package directory, so module_path's directory is not it.
      if (source_->kernels) {
        source_->module_path = compile_flashinfer_module(
            *source_->kernels->package(), source_->device.index(), "fused_moe_nvfp4").path;
      } else {
        const auto directory = std::filesystem::path(source_->module_path).parent_path();
        AotKernelPackage package(KernelManifest::from_file(directory / "manifest.json"), directory);
        source_->module_path = compile_flashinfer_module(package, source_->device.index(), "fused_moe_nvfp4").path;
      }
    } else throw std::invalid_argument("NVFP4 MoE: missing weight source/package for " + runner);
    deferred_ = false;
  }
  if (!source_) { create_marlin_weights(layer); return; }
  validate(layer.config());
  kernel_ = std::make_unique<FlashinferCutlassRunner>(source_->checkpoint, source_->prefix,
      source_->module_path, source_->device, source_->first_expert,
      layer.config().num_local_experts, layer.config(), source_->weights);
  kernel_->bind_weights(layer);
}
void ModelOptNvFp4FusedMoEMethod::create_moe_runner(FusedMoE&, const MoeRunnerConfig& config) {
  if (!source_) { create_marlin_runner(config); return; }
  MoeRunnerFunctions functions;
  functions.fused = [this](const StandardDispatchOutput& input, const MoeQuantInfo&,
                            const MoeRunnerConfig&) {
    const auto& topk = std::get<StandardTopKOutput>(input.topk_output);
    return StandardCombineInput{kernel_->forward(input.hidden_states, topk.topk_weights,
        topk.topk_ids, input.global_topk_ids)};
  };
  runner_ = std::make_unique<MoeRunner>("flashinfer_cutlass", config, std::move(functions));
}
StandardCombineInput ModelOptNvFp4FusedMoEMethod::apply(
    FusedMoE& layer, const StandardDispatchOutput& input) {
  if (!source_) return apply_marlin(layer, input);
  return runner_->run(input, quant_);
}
} // namespace qvac_grid
