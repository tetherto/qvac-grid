#include "qvac_grid/layers/linear/dense_gated_mlp.h"

#include "qvac_grid/layers/quantization/modelopt_quant.h"

#include "qvac_grid/kernels/tvm_ffi_call.h"

#include <stdexcept>

namespace qvac_grid {

namespace {

const ModelOptFp4LinearMethod* nvfp4_method(const LinearBase& layer) {
  if (dynamic_cast<const ModelOptFp4MarlinLinearMethod*>(&layer.quant_method())) return nullptr;
  return dynamic_cast<const ModelOptFp4LinearMethod*>(&layer.quant_method());
}

LinearOptions mlp_options(const QuantizationConfig* quant_config, std::string prefix,
                          const PackageKernels& kernels, const AutotuneTable& tuning,
                          const at::Device& device, std::int64_t tp_rank, std::int64_t tp_size) {
  return LinearOptions{.bias = false,
                       .params_dtype = at::kBFloat16,
                       .quant_config = quant_config,
                       .prefix = std::move(prefix),
                       .device = device,
                       .tp_group = {tp_rank, tp_size},
                       .kernels = &kernels,
                       .tuning = &tuning};
}

}  // namespace

DenseGatedMlp::DenseGatedMlp(ModelWeights& weights,
                             const QuantizationConfig* quant_config,
                             const std::string& prefix, std::int64_t hidden_size,
                             std::int64_t intermediate_size, bool fuse_silu_fp4,
                             const PackageKernels& kernels, const AutotuneTable& tuning,
                             const at::Device& device, std::int64_t tp_rank, std::int64_t tp_size,
                             std::optional<double> swiglu_limit)
    : kernels_(kernels),
      gate_up_(hidden_size, {intermediate_size, intermediate_size},
               mlp_options(quant_config, prefix + ".gate_up_proj", kernels, tuning, device,
                           tp_rank, tp_size)),
      down_(intermediate_size, hidden_size,
            mlp_options(quant_config, prefix + ".down_proj", kernels, tuning, device, tp_rank,
                        tp_size),
            /*input_is_parallel=*/true, /*reduce_results=*/false) {
  weights.add(gate_up_, prefix + ".gate_up_proj");
  weights.add(down_, prefix + ".down_proj");
  swiglu_limit_ = swiglu_limit;
  fused_ = !swiglu_limit_ && fuse_silu_fp4 && nvfp4_method(gate_up_) && nvfp4_method(down_);
}

at::Tensor DenseGatedMlp::down(const at::Tensor& gate_up) const {
  if (fused_) {
    const auto& down = nvfp4_method(down_)->linear();
    return down.forward(silu_and_mul_nvfp4_quantize(kernels_, gate_up, down.input_scale_inv()));
  }
  // sglang JIT act_and_mul (activation_bf16_t_true).
  at::Tensor activated = at::empty({gate_up.size(0), gate_up.size(1) / 2}, gate_up.options());
  if (swiglu_limit_) {
    tvm_ffi_call(kernels_.tvm_function("sgl_kernel_jit_dpsk_v4_silu_and_mul_clamp_bf16_t_true", "run"),
                 gate_up.device(), gate_up, activated, *swiglu_limit_);
  } else {
    tvm_ffi_call(kernels_.tvm_function("activation_bf16_t_true", "run_activation"),
                 gate_up.device(), gate_up, activated, std::string("silu"));
  }
  // fp4_quantize after a programmatic activation launch needs a full
  // completion edge: an external event retains a completion node in a captured
  // graph, so the producer finishes before its buffer is consumed. It costs a
  // device-side completion bubble per layer. The CuTe DSL quantizer waits on its
  // dependency before its first read, and BF16/FP8 linears do not need the edge.
  const auto* fp4 = nvfp4_method(down_);
  if (fp4 && !fp4->linear().quantizer_waits_for_input()) {
    const auto stream = c10::cuda::getCurrentCUDAStream(gate_up.device().index());
    if (!activation_ready_.isCreated()) activation_ready_.record(stream);
    cudaStreamCaptureStatus capture;
    C10_CUDA_CHECK(cudaStreamIsCapturing(stream.stream(), &capture));
    C10_CUDA_CHECK(cudaEventRecordWithFlags(activation_ready_.event(), stream.stream(),
        capture == cudaStreamCaptureStatusActive ? cudaEventRecordExternal : 0));
  }
  return down_.forward(activated);
}

at::Tensor DenseGatedMlp::forward(const at::Tensor& x) const {
  return down(gate_up_.forward(x));
}

}  // namespace qvac_grid
