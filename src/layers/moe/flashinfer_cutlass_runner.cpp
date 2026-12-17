#include "qvac_grid/layers/moe/checkpoint_weights.h"
#include "qvac_grid/layers/moe/flashinfer_cutlass_runner.h"

#include <c10/cuda/CUDAGuard.h>
#include <dlfcn.h>
#include <tvm/ffi/container/array.h>

#include <algorithm>
#include <stdexcept>
#include <utility>
#include <vector>

#include "qvac_grid/kernels/package_kernels.h"
#include "qvac_grid/kernels/tvm_ffi_bridge.h"

namespace qvac_grid {
namespace {
bool is_arch_support_pdl(int device) {
  int major = 0;
  C10_CUDA_CHECK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device));
  return major >= 9;
}

constexpr std::int64_t kGroup = 16;
// TensorRT-LLM ActivationType::Swiglu (cutlass_kernels/include/common.h).
constexpr std::int64_t kSwigluActivation = 3;

std::int64_t round_up(std::int64_t value, std::int64_t multiple) {
  return (value + multiple - 1) / multiple * multiple;
}

}  // namespace

// Pad rows to 128 and columns to 4, then interleave as
// [B, M/128, 4, 32, K/4, 4] -> permute(0, 1, 4, 3, 2, 5).
at::Tensor swizzle_nvfp4_block_scale(const at::Tensor& scale) {
  if (scale.dim() != 3 || scale.scalar_type() != at::kFloat8_e4m3fn) {
    throw std::invalid_argument("NVFP4 block scale must be FP8 [E, M, K/16]");
  }
  const std::int64_t experts = scale.size(0);
  const std::int64_t rows = scale.size(1);
  const std::int64_t columns = scale.size(2);
  const std::int64_t padded_rows = round_up(rows, 128);
  const std::int64_t padded_columns = round_up(columns, 4);
  at::Tensor padded = at::zeros(
      {experts, padded_rows, padded_columns}, scale.options().dtype(at::kByte));
  padded.narrow(1, 0, rows).narrow(2, 0, columns).copy_(scale.view(at::kByte));
  return padded
      .view({experts, padded_rows / 128, 4, 32, padded_columns / 4, 4})
      .permute({0, 1, 4, 3, 2, 5})
      .contiguous()
      .view({experts, padded_rows, padded_columns}).view(scale.scalar_type());
}

namespace {
void* load_symbol(void* module, const char* name) {
  dlerror();
  void* symbol = dlsym(module, name);
  if (const char* error = dlerror(); error != nullptr) {
    throw std::runtime_error(
        std::string("missing FlashInfer fused-MoE symbol ") + name + ": " +
        error);
  }
  return symbol;
}

}  // namespace

FlashinferCutlassRunner::FlashinferCutlassRunner(
    TorchCheckpoint& checkpoint,
    std::string layer_prefix,
    std::string fused_moe_module_path,
    const at::Device& device,
    std::int64_t first_expert,
    std::int64_t num_experts,
    const MoeRunnerConfig& config, ModelWeights* weights)
    : hidden_(config.hidden_size), intermediate_(config.intermediate_size_per_partition),
      topk_(config.top_k), device_(device),
      first_expert_(first_expert),
      num_experts_(num_experts),
      total_experts_(config.num_experts),
      pdl_supported_(device.is_cuda() && is_arch_support_pdl(device.index())) {
  if (!device_.is_cuda() || first_expert_ < 0 || num_experts_ <= 0 ||
      total_experts_ % num_experts_ != 0 ||
      first_expert_ % num_experts_ != 0 ||
      first_expert_ + num_experts_ > total_experts_) {
    throw std::invalid_argument("invalid NVFP4 local expert range");
  }
  ep_size_ = total_experts_ / num_experts_;
  ep_rank_ = first_expert_ / num_experts_;
  if (fused_moe_module_path.empty()) {
    throw std::invalid_argument(
        "NVFP4 experts require a compiled FlashInfer fused-MoE runtime recipe");
  }

  c10::cuda::CUDAGuard guard(device_);
  ModelWeights standalone;
  auto& registry = weights ? *weights : standalone;
  registry.expert_params_mapping = FusedMoE::make_expert_params_mapping(
      "gate_proj", "down_proj", "up_proj", config.num_experts);
  const auto allocate = [&](const std::string& suffix, bool down) {
    return allocate_expert_parameter(checkpoint, registry, layer_prefix, suffix,
        down, first_expert_, num_experts_, device_, true);
  };
  w13_packed_ = allocate("weight", false);
  w2_packed_ = allocate("weight", true);
  w13_block_scale_ = allocate("weight_scale", false);
  w2_block_scale_ = allocate("weight_scale", true);
  auto scale13 = allocate("weight_scale_2", false);
  auto scale2 = allocate("weight_scale_2", true);
  auto input13 = allocate("input_scale", false);
  auto input2 = allocate("input_scale", true);
  auto prepare = [this, scale13, scale2, input13, input2] {
  auto gate = w13_packed_.chunk(2, 1)[1];
  auto up = w13_packed_.chunk(2, 1)[0];
  auto down = w2_packed_;
  auto gate_scale = w13_block_scale_.chunk(2, 1)[1];
  auto up_scale = w13_block_scale_.chunk(2, 1)[0];
  auto down_scale = w2_block_scale_;
  if (gate.scalar_type() != at::kByte || down.scalar_type() != at::kByte ||
      gate_scale.scalar_type() != at::kFloat8_e4m3fn ||
      gate.sizes() != at::IntArrayRef({num_experts_, intermediate_, hidden_ / 2}) ||
      up.sizes() != gate.sizes() ||
      down.sizes() != at::IntArrayRef({num_experts_, hidden_, intermediate_ / 2}) ||
      gate_scale.sizes() !=
          at::IntArrayRef({num_experts_, intermediate_, hidden_ / kGroup}) ||
      up_scale.sizes() != gate_scale.sizes() ||
      down_scale.sizes() !=
          at::IntArrayRef({num_experts_, hidden_, intermediate_ / kGroup})) {
    throw std::runtime_error("invalid NVFP4 expert checkpoint layout");
  }
  // TensorRT-LLM's fused gated activation multiplies the first half of the
  // FC1 output by act(second half), i.e. its FC1 weights are stacked as
  // w3_w1 = [up; gate]. Verified numerically on GB10 against the dequantized
  // reference (5% vs 20% relative L2 for the opposite order).
  w13_int64_ = w13_packed_.view(at::kLong);
  w2_int64_ = w2_packed_.view(at::kLong);
  w13_block_scale_swizzled_ = swizzle_nvfp4_block_scale(w13_block_scale_);
  w2_block_scale_swizzled_ = swizzle_nvfp4_block_scale(w2_block_scale_);
  w13_block_scale_int32_ = w13_block_scale_swizzled_.view(at::kInt);
  w2_block_scale_int32_ = w2_block_scale_swizzled_.view(at::kInt);

  const auto scalars = [](at::Tensor tensor) {
    tensor = tensor.to(at::kCPU).to(at::kFloat).contiguous().flatten();
    return std::vector<float>(tensor.data_ptr<float>(), tensor.data_ptr<float>() + tensor.numel());
  };
  const auto gate_scale_2 = scalars(scale13.select(1, 1));
  const auto up_scale_2 = scalars(scale13.select(1, 0));
  const auto down_scale_2 = scalars(scale2);
  const auto gate_input = scalars(input13.select(1, 1));
  const auto up_input = scalars(input13.select(1, 0));
  const auto down_input = scalars(input2);
  for (std::int64_t index = 0; index < num_experts_; ++index) {
    // The single-alpha CUTLASS path shares one global scale between the gate
    // and up halves; ModelOpt exports satisfy this for block-quantized.
    if (gate_scale_2[index] != up_scale_2[index]) {
      throw std::runtime_error(
          "NVFP4 gate/up weight_scale_2 differ for expert " +
          std::to_string(first_expert_ + index) +
          "; the packaged single-alpha fused MoE cannot represent them");
    }
  }
  // Reduce the per-expert activation scales with max().
  w13_input_scale_ = std::max(
      *std::max_element(gate_input.begin(), gate_input.end()),
      *std::max_element(up_input.begin(), up_input.end()));
  w2_input_scale_ = *std::max_element(down_input.begin(), down_input.end());
  const auto float_options = at::TensorOptions().dtype(at::kFloat);
  w13_weight_scale_2_ = at::tensor(gate_scale_2, float_options).to(device_);
  w2_weight_scale_2_ = at::tensor(down_scale_2, float_options).to(device_);
  w13_alpha_ = (w13_weight_scale_2_ * w13_input_scale_).contiguous();
  w2_alpha_ = (w2_weight_scale_2_ * w2_input_scale_).contiguous();
  w13_input_scale_quant_ =
      at::full({}, 1.0 / w13_input_scale_, float_options).to(device_);
  w2_input_scale_quant_ =
      at::full({}, 1.0 / w2_input_scale_, float_options).to(device_);

  // Order fixed by the binding for NVFP4: fc1 act global, fc1 block scales,
  // fc1 alphas, fc2 act global, fc2 block scales, fc2 alphas.
  quant_scales_ = tvm::ffi::Array<tvm::ffi::Tensor>{
      tvm_bridge::owning_tensor(w13_input_scale_quant_),
      tvm_bridge::owning_tensor(w13_block_scale_int32_),
      tvm_bridge::owning_tensor(w13_alpha_),
      tvm_bridge::owning_tensor(w2_input_scale_quant_),
      tvm_bridge::owning_tensor(w2_block_scale_int32_),
      tvm_bridge::owning_tensor(w2_alpha_)};
  };

  // Loading the first tensor onto CUDA above created LibTorch's context; the
  // AOT module is a plain shared object exporting TVM-FFI safe calls.
  module_handle_ = dlopen(fused_moe_module_path.c_str(), RTLD_NOW | RTLD_LOCAL);
  if (module_handle_ == nullptr) {
    throw std::runtime_error(
        std::string("failed to load FlashInfer fused-MoE module '") +
        fused_moe_module_path + "': " + dlerror());
  }
  try {
    auto* init = reinterpret_cast<TVMFFISafeCallType>(
        load_symbol(module_handle_, "__tvm_ffi_init"));
    const DLDataType activation{kDLBfloat, 16, 1};
    const DLDataType weight{kDLInt, 64, 1};
    const DLDataType output{kDLBfloat, 16, 1};
    runner_.emplace(tvm::ffi::Function::InvokeExternC(
                        nullptr, init, activation, weight, output,
                        /*use_deepseek_fp8_block_scale=*/false,
                        /*use_w4_group_scaling=*/false,
                        /*use_mxfp8_act_scaling=*/false,
                        /*use_packed_weights=*/false,
                        /*use_fused_finalize=*/true)
                        .cast<tvm::ffi::Module>());
    auto run_moe = (*runner_)->GetFunction("run_moe");
    auto workspace_size = (*runner_)->GetFunction("get_workspace_size");
    if (!run_moe.has_value() || !workspace_size.has_value()) {
      throw std::runtime_error(
          "FlashInfer fused-MoE runner lacks run_moe/get_workspace_size");
    }
    run_moe_ = run_moe.value();
    workspace_size_ = workspace_size.value();
  } catch (...) {
    dlclose(module_handle_);
    module_handle_ = nullptr;
    throw;
  }
  if (weights) registry.after_loading.push_back(std::move(prepare));
  else {
    load_expert_checkpoint(registry, checkpoint, layer_prefix);
    prepare();
  }
  ensure_workspace(64);
}

FlashinferCutlassRunner::~FlashinferCutlassRunner() {
  quant_scales_ = tvm::ffi::Array<tvm::ffi::Tensor>();
  run_moe_ = tvm::ffi::Function();
  workspace_size_ = tvm::ffi::Function();
  runner_.reset();
  if (module_handle_ != nullptr) dlclose(module_handle_);
}

void FlashinferCutlassRunner::ensure_workspace(std::int64_t rows) {
  if (rows <= workspace_rows_) return;
  const std::int64_t padded_rows = std::max<std::int64_t>(rows, 64);
  const std::int64_t bytes =
      workspace_size_(padded_rows, hidden_, intermediate_, total_experts_,
                      topk_, std::int64_t{1}, std::int64_t{0}, ep_size_,
                      ep_rank_, false, kSwigluActivation)
          .cast<std::int64_t>();
  workspace_ = at::empty(
      {bytes}, at::TensorOptions().device(device_).dtype(at::kByte));
  workspace_rows_ = padded_rows;
}

at::Tensor FlashinferCutlassRunner::forward(
    const at::Tensor& hidden_states,
    const at::Tensor& topk_weights,
    const at::Tensor& /*local_topk_ids*/,
    const at::Tensor& global_topk_ids) {
  if (hidden_states.dim() != 2 || hidden_states.size(1) != hidden_ ||
      hidden_states.device() != device_ ||
      hidden_states.scalar_type() != at::kBFloat16 ||
      topk_weights.sizes() != global_topk_ids.sizes() ||
      topk_weights.size(0) != hidden_states.size(0) ||
      global_topk_ids.dim() != 2) {
    throw std::invalid_argument("invalid NVFP4 MoE inputs");
  }
  c10::cuda::CUDAGuard guard(device_);
  const std::int64_t rows = hidden_states.size(0);
  ensure_workspace(rows);
  const at::Tensor input = hidden_states.contiguous();
  const at::Tensor ids = global_topk_ids.to(at::kInt).contiguous();
  const at::Tensor weights = topk_weights.to(at::kFloat).contiguous();
  at::Tensor output = at::empty({rows, hidden_}, input.options());

  tvm_bridge::DlView output_view(output);
  tvm_bridge::DlView input_view(input);
  tvm_bridge::DlView ids_view(ids);
  tvm_bridge::DlView weights_view(weights);
  tvm_bridge::DlView fc1_view(w13_int64_);
  tvm_bridge::DlView fc2_view(w2_int64_);
  tvm_bridge::DlView workspace_view(workspace_);
  tvm_bridge::StreamScope stream_scope(device_);
  run_moe_(
      output_view.view(), input_view.view(), ids_view.view(),
      weights_view.view(), fc1_view.view(), nullptr, fc2_view.view(), nullptr,
      quant_scales_, nullptr, nullptr, nullptr, nullptr,
      /*swizzled_input_sf=*/true, std::int64_t{1}, std::int64_t{0}, ep_size_,
      ep_rank_, std::int64_t{1}, std::int64_t{0}, /*enable_alltoall=*/false,
      /*min_latency_mode=*/false, nullptr, /*enable_pdl=*/pdl_supported_,
      kSwigluActivation, workspace_view.view());
  return output;
}

at::Tensor FlashinferCutlassRunner::dequantize_expert(
    const at::Tensor& packed,
    const at::Tensor& block_scale,
    double global_scale) const {
  // E2M1 magnitudes indexed by the three low code bits; bit 3 is the sign.
  static const float kMagnitudes[8] = {0.0F, 0.5F, 1.0F, 1.5F,
                                       2.0F, 3.0F, 4.0F, 6.0F};
  const at::Tensor table =
      at::tensor(std::vector<float>(kMagnitudes, kMagnitudes + 8),
                 at::TensorOptions().dtype(at::kFloat))
          .to(packed.device());
  const at::Tensor bytes = packed.to(at::kInt);
  const at::Tensor low = at::bitwise_and(bytes, 0xF);
  const at::Tensor high = at::bitwise_right_shift(bytes, 4);
  auto decode = [&](const at::Tensor& code) {
    const at::Tensor magnitude =
        table.index_select(0, at::bitwise_and(code, 0x7).flatten())
            .view(code.sizes());
    const at::Tensor sign = at::where(
        at::bitwise_and(code, 0x8).ne(0),
        at::full_like(magnitude, -1.0F), at::full_like(magnitude, 1.0F));
    return magnitude * sign;
  };
  // Element 2i lives in the low nibble and 2i+1 in the high nibble.
  at::Tensor values =
      at::stack({decode(low), decode(high)}, -1).flatten(1);
  const at::Tensor scales = block_scale.to(at::kFloat)
                                .repeat_interleave(kGroup, 1)
                                .narrow(1, 0, values.size(1));
  return values * scales * global_scale;
}

namespace {

// Models the kernel's NVFP4 activation quantization: per 16-element block,
// sf = fp8(amax / 6 * global), x -> e2m1(x * global / sf), dequant = x_q * sf /
// global, where global = 1 / input_scale.
at::Tensor fake_quantize_nvfp4(const at::Tensor& values, double global_scale) {
  const std::int64_t rows = values.size(0);
  const std::int64_t columns = values.size(1);
  const at::Tensor blocks = values.to(at::kFloat).view({rows, columns / kGroup, kGroup});
  const at::Tensor amax = std::get<0>(blocks.abs().max(-1, true));
  const at::Tensor scale =
      (amax / 6.0 * global_scale).to(at::kFloat8_e4m3fn).to(at::kFloat);
  const at::Tensor safe_scale = at::where(scale == 0, at::ones_like(scale), scale);
  const at::Tensor scaled = blocks * (global_scale / safe_scale);
  static const float kGrid[8] = {0.0F, 0.5F, 1.0F, 1.5F, 2.0F, 3.0F, 4.0F, 6.0F};
  const at::Tensor grid =
      at::tensor(std::vector<float>(kGrid, kGrid + 8),
                 at::TensorOptions().dtype(at::kFloat))
          .to(values.device());
  const at::Tensor magnitude = scaled.abs().clamp_max(6.0);
  const at::Tensor nearest =
      (magnitude.unsqueeze(-1) - grid).abs().argmin(-1);
  const at::Tensor quantized =
      grid.index_select(0, nearest.flatten()).view(magnitude.sizes()) *
      at::sign(scaled);
  return (quantized * (safe_scale / global_scale)).view({rows, columns});
}

}  // namespace

at::Tensor FlashinferCutlassRunner::reference(
    const at::Tensor& hidden_states,
    const at::Tensor& topk_weights,
    const at::Tensor& /*local_topk_ids*/,
    const at::Tensor& global_topk_ids) const {
  at::Tensor output = at::zeros(
      hidden_states.sizes(), hidden_states.options().dtype(at::kFloat));
  const at::Tensor ids_cpu = global_topk_ids.to(at::kCPU).to(at::kLong);
  const at::Tensor weights_cpu = topk_weights.to(at::kCPU).to(at::kFloat);
  const at::Tensor gate_scale_2 = w13_weight_scale_2_.to(at::kCPU);
  const at::Tensor down_scale_2 = w2_weight_scale_2_.to(at::kCPU);
  for (std::int64_t row = 0; row < hidden_states.size(0); ++row) {
    for (std::int64_t choice = 0; choice < global_topk_ids.size(1); ++choice) {
      const std::int64_t expert = ids_cpu.index({row, choice}).item<std::int64_t>();
      if (expert < first_expert_ || expert >= first_expert_ + num_experts_) {
        continue;
      }
      const std::int64_t local = expert - first_expert_;
      const at::Tensor w13 = dequantize_expert(
          w13_packed_.select(0, local), w13_block_scale_.select(0, local),
          gate_scale_2[local].item<float>());
      const at::Tensor w2 = dequantize_expert(
          w2_packed_.select(0, local), w2_block_scale_.select(0, local),
          down_scale_2[local].item<float>());
      const at::Tensor input = fake_quantize_nvfp4(
          hidden_states.select(0, row).unsqueeze(0), 1.0 / w13_input_scale_);
      const at::Tensor first =
          at::matmul(input, w13.transpose(0, 1)).squeeze(0);
      // w13 rows are [up; gate]; the diagnostic swap evaluates the other
      // convention.
      const at::Tensor up_half = first.narrow(
          0, reference_swap_gate_up_ ? intermediate_ : 0, intermediate_);
      const at::Tensor gate_half = first.narrow(
          0, reference_swap_gate_up_ ? 0 : intermediate_, intermediate_);
      const at::Tensor activated = at::silu(gate_half) * up_half;
      const at::Tensor intermediate = fake_quantize_nvfp4(
          activated.unsqueeze(0), 1.0 / w2_input_scale_);
      const at::Tensor value =
          at::matmul(intermediate, w2.transpose(0, 1)).squeeze(0);
      output.select(0, row).add_(
          value * weights_cpu.index({row, choice}).item<float>());
    }
  }
  return output.to(hidden_states.scalar_type());
}

}  // namespace qvac_grid

namespace qvac_grid {
void FlashinferCutlassRunner::bind_weights(FusedMoE& layer) const {
  layer.w13_weight = w13_packed_;
  layer.w2_weight = w2_packed_;
  layer.w13_weight_scale = w13_block_scale_;
  layer.w2_weight_scale = w2_block_scale_;
}
} // namespace qvac_grid
