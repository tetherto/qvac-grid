#include "qvac_grid/kernels/batch_invariant_ops.h"
#include "qvac_grid/models/qwen4_exp/qwen_hyperconnection.h"

#include "qvac_grid/model_executor/debug_tensor_dump.h"
#include "qvac_grid/models/qwen4_exp/qwen_package_kernels.h"
#include "qvac_grid/model_executor/runtime_options.h"
#include "qvac_grid/kernels/triton_specialization.h"
#include "qvac_grid/kernels/tvm_ffi_call.h"

#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime_api.h>
#include <dlpack/dlpack.h>
#include <dlfcn.h>
#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/extra/c_env_api.h>
#include <tvm/ffi/function.h>

#include <cstdlib>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace qvac_grid {
namespace {

struct DlView {
  std::vector<std::int64_t> shape;
  std::vector<std::int64_t> strides;
  DLTensor tensor{};

  explicit DlView(const at::Tensor& value) {
    shape.assign(value.sizes().begin(), value.sizes().end());
    strides.assign(value.strides().begin(), value.strides().end());
    tensor.data = value.data_ptr();
    tensor.device = {
        value.is_cuda() ? kDLCUDA : kDLCPU,
        static_cast<std::int32_t>(value.is_cuda() ? value.get_device() : 0)};
    tensor.ndim = static_cast<std::int32_t>(value.dim());
    switch (value.scalar_type()) {
      case at::kBFloat16:
        tensor.dtype = {kDLBfloat, 16, 1};
        break;
      case at::kFloat:
        tensor.dtype = {kDLFloat, 32, 1};
        break;
      default:
        throw std::invalid_argument(
            "unsupported hyperconnection TVM-FFI tensor dtype");
    }
    tensor.shape = shape.data();
    tensor.strides = strides.data();
    tensor.byte_offset = 0;
  }

  [[nodiscard]] tvm::ffi::TensorView view() const {
    return tvm::ffi::TensorView(&tensor);
  }
};

class TvmStreamScope final {
 public:
  explicit TvmStreamScope(int device) : device_(device) {
    if (cudaGetDevice(&previous_device_) != cudaSuccess ||
        cudaSetDevice(device_) != cudaSuccess) {
      throw std::runtime_error(
          "could not select CUDA device for hyperconnection AOT call");
    }
    const auto stream = c10::cuda::getCurrentCUDAStream(device_);
    if (TVMFFIEnvSetStream(
            kDLCUDA, device_, stream.stream(), &previous_stream_) != 0) {
      cudaSetDevice(previous_device_);
      throw std::runtime_error(
          "TVMFFIEnvSetStream failed for hyperconnection AOT call");
    }
  }

  ~TvmStreamScope() {
    TVMFFIEnvSetStream(kDLCUDA, device_, previous_stream_, nullptr);
    cudaSetDevice(previous_device_);
  }

 private:
  std::int32_t device_;
  int previous_device_{};
  TVMFFIStreamHandle previous_stream_{nullptr};
};

void* load_symbol(void* module, const char* name) {
  dlerror();
  void* symbol = dlsym(module, name);
  if (const char* error = dlerror(); error != nullptr) {
    throw std::runtime_error(
        std::string("missing hyperconnection AOT symbol ") + name + ": " +
        error);
  }
  return symbol;
}

struct HyperconnectionAot {
  void* module{nullptr};
  void* grouped_gemma_rmsnorm{nullptr};
  void* hc_combine{nullptr};
  void* hc_combine_split{nullptr};

  HyperconnectionAot() {
    const char* path = std::getenv("QVAC_GRID_HYPERCONNECTION_OPS");
#ifdef QVAC_GRID_DEFAULT_HYPERCONNECTION_OPS
    if (path == nullptr || *path == '\0') path = QVAC_GRID_DEFAULT_HYPERCONNECTION_OPS;
#endif
    if (path == nullptr || *path == '\0') return;
    module = dlopen(path, RTLD_NOW | RTLD_LOCAL);
    if (module == nullptr) {
      throw std::runtime_error(
          std::string("failed to load hyperconnection AOT module '") + path +
          "': " + dlerror());
    }
    grouped_gemma_rmsnorm =
        load_symbol(module, "__tvm_ffi_grouped_gemma_rmsnorm");
    hc_combine = load_symbol(module, "__tvm_ffi_hc_combine");
    hc_combine_split = load_symbol(module, "__tvm_ffi_hc_combine_split");
  }

  ~HyperconnectionAot() {
    // The process-wide TVM-FFI registry may retain code addresses during static
    // destruction, so deliberately keep the build-time module mapped.
  }
};

HyperconnectionAot& hyperconnection_aot() {
  static HyperconnectionAot value;
  return value;
}

}  // namespace

QwenHyperConnection::QwenHyperConnection(
    TorchCheckpoint &checkpoint, std::string prefix, const at::Device &device,
    bool use_combine, std::int64_t branches, std::int64_t hidden_size,
    std::int64_t low_rank, double eps, bool fused_mix, ModelWeights *weights)
    : norm_weight_(qwen_weight_parameter(checkpoint, prefix + "hc_norm.weight",
                                         device, weights)),
      mix_down_weight_(qwen_weight_parameter(
          checkpoint, prefix + "input_mix_weight_down.weight", device,
          weights)),
      mix_up_weight_(qwen_weight_parameter(
          checkpoint, prefix + "input_mix_weight_up.weight", device, weights)),
      block_inject_weight_(
          use_combine ? qwen_weight_parameter(
                            checkpoint, prefix + "block_inject_weight.weight",
                            device, weights)
                      : at::Tensor()),
      branches_(branches), hidden_size_(hidden_size), low_rank_(low_rank),
      eps_(eps) {
  dump_name_ = prefix + "hc_norm";
  if (const auto at = dump_name_.find("language_model."); at != std::string::npos)
    dump_name_.erase(at, std::string("language_model.").size());
  if (norm_weight_.sizes() != at::IntArrayRef({branches_ * hidden_size_}) ||
      mix_down_weight_.sizes() !=
          at::IntArrayRef({low_rank_, branches_ * hidden_size_}) ||
      mix_up_weight_.sizes() !=
          at::IntArrayRef({branches_ * hidden_size_, low_rank_}) ||
      (block_inject_weight_.defined() &&
       block_inject_weight_.sizes() !=
           at::IntArrayRef({branches_, branches_ * hidden_size_}))) {
    throw std::runtime_error("invalid Qwen hyperconnection weight layout");
  }
  if (fused_mix || deterministic_inference())
    kernels_ = &qwen_package_kernels(norm_weight_.device().index());
  if (fused_mix) {
    hc_mix_ = true;
    hc_mix_counters_ = at::zeros(
        {3}, norm_weight_.options().dtype(at::kInt));
    CUdevice device_handle = 0;
    if (cuDeviceGet(&device_handle, norm_weight_.device().index()) != CUDA_SUCCESS ||
        cuDeviceGetAttribute(
            &multiprocessor_count_,
            CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT,
            device_handle) != CUDA_SUCCESS) {
      throw std::runtime_error("could not query the multiprocessor count");
    }
  }
  combine_partials_ = at::empty(
      {32, 8, branches_}, norm_weight_.options().dtype(at::kFloat));
  if (use_combine && norm_weight_.scalar_type() == at::kBFloat16) {
    // The fused combine+norm is package data: it exists only where the
    // serving package ships a module for this dtype and shape.
    const PackageKernels* package = kernels_;
    if (package == nullptr) {
      const char* manifest = std::getenv("QVAC_GRID_KERNEL_MANIFEST");
      if (manifest != nullptr && *manifest != '\0')
        package = &qwen_package_kernels(norm_weight_.device().index());
    }
    const std::string operation = "hc_combine_norm_bf16_t_" +
                                  std::to_string(branches_) + "_" +
                                  std::to_string(hidden_size_);
    if (package != nullptr && package->has_module(operation)) {
      combine_norm_ = package->tvm_function(operation, "hc_combine_norm");
      if (fused_hc_combine_gate())
        combine_norm_gate_ = package->tvm_function(operation, "hc_combine_norm_gate");
    }
  }
  if (use_combine && fused_hc_combine_gate() && combine_norm_gate_ == nullptr)
    throw std::invalid_argument(
        "--enable-fused-hc-combine-gate needs BF16 hyperconnection weights and the kernel "
        "package's hc_combine_norm module for their shape");
  // The compiled mix's layout (four streams of 2,560 features, rank 320) in
  // BF16, contiguous; the kernel compiles at run time like the mix's others.
  fused_up_mix_ = hc_mix_ && fused_hc_up_mix() && branches_ == 4 && hidden_size_ == 2560 &&
                  low_rank_ % 32 == 0 && mix_up_weight_.scalar_type() == at::kBFloat16 &&
                  mix_up_weight_.is_contiguous();
  if (hc_mix_ && fused_hc_up_mix() && !fused_up_mix_)
    throw std::invalid_argument(
        "--enable-fused-hc-up-mix needs four BF16 hyperconnection streams of 2,560 features "
        "and a rank divisible by 32");
}

void QwenHyperConnection::set_next_mix(const QwenHyperConnection* next) {
  if (next != nullptr &&
      (next->branches_ != branches_ || next->hidden_size_ != hidden_size_ ||
       next->norm_weight_.device() != norm_weight_.device())) {
    throw std::invalid_argument(
        "the next Qwen hyperconnection mix has another shape or device");
  }
  next_mix_ = next;
}

at::Tensor qwen_grouped_gemma_rmsnorm(const at::Tensor& input,
                                      const at::Tensor& weight,
                                      std::int64_t group_size, double eps,
                                      const PackageKernels* kernels) {
  HyperconnectionAot& aot = hyperconnection_aot();
  // The packaged module is GroupedGemmaRMSNormKernel<2560, ...>.
  if (aot.grouped_gemma_rmsnorm != nullptr && input.is_cuda() &&
      input.is_contiguous() && input.scalar_type() == at::kBFloat16 &&
      weight.is_contiguous() && group_size == 2560) {
    const at::Tensor rows = input.view({-1, weight.size(0)});
    at::Tensor output = at::empty_like(rows);
    DlView input_view(rows);
    DlView weight_view(weight);
    DlView output_view(output);
    TvmStreamScope stream(input.get_device());
    tvm::ffi::Function::InvokeExternC(
        nullptr,
        reinterpret_cast<TVMFFISafeCallType>(aot.grouped_gemma_rmsnorm),
        input_view.view(),
        weight_view.view(),
        output_view.view(),
        static_cast<float>(eps));
    return output.view_as(input);
  }
  const at::Tensor grouped = input.reshape({-1, weight.size(0) / group_size, group_size});
  const at::Tensor as_float = grouped.to(at::kFloat);
  const at::Tensor variance = batch_invariant::mean(as_float.square(), {-1}, true, kernels);
  const at::Tensor scale =
      1.0 + weight.view({weight.size(0) / group_size, group_size}).to(at::kFloat);
  return (as_float * at::rsqrt(variance + eps) * scale)
      .to(input.scalar_type())
      .view_as(input);
}

at::Tensor QwenHyperConnection::grouped_gemma_rmsnorm(
    const at::Tensor& input) const {
  return qwen_grouped_gemma_rmsnorm(input, norm_weight_, hidden_size_, eps_, kernels_);
}

QwenHyperMixOutput QwenHyperConnection::mix(const at::Tensor& input) const {
  if (input.dim() != 2 || input.size(1) != branches_ * hidden_size_ ||
      input.device() != norm_weight_.device()) {
    throw std::runtime_error("invalid Qwen hyperconnection input");
  }
  if (input.size(0) == 0) {
    return {
        at::empty({0, hidden_size_}, input.options()),
        {input, input},
    };
  }

  // The previous combine() may have computed this norm in its own launch
  // (set_next_mix); it is valid for exactly the tensor that combine returned.
  at::Tensor offered;
  at::Tensor offered_gate;
  if (offered_norm_.input.defined()) {
    OfferedNorm taken = std::exchange(offered_norm_, {});
    if (taken.input.is_same(input)) {
      offered = std::move(taken.normalized);
      offered_gate = std::move(taken.gate);
    }
  }
  const at::Tensor normalized =
      offered.defined() ? offered : grouped_gemma_rmsnorm(input);
  debug_tensor_dump(dump_name_, normalized);
  // The persistent kernel accumulates with device atomics, so
  // --enable-deterministic-inference skips it and every row count takes the
  // compiled-mix path below.
  if (hc_mix_ && input.size(0) <= 16 && !deterministic_inference()) {
    // _hc_mix_persistent_kernel: ROWS (rows_pad) 16, one persistent CTA per
    // SM, BLOCK_N 32, BLOCK_K 256, BLOCK_J 32, BLOCK_R 64, num_warps 8.
    constexpr std::int64_t kRowsPad = 16;
    at::Tensor temporary = at::empty(
        {kRowsPad, low_rank_}, normalized.options().dtype(at::kFloat));
    at::Tensor mixed = at::empty(
        {input.size(0), hidden_size_}, normalized.options());
    TritonLaunchArgs args;
    args.pointer(normalized).pointer(mix_down_weight_).pointer(mix_up_weight_)
        .pointer(temporary).pointer(mixed).pointer(hc_mix_counters_)
        .integer(normalized.size(1)).integer(mix_down_weight_.size(0))
        .integer(hidden_size_).integer(input.size(0))
        .integer(multiprocessor_count_)
        .float32(static_cast<float>(1.0 / static_cast<double>(branches_)))
        .constexpr_int(kRowsPad).constexpr_int(branches_).constexpr_int(32)
        .constexpr_int(256).constexpr_int(32).constexpr_int(64);
    const auto stream = c10::cuda::getCurrentCUDAStream(
        norm_weight_.device().index());
    kernels_->launch_triton("_hc_mix_persistent_kernel", args,
                            "{'num_warps': 8, 'debug': False, "
                            "'instrumentation_mode': ''}",
                            {static_cast<std::uint32_t>(multiprocessor_count_), 1, 1},
                            reinterpret_cast<CUstream>(stream.stream()));
    return {mixed, {input, normalized, offered_gate}};
  }

  if (hc_mix_ && branches_ == 4 && hidden_size_ == 2560 &&
      normalized.scalar_type() == at::kBFloat16 && normalized.is_contiguous() &&
      mix_down_weight_.scalar_type() == at::kBFloat16) {
    // The compiled mix above 16 rows: two GEMMs and the two Triton kernels
    // Inductor generates around them (qvac_grid.hyperconnection_mix,
    // specialized for hc 4, hs 2560). The GEMMs are mm.out calls, which the
    // batch-invariant mode overrides.
    const auto stream = reinterpret_cast<CUstream>(
        c10::cuda::getCurrentCUDAStream(norm_weight_.device().index())
            .stream());
    at::Tensor down = batch_invariant::linear(normalized, mix_down_weight_, kernels_);
    constexpr std::int64_t kSiluBlock = 128;
    const std::int64_t silu_elements = down.numel();
    TritonLaunchArgs silu_args;
    silu_args.pointer(down).integer(silu_elements).constexpr_int(kSiluBlock);
    kernels_->launch_triton(
        "qvac_grid_triton_kernels.qvac_grid.hyperconnection_mix."
        "triton_poi_fused_div_silu_0",
        silu_args,
        "{'num_warps': 4, 'num_stages': 1, 'debug': False, "
        "'instrumentation_mode': ''}",
        {static_cast<std::uint32_t>((silu_elements + kSiluBlock - 1) /
                                    kSiluBlock),
         1, 1},
        stream);
    if (fused_up_mix_ && !deterministic_inference()) {
      // --enable-fused-hc-up-mix: the up projection, gate and stream mean
      // in one kernel, bit-identical to the GEMM and mean kernel below
      // (qvac_grid.hyperconnection_up_mix).
      constexpr std::int64_t kBlockM = 64;
      constexpr std::int64_t kBlockH = 32;
      at::Tensor mixed = at::empty({input.size(0), hidden_size_}, normalized.options());
      TritonLaunchArgs up_args;
      up_args.pointer(down).pointer(mix_up_weight_).pointer(normalized).pointer(mixed)
          .integer(input.size(0))
          .constexpr_int(hidden_size_).constexpr_int(low_rank_)
          .constexpr_int(kBlockM).constexpr_int(kBlockH).constexpr_int(32).constexpr_int(8);
      kernels_->launch_triton(
          "qvac_grid_triton_kernels.qvac_grid.hyperconnection_up_mix._hc_up_gate_mix", up_args,
          "{'num_warps': 4, 'num_stages': 4, 'debug': False, 'instrumentation_mode': ''}",
          {static_cast<std::uint32_t>((input.size(0) + kBlockM - 1) / kBlockM *
                                      (hidden_size_ / kBlockH)),
           1, 1},
          stream);
      return {mixed, {input, normalized, offered_gate}};
    }
    const at::Tensor up = batch_invariant::linear(down, mix_up_weight_, kernels_);
    at::Tensor mixed =
        at::empty({input.size(0), hidden_size_}, normalized.options());
    constexpr std::int64_t kMeanBlock = 256;
    const std::int64_t mean_elements = mixed.numel();
    TritonLaunchArgs mean_args;
    mean_args.pointer(up).pointer(normalized).pointer(mixed)
        .integer(mean_elements).constexpr_int(kMeanBlock);
    kernels_->launch_triton(
        "qvac_grid_triton_kernels.qvac_grid.hyperconnection_mix."
        "triton_poi_fused_mean_mul_sigmoid_view_1",
        mean_args,
        "{'num_warps': 4, 'num_stages': 1, 'debug': False, "
        "'instrumentation_mode': ''}",
        {static_cast<std::uint32_t>((mean_elements + kMeanBlock - 1) /
                                    kMeanBlock),
         1, 1},
        stream);
    return {mixed.to(input.scalar_type()), {input, normalized, offered_gate}};
  }

  at::Tensor mix_weights = batch_invariant::linear(
      normalized, mix_down_weight_, kernels_);
  mix_weights = at::silu(mix_weights / static_cast<double>(branches_));
  mix_weights = at::sigmoid(batch_invariant::linear(
      mix_weights, mix_up_weight_, kernels_));
  const at::Tensor mixed =
      batch_invariant::mean(
          mix_weights.view({-1, branches_, hidden_size_}) *
              normalized.view({-1, branches_, hidden_size_}),
          {1}, false, kernels_)
          .to(input.scalar_type());
  return {mixed, {input, normalized, offered_gate}};
}

at::Tensor QwenHyperConnection::combine(
    const at::Tensor& block_output,
    const QwenHyperResiduals& residuals) const {
  if (!block_inject_weight_.defined()) {
    throw std::runtime_error("combine is disabled for this hyperconnection");
  }
  if (block_output.dim() != 2 ||
      block_output.size(1) != hidden_size_ ||
      residuals.input.sizes() != residuals.normalized.sizes() ||
      residuals.input.size(0) != block_output.size(0) ||
      residuals.input.size(1) != branches_ * hidden_size_) {
    throw std::runtime_error("invalid Qwen hyperconnection residuals");
  }
  if (block_output.size(0) == 0) {
    return residuals.input.to(norm_weight_.scalar_type());
  }

  HyperconnectionAot& aot = hyperconnection_aot();
  const bool aot_compatible =
      aot.hc_combine != nullptr && block_output.is_cuda() &&
      block_output.is_contiguous() && residuals.input.is_contiguous() &&
      residuals.normalized.is_contiguous() &&
      block_inject_weight_.is_contiguous() &&
      block_output.scalar_type() == at::kBFloat16 &&
      residuals.input.scalar_type() == at::kBFloat16 &&
      residuals.normalized.scalar_type() == at::kBFloat16 && branches_ == 4 &&
      hidden_size_ == 2560;
  // --enable-fused-hc-combine-gate widens the per-(row, branch) kernel to
  // kRowWideCombineRows; past that the row-wide kernel below is faster.
  const std::int64_t fused_rows =
      combine_norm_gate_ != nullptr ? kRowWideCombineRows : kFusedCombineRows;
  if (aot_compatible && combine_norm_ != nullptr && next_mix_ != nullptr &&
      aot.hc_combine_split != nullptr && aot.grouped_gemma_rmsnorm != nullptr &&
      block_output.size(0) <= fused_rows &&
      next_mix_->norm_weight_.scalar_type() == at::kBFloat16 &&
      next_mix_->norm_weight_.is_contiguous()) {
    // One launch for hc_combine_split's two kernels and the next mix's
    // grouped_gemma_rmsnorm, with the same bits as that chain
    // (kernels/csrc/qvac_grid/elementwise/hc_combine_norm.cuh).
    at::Tensor output = at::empty_like(residuals.input);
    at::Tensor normalized = at::empty_like(residuals.input);
    tvm_ffi_call(combine_norm_, block_output.device(), block_output,
                 residuals.input, residuals.normalized, block_inject_weight_,
                 next_mix_->norm_weight_, output, normalized,
                 static_cast<float>(next_mix_->eps_));
    next_mix_->offered_norm_ = {output, std::move(normalized)};
    return output;
  }
  if (aot_compatible && combine_norm_gate_ != nullptr && next_mix_ != nullptr &&
      next_mix_->norm_weight_.scalar_type() == at::kBFloat16 &&
      next_mix_->norm_weight_.is_contiguous()) {
    // --enable-fused-hc-combine-gate, above kRowWideCombineRows: one launch
    // per row for the combine and the next mix's grouped_gemma_rmsnorm. The
    // gate comes from the sums the previous launch carried, else from the
    // normalized row; when the next mix's sublayer closes with a combine, the
    // launch also reduces that combine's gate sums from the row it just
    // normalized. Same bits as hc_combine and grouped_gemma_rmsnorm
    // (kernels/csrc/qvac_grid/elementwise/hc_combine_norm.cuh).
    at::Tensor output = at::empty_like(residuals.input);
    at::Tensor normalized = at::empty_like(residuals.input);
    const at::Tensor& next_inject = next_mix_->block_inject_weight_;
    const bool carry = next_inject.defined() && next_inject.scalar_type() == at::kBFloat16 &&
                       next_inject.is_contiguous();
    const bool carried = residuals.gate.defined() &&
                         residuals.gate.size(0) == block_output.size(0);
    at::Tensor gate;
    if (carry)
      gate = at::empty({block_output.size(0), branches_},
                       block_output.options().dtype(at::kFloat));
    const auto launch = [&](const auto& gate_in, const auto& next, const auto& gate_out) {
      tvm_ffi_call(combine_norm_gate_, block_output.device(), block_output,
                   residuals.input, residuals.normalized, gate_in, block_inject_weight_,
                   next_mix_->norm_weight_, next, output, normalized, gate_out,
                   static_cast<float>(next_mix_->eps_));
    };
    if (carried && carry) {
      launch(residuals.gate, next_inject, gate);
    } else if (carried) {
      launch(residuals.gate, nullptr, nullptr);
    } else if (carry) {
      launch(nullptr, next_inject, gate);
    } else {
      launch(nullptr, nullptr, nullptr);
    }
    next_mix_->offered_norm_ = {output, std::move(normalized), std::move(gate)};
    return output;
  }
  if (aot_compatible) {
    at::Tensor output = at::empty_like(residuals.input);
    DlView block_view(block_output);
    DlView residual_view(residuals.input);
    DlView normalized_view(residuals.normalized);
    DlView weight_view(block_inject_weight_);
    DlView output_view(output);
    TvmStreamScope stream(block_output.get_device());
    if (block_output.size(0) <= 32 && aot.hc_combine_split != nullptr) {
      at::Tensor partials = combine_partials_.narrow(
          0, 0, block_output.size(0));
      DlView partials_view(partials);
      tvm::ffi::Function::InvokeExternC(
          nullptr,
          reinterpret_cast<TVMFFISafeCallType>(aot.hc_combine_split),
          block_view.view(),
          residual_view.view(),
          normalized_view.view(),
          weight_view.view(),
          output_view.view(),
          partials_view.view());
    } else {
      tvm::ffi::Function::InvokeExternC(
          nullptr,
          reinterpret_cast<TVMFFISafeCallType>(aot.hc_combine),
          block_view.view(),
          residual_view.view(),
          normalized_view.view(),
          weight_view.view(),
          output_view.view());
    }
    return output;
  }

  const at::Tensor injection_scale = 2.0 * at::sigmoid(
      at::matmul(
          residuals.normalized, block_inject_weight_.transpose(0, 1)) /
      static_cast<double>(branches_));
  return (residuals.input.view({-1, branches_, hidden_size_}) +
          block_output.unsqueeze(1) * injection_scale.unsqueeze(-1))
      .flatten(1)
      .to(norm_weight_.scalar_type());
}

}  // namespace qvac_grid
