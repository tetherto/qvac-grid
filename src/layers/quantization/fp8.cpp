#include "qvac_grid/layers/quantization/fp8.h"

#include "qvac_grid/kernels/deep_gemm_aot.h"
#include "qvac_grid/kernels/package_kernels.h"
#include "qvac_grid/kernels/tvm_ffi_call.h"
#include "qvac_grid/layers/linear/mxfp8_linear.h"
#include "qvac_grid/layers/moe/method_config.h"
#include "json_config.h"

#include <set>
#include <mutex>
#include <cuda_runtime_api.h>

#include <algorithm>

#include <limits>
#include <numeric>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace qvac_grid {
namespace {

using namespace quantization_detail;

[[noreturn]] void not_ported(const std::string& what) {
  throw std::invalid_argument(what + " is not ported");
}

std::int64_t ceil_div(std::int64_t a, std::int64_t b) { return (a + b - 1) / b; }

// The first key present.
const json::Value* first_of(const json::Value& config,
                            std::initializer_list<std::string_view> keys) {
  for (const auto key : keys)
    if (const auto* value = get(config, key)) return value;
  return nullptr;
}

}  // namespace

// --- Fp8Config --------------------------------------------------------------

Fp8Config::Fp8Config(bool is_checkpoint_fp8_serialized, std::string activation_scheme,
                     std::vector<std::string> ignored_layers,
                     std::optional<std::array<std::int64_t, 2>> weight_block_size,
                     PackedModulesMapping packed_modules_mapping,
                     std::optional<std::string> scale_fmt)
    : is_checkpoint_fp8_serialized_(is_checkpoint_fp8_serialized),
      activation_scheme_(std::move(activation_scheme)),
      ignored_layers_(std::move(ignored_layers)),
      weight_block_size_(weight_block_size),
      packed_modules_mapping_(std::move(packed_modules_mapping)),
      scale_fmt_(std::move(scale_fmt)) {
  if (activation_scheme_ != "static" && activation_scheme_ != "dynamic")
    throw std::invalid_argument("Unsupported activation scheme " + activation_scheme_);
  if (weight_block_size_) {
    if (!is_checkpoint_fp8_serialized_)
      throw std::invalid_argument(
          "The block-wise quantization only supports fp8-serialized checkpoint for now.");
    if (activation_scheme_ != "dynamic")
      throw std::invalid_argument(
          "The block-wise quantization only supports dynamic activation scheme for now, but "
          "got " + activation_scheme_ + " activation scheme.");
  }
}

std::unique_ptr<Fp8Config> Fp8Config::from_config(const json::Value& config) {
  const auto quant_method = get_string(config, "quant_method");
  if (!quant_method) throw std::invalid_argument("Cannot find 'quant_method' in the model's quantization config");
  if (quant_method->find("mxfp8") != std::string::npos) not_ported("Fp8Config with MXFP8 (mxfp8)");
  const bool serialized = quant_method->find("fp8") != std::string::npos;
  const auto activation_scheme = get_string(config, "activation_scheme");
  if (!activation_scheme)
    throw std::invalid_argument("Cannot find 'activation_scheme' in the model's quantization config");
  std::vector<std::string> ignored_layers;
  // ignored_layers / modules_to_not_convert, each name with and without "model.".
  for (const auto& layer : string_list(first_of(config, {"ignored_layers", "modules_to_not_convert"}))) {
    const auto base = layer.starts_with("model.") ? layer.substr(6) : layer;
    ignored_layers.push_back(base);
    ignored_layers.push_back("model." + base);
  }
  std::optional<std::array<std::int64_t, 2>> block;
  if (const auto* value = get_non_null(config, "weight_block_size")) {
    const auto& sizes = value->array();
    if (sizes.size() != 2)
      throw std::invalid_argument(
          "The quantization block size of weight must have 2 dimensions, but got " +
          std::to_string(sizes.size()) + " dimensions.");
    block = std::array<std::int64_t, 2>{sizes[0].integer(), sizes[1].integer()};
  }
  return std::make_unique<Fp8Config>(serialized, *activation_scheme, std::move(ignored_layers),
                                     block, packed_mapping_of<PackedModulesMapping>(config),
                                     get_string(config, "scale_fmt"));
}

std::unique_ptr<LinearMethodBase> Fp8Config::get_quant_method(const LinearBase& layer,
                                                              std::string_view prefix) const {
  // LinearBase only: the vocabulary layers (ParallelLMHead too) stay
  // unquantized.
  if (layer.kind() != LayerKind::Linear) return nullptr;
  if (is_layer_skipped(prefix, ignored_layers_, packed_modules_mapping_))
    return std::make_unique<UnquantizedLinearMethod>();
  if (!weight_block_size_) not_ported("Fp8LinearMethod without block quantization (needed for " + std::string(prefix) + ")");
  return std::make_unique<Fp8LinearMethod>(*this);
}

// --- Fp8LinearMethod --------------------------------------------------------

// act_scale_ue8m0 = isinstance(quant_config, Fp8Config) and
// quant_config.scale_fmt == "ue8m0" (dispatch_w8a8_block_fp8_linear binds it
// to the DeepGEMM linear).
Fp8LinearMethod::Fp8LinearMethod(const Fp8Config& quant_config)
    : quant_config_(quant_config),
      weight_block_size_(*quant_config.weight_block_size()),
      act_scale_ue8m0_(quant_config.scale_fmt() == "ue8m0") {
  // Serve block-FP8 as MXFP8 for 32-wide K blocks with ue8m0 scales and a
  // FlashInfer backend.
  block_fp8_as_mxfp8_ =
      validate_fp8_gemm_runner_backend(quant_config.fp8_gemm_runner_backend) ==
          "flashinfer_cutedsl" &&
      weight_block_size_[1] == 32 && act_scale_ue8m0_;
}

Fp8LinearMethod::~Fp8LinearMethod() = default;

std::string validate_fp8_gemm_runner_backend(std::string_view requested) {
  if (requested.empty() || requested == "auto") return "auto";
  if (requested == "deep_gemm" || requested == "flashinfer_cutedsl") return std::string(requested);
  for (const auto name : {"flashinfer_trtllm", "flashinfer_cutlass", "flashinfer_deepgemm",
                          "cutlass", "triton", "aiter"})
    if (requested == name) not_ported("--fp8-gemm-backend " + std::string(requested));
  throw std::invalid_argument("unknown --fp8-gemm-backend " + std::string(requested));
}

void Fp8LinearMethod::create_weights(LinearBase& layer, std::int64_t input_size_per_partition,
                                     const std::vector<std::int64_t>& output_partition_sizes,
                                     std::int64_t input_size, std::int64_t output_size,
                                     at::ScalarType params_dtype) {
  const auto rows = std::accumulate(output_partition_sizes.begin(),
                                    output_partition_sizes.end(), std::int64_t{0});
  layer.logical_widths = output_partition_sizes;
  layer.output_size_per_partition = rows;
  orig_dtype_ = params_dtype;
  const auto [block_n, block_k] = weight_block_size_;
  // validate_block_quant_shapes.
  const auto tp_size = layer.tp_group().world_size;
  if (tp_size > 1 && input_size / input_size_per_partition == tp_size &&
      input_size_per_partition % block_k != 0)
    throw std::invalid_argument("Weight input_size_per_partition = " +
                                std::to_string(input_size_per_partition) +
                                " is not divisible by weight quantization block_k = " +
                                std::to_string(block_k) + ".");
  if ((tp_size > 1 && output_size / rows == tp_size) || output_partition_sizes.size() > 1)
    for (const auto size : output_partition_sizes)
      if (size % block_n != 0)
        throw std::invalid_argument("Weight output_partition_size = " + std::to_string(size) +
                                    " is not divisible by weight quantization block_n = " +
                                    std::to_string(block_n) + ".");
  const auto loader = layer.method_weight_loader();
  const auto options = at::TensorOptions().device(layer.device());
  layer.register_parameter(
      "weight", std::make_unique<ModelWeightParameter>(
                    at::empty({rows, input_size_per_partition}, options.dtype(at::kFloat8_e4m3fn)),
                    1, 0, loader));
  layer.register_parameter(
      "weight_scale_inv",
      std::make_unique<BlockQuantScaleParameter>(
          at::full({ceil_div(rows, block_n), ceil_div(input_size_per_partition, block_k)},
                   std::numeric_limits<float>::lowest(), options.dtype(at::kFloat)),
          1, 0, loader));
  // Dynamic activation scales: no input_scale.
  layer.register_parameter("input_scale", nullptr);
}

void Fp8LinearMethod::process_weights_after_loading(LinearBase& layer) {
  if (!layer.kernels())
    throw std::logic_error(layer.prefix() + ": Fp8LinearMethod needs the kernel package");
  const auto backend = validate_fp8_gemm_runner_backend(quant_config_.fp8_gemm_runner_backend);
  if (block_fp8_as_mxfp8_) {
    // Keep the weight layout and swizzle its UE8M0 scales for mm_mxfp8.
    // Unsupported views fail here.
    const int capability = device_capability(layer.param("weight").data.device());
    if (capability != 100 && capability != 103)
      not_ported("MXFP8 dense GEMM on SM" + std::to_string(capability) + " (needed for " +
                 layer.prefix() + ")");
    if (package_mxfp8_dense_gemm_backend(*layer.kernels()) != backend)
      throw std::invalid_argument(
          "--fp8-gemm-backend " + backend + " needs a kernel package with an MXFP8 dense GEMM "
          "(kernel_dispatch \"mxfp8_dense_gemm\"); package " +
          layer.kernels()->manifest().manifest_id() + " declares none (needed for " +
          layer.prefix() + ")");
    const auto& weight = layer.param("weight").data;
    if (weight.size(1) % 32 != 0)
      not_ported("triton_w8a8_block_fp8_linear (K not a multiple of 32, needed for " +
                 layer.prefix() + ")");
    try {
      mxfp8_ = std::make_unique<FlashinferMxfp8Linear>(
          weight, layer.param("weight_scale_inv").data, weight_block_size_[0],
          *layer.kernels(), layer.tuning(), quant_config_.mxfp8_tuned_tactics);
    } catch (const std::invalid_argument& error) {
      not_ported("triton_w8a8_block_fp8_linear (" + std::string(error.what()) +
                 ", needed for " + layer.prefix() + ")");
    }
    return;
  }
  if (backend == "flashinfer_cutedsl")
    not_ported("--fp8-gemm-backend flashinfer_cutedsl for " +
               std::to_string(weight_block_size_[0]) + "x" +
               std::to_string(weight_block_size_[1]) + " blocks without ue8m0 scales (needed for " +
               layer.prefix() + ")");
  // DeepGEMM for [128,128] and [32,32] blocks; shapes it does not support
  // need the Triton fallback, which is rejected.
  if (weight_block_size_ != std::array<std::int64_t, 2>{128, 128} &&
      weight_block_size_ != std::array<std::int64_t, 2>{32, 32})
    not_ported("Fp8LinearMethod with " + std::to_string(weight_block_size_[0]) + "x" +
               std::to_string(weight_block_size_[1]) + " blocks (needed for " + layer.prefix() +
               ")");
  const auto& weight = layer.param("weight").data;
  const auto n = weight.size(0), k = weight.size(1);
  if (orig_dtype_ != at::kBFloat16 ||
      n % (weight_block_size_[0] == 32 ? 8 : 64) != 0 ||
      k % weight_block_size_[1] != 0)
    not_ported("triton_w8a8_block_fp8_linear (the DeepGEMM fallback, needed for " +
               layer.prefix() + ")");
  (void)layer.kernels()->deep_gemm();
  // process_weights_after_loading_block_quant: requantize the block scales
  // to UE8M0 when the package's DeepGEMM takes them (SM100); a package
  // without UE8M0 DeepGEMM (SM90) keeps the fp32 scales.
  if (package_deep_gemm_scale_ue8m0(*layer.kernels())) {
    // [32,32] blocks stay fp32 there and DeepGEMM casts them in the kernel
    // (power-of-two scales) or the layer runs on Triton; neither is ported.
    if (weight_block_size_ != std::array<std::int64_t, 2>{128, 128})
      not_ported("Fp8LinearMethod with " + std::to_string(weight_block_size_[0]) + "x" +
                 std::to_string(weight_block_size_[1]) +
                 " blocks on a package whose DeepGEMM takes UE8M0 scales (needed for " +
                 layer.prefix() + ")");
    (void)requant_block_scale_ue8m0_for_deepgemm(*layer.kernels(), layer.param("weight"),
                                                 layer.param("weight_scale_inv"),
                                                 weight_block_size_, orig_dtype_);
  }
}

at::Tensor Fp8LinearMethod::apply(const LinearBase& layer, const at::Tensor& x,
                                  const std::optional<at::Tensor>& bias) const {
  if (block_fp8_as_mxfp8_) {
    // MXFP8 GEMM with swizzled weight scales.
    if (!mxfp8_) throw std::logic_error(layer.prefix() + ": MXFP8 weights are not processed");
    auto output = mxfp8_->forward(x);
    if (bias) output += *bias;
    return output.to(orig_dtype_);
  }
  return w8a8_block_fp8_linear(*layer.kernels(), x, layer.param("weight").data,
                               layer.param("weight_scale_inv").data, bias);
}

at::Tensor Fp8LinearMethod::w8a8_block_fp8_linear(const PackageKernels& kernels,
                                                  const at::Tensor& input,
                                                  const at::Tensor& weight,
                                                  const at::Tensor& weight_scale,
                                                  const std::optional<at::Tensor>& bias) const {
  if (block_fp8_as_mxfp8_)
    throw std::logic_error("Fp8LinearMethod serves this layer as MXFP8; its block-FP8 DeepGEMM "
                           "linear on stacked weights is not ported for that backend");
  const auto input_2d = input.reshape({-1, input.size(-1)}).contiguous();
  auto output_shape = input.sizes().vec();
  output_shape.back() = weight.size(0);
  auto output = deepgemm_w8a8_block_fp8_linear(kernels, input_2d, weight, weight_scale,
                                               act_scale_ue8m0_, weight_block_size_[1]);
  if (bias) output += *bias;
  return output.to(orig_dtype_).view(output_shape);
}

// --- per_token_group_quant_fp8 ----------------------------------------------

std::pair<at::Tensor, at::Tensor> per_token_group_quant_fp8(const PackageKernels& kernels,
                                                            const at::Tensor& input,
                                                            std::int64_t group_size,
                                                            bool scale_ue8m0) {
  if (!input.is_cuda() || input.scalar_type() != at::kBFloat16 || input.dim() != 2 ||
      !input.is_contiguous() || input.size(1) % group_size != 0)
    throw std::invalid_argument(
        "per_token_group_quant_fp8 takes contiguous CUDA BF16 [M, K] with K divisible by the "
        "group size");
  const auto m = input.size(0);
  const auto groups = input.size(1) / group_size;
  at::Tensor output_q = at::empty(input.sizes(), input.options().dtype(at::kFloat8_e4m3fn));
  // is_arch_support_pdl: compute capability 9 and later.
  int major = 0;
  if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor,
                             input.device().index()) != cudaSuccess)
    throw std::runtime_error("could not query the compute capability");
  const std::string pdl = major >= 9 ? "true" : "false";
  if (scale_ue8m0) {
    // create_per_token_group_quant_fp8_output_scale(scale_ue8m0=True,
    // column_major_scales=False): float32 power-of-two scales, row-major.
    at::Tensor output_s = at::empty({m, groups}, input.options().dtype(at::kFloat));
    if (m == 0) return {std::move(output_q), std::move(output_s)};
    // per_token_group_quant_8bit_v2's custom op: the scalars it derives from
    // the tensors for a plain (not masked, no fused SiLU) row-major call.
    // The kernel bakes eps 1e-10 and the FP8 range in.
    const std::string module = "per_token_group_quant_8bit_v2_bf16_t_fp8_e4m3_t_" + pdl;
    const auto operation = kernels.has_module(module) ? module : "sgl_kernel_jit_" + module;
    tvm_ffi_call(kernels.tvm_function(operation, "per_token_group_quant_8bit_v2"),
                 input.device(), input, output_q, output_s, input, group_size,
                 /*scale_ue8m0=*/true, /*fuse_silu_and_mul=*/false, /*masked_layout=*/false,
                 /*num_groups=*/m * groups, /*num_local_experts=*/std::int64_t{1},
                 /*is_column_major=*/false, /*hidden_dim_num_groups=*/groups,
                 /*num_tokens_per_expert=*/m, /*scale_expert_stride=*/std::int64_t{0},
                 /*scale_hidden_stride=*/output_s.stride(1));
    return {std::move(output_q), std::move(output_s)};
  }
  // create_per_token_group_quant_fp8_output_scale(column_major_scales=True,
  // scale_tma_aligned=True): [groups, align(M, 4)] storage, viewed [M, groups].
  const auto aligned_m = (m + 3) / 4 * 4;
  at::Tensor storage = at::empty({groups, aligned_m}, input.options().dtype(at::kFloat));
  at::Tensor output_s = storage.transpose(0, 1).narrow(0, 0, m);
  // The JIT module's template arguments: bf16 -> fp8 e4m3, the group, no UE8M0,
  // column-major (not row-major) and aligned fp32 scales, no fused SiLU,
  // PDL as is_arch_support_pdl.
  const std::string module = "per_token_group_quant_bf16_t_fp8_e4m3_t_" +
                             std::to_string(group_size) + "_false_false_true_false_" + pdl +
                             "_flat";
  // The DeepSeek package records the module under its legacy JIT name.
  const auto operation =
      kernels.has_module(module) ? module : "sgl_kernel_jit_" + module;
  tvm_ffi_call(kernels.tvm_function(operation, "per_token_group_quant"), input.device(), input,
               output_q, output_s);
  return {std::move(output_q), std::move(output_s)};
}

namespace {
// The package's first-party UE8M0 quantizer with MN-major scales (SM90).
constexpr std::string_view kUe8m0MnMajorQuant =
    "per_token_group_quant_ue8m0_mn_major_bf16_t_true";
}  // namespace

std::pair<at::Tensor, at::Tensor> per_token_group_quant_fp8_ue8m0_mn_major(
    const PackageKernels& kernels, const at::Tensor& input, std::int64_t group_size) {
  if (!input.is_cuda() || input.scalar_type() != at::kBFloat16 || input.dim() != 2 ||
      !input.is_contiguous() || input.size(0) <= 0 || input.size(1) % group_size != 0)
    throw std::invalid_argument(
        "per_token_group_quant_fp8_ue8m0_mn_major takes non-empty contiguous CUDA BF16 [M, K] "
        "with K divisible by the group size");
  const auto m = input.size(0);
  const auto groups = input.size(1) / group_size;
  at::Tensor output_q = at::empty(input.sizes(), input.options().dtype(at::kFloat8_e4m3fn));
  // transpose_fp32's allocation: [groups, align(M, 4)] storage viewed [M, groups].
  at::Tensor storage =
      at::empty({groups, (m + 3) / 4 * 4}, input.options().dtype(at::kFloat));
  tvm_ffi_call(
      kernels.tvm_function(kUe8m0MnMajorQuant, "per_token_group_quant_ue8m0_mn_major"),
      input.device(), input, output_q, storage, group_size);
  return {std::move(output_q), storage.transpose(0, 1).narrow(0, 0, m)};
}

// --- deepgemm_w8a8_block_fp8_linear -----------------------------------------

at::Tensor deepgemm_w8a8_block_fp8_linear(const PackageKernels& kernels,
                                          const at::Tensor& input_2d, const at::Tensor& weight,
                                          const at::Tensor& weight_scale, bool act_scale_ue8m0,
                                          std::int64_t group_size) {
  if (weight_scale.scalar_type() == at::kInt) {
    // deepgemm_w8a8_block_fp8_linear_with_fallback with DEEPGEMM_SCALE_UE8M0
    // (SM100): requant_weight_ue8m0 packed the weight scales; the
    // activation gets packed, column-major, TMA-aligned UE8M0 scales and
    // fp8_gemm_nt runs DeepGEMM's 1D1D kernel. act_scale_ue8m0 changes
    // nothing here.
    (void)act_scale_ue8m0;
    if (group_size != 128)
      not_ported("DeepGEMM block-FP8 GEMM with packed UE8M0 scales and " +
                 std::to_string(group_size) + "-wide K groups");
    const auto [q_input, x_scale] =
        per_token_group_quant_fp8_packed_ue8m0(kernels, input_2d, group_size);
    return kernels.deep_gemm().fp8_gemm_ue8m0(q_input, x_scale, weight, weight_scale);
  }
  // deepgemm_w8a8_block_fp8_linear_with_fallback on SM90: act_scale_ue8m0
  // quantizes with row-major power-of-two scales (sglang_per_token_group_quant_fp8
  // (input_2d, block_size[1], scale_ue8m0=True)), otherwise with
  // column-major, TMA-aligned exact scales; w8a8_block_fp8_matmul_deepgemm
  // then runs fp8_gemm_nt, which aligns row-major scales for TMA itself.
  if (act_scale_ue8m0 && kernels.has_module(kUe8m0MnMajorQuant) && input_2d.is_cuda() &&
      input_2d.scalar_type() == at::kBFloat16 && input_2d.dim() == 2 &&
      input_2d.is_contiguous() && input_2d.size(0) > 0 &&
      input_2d.size(1) % group_size == 0 &&
      input_2d.numel() <= std::numeric_limits<std::int32_t>::max()) {
    // One launch quantizes and stores the same power-of-two scales where
    // fp8_gemm_nt's transpose_fp32 would put them, so the GEMM takes them as
    // they are (kernels/csrc/qvac_grid/gemm/
    // per_token_group_quant_ue8m0_mn_major.cuh).
    const auto [q_input, x_scale] =
        per_token_group_quant_fp8_ue8m0_mn_major(kernels, input_2d, group_size);
    return kernels.deep_gemm().fp8_gemm(q_input, x_scale, weight, weight_scale, group_size);
  }
  const auto [q_input, x_scale] =
      per_token_group_quant_fp8(kernels, input_2d, group_size, act_scale_ue8m0);
  return kernels.deep_gemm().fp8_gemm(q_input, x_scale, weight, weight_scale, group_size);
}

// --- UE8M0 DeepGEMM (SM100 family) -----------------------------------------

namespace {

// The packed column-major activation quantizer: per_token_group_quant's
// _jit_module(bf16, fp8_e4m3, 128, scale_ue8m0=True, scale_packed=True, row_major=False,
// aligned=True, fuse_silu_and_mul=False, use_pdl=True), flat layout.
constexpr std::string_view kPackedUe8m0Quant =
    "per_token_group_quant_bf16_t_fp8_e4m3_t_128_true_true_false_true_false_true_flat";
// The same with aligned=False, for K/128 that is not a multiple of 4 (e.g. a
// 256-wide TP8 shard).
constexpr std::string_view kPackedUe8m0QuantUnaligned =
    "per_token_group_quant_bf16_t_fp8_e4m3_t_128_true_true_false_false_false_true_flat";

std::int64_t align_up(std::int64_t a, std::int64_t b) { return ceil_div(a, b) * b; }

const json::Value* block_fp8_gemm_policy(const PackageKernels& kernels) {
  const auto& files = kernels.manifest().data_files();
  if (std::none_of(files.begin(), files.end(),
                   [](const auto& file) { return file.name == "kernel_dispatch"; }))
    return nullptr;
  const auto& policy = kernels.data("kernel_dispatch").object();
  const auto found = policy.find("block_fp8_gemm");
  return found == policy.end() ? nullptr : &found->second;
}

// The next power of two, which UE8M0 represents exactly.
at::Tensor ceil_to_ue8m0(const at::Tensor& x) {
  const auto bits = x.abs().to(at::kFloat).view(at::kInt);
  auto exp = bits.bitwise_right_shift(23).bitwise_and(0xFF);
  const auto mantissa = bits.bitwise_and(0x7FFFFF);
  exp = (exp + mantissa.ne(0).to(at::kInt)).clamp(1, 254);
  return exp.bitwise_left_shift(23).view(at::kFloat);
}

// FP8 codes and power-of-two scales per 128x128 block of a 2D input.
std::pair<at::Tensor, at::Tensor> per_block_cast_to_fp8(const at::Tensor& x) {
  const auto m = x.size(0), n = x.size(1);
  at::Tensor padded = at::zeros({align_up(m, 128), align_up(n, 128)}, x.options());
  padded.narrow(0, 0, m).narrow(1, 0, n).copy_(x);
  const auto view = padded.view({-1, 128, padded.size(1) / 128, 128});
  const auto amax = view.abs().to(at::kFloat).amax({1, 3}, /*keepdim=*/true).clamp_min(1e-4);
  const auto sf = ceil_to_ue8m0(amax / 448.0);
  // x_view * (1.0 / sf): BF16 times fp32 promotes to fp32, then the cast.
  const auto scaled = (view * (1.0 / sf)).to(at::kFloat8_e4m3fn);
  return {scaled.view(padded.sizes()).narrow(0, 0, m).narrow(1, 0, n).contiguous(),
          sf.view({view.size(0), view.size(2)})};
}

}  // namespace

bool package_deep_gemm_scale_ue8m0(const PackageKernels& kernels) {
  const auto* policy = block_fp8_gemm_policy(kernels);
  if (!policy) return false;
  const auto& entry = policy->object();
  const auto& backend = entry.at("backend").string();
  const auto& scale_fmt = entry.at("scale_fmt").string();
  if (backend != "deep_gemm")
    throw std::invalid_argument("package block-FP8 GEMM backend " + backend +
                                " is not ported (deep_gemm is)");
  if (scale_fmt == "fp32") return false;
  if (scale_fmt != "ue8m0_packed")
    throw std::invalid_argument("package block-FP8 GEMM scale format " + scale_fmt +
                                " is not ported (fp32 or ue8m0_packed)");
  if (!kernels.has_module(kPackedUe8m0Quant))
    throw std::invalid_argument(
        "package " + kernels.manifest().manifest_id() +
        " declares a UE8M0 DeepGEMM block-FP8 GEMM but not its activation quantizer " +
        std::string(kPackedUe8m0Quant));
  // Measured SM100 layouts per weight shape and row range, where the
  // heuristic's choice is slower on this target.
  if (const auto found = entry.find("sm100_layouts"); found != entry.end()) {
    static std::mutex mutex;
    static std::set<const DeepGemmAot*> configured;
    auto& gemm = kernels.deep_gemm();
    std::lock_guard lock(mutex);
    if (configured.insert(&gemm).second) {
      std::vector<DeepGemmAot::Sm100Fp8LayoutRule> rules;
      for (const auto& item : found->second.array()) {
        const auto& rule = item.object();
        const auto& rows = rule.at("m").array();
        const auto& layout = rule.at("layout").array();
        if (rows.size() != 2 || layout.size() != 5)
          throw std::invalid_argument("kernel_dispatch sm100_layouts: m is [min, max] and layout has five fields");
        DeepGemmSm100Fp8Layout l{};
        for (std::size_t i = 0; i < 5; ++i) l[i] = layout[i].integer();
        rules.push_back({rule.at("n").integer(), rule.at("k").integer(), rows[0].integer(), rows[1].integer(), l});
      }
      gemm.set_sm100_fp8_layout_rules(std::move(rules));
    }
  }
  return true;
}

bool should_deepgemm_weight_requant_ue8m0(
    const PackageKernels& kernels, const std::optional<std::array<std::int64_t, 2>>& block_size,
    at::ScalarType output_dtype, std::int64_t n, std::int64_t k) {
  return package_deep_gemm_scale_ue8m0(kernels) && block_size.has_value() &&
         output_dtype == at::kBFloat16 && n % 64 == 0 && k % 128 == 0;
}

at::Tensor block_quant_dequant(const at::Tensor& x_q_block, const at::Tensor& x_s,
                               const std::array<std::int64_t, 2>& block_size,
                               at::ScalarType dtype) {
  const auto n = x_q_block.size(-2), k = x_q_block.size(-1);
  const auto repeat = x_s.repeat_interleave(block_size[0], -2)
                          .repeat_interleave(block_size[1], -1)
                          .narrow(-2, 0, n)
                          .narrow(-1, 0, k);
  return (x_q_block.to(at::kFloat) * repeat).to(dtype);
}

std::pair<at::Tensor, at::Tensor> quant_weight_ue8m0(
    const at::Tensor& weight_dequant, const std::array<std::int64_t, 2>& block_size) {
  if (block_size != std::array<std::int64_t, 2>{128, 128})
    throw std::invalid_argument("quant_weight_ue8m0 takes [128, 128] blocks");
  if (weight_dequant.scalar_type() != at::kBFloat16 || weight_dequant.dim() < 2)
    throw std::invalid_argument("quant_weight_ue8m0 takes BF16 [.., N, K]");
  const auto n = weight_dequant.size(-2), k = weight_dequant.size(-1);
  auto batch = weight_dequant.sizes().vec();
  batch.resize(batch.size() - 2);
  auto [out_w_flat, out_s_flat] = per_block_cast_to_fp8(weight_dequant.reshape({-1, k}));
  auto w_shape = batch;
  w_shape.insert(w_shape.end(), {n, k});
  auto s_shape = batch;
  s_shape.insert(s_shape.end(), {ceil_div(n, block_size[0]), ceil_div(k, block_size[1])});
  return {out_w_flat.view(w_shape), out_s_flat.view(s_shape)};
}

at::Tensor transform_scale_ue8m0(const at::Tensor& sf, std::int64_t mn) {
  if (sf.scalar_type() != at::kFloat || (sf.dim() != 2 && sf.dim() != 3))
    throw std::invalid_argument("transform_scale_ue8m0 takes fp32 [.., MN/128, G] scales");
  // sf.index_select(-2, arange(mn) // 128)
  const auto rows = at::arange(mn, sf.options().dtype(at::kLong)).floor_divide(128);
  const at::Tensor x = sf.index_select(-2, rows);
  // _get_mn_major_tma_aligned_packed_ue8m0_tensor_torch_impl (the result
  // inverse_transform_scale_ue8m0 checks DeepGEMM's kernel against).
  const at::Tensor ue8m0 = x.contiguous().view(at::kInt).bitwise_right_shift(23).to(at::kByte);
  const bool remove_dim = x.dim() == 2;
  const at::Tensor bytes = remove_dim ? ue8m0.unsqueeze(0) : ue8m0;
  const auto b = bytes.size(0), groups = bytes.size(2);
  const auto aligned_mn = align_up(mn, 4);
  const auto aligned_k = align_up(groups, 4);
  at::Tensor padded = at::zeros({b, aligned_mn, aligned_k}, bytes.options());
  padded.narrow(1, 0, mn).narrow(2, 0, groups).copy_(bytes);
  const at::Tensor packed = padded.view(-1).view(at::kInt).view({b, aligned_mn, aligned_k / 4});
  at::Tensor transposed =
      at::zeros({b, aligned_k / 4, aligned_mn}, packed.options()).transpose(-1, -2);
  transposed.copy_(packed);
  const at::Tensor aligned = transposed.narrow(1, 0, mn);
  return remove_dim ? aligned.squeeze(0) : aligned;
}

at::Tensor inverse_transform_scale_ue8m0(const at::Tensor& sf_packed, std::int64_t mn) {
  if (sf_packed.scalar_type() != at::kInt || sf_packed.dim() != 2 ||
      sf_packed.size(0) % 128 != 0)
    throw std::invalid_argument(
        "inverse_transform_scale_ue8m0 takes int32 [MN, G/4] with MN a multiple of 128");
  // _inverse_transform_scale_ue8m0_impl
  const auto rows = sf_packed.size(0), k = sf_packed.size(1) * 4;
  // A fresh row-major copy: contiguous() keeps the strides of size-1 dims.
  const at::Tensor u8 = at::empty(sf_packed.sizes(), sf_packed.options())
                            .copy_(sf_packed)
                            .view({-1})
                            .view(at::kByte)
                            .view({rows, k});
  const at::Tensor fp32 = u8.to(at::kInt).bitwise_left_shift(23).view(at::kFloat);
  const at::Tensor reshaped = fp32.view({rows / 128, 128, k});
  const at::Tensor unrepeated = reshaped.narrow(1, 0, 1);
  if (!at::equal(unrepeated.expand_as(reshaped), reshaped))
    throw std::runtime_error(
        "inverse_transform_scale_ue8m0: scales differ within a 128-row block");
  at::Tensor result = unrepeated.squeeze(1).contiguous();
  if (!at::equal(transform_scale_ue8m0(result, mn), sf_packed))
    throw std::runtime_error("inverse_transform_scale_ue8m0: packed scales do not round-trip");
  return result;
}

std::pair<at::Tensor, at::Tensor> requant_weight_ue8m0(
    const at::Tensor& weight, const at::Tensor& weight_scale_inv,
    const std::array<std::int64_t, 2>& block_size) {
  if (block_size != std::array<std::int64_t, 2>{128, 128})
    throw std::invalid_argument("requant_weight_ue8m0 takes [128, 128] blocks");
  const auto n = weight.size(-2), k = weight.size(-1);
  if (weight.dim() > 2) {
    // _requant_weight_ue8m0_grouped: each stacked [N, K] on its own.
    const auto w_groups = weight.reshape({-1, n, k});
    const auto s_groups = weight_scale_inv.reshape(
        {-1, weight_scale_inv.size(-2), weight_scale_inv.size(-1)});
    std::vector<at::Tensor> ws, ss;
    for (std::int64_t g = 0; g < w_groups.size(0); ++g) {
      auto [w, s] = quant_weight_ue8m0(
          block_quant_dequant(w_groups[g], s_groups[g], block_size, at::kBFloat16), block_size);
      ws.push_back(std::move(w));
      ss.push_back(std::move(s));
    }
    auto group_dims = weight.sizes().vec();
    group_dims.resize(group_dims.size() - 2);
    auto w_shape = group_dims;
    w_shape.insert(w_shape.end(), {n, k});
    const auto s_stacked = at::stack(ss);
    auto s_shape = group_dims;
    s_shape.insert(s_shape.end(), {s_stacked.size(-2), s_stacked.size(-1)});
    return {at::stack(ws).view(w_shape), transform_scale_ue8m0(s_stacked.view(s_shape), n)};
  }
  auto [out_w, out_s] = quant_weight_ue8m0(
      block_quant_dequant(weight, weight_scale_inv, block_size, at::kBFloat16), block_size);
  return {out_w, transform_scale_ue8m0(out_s, out_w.size(-2))};
}

bool requant_block_scale_ue8m0_for_deepgemm(
    const PackageKernels& kernels, Parameter& weight, Parameter& weight_scale_inv,
    const std::optional<std::array<std::int64_t, 2>>& weight_block_size,
    at::ScalarType output_dtype) {
  if (!weight_block_size || *weight_block_size != std::array<std::int64_t, 2>{128, 128} ||
      weight_scale_inv.format_ue8m0 ||
      !should_deepgemm_weight_requant_ue8m0(kernels, weight_block_size, output_dtype,
                                            weight.data.size(-2), weight.data.size(-1)))
    return false;
  // requant_weight_ue8m0_inplace: the weight moves to the scales' device.
  auto [new_weight, new_scale] = requant_weight_ue8m0(
      weight.data.to(weight_scale_inv.data.device()), weight_scale_inv.data, *weight_block_size);
  weight.data = std::move(new_weight);
  weight_scale_inv.data = std::move(new_scale);
  weight_scale_inv.format_ue8m0 = true;
  return true;
}

std::pair<at::Tensor, at::Tensor> per_token_group_quant_fp8_packed_ue8m0(
    const PackageKernels& kernels, const at::Tensor& input, std::int64_t group_size) {
  if (!input.is_cuda() || input.scalar_type() != at::kBFloat16 || input.dim() != 2 ||
      !input.is_contiguous() || group_size <= 0 || input.size(1) % group_size != 0)
    throw std::invalid_argument(
        "per_token_group_quant_fp8_packed_ue8m0 takes contiguous CUDA BF16 [M, K] with K "
        "divisible by the group size");
  const auto m = input.size(0);
  const auto groups = input.size(1) / group_size;
  if (group_size != 128)
    not_ported("per_token_group_quant with packed UE8M0 scales for groups of " +
               std::to_string(group_size) + " (packages ship the 128-wide modules)");
  at::Tensor output_q = at::empty(input.sizes(), input.options().dtype(at::kFloat8_e4m3fn));
  // create_per_token_group_quant_fp8_output_scale(scale_ue8m0=True,
  // column_major_scales=True, scale_tma_aligned=True).
  at::Tensor output_s =
      at::empty({align_up(groups, 4) / 4, align_up(m, 4)}, input.options().dtype(at::kInt))
          .transpose(0, 1)
          .narrow(0, 0, m);
  if (m == 0) return {std::move(output_q), std::move(output_s)};
  tvm_ffi_call(kernels.tvm_function(groups % 4 ? kPackedUe8m0QuantUnaligned : kPackedUe8m0Quant,
                                   "per_token_group_quant"), input.device(),
               input, output_q, output_s);
  return {std::move(output_q), std::move(output_s)};
}

}  // namespace qvac_grid
