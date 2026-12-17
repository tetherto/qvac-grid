#include "qvac_grid/kernels/fused_kv_materialize.h"
#include "qvac_grid/kernels/batch_invariant_ops.h"
#include "qvac_grid/kernels/package_kernels.h"
#include "qvac_grid/model_executor/runtime_options.h"
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <algorithm>
#include <bit>
#include <set>
#include <string>

namespace qvac_grid {
namespace {
constexpr const char* kNormRopeKernel =
    "sglang.kernels.ops.speculative.fused_kv_materialize._fused_norm_rope_kernel_stacked";
constexpr const char* kNormRopeOptions = "{'num_warps': 4, 'debug': False, 'instrumentation_mode': ''}";
}  // namespace

TritonLaunchArgs fused_norm_rope_stacked_args(const at::Tensor& kv, const at::Tensor& norm,
    const at::Tensor& eps, const at::Tensor& table, const at::Tensor& pos,
    std::int64_t heads, std::int64_t dim, std::int64_t rotary_dim,
    const at::Tensor& k, const at::Tensor& v) {
  TritonLaunchArgs args;
  args.pointer(kv).pointer(norm).pointer(eps).pointer(table).pointer(pos).pointer(k).pointer(v)
      .integer(kv.stride(0)).integer(kv.stride(1)).integer(norm.stride(0)).integer(table.stride(0))
      .integer(k.stride(0)).integer(k.stride(1)).integer(k.stride(2))
      .integer(v.stride(0)).integer(v.stride(1)).integer(v.stride(2)).integer(kv.size(0))
      .constexpr_int(kv.size(1)).constexpr_int(heads).constexpr_int(dim).constexpr_int(heads * dim)
      .constexpr_int(rotary_dim).constexpr_int(rotary_dim / 2)
      .constexpr_int(std::bit_ceil(static_cast<std::uint64_t>(dim)));
  return args;
}

std::pair<at::Tensor, at::Tensor> fused_norm_rope_stacked(
    const PackageKernels& kernels, const at::Tensor& kv, const at::Tensor& norm,
    const at::Tensor& eps, const at::Tensor& table, const at::Tensor& positions,
    std::int64_t heads, std::int64_t dim, std::int64_t rotary_dim,
    at::Tensor k, at::Tensor v) {
  if (kv.dim() != 3)
    throw std::invalid_argument("Invalid stacked fused KV projection shape: expected [total_ctx,n_layers,kv_size*2]");
  const auto tokens = kv.size(0), layers = kv.size(1), kv_size = heads * dim;
  const std::vector<std::int64_t> shape{layers, tokens, heads, dim};
  if (!tokens) {
    auto empty = at::empty(shape, kv.options());
    return {empty, empty};
  }
  if (kv.size(2) != 2 * kv_size || rotary_dim <= 0 || rotary_dim > dim || rotary_dim % 2 ||
      norm.sizes() != at::IntArrayRef({layers, dim}) || eps.sizes() != at::IntArrayRef({layers}))
    throw std::invalid_argument("Invalid fused KV projection/norm/epsilon/rotary shape");
  if (!kv.is_cuda() || kv.get_device() != kernels.device_index())
    throw std::invalid_argument("Fused KV materialization requires the package's CUDA device");
  const c10::cuda::CUDAGuard guard(kv.device());
  auto pos = positions.to(kv.device(), at::kLong);
  if (!k.defined()) k = at::empty(shape, kv.options());
  if (!v.defined()) v = at::empty_like(k);
  for (const auto& out : {k, v})
    if (out.sizes() != at::IntArrayRef(shape) || out.device() != kv.device() || out.scalar_type() != kv.scalar_type())
      throw std::invalid_argument("Invalid output shape/device/dtype for fused KV materialization");
  TritonLaunchArgs args = fused_norm_rope_stacked_args(kv, norm, eps, table, pos, heads, dim,
                                                       rotary_dim, k, v);
  kernels.launch_triton(kNormRopeKernel, args, kNormRopeOptions,
      {static_cast<std::uint32_t>(tokens), static_cast<std::uint32_t>(heads), static_cast<std::uint32_t>(layers)},
      reinterpret_cast<CUstream>(c10::cuda::getCurrentCUDAStream(kv.get_device()).stream()));
  return {k, v};
}

FusedKVMaterializeHelper::FusedKVMaterializeHelper(const PackageKernels& kernels,
    std::span<const FusedKVMaterializeLayer> layers, std::shared_ptr<RotaryEmbedding> rotary,
    std::int64_t heads, std::int64_t dim, at::Device device,
    std::optional<std::int64_t> max_position_hint)
    : kernels_(kernels), rotary_(std::move(rotary)), num_kv_heads_(heads), head_dim_(dim),
      n_layers_(layers.size()), layer_out_dim_(2 * heads * dim),
      rotary_dim_(rotary_->options.rotary_dim), device_(device),
      reserved_rope_cache_len_(rotary_->cos_sin_cache.size(0)) {
  if (!rotary_->options.is_neox_style)
    throw std::invalid_argument("Only neox-style RoPE is supported for fused KV materialization");
  if (rotary_dim_ <= 0 || rotary_dim_ > dim)
    throw std::invalid_argument("Invalid fused KV rotary/head dim pair");
  if (max_position_hint) max_position_hint_ = std::max<std::int64_t>(*max_position_hint - 1, 0);
  std::vector<at::Tensor> weights, norms;
  std::vector<float> eps;
  for (const auto& layer : layers) {
    if (layer.num_kv_heads != heads || layer.head_dim != dim)
      throw std::invalid_argument("KV head geometry mismatch across layers for fused KV path");
    if (layer.rotary->options.rotary_dim != rotary_dim_ || !layer.rotary->options.is_neox_style)
      throw std::invalid_argument("RoPE config mismatch across layers for fused KV path");
    weights.push_back(layer.qkv_weight.slice(0, layer.q_size, layer.q_size + layer_out_dim_));
    norms.push_back(layer.k_norm_weight);
    eps.push_back(static_cast<float>(layer.eps));
  }
  flat_kv_weight_t_ = at::stack(weights).reshape({n_layers_ * layer_out_dim_, -1}).transpose(0, 1).contiguous();
  k_norm_weights_ = at::stack(norms).contiguous();
  eps_values_ = at::tensor(eps, at::TensorOptions().dtype(at::kFloat)).to(device_);
  if (max_position_hint_) ensure_rope_cache(*max_position_hint_);
}

at::Tensor FusedKVMaterializeHelper::ensure_rope_cache(std::int64_t max_position) {
  if (max_position + 1 > reserved_rope_cache_len_) {
    rotary_->ensure_cos_sin_cache_length(max_position);
    reserved_rope_cache_len_ = rotary_->cos_sin_cache.size(0);
  }
  if (max_position >= rotary_->cos_sin_cache.size(0))
    throw std::runtime_error("RoPE cos/sin cache is too short for fused KV materialization");
  return rotary_->cos_sin_cache.to(device_);
}

void FusedKVMaterializeHelper::ensure_workspace(std::int64_t tokens, at::ScalarType dtype) {
  if (workspace_capacity_ >= tokens && proj_workspace_.defined() &&
      proj_workspace_.scalar_type() == dtype && k_workspace_.defined() && v_workspace_.defined()) return;
  auto capacity = std::max<std::int64_t>(1, tokens);
  if (workspace_capacity_) capacity = std::max(capacity, workspace_capacity_ * 2);
  const auto options = at::TensorOptions().dtype(dtype).device(device_);
  proj_workspace_ = at::empty({capacity, n_layers_ * layer_out_dim_}, options);
  k_workspace_ = at::empty({n_layers_, capacity, num_kv_heads_, head_dim_}, options);
  v_workspace_ = at::empty_like(k_workspace_);
  workspace_capacity_ = capacity;
}

std::vector<std::string> fused_norm_rope_stacked_warmup_keys(at::ScalarType dtype,
    std::int64_t layers, std::int64_t heads, std::int64_t dim, std::int64_t rotary_dim,
    const at::Tensor& k_norm_weight, const at::Tensor& eps, const at::Tensor& table,
    std::int64_t max_tokens) {
  // The token count and, through the K/V layer stride, the workspace
  // capacity (any count at least the token count) are the launch's only
  // varying integer arguments.
  const auto row = heads * dim;
  const std::int64_t capacity_classes = row % 16 ? 16 : 1;
  std::set<std::string> keys;
  for (const auto tokens : triton_integer_class_values(max_tokens)) {
    const auto kv = triton_key_tensor(dtype, {tokens, layers, 2 * row});
    const auto pos = triton_key_tensor(at::kLong, {tokens});
    for (auto capacity = tokens; capacity < tokens + capacity_classes; ++capacity) {
      const auto out = triton_key_tensor(dtype, {layers, capacity, heads, dim}).slice(1, 0, tokens);
      keys.insert(fused_norm_rope_stacked_args(kv, k_norm_weight, eps, table, pos, heads, dim,
                                               rotary_dim, out, out).key(kNormRopeOptions));
    }
  }
  return {keys.begin(), keys.end()};
}

void FusedKVMaterializeHelper::prepare_kernels(std::int64_t max_tokens) {
  for (const auto& key : fused_norm_rope_stacked_warmup_keys(flat_kv_weight_t_.scalar_type(),
           n_layers_, num_kv_heads_, head_dim_, rotary_dim_, k_norm_weights_, eps_values_,
           rotary_->cos_sin_cache, max_tokens))
    kernels_.prepare_triton(kNormRopeKernel, key);
}

void FusedKVMaterializeHelper::materialize(at::Tensor hidden, at::Tensor positions, const WriteLayerKV& write) {
  const auto tokens = hidden.size(0);
  if (!tokens) return;
  if (positions.dim() != 1) positions = positions.reshape({-1});
  if (positions.numel() != tokens)
    throw std::invalid_argument("positions must match ctx_hidden token count for fused KV materialization");
  hidden = hidden.to(device_, flat_kv_weight_t_.scalar_type(), true);
  positions = positions.to(device_, at::kLong, true);
  // The worker always supplies a startup hint; the no-hint API reads the
  // maximum position back eagerly and therefore cannot be used during CUDA
  // graph capture.
  const auto maximum = max_position_hint_ ? *max_position_hint_ : positions.max().item<std::int64_t>();
  const auto table = ensure_rope_cache(maximum);
  ensure_workspace(tokens, hidden.scalar_type());
  auto projection = proj_workspace_.slice(0, 0, tokens);
  if (deterministic_inference()) {
    // The batch-invariant mm.out computes a persistent product and copies it.
    projection.copy_(batch_invariant::mm(hidden, flat_kv_weight_t_, &kernels_));
  } else if (mm_out_supported_) {
    try { at::mm_out(projection, hidden, flat_kv_weight_t_); }
    catch (const c10::Error&) {
      mm_out_supported_ = false;
      projection = at::mm(hidden, flat_kv_weight_t_);
    }
  } else projection = at::mm(hidden, flat_kv_weight_t_);
  const auto [k, v] = fused_norm_rope_stacked(kernels_,
      projection.view({tokens, n_layers_, layer_out_dim_}), k_norm_weights_, eps_values_,
      table, positions, num_kv_heads_, head_dim_, rotary_dim_,
      k_workspace_.slice(1, 0, tokens), v_workspace_.slice(1, 0, tokens));
  for (std::int64_t i = 0; i < n_layers_; ++i) write(i, k[i], v[i]);
}
}  // namespace qvac_grid
