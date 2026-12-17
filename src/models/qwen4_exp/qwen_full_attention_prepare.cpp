#include "qvac_grid/models/qwen4_exp/qwen_full_attention_prepare.h"
#include "qvac_grid/models/qwen4_exp/qwen_positions.h"

#include "qvac_grid/kernels/batch_invariant_ops.h"
#include "qvac_grid/layers/rotary_embedding.h"
#include "qvac_grid/model_executor/debug_tensor_dump.h"
#include "qvac_grid/models/qwen4_exp/qwen_package_kernels.h"
#include "qvac_grid/kernels/triton_specialization.h"

#include <c10/cuda/CUDAStream.h>

#include <cmath>
#include <stdexcept>
#include <utility>
#include <vector>

namespace qvac_grid {
namespace {

std::int64_t next_power_of_2(std::int64_t value) {
  std::int64_t power = 1;
  while (power < value) power <<= 1;
  return power;
}

std::shared_ptr<RotaryEmbedding> make_rope(const QwenModelConfig &config,
                                          const at::Device& device,
                                          std::int64_t max_positions) {
  json::Value::Array sections;
  for (auto section : config.mrope_section) sections.emplace_back(section);
  return get_rope({.head_size = config.head_dim,
      .rotary_dim = static_cast<std::int64_t>(config.head_dim * config.partial_rotary_factor),
      .max_position = max_positions, .base = config.rope_theta,
      .rope_scaling = json::Value(json::Value::Object{{"rope_type", json::Value(std::string("default"))},
          {"mrope_section", json::Value(std::move(sections))},
          {"mrope_interleaved", json::Value(config.mrope_interleaved)}}),
      .dtype = at::kFloat, .device = device});
}

}  // namespace

QwenFullAttentionPrepare::QwenFullAttentionPrepare(
    TorchCheckpoint &checkpoint, const QwenModelConfig &config, std::string prefix, const at::Device &device,
    std::int64_t tensor_parallel_rank, std::int64_t tensor_parallel_size,
    std::int64_t max_positions, ModelWeights *weights)
    : hidden_size_(config.hidden_size), head_dim_(config.head_dim),
      rotary_dim_(static_cast<std::int64_t>(config.head_dim * config.partial_rotary_factor)),
      rms_norm_eps_(config.rms_norm_eps), device_(device), tp_rank_(tensor_parallel_rank),
      tp_size_(tensor_parallel_size),
      query_heads_(config.num_attention_heads / tp_size_),
      kv_heads_(
          std::max<std::int64_t>(1, config.num_key_value_heads / tp_size_)) {
  dump_prefix_ = prefix;
  for (const char *part : {"language_model.", "self_attn."})
    if (const auto at = dump_prefix_.find(part); at != std::string::npos)
      dump_prefix_.erase(at, std::string(part).size());
  if (!device_.is_cuda() || tensor_parallel_size <= 0 ||
      config.num_attention_heads % tensor_parallel_size != 0 ||
      tp_rank_ < 0 ||
      tp_rank_ >= tensor_parallel_size || max_positions <= 0) {
    throw std::invalid_argument(
        "Qwen4Exp attention preparation requires CUDA and a valid rank");
  }
  LinearOptions options{.bias = false, .prefix = prefix + "qkv_proj",
      .device = device_, .tp_group = {tp_rank_, tp_size_},
      .kernels = &qwen_package_kernels(device_.index())};
  qkv_proj_ = qwen_load_linear(checkpoint, std::make_shared<QKVParallelLinear>(
      hidden_size_, head_dim_, 2 * config.num_attention_heads,
      config.num_key_value_heads, options), weights,
      {{prefix + "q_proj", std::string("q")},
       {prefix + "k_proj", std::string("k")},
       {prefix + "v_proj", std::string("v")}});
  q_norm_weight_ = qwen_weight_parameter(checkpoint, prefix + "q_norm.weight",
                                         device_, weights);
  k_norm_weight_ = qwen_weight_parameter(checkpoint, prefix + "k_norm.weight",
                                         device_, weights);
  const auto rope = make_rope(config, device_, max_positions);
  cos_sin_cache_ = rope->cos_sin_cache;
  mrope_axis_map_ = rope->axis_map;
  if (qkv_proj_->param("weight").data.sizes() !=
          at::IntArrayRef(
              {(2 * query_heads_ + 2 * kv_heads_) * head_dim_, hidden_size_}) ||
      q_norm_weight_.sizes() != at::IntArrayRef({head_dim_}) ||
      k_norm_weight_.sizes() != at::IntArrayRef({head_dim_})) {
    throw std::runtime_error("invalid Qwen full-attention checkpoint layout");
  }
  // The stacked_params_mapping ("qkv_proj", "q_proj"/"k_proj"/"v_proj")
  // layout: [q+gate | k | v] rows of this rank.
  kernels_ = &qwen_package_kernels(device_.index());
  pdl_supported_ = qwen_is_arch_support_pdl(device_.index());
}

QwenPreparedQkv QwenFullAttentionPrepare::projected_inputs(
    const at::Tensor& hidden_states) const {
  // forward_prepare_cuda_fused: one qkv_proj GEMM, then strided split views
  // (the fused norm/RoPE kernel and the KV store take row strides).
  const at::Tensor qkv =
      qkv_proj_->forward(hidden_states);
  if (debug_tensor_dump_enabled())
    debug_tensor_dump(dump_prefix_ + "qkv_proj", qkv);
  const std::int64_t q_gate_width = 2 * query_heads_ * head_dim_;
  const std::int64_t kv_width = kv_heads_ * head_dim_;
  return {qkv.narrow(1, 0, q_gate_width), qkv.narrow(1, q_gate_width, kv_width),
          qkv.narrow(1, q_gate_width + kv_width, kv_width), at::Tensor()};
}

QwenPreparedQkv QwenFullAttentionPrepare::forward(
    const at::Tensor& hidden_states,
    const at::Tensor& positions) {
  if (hidden_states.dim() != 2 || hidden_states.size(1) != hidden_size_ ||
      hidden_states.device() != device_ ||
      hidden_states.scalar_type() != at::kBFloat16 || !qwen_valid_positions(positions) || positions.size(1) != hidden_states.size(0) ||
      positions.device() != device_ || positions.scalar_type() != at::kLong) {
    throw std::invalid_argument("invalid Qwen attention-prepare inputs");
  }
  QwenPreparedQkv projected = projected_inputs(hidden_states);
  // The kernel reads the three M-RoPE axes through the lane map.
  const at::Tensor rope_positions = qwen_rope_positions(positions);
  at::Tensor query = at::empty(
      {hidden_states.size(0), query_heads_ * head_dim_}, projected.query.options());
  at::Tensor key = at::empty_like(projected.key);
  at::Tensor gate = at::empty(
      {hidden_states.size(0), query_heads_, head_dim_}, projected.query.options());

  // fused_qk_gemma_rmsnorm_rope_gate: grid (tokens, num_q_heads +
  // num_kv_heads), no launch options (the key records only Triton's debug and
  // instrumentation_mode; the compile uses the default num_warps=4).
  const std::int64_t half_rotary = rotary_dim_ / 2;
  TritonLaunchArgs args;
  args.pointer(projected.query).pointer(projected.key).pointer(query)
      .pointer(key).pointer(gate).pointer(q_norm_weight_).pointer(k_norm_weight_)
      .pointer(cos_sin_cache_).pointer(rope_positions).pointer(mrope_axis_map_)
      .integer(projected.query.stride(0)).integer(projected.key.stride(0))
      .integer(query.stride(0)).integer(key.stride(0)).integer(gate.stride(0))
      .integer(cos_sin_cache_.stride(0)).integer(rope_positions.stride(0))
      .constexpr_int(query_heads_)                       // NUM_Q_HEADS
      .constexpr_int(kv_heads_)                          // NUM_KV_HEADS
      .constexpr_int(head_dim_)                           // HEAD_DIM
      .constexpr_int(rotary_dim_)                         // ROTARY_DIM
      .constexpr_int(half_rotary)                        // HALF_ROTARY
      .constexpr_int(next_power_of_2(head_dim_))          // HEAD_BLOCK
      .constexpr_int(next_power_of_2(half_rotary))       // ROT_HALF_BLOCK
      .constexpr_float(rms_norm_eps_)                      // EPS
      .constexpr_bool(projected.query.scalar_type() == at::kHalf)  // FP16
      .constexpr_bool(rotary_dim_ < head_dim_)             // HAS_PASS
      .constexpr_bool(true)                              // HAS_GATE
      .constexpr_bool(true)                              // MROPE
      .constexpr_bool(pdl_supported_)                    // ENABLE_PDL
      .constexpr_float(1.0)                              // WEIGHT_SHIFT (default)
      .constexpr_bool(false);                            // EXPLICIT_ROPE_FMA (default)
  const auto stream = c10::cuda::getCurrentCUDAStream(device_.index());
  kernels_->launch_triton(
          "_fused_qk_rmsnorm_rope_gate_kernel", args,
          "{'debug': False, 'instrumentation_mode': ''}",
          {static_cast<std::uint32_t>(hidden_states.size(0)),
           static_cast<std::uint32_t>(query_heads_ + kv_heads_), 1},
          reinterpret_cast<CUstream>(stream.stream()));
  return {query, key, projected.value, gate};
}

at::Tensor QwenFullAttentionPrepare::gemma_norm(
    const at::Tensor& input,
    const at::Tensor& weight) const {
  const at::Tensor as_float = input.to(at::kFloat);
  return (as_float * at::rsqrt(batch_invariant::mean(as_float.square(), {-1}, true, kernels_) + rms_norm_eps_) *
          (1.0 + weight.to(at::kFloat)))
      .to(input.scalar_type());
}

void QwenFullAttentionPrepare::apply_reference_rope(
    at::Tensor& tensor,
    const at::Tensor& positions) const {
  at::Tensor heads = tensor.view({tensor.size(0), -1, head_dim_});
  at::Tensor first = heads.narrow(2, 0, rotary_dim_ / 2).to(at::kFloat);
  at::Tensor second =
      heads.narrow(2, rotary_dim_ / 2, rotary_dim_ / 2).to(at::kFloat);
  // Each rotary lane reads the position of its M-RoPE axis (the lane map).
  const std::int64_t half = rotary_dim_ / 2;
  const std::int64_t rows = positions.size(1);
  const at::Tensor lane_positions = qwen_rope_positions(positions)
      .transpose(0, 1).index_select(1, mrope_axis_map_.to(at::kLong));
  const at::Tensor lanes = at::arange(half, lane_positions.options());
  const at::Tensor flat_cache = cos_sin_cache_.reshape({-1});
  const at::Tensor cosine_index = lane_positions * rotary_dim_ + lanes;
  const at::Tensor cosine =
      flat_cache.index_select(0, cosine_index.reshape({-1})).view({rows, 1, half});
  const at::Tensor sine =
      flat_cache.index_select(0, (cosine_index + half).reshape({-1})).view({rows, 1, half});
  const at::Tensor rotated_first = first * cosine - second * sine;
  const at::Tensor rotated_second = second * cosine + first * sine;
  heads.narrow(2, 0, rotary_dim_ / 2).copy_(
      rotated_first.to(tensor.scalar_type()));
  heads.narrow(2, rotary_dim_ / 2, rotary_dim_ / 2).copy_(
      rotated_second.to(tensor.scalar_type()));
}

QwenPreparedQkv QwenFullAttentionPrepare::forward_reference(
    const at::Tensor& hidden_states,
    const at::Tensor& positions) {
  QwenPreparedQkv projected = projected_inputs(hidden_states);
  at::Tensor qg = projected.query.view(
      {hidden_states.size(0), query_heads_, 2 * head_dim_});
  at::Tensor query = qg.narrow(2, 0, head_dim_).contiguous();
  at::Tensor gate = qg.narrow(2, head_dim_, head_dim_).contiguous();
  query = gemma_norm(query.view({-1, head_dim_}), q_norm_weight_)
              .view({hidden_states.size(0), query_heads_, head_dim_});
  at::Tensor key = gemma_norm(
      projected.key.reshape({-1, head_dim_}), k_norm_weight_);
  apply_reference_rope(query, positions);
  apply_reference_rope(key, positions);
  return {
      query.flatten(1),
      key,
      projected.value,
      gate,
  };
}

}  // namespace qvac_grid
