#include "qvac_grid/layers/attention/gated_full_attention.h"
#include "qvac_grid/layers/attention/paged_attention_backend.h"
#include "qvac_grid/model_executor/forward_context.h"
#include "qvac_grid/layers/radix_attention.h"
#include "qvac_grid/model_loader/kv_cache_weight_loader.h"
#include "qvac_grid/model_executor/breakable_cuda_graph.h"
#include "qvac_grid/layers/norm/gemma_rms_norm.h"


#include <c10/cuda/CUDAStream.h>

#include <cmath>
#include <stdexcept>

namespace qvac_grid {
namespace {

CUstream current_stream(const at::Device& device) {
  return reinterpret_cast<CUstream>(
      c10::cuda::getCurrentCUDAStream(device.index()).stream());
}

std::int64_t next_power_of_2(std::int64_t x) {
  std::int64_t n = 1;
  while (n < x) n <<= 1;
  return n;
}

constexpr std::string_view kDefaultOptions = "{'debug': False, 'instrumentation_mode': ''}";

}  // namespace

GatedFullAttention::GatedFullAttention(ModelWeights& weights,
                                       const QuantizationConfig* quant_config,
                                       const std::string& prefix, FullAttentionConfig config,
                                       std::shared_ptr<const RotaryEmbedding> rope,
                                       const PackageKernels& kernels,
                                       const AutotuneTable& tuning, const at::Device& device,
                                       std::int64_t tp_rank, std::int64_t tp_size)
    : kernels_(kernels),
      config_(config),
      rope_(std::move(rope)),
      // Qwen3_5Attention: q_proj holds the query and its output gate.
      qkv_proj_(config.hidden_size, config.head_dim,
                config.num_heads * (config.output_gate ? 2 : 1), config.num_kv_heads,
                LinearOptions{.bias = false, .params_dtype = at::kBFloat16,
                              .quant_config = quant_config, .prefix = prefix + ".qkv_proj",
                              .device = device, .tp_group = {tp_rank, tp_size},
                              .kernels = &kernels, .tuning = &tuning}),
      o_proj_(config.num_heads * config.head_dim, config.hidden_size,
              LinearOptions{.bias = false, .params_dtype = at::kBFloat16,
                            .quant_config = quant_config, .prefix = prefix + ".o_proj",
                            .device = device, .tp_group = {tp_rank, tp_size},
                            .kernels = &kernels, .tuning = &tuning},
              /*input_is_parallel=*/true, /*reduce_results=*/false),
      q_norm_weight_(at::empty({config.head_dim}, at::TensorOptions().device(device).dtype(at::kBFloat16))),
      k_norm_weight_(at::empty_like(q_norm_weight_)) {
  weights.add(qkv_proj_, prefix + ".qkv_proj");
  weights.add(o_proj_, prefix + ".o_proj");
  q_shifted_norm_weight_ = register_shifted_norm_weight(weights, prefix + ".q_norm.weight", q_norm_weight_);
  k_shifted_norm_weight_ = register_shifted_norm_weight(weights, prefix + ".k_norm.weight", k_norm_weight_);
  rope_axis_map_ = rope_->axis_map.defined() ? rope_->axis_map :
      at::zeros({config.rotary_dim / 2}, at::TensorOptions().device(device).dtype(at::kLong));
  config_.num_heads /= tp_size;
  config_.num_kv_heads = std::max<std::int64_t>(1, config_.num_kv_heads / tp_size);
  if (!config_.output_gate)
    throw std::runtime_error("GatedFullAttention requires attn_output_gate");
  const auto f32 = at::TensorOptions().device(device).dtype(at::kFloat);
  k_scale_ = at::ones({}, f32);
  v_scale_ = at::ones({}, f32);
  register_kv_cache_scales(weights, prefix, quant_config, k_scale_, v_scale_);
  weights.after_loading.push_back([this] {
    const auto k = k_scale_.item<double>(), v = v_scale_.item<double>();
    k_scale_value_ = k; v_scale_value_ = v;
    sm_scale_ = std::pow(static_cast<double>(config_.head_dim), -0.5) * k;
  });
}

GatedFullAttention::Stages GatedFullAttention::forward_stages(
    const at::Tensor& hidden, const FullAttentionBatch& batch, const at::Tensor& k_cache,
    const at::Tensor& v_cache, bool retain_attention) const {
  const std::int64_t tokens = hidden.size(0);
  const std::int64_t heads = config_.num_heads, kv_heads = config_.num_kv_heads;
  const std::int64_t head_dim = config_.head_dim;
  const std::int64_t q_size = heads * head_dim, kv_size = kv_heads * head_dim;
  const auto device = hidden.device();
  Stages stages;
  const auto input_work = [&](const PiecewiseCudaGraph::Tensors& inputs) {
  const auto qkv = qkv_proj_.forward(inputs[0]);
  const at::Tensor q_gate = qkv.narrow(1, 0, 2 * q_size);
  const at::Tensor k = qkv.narrow(1, 2 * q_size, kv_size);
  at::Tensor v = qkv.narrow(1, 2 * q_size + kv_size, kv_size);

  // fused_qk_gemma_rmsnorm_rope_gate.
  at::Tensor q_out = at::empty({tokens, q_size}, qkv.options());
  at::Tensor k_out = at::empty({tokens, kv_size}, qkv.options());
  at::Tensor gate_out = at::empty({tokens, heads, head_dim}, qkv.options());
  {
    const std::int64_t rotary = config_.rotary_dim;
    TritonLaunchArgs args;
    args.pointer(q_gate).pointer(k).pointer(q_out).pointer(k_out).pointer(gate_out)
        .pointer(q_norm_weight_).pointer(k_norm_weight_).pointer(rope_->cos_sin_cache)
        .pointer(inputs[1]).pointer(rope_axis_map_)
        .integer(q_gate.stride(0)).integer(k.stride(0)).integer(q_out.stride(0))
        .integer(k_out.stride(0)).integer(gate_out.stride(0))
        .integer(rope_->cos_sin_cache.stride(0)).integer(inputs[1].stride(0))
        .constexpr_int(heads).constexpr_int(kv_heads).constexpr_int(head_dim)
        .constexpr_int(rotary).constexpr_int(rotary / 2)
        .constexpr_int(next_power_of_2(head_dim)).constexpr_int(next_power_of_2(rotary / 2))
        .constexpr_float(config_.rms_norm_eps)
        .constexpr_bool(false)            // FP16
        .constexpr_bool(rotary < head_dim)  // HAS_PASS
        .constexpr_bool(true)             // HAS_GATE
        .constexpr_bool(inputs[1].dim() == 2)  // MROPE: language-only uses scalar positions
        .constexpr_bool(true)             // ENABLE_PDL
        .constexpr_float(1.0)             // WEIGHT_SHIFT (default: Gemma 1 + w)
        .constexpr_bool(false);           // EXPLICIT_ROPE_FMA (default)
    kernels_.launch_triton("_fused_qk_rmsnorm_rope_gate_kernel", args, kDefaultOptions,
                           {static_cast<std::uint32_t>(tokens),
                            static_cast<std::uint32_t>(heads + kv_heads), 1},
                           current_stream(device));
  }

    return PiecewiseCudaGraph::Tensors{qkv, q_out, k_out, v, gate_out};
  };
  const bool graph = batch.piecewise_graph && !batch.decode && !BreakableCudaGraph::active();
  const auto projected = graph ? input_graph_.run({hidden, batch.positions}, input_work)
                               : input_work({hidden, batch.positions});
  stages.qkv = projected[0];
  const auto& qkv = projected[0];
  const auto& q_out = projected[1];
  const auto& k_out = projected[2];
  const auto& v = projected[3];
  const auto& gate_out = projected[4];

  // A breakable prefill graph runs the projections, norms and gates on the
  // padded token count; attention and the KV write (the graph break) see the
  // real rows only and leave zeros in the padding.
  // Allocate before the graph break, then let the eager backend fill
  // graph-pinned storage directly.
  at::Tensor out = at::empty({tokens, heads, head_dim}, q_out.options());
  (void)BreakableCudaGraph::eager({q_out, k_out, v, out},
      [this, &batch, k_cache, v_cache, tokens, heads, kv_heads, head_dim](const auto& inputs) {
  const auto& q_out = inputs[0];
  const auto& k_out = inputs[1];
  const auto& v = inputs[2];
  const auto& out = inputs[3];
  const std::int64_t real = batch.num_tokens > 0 ? std::min(batch.num_tokens, tokens) : tokens;

  ForwardBatch forward;
  forward.forward_mode = batch.decode ? ForwardMode::DECODE : batch.extend_mode;
  RadixAttention attention(heads, head_dim, std::pow(static_cast<double>(head_dim), -0.5),
                           kv_heads, layer_id_);
  PagedAttentionForwardArgs args;
  args.batch = &batch; args.kernels = &kernels_;
  args.key_cache = k_cache; args.value_cache = v_cache; args.output = out;
  args.k_scale = k_scale_; args.v_scale = v_scale_;
  args.k_scale_value = k_scale_value_; args.v_scale_value = v_scale_value_;
  args.sm_scale = sm_scale_;
  (void)attention.forward(q_out.view({tokens, heads, head_dim}).narrow(0, 0, real),
      k_out.view({tokens, kv_heads, head_dim}).narrow(0, 0, real),
      v.view({tokens, kv_heads, head_dim}).narrow(0, 0, real), forward, true, &args);
  return BreakableCudaGraph::Tensors{};
  });
  at::Tensor attention = out.view({tokens, q_size});
  // Fixture callers retain the pre-gate value; serving consumes it in place,
  // without copying the attention output on every layer.
  if (retain_attention) stages.attention = attention.clone();

  const auto output_work = [&](const PiecewiseCudaGraph::Tensors& inputs) {
    auto attention = inputs[0];
    const auto& gate_out = inputs[1];
  // fused_sigmoid_mul(attn_output, gate, inplace=True), flat [T, q_size].
  {
    const std::int64_t block_h = tokens < 1024 ? 1024 : 2048;
    const at::Tensor gate = gate_out.view({tokens, q_size});
    TritonLaunchArgs args;
    args.pointer(attention).pointer(attention).pointer(gate)
        .integer(q_size).integer(q_size)
        .constexpr_int(q_size).constexpr_int(q_size).constexpr_int(block_h)
        .none().none().constexpr_bool(false);  // q_ptr, s_ptr, QUANT (quant=False)
    kernels_.launch_triton("_fused_sigmoid_mul_kernel", args,
                           "{'num_warps': 4, 'debug': False, 'instrumentation_mode': ''}",
                           {static_cast<std::uint32_t>(tokens),
                            static_cast<std::uint32_t>((q_size + block_h - 1) / block_h), 1},
                           current_stream(device));
  }
    return PiecewiseCudaGraph::Tensors{attention, o_proj_.forward(attention)};
  };
  const auto output = graph ? output_graph_.run({attention, gate_out}, output_work)
                            : output_work({attention, gate_out});
  stages.gated = output[0];
  stages.output = output[1];
  return stages;
}

at::Tensor GatedFullAttention::forward(const at::Tensor& hidden, const FullAttentionBatch& batch,
                                       const at::Tensor& k_cache,
                                       const at::Tensor& v_cache) const {
  return forward_stages(hidden, batch, k_cache, v_cache, false).output;
}

}  // namespace qvac_grid
