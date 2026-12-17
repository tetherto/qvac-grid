#include "qvac_grid/models/qwen3_5/qwen3_5_decoder_layer.h"

namespace qvac_grid {

void Qwen3_5DecoderLayer::initialize_dense(ModelWeights& weights,
    const QuantizationConfig* quantization, const std::string& prefix,
    const Qwen3_5TextConfig& config, const PackageKernels& kernels,
    const AutotuneTable& tuning, const at::Device& device,
    std::int64_t tp_rank, std::int64_t tp_size) {
  input_norm = std::make_unique<GemmaRmsNorm>(weights,
      prefix + ".input_layernorm.weight", config.hidden_size,
      config.rms_norm_eps, kernels, device);
  post_attention_norm = std::make_unique<GemmaRmsNorm>(weights,
      prefix + ".post_attention_layernorm.weight", config.hidden_size,
      config.rms_norm_eps, kernels, device);
  // SiLU/FP4-quant fusion on linear-attention layers only.
  mlp = std::make_unique<DenseGatedMlp>(weights, quantization, prefix + ".mlp",
      config.hidden_size, config.intermediate_size, !full_attention,
      kernels, tuning, device, tp_rank, tp_size);
}

template <>
Qwen3_5AttentionDecoderLayer<>::Qwen3_5AttentionDecoderLayer(ModelWeights& weights,
    const QuantizationConfig* quantization, const std::string& prefix,
    const Qwen3_5TextConfig& config, std::shared_ptr<const RotaryEmbedding> rope,
    const PackageKernels& kernels, const AutotuneTable& tuning,
    const at::Device& device, std::int64_t tp_rank, std::int64_t tp_size) {
  full_attention = true;
  const FullAttentionConfig attention{config.num_attention_heads,
      config.num_key_value_heads, config.head_dim, config.rotary_dim(),
      config.rms_norm_eps, config.attn_output_gate, config.hidden_size};
  self_attn = std::make_unique<GatedFullAttention>(weights, quantization,
      prefix + ".self_attn", attention, std::move(rope), kernels, tuning,
      device, tp_rank, tp_size);
  initialize_dense(weights, quantization, prefix, config, kernels, tuning,
                   device, tp_rank, tp_size);
}

template <>
Qwen3_5LinearDecoderLayer<>::Qwen3_5LinearDecoderLayer(ModelWeights& weights,
    const QuantizationConfig* quantization, const std::string& prefix,
    const Qwen3_5TextConfig& config, std::int64_t state_layer_index,
    const PackageKernels& kernels, const AutotuneTable& tuning,
    const at::Device& device, std::int64_t tp_rank, std::int64_t tp_size,
    LinearAttnBackends linear_backends) {
  index = state_layer_index;
  const GatedDeltaConfig linear{config.linear_num_key_heads,
      config.linear_num_value_heads, config.linear_key_head_dim,
      config.linear_value_head_dim, config.linear_conv_kernel_dim,
      config.rms_norm_eps, config.output_gate_type.value_or("swish"),
      config.hidden_size};
  linear_attn = std::make_unique<GatedDeltaNet>(weights, quantization,
      prefix + ".linear_attn", index, linear, kernels, tuning, device,
      tp_rank, tp_size, linear_backends);
  initialize_dense(weights, quantization, prefix, config, kernels, tuning,
                   device, tp_rank, tp_size);
}

void Qwen3_5DecoderLayer::prepare(at::Tensor& hidden, at::Tensor& residual, bool graph) const {
  const bool first = !residual.defined();
  if (graph) {
    const auto result = norm_graph.run(first ? PiecewiseCudaGraph::Tensors{hidden}
                                            : PiecewiseCudaGraph::Tensors{hidden, residual},
        [&](const auto& inputs) {
          auto h = inputs[0];
          auto r = first ? h : inputs[1];
          if (first) h = input_norm->forward(h);
          else input_norm->forward_residual(h, r);
          return PiecewiseCudaGraph::Tensors{h, r};
        });
    hidden = result[0]; residual = result[1];
  } else if (first) {
    residual = hidden;
    hidden = input_norm->forward(hidden);
  } else input_norm->forward_residual(hidden, residual);
}

void Qwen3_5DecoderLayer::finish(at::Tensor& hidden, at::Tensor& residual, bool graph) const {
  if (graph) {
    const auto result = mlp_graph.run({hidden, residual}, [&](const auto& inputs) {
      auto h = inputs[0], r = inputs[1];
      post_attention_norm->forward_residual(h, r);
      return PiecewiseCudaGraph::Tensors{mlp->forward(h), r};
    });
    hidden = result[0]; residual = result[1];
  } else {
    post_attention_norm->forward_residual(hidden, residual);
    hidden = mlp->forward(hidden);
  }
}

void Qwen3_5DecoderLayer::mlp_forward(at::Tensor& hidden, bool graph) const {
  if (graph)
    hidden = mlp_only_graph.run({hidden}, [&](const auto& inputs) {
      return PiecewiseCudaGraph::Tensors{mlp->forward(inputs[0])};
    })[0];
  else
    hidden = mlp->forward(hidden);
}

}  // namespace qvac_grid
