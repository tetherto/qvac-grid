#pragma once

#include "qvac_grid/layers/linear/dense_gated_mlp.h"
#include "qvac_grid/layers/attention/gated_delta_net.h"
#include "qvac_grid/layers/attention/gated_full_attention.h"
#include "qvac_grid/layers/norm/gemma_rms_norm.h"
#include "qvac_grid/models/qwen3_5/qwen3_5_config.h"

#include <stdexcept>
#include <type_traits>
#include <utility>

namespace qvac_grid {

// Common dense decoder state and LayerCommunicator operations. The target
// and MTP construct the same attention decoder.
class Qwen3_5DecoderLayer {
 public:
  virtual ~Qwen3_5DecoderLayer() = default;
  bool full_attention = false;
  bool is_layer_to_capture = false;
  std::int64_t index = 0;  // within its attention kind
  std::unique_ptr<GemmaRmsNorm> input_norm;
  std::unique_ptr<GemmaRmsNorm> post_attention_norm;
  std::unique_ptr<DenseGatedMlp> mlp;
  mutable PiecewiseCudaGraph norm_graph, mlp_graph, mlp_only_graph;
  void prepare(at::Tensor& hidden, at::Tensor& residual, bool graph) const;
  void finish(at::Tensor& hidden, at::Tensor& residual, bool graph) const;
  void mlp_forward(at::Tensor& hidden, bool graph) const;

 protected:
  void initialize_dense(ModelWeights& weights, const QuantizationConfig* quantization,
      const std::string& prefix, const Qwen3_5TextConfig& config,
      const PackageKernels& kernels, const AutotuneTable& tuning,
      const at::Device& device, std::int64_t tp_rank, std::int64_t tp_size);
};

// C++ type parameters retain the current attention batch adapters. Qwen4Exp
// supplies its HC/MoE extension instead of allocating unused dense modules.
template <class Attention = GatedFullAttention, class Extension = Qwen3_5DecoderLayer>
class Qwen3_5AttentionDecoderLayer : public Extension {
 public:
  Qwen3_5AttentionDecoderLayer(ModelWeights& weights,
      const QuantizationConfig* quantization, const std::string& prefix,
      const Qwen3_5TextConfig& config, std::shared_ptr<const RotaryEmbedding> rope,
      const PackageKernels& kernels, const AutotuneTable& tuning,
      const at::Device& device, std::int64_t tp_rank = 0, std::int64_t tp_size = 1)
      requires (std::is_same_v<Attention, GatedFullAttention> &&
                std::is_same_v<Extension, Qwen3_5DecoderLayer>);
  explicit Qwen3_5AttentionDecoderLayer(std::unique_ptr<Attention> attention)
      requires (!std::is_same_v<Extension, Qwen3_5DecoderLayer>)
      : self_attn(std::move(attention)) {
    if (!self_attn) throw std::invalid_argument("attention decoder requires attention");
  }
  std::unique_ptr<Attention> self_attn;
};

template <class Attention = GatedDeltaNet, class Extension = Qwen3_5DecoderLayer>
class Qwen3_5LinearDecoderLayer : public Extension {
 public:
  Qwen3_5LinearDecoderLayer(ModelWeights& weights,
      const QuantizationConfig* quantization, const std::string& prefix,
      const Qwen3_5TextConfig& config, std::int64_t state_layer_index,
      const PackageKernels& kernels, const AutotuneTable& tuning,
      const at::Device& device, std::int64_t tp_rank = 0, std::int64_t tp_size = 1,
      LinearAttnBackends linear_backends = {})
      requires (std::is_same_v<Attention, GatedDeltaNet> &&
                std::is_same_v<Extension, Qwen3_5DecoderLayer>);
  explicit Qwen3_5LinearDecoderLayer(std::unique_ptr<Attention> attention)
      requires (!std::is_same_v<Extension, Qwen3_5DecoderLayer>)
      : linear_attn(std::move(attention)) {
    if (!linear_attn) throw std::invalid_argument("linear decoder requires attention");
  }
  std::unique_ptr<Attention> linear_attn;
};

// Declare the checkpoint-backed specializations before callers use them.
template <>
Qwen3_5AttentionDecoderLayer<>::Qwen3_5AttentionDecoderLayer(ModelWeights& weights,
    const QuantizationConfig* quantization, const std::string& prefix,
    const Qwen3_5TextConfig& config, std::shared_ptr<const RotaryEmbedding> rope,
    const PackageKernels& kernels, const AutotuneTable& tuning,
    const at::Device& device, std::int64_t tp_rank, std::int64_t tp_size);

template <>
Qwen3_5LinearDecoderLayer<>::Qwen3_5LinearDecoderLayer(ModelWeights& weights,
    const QuantizationConfig* quantization, const std::string& prefix,
    const Qwen3_5TextConfig& config, std::int64_t state_layer_index,
    const PackageKernels& kernels, const AutotuneTable& tuning,
    const at::Device& device, std::int64_t tp_rank, std::int64_t tp_size,
    LinearAttnBackends linear_backends);

}  // namespace qvac_grid
