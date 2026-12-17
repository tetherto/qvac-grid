#pragma once

#include "qvac_grid/layers/attention/attention_backend.h"
#include "qvac_grid/layers/quantization/quantization_config.h"

namespace qvac_grid {
class ModelWeights;

enum class AttentionType { DECODER, DECODER_BIDIRECTIONAL, ENCODER_ONLY };

// Layer descriptor and forward dispatch, independent of the backend. Weights
// (including quantized KV scales) remain owned by the model's layer.
class RadixAttention {
 public:
  RadixAttention(std::int64_t num_heads, std::int64_t head_dim, double scaling,
                 std::int64_t num_kv_heads, std::int64_t layer_id,
                 std::int64_t v_head_dim = -1);
  void initialize_quantization(ModelWeights& weights,
      const QuantizationConfig* config, const std::string& prefix, at::Device device);
  // key_value_num_tokens: K/V own their rows (e.g. a cached prefix), so
  // MLP-padded real-row narrowing leaves them whole.
  at::Tensor forward(const at::Tensor& q, const at::Tensor& k,
      const at::Tensor& v, ForwardBatch& batch, bool save_kv_cache = true,
      const AttentionForwardArgs* args = nullptr,
      std::optional<std::int64_t> key_value_num_tokens = std::nullopt) const;

  std::int64_t tp_q_head_num, tp_k_head_num, tp_v_head_num;
  std::int64_t head_dim, qk_head_dim, v_head_dim, layer_id;
  double scaling, logit_cap = 0.0;
  std::int64_t sliding_window_size = -1;
  bool is_cross_attention = false;
  AttentionType attn_type = AttentionType::DECODER;
  std::string pos_encoding_mode = "NONE", logit_capping_method = "tanh";
  at::Tensor k_scale, v_scale;
  std::optional<double> k_scale_float, v_scale_float;
  std::shared_ptr<BaseKVCacheMethod> quant_method;
};

}  // namespace qvac_grid
