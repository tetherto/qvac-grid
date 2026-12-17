#include "qvac_grid/layers/radix_attention.h"
#include "qvac_grid/layers/attention/attention_graph_utils.h"
#include "qvac_grid/model_executor/breakable_cuda_graph.h"
#include "qvac_grid/model_executor/forward_context.h"
#include "qvac_grid/model_loader/model_weights.h"

#include <c10/cuda/CUDAGraphsC10Utils.h>

namespace qvac_grid {

void BaseKVCacheMethod::create_weights(RadixAttention& layer, at::Device device) const {
  const auto options = at::TensorOptions().device(device).dtype(at::kFloat);
  layer.k_scale = at::full({}, -1.0, options);
  layer.v_scale = at::full({}, -1.0, options);
}

void BaseKVCacheMethod::process_weights_after_loading(RadixAttention& layer) const {
  auto k = layer.k_scale.item<float>(), v = layer.v_scale.item<float>();
  if (k <= 0 && v <= 0) k = v = 1;
  else if (!(k > 0 && v > 0)) {
    if (!(k > 0)) throw std::invalid_argument("KV cache single scale must be loaded as k_scale");
    k = v = std::max(k, v);
  }
  layer.k_scale.fill_(k); layer.v_scale.fill_(v);
  layer.k_scale_float = k; layer.v_scale_float = v;
}

void RadixAttention::initialize_quantization(ModelWeights& weights,
    const QuantizationConfig* config, const std::string& prefix, at::Device device) {
  if (!config) return;
  if (quant_method) throw std::logic_error("RadixAttention quantization initialized twice");
  quant_method = config->get_quant_method(*this, prefix);
  if (!quant_method) return;
  quant_method->create_weights(*this, device);
  weights.add(prefix + ".k_scale", k_scale, {}, false);
  weights.add(prefix + ".v_scale", v_scale, {}, false);
  weights.after_loading.push_back([this] { quant_method->process_weights_after_loading(*this); });
}

RadixAttention::RadixAttention(std::int64_t heads, std::int64_t dim, double scale,
    std::int64_t kv_heads, std::int64_t id, std::int64_t value_dim)
    : tp_q_head_num(heads), tp_k_head_num(kv_heads), tp_v_head_num(kv_heads),
      head_dim(dim), qk_head_dim(dim), v_head_dim(value_dim == -1 ? dim : value_dim),
      layer_id(id), scaling(scale) {
  if (heads <= 0 || kv_heads <= 0 || dim <= 0 || v_head_dim <= 0)
    throw std::invalid_argument("RadixAttention requires positive head dimensions");
}

at::Tensor RadixAttention::forward(const at::Tensor& q, const at::Tensor& k,
    const at::Tensor& v, ForwardBatch& batch, bool save_kv_cache,
    const AttentionForwardArgs* args, std::optional<std::int64_t> key_value_num_tokens) const {
  if (k.defined() && !v.defined())
    throw std::invalid_argument("RadixAttention received K without V");
  const auto key = k.defined()
      ? k.view({-1, tp_k_head_num, args && args->has_k_rope() ? v_head_dim : qk_head_dim}) : k;
  const auto value = k.defined() ? v.view({-1, tp_v_head_num, v_head_dim}) : v;
  auto real = args && args->trims_padded_rows()
      ? std::nullopt : padded_extend_real_tokens(q.size(0), batch);
  // Graph attention keeps its own padded-row path.
  // Host tensors are never captured; only CUDA inputs query the stream.
  if (real && (BreakableCudaGraph::active() || (q.is_cuda() &&
      c10::cuda::currentStreamCaptureStatusMayInitCtx() != c10::cuda::CaptureStatus::None)))
    real.reset();
  if (!real)
    return get_attn_backend().forward(q, key, value, *this, batch, save_kv_cache, args);
  // Attention on the real rows only: real queries, the cache locations and
  // positions they write, and K/V/per-row operands sharing their rows.
  const auto rows = q.size(0);
  const auto keys = [&](const at::Tensor& t) {
    return !t.defined() || key_value_num_tokens || is_cross_attention || t.size(0) != rows
        ? t : t.narrow(0, 0, *real);
  };
  const auto narrowed = args ? args->with_real_rows(*real) : nullptr;
  at::Tensor output;
  {
    const AttentionRealRowsScope scope(batch, *real);
    output = get_attn_backend().forward(q.narrow(0, 0, *real), keys(key), keys(value),
        *this, batch, save_kv_cache, narrowed.get());
  }
  return output.size(0) == *real ? pad_with_zero_rows(output, rows) : output;
}

}  // namespace qvac_grid
