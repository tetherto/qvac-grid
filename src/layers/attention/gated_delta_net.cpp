#include "qvac_grid/layers/attention/gated_delta_net.h"
#include "qvac_grid/layers/attention/gdn_attn_backend.h"
#include "qvac_grid/layers/radix_attention.h"
#include "qvac_grid/model_executor/runtime_options.h"

namespace qvac_grid {

GatedDeltaNet::GatedDeltaNet(ModelWeights& weights, const QuantizationConfig* quant_config,
    const std::string& prefix, std::int64_t pool_layer, GatedDeltaConfig config,
    const PackageKernels& kernels, const AutotuneTable& tuning,
    const at::Device& device, std::int64_t tp_rank, std::int64_t tp_size, LinearAttnBackends backends)
    : GatedDeltaLayer(weights, quant_config, prefix, std::move(config),
                           &kernels, &tuning, device, tp_rank, tp_size, true),
      kernels_(kernels), dispatcher_(kernels, std::move(backends),
          GDNKernelConfig{device, config_.num_key_heads, config_.num_value_heads,
                          config_.key_dim, config_.value_dim}), tuning_(tuning), pool_layer_(pool_layer) {

}

GDNLayerState GatedDeltaNet::layer_state(MambaStatePool& pool,
                                         bool target_verify) const {
  GDNLayerState state{pool.gdn_convolution_state(pool_layer_),
                      pool.gdn_temporal_state(pool_layer_)};
  if (target_verify) {
    state.intermediate_convolution = pool.gdn_intermediate_convolution_windows(pool_layer_);
    // ReplaySSM spec-verify: the request ring replaces the per-draft states;
    // the lossless tuple verify: the (u, k, g) rows replace them.
    if (pool.replayssm_spec_reserved())
      state.replay = pool.replayssm_spec_ring(pool_layer_);
    else if (pool.verify_tuples_reserved())
      state.tuples = pool.gdn_verify_tuples(pool_layer_);
    else
      state.intermediate_temporal = pool.gdn_intermediate_temporal(pool_layer_);
  }
  return state;
}

GatedDeltaNet::Stages GatedDeltaNet::forward_stages(const at::Tensor& hidden,
    const GatedDeltaBatch& batch, MambaStatePool& pool) const {
  std::function<GDNCoreOutput(const at::Tensor&, const at::Tensor&)> backend;
  if (batch.backend) {
    backend = [this, &batch, &pool](const at::Tensor& q, const at::Tensor& ba) {
      ForwardBatch forward;
      forward.forward_mode = batch.target_verify ? ForwardMode::TARGET_VERIFY :
          batch.decode ? ForwardMode::DECODE : ForwardMode::EXTEND;
      RadixAttention layer(config_.num_key_heads, config_.key_dim, 1.0,
                           config_.num_key_heads, layer_id_, config_.value_dim);
      at::Tensor z;
      GDNForwardArgs args(*this, batch, pool, ba, z);
      auto result = layer.forward(q, {}, {}, forward, true, &args);
      return GDNCoreOutput{result, z};
    };
  }
  return GatedDeltaLayer::forward_stages(hidden, batch,
      layer_state(pool, batch.target_verify), dispatcher_, &tuning_,
      {.core = {.strided_verify_qkv = true},
       .output = {.rows_per_block = deterministic_inference() ? 4 : 0},
       .flatten_decode_gate = true}, std::move(backend));
}

at::Tensor GatedDeltaNet::forward(const at::Tensor& hidden, const GatedDeltaBatch& batch,
                                  MambaStatePool& pool) const {
  return forward_stages(hidden, batch, pool).output;
}

}  // namespace qvac_grid
