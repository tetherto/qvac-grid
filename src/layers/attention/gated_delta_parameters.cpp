#include "qvac_grid/layers/attention/gated_delta_parameters.h"
#include "qvac_grid/model_loader/gdn_weight_loader.h"
#include "qvac_grid/model_loader/packed_weight_loader.h"

namespace qvac_grid {
namespace {

LinearOptions gdn_options(const QuantizationConfig* quant_config, std::string prefix,
                          const PackageKernels* kernels, const AutotuneTable* tuning,
                          const at::Device& device, std::int64_t tp_rank, std::int64_t tp_size) {
  return LinearOptions{.bias = false,
                       .params_dtype = at::kBFloat16,
                       .quant_config = quant_config,
                       .prefix = std::move(prefix),
                       .device = device,
                       .tp_group = {tp_rank, tp_size},
                       .kernels = kernels,
                       .tuning = tuning};
}


}  // namespace

GatedDeltaParameters::GatedDeltaParameters(ModelWeights& weights, const QuantizationConfig* quant_config,
                             const std::string& prefix,
                             GatedDeltaConfig config, const PackageKernels* kernels,
                             const AutotuneTable* tuning, const at::Device& device, std::int64_t tp_rank, std::int64_t tp_size)
    : config_([&] { config.validate(tp_rank, tp_size); return std::move(config); }()),
      in_proj_qkvz_(config_.hidden_size,
                    {config_.num_key_heads * config_.key_dim, config_.num_key_heads * config_.key_dim,
                     config_.num_value_heads * config_.value_dim,
                     config_.num_value_heads * config_.value_dim},
                    gdn_options(quant_config, prefix + ".in_proj_qkvz", kernels, tuning, device,
                                tp_rank, tp_size)),
      in_proj_ba_(config_.hidden_size, {config_.num_value_heads, config_.num_value_heads},
                  gdn_options(quant_config, prefix + ".in_proj_ba", kernels, tuning, device,
                              tp_rank, tp_size)),
      out_proj_(config_.num_value_heads * config_.value_dim, config_.hidden_size,
                gdn_options(quant_config, prefix + ".out_proj", kernels, tuning, device, tp_rank,
                            tp_size),
                /*input_is_parallel=*/true, /*reduce_results=*/false) {
  bind_packed_weight_loaders(in_proj_qkvz_);
  bind_packed_weight_loaders(in_proj_ba_);
  weights.add(in_proj_qkvz_, prefix + ".in_proj_qkvz");
  weights.add(in_proj_ba_, prefix + ".in_proj_ba");
  weights.add(out_proj_, prefix + ".out_proj");
  const std::vector<std::int64_t> widths{config_.num_key_heads * config_.key_dim,
      config_.num_key_heads * config_.key_dim, config_.num_value_heads * config_.value_dim};
  const auto bf16 = at::TensorOptions().device(device).dtype(at::kBFloat16);
  conv_weight_ = at::empty({(widths[0] + widths[1] + widths[2]) / tp_size,
                            config_.conv_kernel}, bf16);
  weights.add(prefix + ".conv1d.weight", conv_weight_,
      gdn_conv_weight_loader(widths, tp_rank, tp_size));
  const auto head_loader = gdn_head_weight_loader(tp_rank, tp_size);
  a_log_ = at::empty({config_.num_value_heads / tp_size}, bf16.dtype(at::kFloat));
  dt_bias_ = at::ones({config_.num_value_heads / tp_size}, bf16);
  norm_weight_ = at::empty({config_.value_dim}, bf16);
  weights.add(prefix + ".A_log", a_log_, head_loader);
  weights.add(prefix + ".dt_bias", dt_bias_, head_loader, false);
  weights.add(prefix + ".norm.weight", norm_weight_);
  config_.num_key_heads /= tp_size;
  config_.num_value_heads /= tp_size;
}

void GatedDeltaParameters::finalize_fused_in_proj() {
  if (fused_in_proj_weight_.defined()) return;
  if (in_proj_qkvz_.quant_method().name() != "UnquantizedLinearMethod" ||
      in_proj_ba_.quant_method().name() != "UnquantizedLinearMethod") return;
  auto& qkvz = in_proj_qkvz_.param("weight").data;
  auto& ba = in_proj_ba_.param("weight").data;
  if (qkvz.scalar_type() != at::kBFloat16 || ba.scalar_type() != at::kBFloat16 ||
      in_proj_qkvz_.bias() || in_proj_ba_.bias()) return;
  const auto width = qkvz.size(0);
  fused_in_proj_weight_ = at::cat({qkvz, ba}, 0).contiguous();
  qkvz = fused_in_proj_weight_.narrow(0, 0, width);
  ba = fused_in_proj_weight_.narrow(0, width, ba.size(0));
}
}  // namespace qvac_grid
