#include "qvac_grid/kernels/package_kernels.h"
#include "qvac_grid/layers/attention/gdn_kernel_dispatcher.h"
#include "qvac_grid/layers/attention/gated_delta_layer.h"
#include "qvac_grid/layers/attention/gdn_attention_metadata.h"
#include "qvac_grid/kernels/batch_invariant_ops.h"
#include <ATen/cuda/CUDAEvent.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime_api.h>
#include <algorithm>
#include <tuple>
#include "qvac_grid/model_executor/breakable_cuda_graph.h"
namespace qvac_grid {
namespace {
CUstream current_stream(const at::Device& device) {
  return reinterpret_cast<CUstream>(
      c10::cuda::getCurrentCUDAStream(device.index()).stream());
}

std::int64_t cdiv(std::int64_t a, std::int64_t b) { return (a + b - 1) / b; }

std::int64_t next_power_of_2(std::int64_t x) {
  std::int64_t n = 1;
  while (n < x) n <<= 1;
  return n;
}

std::uint32_t u32(std::int64_t value) { return static_cast<std::uint32_t>(value); }

std::string options(std::string_view prefix) {
  return "{" + std::string(prefix) + "'debug': False, 'instrumentation_mode': ''}";
}

}
GatedDeltaLayer::GatedDeltaLayer(ModelWeights& weights, const QuantizationConfig* quant_config,
    const std::string& prefix, GatedDeltaConfig config,
    const PackageKernels* kernels, const AutotuneTable* tuning,
    const at::Device& device, std::int64_t tp_rank, std::int64_t tp_size, bool batch_invariant)
    : GatedDeltaParameters(weights, quant_config, prefix, std::move(config), kernels, tuning,
                           device, tp_rank, tp_size),
      layer_kernels_(kernels), batch_invariant_(batch_invariant) {
  int sm_count = 0;
  if (cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, device.index()) != cudaSuccess || sm_count <= 0)
    throw std::runtime_error("could not query the multiprocessor count");
  sm_count_ = sm_count;
}
GDNForwardStages GatedDeltaLayer::forward_stages(const at::Tensor& hidden,
    const GatedDeltaBatch& batch, const GDNLayerState& state,
    const GDNKernelDispatcher& dispatcher, const AutotuneTable* tuning,
    GDNForwardLayout layout,
    std::function<GDNCoreOutput(const at::Tensor&, const at::Tensor&)> backend) const {
  const auto core = [this, &dispatcher, tuning, &batch, state, layout, backend](
      const at::Tensor& qkvz, const at::Tensor& ba) {
    if (backend) return backend(qkvz, ba);
    return forward_core(dispatcher, tuning, qkvz, ba, batch, state, layout.core);
  };
  const auto projections = [&](const at::Tensor& input, const GatedDeltaBatch& metadata) {
    switch (layout.projection) {
      case GDNInputProjection::Packed: return packed_input_projections(input);
      case GDNInputProjection::Separate:
        return std::pair{project(in_proj_qkvz_, input), project(in_proj_ba_, input)};
      case GDNInputProjection::Automatic: return input_projections(input, metadata);
    }
    throw std::logic_error("invalid GDN input projection layout");
  };
  GDNForwardStages stages;
  const std::int64_t tokens = hidden.size(0);
  if (batch.piecewise_graph && !batch.decode && !batch.target_verify &&
      !BreakableCudaGraph::active()) {
    const auto projected = input_graph_.run({hidden}, [&](const auto& inputs) {
      auto eager = batch;
      eager.alt_stream.reset();
      const auto result = projections(inputs[0], eager);
      return PiecewiseCudaGraph::Tensors{result.first, result.second};
    });
    stages.qkvz = projected[0];
    stages.ba = projected[1];
  } else {
    std::tie(stages.qkvz, stages.ba) = projections(hidden, batch);
  }
  const std::int64_t HV = config_.num_value_heads, V = config_.value_dim;
  const std::int64_t conv_dim = 2 * config_.num_key_heads * config_.key_dim + HV * V;
  at::Tensor z;
  if (batch.target_verify || batch.decode) {
    const auto result = core(stages.qkvz, stages.ba);
    stages.core = result.core;
    z = layout.flatten_decode_gate ? result.z.reshape({-1, V}) : result.z;
  } else {
    // Breakable prefill graph: the core (the graph break) runs on the real
    // rows and zero-fills the padding. The output is allocated in the
    // preceding graph segment; the eager break fills it without retaining a
    // separate full-sized buffer for every layer and captured shape.
    if (BreakableCudaGraph::active()) {
      stages.core = at::empty({1, tokens, HV, V}, stages.qkvz.options());
      (void)BreakableCudaGraph::eager({stages.qkvz, stages.ba, stages.core},
        [&batch, core, tokens](const auto& inputs) {
          const std::int64_t real = std::min(batch.num_tokens, tokens);
          inputs[2].narrow(1, 0, real).copy_(
              core(inputs[0].narrow(0, 0, real), inputs[1].narrow(0, 0, real)).core);
          if (real < tokens) inputs[2].narrow(1, real, tokens - real).zero_();
          return BreakableCudaGraph::Tensors{};
        });
    } else {
      const std::int64_t real = std::min(batch.num_tokens, tokens);
      if (real < tokens) {
        stages.core = at::zeros({1, tokens, HV, V}, stages.qkvz.options());
        stages.core.narrow(1, 0, real).copy_(
            core(stages.qkvz.narrow(0, 0, real), stages.ba.narrow(0, 0, real)).core);
      } else {
        stages.core = core(stages.qkvz, stages.ba).core;
      }
    }
    z = stages.qkvz.narrow(1, conv_dim, HV * V).view({tokens, HV, V});
  }
  if (batch.piecewise_graph && !batch.decode && !batch.target_verify &&
      !BreakableCudaGraph::active()) {
    const auto output = output_graph_.run({stages.core, z}, [&](const auto& inputs) {
      const auto result = output_projection(inputs[0], inputs[1], layout.output);
      return PiecewiseCudaGraph::Tensors{result.first, result.second};
    });
    stages.normed = output[0]; stages.output = output[1];
  } else {
    std::tie(stages.normed, stages.output) = output_projection(stages.core, z, layout.output);
  }
  return stages;
}

std::pair<at::Tensor, at::Tensor> GatedDeltaLayer::output_projection(
    const at::Tensor& core, const at::Tensor& z, GDNOutputLayout layout) const {
  auto normed = gated_norm(core, z, layout.rows_per_block, layout.pdl,
                          layout.output, layout.rstd);
  const auto width = config_.num_value_heads * config_.value_dim;
  return {normed, project(out_proj_, normed.view({normed.numel() / width, width}))};
}

GDNCoreOutput GatedDeltaLayer::forward_core(const GDNKernelDispatcher& dispatcher,
    const AutotuneTable* tuning, const at::Tensor& qkvz, const at::Tensor& ba,
    const GatedDeltaBatch& batch, const GDNLayerState& state,
    GDNCoreLayout layout) const {
  return GDNBackendCore(*layer_kernels_, config_, conv_weight_, a_log_, dt_bias_)
      .forward_core(dispatcher, tuning, qkvz, ba, batch, state, layout);
}

at::Tensor GatedDeltaLayer::project(const LinearBase& linear, const at::Tensor& hidden) const {
  if (batch_invariant_ && linear.quant_method().name() == "UnquantizedLinearMethod") {
    // No CuTe dispatch here, but the package GEMM the tuning table records
    // for this exact shape (bit-identical to F.linear; never under
    // deterministic inference) still applies.
    const auto& method = static_cast<const UnquantizedLinearMethod&>(linear.quant_method());
    if (auto out = method.apply_package_gemm(linear, hidden, linear.bias())) return *std::move(out);
    return batch_invariant::linear(hidden, linear.param("weight").data, layer_kernels_);
  }
  return linear.forward(hidden);
}
std::pair<at::Tensor, at::Tensor> GatedDeltaLayer::packed_input_projections(const at::Tensor& hidden) const {
  if (!fused_in_proj_weight_.defined())
    throw std::logic_error("GDN packed input projection requires finalized BF16 weights");
  auto result = batch_invariant_ ? batch_invariant::linear(hidden, fused_in_proj_weight_, layer_kernels_)
                                : at::linear(hidden, fused_in_proj_weight_);
  const auto width = in_proj_qkvz_.param("weight").data.size(0);
  return {result.narrow(1, 0, width), result.narrow(1, width, 2 * config_.num_value_heads)};
}
std::pair<at::Tensor, at::Tensor> GatedDeltaLayer::input_projections(
    const at::Tensor& hidden, const GatedDeltaBatch& batch) const {
  at::Tensor qkvz, ba;
  const std::int64_t tokens = hidden.size(0);
  if (fused_in_proj_weight_.defined() && tokens <= 1024 && hidden.scalar_type() == at::kBFloat16)
    return packed_input_projections(hidden);
  // The dual-stream threshold is 1024 tokens outside piecewise prefill graphs.
  if (batch.alt_stream && tokens < 1024) {
    const c10::cuda::CUDAStream current = c10::cuda::getCurrentCUDAStream(hidden.device().index());
    at::cuda::CUDAEvent forked;
    forked.record(current);
    forked.block(*batch.alt_stream);
    qkvz = project(in_proj_qkvz_, hidden);
    {
      const c10::cuda::CUDAStreamGuard guard(*batch.alt_stream);
      ba = project(in_proj_ba_, hidden);
    }
    at::cuda::CUDAEvent joined;
    joined.record(*batch.alt_stream);
    joined.block(current);
  } else {
    qkvz = project(in_proj_qkvz_, hidden);
    ba = project(in_proj_ba_, hidden);
  }
  return {qkvz, ba};
}

at::Tensor GatedDeltaLayer::gated_norm(const at::Tensor& core, const at::Tensor& z,
    std::int64_t rows_per_block, bool pdl, at::Tensor out, at::Tensor rstd) const {
  // RMSNormGated(norm_before_gate=True) -> layernorm_gated._layer_norm_fwd.
  const std::int64_t N = config_.value_dim;
  const at::Tensor x = core.reshape({-1, N});
  const std::int64_t M = x.size(0);
  if (!out.defined()) out = at::empty_like(x);
  if (M == 0) return out;
  if (!rstd.defined()) rstd = at::empty({M}, x.options().dtype(at::kFloat));
  const bool z_3d = z.dim() == 3;
  if (rows_per_block == 0) rows_per_block =
      std::min<std::int64_t>(next_power_of_2(cdiv(M, 2 * sm_count_)), 4);
  const std::int64_t block_n = next_power_of_2(N);
  TritonLaunchArgs args;
  args.pointer(x).pointer(out).pointer(norm_weight_).none().pointer(z).none().pointer(rstd)
      .integer(x.stride(0)).integer(out.stride(0))
      .integer(z_3d ? 0 : z.stride(0)).integer(z_3d ? z.stride(0) : 0)
      .integer(z_3d ? z.stride(1) : 0).integer(M)
      .constexpr_int(N).float32(static_cast<float>(config_.rms_norm_eps))
      .constexpr_int(block_n).constexpr_int(rows_per_block)
      .constexpr_bool(false).constexpr_bool(true).constexpr_bool(z_3d)
      .constexpr_int(z_3d ? z.size(1) : 1).constexpr_bool(true).constexpr_bool(true)
      .constexpr_string(config_.activation).constexpr_bool(pdl)
      .none().none().constexpr_bool(false);  // Q, S, QUANT defaults (no quant_heads)
  layer_kernels_->launch_triton("_layer_norm_fwd_1pass_kernel", args,
                         options("'num_warps': " +
                                 std::to_string(std::min<std::int64_t>(std::max<std::int64_t>(block_n / 256, 1), 8)) +
                                 ", " + (pdl ? "'launch_pdl': True, " : "")),
                         {u32(cdiv(M, rows_per_block)), 1, 1}, current_stream(x.device()));
  return out;
}

}  // namespace qvac_grid
