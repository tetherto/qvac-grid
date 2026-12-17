#include "qvac_grid/layers/attention/kda_fused_decode.h"
#include "qvac_grid/kernels/tvm_ffi_call.h"
#include <cmath>

namespace qvac_grid {
KDAFusedDecode::KDAFusedDecode(const PackageKernels& kernels, std::int64_t heads,
    std::int64_t dim, std::int64_t width, std::optional<double> lower)
    : heads_(heads), dim_(dim), lower_bound_(lower) {
  for (const auto& artifact : kernels.manifest().artifacts()) {
    const auto& s = artifact.selectors;
    if (!s.contains("operation_family") || s.at("operation_family") != "kda_fused_decode") continue;
    bool supports_heads = false;
    const auto head_values = json::parse(s.at("heads"));
    for (const auto& h : head_values.array())
      supports_heads |= h.integer() == heads;
    if (!supports_heads || std::stoll(s.at("head_dim")) != dim ||
        std::stoll(s.at("conv_width")) != width) continue;
    if (run_) throw std::runtime_error("KDA fused decode has ambiguous package coverage");
    run_ = kernels.tvm_function(artifact.operation, "run");
    max_blocks_ = std::stoll(s.at("max_blocks"));
  }
}
void KDAFusedDecode::prepare(const at::Tensor& conv, const at::Tensor& al,
    const at::Tensor& norm) {
  if (!run_ || conv.scalar_type() != at::kFloat) return;
  const auto bind = [](at::Tensor& dst, const at::Tensor& source) {
    if (dst.defined()) dst.copy_(source); else dst = source.clone();
  };
  const auto seg = heads_ * dim_;
  auto transposed = conv.t();
  bind(wq_, transposed.narrow(1, 0, seg).contiguous());
  bind(wk_, transposed.narrow(1, seg, seg).contiguous());
  bind(wv_, transposed.narrow(1, 2 * seg, seg).contiguous());
  bind(bias_, at::zeros({3 * seg}, conv.options()));
  bind(a_log_, al.detach().reshape({-1}));
  bind(norm_, norm.to(at::kFloat).contiguous());
}
bool KDAFusedDecode::covered(const at::Tensor& qkv, const at::Tensor& a,
    const at::Tensor& b, const at::Tensor& conv, const at::Tensor& state,
    const at::Tensor& indices, const at::Tensor& gate) const {
  if (!run_ || !wq_.defined() || !gate.defined() || state.dim() != 4) return false;
  if (max_blocks_ && qkv.size(0) >= max_blocks_ / heads_) return false;
  const auto seg = heads_ * dim_;
  const auto row = [&](const at::Tensor& t, std::int64_t n) {
    return t.dim() == 2 && t.size(0) == qkv.size(0) && t.size(1) == n &&
        t.scalar_type() == at::kBFloat16 && t.stride(1) == 1;
  };
  return row(qkv, 3 * seg) && row(a, seg) && row(b, heads_) && row(gate, seg) &&
      conv.dim() == 3 && conv.size(1) == 3 && conv.size(2) == 3 * seg &&
      conv.scalar_type() == at::kBFloat16 && conv.stride(2) == 1 &&
      state.scalar_type() == at::kFloat && state.size(1) == heads_ &&
      state.size(2) == dim_ && state.size(3) == dim_ && state.stride(3) == 1 &&
      state.stride(2) == dim_ && state.stride(1) == dim_ * dim_ &&
      indices.scalar_type() == at::kInt && indices.is_contiguous();
}
at::Tensor KDAFusedDecode::forward(const at::Tensor& qkv, const at::Tensor& a,
    const at::Tensor& b, const at::Tensor& conv, const at::Tensor& state,
    const at::Tensor& indices, const at::Tensor& gate, const at::Tensor& dt,
    double eps) const {
  if (!covered(qkv, a, b, conv, state, indices, gate))
    throw std::invalid_argument("KDA fused decode inputs exceed package coverage");
  auto out = at::empty({qkv.size(0), heads_ * dim_}, qkv.options());
  tvm_ffi_call(run_, qkv.device(), qkv, a, b, conv, wq_, wk_, wv_, bias_, a_log_,
      dt, gate, norm_, state, indices, out, std::pow(double(dim_), -0.5), eps,
      lower_bound_.value_or(0.0), lower_bound_.has_value());
  return out.view({1, qkv.size(0), heads_, dim_});
}
}  // namespace qvac_grid
