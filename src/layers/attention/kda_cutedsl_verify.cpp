#include "qvac_grid/layers/attention/kda_cutedsl_verify.h"
#include "qvac_grid/kernels/package_kernels.h"
#include "qvac_grid/kernels/tvm_ffi_call.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <stdexcept>

namespace qvac_grid {
namespace {
constexpr std::int64_t kTileK = 128;  // kda_decode_mtp.TILE_K
constexpr std::size_t kArguments = 29;

std::string number(double value) {
  char text[40];
  std::snprintf(text, sizeof text, "%.17g", value);
  std::string result(text);
  // JSON numbers parse as Python floats either way; keep integers floating.
  if (result.find_first_of(".eEn") == std::string::npos) result += ".0";
  return result;
}
std::string dtype_name(at::ScalarType type) {
  switch (type) {
    case at::kBFloat16: return "bfloat16";
    case at::kFloat: return "float32";
    case at::kInt: return "int32";
    case at::kLong: return "int64";
    default: throw std::invalid_argument("KDA nv_cutedsl verify: unsupported tensor dtype");
  }
}
std::string layout(const at::Tensor& t) {
  std::string out = "{\"dtype\":\"" + dtype_name(t.scalar_type()) + "\",\"shape\":[";
  for (std::int64_t i = 0; i < t.dim(); ++i) out += (i ? "," : "") + std::to_string(t.size(i));
  out += "],\"stride\":[";
  for (std::int64_t i = 0; i < t.dim(); ++i) out += (i ? "," : "") + std::to_string(t.stride(i));
  return out + "]}";
}
std::vector<at::Tensor> split(const at::Tensor& t, std::int64_t dim,
                              std::initializer_list<std::int64_t> sizes) {
  std::vector<at::Tensor> parts;
  std::int64_t start = 0;
  for (auto size : sizes) { parts.push_back(t.narrow(dim, start, size)); start += size; }
  return parts;
}
}  // namespace

bool kda_nv_cutedsl_verify_supported(int major, const KDACuteDslVerifyInputs& in) {
  if (major != 10) return false;
  if (in.has_parent) return false;
  // draft_token_num = 1 bonus + block size; specialized per size, capped at 8.
  if (in.draft_tokens < 2 || in.draft_tokens > 8) return false;
  if (in.has_bias || !in.lower_bound) return false;
  const auto& s = in.ssm_states;
  if (!s.defined() || s.dim() != 4) return false;
  const auto H = s.size(1), V = s.size(2), K = s.size(3);
  // head_q_dim == head_k_dim == head_v_dim == 128 and equal q/k/v heads: the
  // packed QKV is [T, H*128 + H*128 + H*128] with one recurrent head each.
  if (K != kTileK || V != kTileK) return false;
  const auto channels = H * (2 * K + V);
  if (!in.mixed_qkv.defined() || in.mixed_qkv.dim() != 2 || in.mixed_qkv.size(1) != channels)
    return false;
  if (in.mixed_qkv.scalar_type() != at::kBFloat16 || in.a.scalar_type() != at::kBFloat16 ||
      in.b.scalar_type() != at::kBFloat16)
    return false;
  if (!in.conv_weight.defined() || in.conv_weight.dim() != 2 ||
      in.conv_weight.size(0) != channels || in.conv_weight.size(1) != 4 ||
      in.conv_weight.scalar_type() != at::kFloat)
    return false;
  if (s.scalar_type() != at::kFloat || s.stride(1) != V * K || s.stride(2) != K ||
      s.stride(3) != 1 || s.stride(0) % 4 || s.storage_offset() % 4)
    return false;
  if (in.conv_states.dim() < 2 || in.conv_states.size(-2) != 3 ||
      in.intermediate_conv.dim() < 2 || in.intermediate_conv.size(-2) != 3)
    return false;
  if (const auto& r = in.ring; r.defined()) {
    const auto L = r.raw_v.size(-2);
    return L >= in.draft_tokens && r.raw_v.dim() == 4 && r.raw_v.size(1) == H &&
        r.raw_v.size(3) == V && r.raw_k.sizes().slice(1) == at::IntArrayRef({H, L, K}) &&
        r.gate.sizes().slice(1) == at::IntArrayRef({H, L, K}) &&
        r.beta.sizes().slice(1) == at::IntArrayRef({H, L}) &&
        r.raw_v.scalar_type() == at::kBFloat16 && r.raw_k.scalar_type() == at::kBFloat16 &&
        r.gate.scalar_type() == at::kFloat && r.beta.scalar_type() == at::kFloat;
  }
  const auto& m = in.intermediate_ssm;
  if (!m.defined() || m.dim() != 5 || m.size(1) < in.draft_tokens) return false;
  return m.size(2) == H && m.size(3) == V && m.size(4) == K;
}

KDACuteDslVerifyCall make_kda_nv_cutedsl_verify_call(const KDACuteDslVerifyInputs& in,
    const at::Tensor& a_log, const at::Tensor& dt_bias, const at::Tensor& intermediate_indices,
    const at::Tensor& cache_indices, const at::Tensor& query_start_loc) {
  const auto T = in.mixed_qkv.size(0);
  const auto H = in.ssm_states.size(1), V = in.ssm_states.size(2), K = in.ssm_states.size(3);
  const auto qd = H * K, kd = H * K, vd = H * V;
  // Views of the packed projections and states.
  auto qkv = split(in.mixed_qkv, -1, {qd, kd, vd});
  const auto x_q = qkv[0].reshape({1, T, H, K}), x_k = qkv[1].reshape({1, T, H, K});
  const auto x_v = qkv[2].reshape({1, T, H, V});
  auto w = split(in.conv_weight, 0, {qd, kd, vd});
  auto cs = split(in.conv_states, -1, {qd, kd, vd});
  for (auto& c : cs) c = c.transpose(-1, -2);
  auto ic = split(in.intermediate_conv.transpose(-1, -2), -2, {qd, kd, vd});
  const auto g = in.a.reshape({1, T, H, K});
  const auto beta = in.b.dim() == 2 ? in.b.unsqueeze(0) : in.b;
  const auto A = a_log.reshape({-1}), dt = dt_bias.reshape({-1});
  // fused_kda_decode_mtp_dspark's contract checks.
  const auto N = query_start_loc.numel() - 1;
  if (x_q.sizes() != at::IntArrayRef({1, T, H, kTileK}) || x_v.sizes() != x_q.sizes() ||
      g.sizes() != x_q.sizes())
    throw std::invalid_argument("KDA nv_cutedsl verify expects q/k/v/g [1, T, H, 128]");
  if (beta.sizes() != at::IntArrayRef({1, T, H}))
    throw std::invalid_argument("KDA nv_cutedsl verify expects beta [1, T, H]");
  if (N <= 0 || T % N || T / N < 1)
    throw std::invalid_argument("KDA nv_cutedsl verify requires 1 + num_spec dense tokens per request");
  const auto num_spec = T / N - 1;
  const bool ring = in.ring.defined();
  // With the ring the kernel skips every snapshot write, but still indexes a
  // rank-5 tensor.
  const auto m = ring ? in.ssm_states.unsqueeze(1) : in.intermediate_ssm;
  if (ring ? in.ring.raw_v.size(2) < 1 + num_spec : m.size(1) < 1 + num_spec || m.size(2) != H || m.size(3) != kTileK || m.size(4) != kTileK)
    throw std::invalid_argument("KDA nv_cutedsl verify expects scratch [rows, >=1+num_spec, H, 128, 128]");
  if (in.output_norm() && (in.output_norm_gate.numel() != T * H * V ||
      in.output_norm_gate.scalar_type() != at::kBFloat16 || in.output_norm_weight.numel() != V ||
      in.output_norm_weight.scalar_type() != at::kFloat))
    throw std::invalid_argument("KDA nv_cutedsl verify expects a BF16 output-norm gate [T, H*V] and FP32 weight [V]");
  const auto scale = std::pow(static_cast<double>(K), -0.5);  // 1 / sqrt(query head dim)
  KDACuteDslVerifyCall call;
  call.output = at::empty_like(x_v);
  const auto slots = cache_indices.to(at::kInt);
  call.arguments = {in.ssm_states, x_q, x_k, x_v, w[0], w[1], w[2], cs[0], cs[1], cs[2],
      A, g, dt, beta, call.output, m, intermediate_indices, ic[0], ic[1], ic[2],
      slots, query_start_loc.to(at::kInt),
      // Dead-branch placeholders without CACHE_RING (the ring index then rides
      // the state slots), and without APPLY_ONORM.
      ring ? in.ring.raw_v : ic[0], ring ? in.ring.raw_k : ic[0],
      ring ? in.ring.gate : ic[0], ring ? in.ring.beta : ic[0].select(-1, 0),
      in.output_norm() ? in.output_norm_gate.reshape({1, T, H, V}) : x_v,
      in.output_norm() ? in.output_norm_weight.reshape({-1}) : dt,
      ring ? intermediate_indices.to(at::kInt) : slots};
  std::string tensors;
  for (const auto& t : call.arguments) tensors += (tensors.empty() ? "" : ",") + layout(t);
  call.entry = "{\"recipe\":\"sglang_kda_mtp_verify\",\"source\":"
      "\"python/sglang/kernels/ops/attention/kda_decode_mtp.py\",\"parameters\":{\"H\":" +
      std::to_string(H) + ",\"N\":" + std::to_string(N) + ",\"num_spec\":" +
      std::to_string(num_spec) + ",\"scale\":" + number(scale) + ",\"lower_bound\":" +
      number(*in.lower_bound) +
      (in.output_norm() ? ",\"onorm_eps\":" + number(in.output_norm_eps) : std::string()) +
      (ring ? ",\"cache_ring\":true" : "") + ",\"tensors\":[" + tensors + "]}}";
  return call;
}

at::Tensor kda_nv_cutedsl_verify(const PackageKernels& kernels, const KDACuteDslVerifyInputs& in,
    const at::Tensor& a_log, const at::Tensor& dt_bias, const at::Tensor& intermediate_indices,
    const at::Tensor& cache_indices, const at::Tensor& query_start_loc) {
  if (!in.lower_bound) throw std::invalid_argument("KDA nv_cutedsl verify requires a lower bound");
  auto call = make_kda_nv_cutedsl_verify_call(in, a_log, dt_bias, intermediate_indices,
                                              cache_indices, query_start_loc);
  // Compiled per exact layout and batch size; a cold lookup during capture is
  // rejected by the package loader, so graph buckets compile in their eager
  // warmup.
  const auto function = kernels.cute_dsl_function("sglang_kda_mtp_verify", call.entry,
                                                  "kda_mtp_verify");
  if (call.arguments.size() != kArguments)
    throw std::logic_error("KDA nv_cutedsl verify argument count");
  std::array<at::Tensor, kArguments> args;
  std::copy(call.arguments.begin(), call.arguments.end(), args.begin());
  std::apply([&](const auto&... tensors) {
    (void)tvm_ffi_call(function, in.mixed_qkv.device(), tensors...);
  }, args);
  return call.output;
}
}  // namespace qvac_grid
