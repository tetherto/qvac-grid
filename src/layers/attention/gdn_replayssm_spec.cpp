#include "qvac_grid/layers/attention/gdn_replayssm_spec.h"

#include "qvac_grid/layers/attention/gdn_attention_metadata.h"
#include "qvac_grid/kernels/package_kernels.h"
#include "qvac_grid/kernels/triton_specialization.h"

#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime_api.h>

#include <algorithm>
#include <cmath>
#include <initializer_list>
#include <stdexcept>
#include <string>

namespace qvac_grid {
namespace {

// Padding requests carry a negative state slot (valid slots start at 0): the
// kernels' null-block sentinel is -1.
constexpr std::int64_t kNullBlock = -1;

CUstream current_stream(const at::Device& device) {
  return reinterpret_cast<CUstream>(c10::cuda::getCurrentCUDAStream(device.index()).stream());
}
std::int64_t cdiv(std::int64_t a, std::int64_t b) { return (a + b - 1) / b; }
std::int64_t next_power_of_2(std::int64_t x) {
  std::int64_t n = 1;
  while (n < x) n <<= 1;
  return n;
}
std::uint32_t u32(std::int64_t x) { return static_cast<std::uint32_t>(x); }
std::string options(std::string_view prefix) {
  return "{" + std::string(prefix) + "'debug': False, 'instrumentation_mode': ''}";
}
// fla.utils.is_tf32_supported: Triton accepts TF32 dot inputs on Ampere or
// newer NVIDIA GPUs (the wrapper's dot_precision default).
std::string dot_precision(const at::Device& device) {
  int major = 0;
  if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device.index()) !=
      cudaSuccess)
    throw std::runtime_error("cannot query the ReplaySSM device capability");
  return major >= 8 ? "tf32" : "ieee";
}

void require_ring(const GDNReplaySSMRing& ring, std::int64_t dims) {
  if (!ring.defined() || ring.d.dim() != dims || ring.k.dim() != dims ||
      ring.g.dim() != dims - 1 || !ring.write_pos.defined() || !ring.cache_base.defined() ||
      !ring.is_flush.defined() || ring.is_flush.scalar_type() != at::kChar ||
      ring.d_low.defined() != ring.k_low.defined())
    throw std::invalid_argument("invalid GDN ReplaySSM ring");
  const auto len = ring.cache_len();
  if (len <= 0 || (len & (len - 1)) != 0)
    throw std::invalid_argument("circular cache requires power-of-two max_cache_len");
}

// Advances the ring cursors after a commit (_advance_gdn_spec_cursors_kernel).
void advance_cursors(const PackageKernels& kernels, const GDNReplaySSMRing& ring,
                     const at::Tensor& num_accepted, const at::Tensor& replay_indices,
                     const at::Tensor& state_indices, std::int64_t max_spec_len,
                     bool fold_every_commit) {
  const auto len = ring.cache_len();
  const std::int64_t rows = replay_indices.size(0);
  TritonLaunchArgs args;
  args.pointer(ring.write_pos).pointer(ring.cache_base).pointer(ring.is_flush)
      .pointer(num_accepted).pointer(replay_indices).pointer(state_indices).integer(rows)
      .constexpr_int(replay_indices.stride(0)).constexpr_int(state_indices.stride(0))
      .constexpr_int(num_accepted.stride(0))
      .constexpr_int(len)                                  // MAX_CACHE_LEN
      .constexpr_int(fold_every_commit ? 0 : max_spec_len)  // MAX_SPEC_LEN
      .constexpr_int(len)                                  // CACHE_BUF_LEN
      .constexpr_bool(fold_every_commit)
      .constexpr_int(next_power_of_2(std::max<std::int64_t>(1, rows)))
      .constexpr_int(kNullBlock)
      .constexpr_int(ring.write_pos.stride(0)).constexpr_int(ring.cache_base.stride(0))
      .constexpr_int(ring.is_flush.stride(0));
  kernels.launch_triton("_advance_gdn_spec_cursors_kernel", args, options(""), {1, 1, 1},
                        current_stream(ring.write_pos.device()));
}

// commit_gdn_replayssm_circular: gdn_replayssm_compact_commit_kernel over every
// layer, then _finish_gdn_replayssm_circular_fold_kernel.
void commit_circular(const PackageKernels& kernels, const at::Tensor& temporal,
                     const GDNReplaySSMRing& ring, const at::Tensor& state_indices,
                     const at::Tensor& replay_indices, const at::Tensor& accept_lens,
                     const at::Tensor& track_indices, const at::Tensor& track_steps) {
  const std::int64_t layers = temporal.size(0), HV = temporal.size(2);
  const std::int64_t V = temporal.size(3), K = temporal.size(4), H = ring.k.size(2);
  const std::int64_t len = ring.cache_len(), B = state_indices.size(0);
  const bool residual = ring.d_low.defined();
  const at::Tensor& d_residual = residual ? ring.d_low : ring.d;
  const at::Tensor& k_residual = residual ? ring.k_low : ring.k;
  const std::int64_t block_v = std::min<std::int64_t>(next_power_of_2(V), 64);
  const bool track = track_indices.defined() && track_steps.defined();
  const at::Tensor& track_rows = track ? track_indices : state_indices;
  const at::Tensor& steps = track ? track_steps : accept_lens;
  const auto stream = current_stream(temporal.device());
  TritonLaunchArgs args;
  args.pointer(temporal).pointer(ring.d).pointer(ring.k).pointer(ring.g)
      .pointer(d_residual).pointer(k_residual).pointer(state_indices).pointer(replay_indices)
      .pointer(ring.write_pos).pointer(ring.cache_base).pointer(ring.is_flush)
      .pointer(accept_lens).pointer(track_rows).pointer(steps);
  const std::initializer_list<const at::Tensor*> caches{
      &temporal, &ring.d, &ring.k, &ring.g, &d_residual, &k_residual};
  for (const at::Tensor* tensor : caches) args.constexpr_int(tensor->stride(1));
  for (const at::Tensor* tensor : caches) args.constexpr_int(tensor->stride(0));
  args.constexpr_int(state_indices.stride(0)).constexpr_int(replay_indices.stride(0))
      .constexpr_int(accept_lens.stride(0))
      .constexpr_int(track ? track_indices.stride(0) : 0)
      .constexpr_int(track ? track_steps.stride(0) : 0)
      .constexpr_int(H).constexpr_int(HV).constexpr_int(K).constexpr_int(V)
      .constexpr_int(block_v).constexpr_int(len).constexpr_int(kNullBlock)
      .constexpr_bool(track).constexpr_bool(residual)
      .constexpr_int(ring.write_pos.stride(0)).constexpr_int(ring.cache_base.stride(0))
      .constexpr_int(ring.is_flush.stride(0));
  kernels.launch_triton("gdn_replayssm_compact_commit_kernel", args,
                        options("'num_warps': 4, 'num_stages': 2, "),
                        {u32(cdiv(V, block_v)), u32(B), u32(HV * layers)}, stream);
  TritonLaunchArgs finish;
  finish.pointer(ring.write_pos).pointer(ring.cache_base).pointer(ring.is_flush)
      .pointer(state_indices).pointer(replay_indices).integer(B)
      .constexpr_int(state_indices.stride(0)).constexpr_int(replay_indices.stride(0))
      .constexpr_int(len).constexpr_int(next_power_of_2(std::max<std::int64_t>(1, B)))
      .constexpr_int(kNullBlock)
      .constexpr_int(ring.write_pos.stride(0)).constexpr_int(ring.cache_base.stride(0))
      .constexpr_int(ring.is_flush.stride(0));
  kernels.launch_triton("_finish_gdn_replayssm_circular_fold_kernel", finish, options(""),
                        {1, 1, 1}, stream);
}

// Scatter every layer's accepted window from the deduplicated sliding-window
// source.
void scatter_convolution_windows(const PackageKernels& kernels, const at::Tensor& dst,
                                 const at::Tensor& src, const at::Tensor& dst_indices,
                                 const at::Tensor& step_indices) {
  const std::int64_t total = step_indices.size(0);
  if (total == 0 || dst.numel() == 0) return;
  if (dst.dim() != 4 || src.dim() != 5 || dst.size(0) != src.size(0) ||
      dst.sizes().slice(2) != src.sizes().slice(3) || dst_indices.dim() != 1 ||
      dst_indices.size(0) != total || dst.stride(3) != 1 || dst.stride(2) != dst.size(3))
    throw std::invalid_argument("invalid ReplaySSM convolution window scatter");
  constexpr std::int64_t block = 1024;
  const std::int64_t km1 = dst.size(3), elem = dst.size(2) * km1;
  const at::Tensor index = dst_indices.to(at::kInt).contiguous();
  const at::Tensor step = step_indices.to(at::kInt).contiguous();
  // Request i reads scratch row i.
  const at::Tensor src_rows = at::arange(total, step.options());
  TritonLaunchArgs args;
  args.pointer(src).pointer(dst).pointer(index).pointer(step).pointer(src_rows)
      .constexpr_int(elem).constexpr_int(km1);
  for (int axis = 0; axis < 5; ++axis) args.integer(src.stride(axis));
  args.integer(dst.stride(0)).integer(dst.stride(1))
      .integer(src.size(1)).integer(src.size(2)).integer(dst.size(1))
      .constexpr_int(block);
  kernels.launch_triton("_fused_conv_window_scatter_with_mask_kernel", args, options(""),
                        {u32(total), u32(dst.size(0)), u32(cdiv(elem, block))},
                        current_stream(dst.device()));
}

}  // namespace

at::Tensor gdn_replayssm_spec_verify(
    const PackageKernels& kernels, const at::Tensor& q, const at::Tensor& k,
    const at::Tensor& v, const at::Tensor& a, const at::Tensor& b,
    const at::Tensor& a_log, const at::Tensor& dt_bias, const at::Tensor& ssm_states,
    const GDNReplaySSMRing& ring, const at::Tensor& query_start_loc,
    const at::Tensor& ssm_state_indices, const at::Tensor& replay_indices,
    std::int64_t max_spec_len) {
  require_ring(ring, 4);
  if (q.dim() != 3 || k.sizes() != q.sizes() || v.dim() != 3 || v.size(0) != q.size(0) ||
      a.dim() != 2 || b.sizes() != a.sizes() || a.size(0) != q.size(0) || a.size(1) != v.size(1) ||
      ssm_states.dim() != 4 || ssm_states.size(1) != v.size(1) ||
      ssm_states.size(2) != v.size(2) || ssm_states.size(3) != q.size(2) ||
      q.stride(2) != 1 || k.stride(2) != 1 || v.stride(2) != 1 ||
      q.stride(1) != q.size(2) || k.stride(1) != k.size(2) || v.stride(1) != v.size(2) ||
      a.stride(1) != 1 || b.stride(1) != 1 || query_start_loc.dim() != 1 ||
      ssm_state_indices.dim() != 1 || replay_indices.dim() != 1 ||
      ssm_state_indices.size(0) != query_start_loc.size(0) - 1 ||
      replay_indices.size(0) != ssm_state_indices.size(0) || max_spec_len <= 0)
    throw std::invalid_argument("invalid GDN ReplaySSM verify inputs");
  const std::int64_t tokens = q.size(0), H = q.size(1), K = q.size(2);
  const std::int64_t HV = v.size(1), V = v.size(2);
  const std::int64_t B = query_start_loc.size(0) - 1, len = ring.cache_len();
  if (ring.d.size(1) != HV || ring.d.size(2) != len || ring.d.size(3) != V ||
      ring.k.size(1) != H || ring.k.size(3) != K || ring.g.size(1) != HV)
    throw std::invalid_argument("GDN ReplaySSM ring does not match the layer heads");
  // One global K tile split into nk=2 tl.dot tiles.
  constexpr std::int64_t nk = 2, bs_min = 4, block_v = 64;
  const std::int64_t block_k = next_power_of_2(K);
  if (cdiv(K, block_k) != 1 || block_k % nk != 0 || block_k / nk < 16)
    throw std::invalid_argument("GDN ReplaySSM verify requires one K tile of two >=16-wide dot tiles");
  const std::int64_t block_s = std::max(bs_min, next_power_of_2(max_spec_len));
  const std::int64_t block_c = std::max<std::int64_t>(16, next_power_of_2(len));
  // Compact low parts (16-bit rings) are the residual stores; GDN keeps no
  // exact raw records or beta ring (STORE_EXACT_RAW off).
  const bool residual = ring.d_low.defined();
  const at::Tensor& rawv = residual ? ring.d_low : ring.d;
  const at::Tensor& rawk = residual ? ring.k_low : ring.k;
  const at::Tensor& beta = ring.g;
  at::Tensor out = at::empty({tokens, HV, V}, q.options());
  if (B == 0) return out;
  TritonLaunchArgs args;
  args.pointer(q).pointer(k).pointer(v).pointer(a).pointer(b).pointer(a_log).pointer(dt_bias)
      .pointer(out).pointer(ssm_states).pointer(ring.d).pointer(ring.k).pointer(ring.g)
      .pointer(rawv).pointer(rawk).pointer(beta).pointer(query_start_loc)
      .pointer(ssm_state_indices).pointer(replay_indices)
      .pointer(ring.write_pos).pointer(ring.cache_base).pointer(ring.is_flush)
      .float32(static_cast<float>(std::pow(static_cast<double>(K), -0.5)));
  for (const at::Tensor* tensor : std::initializer_list<const at::Tensor*>{
           &q, &k, &v, &a, &b, &out, &ssm_states, &ring.d, &ring.k, &ring.g, &rawv, &rawk,
           &beta, &query_start_loc, &ssm_state_indices, &replay_indices})
    args.constexpr_int(tensor->stride(0));
  args.constexpr_int(H).constexpr_int(HV).constexpr_int(K).constexpr_int(V)
      .constexpr_int(block_k).constexpr_int(block_v).constexpr_int(block_s)
      .constexpr_int(block_c).constexpr_int(nk).constexpr_int(block_k / nk)
      .constexpr_int(len)
      .constexpr_float(20.0)                                     // SOFTPLUS_THRESHOLD
      .constexpr_bool(true)                                      // USE_QK_L2NORM_IN_KERNEL
      .constexpr_bool(ssm_states.scalar_type() == at::kFloat)    // STATE_FP32
      .constexpr_bool(false)                                     // STORE_EXACT_RAW
      .constexpr_bool(residual)                                  // STORE_D_RESIDUAL
      .constexpr_bool(residual)                                  // STORE_K_RESIDUAL
      .constexpr_bool(false)                                     // IS_FLUSH (launch_mode verify)
      .constexpr_int(kNullBlock)
      .constexpr_string(dot_precision(q.device()))
      .constexpr_int(ring.write_pos.stride(0)).constexpr_int(ring.cache_base.stride(0))
      .constexpr_int(ring.is_flush.stride(0));
  kernels.launch_triton("gdn_replayssm_spec_circular_kernel", args,
                        options("'num_warps': 1, 'num_stages': 2, "),
                        {u32(cdiv(V, block_v)), u32(B), u32(HV)}, current_stream(q.device()));
  return out;
}

void commit_gdn_replayssm_after_verify(
    const PackageKernels& kernels, MambaStatePool& pool,
    const at::Tensor& state_indices, const at::Tensor& replay_indices,
    const at::Tensor& accept_lens, const at::Tensor& last_correct_step_indices,
    bool fold_every_commit, std::int64_t max_spec_len,
    const at::Tensor& track_indices, const at::Tensor& track_steps) {
  const std::int64_t rows = state_indices.size(0);
  if (rows == 0) return;
  if (replay_indices.dim() != 1 || replay_indices.size(0) != rows ||
      accept_lens.dim() != 1 || accept_lens.size(0) != rows ||
      last_correct_step_indices.size(0) != rows ||
      track_indices.defined() != track_steps.defined())
    throw std::invalid_argument("invalid GDN ReplaySSM commit indices");
  if (!fold_every_commit && max_spec_len <= 0)
    throw std::invalid_argument("the lazy fold needs max_spec_len for its early flush");
  const auto ring = pool.replayssm_spec_ring();
  require_ring(ring, 5);
  // Advance the request cursors by the accepted count (incl. the bonus
  // token), fold capacity rows and snapshot track rows into `temporal`.
  advance_cursors(kernels, ring, accept_lens, replay_indices, state_indices, max_spec_len,
                  fold_every_commit);
  commit_circular(kernels, pool.packed_gdn_temporal(), ring, state_indices, replay_indices,
                  accept_lens, track_indices, track_steps);
  // Roll back the active conv state and snapshot its interval-crossing window.
  const at::Tensor& conv = pool.packed_gdn_convolution();
  const at::Tensor windows = pool.packed_gdn_intermediate_convolution_windows();
  scatter_convolution_windows(kernels, conv, windows, state_indices, last_correct_step_indices);
  if (track_indices.defined())
    scatter_convolution_windows(kernels, conv, windows, track_indices, track_steps);
  commit_ple_verify_states(kernels, pool, state_indices,
                           VerifyCommitSteps{last_correct_step_indices, track_steps},
                           track_indices);
}

}  // namespace qvac_grid
