#include "qvac_grid/layers/attention/gdn_kernel_dispatcher.h"
#include "qvac_grid/layers/attention/gdn_attention_metadata.h"
#include "qvac_grid/kernels/package_kernels.h"
#include "qvac_grid/kernels/autotune_table.h"
#include "qvac_grid/kernels/triton_call_abi.h"
#ifdef QVAC_GRID_ENABLE_FLASHINFER_GDN_AOT
#include "qvac_grid/layers/attention/flashinfer_gdn_kernel.h"
#include "qvac_grid/layers/attention/flashinfer_gdn_prefill.h"
#endif
#include <cuda_runtime_api.h>
#include <c10/cuda/CUDAStream.h>
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace qvac_grid {
namespace {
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
}  // namespace

GDNPreparedQKV prepare_flashinfer_gdn_qkv(const PackageKernels& kernels,
    const at::Tensor& q, const at::Tensor& k, const at::Tensor& v) {
  if (q.dim() != 3 || k.sizes() != q.sizes() || v.dim() != 3 ||
      v.size(0) != q.size(0) || v.size(2) != q.size(2) ||
      q.size(0) <= 0 || q.size(1) <= 0 || v.size(1) <= 0 ||
      q.size(2) <= 0 || q.size(2) > 512 || !q.is_cuda() ||
      k.device() != q.device() || v.device() != q.device() ||
      k.scalar_type() != q.scalar_type() || v.scalar_type() != q.scalar_type())
    throw std::invalid_argument("GDN FlashInfer prepare requires equal CUDA Q/K [T,H,D], V [T,HV,D], D<=512");
  const auto T = q.size(0), H = q.size(1), HV = v.size(1), D = q.size(2);
  auto query = q, key = k, value = v;
  if (!q.is_contiguous() || !k.is_contiguous() || !v.is_contiguous()) {
    query = at::empty(q.sizes(), q.options());
    key = at::empty(k.sizes(), k.options());
    value = at::empty(v.sizes(), v.options());
    TritonLaunchArgs args;
    args.pointer(q).pointer(k).pointer(v).pointer(query).pointer(key).pointer(value);
    for (const auto& input : {q, k, v})
      for (int axis = 0; axis < 3; ++axis) args.integer(input.stride(axis));
    args.integer(T, false).constexpr_int(H).constexpr_int(HV).constexpr_int(D)
        .constexpr_int(16).constexpr_int(next_power_of_2(D));
    kernels.launch_triton("gdn_prefill_qkv_prepare_kernel", args,
        options("'num_warps': 4, 'num_stages': 2, "),
        {u32(cdiv(T, 16)), u32(H + HV), 1}, current_stream(q.device()));
  }
  const auto normalize = [&](const at::Tensor& input) {
    auto output = at::empty_like(input);
    const auto rows = input.numel() / D;
    TritonLaunchArgs args;
    args.pointer(input).pointer(output).float32(1.0e-6F).integer(rows, false)
        .constexpr_int(D).constexpr_int(16).constexpr_int(next_power_of_2(D));
    kernels.launch_triton("l2norm_fwd_kernel", args,
        options("'num_warps': 8, 'num_stages': 3, "),
        {u32(cdiv(rows, 16)), 1, 1}, current_stream(q.device()));
    return output;
  };
  return {normalize(query), normalize(key), value};
}

RecurrentLaunchConfig select_recurrent_launch_config(
    std::int64_t n, std::int64_t k, std::int64_t v, bool target_verify, int device_index) {
  int major = 0;
  if (const cudaError_t status =
          cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device_index);
      status != cudaSuccess)
    throw std::runtime_error(std::string("cudaDeviceGetAttribute(compute capability): ") +
                             cudaGetErrorString(status));
  // BV=4 for the dense intermediate-state verify of up to 64 sequences on SM90
  // (tuned on H100/H200; Blackwell is not bit-identical).
  if (target_verify && n > 0 && n <= 64 && k == 128 && v == 128 && major == 9)
    return {4, 1};
  return {std::min<std::int64_t>(next_power_of_2(v), 32), 1};
}

ChunkGatedDeltaOutput chunk_gated_delta_rule_fwd(
    const PackageKernels& kernels, const AutotuneTable& tuning, const at::Tensor& q,
    const at::Tensor& k, const at::Tensor& v, const at::Tensor& g, const at::Tensor& beta,
    const at::Tensor& ssm_states, const GatedDeltaBatch& batch) {
  const auto device = v.device();
  const auto stream = current_stream(device);
  const std::int64_t tokens = v.size(1);
  const std::int64_t H = q.size(2), HV = v.size(2);
  const std::int64_t K = q.size(3), V = v.size(3);
  // chunk_gated_delta_rule(q, k, v, g, beta, scale, initial_state, inplace,
  // cu_seqlens, use_qk_l2norm_in_kernel=True).
  auto l2norm = [&](const at::Tensor& input) {
    const at::Tensor rows = input.view({-1, input.size(-1)});
    at::Tensor out = at::empty_like(rows);
    const std::int64_t count = rows.size(0);
    TritonLaunchArgs args;
    args.pointer(rows).pointer(out).float32(1e-6f).integer(count, /*specialize=*/false)
        .constexpr_int(input.size(-1)).constexpr_int(16).constexpr_int(next_power_of_2(input.size(-1)));
    kernels.launch_triton("l2norm_fwd_kernel", args, options("'num_warps': 8, 'num_stages': 3, "),
                           {u32(cdiv(count, 16)), 1, 1}, stream);
    return out.view(input.sizes());
  };
  const at::Tensor qn = l2norm(q);
  const at::Tensor kn = l2norm(k);
  const std::int64_t bt = 64;
  at::Tensor g_cum = at::empty_like(g);
  {
    TritonLaunchArgs args;
    args.pointer(g).pointer(g_cum).none().pointer(batch.query_start_loc)
        .pointer(batch.chunk_indices_64).integer(tokens, false)
        .constexpr_int(1).constexpr_int(HV).constexpr_int(bt)
        .constexpr_bool(false).constexpr_bool(false).constexpr_bool(true).constexpr_bool(false);
    kernels.launch_triton("chunk_local_cumsum_scalar_kernel", args,
                           options("'num_warps': 8, 'num_stages': 3, "),
                           {u32(batch.num_chunks_64), u32(HV), 1}, stream);
  }
  const auto bf16 = v.options();
  at::Tensor A = at::zeros({1, tokens, HV, bt}, bf16);
  {
    const std::int64_t block_k =
        tuning.triton_config("chunk_gated_delta_rule_fwd_kkt_solve_kernel", "BK", {HV, H, K, 16});
    const std::int64_t warps =
        tuning.triton_config("chunk_gated_delta_rule_fwd_kkt_solve_kernel", "num_warps", {HV, H, K, 16});
    const std::int64_t stages =
        tuning.triton_config("chunk_gated_delta_rule_fwd_kkt_solve_kernel", "num_stages", {HV, H, K, 16});
    TritonLaunchArgs args;
    args.pointer(kn).pointer(g_cum).pointer(beta).pointer(A).pointer(batch.query_start_loc)
        .pointer(batch.chunk_indices_64).integer(tokens, false)
        .constexpr_int(HV).constexpr_int(H).constexpr_int(K).constexpr_int(bt).constexpr_int(16)
        .constexpr_int(block_k).constexpr_bool(true).constexpr_bool(true);
    kernels.launch_triton("chunk_gated_delta_rule_fwd_kkt_solve_kernel", args,
                           options("'num_warps': " + std::to_string(warps) +
                                   ", 'num_ctas': 1, 'num_stages': " + std::to_string(stages) +
                                   ", "),
                           {u32(batch.num_chunks_64), u32(HV), 1}, stream);
  }
  at::Tensor u = at::empty_like(v);
  at::Tensor w = at::empty({1, tokens, HV, K}, bf16);
  {
    TritonLaunchArgs args;
    args.pointer(kn).pointer(v).pointer(beta).pointer(w).pointer(u).pointer(A).pointer(g_cum)
        .pointer(batch.query_start_loc).pointer(batch.chunk_indices_64).integer(tokens, false)
        .constexpr_int(HV).constexpr_int(H).constexpr_int(K).constexpr_int(V).constexpr_int(bt)
        .constexpr_int(64).constexpr_int(64).constexpr_bool(true);
    kernels.launch_triton("recompute_w_u_fwd_kernel", args,
                           options("'num_warps': 4, 'num_stages': 3, "),
                           {u32(batch.num_chunks_64), u32(HV), 1}, stream);
  }
  const std::int64_t chunks = batch.num_chunks_64;
  at::Tensor h = at::empty({1, chunks, HV, V, K}, bf16);
  at::Tensor v_new = at::empty_like(u);
  {
    const std::int64_t block_v = 32;
    const std::int64_t nt_bucket = chunks <= 32 ? 0 : chunks <= 128 ? 1 : 2;
    TritonLaunchArgs args;
    args.pointer(kn).pointer(u).pointer(w).pointer(v_new).pointer(g_cum).none().pointer(h)
        .pointer(ssm_states).pointer(batch.cache_indices).integer(ssm_states.stride(0))
        .pointer(batch.query_start_loc).pointer(batch.chunk_offsets_64).none().none()
        .integer(0).integer(tokens, false)
        .constexpr_int(HV).constexpr_int(H).constexpr_int(K).constexpr_int(V).constexpr_int(bt)
        .constexpr_int(block_v)
        .constexpr_bool(true)    // USE_G
        .constexpr_bool(false)   // USE_GK
        .constexpr_bool(true)    // USE_INITIAL_STATE
        .constexpr_bool(true)    // INPLACE_UPDATE
        .constexpr_bool(true)    // SAVE_NEW_VALUE
        .constexpr_bool(true)    // IS_VARLEN
        .constexpr_int(nt_bucket)
        .constexpr_bool(false)   // USE_EXP2
        .constexpr_bool(false);  // TRACK_STATE
    kernels.launch_triton("chunk_gated_delta_rule_fwd_kernel_h_blockdim64", args,
                           options("'num_warps': 4, 'num_ctas': 1, 'num_stages': 2, "),
                           {u32(cdiv(V, block_v)), u32(batch.num_sequences * HV), 1}, stream);
  }
  return {chunk_gdn_output(kernels, qn, kn, v_new, h, g_cum, batch), h};
}

at::Tensor chunk_gdn_output(const PackageKernels& kernels,
    const at::Tensor& q, const at::Tensor& k, const at::Tensor& v,
    const at::Tensor& h, const at::Tensor& g, const GatedDeltaBatch& batch,
    const at::Tensor& out, const at::Tensor& output_indices) {
  if (out.defined() != output_indices.defined())
    throw std::invalid_argument("GDN out and output_indices must be supplied together");
  const auto H = q.size(2), HV = v.size(2), K = q.size(3), V = v.size(3);
  require_triton_call_abi(kernels, "chunk_fwd_kernel_o", "output_indices_v1");
  if (out.defined() &&
      (out.dim() != 4 || out.size(0) != 1 || q.size(0) != 1 ||
       out.size(2) != HV || out.size(3) != V || out.scalar_type() != v.scalar_type() ||
       out.device() != v.device() || !out.is_contiguous() ||
       output_indices.dim() != 1 || output_indices.numel() != v.size(1) ||
       output_indices.device() != v.device() || !output_indices.is_contiguous() ||
       (output_indices.scalar_type() != at::kInt && output_indices.scalar_type() != at::kLong)))
    throw std::invalid_argument("GDN mapped output requires packed output and one device index per token");
  at::Tensor o = out.defined() ? out : at::zeros_like(v);
  {
    const std::int64_t block_v = 64;
    TritonLaunchArgs args;
    args.pointer(q).pointer(k).pointer(v).pointer(h).pointer(g).pointer(o)
        .pointer(batch.query_start_loc).pointer(batch.chunk_indices_o)
        .float32(static_cast<float>(std::pow(static_cast<double>(K), -0.5))).integer(v.size(1), false)
        .constexpr_int(HV).constexpr_int(H).constexpr_int(K).constexpr_int(V)
        .constexpr_int(batch.chunk_o_bt).constexpr_int(next_power_of_2(K)).constexpr_int(block_v)
        .constexpr_bool(true).constexpr_bool(true);
    if (output_indices.defined()) args.pointer(output_indices);
    else args.none();
    args.constexpr_bool(output_indices.defined());
    kernels.launch_triton("chunk_fwd_kernel_o", args, options("'num_warps': 4, 'num_stages': 2, "),
                           {u32(cdiv(V, block_v)), u32(batch.num_chunks_o), u32(HV)}, current_stream(v.device()));
  }
  return o;
}

GDNKernelDispatcher::GDNKernelDispatcher(const PackageKernels& kernels, LinearAttnBackends backends,
                                       std::optional<GDNKernelConfig> config)
    : kernels_(kernels) {
  require_triton_call_abi(kernels, "fused_sigmoid_gating_delta_rule_update_kernel", "tuple_ring_v1");
  GDNKernelCapabilities capabilities;
  int major = 0;
  if (config) {
    if (config->key_heads <= 0 || config->value_heads <= 0 ||
        config->value_heads % config->key_heads != 0 ||
        config->key_dim <= 0 || config->value_dim <= 0)
      throw std::invalid_argument("invalid GDN kernel head configuration");
    capabilities.cuda = config->device.is_cuda();
    if (capabilities.cuda && cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor,
                                                    config->device.index()) != cudaSuccess)
      throw std::runtime_error("could not query GDN device capability");
    capabilities.flashinfer_target_verify = major == 9 || major == 10;
  }
  selection_ = resolve_gdn_kernels(backends, capabilities);
  // Additional implementations must be registered before selecting them;
  // never silently substitute a different kernel for a requested backend.
  if (selection_.decode != "triton" && selection_.decode != "flashinfer")
    throw std::invalid_argument("GDN decode kernel backend not implemented: " + selection_.decode);
  if (selection_.extend != "triton" && selection_.extend != "flashinfer")
    throw std::invalid_argument("GDN extend kernel backend not implemented: " + selection_.extend);
  if (selection_.decode == "flashinfer" || selection_.extend == "flashinfer" ||
      selection_.verify == "flashinfer") {
#ifdef QVAC_GRID_ENABLE_FLASHINFER_GDN_AOT
    if (!config || !capabilities.cuda)
      throw std::invalid_argument("FlashInfer GDN requires an explicit CUDA layer configuration");
    if (major < 9)
      throw std::invalid_argument("FlashInfer GDN requires SM90 or newer");
    if (selection_.decode == "flashinfer" && (config->key_dim != 128 || config->value_dim != 128))
      throw std::invalid_argument("FlashInfer GDN decode recipe supports head dimensions 128 only; wider pinned kernels have unqualified state updates");
    flashinfer_state_pool_ = major >= 10;
    flashinfer_ = std::make_unique<FlashInferGDNKernel>(kernels);
    if (selection_.extend == "flashinfer") {
      if (major != 9 || config->key_dim != 128 || config->value_dim != 128)
        throw std::invalid_argument("--linear-attn-prefill-backend flashinfer (including "
            "--linear-attn-backend flashinfer): packaged FlashInfer GDN prefill requires "
            "SM90 and head dimensions 128");
      flashinfer_prefill_ = std::make_unique<FlashInferGDNPrefill>(
          kernels, config->device, config->key_heads, config->value_heads);
    }
#else
    throw std::invalid_argument("FlashInfer GDN requires the FlashInfer runtime build");
#endif
  }
}

GDNKernelDispatcher::~GDNKernelDispatcher() = default;

at::Tensor GDNKernelDispatcher::packed_decode(
    const at::Tensor& mixed_qkv, const at::Tensor& a, const at::Tensor& b,
    const at::Tensor& a_log, const at::Tensor& dt_bias, const at::Tensor& ssm_states,
    const at::Tensor& cache_indices, std::int64_t H, std::int64_t K, std::int64_t V) const {
#ifdef QVAC_GRID_ENABLE_FLASHINFER_GDN_AOT
  if (selection_.decode == "flashinfer") {
    const auto B = mixed_qkv.size(0), HV = a_log.numel();
    const auto q = mixed_qkv.narrow(1, 0, H * K).reshape({B, 1, H, K});
    const auto k = mixed_qkv.narrow(1, H * K, H * K).reshape({B, 1, H, K});
    const auto v = mixed_qkv.narrow(1, 2 * H * K, HV * V).reshape({B, 1, HV, V});
    return flashinfer_->decode(q, k, v, a.reshape({B, 1, HV}), b.reshape({B, 1, HV}),
        a_log, dt_bias, ssm_states, cache_indices, flashinfer_state_pool_);
  }
#endif
  const auto stream = current_stream(mixed_qkv.device());
  const auto bf16 = mixed_qkv.options();
  const auto batch_size = mixed_qkv.size(0), HV = a_log.numel();
  at::Tensor out = at::empty({batch_size, 1, HV, V}, bf16);
  {
    const std::int64_t block_v = std::min<std::int64_t>(next_power_of_2(V), 32);
    TritonLaunchArgs args;
    args.pointer(mixed_qkv).pointer(a).pointer(b).pointer(a_log).pointer(dt_bias).pointer(out)
        .pointer(ssm_states).pointer(ssm_states).pointer(cache_indices)
        .float32(static_cast<float>(std::pow(static_cast<double>(K), -0.5)))
        .constexpr_int(mixed_qkv.stride(0)).constexpr_int(a.stride(0)).constexpr_int(b.stride(0))
        .constexpr_int(ssm_states.stride(0)).constexpr_int(ssm_states.stride(0))
        .constexpr_int(cache_indices.stride(0))
        .constexpr_int(H).constexpr_int(HV).constexpr_int(K).constexpr_int(V)
        .constexpr_int(next_power_of_2(K)).constexpr_int(block_v).constexpr_float(20.0)
        .constexpr_bool(true);
    kernels_.launch_triton("fused_recurrent_gated_delta_rule_packed_decode_kernel", args,
                           options("'num_warps': 1, 'num_stages': 3, "),
                           {u32(cdiv(V, block_v)), u32(batch_size * HV), 1}, stream);
  }
  return out;  // [B, 1, HV, V]
}

at::Tensor GDNKernelDispatcher::target_verify(
    const at::Tensor& q, const at::Tensor& k, const at::Tensor& v,
    const at::Tensor& a, const at::Tensor& b, const at::Tensor& a_log,
    const at::Tensor& dt_bias, const at::Tensor& ssm_states,
    const at::Tensor& inter_states, const GatedDeltaBatch& batch, bool pdl,
    const GDNVerifyTuples& tuples) const {
  const bool cache_tuples = tuples.defined();
  if (cache_tuples) {
    // Only the Triton verify kernel writes the tuple ring; any other kernel
    // would leave it stale and the replay would commit a wrong state.
    if (selection_.verify != "triton")
      throw std::invalid_argument("the lossless GDN tuple verify requires the Triton verify "
                                  "kernel, but --linear-attn-verify-backend resolved to " +
                                  selection_.verify);
    // The replay follows one linear chain and cannot honour tree parents.
    if (batch.retrieve_parent_token.defined())
      throw std::invalid_argument("the lossless GDN tuple verify got an EAGLE tree verify "
                                  "batch; it supports --speculative-eagle-topk 1 only");
    if (inter_states.defined())
      throw std::invalid_argument("GDN verify writes either per-draft states or tuples");
  }
#ifdef QVAC_GRID_ENABLE_FLASHINFER_GDN_AOT
  if (!cache_tuples &&
      selection_.target_verify(batch.retrieve_parent_token.defined()) == "flashinfer")
    return flashinfer_->target_verify(q, k, v, a, b, a_log, dt_bias, ssm_states,
                                     inter_states, batch);
#endif
  const auto stream = current_stream(q.device());
  const auto bf16 = q.options();
  const auto tokens = q.size(1), H = q.size(2), HV = v.size(2);
  const auto K = q.size(3), V = v.size(3), N = batch.num_sequences;
  if (cache_tuples &&
      (tuples.u.dim() != 4 || tuples.u.size(2) != HV || tuples.u.size(3) != V ||
       tuples.k.dim() != 4 || tuples.k.sizes().slice(0, 3) != tuples.u.sizes().slice(0, 3) ||
       tuples.k.size(3) != K || tuples.g.sizes() != tuples.u.sizes().slice(0, 3) ||
       !tuples.u.is_contiguous() || !tuples.k.is_contiguous() || !tuples.g.is_contiguous()))
    throw std::invalid_argument("GDN verify tuples must be contiguous per-layer "
                                "[rows, steps, HV, V|K|-] rows");
  at::Tensor out = at::empty({1, 1, tokens, HV, V}, bf16);
  {
    // The tuple verify tiles exactly like the snapshot verify it replaces, so
    // its outputs stay bit-identical.
    const RecurrentLaunchConfig launch = select_recurrent_launch_config(
        N, K, V, /*target_verify=*/true, q.device().index());
    const std::int64_t block_k = next_power_of_2(K), block_v = launch.block_v;
    // The tuple rows keep the allocated per-request pitch in dim 1.
    const std::int64_t cache_steps =
        cache_tuples ? tuples.u.size(1) : inter_states.stride(0) / (HV * K * V);
    TritonLaunchArgs args;
    args.pointer(a_log).pointer(a).pointer(dt_bias)
        .float32(1.0F).float32(20.0F).float32(0.0F)
        .pointer(q).pointer(k).pointer(v).pointer(b).pointer(out)
        .pointer(ssm_states).pointer(batch.cache_indices).integer(ssm_states.stride(0))
        .pointer(batch.query_start_loc);
    if (cache_tuples) args.none();
    else args.pointer(inter_states);
    args.pointer(batch.intermediate_indices).integer(cache_steps);
    if (batch.retrieve_parent_token.defined())
      args.pointer(batch.retrieve_parent_token)
          .constexpr_int(batch.retrieve_parent_token.stride(0))
          .constexpr_int(batch.retrieve_parent_token.stride(1));
    else
      args.none().constexpr_int(0).constexpr_int(0);
    args.float32(static_cast<float>(std::pow(static_cast<double>(K), -0.5)))
        .integer(tokens, /*specialize=*/false)  // listed in do_not_specialize
        .integer(a.stride(0)).integer(q.stride(1)).integer(k.stride(1))
        .integer(v.stride(1)).integer(b.stride(0))
        .constexpr_int(next_power_of_2(tokens)).constexpr_int(1)
        .constexpr_int(H).constexpr_int(HV).constexpr_int(K).constexpr_int(V)
        .constexpr_int(block_k).constexpr_int(block_v)
        .constexpr_bool(true)    // USE_INITIAL_STATE
        .constexpr_bool(true)    // USE_QK_L2NORM_IN_KERNEL
        .constexpr_bool(true)    // IS_VARLEN
        .constexpr_bool(false)   // IS_KDA
        .constexpr_bool(false)   // USE_LOWER_BOUND
        .constexpr_bool(true)    // DISABLE_STATE_UPDATE
        .constexpr_bool(!cache_tuples)  // CACHE_INTERMEDIATE_STATES
        .constexpr_bool(batch.retrieve_parent_token.defined())  // HAS_EAGLE_TREE_CUSTOM_ATTN_MASK
        .none().none().none().none()  // replayssm rings
        .constexpr_int(0).constexpr_int(0).constexpr_int(0).constexpr_int(0)
        .constexpr_int(0)        // MAX_CACHE_LEN
        .constexpr_bool(false);  // CACHE_RING
    // The kernel takes ring_indices/SEPARATE_RING_INDEX before the grid flags.
    // Dense intermediate-state verification does not write ReplaySSM rings.
    args.none().constexpr_bool(false)
        .constexpr_bool(true)    // SPLIT_N_HV_GRID
        .constexpr_bool(pdl)     // USE_GDC
        .constexpr_bool(false)   // MATCH_CUTEDSL_DECODE (KDA only)
        .constexpr_bool(false);  // ROUND_STATE_TO_BF16 (match_cutedsl_decode only)
    if (cache_tuples) args.pointer(tuples.u).pointer(tuples.k).pointer(tuples.g);
    else args.none().none().none();
    args.constexpr_bool(cache_tuples);  // CACHE_U_TUPLES
    kernels_.launch_triton("fused_sigmoid_gating_delta_rule_update_kernel", args,
                           options("'num_warps': " + std::to_string(launch.num_warps) +
                                   ", 'num_stages': 3, " + (pdl ? "'launch_pdl': True, " : "")),
                           {u32(cdiv(V, block_v)), u32(N), u32(HV)}, stream);
  }
  return out.squeeze(0);  // [1, T, HV, V]
}

at::Tensor GDNKernelDispatcher::recurrent_extend(
    const at::Tensor& q, const at::Tensor& k, const at::Tensor& v,
    const at::Tensor& g, const at::Tensor& beta,
    const at::Tensor& ssm_states, const at::Tensor& cache_indices) const {
  if (selection_.extend != "triton")
    throw std::invalid_argument("GDN recurrent extend requires the Triton backend");
  if (q.dim() != 4 || k.sizes() != q.sizes() || v.dim() != 4 ||
      q.size(0) <= 0 || q.size(1) <= 0 || q.size(2) <= 0 || q.size(3) <= 0 ||
      v.size(0) != q.size(0) || v.size(1) != q.size(1) || v.size(2) <= 0 ||
      v.size(2) % q.size(2) != 0 || v.size(3) <= 0)
    throw std::invalid_argument("GDN recurrent extend requires [B,T,H,K] Q/K and [B,T,HV,V] values");
  const auto B = q.size(0), T = q.size(1), H = q.size(2), K = q.size(3);
  const auto HV = v.size(2), V = v.size(3);
  if (g.sizes() != at::IntArrayRef({B,T,HV}) ||
      (beta.sizes() != g.sizes() && beta.sizes() != v.sizes()) ||
      ssm_states.dim() != 4 || ssm_states.size(1) != HV ||
      ssm_states.size(2) != V || ssm_states.size(3) != K ||
      ssm_states.scalar_type() != at::kFloat ||
      cache_indices.dim() != 1 || cache_indices.numel() != B ||
      (cache_indices.scalar_type() != at::kInt && cache_indices.scalar_type() != at::kLong))
    throw std::invalid_argument("GDN recurrent extend has incompatible gates, FP32 state pool or cache indices");
  for (const auto& input : {q,k,v,g,beta,ssm_states,cache_indices})
    if (!input.is_cuda() || input.device() != q.device())
      throw std::invalid_argument("GDN recurrent extend inputs must share a CUDA device");
  // FLA's input_guard supplies contiguous inputs. Index values remain on the
  // device, so graph replay can select different rows without host reads.
  const auto query = q.contiguous(), key = k.contiguous(), value = v.contiguous();
  const auto decay = g.contiguous(), gate = beta.contiguous();
  const auto indices = cache_indices.to(at::kLong);
  const auto initial = ssm_states.index_select(0, indices).contiguous();
  auto final_state = at::empty_like(initial);
  auto output = at::empty(v.sizes(), q.options());
  const auto BK = next_power_of_2(K), BV = std::min<std::int64_t>(next_power_of_2(V), 32);
  TritonLaunchArgs args;
  args.pointer(query).pointer(key).pointer(value).pointer(decay).pointer(gate)
      .pointer(output).pointer(initial).pointer(final_state).none()
      .float32(1.0F / std::sqrt(static_cast<float>(K)))
      .integer(T, false).constexpr_int(B).constexpr_int(H).constexpr_int(HV)
      .constexpr_int(K).constexpr_int(V).constexpr_int(BK).constexpr_int(BV)
      .constexpr_bool(true).constexpr_bool(true).constexpr_bool(beta.dim() == v.dim())
      .constexpr_bool(true).constexpr_bool(false).constexpr_bool(false);
  kernels_.launch_triton("fused_recurrent_gated_delta_rule_fwd_kernel", args,
      options("'num_warps': 1, 'num_stages': 3, "),
      {u32(cdiv(K, BK)), u32(cdiv(V, BV)), u32(B * HV)}, current_stream(q.device()));
  ssm_states.index_copy_(0, indices, final_state);
  return output;
}

ChunkGatedDeltaOutput GDNKernelDispatcher::extend(
    const AutotuneTable& tuning, const at::Tensor& q, const at::Tensor& k,
    const at::Tensor& v, const at::Tensor& g, const at::Tensor& beta,
    const at::Tensor& ssm_states, const GatedDeltaBatch& batch) const {
#ifdef QVAC_GRID_ENABLE_FLASHINFER_GDN_AOT
  if (flashinfer_prefill_) {
    if (q.size(0) != 1 || ssm_states.scalar_type() != at::kFloat ||
        batch.extend_lens_cpu.size() != static_cast<std::size_t>(batch.num_sequences))
      throw std::invalid_argument("FlashInfer GDN extend requires packed tokens, FP32 state and host sequence lengths");
    const auto prepared = prepare_flashinfer_gdn_qkv(
        kernels_, q.squeeze(0), k.squeeze(0), v.squeeze(0));
    const auto alpha = g.squeeze(0).to(at::kFloat).exp();
    const auto beta_fi = beta.squeeze(0).to(at::kFloat);
    const auto indices = batch.cache_indices.clamp_min(0).to(at::kLong);
    const auto initial = ssm_states.index_select(0, indices).contiguous();
    auto final_state = at::empty_like(initial);
    FlashInferGDNPrefill::StateCheckpoints checkpoints;
    if (batch.num_checkpoints > 0) {
      checkpoints.states = at::empty({batch.num_checkpoints, v.size(2), v.size(3), q.size(3)},
                                    ssm_states.options());
      checkpoints.cu_starts = batch.checkpoint_cu_starts;
      checkpoints.every_n_tokens = batch.checkpoint_every_n_tokens;
    }
    auto output = flashinfer_prefill_->forward_packed(
        prepared.q, prepared.k, prepared.v, alpha, beta_fi,
        initial, batch.extend_lens_cpu, final_state,
        batch.num_checkpoints > 0 ? &checkpoints : nullptr);
    auto state = ssm_states;
    state.index_copy_(0, indices, final_state);
    return {output.unsqueeze(0), checkpoints.states.defined()
        ? checkpoints.states.unsqueeze(0) : at::Tensor()};
  }
#endif
  // The chunk kernels take contiguous inputs.
  return chunk_gated_delta_rule_fwd(kernels_, tuning, q.contiguous(), k.contiguous(),
      v.contiguous(), g.contiguous(), beta.contiguous(), ssm_states, batch);
}
}  // namespace qvac_grid
