#include "qvac_grid/layers/attention/gdn_backend_core.h"
#include "qvac_grid/layers/attention/gdn_kernel_dispatcher.h"
#include "qvac_grid/layers/attention/gdn_attention_metadata.h"
#include "qvac_grid/layers/attention/gdn_replayssm_spec.h"
#include "qvac_grid/kernels/package_kernels.h"
#include "qvac_grid/kernels/triton_call_abi.h"
#include <c10/cuda/CUDAStream.h>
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
std::array<at::Tensor, 3> split_gdn_qkv(const PackageKernels& kernels,
    const at::Tensor& mixed, std::int64_t heads, std::int64_t value_heads,
    std::int64_t key_dim, std::int64_t value_dim) {
  const auto tokens = mixed.size(0);
  std::array<at::Tensor, 3> out{
      at::empty({1, tokens, heads, key_dim}, mixed.options()),
      at::empty({1, tokens, heads, key_dim}, mixed.options()),
      at::empty({1, tokens, value_heads, value_dim}, mixed.options())};
  if (tokens == 0) return out;
  require_triton_call_abi(kernels, "fused_qkv_split_gdn_prefill_kernel", "gating_v1");
  TritonLaunchArgs args;
  args.pointer(out[0]).pointer(out[1]).pointer(out[2]).pointer(mixed);
  // The plain split passes no gating tensors and zero strides.
  for (int i = 0; i < 7; ++i) args.none();
  for (int i = 0; i < 6; ++i) args.constexpr_int(0);
  args.constexpr_int(mixed.stride(0)).constexpr_int(mixed.stride(1))
      .constexpr_int(heads).constexpr_int(heads).constexpr_int(value_heads)
      .constexpr_int(key_dim).constexpr_int(key_dim).constexpr_int(value_dim)
      .constexpr_int(next_power_of_2(2 * heads * key_dim + value_heads * value_dim))
      .constexpr_bool(false)  // NORMALIZE_QK; recurrence still owns normalization
      .constexpr_int(next_power_of_2(heads)).constexpr_int(next_power_of_2(heads))
      .constexpr_int(next_power_of_2(key_dim)).constexpr_int(next_power_of_2(key_dim))
      .constexpr_int(next_power_of_2(value_heads * value_dim))
      .constexpr_bool(false).constexpr_int(next_power_of_2(value_heads));
  kernels.launch_triton("fused_qkv_split_gdn_prefill_kernel", args,
      options("'num_warps': 8, 'num_stages': 3, "), {u32(tokens), 1, 1}, current_stream(mixed.device()));
  return out;
}

GDNCoreOutput GDNBackendCore::forward_core(const GDNKernelDispatcher& dispatcher,
    const AutotuneTable* tuning, const at::Tensor& qkvz, const at::Tensor& ba,
    const GatedDeltaBatch& batch, const GDNLayerState& state,
    GDNCoreLayout layout) const {
  if (batch.target_verify)
    return verify_core(dispatcher, qkvz, ba, batch, state.convolution, state.temporal,
        state.intermediate_convolution, state.intermediate_temporal,
        layout.pdl, layout.strided_verify_qkv, state.replay, state.tuples);
  if (batch.decode)
    return decode_core(dispatcher, qkvz, ba, batch, state.convolution, state.temporal);
  if (!layout.recurrent_extend && !tuning)
    throw std::invalid_argument("GDN extend requires an autotune table");
  const auto HV = config_.num_value_heads, V = config_.value_dim;
  const auto conv_dim = 2 * config_.num_key_heads * config_.key_dim + HV * V;
  auto projected = qkvz.narrow(1, 0, conv_dim);
  if (layout.contiguous_extend_input) projected = projected.contiguous();
  const auto mixed = extend_convolution(projected, batch, state.convolution);
  const auto inputs = prepare_extend(mixed, ba.narrow(1, HV, HV), ba.narrow(1, 0, HV),
      layout.fused_extend_split);
  const auto core = layout.recurrent_extend
      ? dispatcher.recurrent_extend(inputs.q, inputs.k, inputs.v, inputs.g, inputs.beta,
                                    state.temporal, batch.cache_indices)
      : extend_recurrence(dispatcher, *tuning, inputs, batch, state.temporal);
  return {core, qkvz.narrow(1, conv_dim, HV * V).view({qkvz.size(0), HV, V})};
}

GDNCoreOutput GDNBackendCore::decode_core(const GDNKernelDispatcher& dispatcher,
    const at::Tensor& qkvz, const at::Tensor& ba, const GatedDeltaBatch& batch,
    const at::Tensor& conv_state, const at::Tensor& ssm_state) const {
  const auto inputs = gdn_convolution_decode(*layer_kernels_, config_, conv_weight_,
      conv_state, qkvz, ba, batch);
  return {dispatcher.packed_decode(inputs.mixed_qkv, inputs.a, inputs.b, a_log_, dt_bias_,
      ssm_state, batch.cache_indices, config_.num_key_heads, config_.key_dim,
      config_.value_dim), inputs.z};
}
GDNCoreOutput GDNBackendCore::verify_core(const GDNKernelDispatcher& dispatcher,
    const at::Tensor& qkvz, const at::Tensor& ba, const GatedDeltaBatch& batch,
    const at::Tensor& conv_state, const at::Tensor& ssm_state,
    const at::Tensor& conv_intermediate, const at::Tensor& ssm_intermediate,
    bool pdl, bool strided_qkv, const GDNReplaySSMRing& replay,
    const GDNVerifyTuples& tuples) const {
  const auto inputs = unpack_projections(qkvz, ba);
  const auto mixed = gdn_convolution_verify(*layer_kernels_, conv_weight_, conv_state,
      conv_intermediate, inputs.mixed_qkv, batch, pdl);
  const auto T = mixed.size(0), H = config_.num_key_heads, HV = config_.num_value_heads;
  const auto K = config_.key_dim, V = config_.value_dim;
  if (replay.defined()) {
    // ReplaySSM target verify on the strided split views (the ReplaySSM Triton
    // route accepts strides): output only, no per-draft snapshots; this
    // window's records are appended to the request ring.
    if (batch.retrieve_parent_token.defined())
      throw std::invalid_argument("--enable-linear-replayssm-spec supports a linear draft "
                                  "chain only; EAGLE tree verify needs the recurrent verify");
    if (!batch.replay_indices.defined() || batch.replay_indices.numel() != batch.num_sequences)
      throw std::logic_error("ReplaySSM verify metadata has no ring rows");
    const auto q = mixed.narrow(1, 0, H * K).view({T, H, K});
    const auto k = mixed.narrow(1, H * K, H * K).view({T, H, K});
    const auto v = mixed.narrow(1, 2 * H * K, HV * V).view({T, HV, V});
    const auto core = gdn_replayssm_spec_verify(*layer_kernels_, q, k, v,
        inputs.a.view({T, HV}), inputs.b.view({T, HV}), a_log_, dt_bias_, ssm_state, replay,
        batch.query_start_loc, batch.cache_indices, batch.replay_indices, batch.draft_tokens);
    return {core.view({1, T, HV, V}), inputs.z};
  }
  at::Tensor q, k, v;
  // The fused QKV split's size limit (8192) and strided verify capability.
  if (2 * H * K + HV * V <= 8192 && !strided_qkv) {
    const auto split = split_gdn_qkv(*layer_kernels_, mixed, H, HV, K, V);
    q = split[0]; k = split[1]; v = split[2];
  } else {
    q = mixed.narrow(1, 0, H * K).view({1, T, H, K});
    k = mixed.narrow(1, H * K, H * K).view({1, T, H, K});
    v = mixed.narrow(1, 2 * H * K, HV * V).view({1, T, HV, V});
  }
  return {dispatcher.target_verify(q, k, v, inputs.a, inputs.b, a_log_, dt_bias_,
      ssm_state, ssm_intermediate, batch, pdl, tuples), inputs.z};
}
at::Tensor GDNBackendCore::extend_convolution(const at::Tensor& mixed_qkv,
    const GatedDeltaBatch& batch, const at::Tensor& conv_state) const {
  const auto x = mixed_qkv.transpose(0, 1);
  // State tracking saves raw convolution inputs before convolution.
  if (batch.track_conv_indices.defined()) {
    const auto n = batch.track_conv_indices.size(0);
    conv_state.index_put_({batch.track_conv_dst},
        x.index_select(1, batch.track_conv_indices.flatten())
            .view({x.size(0), n, -1}).transpose(0, 1).to(conv_state.scalar_type()));
  }
  // causal_conv1d_fn uses empty_like: projection split views may contain
  // padding/gate columns, which must not enlarge the convolution allocation.
  auto output = at::empty_like(x);
  gdn_convolution_extend(*layer_kernels_, conv_weight_, conv_state, x, output, batch);
  return output.transpose(0, 1);
}

GDNExtendInputs GDNBackendCore::prepare_extend(const at::Tensor& mixed,
    const at::Tensor& a, const at::Tensor& b, bool fused_split) const {
  const auto T = mixed.size(0), H = config_.num_key_heads, HV = config_.num_value_heads;
  const auto K = config_.key_dim, V = config_.value_dim;
  GDNExtendInputs inputs;
  if (fused_split && 2 * H * K + HV * V <= 8192) {
    const auto split = split_gdn_qkv(*layer_kernels_, mixed, H, HV, K, V);
    inputs.q = split[0]; inputs.k = split[1]; inputs.v = split[2];
  } else {
    // Keep the split views. Each kernel backend owns materialization:
    // FlashInfer releases its unnormalized copies before recurrence, while
    // FLA's input_guard retains contiguous inputs for the whole chunk call.
    inputs.q = mixed.narrow(1, 0, H * K).view({1, T, H, K});
    inputs.k = mixed.narrow(1, H * K, H * K).view({1, T, H, K});
    inputs.v = mixed.narrow(1, 2 * H * K, HV * V).view({1, T, HV, V});
  }
  inputs.g = at::empty({1, T, HV}, mixed.options().dtype(at::kFloat));
  inputs.beta = at::empty_like(inputs.g);
  TritonLaunchArgs args;
  args.pointer(inputs.g).pointer(inputs.beta).pointer(a_log_).pointer(a).pointer(b).pointer(dt_bias_)
      .integer(1).integer(a.stride(0)).integer(b.stride(0))
      .constexpr_int(HV).constexpr_float(1.0).constexpr_float(20.0).constexpr_int(8);
  layer_kernels_->launch_triton("fused_gdn_gating_kernel", args,
      options("'num_warps': 1, "), {u32(T), 1, u32(cdiv(HV, 8))}, current_stream(mixed.device()));
  return inputs;
}

at::Tensor GDNBackendCore::extend_recurrence(const GDNKernelDispatcher& dispatcher,
    const AutotuneTable& tuning, const GDNExtendInputs& inputs,
    const GatedDeltaBatch& batch, const at::Tensor& ssm_state) const {
  const auto chunk = dispatcher.extend(tuning, inputs.q, inputs.k, inputs.v,
      inputs.g, inputs.beta, ssm_state, batch);
  // Unaligned rows take chunk/checkpoint state, then aligned rows take the
  // in-place final state. The metadata carries the dispatcher's state layout.
  if (batch.track_ssm_h_src.defined() && batch.track_ssm_h_src.numel() > 0) {
    if (!chunk.chunk_states.defined())
      throw std::logic_error("gated-delta extend tracking needs the chunk states");
    ssm_state.index_put_({batch.track_ssm_h_dst}, chunk.chunk_states.squeeze(0)
        .index_select(0, batch.track_ssm_h_src).to(ssm_state.scalar_type()));
  }
  if (batch.track_ssm_final_src.defined() && batch.track_ssm_final_src.numel() > 0)
    ssm_state.index_put_({batch.track_ssm_final_dst},
        ssm_state.index_select(0, batch.track_ssm_final_src));
  return chunk.output;
}

GDNConvolutionOutput GDNBackendCore::unpack_projections(
    const at::Tensor& qkvz, const at::Tensor& ba) const {
  const auto tokens = qkvz.size(0);
  const auto H = config_.num_key_heads, HV = config_.num_value_heads;
  const auto K = config_.key_dim, V = config_.value_dim;
  const auto conv_dim = 2 * H * K + HV * V;
  const auto bf16 = qkvz.options();
  const auto stream = current_stream(qkvz.device());
  // fused_qkvzba_split_reshape_cat_contiguous (speculative modes skip the
  // strided prefill views).
  at::Tensor mixed_qkv = at::empty({tokens, conv_dim}, bf16);
  at::Tensor z = at::empty({tokens, HV, V}, bf16);
  at::Tensor b = at::empty({tokens, HV}, ba.options());
  at::Tensor a = at::empty_like(b);
  {
    const std::int64_t v_per_group = HV / H;
    TritonLaunchArgs args;
    args.pointer(mixed_qkv).pointer(z).pointer(b).pointer(a).pointer(qkvz).pointer(ba)
        .integer(qkvz.stride(0)).integer(ba.stride(0))
        .constexpr_int(H).constexpr_int(HV).constexpr_int(K).constexpr_int(V)
        .constexpr_bool((v_per_group & (v_per_group - 1)) == 0);
    layer_kernels_->launch_triton("fused_qkvzba_split_reshape_cat_contiguous_kernel", args,
                           options("'num_warps': 1, 'num_stages': 3, "),
                           {u32(tokens), u32(H), 1}, stream);
  }
  return {mixed_qkv, z, b, a};
}
}  // namespace qvac_grid
