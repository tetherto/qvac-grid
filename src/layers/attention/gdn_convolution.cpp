#include "qvac_grid/layers/attention/gdn_convolution.h"
#include "qvac_grid/layers/attention/gdn_attention_metadata.h"
#include "qvac_grid/kernels/package_kernels.h"
#include "qvac_grid/layers/attention/gated_delta_config.h"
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

}  // namespace
GDNConvolutionOutput gdn_convolution_decode(
    const PackageKernels& kernels, const GatedDeltaConfig& config,
    const at::Tensor& weight, const at::Tensor& conv_states,
    const at::Tensor& qkvz, const at::Tensor& ba, const GatedDeltaBatch& batch) {
  const auto device = qkvz.device();
  const auto stream = current_stream(device);
  const std::int64_t batch_size = qkvz.size(0);
  const std::int64_t H = config.num_key_heads, HV = config.num_value_heads;
  const std::int64_t K = config.key_dim, V = config.value_dim;
  const std::int64_t conv_dim = 2 * H * K + HV * V;
  const auto bf16 = qkvz.options();
  at::Tensor mixed_qkv = at::empty({batch_size, conv_dim}, bf16);
  at::Tensor z = at::empty({batch_size, HV, V}, bf16);
  at::Tensor b = at::empty({batch_size, HV}, bf16);
  at::Tensor a = at::empty({batch_size, HV}, bf16);
  {
    const std::int64_t block = 256;
    TritonLaunchArgs args;
    args.pointer(mixed_qkv).pointer(z).pointer(b).pointer(a).pointer(qkvz).pointer(ba)
        .pointer(conv_states).pointer(weight).none().pointer(batch.cache_indices)
        .constexpr_int(qkvz.stride(0)).constexpr_int(qkvz.stride(1))
        .constexpr_int(ba.stride(0)).constexpr_int(ba.stride(1))
        .constexpr_int(conv_states.stride(0)).constexpr_int(conv_states.stride(1))
        .constexpr_int(conv_states.stride(2))
        .constexpr_int(weight.stride(0)).constexpr_int(weight.stride(1))
        .constexpr_int(batch.cache_indices.stride(0))
        .constexpr_int(conv_dim).constexpr_int(HV * V).constexpr_int(HV)
        .constexpr_int(conv_states.size(0)).constexpr_int(config.conv_kernel - 1)
        .constexpr_int(config.conv_kernel).constexpr_bool(false).constexpr_bool(true)
        .constexpr_int(-1).constexpr_int(block);
    kernels.launch_triton("_fused_qkvzba_causal_conv1d_update_contiguous_kernel", args,
                           options("'num_warps': 8, 'num_stages': 2, "),
                           {u32(batch_size), u32(cdiv(conv_dim, block)), 1}, stream);
  }
  return {mixed_qkv, z, b, a};
}
void gdn_convolution_extend(const PackageKernels& kernels,
    const at::Tensor& weight, const at::Tensor& conv_states,
    const at::Tensor& x, const at::Tensor& conv_out, const GatedDeltaBatch& batch) {
  const auto conv_dim = x.size(0), tokens = x.size(1);
  const auto stream = current_stream(x.device());
  {
    const std::int64_t block_m = 8, block_n = 256;
    TritonLaunchArgs args;
    args.pointer(x).pointer(weight).none().pointer(conv_states)
        .pointer(batch.cache_indices).pointer(batch.has_initial_state)
        .pointer(batch.query_start_loc).pointer(conv_out)
        .none()                       // block_table (None for a rectangular grid)
        .constexpr_int(conv_dim).annotated_int32(tokens)
        .constexpr_int(conv_states.size(0))
        .constexpr_int(0).constexpr_int(x.stride(0)).constexpr_int(x.stride(1))
        .constexpr_int(weight.stride(0)).constexpr_int(weight.stride(1))
        .constexpr_int(conv_states.stride(0)).constexpr_int(conv_states.stride(1))
        .constexpr_int(conv_states.stride(2))
        .constexpr_int(0).constexpr_int(conv_out.stride(0)).constexpr_int(conv_out.stride(1))
        .constexpr_int(-1)            // pad_slot_id
        .constexpr_bool(false)        // HAS_BIAS
        .constexpr_int(weight.size(1))
        .constexpr_bool(true)         // SILU
        .constexpr_bool(true)         // HAS_INITIAL_STATES
        .constexpr_bool(true)         // HAS_CACHE
        .constexpr_bool(true)         // IS_CONTINUOUS_BATCHING
        .constexpr_bool(true)         // USE_PAD_SLOT
        .constexpr_int(next_power_of_2(weight.size(1) - 1))
        .constexpr_int(block_m).constexpr_int(block_n)
        .constexpr_bool(false);       // USE_BLOCK_TABLE
    kernels.launch_triton("_causal_conv1d_fwd_kernel", args, options("'num_stages': 2, "),
                           {u32(batch.num_sequences), u32(cdiv(batch.max_extend_len, block_m)),
                            u32(cdiv(conv_dim, block_n))},
                           stream);
  }
}
at::Tensor gdn_convolution_verify(const PackageKernels& kernels,
    const at::Tensor& weight, const at::Tensor& conv_states,
    const at::Tensor& windows, const at::Tensor& mixed_qkv,
    const GatedDeltaBatch& batch, bool pdl) {
  const auto N = batch.num_sequences, D = batch.draft_tokens;
  const auto conv_dim = mixed_qkv.size(1);
  const auto stream = current_stream(mixed_qkv.device());
  // causal_conv1d_update over [N, dim, D] with per-step conv windows saved.
  const at::Tensor x = mixed_qkv.view({N, D, conv_dim}).transpose(1, 2);
  at::Tensor conv_out = at::empty_like(x);
  {
    const std::int64_t width = weight.size(1), state_len = width - 1;
    const std::int64_t block_n = 256;
    const at::Tensor state_indices = batch.cache_indices.narrow(0, 0, N);
    const at::Tensor inter_indices = batch.intermediate_indices.narrow(0, 0, N);
    const bool tree = batch.retrieve_next_token.defined();
    // Write the overlapping width-4 chain windows as one tile when step t and
    // window column t have the same stride into the backing row.
    const bool dedup_window = !tree && width == 4 && windows.stride(1) == windows.stride(3);
    const auto optional = [](TritonLaunchArgs& launch, const at::Tensor& tensor) -> TritonLaunchArgs& {
      return tensor.defined() ? launch.pointer(tensor) : launch.none();
    };
    const auto stride = [](const at::Tensor& tensor, int dim) -> std::int64_t {
      return tensor.defined() ? tensor.stride(dim) : 0;
    };
    TritonLaunchArgs args;
    args.pointer(x).pointer(weight).none().pointer(conv_states).none()
        .pointer(state_indices).none().pointer(windows).pointer(inter_indices);
    optional(args, batch.retrieve_next_token);
    optional(args, batch.retrieve_next_sibling);
    optional(args, batch.retrieve_parent_token);
    args.pointer(conv_out).annotated_int(static_cast<std::int32_t>(N))
        .constexpr_int(conv_dim).constexpr_int(D).constexpr_int(state_len)
        .constexpr_int(conv_states.size(0))
        .constexpr_int(x.stride(0)).constexpr_int(x.stride(1)).constexpr_int(x.stride(2))
        .constexpr_int(weight.stride(0)).constexpr_int(weight.stride(1))
        .constexpr_int(conv_states.stride(0)).constexpr_int(conv_states.stride(1))
        .constexpr_int(conv_states.stride(2)).constexpr_int(state_indices.stride(0))
        .constexpr_int(windows.stride(0)).constexpr_int(windows.stride(1))
        .constexpr_int(windows.stride(2)).constexpr_int(windows.stride(3))
        .constexpr_int(inter_indices.stride(0))
        .constexpr_int(stride(batch.retrieve_next_token, 0))
        .constexpr_int(stride(batch.retrieve_next_token, 1))
        .constexpr_int(stride(batch.retrieve_next_sibling, 0))
        .constexpr_int(stride(batch.retrieve_next_sibling, 1))
        .constexpr_int(stride(batch.retrieve_parent_token, 0))
        .constexpr_int(stride(batch.retrieve_parent_token, 1))
        .constexpr_int(conv_out.stride(0)).constexpr_int(conv_out.stride(1))
        .constexpr_int(conv_out.stride(2))
        .constexpr_int(-1)                       // pad_slot_id
        .constexpr_bool(false)                   // HAS_BIAS
        .constexpr_int(width)                    // KERNEL_WIDTH
        .constexpr_bool(true)                    // SILU_ACTIVATION
        .constexpr_bool(true)                    // IS_CONTINUOUS_BATCHING
        .constexpr_bool(false)                   // IS_SPEC_DECODING (num_accept_tokens)
        .constexpr_int(next_power_of_2(state_len))
        .constexpr_int(next_power_of_2(D))
        .constexpr_bool(true)                    // USE_PAD_SLOT
        .constexpr_int(block_n)
        .constexpr_bool(true)                    // SAVE_INTERMEDIATE
        .constexpr_bool(tree)                    // HAS_EAGLE_TREE_CUSTOM_ATTN_MASK
        .constexpr_bool(pdl);                    // USE_GDC
    if (dedup_window) {
      args.constexpr_bool(true)                   // DEDUP_CONV_WINDOW
          .constexpr_int(next_power_of_2(D + width - 2));  // NP2_WINDOW_COLS
    }
    kernels.launch_triton("_causal_conv1d_update_kernel", args,
                           options(pdl ? "'launch_pdl': True, " : ""),
                           {u32(N), u32(cdiv(conv_dim, block_n)), 1}, stream);
  }
  return conv_out.transpose(1, 2).reshape({N * D, conv_dim});
}
}  // namespace qvac_grid
