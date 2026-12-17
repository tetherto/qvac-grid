#include "qvac_grid/layers/attention/flashinfer_gdn_prefill.h"
#include "qvac_grid/layers/attention/flashinfer_workspace.h"

#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime_api.h>
#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/extra/c_env_api.h>
#include <tvm/ffi/function.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace qvac_grid {
namespace {

constexpr std::int64_t kHeadDim = 128;
constexpr std::int64_t kTile = 64;
// The CP chunk length the module is warmed up with; the kernels take the
// length as a run-time argument.
constexpr std::int64_t kContextParallelChunk = 512;

struct DlView {
  std::vector<std::int64_t> shape;
  std::vector<std::int64_t> strides;
  DLTensor tensor{};

  explicit DlView(const at::Tensor& value) {
    shape.assign(value.sizes().begin(), value.sizes().end());
    strides.assign(value.strides().begin(), value.strides().end());
    tensor.data = value.data_ptr();
    tensor.device = {
        value.is_cuda() ? kDLCUDA : kDLCPU,
        static_cast<std::int32_t>(value.is_cuda() ? value.get_device() : 0)};
    tensor.ndim = static_cast<std::int32_t>(value.dim());
    switch (value.scalar_type()) {
      case at::kBFloat16:
        tensor.dtype = {kDLBfloat, 16, 1};
        break;
      case at::kFloat:
        tensor.dtype = {kDLFloat, 32, 1};
        break;
      case at::kInt:
        tensor.dtype = {kDLInt, 32, 1};
        break;
      case at::kLong:
        tensor.dtype = {kDLInt, 64, 1};
        break;
      case at::kByte:
        tensor.dtype = {kDLUInt, 8, 1};
        break;
      default:
        throw std::invalid_argument("unsupported FlashInfer TVM-FFI dtype");
    }
    tensor.shape = shape.data();
    tensor.strides = strides.data();
    tensor.byte_offset = 0;
  }

  [[nodiscard]] tvm::ffi::TensorView view() const {
    return tvm::ffi::TensorView(&tensor);
  }
};

class TvmStreamScope final {
 public:
  explicit TvmStreamScope(const at::Device& device) : device_(device.index()) {
    if (cudaGetDevice(&previous_device_) != cudaSuccess ||
        cudaSetDevice(device_) != cudaSuccess) {
      throw std::runtime_error("CUDA device selection failed for GDN AOT call");
    }
    const auto stream = c10::cuda::getCurrentCUDAStream(device_);
    current_ = stream.stream();
    if (TVMFFIEnvSetStream(kDLCUDA, device_, current_, &previous_) != 0) {
      cudaSetDevice(previous_device_);
      throw std::runtime_error("TVMFFIEnvSetStream failed for GDN AOT call");
    }
  }
  ~TvmStreamScope() {
    TVMFFIEnvSetStream(kDLCUDA, device_, previous_, nullptr);
    cudaSetDevice(previous_device_);
  }

  [[nodiscard]] void* get() const { return current_; }

 private:
  std::int32_t device_;
  int previous_device_{};
  TVMFFIStreamHandle current_{nullptr};
  TVMFFIStreamHandle previous_{nullptr};
};

std::int64_t ceiling_divide(std::int64_t value, std::int64_t divisor) {
  return (value + divisor - 1) / divisor;
}

// Typed view of the named byte cache.
at::Tensor cp_workspace(std::string_view name, at::IntArrayRef shape,
    const at::TensorOptions& options) {
  std::int64_t elements = 1;
  for (const auto size : shape) elements *= size;
  const auto type = c10::typeMetaToScalarType(options.dtype());
  const auto bytes = elements * static_cast<std::int64_t>(c10::elementSize(type));
  return flashinfer_cache_buffer(name, bytes, options.device())
      .narrow(0, 0, bytes).view(type).view(shape);
}

std::int64_t packed_chunk_bound(
    std::int64_t sequences,
    std::int64_t tokens,
    std::int64_t chunk_size) {
  const std::int64_t mandatory_chunks = std::min(sequences, tokens);
  return mandatory_chunks + (tokens - mandatory_chunks) / chunk_size;
}

// The CP chunk length for cp_delta_rule_dsl_sm90: max_seqlen is the total
// token count, granularity 512, the default (SM90) fixup-to-prefill ratio
// 1/1.
std::int64_t choose_cp_chunk_len(std::int64_t tokens, std::int64_t sequences,
                                 std::int64_t heads, std::int64_t sms,
                                 std::int64_t threshold_denominator) {
  constexpr std::int64_t kBlock = 64;
  constexpr std::int64_t kGranularity = 512;
  const std::int64_t max_seqlen = tokens;
  const std::int64_t approx_ctas = ceiling_divide(tokens, kGranularity) * heads;
  if (approx_ctas * threshold_denominator < sms) {
    const std::int64_t square = max_seqlen * kBlock;
    auto balanced = static_cast<std::int64_t>(std::sqrt(static_cast<double>(square)));
    while (balanced * balanced > square) --balanced;
    while ((balanced + 1) * (balanced + 1) <= square) ++balanced;
    if (balanced * balanced < square) ++balanced;
    return std::max(kBlock, ceiling_divide(balanced, kBlock) * kBlock);
  }
  const std::int64_t target_chunks = std::max<std::int64_t>(1, sms / heads);
  const std::int64_t remaining_seqlen = std::max<std::int64_t>(0, tokens - max_seqlen);
  const std::int64_t remaining_seqs = std::max<std::int64_t>(0, sequences - 1);
  const auto bound = [&](std::int64_t chunk) {
    return ceiling_divide(max_seqlen, chunk) +
           packed_chunk_bound(remaining_seqs, remaining_seqlen, chunk);
  };
  std::int64_t lo = 1;
  std::int64_t hi = std::max<std::int64_t>(1, ceiling_divide(max_seqlen, kGranularity));
  while (lo < hi) {
    const std::int64_t mid = (lo + hi) / 2;
    if (bound(mid * kGranularity) <= target_chunks) hi = mid;
    else lo = mid + 1;
  }
  return lo * kGranularity;
}

// chunk_gated_delta_rule's checkpoint checks, shared by the CP and non-CP
// paths: float32 [*, HV, D, D] states and int64 [sequences + 1] starts on the
// device, every_n_tokens a positive multiple of the 64-token tile.
void check_state_checkpoints(
    const FlashInferGDNPrefill::StateCheckpoints& checkpoints,
    std::int64_t sequences, std::int64_t value_heads, const at::Device& device) {
  if (checkpoints.every_n_tokens <= 0 || checkpoints.every_n_tokens % kTile != 0 ||
      checkpoints.states.dim() != 4 || checkpoints.states.size(0) <= 0 ||
      checkpoints.states.size(1) != value_heads ||
      checkpoints.states.size(2) != kHeadDim || checkpoints.states.size(3) != kHeadDim ||
      checkpoints.states.scalar_type() != at::kFloat ||
      !checkpoints.states.is_contiguous() || checkpoints.states.device() != device ||
      checkpoints.cu_starts.sizes() != at::IntArrayRef({sequences + 1}) ||
      checkpoints.cu_starts.scalar_type() != at::kLong ||
      checkpoints.cu_starts.device() != device) {
    throw std::invalid_argument("invalid FlashInfer GDN state checkpoints");
  }
}

}  // namespace

FlashInferGDNPrefill::FlashInferGDNPrefill(
    const PackageKernels& kernels,
    const at::Device& device,
    std::int64_t key_heads,
    std::int64_t value_heads)
    : kernels_(&kernels),
      device_(device),
      key_heads_(key_heads),
      value_heads_(value_heads) {
  // The exported fixup is the hmma variant, which FlashInfer selects for more
  // than 16 value heads (tools/aot/cute_dsl_kernels.py flashinfer_gdn_cp).
  if (!device_.is_cuda() || value_heads_ <= 16) {
    throw std::invalid_argument(
        "FlashInfer GDN CP prefill covers more than 16 value heads per rank, got " +
        std::to_string(value_heads_));
  }
  if (cudaDeviceGetAttribute(
          &multiprocessor_count_, cudaDevAttrMultiProcessorCount,
          device_.index()) != cudaSuccess) {
    throw std::runtime_error("could not query the multiprocessor count");
  }
  // CuTe DSL modules, compiled at run time for this layer's head layout.
  // They link NVIDIA's CuTe DSL runtime, which PackageKernels loads first.
  const std::string cp_entry =
      R"({"recipe": "flashinfer_gdn_cp", "parameters": {"dtype": "BF16", "H": )" +
      std::to_string(key_heads_) + R"(, "HV": )" + std::to_string(value_heads_) +
      R"(, "D": )" + std::to_string(kHeadDim) + R"(, "cp_chunk_len": )" +
      std::to_string(kContextParallelChunk) + "}}";
  t_precompute_ = kernels.cute_dsl_function("flashinfer_gdn_cp", cp_entry,
                                            "gdn_cp_t_precompute");
  mn_precompute_ = kernels.cute_dsl_function("flashinfer_gdn_cp", cp_entry,
                                             "gdn_cp_mn_precompute");
  fixup_ = kernels.cute_dsl_function("flashinfer_gdn_cp", cp_entry, "gdn_cp_fixup");
  prefill_ = kernels.cute_dsl_function("flashinfer_gdn_cp", cp_entry,
                                       "gdn_cp_prefill");
  prefill_checkpoints_ = kernels.cute_dsl_function("flashinfer_gdn_cp", cp_entry,
                                                   "gdn_cp_prefill_checkpoints");
  const std::string prefill_entry =
      R"({"recipe": "flashinfer_gdn_prefill", "parameters": {"dtype": "BF16", "H": )" +
      std::to_string(key_heads_) + R"(, "HV": )" + std::to_string(value_heads_) +
      R"(, "D": )" + std::to_string(kHeadDim) + "}}";
  non_cp_prefill_ =
      kernels.cute_dsl_function("flashinfer_gdn_prefill", prefill_entry, "gdn_prefill");
  non_cp_prefill_checkpoints_ = kernels.cute_dsl_function(
      "flashinfer_gdn_prefill", prefill_entry, "gdn_prefill_checkpoints");
  // Consumer and workstation names take the GDDR threshold, everything else
  // the HBM one.
  cudaDeviceProp properties{};
  if (cudaGetDeviceProperties(&properties, device_.index()) != cudaSuccess) {
    throw std::runtime_error("could not query the device name");
  }
  std::string name(properties.name);
  std::transform(name.begin(), name.end(), name.begin(),
                 [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  gddr_device_ = name.find("geforce") != std::string::npos ||
                 name.find("rtx") != std::string::npos ||
                 name.find("workstation") != std::string::npos;
}

bool FlashInferGDNPrefill::uses_context_parallel(std::int64_t sequences) const {
  // should_use_cp_host: num_parallel_work * den < num_sms * num, with
  // num_parallel_work = sequences * state heads and num/den = 1/2 (HBM) or
  // 1/3 (GDDR).
  const std::int64_t denominator = gddr_device_ ? 3 : 2;
  return sequences * value_heads_ * denominator < multiprocessor_count_;
}

at::Tensor FlashInferGDNPrefill::forward(
    const at::Tensor& query,
    const at::Tensor& key,
    const at::Tensor& value,
    const at::Tensor& alpha,
    const at::Tensor& beta,
    const at::Tensor& initial_state,
    at::Tensor& final_state) {
  return forward_packed(
      query, key, value, alpha, beta, initial_state,
      {static_cast<std::int32_t>(query.size(0))}, final_state);
}

at::Tensor FlashInferGDNPrefill::forward_packed(
    const at::Tensor& query,
    const at::Tensor& key,
    const at::Tensor& value,
    const at::Tensor& alpha,
    const at::Tensor& beta,
    const at::Tensor& initial_state,
    const std::vector<std::int32_t>& sequence_lens,
    at::Tensor& final_state,
    const StateCheckpoints* checkpoints) {
  const std::int64_t tokens = query.size(0);
  const std::int64_t batch = sequence_lens.size();
  if (tokens <= 0 || query.sizes() != at::IntArrayRef({tokens, key_heads_, kHeadDim}) ||
      key.sizes() != query.sizes() ||
      value.sizes() != at::IntArrayRef({tokens, value_heads_, kHeadDim}) ||
      alpha.sizes() != at::IntArrayRef({tokens, value_heads_}) ||
      beta.sizes() != alpha.sizes() ||
      initial_state.sizes() !=
          at::IntArrayRef({batch, value_heads_, kHeadDim, kHeadDim}) ||
      final_state.sizes() != initial_state.sizes() ||
      query.scalar_type() != at::kBFloat16 ||
      key.scalar_type() != at::kBFloat16 ||
      value.scalar_type() != at::kBFloat16 ||
      alpha.scalar_type() != at::kFloat || beta.scalar_type() != at::kFloat ||
      initial_state.scalar_type() != at::kFloat ||
      final_state.scalar_type() != at::kFloat || query.device() != device_ ||
      key.device() != device_ || value.device() != device_ ||
      alpha.device() != device_ || beta.device() != device_ ||
      initial_state.device() != device_ || final_state.device() != device_ ||
      !query.is_contiguous() || !key.is_contiguous() ||
      !value.is_contiguous() || !alpha.is_contiguous() ||
      !beta.is_contiguous() || !initial_state.is_contiguous() ||
      !final_state.is_contiguous()) {
    throw std::invalid_argument("invalid FlashInfer GDN AOT inputs");
  }

  std::int64_t covered_tokens = 0;
  std::vector<std::int64_t> cu_values;
  cu_values.reserve(static_cast<std::size_t>(batch + 1));
  cu_values.push_back(0);
  for (const std::int32_t count : sequence_lens) {
    if (count <= 0) {
      throw std::invalid_argument(
          "FlashInfer GDN packed sequence lengths must be positive");
    }
    covered_tokens += count;
    cu_values.push_back(covered_tokens);
  }
  if (covered_tokens != tokens) {
    throw std::invalid_argument(
        "FlashInfer GDN packed sequence lengths must cover every token");
  }
  // Built on the device with scalar fills: graph-safe (see below).
  at::Tensor cu_seqlens = at::empty(
      {static_cast<std::int64_t>(cu_values.size())},
      query.options().dtype(at::kLong));
  for (std::size_t index = 0; index < cu_values.size(); ++index) {
    cu_seqlens.select(0, static_cast<std::int64_t>(index))
        .fill_(cu_values[index]);
  }
  if (!uses_context_parallel(batch)) {
    return forward_non_cp(query, key, value, alpha, beta, initial_state, cu_seqlens,
                          batch, final_state, checkpoints);
  }
  if (checkpoints != nullptr)
    check_state_checkpoints(*checkpoints, batch, value_heads_, device_);
  const std::int64_t chunk_len = choose_cp_chunk_len(
      tokens, batch, value_heads_, multiprocessor_count_, gddr_device_ ? 3 : 2);
  const std::int64_t t_blocks = packed_chunk_bound(batch, tokens, kTile);
  const std::int64_t cp_chunks = packed_chunk_bound(batch, tokens, chunk_len);
  // Supply total_seq_len as max_seqlen, deliberately, so cached CP kernels
  // retain one dynamic varlen envelope.
  const std::int64_t max_t_blocks = ceiling_divide(tokens, kTile);
  const std::int64_t max_cp_chunks =
      ceiling_divide(tokens, chunk_len);
  at::Tensor t = cp_workspace("gdn_cp_sm90_t",
      {t_blocks, value_heads_, kTile, kTile}, key.options());
  const auto fp32 = query.options().dtype(at::kFloat);
  const std::vector<std::int64_t> state_shape{cp_chunks, value_heads_, kHeadDim, kHeadDim};
  at::Tensor local_transfer = cp_workspace("gdn_cp_sm90_local_transfer", state_shape, fp32);
  at::Tensor local_state = cp_workspace("gdn_cp_sm90_local_state", state_shape, fp32);
  at::Tensor fixed_state = cp_workspace("gdn_cp_sm90_fixed_state", state_shape, fp32);
  at::Tensor output = at::empty_like(value);
  at::Tensor tensor_maps = flashinfer_cache_buffer("gdn_cp_prefill_tensormaps",
      static_cast<std::int64_t>(multiprocessor_count_) * 128, device_);
  // cu_seqlens above: building a CUDA tensor directly from a host vector
  // inserts an unpinned CPU-to-device copy, which is forbidden while a CUDA
  // graph is capturing. Scalar fills launch ordinary device kernels and are
  // therefore both eager- and graph-safe. The sequence count is tiny (one for
  // the speculative graph buckets), so this also avoids keeping host storage
  // alive for graph replay.

  const at::Tensor key_tma = key.as_strided(
      {kHeadDim, tokens, key_heads_}, {1, key_heads_ * kHeadDim, kHeadDim});
  const at::Tensor value_tma = value.as_strided(
      {kHeadDim, tokens, value_heads_},
      {1, value_heads_ * kHeadDim, kHeadDim});
  const at::Tensor t_tma = t.as_strided(
      {kTile, kTile, value_heads_, t_blocks},
      {kTile, 1, kTile * kTile, value_heads_ * kTile * kTile});
  const at::Tensor transfer_tma = local_transfer.as_strided(
      {kHeadDim, kHeadDim, value_heads_, cp_chunks},
      {kHeadDim, 1, kHeadDim * kHeadDim,
       value_heads_ * kHeadDim * kHeadDim});
  const at::Tensor state_tma = local_state.as_strided(
      {kHeadDim, kHeadDim, value_heads_, cp_chunks},
      {kHeadDim, 1, kHeadDim * kHeadDim,
       value_heads_ * kHeadDim * kHeadDim});
  const at::Tensor query_tma = query.as_strided(
      {tokens, kHeadDim, key_heads_},
      {key_heads_ * kHeadDim, 1, kHeadDim});
  const at::Tensor output_tma = output.as_strided(
      {kHeadDim, tokens, value_heads_},
      {1, value_heads_ * kHeadDim, kHeadDim});

  DlView key_tma_view(key_tma);
  DlView value_tma_view(value_tma);
  DlView query_tma_view(query_tma);
  DlView output_tma_view(output_tma);
  DlView beta_view(beta.flatten());
  DlView alpha_view(alpha.flatten());
  DlView t_flat_view(t.flatten());
  DlView t_tma_view(t_tma);
  DlView transfer_flat_view(local_transfer.flatten());
  DlView state_flat_view(local_state.flatten());
  DlView transfer_tma_view(transfer_tma);
  DlView state_tma_view(state_tma);
  // FlashInfer 0.7.4 compiles the CP fixup and prefill kernels against the
  // [N, HV, D, D] initial and final states (dynamic layout), not flat views.
  DlView initial_view(initial_state);
  DlView final_view(final_state);
  DlView fixed_view(fixed_state.flatten());
  DlView tensor_maps_view(tensor_maps);
  DlView cu_view(cu_seqlens);
  TvmStreamScope stream(device_);

  tvm::ffi::Function::InvokeExternC(
      nullptr,
      t_precompute_,
      key_tma_view.view(), beta_view.view(), t_flat_view.view(), cu_view.view(),
      key_heads_, value_heads_, t_blocks, max_t_blocks, batch,
      stream.get());
  tvm::ffi::Function::InvokeExternC(
      nullptr,
      mn_precompute_,
      key_tma_view.view(), value_tma_view.view(), t_tma_view.view(),
      alpha_view.view(), transfer_flat_view.view(), state_flat_view.view(),
      cu_view.view(), chunk_len, key_heads_, value_heads_,
      value_heads_, cp_chunks, max_cp_chunks, batch, stream.get());
  tvm::ffi::Function::InvokeExternC(
      nullptr,
      fixup_,
      transfer_tma_view.view(), state_tma_view.view(), initial_view.view(),
      /*state_indices=*/tvm::ffi::AnyView(), fixed_view.view(), cu_view.view(),
      chunk_len, cp_chunks, batch, value_heads_, stream.get());
  const float scale = 1.0F / std::sqrt(static_cast<float>(kHeadDim));
  if (checkpoints != nullptr) {
    DlView checkpoint_view(checkpoints->states.flatten());
    DlView checkpoint_cu_view(checkpoints->cu_starts);
    tvm::ffi::Function::InvokeExternC(
        nullptr,
        prefill_checkpoints_,
        query_tma_view.view(), key_tma_view.view(), value_tma_view.view(),
        t_tma_view.view(), output_tma_view.view(), alpha_view.view(),
        final_view.view(), fixed_view.view(), initial_view.view(),
        /*state_indices=*/tvm::ffi::AnyView(), checkpoint_view.view(),
        checkpoint_cu_view.view(), tensor_maps_view.view(), cu_view.view(), scale,
        key_heads_, key_heads_, value_heads_, value_heads_, chunk_len, cp_chunks,
        max_cp_chunks, batch, checkpoints->states.size(0),
        checkpoints->every_n_tokens, stream.get());
  } else {
    tvm::ffi::Function::InvokeExternC(
        nullptr,
        prefill_,
        query_tma_view.view(), key_tma_view.view(), value_tma_view.view(),
        t_tma_view.view(), output_tma_view.view(), alpha_view.view(),
        final_view.view(), fixed_view.view(), initial_view.view(),
        /*state_indices=*/tvm::ffi::AnyView(), /*state_checkpoints=*/tvm::ffi::AnyView(),
        /*checkpoint_cu_starts=*/tvm::ffi::AnyView(), tensor_maps_view.view(),
        cu_view.view(), scale, key_heads_, key_heads_, value_heads_, value_heads_,
        chunk_len, cp_chunks, max_cp_chunks, batch, std::int64_t{1}, std::int64_t{0},
        stream.get());
  }
  return output;
}

at::Tensor FlashInferGDNPrefill::forward_non_cp(
    const at::Tensor& query,
    const at::Tensor& key,
    const at::Tensor& value,
    const at::Tensor& alpha,
    const at::Tensor& beta,
    const at::Tensor& initial_state,
    const at::Tensor& cu_seqlens,
    std::int64_t batch,
    at::Tensor& final_state,
    const StateCheckpoints* checkpoints) {
  const std::int64_t tokens = query.size(0);
  if (checkpoints != nullptr)
    check_state_checkpoints(*checkpoints, batch, value_heads_, device_);
  at::Tensor output = at::empty_like(value);
  at::Tensor tensor_maps = flashinfer_cache_buffer("gdn_prefill_tensormaps",
      static_cast<std::int64_t>(multiprocessor_count_) * 128, device_);
  // delta_rule_prefill_dsl_sm90's TMA views and flat state buffers.
  const at::Tensor query_tma = query.as_strided(
      {tokens, kHeadDim, key_heads_}, {key_heads_ * kHeadDim, 1, kHeadDim});
  const at::Tensor key_tma = key.as_strided(
      {kHeadDim, tokens, key_heads_}, {1, key_heads_ * kHeadDim, kHeadDim});
  const at::Tensor value_tma = value.as_strided(
      {kHeadDim, tokens, value_heads_}, {1, value_heads_ * kHeadDim, kHeadDim});
  const at::Tensor output_tma = output.as_strided(
      {kHeadDim, tokens, value_heads_}, {1, value_heads_ * kHeadDim, kHeadDim});
  DlView query_view(query_tma);
  DlView key_view(key_tma);
  DlView value_view(value_tma);
  DlView output_view(output_tma);
  DlView alpha_view(alpha.flatten());
  DlView beta_view(beta.flatten());
  // [N, HV, D, D] states, as FlashInfer 0.7.4 compiles the kernel.
  DlView final_view(final_state);
  DlView initial_view(initial_state);
  DlView tensor_maps_view(tensor_maps);
  DlView cu_view(cu_seqlens);
  const float scale = 1.0F / std::sqrt(static_cast<float>(kHeadDim));
  TvmStreamScope stream(device_);
  // delta_rule_prefill_dsl_sm90 (FlashInfer 0.7.4) passes 26 arguments: after
  // the checkpoint interval come output_state_indices, checkpoint_state_indices
  // and prefix_lens, all None for the FlashInfer GDN backend, then the grid
  // size and the stream.
  if (checkpoints != nullptr) {
    DlView checkpoint_view(checkpoints->states.flatten());
    DlView checkpoint_cu_view(checkpoints->cu_starts);
    tvm::ffi::Function::InvokeExternC(
        nullptr, non_cp_prefill_checkpoints_, query_view.view(), key_view.view(),
        value_view.view(), output_view.view(), alpha_view.view(), beta_view.view(),
        final_view.view(), initial_view.view(), /*state_indices=*/tvm::ffi::AnyView(),
        checkpoint_view.view(), checkpoint_cu_view.view(), tensor_maps_view.view(), cu_view.view(), scale,
        key_heads_, key_heads_, value_heads_, value_heads_, batch,
        checkpoints->states.size(0), checkpoints->every_n_tokens,
        /*output_state_indices=*/tvm::ffi::AnyView(),
        /*checkpoint_state_indices=*/tvm::ffi::AnyView(),
        /*prefix_lens=*/tvm::ffi::AnyView(), batch * value_heads_, stream.get());
  } else {
    tvm::ffi::Function::InvokeExternC(
        nullptr, non_cp_prefill_, query_view.view(), key_view.view(), value_view.view(),
        output_view.view(), alpha_view.view(), beta_view.view(), final_view.view(),
        initial_view.view(), /*state_indices=*/tvm::ffi::AnyView(),
        /*state_checkpoints=*/tvm::ffi::AnyView(),
        /*checkpoint_cu_starts=*/tvm::ffi::AnyView(),
        tensor_maps_view.view(), cu_view.view(), scale, key_heads_, key_heads_,
        value_heads_, value_heads_, batch, std::int64_t{1}, std::int64_t{0},
        /*output_state_indices=*/tvm::ffi::AnyView(),
        /*checkpoint_state_indices=*/tvm::ffi::AnyView(),
        /*prefix_lens=*/tvm::ffi::AnyView(), batch * value_heads_, stream.get());
  }
  return output;
}

}  // namespace qvac_grid
