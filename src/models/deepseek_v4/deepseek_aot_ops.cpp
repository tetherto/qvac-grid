#include "qvac_grid/models/deepseek_v4/deepseek_aot_ops.h"
#include "qvac_grid/kernels/triton_call_abi.h"
#include "qvac_grid/kernels/topk_ops.h"
#include "qvac_grid/kernels/reject_sampling.h"
#include "qvac_grid/layers/hyperconnection/package_mhc_kernels.h"
#include "qvac_grid/layers/moe/topk_triton.h"
#include "qvac_grid/models/deepseek_v4/deepseek_v4_cache_layout.h"
#include "qvac_grid/kernels/tilelang_runtime.h"

#include <ATen/cuda/CUDAContextLight.h>
#include <ATen/cuda/CachingHostAllocator.h>
#include <cublas_v2.h>
#include <cuda_runtime_api.h>
#include "qvac_grid/kernels/tvm_ffi_bridge.h"
#include "qvac_grid/kernels/tvm_ffi_call.h"

#include <dlfcn.h>

#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <tvm/ffi/function.h>
#include <tvm/ffi/container/tuple.h>
#include <tvm/ffi/extra/module.h>

#include <algorithm>
#include <bit>
#include <limits>
#include <numeric>
#include <cmath>
#include <set>
#include <cstring>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

namespace qvac_grid {

struct TilelangLoadedModule {
  tvm::ffi::Module module;
  tvm::ffi::Function function;

  TilelangLoadedModule(
      const std::filesystem::path& library_path,
      const char* function_name)
      : module(tvm::ffi::Module::LoadFromFile(library_path.string())),
        function(module->GetFunction(function_name, true).value()) {}
};

namespace {

using CublasGemmEx = cublasStatus_t (*)(
    cublasHandle_t, cublasOperation_t, cublasOperation_t,
    int, int, int, const void*, const void*, cudaDataType_t, int,
    const void*, cudaDataType_t, int, const void*, void*, cudaDataType_t,
    int, cublasComputeType_t, cublasGemmAlgo_t);

CublasGemmEx cublas_gemm_ex() {
  static void* library = nullptr;
  static CublasGemmEx function = [] {
    void* symbol = dlsym(RTLD_DEFAULT, "cublasGemmEx");
    if (symbol == nullptr) {
      library = dlopen("libcublas.so.13", RTLD_NOW | RTLD_LOCAL);
      if (library != nullptr) symbol = dlsym(library, "cublasGemmEx");
    }
    if (symbol == nullptr)
      throw std::runtime_error(
          "LibTorch's CUDA runtime does not expose cublasGemmEx");
    return reinterpret_cast<CublasGemmEx>(symbol);
  }();
  (void)library;
  return function;
}

}  // namespace

DeepseekAotOps::DeepseekAotOps(
    const AotKernelPackage& package, int device_index)
    : package_(&package), device_index_(device_index) {
  if (package.manifest().format_version() < 4 || device_index < 0) {
    throw std::invalid_argument(
        "DeepseekAotOps requires an executable format-v4 manifest and device");
  }
  // PDL support: CUDA compute capability major >= 9.
  int major = 0;
  if (const cudaError_t status =
          cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device_index);
      status != cudaSuccess) {
    throw std::runtime_error(std::string("cannot query the compute capability of CUDA device ") +
                             std::to_string(device_index) + ": " + cudaGetErrorString(status));
  }
  pdl_supported_ = major >= 9;
  // The device's multiprocessor count, which sizes the paged-MQA schedule (one
  // row per SM, plus one).
  int multiprocessors = 0;
  if (const cudaError_t status = cudaDeviceGetAttribute(
          &multiprocessors, cudaDevAttrMultiProcessorCount, device_index);
      status != cudaSuccess) {
    throw std::runtime_error(std::string("cannot query the SM count of CUDA device ") +
                             std::to_string(device_index) + ": " + cudaGetErrorString(status));
  }
  num_sms_ = multiprocessors;
  // The callers own the package for the lifetime of these ops.
  kernels_ = std::make_unique<PackageKernels>(
      std::shared_ptr<const AotKernelPackage>(&package, [](const AotKernelPackage*) {}),
      device_index);
}

void DeepseekAotOps::launch_triton(std::string_view kernel, TritonLaunchArgs& args,
                                   std::array<std::uint32_t, 3> grid,
                                   std::string_view options_repr) const {
  kernels_->launch_triton(kernel, args, options_repr, grid,
                          reinterpret_cast<CUstream>(
                              c10::cuda::getCurrentCUDAStream(device_index_).stream()));
}

std::shared_ptr<TilelangLoadedModule> DeepseekAotOps::load_tilelang(
    const std::string& entry_json, const char* function) {
  // Built at run time by the sidecar. Its module resolves the TVM runtime's
  // backend symbols (TVMBackendGetFuncFromEnv, ...) globally, as tilelang's own
  // loader provides them: the installed release's runtime, verified against its
  // recorded SHA-256, is loaded once per process with RTLD_GLOBAL.
  const CompiledTileLangModule compiled = kernels_->tilelang_module(entry_json);
  (void)load_tilelang_tvm_runtime(compiled.tvm_runtime);
  return std::make_shared<TilelangLoadedModule>(compiled.library, function);
}

std::shared_ptr<const MhcKernels> DeepseekAotOps::mhc_kernels() const {
  std::call_once(mhc_kernels_once_, [this] { mhc_kernels_ = make_package_mhc_kernels(*kernels_); });
  return mhc_kernels_;
}

std::int64_t DeepseekAotOps::next_power_of_two(std::int64_t value) {
  // triton.next_power_of_2.
  std::int64_t power = 1;
  while (power < value) power <<= 1;
  return power;
}

const KernelArtifactRecord& DeepseekAotOps::unique_artifact(
    const char* operation, const char* abi_kind) const {
  const KernelArtifactRecord* match = nullptr;
  for (const auto& artifact : package_->manifest().artifacts()) {
    if (!same_sgl_kernel_jit_module(artifact.operation, operation) ||
        artifact.abi_kind != abi_kind) {
      continue;
    }
    if (match != nullptr) {
      throw std::runtime_error(
          std::string("ambiguous AOT operation: ") + operation);
    }
    match = &artifact;
  }
  if (match == nullptr) {
    throw std::runtime_error(
        std::string("missing AOT operation: ") + operation);
  }
  return *match;
}

namespace {

// Block size, Philox rounds and round code of the markov_sample kernels.
constexpr std::int64_t kMarkovSampleBlock = 1024;
constexpr std::int64_t kMarkovSamplePhiloxRounds = 10;

std::int64_t markov_round_code(at::ScalarType step_dtype) {
  switch (step_dtype) {
    case at::kFloat: return 0;
    case at::kBFloat16: return 1;
    case at::kHalf: return 2;
    default:
      throw std::invalid_argument(
          "MarkovSampleStep step dtype must be float32, bfloat16 or float16");
  }
}

constexpr const char* kDefaultTritonOptions = "{'debug': False, 'instrumentation_mode': ''}";
constexpr const char* kCombineTopkOptions =
    "{'num_warps': 2, 'debug': False, 'instrumentation_mode': ''}";
// dequantize_k_cache_paged_dsv4: TOKENS_PER_PROG.
constexpr std::int64_t kDequantTokensPerProgram = 4;
// sparse_prefill_kernels.combine_topk_swa_indices: BLOCK_T.
constexpr std::int64_t kCombineTopkBlockT = 2;

// combined_topk_width(topk, window_size): SPARSE_PREFILL_TOPK_ALIGNMENT 128.
std::int64_t combined_topk_width(std::int64_t top_k, std::int64_t window_size) {
  constexpr std::int64_t kAlignment = 128;
  return ((top_k + window_size + kAlignment - 1) / kAlignment) * kAlignment;
}

}  // namespace

// dequantize_k_cache_paged (KVLayout.V4): three typed views of the cache
// bytes, the dsv4 layout constants (DIM_NOPE 448, DIM_ROPE 64, TILE_SIZE 64,
// NUM_SCALE_TILES 7, NOPE_ROPE_BYTES 576, PADDED_SCALE_PER_TOKEN 8) and
// S_OFFSET_BYTES = page_size * NOPE_ROPE_BYTES.
TritonLaunchArgs dequantize_k_cache_paged_args(
    const at::Tensor& output, const at::Tensor& bytes, const at::Tensor& token_locations,
    std::int64_t page_bytes, std::int64_t page_size) {
  TritonLaunchArgs args;
  args.pointer(output).pointer(bytes.view(at::kFloat8_e4m3fn))
      .pointer(bytes.view(at::kBFloat16)).pointer(bytes).pointer(token_locations)
      .integer(output.stride(0)).integer(token_locations.numel())
      .constexpr_int(page_bytes).constexpr_int(page_size)
      .constexpr_int(448).constexpr_int(64).constexpr_int(64).constexpr_int(7)
      .constexpr_int(576).constexpr_int(8).constexpr_int(page_size * 576)
      .constexpr_int(kDequantTokensPerProgram);
  return args;
}

// combine_topk_swa_indices: num_tokens, num_reqs and top_k are
// do_not_specialize; no explicit SWA indices (request_window_layout is None),
// so swa_indices / swa_lengths are None with stride 0; PADDED_WIDTH
// next_power_of_2(WIDTH); SEARCH_STEPS max(num_reqs, 1).bit_length().
TritonLaunchArgs combine_topk_swa_args(
    const at::Tensor& combined_indices, const at::Tensor& combined_lens,
    const at::Tensor& topk_indices, const at::Tensor& query_start_loc,
    const at::Tensor& query_pos, const at::Tensor& seq_lens, const at::Tensor& gather_lens,
    const at::Tensor& compressed_base, const at::Tensor& swa_base, std::int64_t num_reqs,
    std::int64_t top_k, std::int64_t compress_ratio, std::int64_t window_size) {
  const std::int64_t width = combined_indices.size(1);
  std::int64_t search_steps = 0;
  for (std::int64_t n = std::max<std::int64_t>(num_reqs, 1); n != 0; n >>= 1) ++search_steps;
  TritonLaunchArgs args;
  args.pointer(combined_indices).integer(combined_indices.stride(0)).pointer(combined_lens)
      .pointer(topk_indices).integer(topk_indices.stride(0)).pointer(query_start_loc)
      .pointer(query_pos)
      .pointer(seq_lens).pointer(gather_lens).pointer(compressed_base).pointer(swa_base)
      .none()                                       // swa_indices_ptr
      .integer(0)                                   // swa_indices_stride
      .none()                                       // swa_lengths_ptr
      .integer(topk_indices.size(0), /*specialize=*/false)
      .integer(num_reqs, /*specialize=*/false)
      .integer(top_k, /*specialize=*/false)
      .constexpr_bool(false)                        // EXPLICIT_SWA
      .constexpr_int(compress_ratio)
      .constexpr_int(window_size)                   // WINDOW_SIZE
      .constexpr_int(width)                         // WIDTH
      .constexpr_int(static_cast<std::int64_t>(
          std::bit_ceil(static_cast<std::uint64_t>(width))))  // PADDED_WIDTH
      .constexpr_int(kCombineTopkBlockT)
      .constexpr_int(search_steps);
  return args;
}

std::vector<std::string> dequantize_k_cache_paged_warmup_keys(
    std::span<const std::int64_t> page_sizes) {
  // A launch's key varies only with the page size, the token count's Triton
  // class (1, a multiple of 16, any other) and whether the location view is
  // 16-byte aligned.
  std::set<std::string> keys;
  const at::Tensor bytes = triton_key_tensor(at::kByte, {16});
  for (const std::int64_t page_size : page_sizes) {
    const std::int64_t page_bytes =
        DeepseekV4CacheLayout::packaged_defaults().kv_page_bytes_padded(page_size);
    for (const std::int64_t tokens : {1, 16, 17}) {
      for (const bool aligned : {true, false}) {
        keys.insert(dequantize_k_cache_paged_args(
                        triton_key_tensor(at::kBFloat16, {tokens, 1, 512}), bytes,
                        triton_key_tensor(at::kInt, {tokens}, aligned), page_bytes, page_size)
                        .key(kDefaultTritonOptions));
      }
    }
  }
  return {keys.begin(), keys.end()};
}

std::vector<std::string> combine_topk_swa_warmup_keys(
    std::int64_t compress_ratio, std::int64_t window_size, std::int64_t min_topk,
    std::int64_t max_topk, std::int64_t max_requests) {
  // [tokens, top_k] contiguous selections (the C4 indexer's fixed top-k or
  // C128's every compressed position): the key varies with the row stride's
  // Triton class, the combined width and the request count's bit length.
  if (min_topk < 0 || max_topk < min_topk || max_requests < 1 || window_size <= 0)
    throw std::invalid_argument("invalid DSV4 sparse-prefill combine prewarm range");
  std::set<std::string> keys;
  const auto i32 = [](at::IntArrayRef sizes) { return triton_key_tensor(at::kInt, sizes); };
  for (std::int64_t top_k = min_topk; top_k <= max_topk; ++top_k) {
    const std::int64_t width = combined_topk_width(top_k, window_size);
    for (std::int64_t requests = 1; requests <= max_requests; requests = 2 * requests) {
      const at::Tensor lengths = i32({requests});
      keys.insert(combine_topk_swa_args(i32({1, width}), i32({1}), i32({1, top_k}),
                                        i32({requests + 1}), i32({1}), lengths, lengths,
                                        lengths, lengths, requests, top_k, compress_ratio,
                                        window_size)
                      .key(kCombineTopkOptions));
    }
  }
  return {keys.begin(), keys.end()};
}

at::Tensor DeepseekAotOps::markov_sample_partial(
    const at::Tensor& base_logits, const at::Tensor& bias, std::int64_t width,
    const at::Tensor& store, const at::Tensor& temperatures, std::int64_t key,
    const at::Tensor& offset, std::int64_t step, at::ScalarType step_dtype,
    bool has_sampled_rows, std::int64_t vocab_start, bool select) const {
  const auto on_device = [&](const at::Tensor& tensor) {
    return tensor.is_cuda() && tensor.get_device() == device_index_;
  };
  if (!on_device(base_logits) || base_logits.dim() != 2 ||
      base_logits.stride(1) != 1 || base_logits.size(0) <= 0 ||
      base_logits.size(1) <= 0 ||
      base_logits.size(0) > std::numeric_limits<std::uint32_t>::max() ||
      base_logits.size(1) > std::numeric_limits<std::int32_t>::max() ||
      (bias.defined() &&
       (!on_device(bias) || bias.dim() != 2 || bias.stride(1) != 1 ||
        bias.size(0) != base_logits.size(0) ||
        bias.size(1) > base_logits.size(1))) ||
      (store.defined() &&
       (!on_device(store) || store.dim() != 2 || store.stride(1) != 1 ||
        store.scalar_type() != step_dtype ||
        store.size(0) != base_logits.size(0) ||
        store.size(1) < base_logits.size(1))) ||
      !on_device(temperatures) || temperatures.scalar_type() != at::kFloat ||
      temperatures.dim() != 1 || temperatures.stride(0) != 1 ||
      temperatures.size(0) != base_logits.size(0) || !on_device(offset) ||
      offset.scalar_type() != at::kLong || offset.numel() != 1 ||
      width < 0 || width > base_logits.size(1) || step < 0 ||
      vocab_start < 0 || vocab_start % 4 != 0) {
    throw std::invalid_argument("invalid MarkovSampleStep partial inputs");
  }
  const std::int64_t rows = base_logits.size(0);
  const std::int64_t padded = base_logits.size(1);
  // The padded width fixes the transport shape on every rank; WIDTH masks
  // padding.
  const std::int64_t parts = (padded + kMarkovSampleBlock - 1) / kMarkovSampleBlock;
  c10::cuda::CUDAGuard guard(base_logits.device());
  at::Tensor partial = at::empty(
      {rows, parts, 2}, base_logits.options().dtype(at::kFloat));
  TritonLaunchArgs args;
  args.pointer(bias.defined() ? bias : base_logits)
      .pointer(base_logits)
      .pointer(temperatures)
      .pointer(offset)
      .pointer(store.defined() ? store : base_logits)
      .pointer(partial)
      .integer(bias.defined() ? bias.stride(0) : 0)
      .integer(base_logits.stride(0))
      .integer(store.defined() ? store.stride(0) : 0)
      .integer(width)
      .integer(padded)
      .integer(vocab_start)
      .integer(parts)
      .integer(key)
      .integer(step)
      .constexpr_int(kMarkovSampleBlock)
      .constexpr_int(markov_round_code(step_dtype))
      .constexpr_bool(bias.defined())
      .constexpr_bool(store.defined())
      .constexpr_bool(select)
      .constexpr_bool(has_sampled_rows)
      .constexpr_int(kMarkovSamplePhiloxRounds);
  launch_triton("_markov_sample_partial_kernel", args,
                {static_cast<std::uint32_t>(rows),
                 static_cast<std::uint32_t>(parts), 1},
                "{'num_warps': 4, 'debug': False, 'instrumentation_mode': ''}");
  return partial.view({rows, parts * 2});
}

at::Tensor DeepseekAotOps::markov_sample_finish(
    const at::Tensor& gathered, std::int64_t rows) const {
  if (!gathered.is_cuda() || gathered.get_device() != device_index_ ||
      gathered.scalar_type() != at::kFloat || gathered.dim() != 2 ||
      !gathered.is_contiguous() || rows <= 0 ||
      gathered.size(0) % rows != 0 || gathered.size(1) % 2 != 0 ||
      gathered.size(1) == 0 ||
      rows > std::numeric_limits<std::uint32_t>::max()) {
    throw std::invalid_argument("invalid MarkovSampleStep finish inputs");
  }
  const std::int64_t parts = gathered.size(1) / 2;
  const std::int64_t world = gathered.size(0) / rows;
  c10::cuda::CUDAGuard guard(gathered.device());
  at::Tensor result = at::empty({rows}, gathered.options().dtype(at::kLong));
  TritonLaunchArgs args;
  args.pointer(gathered).pointer(result).integer(rows)
      .constexpr_int(parts).constexpr_int(world)
      .constexpr_int(next_power_of_two(parts * world));
  launch_triton("_markov_sample_finish_kernel", args,
                {static_cast<std::uint32_t>(rows), 1, 1},
                "{'num_warps': 4, 'debug': False, 'instrumentation_mode': ''}");
  return result;
}

at::Tensor DeepseekAotOps::markov_sample_step(
    const MarkovSampleStepArgs& step) const {
  const at::Tensor& base = step.base_logits;
  const at::Tensor& bias = step.bias;
  const at::Tensor& out = step.logits_out;
  if (!base.defined() || !bias.defined() || base.dim() != 2 ||
      bias.dim() != 2 || bias.size(0) != base.size(0) ||
      bias.size(1) > base.size(1) || bias.stride(1) != 1 ||
      base.stride(1) != 1 || !step.temperatures.defined() ||
      step.temperatures.sizes() != at::IntArrayRef({base.size(0)}) ||
      step.temperatures.scalar_type() != at::kFloat ||
      step.temperatures.stride(0) != 1 || !step.offset.defined() ||
      step.offset.scalar_type() != at::kLong || step.offset.numel() != 1 ||
      step.vocab_start % 4 != 0 ||
      (out.defined() &&
       (out.scalar_type() != step.step_dtype || out.dim() != 2 ||
        out.stride(1) != 1 ||
        (step.gather_logits ? out.size(0) != base.size(0)
                            : out.sizes() != base.sizes())))) {
    throw std::invalid_argument("invalid MarkovSampleStep inputs");
  }
  (void)markov_round_code(step.step_dtype);
  const std::int64_t rows = bias.size(0);
  const std::int64_t width = bias.size(1);
  const auto launch = [&](const at::Tensor& logits, const at::Tensor& step_bias,
                          std::int64_t launch_width, const at::Tensor& store,
                          std::int64_t vocab_start, bool select) {
    return markov_sample_partial(
        logits, step_bias, launch_width, store, step.temperatures, step.key,
        step.offset, step.step, step.step_dtype, step.has_sampled_rows,
        vocab_start, select);
  };
  at::Tensor gathered;
  if (step.gather_logits && out.defined()) {
    // Add the bias on the shard, gather the kept logits whole, then pick
    // from the gathered row (world 1 in the finish).
    at::Tensor local = at::empty(base.sizes(), base.options().dtype(step.step_dtype));
    (void)launch(base, bias, width, local, 0, false);
    at::Tensor full = step.gather_logits(local).narrow(1, 0, out.size(1));
    gathered = launch(full, at::Tensor{}, full.size(1), out, 0, true);
  } else {
    if (step.gather_logits) {
      throw std::invalid_argument(
          "MarkovSampleStep over a sharded vocabulary keeps no step logits only "
          "with the stacked candidate gather");
    }
    if (step.vocab_start != 0 && !step.gather_stacked) {
      throw std::invalid_argument(
          "MarkovSampleStep over a vocabulary shard requires the stacked candidate gather");
    }
    // Pick on the shard (global ids from vocab_start) and exchange only the
    // per-block (value, id) candidates; the kept logits stay on the shard.
    gathered = launch(base, bias, width, out, step.vocab_start, true);
    if (step.gather_stacked) gathered = step.gather_stacked(gathered);
  }
  return markov_sample_finish(gathered, rows);
}

at::Tensor DeepseekAotOps::dspark_softmax_temp(
    const at::Tensor& logits, const at::Tensor& temperatures,
    std::int64_t rows_per_request) {
  if (!logits.is_cuda() || logits.get_device() != device_index_ ||
      (logits.scalar_type() != at::kBFloat16 &&
       logits.scalar_type() != at::kFloat) ||
      logits.dim() != 2 || !logits.is_contiguous() ||
      logits.size(0) <= 0 || logits.size(1) <= 0 ||
      logits.size(0) > std::numeric_limits<std::uint32_t>::max() ||
      logits.size(1) > std::numeric_limits<std::int32_t>::max() ||
      rows_per_request <= 0 || rows_per_request > logits.size(0) ||
      logits.size(0) % rows_per_request != 0 ||
      !temperatures.is_cuda() || temperatures.device() != logits.device() ||
      temperatures.scalar_type() != at::kFloat ||
      temperatures.numel() != logits.size(0) / rows_per_request) {
    throw std::invalid_argument("invalid SoftmaxTemp inputs");
  }
  c10::cuda::CUDAGuard guard(logits.device());
  at::Tensor temperature = temperatures.contiguous();
  at::Tensor out = at::empty(logits.sizes(), logits.options().dtype(at::kFloat));
  // softmax_temp_triton: BLOCK_V 4096.
  TritonLaunchArgs args;
  args.pointer(logits).pointer(temperature).pointer(out).integer(logits.size(1))
      .integer(rows_per_request).integer(logits.stride(0)).constexpr_int(4096);
  launch_triton("_softmax_temp_kernel", args,
                {static_cast<std::uint32_t>(logits.size(0)), 1, 1});
  return out;
}

void DeepseekAotOps::scatter_compact_to_strided(
    const at::Tensor& compact, const at::Tensor& verify_lens,
    at::Tensor out, std::int64_t stride, double fill_value) {
  const bool bf16 = compact.scalar_type() == at::kBFloat16;
  const bool i64 = compact.scalar_type() == at::kLong;
  if (!compact.is_cuda() || !verify_lens.is_cuda() || !out.is_cuda() ||
      compact.get_device() != device_index_ ||
      verify_lens.get_device() != device_index_ ||
      out.get_device() != device_index_ || compact.dim() != 2 ||
      verify_lens.dim() != 1 || out.dim() != 2 ||
      out.scalar_type() != compact.scalar_type() ||
      out.size(0) != verify_lens.numel() * stride ||
      out.size(1) != compact.size(1) || stride <= 0 ||
      (!bf16 && !(i64 && compact.size(1) == 1))) {
    throw std::invalid_argument("invalid DSpark ragged scatter inputs");
  }
  const at::Tensor contiguous = compact.contiguous();
  const at::Tensor lens = verify_lens.to(at::kLong).contiguous();
  const at::Tensor starts = (at::cumsum(lens, 0) - lens).contiguous();
  // scatter_compact_to_strided_into: BLOCK_D 1024; the fill value is a
  // Python float for floating outputs, else an int.
  constexpr std::int64_t kBlockD = 1024;
  TritonLaunchArgs args;
  args.pointer(contiguous).pointer(lens).pointer(starts).pointer(out).integer(stride)
      .integer(compact.size(1));
  if (bf16)
    args.float32(static_cast<float>(fill_value));
  else
    args.integer(static_cast<std::int64_t>(fill_value));
  require_triton_call_abi(*kernels_, "_scatter_compact_to_strided_kernel", "point_mass_v1");
  args.constexpr_int(kBlockD).constexpr_bool(false);  // IDs/logits retain the caller's uniform fill.
  launch_triton("_scatter_compact_to_strided_kernel", args,
                {static_cast<std::uint32_t>(out.size(0)),
                 static_cast<std::uint32_t>((compact.size(1) + kBlockD - 1) / kBlockD), 1});
}

void DeepseekAotOps::fused_correct_drafts_and_bonus(const at::Tensor& candidates,
                                                    const at::Tensor& target_predict,
                                                    at::Tensor& correct_len,
                                                    at::Tensor& bonus) const {
  // compute_dflash_correct_drafts_and_bonus: one program per request, BLOCK
  // next_power_of_2(max(block_size - 1, 1)).
  const std::int64_t block_size = candidates.size(1);
  TritonLaunchArgs args;
  args.pointer(candidates).pointer(target_predict).pointer(correct_len).pointer(bonus)
      .integer(block_size).constexpr_int(next_power_of_two(std::max<std::int64_t>(block_size - 1, 1)));
  launch_triton("_fused_correct_drafts_and_bonus_kernel", args,
                {static_cast<std::uint32_t>(candidates.size(0)), 1, 1});
}

void DeepseekAotOps::finalize_accept_lens(const at::Tensor& correct_len,
                                          const at::Tensor& cap_trim_lens,
                                          const at::Tensor& prefix_lens, at::Tensor& commit_lens,
                                          at::Tensor& new_seq_lens,
                                          at::Tensor& cap_trim_out) const {
  // finalize_accept_lens_triton: BLOCK 256.
  const std::int64_t batch = correct_len.size(0);
  TritonLaunchArgs args;
  args.pointer(correct_len).pointer(cap_trim_lens).pointer(prefix_lens).pointer(commit_lens)
      .pointer(new_seq_lens).pointer(cap_trim_out).integer(batch).constexpr_int(256);
  launch_triton("_finalize_accept_lens_kernel", args,
                {static_cast<std::uint32_t>((batch + 255) / 256), 1, 1});
}

void DeepseekAotOps::build_out_tokens(const at::Tensor& candidates,
                                      const at::Tensor& correct_len, const at::Tensor& bonus,
                                      at::Tensor& out_tokens) const {
  // build_out_tokens_triton on the drafts candidates[:, 1:]: int64 inputs,
  // T = verify_num_draft_tokens columns, BLOCK 256.
  const std::int64_t width = candidates.size(1);
  const at::Tensor draft_tokens = candidates.narrow(1, 1, width - 1).to(at::kLong).contiguous();
  const at::Tensor correct = correct_len.to(at::kLong).contiguous();
  const at::Tensor bonus_i64 = bonus.to(at::kLong).contiguous();
  const std::int64_t count = out_tokens.numel();
  TritonLaunchArgs args;
  args.pointer(draft_tokens).pointer(correct).pointer(bonus_i64).pointer(out_tokens)
      .integer(width - 1).integer(width).integer(count).constexpr_int(256);
  launch_triton("_build_out_tokens_kernel", args,
                {static_cast<std::uint32_t>((count + 255) / 256), 1, 1});
}

DeepseekDsparkVerifyAotOutput DeepseekAotOps::dspark_verify_greedy(
    const at::Tensor& candidates, const at::Tensor& target_logits,
    const at::Tensor& prefix_lens,
    const std::function<void(at::Tensor&)>& sync_accept,
    const at::Tensor& target_predictions) {
  if (!candidates.is_cuda() || !target_logits.is_cuda() ||
      !prefix_lens.is_cuda() || candidates.get_device() != device_index_ ||
      target_logits.get_device() != device_index_ ||
      prefix_lens.get_device() != device_index_ ||
      candidates.scalar_type() != at::kLong ||
      prefix_lens.scalar_type() != at::kLong || candidates.dim() != 2 ||
      target_logits.dim() != 2 || prefix_lens.dim() != 1 ||
      candidates.size(0) != prefix_lens.size(0) ||
      target_logits.size(0) != candidates.numel() ||
      candidates.size(0) <= 0 || candidates.size(1) <= 1) {
    throw std::invalid_argument("invalid DSpark greedy epilogue inputs");
  }
  const std::int64_t batch = candidates.size(0);
  const std::int64_t block_size = candidates.size(1);
  if (batch > std::numeric_limits<std::uint32_t>::max() ||
      block_size > std::numeric_limits<std::int32_t>::max()) {
    throw std::invalid_argument("DSpark greedy epilogue shape is too large");
  }
  const at::Tensor contiguous_candidates = candidates.contiguous();
  const at::Tensor contiguous_logits = target_logits.contiguous();
  if(target_predictions.defined() && (target_predictions.device()!=target_logits.device() ||
     target_predictions.scalar_type()!=at::kLong || target_predictions.dim()!=1 ||
     target_predictions.numel()!=target_logits.size(0) || !target_predictions.is_contiguous()))
    throw std::invalid_argument("invalid DSpark fused target predictions");
  at::Tensor target_predict = target_predictions.defined() ? target_predictions :
      contiguous_logits.argmax(-1).to(at::kLong).contiguous();
  at::Tensor correct_len = at::empty(
      {batch}, candidates.options().dtype(at::kInt));
  at::Tensor bonus = at::empty({batch}, candidates.options());

  fused_correct_drafts_and_bonus(contiguous_candidates, target_predict, correct_len, bonus);

  at::Tensor cap_trim_lens = at::zeros(
      {batch}, candidates.options().dtype(at::kInt));
  if (sync_accept) {
    sync_accept(correct_len);
    sync_accept(bonus);
    sync_accept(cap_trim_lens);
  }
  at::Tensor commit_lens = at::empty_like(cap_trim_lens);
  at::Tensor new_seq_lens = at::empty_like(prefix_lens);
  at::Tensor cap_trim_out = at::empty_like(cap_trim_lens);
  finalize_accept_lens(correct_len, cap_trim_lens, prefix_lens, commit_lens, new_seq_lens,
                       cap_trim_out);
  at::Tensor out_tokens = at::empty_like(contiguous_candidates);
  build_out_tokens(contiguous_candidates, correct_len, bonus, out_tokens);
  return {
      .target_predict = std::move(target_predict),
      .correct_len = std::move(correct_len),
      .bonus = std::move(bonus),
      .cap_trim_lens = std::move(cap_trim_out),
      .commit_lens = std::move(commit_lens),
      .new_seq_lens = std::move(new_seq_lens),
      .out_tokens = std::move(out_tokens),
  };
}

DeepseekDsparkVerifyAotOutput DeepseekAotOps::dspark_verify_sampled_probs(
    const at::Tensor& candidates, const at::Tensor& target_probs,
    const at::Tensor& draft_probs, const at::Tensor& prefix_lens,
    const at::Tensor& uniform_samples,
    const at::Tensor& uniform_samples_final,
    const std::function<void(at::Tensor&)>& sync_accept) {
  // chain_speculative_sampling_triton: NUM_SLOTS and VOCAB_SIZE from the
  // shapes of the call.
  const std::int64_t batch = candidates.dim() == 2 ? candidates.size(0) : 0;
  const std::int64_t kWindow = candidates.dim() == 2 ? candidates.size(1) : 0;
  const std::int64_t kVocab = target_probs.dim() == 3 ? target_probs.size(2) : 0;
  const auto same_device = [&](const at::Tensor& value) {
    return value.is_cuda() && value.get_device() == device_index_;
  };
  if (!same_device(candidates) || !same_device(target_probs) ||
      !same_device(draft_probs) || !same_device(prefix_lens) ||
      !same_device(uniform_samples) ||
      !same_device(uniform_samples_final) ||
      candidates.scalar_type() != at::kLong ||
      target_probs.scalar_type() != at::kFloat ||
      draft_probs.scalar_type() != at::kFloat ||
      prefix_lens.scalar_type() != at::kLong ||
      uniform_samples.scalar_type() != at::kFloat ||
      uniform_samples_final.scalar_type() != at::kFloat ||
      batch <= 0 || batch > std::numeric_limits<std::uint32_t>::max() ||
      kWindow < 2 || kVocab <= 0 ||
      target_probs.sizes() != at::IntArrayRef({batch, kWindow, kVocab}) ||
      draft_probs.sizes() != at::IntArrayRef({batch, kWindow - 1, kVocab}) ||
      prefix_lens.sizes() != at::IntArrayRef({batch}) ||
      uniform_samples.sizes() != at::IntArrayRef({batch, kWindow - 1}) ||
      uniform_samples_final.sizes() != at::IntArrayRef({batch}) ||
      !candidates.is_contiguous() || !target_probs.is_contiguous() ||
      !draft_probs.is_contiguous() || !prefix_lens.is_contiguous() ||
      !uniform_samples.is_contiguous() ||
      !uniform_samples_final.is_contiguous()) {
    throw std::invalid_argument("invalid DSpark sampled verification ABI");
  }
  c10::cuda::CUDAGuard guard(candidates.device());
  at::Tensor retrieve_index = at::arange(
      batch * kWindow, candidates.options()).view({batch, kWindow});
  at::Tensor predicts = at::empty(
      {batch * kWindow}, candidates.options().dtype(at::kInt));
  at::Tensor accept_index = at::empty(
      {batch, kWindow}, candidates.options().dtype(at::kInt));
  at::Tensor correct_len = at::empty(
      {batch}, candidates.options().dtype(at::kInt));
  at::Tensor bonus = at::empty({batch}, candidates.options());
  launch_speculative_sampling_classic(*kernels_, {
      predicts, accept_index, correct_len, candidates, retrieve_index,
      uniform_samples, uniform_samples_final, target_probs, draft_probs});
  {
    // gather_two_level_bonus_triton: BLOCK 256.
    TritonLaunchArgs args;
    args.pointer(accept_index).pointer(predicts).pointer(correct_len).pointer(bonus)
        .integer(kWindow).integer(batch).constexpr_int(256);
    launch_triton("_gather_two_level_bonus_kernel", args,
                  {static_cast<std::uint32_t>((batch + 255) / 256), 1, 1});
  }

  at::Tensor cap_trim_lens = at::zeros_like(correct_len);
  // DSpark syncs the acceptance decision (correct length, bonus, trim), not the
  // random uniforms. Each rank then finalizes the identical committed state
  // from those rank-zero decisions.
  if (sync_accept) {
    sync_accept(correct_len);
    sync_accept(bonus);
    sync_accept(cap_trim_lens);
  }
  at::Tensor commit_lens = at::empty_like(correct_len);
  at::Tensor new_seq_lens = at::empty_like(prefix_lens);
  at::Tensor cap_trim_out = at::empty_like(correct_len);
  finalize_accept_lens(correct_len, cap_trim_lens, prefix_lens, commit_lens, new_seq_lens,
                       cap_trim_out);
  at::Tensor out_tokens = at::empty_like(candidates);
  build_out_tokens(candidates, correct_len, bonus, out_tokens);
  return {
      .target_predict = at::Tensor{},
      .correct_len = std::move(correct_len),
      .bonus = std::move(bonus),
      .cap_trim_lens = std::move(cap_trim_out),
      .commit_lens = std::move(commit_lens),
      .new_seq_lens = std::move(new_seq_lens),
      .out_tokens = std::move(out_tokens),
  };
}

DeepseekDsparkVerifyAotOutput DeepseekAotOps::dspark_verify_mixed_probs(
    const at::Tensor& candidates, const at::Tensor& target_logits,
    const at::Tensor& target_probs, const at::Tensor& draft_probs,
    const at::Tensor& prefix_lens, const at::Tensor& greedy_mask,
    const at::Tensor& uniform_samples,
    const at::Tensor& uniform_samples_final,
    const std::function<void(at::Tensor&)>& sync_accept,
    const at::Tensor& target_predictions) {
  const std::int64_t batch = candidates.dim() == 2 ? candidates.size(0) : 0;
  if (batch <= 0 || !greedy_mask.is_cuda() ||
      greedy_mask.get_device() != device_index_ ||
      greedy_mask.scalar_type() != at::kBool ||
      greedy_mask.sizes() != at::IntArrayRef({batch}) ||
      !greedy_mask.is_contiguous()) {
    throw std::invalid_argument("invalid DSpark mixed greedy mask");
  }
  // Greedy and sampled acceptance return independent candidate decisions. Their
  // preliminary finalize/output tensors do not modify cache state.
  DeepseekDsparkVerifyAotOutput greedy = dspark_verify_greedy(
      candidates, target_logits, prefix_lens,{},target_predictions);
  DeepseekDsparkVerifyAotOutput sampled = dspark_verify_sampled_probs(
      candidates, target_probs, draft_probs, prefix_lens,
      uniform_samples, uniform_samples_final);
  at::Tensor correct_len = at::empty_like(sampled.correct_len);
  at::Tensor bonus = at::empty_like(sampled.bonus);
  at::Tensor cap_trim_lens = at::empty_like(sampled.cap_trim_lens);
  {
    // mixed_accept_select_triton: BLOCK 256.
    TritonLaunchArgs args;
    args.pointer(greedy_mask).pointer(greedy.correct_len).pointer(greedy.bonus)
        .pointer(greedy.cap_trim_lens).pointer(sampled.correct_len).pointer(sampled.bonus)
        .pointer(sampled.cap_trim_lens).pointer(correct_len).pointer(bonus)
        .pointer(cap_trim_lens).integer(batch).constexpr_int(256);
    launch_triton("_mixed_accept_select_kernel", args,
                  {static_cast<std::uint32_t>((batch + 255) / 256), 1, 1});
  }
  if (sync_accept) {
    sync_accept(correct_len);
    sync_accept(bonus);
    sync_accept(cap_trim_lens);
  }
  at::Tensor commit_lens = at::empty_like(correct_len);
  at::Tensor new_seq_lens = at::empty_like(prefix_lens);
  at::Tensor cap_trim_out = at::empty_like(cap_trim_lens);
  finalize_accept_lens(correct_len, cap_trim_lens, prefix_lens, commit_lens, new_seq_lens,
                       cap_trim_out);
  at::Tensor out_tokens = at::empty_like(candidates);
  build_out_tokens(candidates, correct_len, bonus, out_tokens);
  return {
      .target_predict = at::Tensor{},
      .correct_len = std::move(correct_len),
      .bonus = std::move(bonus),
      .cap_trim_lens = std::move(cap_trim_out),
      .commit_lens = std::move(commit_lens),
      .new_seq_lens = std::move(new_seq_lens),
      .out_tokens = std::move(out_tokens),
  };
}

DeepseekDsparkVerifyAotOutput DeepseekAotOps::dspark_verify_greedy_strided(
    const at::Tensor& compact_candidates,
    const at::Tensor& compact_target_logits,
    const at::Tensor& prefix_lens,
    const at::Tensor& verify_lens,
    std::int64_t stride) {
  const std::int64_t compact_rows = compact_candidates.numel();
  if (!compact_candidates.is_cuda() || !compact_target_logits.is_cuda() ||
      !prefix_lens.is_cuda() || !verify_lens.is_cuda() ||
      compact_candidates.get_device() != device_index_ ||
      compact_target_logits.get_device() != device_index_ ||
      prefix_lens.get_device() != device_index_ ||
      verify_lens.get_device() != device_index_ ||
      compact_candidates.scalar_type() != at::kLong ||
      compact_target_logits.scalar_type() != at::kBFloat16 ||
      prefix_lens.scalar_type() != at::kLong ||
      compact_target_logits.dim() != 2 || prefix_lens.dim() != 1 ||
      verify_lens.dim() != 1 || prefix_lens.numel() != verify_lens.numel() ||
      compact_target_logits.size(0) != compact_rows || stride <= 1 ||
      prefix_lens.numel() <= 0 ||
      prefix_lens.numel() > std::numeric_limits<std::uint32_t>::max()) {
    throw std::invalid_argument("invalid DSpark strided epilogue inputs");
  }
  const std::int64_t batch = prefix_lens.numel();
  at::Tensor candidates = at::empty(
      {batch * stride, 1}, compact_candidates.options());
  at::Tensor logits = at::empty(
      {batch * stride, compact_target_logits.size(1)},
      compact_target_logits.options());
  scatter_compact_to_strided(
      compact_candidates.reshape({-1, 1}), verify_lens, candidates, stride);
  scatter_compact_to_strided(
      compact_target_logits, verify_lens, logits, stride);
  at::Tensor target_predict =
      logits.argmax(-1).to(at::kLong).contiguous();
  at::Tensor correct_len = at::empty(
      {batch}, compact_candidates.options().dtype(at::kInt));
  at::Tensor bonus = at::empty({batch}, compact_candidates.options());

  const at::Tensor window = candidates.view({batch, stride});
  fused_correct_drafts_and_bonus(window, target_predict, correct_len, bonus);
  const at::Tensor lens = verify_lens.to(at::kLong).contiguous();
  at::Tensor capped = at::empty_like(correct_len);
  at::Tensor cap_trim_lens = at::empty_like(correct_len);
  {
    // cap_correct_len_triton: BLOCK 1024.
    TritonLaunchArgs args;
    args.pointer(correct_len).pointer(lens).pointer(capped).pointer(cap_trim_lens)
        .integer(batch).constexpr_int(1024);
    launch_triton("_cap_correct_len_kernel", args,
                  {static_cast<std::uint32_t>((batch + 1023) / 1024), 1, 1});
  }
  {
    // gather_row_bonus_triton over the [batch, stride] predictions: BLOCK 256.
    TritonLaunchArgs args;
    args.pointer(target_predict).pointer(capped).pointer(bonus).integer(stride)
        .integer(batch).constexpr_int(256);
    launch_triton("_gather_row_bonus_kernel", args,
                  {static_cast<std::uint32_t>((batch + 255) / 256), 1, 1});
  }
  at::Tensor commit_lens = at::empty_like(capped);
  at::Tensor new_seq_lens = at::empty_like(prefix_lens);
  at::Tensor cap_trim_out = at::empty_like(capped);
  finalize_accept_lens(capped, cap_trim_lens, prefix_lens, commit_lens, new_seq_lens,
                       cap_trim_out);
  at::Tensor out_tokens = at::empty({batch, stride}, compact_candidates.options());
  build_out_tokens(window, capped, bonus, out_tokens);
  return {
      .target_predict = std::move(target_predict),
      .correct_len = std::move(capped),
      .bonus = std::move(bonus),
      .cap_trim_lens = std::move(cap_trim_out),
      .commit_lens = std::move(commit_lens),
      .new_seq_lens = std::move(new_seq_lens),
      .out_tokens = std::move(out_tokens),
  };
}

at::Tensor DeepseekAotOps::silu_and_mul_clamp(
    const at::Tensor& gate_up, double swiglu_limit) {
  if (!gate_up.is_cuda() || gate_up.get_device() != device_index_ ||
      gate_up.scalar_type() != at::kBFloat16 || gate_up.dim() != 2 ||
      !gate_up.is_contiguous() || gate_up.size(0) <= 0 ||
      gate_up.size(1) <= 0 || gate_up.size(1) % 2 != 0 ||
      !std::isfinite(swiglu_limit) || swiglu_limit <= 0.0) {
    throw std::invalid_argument("invalid DeepSeek SwiGLU clamp input");
  }
  const auto& artifact = unique_artifact(
      "sgl_kernel_jit_dpsk_v4_silu_and_mul_clamp_bf16_t_true",
      "tvm_ffi_safe_call");
  if (!silu_and_mul_clamp_library_) {
    silu_and_mul_clamp_library_ = package_->load_tvm_ffi(artifact);
  }
  at::Tensor output = at::empty(
      {gate_up.size(0), gate_up.size(1) / 2}, gate_up.options());
  tvm_bridge::DlView input_view(gate_up);
  tvm_bridge::DlView output_view(output);
  tvm_bridge::StreamScope stream(gate_up.device());
  tvm::ffi::Function::InvokeExternC(
      nullptr,
      reinterpret_cast<TVMFFISafeCallType>(
          silu_and_mul_clamp_library_->symbol("__tvm_ffi_run")),
      input_view.view(), output_view.view(), static_cast<float>(swiglu_limit));
  return output;
}

at::Tensor DeepseekAotOps::q_norm_rope(
    const at::Tensor& q, const at::Tensor& freqs_real,
    const at::Tensor& positions, double eps) {
  at::Tensor output = at::empty_like(q);
  q_norm_rope_out(q, output, freqs_real, positions, eps);
  return output;
}

void DeepseekAotOps::q_norm_rope_out(
    const at::Tensor& q, at::Tensor output,
    const at::Tensor& freqs_real, const at::Tensor& positions, double eps) {
  if (!q.is_cuda() || q.get_device() != device_index_ ||
      q.scalar_type() != at::kBFloat16 || q.dim() != 3 ||
      !q.is_contiguous() || q.size(2) != 512 ||
      !output.is_cuda() || output.get_device() != device_index_ ||
      output.scalar_type() != at::kBFloat16 || output.dim() != 3 ||
      output.sizes() != q.sizes() || output.stride(2) != 1 ||
      output.stride(1) != q.size(2) ||
      !freqs_real.is_cuda() || freqs_real.get_device() != device_index_ ||
      freqs_real.scalar_type() != at::kFloat || freqs_real.dim() != 2 ||
      freqs_real.size(1) != 64 || !freqs_real.is_contiguous() ||
      !positions.is_cuda() || positions.get_device() != device_index_ ||
      positions.dim() != 1 || positions.size(0) != q.size(0) ||
      (positions.scalar_type() != at::kInt &&
       positions.scalar_type() != at::kLong) ||
      !std::isfinite(eps) || eps <= 0.0) {
    throw std::invalid_argument("invalid DSV4 Q norm/RoPE input");
  }
  const auto& artifact = unique_artifact(
      "sgl_kernel_jit_dpsk_v4_main_q_norm_rope_bf16_t_512_64_true_true",
      "tvm_ffi_safe_call");
  if (!q_norm_rope_library_) {
    q_norm_rope_library_ = package_->load_tvm_ffi(artifact);
  }
  tvm_bridge::DlView q_view(q);
  tvm_bridge::DlView output_view(output);
  tvm_bridge::DlView freqs_view(freqs_real);
  tvm_bridge::DlView positions_view(positions);
  tvm_bridge::StreamScope stream(q.device());
  tvm::ffi::Function::InvokeExternC(
      nullptr,
      reinterpret_cast<TVMFFISafeCallType>(
          q_norm_rope_library_->symbol("__tvm_ffi_forward")),
      q_view.view(), output_view.view(), freqs_view.view(),
      positions_view.view(), static_cast<float>(eps));
}

void DeepseekAotOps::rope_inplace(
    at::Tensor q_rope, const at::Tensor& freqs_real,
    const at::Tensor& positions, bool inverse) {
  if (!q_rope.is_cuda() || q_rope.get_device() != device_index_ ||
      q_rope.scalar_type() != at::kBFloat16 || q_rope.dim() != 3 ||
      q_rope.size(2) != 64 || q_rope.stride(2) != 1 ||
      !freqs_real.is_cuda() || freqs_real.get_device() != device_index_ ||
      freqs_real.scalar_type() != at::kFloat || freqs_real.dim() != 2 ||
      freqs_real.size(1) != 64 || !freqs_real.is_contiguous() ||
      !positions.is_cuda() || positions.get_device() != device_index_ ||
      positions.dim() != 1 || positions.size(0) != q_rope.size(0) ||
      (positions.scalar_type() != at::kInt &&
       positions.scalar_type() != at::kLong)) {
    throw std::invalid_argument("invalid DSV4 inverse RoPE input");
  }
  const auto& artifact = unique_artifact(
      "sgl_kernel_jit_dpsk_v4_fused_rope_true", "tvm_ffi_safe_call");
  if (!rope_library_) {
    rope_library_ = package_->load_tvm_ffi(artifact);
  }
  tvm_bridge::DlView q_view(q_rope);
  tvm_bridge::DlView freqs_view(freqs_real);
  tvm_bridge::DlView positions_view(positions);
  tvm_bridge::StreamScope stream(q_rope.device());
  const tvm::ffi::AnyView no_k;
  tvm::ffi::Function::InvokeExternC(
      nullptr,
      reinterpret_cast<TVMFFISafeCallType>(
          rope_library_->symbol("__tvm_ffi_forward")),
      q_view.view(), no_k, freqs_view.view(),
      positions_view.view(), inverse);
}

void DeepseekAotOps::kv_norm_rope_store(
    const at::Tensor& kv, const at::Tensor& kv_weight,
    const at::Tensor& freqs_real, const at::Tensor& positions,
    const at::Tensor& out_locations, at::Tensor cache, double eps) {
  constexpr std::int64_t kHeadDim = 512;
  constexpr std::int64_t kRopeDim = 64;
  constexpr std::int64_t kPageSize = 256;
  const std::int64_t kBytesPerPage =
      DeepseekV4CacheLayout::packaged_defaults().kv_bytes_per_page_padded;
  if (!kv.is_cuda() || kv.get_device() != device_index_ ||
      kv.scalar_type() != at::kBFloat16 || kv.dim() != 2 ||
      kv.size(1) != kHeadDim || kv.stride(1) != 1 ||
      !kv_weight.is_cuda() || kv_weight.get_device() != device_index_ ||
      kv_weight.numel() != kHeadDim ||
      !freqs_real.is_cuda() || freqs_real.get_device() != device_index_ ||
      freqs_real.scalar_type() != at::kFloat || freqs_real.dim() != 2 ||
      freqs_real.size(1) != kRopeDim || !freqs_real.is_contiguous() ||
      !positions.is_cuda() || positions.get_device() != device_index_ ||
      positions.dim() != 1 || positions.size(0) != kv.size(0) ||
      !out_locations.is_cuda() ||
      out_locations.get_device() != device_index_ ||
      out_locations.scalar_type() != at::kInt ||
      out_locations.dim() != 1 || out_locations.size(0) != kv.size(0) ||
      !cache.is_cuda() || cache.get_device() != device_index_ ||
      cache.scalar_type() != at::kByte || cache.dim() != 2 ||
      cache.size(1) != kBytesPerPage || !cache.is_contiguous() ||
      !std::isfinite(eps) || eps <= 0.0) {
    throw std::invalid_argument("invalid DSV4 fused KV cache store input");
  }
  const auto& artifact = unique_artifact(
      "sgl_kernel_jit_dpsk_v4_main_k_norm_rope_flashmla_bf16_t_512_64_"
      "256_V4_true",
      "tvm_ffi_safe_call");
  if (!kv_norm_rope_store_library_)
    kv_norm_rope_store_library_ = package_->load_tvm_ffi(artifact);
  tvm_bridge::DlView kv_view(kv);
  tvm_bridge::DlView weight_view(kv_weight);
  tvm_bridge::DlView freqs_view(freqs_real);
  tvm_bridge::DlView positions_view(positions);
  tvm_bridge::DlView locations_view(out_locations);
  tvm_bridge::DlView cache_view(cache);
  tvm_bridge::StreamScope stream(kv.device());
  tvm::ffi::Function::InvokeExternC(
      nullptr,
      reinterpret_cast<TVMFFISafeCallType>(
          kv_norm_rope_store_library_->symbol("__tvm_ffi_forward")),
      kv_view.view(), weight_view.view(), freqs_view.view(),
      positions_view.view(), locations_view.view(), cache_view.view(),
      static_cast<float>(eps));
}

DeepseekCompressPrefillResult
DeepseekAotOps::compress_prefill_contiguous(
    const at::Tensor& kv_score_input, const at::Tensor& ape,
    std::int64_t head_dim, std::int64_t compress_ratio) {
  if (!kv_score_input.is_cuda() ||
      kv_score_input.get_device() != device_index_ ||
      kv_score_input.scalar_type() != at::kFloat ||
      kv_score_input.dim() != 2 || !kv_score_input.is_contiguous() ||
      (head_dim != 512 && head_dim != 128) ||
      (compress_ratio != 4 && compress_ratio != 128) ||
      (head_dim == 128 && compress_ratio != 4) ||
      kv_score_input.size(1) !=
          2 * head_dim * (compress_ratio == 4 ? 2 : 1) ||
      !ape.is_cuda() || ape.get_device() != device_index_ ||
      ape.scalar_type() != at::kFloat || !ape.is_contiguous() ||
      ape.sizes() != at::IntArrayRef(
          {compress_ratio * (compress_ratio == 4 ? 2 : 1), head_dim})) {
    throw std::invalid_argument("invalid DSV4 contiguous compressor input");
  }
  const std::int64_t tokens = kv_score_input.size(0);
  const std::int64_t compressed_tokens = tokens / compress_ratio;
  at::Tensor output = at::empty(
      {compressed_tokens, head_dim}, kv_score_input.options());

  struct alignas(16) CompressPlan {
    std::uint32_t seq_len;
    std::uint16_t ragged_id;
    std::uint16_t buffer_len;
    std::int32_t read_page_0;
    std::int32_t read_page_1;
  };
  static_assert(sizeof(CompressPlan) == 16);
  std::vector<CompressPlan> host_plan;
  host_plan.reserve(static_cast<std::size_t>(compressed_tokens));
  const std::int64_t window =
      compress_ratio * (compress_ratio == 4 ? 2 : 1);
  for (std::int64_t block = 0; block < compressed_tokens; ++block) {
    const std::int64_t position =
        (block + 1) * compress_ratio - 1;
    const std::int64_t position0 =
        std::max<std::int64_t>(position - compress_ratio, 0);
    const auto page = [&](std::int64_t value) {
      return compress_ratio == 4 ? ((value / 4) & 1) : 0;
    };
    host_plan.push_back({
        static_cast<std::uint32_t>(position + 1),
        static_cast<std::uint16_t>(position),
        static_cast<std::uint16_t>(
            window - std::min<std::int64_t>(position + 1, window)),
        static_cast<std::int32_t>(page(position0)),
        static_cast<std::int32_t>(page(position))});
  }
  at::Tensor plan_cpu = at::empty(
      {compressed_tokens, 16},
      at::TensorOptions().device(at::kCPU).dtype(at::kByte));
  if (!host_plan.empty()) {
    std::memcpy(plan_cpu.data_ptr(), host_plan.data(),
                host_plan.size() * sizeof(CompressPlan));
  }
  at::Tensor plan = plan_cpu.to(kv_score_input.device(), true);
  at::Tensor write_plan = at::empty(
      {0, 8}, kv_score_input.options().dtype(at::kByte));
  const std::int64_t element =
      2 * head_dim * (compress_ratio == 4 ? 2 : 1);
  at::Tensor state = at::empty(
      {compress_ratio == 4 ? 2 : 1, compress_ratio, element},
      kv_score_input.options());

  const char* operation = head_dim == 128
      ? "sgl_kernel_jit_dpsk_v4_compress_4_v2_128_fp32_t_fp32_t_fp32_t_true"
      : (compress_ratio == 4
          ? "sgl_kernel_jit_dpsk_v4_compress_4_v2_512_fp32_t_fp32_t_fp32_t_true"
          : "sgl_kernel_jit_dpsk_v4_compress_128_v2_512_fp32_t_fp32_t_fp32_t_true");
  std::unique_ptr<AotLibrary>& library = head_dim == 128
      ? compress_c4_128_library_
      : (compress_ratio == 4 ? compress_c4_512_library_
                             : compress_c128_512_library_);
  if (!library)
    library = package_->load_tvm_ffi(
        unique_artifact(operation, "tvm_ffi_safe_call"));
  tvm_bridge::DlView state_view(state);
  tvm_bridge::DlView input_view(kv_score_input);
  tvm_bridge::DlView output_view(output);
  tvm_bridge::DlView ape_view(ape);
  tvm_bridge::DlView plan_view(plan);
  tvm_bridge::DlView write_view(write_plan);
  tvm_bridge::StreamScope stream(kv_score_input.device());
  tvm::ffi::Function::InvokeExternC(
      nullptr,
      reinterpret_cast<TVMFFISafeCallType>(
          library->symbol("__tvm_ffi_prefill")),
      state_view.view(), input_view.view(), output_view.view(),
      ape_view.view(), plan_view.view(), write_view.view());
  return {std::move(output), std::move(plan), std::move(state)};
}

DeepseekCompressPrefillResult DeepseekAotOps::compress_prefill_paged(
    const at::Tensor& kv_score_input, const at::Tensor& ape,
    at::Tensor state, const at::Tensor& request_indices,
    const at::Tensor& request_to_token,
    const at::Tensor& sequence_lengths,
    const at::Tensor& extend_lengths, std::int64_t head_dim,
    std::int64_t compress_ratio, std::int64_t swa_page_size,
    std::int64_t ring_size, const at::Tensor& full_to_state,
    bool use_req_ring, bool use_cuda_graph) {
  DeepseekCompressPrefillMetadata metadata =
      prepare_compress_prefill_paged(
          request_indices, request_to_token, sequence_lengths,
          extend_lengths, kv_score_input.size(0), compress_ratio,
          swa_page_size, ring_size, full_to_state, use_req_ring,
          use_cuda_graph);
  return compress_prefill_paged(
      kv_score_input, ape, std::move(state), metadata,
      head_dim, compress_ratio);
}

DeepseekCompressPrefillMetadata
DeepseekAotOps::prepare_compress_prefill_paged(
    const at::Tensor& request_indices,
    const at::Tensor& request_to_token,
    const at::Tensor& sequence_lengths,
    const at::Tensor& extend_lengths,
    std::int64_t num_query_tokens,
    std::int64_t compress_ratio,
    std::int64_t swa_page_size,
    std::int64_t ring_size,
    const at::Tensor& full_to_state,
    bool use_req_ring,
    bool use_cuda_graph) {
  if (!request_indices.is_cuda() ||
      request_indices.get_device() != device_index_ ||
      request_indices.scalar_type() != at::kLong ||
      request_indices.dim() != 1 || request_indices.numel() <= 0 ||
      !request_indices.is_contiguous() ||
      !request_to_token.is_cuda() ||
      request_to_token.get_device() != device_index_ ||
      request_to_token.scalar_type() != at::kInt ||
      request_to_token.dim() != 2 || !request_to_token.is_contiguous() ||
      // Lengths on the device (the GPU planner, padded to num_query_tokens for
      // CUDA graphs) or on the host (the exact plan of an eager prefill).
      !(sequence_lengths.is_cpu() ||
        (sequence_lengths.is_cuda() && sequence_lengths.get_device() == device_index_)) ||
      sequence_lengths.device() != extend_lengths.device() ||
      sequence_lengths.scalar_type() != at::kLong ||
      !sequence_lengths.is_contiguous() ||
      extend_lengths.scalar_type() != at::kLong ||
      !extend_lengths.is_contiguous() ||
      sequence_lengths.sizes() != request_indices.sizes() ||
      extend_lengths.sizes() != request_indices.sizes() ||
      num_query_tokens < request_indices.numel() ||
      (compress_ratio != 4 && compress_ratio != 128) ||
      swa_page_size <= 0 || ring_size <= 0 ||
      swa_page_size % ring_size != 0 || ring_size % compress_ratio != 0 ||
      !full_to_state.is_cuda() ||
      full_to_state.get_device() != device_index_ ||
      full_to_state.scalar_type() != at::kLong ||
      full_to_state.dim() != 1 || !full_to_state.is_contiguous()) {
    throw std::invalid_argument(
        "invalid DSV4 paged prefill compressor metadata input");
  }
  if (!compress_plan_library_) {
    compress_plan_library_ = package_->load_tvm_ffi(unique_artifact(
        "sgl_kernel_jit_dpsk_v4_compress_plan", "tvm_ffi_safe_call"));
  }
  // Host lengths need a pinned scratch of num_q_tokens * kPrefillPlanBytes for
  // the plans the planner uploads.
  constexpr std::int64_t kPrefillPlanBytes = 24;
  const bool host_lengths = sequence_lengths.is_cpu();
  at::Tensor pin_buffer = at::empty(
      {host_lengths ? num_query_tokens * kPrefillPlanBytes : 0},
      at::TensorOptions().device(at::kCPU).dtype(at::kByte).pinned_memory(host_lengths));
  tvm_bridge::DlView request_view(request_indices);
  tvm_bridge::DlView mapping_view(request_to_token);
  tvm_bridge::DlView full_to_state_view(full_to_state);
  tvm_bridge::DlView sequence_view(sequence_lengths);
  tvm_bridge::DlView extend_view(extend_lengths);
  tvm_bridge::DlView pin_view(pin_buffer);
  tvm_bridge::StreamScope stream(request_indices.device());
  tvm::ffi::Any plan_any = tvm::ffi::Function::InvokeExternC(
      nullptr,
      reinterpret_cast<TVMFFISafeCallType>(
          compress_plan_library_->symbol("__tvm_ffi_plan_prefill")),
      request_view.view(), mapping_view.view(), full_to_state_view.view(),
      sequence_view.view(), extend_view.view(), pin_view.view(),
      static_cast<std::uint32_t>(num_query_tokens),
      static_cast<std::int32_t>(compress_ratio),
      static_cast<std::int32_t>(swa_page_size),
      static_cast<std::int32_t>(ring_size), use_req_ring,
      use_cuda_graph);
  auto plans = plan_any.cast<
      tvm::ffi::Tuple<tvm::ffi::Tensor, tvm::ffi::Tensor>>();
  if (host_lengths) {
    // The planner's uploads read the scratch asynchronously: keep the
    // caching host allocator from reusing it before they ran.
    at::getHostAllocator(at::kCUDA)->record_event(
        pin_buffer.storage().mutable_data(),
        pin_buffer.storage().data_ptr().get_context(),
        c10::cuda::getCurrentCUDAStream(device_index_).unwrap());
  }
  return {
      .plan = at::fromDLPack(plans.get<0>().ToDLPack()),
      .write_plan = at::fromDLPack(plans.get<1>().ToDLPack()),
  };
}

DeepseekCompressPrefillResult DeepseekAotOps::compress_prefill_paged(
    const at::Tensor& kv_score_input, const at::Tensor& ape,
    at::Tensor state, const DeepseekCompressPrefillMetadata& metadata,
    std::int64_t head_dim, std::int64_t compress_ratio) {
  const std::int64_t element =
      2 * head_dim * (compress_ratio == 4 ? 2 : 1);
  const bool valid_state = state.dim() == 3 &&
      state.size(1) == compress_ratio && state.size(2) == element;
  if (!kv_score_input.is_cuda() ||
      kv_score_input.get_device() != device_index_ ||
      kv_score_input.scalar_type() != at::kFloat ||
      kv_score_input.dim() != 2 || !kv_score_input.is_contiguous() ||
      kv_score_input.size(1) != element ||
      (head_dim != 512 && head_dim != 128) ||
      (compress_ratio != 4 && compress_ratio != 128) ||
      (head_dim == 128 && compress_ratio != 4) ||
      !ape.is_cuda() || ape.device() != kv_score_input.device() ||
      ape.scalar_type() != at::kFloat || !ape.is_contiguous() ||
      ape.sizes() != at::IntArrayRef(
          {compress_ratio * (compress_ratio == 4 ? 2 : 1), head_dim}) ||
      !valid_state || !state.is_cuda() ||
      state.device() != kv_score_input.device() ||
      state.scalar_type() != at::kFloat || !state.is_contiguous() ||
      !metadata.plan.defined() || !metadata.plan.is_cuda() ||
      metadata.plan.device() != kv_score_input.device() ||
      !metadata.write_plan.defined() || !metadata.write_plan.is_cuda() ||
      metadata.write_plan.device() != kv_score_input.device()) {
    throw std::invalid_argument("invalid DSV4 paged prefill compressor input");
  }
  // compress_forward: one output row per compress plan (an eager prefill's
  // plan is compact; a CUDA-graph plan is padded to the query tokens).
  at::Tensor output = at::empty(
      {metadata.plan.size(0), head_dim}, kv_score_input.options());
  const char* operation = head_dim == 128
      ? "sgl_kernel_jit_dpsk_v4_compress_4_v2_128_fp32_t_fp32_t_fp32_t_true"
      : (compress_ratio == 4
          ? "sgl_kernel_jit_dpsk_v4_compress_4_v2_512_fp32_t_fp32_t_fp32_t_true"
          : "sgl_kernel_jit_dpsk_v4_compress_128_v2_512_fp32_t_fp32_t_fp32_t_true");
  std::unique_ptr<AotLibrary>& library = head_dim == 128
      ? compress_c4_128_library_
      : (compress_ratio == 4 ? compress_c4_512_library_
                             : compress_c128_512_library_);
  if (!library)
    library = package_->load_tvm_ffi(
        unique_artifact(operation, "tvm_ffi_safe_call"));
  tvm_bridge::DlView state_view(state);
  tvm_bridge::DlView input_view(kv_score_input);
  tvm_bridge::DlView output_view(output);
  tvm_bridge::DlView ape_view(ape);
  tvm_bridge::DlView plan_view(metadata.plan);
  tvm_bridge::DlView write_view(metadata.write_plan);
  tvm_bridge::StreamScope stream(kv_score_input.device());
  tvm::ffi::Function::InvokeExternC(
      nullptr,
      reinterpret_cast<TVMFFISafeCallType>(
          library->symbol("__tvm_ffi_prefill")),
      state_view.view(), input_view.view(), output_view.view(),
      ape_view.view(), plan_view.view(), write_view.view());
  return {std::move(output), metadata.plan, std::move(state)};
}

DeepseekCompressDecodeResult
DeepseekAotOps::compress_decode_contiguous(
    const at::Tensor& kv_score_input, const at::Tensor& ape,
    at::Tensor state, const at::Tensor& sequence_lengths,
    std::int64_t head_dim, std::int64_t compress_ratio) {
  const std::int64_t element =
      2 * head_dim * (compress_ratio == 4 ? 2 : 1);
  const bool valid_state_shape = compress_ratio == 4
      ? state.sizes() == at::IntArrayRef({2, 4, element})
      : state.sizes() == at::IntArrayRef({1, 128, element});
  if (!kv_score_input.is_cuda() ||
      kv_score_input.get_device() != device_index_ ||
      kv_score_input.scalar_type() != at::kFloat ||
      kv_score_input.dim() != 2 || !kv_score_input.is_contiguous() ||
      kv_score_input.size(0) != sequence_lengths.size(0) ||
      kv_score_input.size(1) != element ||
      (head_dim != 512 && head_dim != 128) ||
      (compress_ratio != 4 && compress_ratio != 128) ||
      (head_dim == 128 && compress_ratio != 4) ||
      !ape.is_cuda() || ape.get_device() != device_index_ ||
      ape.scalar_type() != at::kFloat || !ape.is_contiguous() ||
      ape.sizes() != at::IntArrayRef(
          {compress_ratio * (compress_ratio == 4 ? 2 : 1), head_dim}) ||
      !state.is_cuda() || state.get_device() != device_index_ ||
      state.scalar_type() != at::kFloat || !state.is_contiguous() ||
      !valid_state_shape ||
      !sequence_lengths.is_cuda() ||
      sequence_lengths.get_device() != device_index_ ||
      sequence_lengths.scalar_type() != at::kLong ||
      sequence_lengths.dim() != 1 || !sequence_lengths.is_contiguous()) {
    throw std::invalid_argument("invalid DSV4 contiguous compressor decode input");
  }
  if (!compress_plan_library_) {
    compress_plan_library_ = package_->load_tvm_ffi(unique_artifact(
        "sgl_kernel_jit_dpsk_v4_compress_plan", "tvm_ffi_safe_call"));
  }
  at::Tensor request_indices = at::zeros_like(sequence_lengths);
  tvm_bridge::DlView request_view(request_indices);
  tvm_bridge::DlView lengths_view(sequence_lengths);
  tvm_bridge::StreamScope stream(kv_score_input.device());
  tvm::ffi::Any plan_any = tvm::ffi::Function::InvokeExternC(
      nullptr,
      reinterpret_cast<TVMFFISafeCallType>(
          compress_plan_library_->symbol("__tvm_ffi_plan_decode_legacy")),
      request_view.view(), lengths_view.view(),
      static_cast<std::int32_t>(compress_ratio));
  at::Tensor plan = at::fromDLPack(
      plan_any.cast<tvm::ffi::Tensor>().ToDLPack());

  at::Tensor output = at::empty(
      {kv_score_input.size(0), head_dim}, kv_score_input.options());
  const char* operation = head_dim == 128
      ? "sgl_kernel_jit_dpsk_v4_compress_4_v2_128_fp32_t_fp32_t_fp32_t_true"
      : (compress_ratio == 4
          ? "sgl_kernel_jit_dpsk_v4_compress_4_v2_512_fp32_t_fp32_t_fp32_t_true"
          : "sgl_kernel_jit_dpsk_v4_compress_128_v2_512_fp32_t_fp32_t_fp32_t_true");
  std::unique_ptr<AotLibrary>& library = head_dim == 128
      ? compress_c4_128_library_
      : (compress_ratio == 4 ? compress_c4_512_library_
                             : compress_c128_512_library_);
  if (!library)
    library = package_->load_tvm_ffi(
        unique_artifact(operation, "tvm_ffi_safe_call"));
  tvm_bridge::DlView state_view(state);
  tvm_bridge::DlView input_view(kv_score_input);
  tvm_bridge::DlView output_view(output);
  tvm_bridge::DlView ape_view(ape);
  tvm_bridge::DlView plan_view(plan);
  tvm::ffi::Function::InvokeExternC(
      nullptr,
      reinterpret_cast<TVMFFISafeCallType>(
          library->symbol("__tvm_ffi_decode")),
      state_view.view(), input_view.view(), output_view.view(),
      ape_view.view(), plan_view.view());
  return {std::move(output), std::move(plan)};
}

DeepseekCompressDecodeResult DeepseekAotOps::compress_decode_paged(
    const at::Tensor& kv_score_input, const at::Tensor& ape,
    at::Tensor state, const at::Tensor& request_indices,
    const at::Tensor& request_to_token,
    const at::Tensor& sequence_lengths, std::int64_t head_dim,
    std::int64_t compress_ratio, std::int64_t swa_page_size,
    std::int64_t ring_size, const at::Tensor& full_to_state,
    bool use_req_ring) {
  const auto metadata = prepare_compress_decode_paged(
      request_indices, request_to_token, sequence_lengths, compress_ratio,
      swa_page_size, ring_size, full_to_state, use_req_ring);
  return compress_decode_paged(kv_score_input, ape, std::move(state), metadata,
                              head_dim, compress_ratio);
}

DeepseekCompressDecodeMetadata DeepseekAotOps::prepare_compress_decode_paged(
    const at::Tensor& request_indices, const at::Tensor& request_to_token,
    const at::Tensor& sequence_lengths, std::int64_t compress_ratio,
    std::int64_t swa_page_size, std::int64_t ring_size,
    const at::Tensor& full_to_state, bool use_req_ring) {
  if (!request_indices.is_cuda() ||
      request_indices.get_device() != device_index_ ||
      request_indices.scalar_type() != at::kLong ||
      request_indices.dim() != 1 || request_indices.numel() <= 0 ||
      !request_indices.is_contiguous() ||
      !request_to_token.is_cuda() ||
      request_to_token.get_device() != device_index_ ||
      request_to_token.scalar_type() != at::kInt ||
      request_to_token.dim() != 2 || !request_to_token.is_contiguous() ||
      !sequence_lengths.is_cuda() ||
      sequence_lengths.get_device() != device_index_ ||
      sequence_lengths.scalar_type() != at::kLong ||
      !sequence_lengths.is_contiguous() ||
      sequence_lengths.sizes() != request_indices.sizes() ||
      (compress_ratio != 4 && compress_ratio != 128) ||
      (use_req_ring && compress_ratio != 4) ||
      swa_page_size <= 0 || ring_size <= 0 ||
      swa_page_size % ring_size != 0 || ring_size % compress_ratio != 0 ||
      !full_to_state.is_cuda() ||
      full_to_state.get_device() != device_index_ ||
      full_to_state.scalar_type() != at::kLong ||
      full_to_state.dim() != 1 || !full_to_state.is_contiguous()) {
    throw std::invalid_argument("invalid DSV4 paged decode compressor metadata input");
  }
  if (!compress_plan_library_) {
    compress_plan_library_ = package_->load_tvm_ffi(unique_artifact(
        "sgl_kernel_jit_dpsk_v4_compress_plan", "tvm_ffi_safe_call"));
  }
  tvm_bridge::DlView request_view(request_indices);
  tvm_bridge::DlView mapping_view(request_to_token);
  tvm_bridge::DlView full_view(full_to_state);
  tvm_bridge::DlView sequence_view(sequence_lengths);
  tvm_bridge::StreamScope stream(request_indices.device());
  tvm::ffi::Any plan_any = tvm::ffi::Function::InvokeExternC(
      nullptr,
      reinterpret_cast<TVMFFISafeCallType>(
          compress_plan_library_->symbol("__tvm_ffi_plan_decode")),
      request_view.view(), mapping_view.view(), full_view.view(),
      sequence_view.view(), static_cast<std::int32_t>(compress_ratio),
      static_cast<std::int32_t>(swa_page_size),
      static_cast<std::int32_t>(ring_size), use_req_ring);
  at::Tensor plan = at::fromDLPack(
      plan_any.cast<tvm::ffi::Tensor>().ToDLPack());
  return {compress_ratio, std::move(plan)};
}

DeepseekCompressDecodeResult DeepseekAotOps::compress_decode_paged(
    const at::Tensor& kv_score_input, const at::Tensor& ape,
    at::Tensor state, const DeepseekCompressDecodeMetadata& metadata,
    std::int64_t head_dim, std::int64_t compress_ratio) {
  const std::int64_t element =
      2 * head_dim * (compress_ratio == 4 ? 2 : 1);
  if (!kv_score_input.is_cuda() ||
      kv_score_input.get_device() != device_index_ ||
      kv_score_input.scalar_type() != at::kFloat ||
      kv_score_input.dim() != 2 || !kv_score_input.is_contiguous() ||
      kv_score_input.size(1) != element ||
      !ape.is_cuda() || ape.device() != kv_score_input.device() ||
      ape.scalar_type() != at::kFloat || !ape.is_contiguous() ||
      ape.sizes() != at::IntArrayRef(
          {compress_ratio == 4 ? 8 : 128, head_dim}) ||
      !state.is_cuda() || state.device() != kv_score_input.device() ||
      state.scalar_type() != at::kFloat || !state.is_contiguous() ||
      state.dim() != 3 || state.size(1) != compress_ratio ||
      state.size(2) != element ||
      (head_dim != 512 && head_dim != 128) ||
      (compress_ratio != 4 && compress_ratio != 128) ||
      (head_dim == 128 && compress_ratio != 4) ||
      metadata.compress_ratio != compress_ratio ||
      !metadata.plan.is_cuda() ||
      metadata.plan.device() != kv_score_input.device() ||
      metadata.plan.scalar_type() != at::kByte ||
      !metadata.plan.is_contiguous() ||
      metadata.plan.sizes() != at::IntArrayRef({kv_score_input.size(0), 16})) {
    throw std::invalid_argument("invalid DSV4 paged compressor decode input or metadata");
  }
  tvm_bridge::StreamScope stream(kv_score_input.device());
  at::Tensor output = at::empty(
      {kv_score_input.size(0), head_dim}, kv_score_input.options());
  const char* operation = head_dim == 128
      ? "sgl_kernel_jit_dpsk_v4_compress_4_v2_128_fp32_t_fp32_t_fp32_t_true"
      : (compress_ratio == 4
          ? "sgl_kernel_jit_dpsk_v4_compress_4_v2_512_fp32_t_fp32_t_fp32_t_true"
          : "sgl_kernel_jit_dpsk_v4_compress_128_v2_512_fp32_t_fp32_t_fp32_t_true");
  std::unique_ptr<AotLibrary>& library = head_dim == 128
      ? compress_c4_128_library_
      : (compress_ratio == 4 ? compress_c4_512_library_
                             : compress_c128_512_library_);
  if (!library)
    library = package_->load_tvm_ffi(
        unique_artifact(operation, "tvm_ffi_safe_call"));
  tvm_bridge::DlView state_view(state);
  tvm_bridge::DlView input_view(kv_score_input);
  tvm_bridge::DlView output_view(output);
  tvm_bridge::DlView ape_view(ape);
  tvm_bridge::DlView plan_view(metadata.plan);
  tvm::ffi::Function::InvokeExternC(
      nullptr,
      reinterpret_cast<TVMFFISafeCallType>(library->symbol("__tvm_ffi_decode")),
      state_view.view(), input_view.view(), output_view.view(),
      ape_view.view(), plan_view.view());
  return {std::move(output), metadata.plan};
}

void DeepseekAotOps::compress_norm_rope_store(
    const at::Tensor& compressed, const at::Tensor& plan,
    const at::Tensor& norm_weight, const at::Tensor& freqs_real,
    const at::Tensor& out_locations, at::Tensor cache,
    std::int64_t page_size, std::int64_t compress_ratio, double eps,
    bool decode) {
  if (!compressed.is_cuda() || compressed.get_device() != device_index_ ||
      compressed.scalar_type() != at::kFloat || compressed.dim() != 2 ||
      (compressed.size(1) != 512 && compressed.size(1) != 128) ||
      !compressed.is_contiguous() ||
      !plan.is_cuda() || plan.get_device() != device_index_ ||
      plan.scalar_type() != at::kByte || plan.dim() != 2 ||
      plan.sizes() != at::IntArrayRef({compressed.size(0), 16}) ||
      !norm_weight.is_cuda() || norm_weight.get_device() != device_index_ ||
      norm_weight.scalar_type() != at::kFloat ||
      norm_weight.numel() != compressed.size(1) ||
      !freqs_real.is_cuda() || freqs_real.get_device() != device_index_ ||
      freqs_real.scalar_type() != at::kFloat || freqs_real.dim() != 2 ||
      freqs_real.size(1) != 64 || !freqs_real.is_contiguous() ||
      !out_locations.is_cuda() ||
      out_locations.get_device() != device_index_ ||
      out_locations.scalar_type() != at::kLong ||
      out_locations.dim() != 1 ||
      out_locations.size(0) < compressed.size(0) ||
      !cache.is_cuda() || cache.get_device() != device_index_ ||
      cache.scalar_type() != at::kByte || cache.dim() != 2 ||
      !cache.is_contiguous() ||
      !std::isfinite(eps) || eps <= 0.0 ||
      !((compress_ratio == 4 && page_size == 64) ||
        (compress_ratio == 128 && page_size == 2))) {
    throw std::invalid_argument("invalid DSV4 compressed KV store input");
  }
  const char* operation = compressed.size(1) == 128
      ? "sgl_kernel_jit_dpsk_v4_fused_norm_rope_v2_fp32_t_128_64_64_0_false_V4_true"
      : (compress_ratio == 4
          ? "sgl_kernel_jit_dpsk_v4_fused_norm_rope_v2_fp32_t_512_64_64_0_false_V4_true"
          : "sgl_kernel_jit_dpsk_v4_fused_norm_rope_v2_fp32_t_512_64_2_0_false_V4_true");
  std::unique_ptr<AotLibrary>& library = compressed.size(1) == 128
      ? compress_norm_c4_128_library_
      : (compress_ratio == 4 ? compress_norm_c4_512_library_
                             : compress_norm_c128_512_library_);
  if (!library)
    library = package_->load_tvm_ffi(
        unique_artifact(operation, "tvm_ffi_safe_call"));
  tvm_bridge::DlView input_view(compressed);
  tvm_bridge::DlView plan_view(plan);
  tvm_bridge::DlView weight_view(norm_weight);
  tvm_bridge::DlView freqs_view(freqs_real);
  tvm_bridge::DlView locations_view(out_locations);
  tvm_bridge::DlView cache_view(cache);
  tvm_bridge::StreamScope stream(compressed.device());
  tvm::ffi::Function::InvokeExternC(
      nullptr,
      reinterpret_cast<TVMFFISafeCallType>(
          library->symbol("__tvm_ffi_forward")),
      input_view.view(), plan_view.view(), weight_view.view(),
      static_cast<float>(eps), freqs_view.view(), locations_view.view(),
      cache_view.view(), decode, static_cast<std::uint32_t>(compress_ratio));
}

at::Tensor DeepseekAotOps::dequantize_k_cache_paged(
    const at::Tensor& cache, const at::Tensor& token_locations,
    std::int64_t page_size, at::Tensor output) {
  if (!cache.is_cuda() || cache.get_device() != device_index_ ||
      cache.scalar_type() != at::kByte || cache.dim() != 2 ||
      !cache.is_contiguous() || !token_locations.is_cuda() ||
      token_locations.get_device() != device_index_ ||
      token_locations.scalar_type() != at::kInt ||
      token_locations.dim() != 1 || !token_locations.is_contiguous() ||
      page_size <= 0) {
    throw std::invalid_argument(
        "DeepSeek paged-cache dequant requires contiguous CUDA uint8 cache "
        "and int32 locations");
  }
  const std::int64_t expected_page_bytes =
      DeepseekV4CacheLayout::packaged_defaults().kv_page_bytes_padded(
          page_size);
  if (cache.size(1) != expected_page_bytes) {
    throw std::invalid_argument("DeepSeek paged-cache byte stride mismatch");
  }

  if (!output.defined()) output = at::empty(
      {token_locations.numel(), 1, 512},
      cache.options().dtype(at::kBFloat16));
  if (output.device() != cache.device() || output.scalar_type() != at::kBFloat16 ||
      output.sizes() != at::IntArrayRef({token_locations.numel(), 1, 512}) ||
      !output.is_contiguous())
    throw std::invalid_argument("DeepSeek paged-cache dequant output shape mismatch");
  if (token_locations.numel() == 0) return output;
  const std::int64_t num_tokens = token_locations.numel();
  TritonLaunchArgs args = dequantize_k_cache_paged_args(
      output, cache.reshape({-1}), token_locations, cache.size(1), page_size);
  launch_triton("_dequantize_k_cache_paged_kernel", args,
                {static_cast<std::uint32_t>(
                     (num_tokens + kDequantTokensPerProgram - 1) / kDequantTokensPerProgram),
                 1, 1});
  return output;
}

void DeepseekAotOps::prepare_dequantize_k_cache_paged(
    std::span<const std::int64_t> page_sizes) const {
  for (const auto& key : dequantize_k_cache_paged_warmup_keys(page_sizes))
    kernels_->prepare_triton("_dequantize_k_cache_paged_kernel", key);
}

std::pair<at::Tensor, at::Tensor> DeepseekAotOps::gather_index_k_scale(
    const at::Tensor& cache, const at::Tensor& page_indices,
    const at::Tensor& sequence_lengths, std::int64_t total_tokens,
    std::int64_t max_sequence_length, std::int64_t page_size,
    std::int64_t index_head_dim) {
  const auto valid_indices = [&](const at::Tensor& tensor) {
    return tensor.is_cuda() && tensor.get_device() == device_index_ &&
           tensor.is_contiguous() &&
           (tensor.scalar_type() == at::kInt || tensor.scalar_type() == at::kLong);
  };
  if (!cache.is_cuda() || cache.get_device() != device_index_ ||
      cache.scalar_type() != at::kByte || cache.dim() != 2 ||
      !cache.is_contiguous() || !valid_indices(page_indices) ||
      !valid_indices(sequence_lengths) || page_indices.dim() != 2 ||
      sequence_lengths.dim() != 1 || sequence_lengths.numel() <= 0 ||
      page_indices.size(0) != sequence_lengths.numel() || page_size <= 0 ||
      index_head_dim <= 0 || total_tokens < 0 || max_sequence_length < 0 ||
      cache.size(1) != page_size * (index_head_dim + 4) ||
      max_sequence_length > page_indices.size(1) * page_size ||
      total_tokens > sequence_lengths.numel() * max_sequence_length) {
    throw std::invalid_argument(
        "DeepSeek indexer gather requires a packed byte cache, matching CUDA "
        "page tables/sequence lengths, and valid token extents");
  }
  at::Tensor keys = at::empty({total_tokens, index_head_dim}, cache.options());
  at::Tensor scales = at::empty({total_tokens, 4}, cache.options());
  if (total_tokens != 0) {
    // Launch geometry and constants of _get_k_and_s_triton_kernel.
    constexpr std::int64_t block_tokens = 256;
    constexpr std::int64_t block_keys = 128;
    TritonLaunchArgs args;
    args.pointer(cache).pointer(page_indices).pointer(keys).pointer(scales)
        .pointer(sequence_lengths)
        .constexpr_int(next_power_of_two(sequence_lengths.numel()))
        .constexpr_int(page_size).constexpr_int(cache.size(1))
        .constexpr_int(index_head_dim).constexpr_int(page_size * index_head_dim)
        .integer(page_indices.size(1)).constexpr_int(block_tokens)
        .constexpr_int(block_keys);
    launch_triton("_get_k_and_s_triton_kernel", args,
                  {static_cast<std::uint32_t>(sequence_lengths.numel()),
                   static_cast<std::uint32_t>(
                       (max_sequence_length + block_tokens - 1) / block_tokens),
                   static_cast<std::uint32_t>(
                       (index_head_dim + block_keys - 1) / block_keys)});
  }
  return {std::move(keys), std::move(scales)};
}

DeepseekIndexerQuery DeepseekAotOps::q_indexer_rope_hadamard_quant(
    const at::Tensor& query, const at::Tensor& weights,
    double weight_scale, const at::Tensor& freqs_real,
    const at::Tensor& positions) {
  if (!query.is_cuda() || query.get_device() != device_index_ ||
      query.scalar_type() != at::kBFloat16 || query.dim() != 3 ||
      query.size(1) != 64 || query.size(2) != 128 ||
      !query.is_contiguous() || !weights.is_cuda() ||
      weights.get_device() != device_index_ ||
      weights.scalar_type() != at::kBFloat16 ||
      weights.sizes() != at::IntArrayRef({query.size(0), query.size(1)}) ||
      !weights.is_contiguous() || !freqs_real.is_cuda() ||
      freqs_real.get_device() != device_index_ ||
      freqs_real.scalar_type() != at::kFloat || freqs_real.dim() != 2 ||
      freqs_real.size(1) != 64 || !freqs_real.is_contiguous() ||
      !positions.is_cuda() || positions.get_device() != device_index_ ||
      positions.dim() != 1 || positions.size(0) != query.size(0) ||
      (positions.scalar_type() != at::kInt &&
       positions.scalar_type() != at::kLong) ||
      !std::isfinite(weight_scale) || weight_scale <= 0.0) {
    throw std::invalid_argument("invalid DSV4 indexer query input");
  }
  if (!q_indexer_library_) {
    q_indexer_library_ = package_->load_tvm_ffi(unique_artifact(
        "sgl_kernel_jit_dpsk_v4_main_q_indexer_rope_hadamard_quant_bf16_t_true",
        "tvm_ffi_safe_call"));
  }
  at::Tensor query_fp8 = at::empty(
      query.sizes(), query.options().dtype(at::kFloat8_e4m3fn));
  at::Tensor scaled_weights = at::empty(
      {query.size(0), query.size(1), 1},
      weights.options().dtype(at::kFloat));
  tvm_bridge::DlView query_view(query);
  tvm_bridge::DlView query_fp8_view(query_fp8);
  tvm_bridge::DlView weights_view(weights);
  tvm_bridge::DlView scaled_weights_view(scaled_weights);
  tvm_bridge::DlView freqs_view(freqs_real);
  tvm_bridge::DlView positions_view(positions);
  tvm_bridge::StreamScope stream(query.device());
  tvm::ffi::Function::InvokeExternC(
      nullptr,
      reinterpret_cast<TVMFFISafeCallType>(
          q_indexer_library_->symbol("__tvm_ffi_forward")),
      query_view.view(), query_fp8_view.view(), weights_view.view(),
      scaled_weights_view.view(), static_cast<float>(weight_scale),
      freqs_view.view(), positions_view.view());
  return {std::move(query_fp8), std::move(scaled_weights)};
}

at::Tensor DeepseekAotOps::topk_transform_c4(
    const at::Tensor& scores,
    const at::Tensor& seq_lens,
    const at::Tensor& page_table,
    std::int64_t page_size) {
  constexpr std::int64_t kTopK = 512;
  if (!scores.is_cuda() || scores.get_device() != device_index_ ||
      scores.scalar_type() != at::kFloat || scores.dim() != 2 ||
      scores.stride(1) != 1 || !seq_lens.is_cuda() ||
      seq_lens.get_device() != device_index_ ||
      seq_lens.scalar_type() != at::kInt || seq_lens.dim() != 1 ||
      !seq_lens.is_contiguous() || seq_lens.size(0) != scores.size(0) ||
      !page_table.is_cuda() || page_table.get_device() != device_index_ ||
      page_table.scalar_type() != at::kInt || page_table.dim() != 2 ||
      page_table.size(0) != scores.size(0) || page_table.stride(1) != 1 ||
      page_size <= 0 || (page_size & (page_size - 1)) != 0) {
    throw std::invalid_argument("invalid DSV4 C4 Top-K input");
  }
  if (!topk_v1_library_) {
    topk_v1_library_ = package_->load_tvm_ffi(unique_artifact(
        "sgl_kernel_jit_dpsk_v4_topk_v1_true", "tvm_ffi_safe_call"));
  }
  at::Tensor page_indices = at::empty(
      {scores.size(0), kTopK}, seq_lens.options());
  at::Tensor raw_indices = at::empty_like(page_indices);
  tvm_bridge::DlView scores_view(scores);
  tvm_bridge::DlView seq_lens_view(seq_lens);
  tvm_bridge::DlView page_table_view(page_table);
  tvm_bridge::DlView page_indices_view(page_indices);
  tvm_bridge::DlView raw_indices_view(raw_indices);
  tvm_bridge::StreamScope stream(scores.device());
  tvm::ffi::Function::InvokeExternC(
      nullptr,
      reinterpret_cast<TVMFFISafeCallType>(
          topk_v1_library_->symbol("__tvm_ffi_topk_transform")),
      scores_view.view(), seq_lens_view.view(), page_table_view.view(),
      page_indices_view.view(), page_size, raw_indices_view.view());
  return raw_indices;
}

void DeepseekAotOps::load_topk_v2() {
  topk_v2_library_ = load_topk_v2_module(*package_, device_index_);
}

void DeepseekAotOps::plan_topk_v2(
    const at::Tensor& seq_lens, at::Tensor metadata) {
  if (!seq_lens.is_cuda() || seq_lens.get_device() != device_index_ ||
      seq_lens.scalar_type() != at::kInt || seq_lens.dim() != 1 ||
      !seq_lens.is_contiguous() || !metadata.is_cuda() ||
      metadata.get_device() != device_index_ ||
      metadata.scalar_type() != at::kInt || metadata.dim() != 2 ||
      metadata.size(0) != seq_lens.size(0) + 1 || metadata.size(1) != 2 ||
      !metadata.is_contiguous()) {
    throw std::invalid_argument("invalid DSV4 Top-K v2 plan input");
  }
  if (!topk_v2_library_) load_topk_v2();
  tvm_bridge::DlView lengths_view(seq_lens);
  tvm_bridge::DlView metadata_view(metadata);
  tvm_bridge::StreamScope stream(seq_lens.device());
  tvm::ffi::Function::InvokeExternC(
      nullptr,
      reinterpret_cast<TVMFFISafeCallType>(
          topk_v2_library_->symbol("__tvm_ffi_topk_plan")),
      // plan_topk_v2(seq_lens): static_threshold -1 selects the kernel's
      // own routing heuristic.
      lengths_view.view(), metadata_view.view(), std::int32_t{-1});
}

at::Tensor DeepseekAotOps::topk_raw_v2(
    const at::Tensor& scores, const at::Tensor& lengths,
    const at::Tensor& metadata, std::int64_t topk) {
  if (!scores.is_cuda() || scores.get_device()!=device_index_ ||
      scores.scalar_type()!=at::kFloat || scores.dim()!=2 ||
      scores.stride(1)!=1 || scores.stride(0)%4 || topk<=0 ||
      lengths.device()!=scores.device() || lengths.scalar_type()!=at::kInt ||
      lengths.dim()!=1 || lengths.numel()!=scores.size(0) || !lengths.is_contiguous() ||
      metadata.device()!=scores.device() || metadata.scalar_type()!=at::kInt ||
      metadata.sizes()!=at::IntArrayRef({scores.size(0)+1,2}) || !metadata.is_contiguous())
    throw std::invalid_argument("invalid raw Top-K v2 input");
  if (!topk_v2_library_) load_topk_v2();
  auto out=at::empty({scores.size(0),topk},lengths.options());
  tvm_bridge::DlView sv(scores),lv(lengths),mv(metadata),ov(out);
  tvm_bridge::StreamScope stream(scores.device());
  tvm::ffi::Function::InvokeExternC(nullptr,
      reinterpret_cast<TVMFFISafeCallType>(topk_v2_library_->symbol("__tvm_ffi_topk_transform_paged")),
      sv.view(),lv.view(),nullptr,ov.view(),std::uint32_t{1},mv.view(),nullptr);
  return out;
}

void DeepseekAotOps::topk_ragged_v2(
    const at::Tensor& scores, const at::Tensor& lengths,
    const at::Tensor& offsets, at::Tensor out) {
  if (!scores.is_cuda() || scores.get_device()!=device_index_ ||
      scores.scalar_type()!=at::kFloat || scores.dim()!=2 ||
      scores.stride(1)!=1 || scores.stride(0)%4 ||
      lengths.device()!=scores.device() || lengths.scalar_type()!=at::kInt ||
      lengths.dim()!=1 || lengths.numel()!=scores.size(0) || !lengths.is_contiguous() ||
      offsets.device()!=scores.device() || offsets.scalar_type()!=at::kInt ||
      offsets.dim()!=1 || offsets.numel()!=scores.size(0) || !offsets.is_contiguous() ||
      out.device()!=scores.device() || out.scalar_type()!=at::kInt || out.dim()!=2 ||
      out.size(0)!=scores.size(0) || out.stride(1)!=1)
    throw std::invalid_argument("invalid ragged Top-K v2 input");
  if (!topk_v2_library_) load_topk_v2();
  tvm_bridge::DlView sv(scores),lv(lengths),fv(offsets),ov(out);
  tvm_bridge::StreamScope stream(scores.device());
  tvm::ffi::Function::InvokeExternC(nullptr,
      reinterpret_cast<TVMFFISafeCallType>(topk_v2_library_->symbol("__tvm_ffi_topk_transform_ragged")),
      sv.view(),lv.view(),nullptr,fv.view(),ov.view());
}

at::Tensor DeepseekAotOps::topk_transform_c4_v2(
    const at::Tensor& scores, const at::Tensor& seq_lens,
    const at::Tensor& page_table, const at::Tensor& metadata,
    std::int64_t page_size) {
  constexpr std::int64_t kTopK = 512;
  if (!scores.is_cuda() || scores.get_device() != device_index_ ||
      scores.scalar_type() != at::kFloat || scores.dim() != 2 ||
      scores.stride(1) != 1 || scores.stride(0) % 4 != 0 ||
      !seq_lens.is_cuda() || seq_lens.get_device() != device_index_ ||
      seq_lens.scalar_type() != at::kInt || seq_lens.dim() != 1 ||
      !seq_lens.is_contiguous() || seq_lens.size(0) != scores.size(0) ||
      !page_table.is_cuda() || page_table.get_device() != device_index_ ||
      page_table.scalar_type() != at::kInt || page_table.dim() != 2 ||
      page_table.size(0) != scores.size(0) || page_table.stride(1) != 1 ||
      !metadata.is_cuda() || metadata.get_device() != device_index_ ||
      metadata.scalar_type() != at::kInt || metadata.dim() != 2 ||
      metadata.size(0) != seq_lens.size(0) + 1 || metadata.size(1) != 2 ||
      !metadata.is_contiguous() || page_size <= 0 ||
      (page_size & (page_size - 1)) != 0) {
    throw std::invalid_argument(
        "invalid DSV4 C4 Top-K v2 input");
  }
  if (!topk_v2_library_) load_topk_v2();
  at::Tensor page_indices = at::empty(
      {scores.size(0), kTopK}, seq_lens.options());
  tvm_bridge::DlView scores_view(scores);
  tvm_bridge::DlView lengths_view(seq_lens);
  tvm_bridge::DlView page_table_view(page_table);
  tvm_bridge::DlView output_view(page_indices);
  tvm_bridge::DlView metadata_view(metadata);
  tvm_bridge::StreamScope stream(scores.device());
  tvm::ffi::Function::InvokeExternC(
      nullptr,
      reinterpret_cast<TVMFFISafeCallType>(
          topk_v2_library_->symbol("__tvm_ffi_topk_transform_paged")),
      scores_view.view(), lengths_view.view(), page_table_view.view(),
      output_view.view(),
      static_cast<std::uint32_t>(page_size), metadata_view.view(),
      // raw_indices (an optional output): absent, so only page indices are
      // written.
      nullptr);
  return page_indices;
}

std::pair<at::Tensor, at::Tensor> DeepseekAotOps::topk_transform_c4_v2_dual(
    const at::Tensor& scores, const at::Tensor& seq_lens,
    const at::Tensor& page_table, const at::Tensor& metadata,
    std::int64_t page_size) {
  constexpr std::int64_t kTopK = 512;
  if (!scores.is_cuda() || scores.get_device() != device_index_ ||
      scores.scalar_type() != at::kFloat || scores.dim() != 2 ||
      scores.stride(1) != 1 || scores.stride(0) % 4 != 0 ||
      !seq_lens.is_cuda() || seq_lens.get_device() != device_index_ ||
      seq_lens.scalar_type() != at::kInt || seq_lens.dim() != 1 ||
      !seq_lens.is_contiguous() || seq_lens.size(0) != scores.size(0) ||
      !page_table.is_cuda() || page_table.get_device() != device_index_ ||
      page_table.scalar_type() != at::kInt || page_table.dim() != 2 ||
      page_table.size(0) != scores.size(0) || page_table.stride(1) != 1 ||
      !metadata.is_cuda() || metadata.get_device() != device_index_ ||
      metadata.scalar_type() != at::kInt || metadata.dim() != 2 ||
      metadata.size(0) != seq_lens.size(0) + 1 || metadata.size(1) != 2 ||
      !metadata.is_contiguous() || page_size <= 0 ||
      (page_size & (page_size - 1)) != 0) {
    throw std::invalid_argument(
        "invalid DSV4 C4 Top-K v2 dual-output input");
  }
  if (!topk_v2_library_) load_topk_v2();
  at::Tensor page_indices = at::empty(
      {scores.size(0), kTopK}, seq_lens.options());
  at::Tensor raw_indices = at::empty_like(page_indices);
  tvm_bridge::DlView scores_view(scores);
  tvm_bridge::DlView lengths_view(seq_lens);
  tvm_bridge::DlView page_table_view(page_table);
  tvm_bridge::DlView output_view(page_indices);
  tvm_bridge::DlView metadata_view(metadata);
  tvm_bridge::DlView raw_view(raw_indices);
  tvm_bridge::StreamScope stream(scores.device());
  tvm::ffi::Function::InvokeExternC(
      nullptr,
      reinterpret_cast<TVMFFISafeCallType>(
          topk_v2_library_->symbol("__tvm_ffi_topk_transform_paged")),
      scores_view.view(), lengths_view.view(), page_table_view.view(),
      output_view.view(),
      static_cast<std::uint32_t>(page_size), metadata_view.view(),
      raw_view.view());
  return {std::move(page_indices), std::move(raw_indices)};
}

at::Tensor DeepseekAotOps::paged_mqa_metadata(
    const at::Tensor& context_lengths) {
  if (!context_lengths.is_cuda() ||
      context_lengths.get_device() != device_index_ ||
      context_lengths.scalar_type() != at::kInt ||
      context_lengths.dim() != 2 || context_lengths.size(1) != 1 ||
      !context_lengths.is_contiguous() || context_lengths.size(0) <= 0) {
    throw std::invalid_argument("invalid paged-MQA metadata input");
  }
  if (!paged_mqa_metadata_library_) {
    paged_mqa_metadata_library_ = package_->load_tvm_ffi(unique_artifact(
        "sgl_kernel_jit_dpsk_v4_metadata", "tvm_ffi_safe_call"));
  }
  // The kernel reads the SM count from the schedule's rows.
  at::Tensor metadata = at::empty({num_sms_ + 1, 2}, context_lengths.options());
  // get_paged_mqa_logits_metadata: the multi-block path (batch > kSmallMax=2048
  // rows, e.g. a paged extend) needs bs + ceil(bs / kMBTileSize=4096) int32
  // scratch entries; smaller batches take the single-block kernels with an
  // empty workspace.
  constexpr std::int64_t kSmallMax = 2048;
  constexpr std::int64_t kMBTileSize = 4096;
  const std::int64_t rows = context_lengths.size(0);
  at::Tensor workspace = rows > kSmallMax
      ? at::empty({rows + (rows + kMBTileSize - 1) / kMBTileSize},
                  context_lengths.options())
      : at::empty({0}, context_lengths.options());
  // Flatten the DeepGEMM (N, 1) context-length ABI before invoking the CUDA
  // metadata kernel.
  at::Tensor flat_lengths = context_lengths.view({-1});
  tvm_bridge::DlView lengths_view(flat_lengths);
  tvm_bridge::DlView metadata_view(metadata);
  tvm_bridge::DlView workspace_view(workspace);
  tvm_bridge::StreamScope stream(context_lengths.device());
  tvm::ffi::Function::InvokeExternC(
      nullptr,
      reinterpret_cast<TVMFFISafeCallType>(
          paged_mqa_metadata_library_->symbol("__tvm_ffi_run")),
      lengths_view.view(), metadata_view.view(), workspace_view.view());
  return metadata;
}

void DeepseekAotOps::build_block_seq_lens(
    const at::Tensor& prefix_lens, std::int64_t block_size,
    at::Tensor output) {
  if (!prefix_lens.is_cuda() || prefix_lens.get_device() != device_index_ ||
      prefix_lens.scalar_type() != at::kLong || prefix_lens.dim() != 1 ||
      !prefix_lens.is_contiguous() || !output.is_cuda() ||
      output.get_device() != device_index_ ||
      output.scalar_type() != at::kInt || output.dim() != 1 ||
      !output.is_contiguous() || block_size <= 0 ||
      output.numel() != prefix_lens.numel() * block_size ||
      output.numel() > std::numeric_limits<std::int32_t>::max()) {
    throw std::invalid_argument("invalid block sequence lengths");
  }
  // build_block_seq_lens_causal_triton: BLOCK 256.
  TritonLaunchArgs args;
  args.pointer(prefix_lens).pointer(output).integer(block_size).integer(output.numel())
      .constexpr_int(256);
  launch_triton("_block_seq_lens_casual_kernel", args,
                {static_cast<std::uint32_t>((output.numel() + 255) / 256), 1, 1});
}

void DeepseekAotOps::build_page_table_positions(
    const at::Tensor& req_to_token, const at::Tensor& request_slots,
    at::Tensor seq_lens, at::Tensor positions, at::Tensor page_table,
    at::Tensor swa_topk_lengths, std::int64_t page_size,
    std::int64_t swa_window) {
  const auto valid_i32 = [&](const at::Tensor& value) {
    return value.is_cuda() && value.get_device() == device_index_ &&
           value.scalar_type() == at::kInt && value.is_contiguous();
  };
  if (!valid_i32(req_to_token) || req_to_token.dim() != 2 ||
      !request_slots.is_cuda() || request_slots.get_device() != device_index_ ||
      request_slots.scalar_type() != at::kLong || request_slots.dim() != 1 ||
      !request_slots.is_contiguous() || !valid_i32(seq_lens) ||
      seq_lens.dim() != 1 || !valid_i32(positions) || positions.dim() != 1 ||
      !valid_i32(page_table) || page_table.dim() != 2 ||
      !valid_i32(swa_topk_lengths) || swa_topk_lengths.dim() != 1 ||
      request_slots.numel() != seq_lens.numel() ||
      positions.numel() != seq_lens.numel() ||
      swa_topk_lengths.numel() != seq_lens.numel() ||
      page_table.size(0) != seq_lens.numel() || page_size <= 0 ||
      swa_window <= 0 || req_to_token.stride(0) <= 0 ||
      req_to_token.stride(0) > std::numeric_limits<std::int32_t>::max() ||
      page_table.size(1) > std::numeric_limits<std::int32_t>::max()) {
    throw std::invalid_argument("invalid page-table metadata");
  }
  // build_page_table_positions (dsv4_attn_metadata_kernels): BLOCK_P 256;
  // the sequence lengths are updated in place.
  TritonLaunchArgs args;
  args.pointer(req_to_token).pointer(request_slots).pointer(seq_lens).pointer(seq_lens)
      .pointer(positions).pointer(page_table).pointer(swa_topk_lengths)
      .integer(req_to_token.stride(0)).integer(page_table.size(1)).integer(page_size)
      .integer(swa_window).constexpr_int(256);
  launch_triton("_page_table_positions_kernel", args,
                {static_cast<std::uint32_t>(seq_lens.numel()), 1, 1});
}

void DeepseekAotOps::build_causal_swa_page_indices(
    const at::Tensor& req_to_token, const at::Tensor& full_to_swa,
    const at::Tensor& request_slots, const at::Tensor& seq_lens,
    at::Tensor output, std::int64_t swa_window) {
  if (!req_to_token.is_cuda() || req_to_token.get_device() != device_index_ ||
      req_to_token.scalar_type() != at::kInt || req_to_token.dim() != 2 ||
      !req_to_token.is_contiguous() || !full_to_swa.is_cuda() ||
      full_to_swa.get_device() != device_index_ ||
      full_to_swa.scalar_type() != at::kLong || full_to_swa.dim() != 1 ||
      !full_to_swa.is_contiguous() || !request_slots.is_cuda() ||
      request_slots.get_device() != device_index_ ||
      request_slots.scalar_type() != at::kLong || request_slots.dim() != 1 ||
      !request_slots.is_contiguous() || !seq_lens.is_cuda() ||
      seq_lens.get_device() != device_index_ ||
      seq_lens.scalar_type() != at::kInt || seq_lens.dim() != 1 ||
      !seq_lens.is_contiguous() || !output.is_cuda() ||
      output.get_device() != device_index_ || output.scalar_type() != at::kInt ||
      !output.is_contiguous() || output.dim() < 2 ||
      output.size(0) != seq_lens.numel() ||
      request_slots.numel() != seq_lens.numel() || swa_window <= 0) {
    throw std::invalid_argument("invalid causal SWA metadata");
  }
  const std::int64_t width = output.numel() / output.size(0);
  if (width < swa_window || req_to_token.stride(0) <= 0 ||
      width > std::numeric_limits<std::int32_t>::max() ||
      req_to_token.stride(0) > std::numeric_limits<std::int32_t>::max()) {
    throw std::invalid_argument("invalid causal SWA width");
  }
  // build_causal_swa_page_indices: BLOCK_K 256. No swa_replay_start (decoder
  // SWA bounded replay): seq_lens stands in for its unused pointer, with
  // HAS_SWA_REPLAY_START off.
  TritonLaunchArgs args;
  args.pointer(req_to_token).pointer(full_to_swa).pointer(request_slots).pointer(seq_lens)
      .pointer(seq_lens)  // swa_replay_start_ptr (unused)
      .pointer(output).integer(req_to_token.stride(0)).integer(swa_window).integer(width)
      .constexpr_bool(false)  // HAS_SWA_REPLAY_START
      .constexpr_int(256);
  launch_triton("_causal_swa_page_indices_kernel", args,
                {static_cast<std::uint32_t>(seq_lens.numel()), 1, 1});
}

void DeepseekAotOps::build_dspark_swa_page_indices(
    const at::Tensor& req_to_token, const at::Tensor& full_to_swa,
    const at::Tensor& request_slots, const at::Tensor& seq_lens_causal,
    const at::Tensor& out_loc, const at::Tensor& valid_from,
    std::int64_t block_size, std::int64_t swa_window, at::Tensor output,
    at::Tensor lengths) {
  const auto on_device = [&](const at::Tensor& value, at::ScalarType type,
                             std::int64_t dims) {
    return value.is_cuda() && value.get_device() == device_index_ &&
           value.scalar_type() == type && value.is_contiguous() &&
           value.dim() == dims;
  };
  const std::int64_t rows = seq_lens_causal.numel();
  if (!on_device(req_to_token, at::kInt, 2) ||
      !on_device(full_to_swa, at::kLong, 1) ||
      !on_device(request_slots, at::kLong, 1) ||
      !on_device(seq_lens_causal, at::kInt, 1) ||
      !on_device(out_loc, at::kLong, 1) || !on_device(valid_from, at::kLong, 1) ||
      !on_device(output, at::kInt, 2) || !on_device(lengths, at::kInt, 1) ||
      block_size <= 0 || swa_window <= 0 || rows % block_size != 0 ||
      request_slots.numel() != rows || out_loc.numel() < rows ||
      output.size(0) != rows || lengths.numel() != rows ||
      output.size(1) < swa_window + block_size ||
      output.size(1) > std::numeric_limits<std::int32_t>::max() ||
      req_to_token.stride(0) > std::numeric_limits<std::int32_t>::max()) {
    throw std::invalid_argument("invalid DSpark SWA metadata");
  }
  const std::int64_t requests = rows / block_size;
  const auto i32 = seq_lens_causal.options();
  const auto i64 = request_slots.options();
  at::Tensor context_lens = at::empty({requests}, i32);
  at::Tensor request_out = at::empty({requests}, i64);
  at::Tensor offsets = at::empty({requests, swa_window}, i64);
  at::Tensor invalid = at::empty({requests, swa_window}, i64.dtype(at::kBool));
  // compute_dspark_window_gather_triton: W_BLOCK next_power_of_2(window),
  // HAS_VALID_FROM (the draft pool keeps swa_valid_from).
  TritonLaunchArgs gather;
  gather.pointer(seq_lens_causal).pointer(request_slots).pointer(context_lens)
      .pointer(request_out).pointer(offsets).pointer(invalid).pointer(valid_from)
      .integer(block_size).integer(swa_window)
      .constexpr_int(next_power_of_two(swa_window)).constexpr_bool(true);
  launch_triton("_window_gather_kernel", gather,
                {static_cast<std::uint32_t>(requests), 1, 1});
  // build_dspark_swa_page_indices_triton: TW_BLOCK
  // next_power_of_2(target_width), one program per draft row.
  const std::int64_t width = output.size(1);
  TritonLaunchArgs indices;
  indices.pointer(req_to_token).pointer(full_to_swa).pointer(request_out)
      .pointer(offsets).pointer(out_loc).pointer(context_lens).pointer(output)
      .pointer(lengths).integer(req_to_token.stride(0)).integer(swa_window)
      .integer(block_size).integer(width)
      .constexpr_int(next_power_of_two(width));
  launch_triton("_swa_page_indices_kernel", indices,
                {static_cast<std::uint32_t>(rows), 1, 1});
}

void DeepseekAotOps::init_compressed_attn_metadata(
    const at::Tensor& seq_lens, const at::Tensor& positions,
    const at::Tensor& raw_out_loc, const at::Tensor& page_table,
    at::Tensor c4_out_loc, at::Tensor c4_positions,
    at::Tensor c4_seq_lens_raw, at::Tensor c4_seq_lens_clamp1,
    at::Tensor c128_out_loc, at::Tensor c128_positions,
    at::Tensor c128_seq_lens_raw, at::Tensor c128_seq_lens_clamp1,
    at::Tensor c128_page_indices, std::int64_t page_size) {
  const auto valid_i32 = [&](const at::Tensor& value) {
    return value.is_cuda() && value.get_device() == device_index_ &&
           value.scalar_type() == at::kInt && value.is_contiguous();
  };
  const auto valid_i64 = [&](const at::Tensor& value) {
    return value.is_cuda() && value.get_device() == device_index_ &&
           value.scalar_type() == at::kLong && value.is_contiguous();
  };
  const std::int64_t batch = seq_lens.numel();
  if (!valid_i32(seq_lens) || seq_lens.dim() != 1 ||
      !valid_i32(positions) || positions.dim() != 1 ||
      positions.numel() != batch || !valid_i64(raw_out_loc) ||
      raw_out_loc.dim() != 1 || raw_out_loc.numel() > batch ||
      !valid_i32(page_table) || page_table.dim() != 2 ||
      page_table.size(0) != batch || !valid_i64(c4_out_loc) ||
      c4_out_loc.numel() != raw_out_loc.numel() ||
      !valid_i32(c4_positions) || c4_positions.numel() != batch ||
      !valid_i32(c4_seq_lens_raw) || c4_seq_lens_raw.numel() != batch ||
      !valid_i32(c4_seq_lens_clamp1) || c4_seq_lens_clamp1.numel() != batch ||
      !valid_i64(c128_out_loc) ||
      c128_out_loc.numel() != raw_out_loc.numel() ||
      !valid_i32(c128_positions) || c128_positions.numel() != batch ||
      !valid_i32(c128_seq_lens_raw) || c128_seq_lens_raw.numel() != batch ||
      !valid_i32(c128_seq_lens_clamp1) ||
      c128_seq_lens_clamp1.numel() != batch ||
      !valid_i32(c128_page_indices) || c128_page_indices.dim() < 2 ||
      c128_page_indices.size(0) != batch || page_size < 128 || page_size % 128 != 0) {
    throw std::invalid_argument("invalid compressed metadata");
  }
  // init_compressed_attn_metadata with page indices: c128_page_size =
  // page_size / 128, c128_cur_max_seq_len the page-index row width
  // (c128_page_size * max_pages),
  // BLOCK_SIZE next_power_of_2(max(c128_page_size, 64)); bs,
  // num_write_tokens and c128_cur_max_seq_len are do_not_specialize.
  const std::int64_t c128_page_size = page_size / 128;
  TritonLaunchArgs args;
  args.pointer(seq_lens).pointer(positions).pointer(raw_out_loc).pointer(page_table)
      .pointer(c4_out_loc).pointer(c4_positions).pointer(c4_seq_lens_raw)
      .pointer(c4_seq_lens_clamp1).pointer(c128_out_loc).pointer(c128_positions)
      .pointer(c128_seq_lens_raw).pointer(c128_seq_lens_clamp1).pointer(c128_page_indices)
      .integer(batch, /*specialize=*/false).integer(raw_out_loc.numel(), /*specialize=*/false)
      .integer(page_table.size(1)).integer(c128_page_indices.numel() / batch, false)
      .constexpr_int(c128_page_size)
      .constexpr_int(next_power_of_two(std::max<std::int64_t>(c128_page_size, 64)))
      .constexpr_bool(true);
  launch_triton("_init_compressed_attn_metadata_kernel", args,
                {static_cast<std::uint32_t>(batch), 1, 1});
}

std::pair<at::Tensor, at::Tensor>
DeepseekAotOps::combine_topk_swa_indices(
    const at::Tensor& topk_indices,
    const at::Tensor& query_start_loc,
    const at::Tensor& query_pos,
    const at::Tensor& seq_lens,
    const at::Tensor& gather_lens,
    const at::Tensor& compressed_base,
    const at::Tensor& swa_base,
    std::int64_t compress_ratio, std::int64_t window_size,
    std::optional<std::int64_t> topk) {
  const std::int64_t kWindow = window_size;
  const std::int64_t top_k = topk.value_or(topk_indices.dim() == 2
      ? topk_indices.size(1) : 0);
  const auto valid_i32 = [&](const at::Tensor& value) {
    return value.is_cuda() && value.get_device() == device_index_ &&
           value.scalar_type() == at::kInt && value.is_contiguous();
  };
  if (!valid_i32(topk_indices) || !valid_i32(query_start_loc) ||
      !valid_i32(query_pos) ||
      !valid_i32(seq_lens) || !valid_i32(gather_lens) ||
      !valid_i32(compressed_base) || !valid_i32(swa_base) ||
      topk_indices.dim() != 2 || top_k < 0 || top_k > topk_indices.size(1) ||
      kWindow <= 0 || kWindow > std::numeric_limits<std::int32_t>::max() - 127 ||
      top_k > std::numeric_limits<std::int32_t>::max() - kWindow - 127 ||
      compress_ratio <= 0 ||
      query_start_loc.dim() != 1 || query_start_loc.numel() < 2 ||
      query_pos.dim() != 1 || query_pos.numel() != topk_indices.size(0) ||
      seq_lens.dim() != 1 || gather_lens.sizes() != seq_lens.sizes() ||
      compressed_base.sizes() != seq_lens.sizes() ||
      swa_base.sizes() != seq_lens.sizes() ||
      query_start_loc.numel() != seq_lens.numel() + 1 ||
      topk_indices.size(0) <= 0 ||
      topk_indices.size(0) > std::numeric_limits<std::int32_t>::max() ||
      topk_indices.stride(0) > std::numeric_limits<std::int32_t>::max()) {
    throw std::invalid_argument(
        "invalid DSV4 sparse-prefill metadata");
  }
  const std::int64_t num_tokens = topk_indices.size(0);
  // The kernel writes whole -1 padded rows and every length.
  at::Tensor combined_indices = at::empty(
      {num_tokens, combined_topk_width(top_k, kWindow)}, topk_indices.options());
  at::Tensor combined_lens = at::empty({num_tokens}, topk_indices.options());
  TritonLaunchArgs args = combine_topk_swa_args(
      combined_indices, combined_lens, topk_indices, query_start_loc, query_pos, seq_lens,
      gather_lens, compressed_base, swa_base, seq_lens.numel(), top_k, compress_ratio, kWindow);
  launch_triton("_combine_topk_swa_indices_kernel", args,
                {static_cast<std::uint32_t>((num_tokens + kCombineTopkBlockT - 1) /
                                            kCombineTopkBlockT), 1, 1},
                kCombineTopkOptions);
  return {std::move(combined_indices), std::move(combined_lens)};
}

void DeepseekAotOps::prepare_combine_topk_swa_indices(
    std::int64_t compress_ratio, std::int64_t window_size, std::int64_t min_topk,
    std::int64_t max_topk, std::int64_t max_requests) const {
  for (const auto& key : combine_topk_swa_warmup_keys(compress_ratio, window_size, min_topk,
                                                      max_topk, max_requests))
    kernels_->prepare_triton("_combine_topk_swa_indices_kernel", key);
}

at::Tensor DeepseekAotOps::tiny_router_gemm(
    const at::Tensor& input, const at::Tensor& weight) {
  if (!input.is_cuda() || input.get_device()!=device_index_ ||
      input.scalar_type()!=at::kBFloat16 || input.dim()!=2 ||
      !input.is_contiguous() || input.size(0)<=0 || input.size(0)>16 ||
      !weight.is_cuda() || weight.device()!=input.device() ||
      weight.scalar_type()!=at::kBFloat16 || weight.dim()!=2 ||
      weight.size(1)!=input.size(1) || !weight.is_contiguous())
    throw std::invalid_argument("invalid DeepSeek tiny router GEMM input");
  for (const auto& artifact : package_->manifest().artifacts()) {
    const auto& selectors = artifact.selectors;
    const auto family = selectors.find("operation_family");
    if (family == selectors.end() || family->second != "tiny_gemm" ||
        selectors.at("n") != std::to_string(weight.size(0)) ||
        selectors.at("k") != std::to_string(weight.size(1)) ||
        selectors.at("out_dtype") != "Float") continue;
    const auto shape=std::make_pair(weight.size(0),weight.size(1));
    auto& gemm=tiny_gemms_[shape];
    if(!gemm)gemm=std::make_unique<TinyGemm>(*kernels_,shape.first,shape.second,at::kFloat);
    return gemm->forward(input,weight);
  }
  // Tiny-N occupancy heuristic. The package records compiled shapes
  // and splits; another shape never reuses the first loaded module.
  const auto n=weight.size(0), k=weight.size(1), block=k/16;
  if (n>=k || k%16 || block%32 || block<16 || block>1024)
    throw std::invalid_argument("unsupported tiny-N router GEMM dimensions");
  int sms=0;
  if (cudaDeviceGetAttribute(&sms,cudaDevAttrMultiProcessorCount,device_index_)!=cudaSuccess)
    throw std::runtime_error("cannot query tiny-N GEMM occupancy");
  std::int64_t split=0;
  for (std::int64_t d=1;d<=std::min(n,block/16);++d) if (n%d==0) {
    split=d;
    if(n/d<=sms) break;
  }
  const KernelArtifactRecord* selected=nullptr;
  for (const auto& record:package_->manifest().artifacts()) {
    const auto matches=[&](const char* key,const std::string& value) {
      auto it=record.selectors.find(key);
      return it!=record.selectors.end() && it->second==value;
    };
    if(matches("operation_family","tiny_router_gemm") &&
       matches("n",std::to_string(n)) && matches("k",std::to_string(k)) &&
       matches("max_m","16") && matches("n_split",std::to_string(split))) {
      if(selected) throw std::runtime_error("ambiguous tiny router GEMM package specialization");
      selected=&record;
    }
  }
  if(!selected) throw std::runtime_error("missing AOT tiny router GEMM specialization N="+
      std::to_string(n)+" K="+std::to_string(k)+" split="+std::to_string(split));
  auto& library=tiny_router_gemm_libraries_[selected->artifact_id];
  if(!library) library=package_->load_tvm_ffi(*selected);
  at::Tensor output=at::empty({input.size(0),n},input.options().dtype(at::kFloat));
  tvm_bridge::DlView input_view(input);
  tvm_bridge::DlView weight_view(weight);
  tvm_bridge::DlView output_view(output);
  tvm_bridge::StreamScope stream(input.device());
  tvm::ffi::Function::InvokeExternC(
      nullptr,
      reinterpret_cast<TVMFFISafeCallType>(
          library->symbol("__tvm_ffi_run")),
      input_view.view(), weight_view.view(), output_view.view());
  return output;
}

at::Tensor DeepseekAotOps::linear_bf16_fp32(
    const at::Tensor& input, const at::Tensor& weight) {
  if (!input.is_cuda() || input.get_device() != device_index_ ||
      input.scalar_type() != at::kBFloat16 || input.dim() != 2 ||
      !input.is_contiguous() || input.size(0) <= 0 ||
      !weight.is_cuda() || weight.get_device() != device_index_ ||
      weight.scalar_type() != at::kBFloat16 || weight.dim() != 2 ||
      !weight.is_contiguous() || input.size(1) != weight.size(1)) {
    throw std::invalid_argument("invalid DSV4 BF16-to-FP32 linear input");
  }
  const std::int64_t m = input.size(0);
  const std::int64_t n = weight.size(0);
  const std::int64_t k = input.size(1);
  if (m > std::numeric_limits<int>::max() ||
      n > std::numeric_limits<int>::max() ||
      k > std::numeric_limits<int>::max()) {
    throw std::invalid_argument("DSV4 BF16-to-FP32 linear shape is too large");
  }
  at::Tensor output = at::empty(
      {m, n}, input.options().dtype(at::kFloat));
  constexpr float alpha = 1.0f;
  constexpr float beta = 0.0f;
  cublasHandle_t handle = at::cuda::getCurrentCUDABlasHandle();
  const cublasStatus_t status = cublas_gemm_ex()(
      handle, CUBLAS_OP_T, CUBLAS_OP_N,
      static_cast<int>(n), static_cast<int>(m), static_cast<int>(k),
      &alpha, weight.data_ptr(), CUDA_R_16BF, static_cast<int>(k),
      input.data_ptr(), CUDA_R_16BF, static_cast<int>(k),
      &beta, output.data_ptr(), CUDA_R_32F, static_cast<int>(n),
      CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
  if (status != CUBLAS_STATUS_SUCCESS) {
    throw std::runtime_error(
        "cuBLAS DSV4 BF16-to-FP32 linear launch failed: " +
        std::to_string(static_cast<int>(status)));
  }
  return output;
}

DeepseekMhcPreAotOutput DeepseekAotOps::hc_split_sinkhorn(
    const at::Tensor& mixes, const at::Tensor& scale, const at::Tensor& base,
    const DeepseekHyperconnectionParams& params) {
  const auto hc = params.hc_mult, mix = (2 + hc) * hc;
  if (hc <= 0 || mixes.dim() != 2 || mixes.size(1) != mix ||
      scale.numel() != 3 || base.numel() != mix)
    throw std::invalid_argument("invalid hc_split_sinkhorn dimensions");
  for (const auto& t : {mixes, scale, base})
    if (!t.is_cuda() || t.get_device() != device_index_ ||
        t.scalar_type() != at::kFloat || !t.is_contiguous())
      throw std::invalid_argument("hc_split_sinkhorn requires contiguous CUDA FP32 tensors");
  auto pre = at::empty({mixes.size(0), hc}, mixes.options());
  auto post = at::empty_like(pre);
  auto comb = at::empty({mixes.size(0), hc, hc}, mixes.options());
  if (mixes.size(0)) {
    const auto entry = "{\"module\":\"qvac_grid_triton_kernels.kernels.ops.layernorm.mhc\","
        "\"function\":\"hc_split_sinkhorn_kernel\",\"tensor_args\":0,\"args\":[" +
        std::to_string(hc) + "," + std::to_string(params.sinkhorn_iters) + "," +
        python_float_repr(params.hc_eps) + "],\"kwargs\":{}}";
    auto& library = hc_split_libraries_[entry];
    if (!library) library = load_tilelang(entry, "hc_split_sinkhorn_kernel_");
    tvm_bridge::DlView m(mixes), s(scale), b(base), p(pre), q(post), c(comb);
    tvm_bridge::StreamScope stream(mixes.device());
    library->function(m.view(), s.view(), b.view(), p.view(), q.view(), c.view());
  }
  return {.layer_input=std::move(pre), .post=std::move(post), .combine=std::move(comb)};
}

at::Tensor DeepseekAotOps::vocab_parallel_embedding(
    const at::Tensor& input_ids, const at::Tensor& weight,
    std::int64_t org_vocab_start, std::int64_t org_vocab_end,
    std::int64_t num_org_vocab_padding, std::int64_t added_vocab_start,
    std::int64_t added_vocab_end) {
  if (!input_ids.is_cuda() || input_ids.get_device() != device_index_ ||
      (input_ids.scalar_type() != at::kLong && input_ids.scalar_type() != at::kInt) ||
      !input_ids.is_contiguous() || !weight.is_cuda() ||
      weight.device() != input_ids.device() || weight.dim() != 2 ||
      weight.stride(1) != 1 ||
      (weight.scalar_type() != at::kBFloat16 && weight.scalar_type() != at::kHalf &&
       weight.scalar_type() != at::kFloat)) {
    throw std::invalid_argument("invalid vocabulary-parallel embedding input");
  }
  const std::int64_t hidden = weight.size(1);
  std::vector<std::int64_t> shape(input_ids.sizes().begin(), input_ids.sizes().end());
  shape.push_back(hidden);
  at::Tensor output = at::empty(shape, weight.options());
  const std::int64_t tokens = input_ids.numel();
  if (tokens == 0) return output;
  if (tokens > std::numeric_limits<std::uint32_t>::max())
    throw std::invalid_argument("vocabulary-parallel embedding token count is too large");
  // block_h = min(1024, next_power_of_2(hidden)), grid (tokens,
  // cdiv(hidden, block_h)), num_warps 8; the shard window is constexpr.
  const std::int64_t block_h = std::min<std::int64_t>(1024, next_power_of_two(hidden));
  TritonLaunchArgs args;
  args.pointer(input_ids).pointer(weight).pointer(output)
      .constexpr_int(hidden).constexpr_int(weight.stride(0))
      .constexpr_int(org_vocab_start).constexpr_int(org_vocab_end)
      .constexpr_int(num_org_vocab_padding).constexpr_int(added_vocab_start)
      .constexpr_int(added_vocab_end).constexpr_int(block_h);
  launch_triton("_vocab_parallel_embedding_kernel", args,
                {static_cast<std::uint32_t>(tokens),
                 static_cast<std::uint32_t>((hidden + block_h - 1) / block_h), 1},
                "{'num_warps': 8, 'debug': False, 'instrumentation_mode': ''}");
  return output;
}

at::Tensor DeepseekAotOps::cast_to_float32_logits(const at::Tensor& logits) {
  if (!logits.is_cuda() || logits.get_device() != device_index_ ||
      (logits.scalar_type() != at::kBFloat16 && logits.scalar_type() != at::kHalf) ||
      !logits.is_contiguous()) {
    throw std::invalid_argument("invalid logits for the fp32 cast");
  }
  at::Tensor output = at::empty(logits.sizes(), logits.options().dtype(at::kFloat));
  const std::int64_t count = logits.numel();
  if (count == 0) return output;
  if ((count + 1023) / 1024 > std::numeric_limits<std::uint32_t>::max())
    throw std::invalid_argument("logits are too large for the fp32 cast");
  // Logit softcap on contiguous tensors: one row of numel columns,
  // BLOCK_SIZE 1024, Triton's default launch options.
  TritonLaunchArgs args;
  args.pointer(logits).none().integer(count).integer(count).constexpr_int(1024)
      .pointer(output).integer(count).constexpr_bool(true).constexpr_bool(false);
  launch_triton("softcap_inplace_logits_kernel", args,
                {static_cast<std::uint32_t>((count + 1023) / 1024), 1, 1},
                "{'debug': False, 'instrumentation_mode': ''}");
  return output;
}

void DeepseekAotOps::mhc_stream_mean(const at::Tensor& x, const at::Tensor& out) {
  if (x.dim() != 3 || out.dim() != 2 || out.size(0) != x.size(0) ||
      out.size(1) != x.size(2) || out.device() != x.device())
    throw std::invalid_argument("invalid mHC stream mean input");
  const std::int64_t tokens = x.size(0);
  const std::int64_t hc = x.size(1);
  const std::int64_t hidden = x.size(2);
  // Bitwise equality with torch's CUDA mean holds for 4 streams over whole
  // 1024-element blocks; other shapes take torch's mean.
  if (!x.is_cuda() || hc != 4 || hidden % 1024 != 0 || x.stride(2) != 1 ||
      out.scalar_type() != x.scalar_type() || out.stride(1) != 1) {
    out.copy_(x.mean(1));
    return;
  }
  if (x.get_device() != device_index_)
    throw std::invalid_argument("mHC stream mean input is on another device");
  if (tokens == 0) return;
  if (tokens > std::numeric_limits<std::uint32_t>::max())
    throw std::invalid_argument("mHC stream mean token count is too large");
  constexpr std::int64_t kBlockH = 1024;
  TritonLaunchArgs args;
  args.pointer(x).pointer(out).integer(hidden).integer(x.stride(0)).integer(x.stride(1))
      .integer(out.stride(0)).constexpr_int(hc).constexpr_int(kBlockH);
  launch_triton("_mhc_stream_mean_kernel", args,
                {static_cast<std::uint32_t>(tokens),
                 static_cast<std::uint32_t>((hidden + kBlockH - 1) / kBlockH), 1});
}

at::Tensor DeepseekAotOps::hc_broadcast(const at::Tensor& x, std::int64_t hc_mult) {
  if (!x.is_cuda() || x.stride(-1) != 1)
    return x.unsqueeze(1).repeat({1, hc_mult, 1});
  if (x.get_device() != device_index_ || x.dim() != 2 || hc_mult <= 0)
    throw std::invalid_argument("invalid mHC broadcast input");
  const std::int64_t tokens = x.size(0);
  const std::int64_t hidden = x.size(1);
  at::Tensor output = at::empty({tokens, hc_mult, hidden}, x.options());
  if (tokens == 0) return output;
  if (tokens > std::numeric_limits<std::uint32_t>::max())
    throw std::invalid_argument("mHC broadcast token count is too large");
  // block_h 1024, grid (tokens, cdiv(hidden, 1024)), num_warps 4.
  constexpr std::int64_t kBlockH = 1024;
  TritonLaunchArgs args;
  args.pointer(x).pointer(output).integer(hidden).integer(x.stride(0))
      .constexpr_int(hc_mult).constexpr_int(kBlockH);
  launch_triton("_hc_broadcast_kernel", args,
                {static_cast<std::uint32_t>(tokens),
                 static_cast<std::uint32_t>((hidden + kBlockH - 1) / kBlockH), 1},
                "{'num_warps': 4, 'debug': False, 'instrumentation_mode': ''}");
  return output;
}

at::Tensor DeepseekAotOps::hc_head(
    const at::Tensor& residual,
    const at::Tensor& hc_fn,
    const at::Tensor& hc_scale,
    const at::Tensor& hc_base,
    double norm_eps,
    double hc_eps) {
  if (!residual.is_cuda() || residual.get_device() != device_index_ ||
      residual.scalar_type() != at::kBFloat16 || residual.dim() != 3 ||
      !residual.is_contiguous() || residual.size(1) <= 0 ||
      residual.size(2) <= 0 || !std::isfinite(norm_eps) || norm_eps <= 0.0 ||
      !std::isfinite(hc_eps) || hc_eps <= 0.0) {
    throw std::invalid_argument("invalid fused MHC head ABI");
  }
  const std::int64_t kHc = residual.size(1);
  const std::int64_t kHidden = residual.size(2);
  if (!hc_fn.is_cuda() || hc_fn.device() != residual.device() ||
      hc_fn.scalar_type() != at::kFloat || !hc_fn.is_contiguous() ||
      hc_fn.sizes() != at::IntArrayRef({kHc, kHc * kHidden}) ||
      !hc_scale.is_cuda() || hc_scale.device() != residual.device() ||
      hc_scale.scalar_type() != at::kFloat || hc_scale.numel() != 1 ||
      !hc_base.is_cuda() || hc_base.device() != residual.device() ||
      hc_base.scalar_type() != at::kFloat || !hc_base.is_contiguous() ||
      hc_base.sizes() != at::IntArrayRef({kHc})) {
    throw std::invalid_argument("invalid fused MHC head ABI");
  }
  at::Tensor output = at::empty(
      {residual.size(0), kHidden}, residual.options());
  if (residual.size(0) == 0) return output;
  if (residual.size(0) > std::numeric_limits<std::uint32_t>::max()) {
    throw std::invalid_argument("fused MHC head token count is too large");
  }
  // mhc_head.hc_head: BLOCK_K 512, BLOCK_D 512, HC_MULT next_power_of_2,
  // K_TOTAL hc_mult * hidden, num_warps 4; norm_eps and hc_eps are the
  // checkpoint's rms_norm_eps and hc_eps.
  TritonLaunchArgs args;
  args.pointer(residual).pointer(hc_fn).pointer(hc_scale).pointer(hc_base).pointer(output)
      .constexpr_int(kHidden).constexpr_int(next_power_of_two(kHc))
      .constexpr_int(kHc * kHidden).constexpr_int(512).constexpr_int(512)
      .constexpr_float(norm_eps).constexpr_float(hc_eps);
  require_triton_call_abi(*kernels_, "_hc_head_kernel", "eps_outside_sqrt_v1");
  args.constexpr_bool(false);  // V4 and V4.1 keep epsilon inside sqrt.
  launch_triton("_hc_head_kernel", args, {static_cast<std::uint32_t>(residual.size(0)), 1, 1},
                "{'num_warps': 4, 'debug': False, 'instrumentation_mode': ''}");
  return output;
}

std::pair<at::Tensor, at::Tensor> DeepseekAotOps::hash_topk(
    const at::Tensor& router_logits, const at::Tensor& input_ids,
    const at::Tensor& token_to_expert, double routed_scaling_factor) {
  if (!router_logits.is_cuda() || router_logits.get_device() != device_index_ ||
      router_logits.scalar_type() != at::kFloat || router_logits.dim() != 2 ||
      router_logits.size(1) != 256 || !router_logits.is_contiguous() ||
      !input_ids.is_cuda() || input_ids.get_device() != device_index_ ||
      input_ids.scalar_type() != at::kLong || input_ids.dim() != 1 ||
      input_ids.size(0) != router_logits.size(0) ||
      !token_to_expert.is_cuda() ||
      token_to_expert.get_device() != device_index_ ||
      token_to_expert.scalar_type() != at::kInt ||
      token_to_expert.dim() != 2 || token_to_expert.size(1) != 6 ||
      !std::isfinite(routed_scaling_factor) || routed_scaling_factor <= 0.0) {
    throw std::invalid_argument("invalid DSV4 hash top-k input");
  }
  const auto& artifact = unique_artifact(
      "sgl_kernel_jit_dpsk_v4_hash_topk_act_sqrt_softplus_true",
      "tvm_ffi_safe_call");
  if (!hash_topk_library_)
    hash_topk_library_ = package_->load_tvm_ffi(artifact);
  at::Tensor weights = at::empty(
      {router_logits.size(0), 6}, router_logits.options());
  at::Tensor ids = at::empty(
      {router_logits.size(0), 6}, input_ids.options().dtype(at::kInt));
  tvm_bridge::DlView logits_view(router_logits);
  tvm_bridge::DlView input_ids_view(input_ids);
  tvm_bridge::DlView mapping_view(token_to_expert);
  tvm_bridge::DlView weights_view(weights);
  tvm_bridge::DlView ids_view(ids);
  tvm_bridge::StreamScope stream(router_logits.device());
  tvm::ffi::Function::InvokeExternC(
      nullptr,
      reinterpret_cast<TVMFFISafeCallType>(
          hash_topk_library_->symbol("__tvm_ffi_hash_topk")),
      logits_view.view(), input_ids_view.view(), mapping_view.view(),
      weights_view.view(), ids_view.view(),
      static_cast<float>(routed_scaling_factor));
  return {std::move(weights), std::move(ids)};
}

std::pair<at::Tensor, at::Tensor> DeepseekAotOps::sqrtsoftplus_topk(
    const at::Tensor& router_logits, const at::Tensor& correction_bias,
    std::int64_t topk, double routed_scaling_factor, bool sqrtsoftplus_log1p,
    const at::Tensor& correction_bias_alt, const at::Tensor& input_ids,
    std::optional<std::int64_t> bias_alt_token_id, double renormalize_epsilon,
    bool apply_routed_scaling_factor_on_output) {
  return qvac_grid::sqrtsoftplus_topk(*kernels_, router_logits, correction_bias,
      topk, routed_scaling_factor, sqrtsoftplus_log1p, correction_bias_alt,
      input_ids, bias_alt_token_id, renormalize_epsilon,
      apply_routed_scaling_factor_on_output);
}

}  // namespace qvac_grid
