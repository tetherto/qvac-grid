#include "qvac_grid/layers/attention/qsa_sequence_capacity.h"
#include "qvac_grid/utils/host_tensor.h"
#include "qvac_grid/models/qwen4_exp/qwen_qsa_attn_backend.h"
#include "qvac_grid/model_executor/forward_context.h"
#include "qvac_grid/models/qwen4_exp/qwen_qsa_attention_decode.h"
#include "qvac_grid/models/qwen4_exp/qwen_positions.h"
#include "qvac_grid/model_executor/breakable_cuda_graph.h"
#include "qvac_grid/models/qwen4_exp/qwen_prefill_batch.h"

#include "qvac_grid/kernels/batch_invariant_ops.h"
#include "qvac_grid/model_executor/debug_tensor_dump.h"
#include "qvac_grid/model_executor/multi_device_cuda_graph.h"
#include "qvac_grid/models/qwen4_exp/qwen_package_kernels.h"
#include "qvac_grid/model_executor/runtime_options.h"
#include "qvac_grid/model_executor/speculative_decoding.h"
#include "qvac_grid/kernels/triton_specialization.h"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime_api.h>
#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/container/tuple.h>
#include <tvm/ffi/extra/c_env_api.h>
#include <tvm/ffi/function.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace qvac_grid {

// The zero-initialized multi-row compact-KV scratch (packed K and V) of the
// QSA decode and target-verify paths, or, with --enable-split-k-qsa-decode,
// the split-K kernel's per-split FP32 accumulators [parts, kSplitRows,
// head_dim] and running max and sum [parts, 2, kSplitRows].
struct QsaPackedScratch {
  at::Tensor key;
  at::Tensor value;
  at::Tensor split_acc;
  at::Tensor split_ml;
};

namespace {
constexpr std::int64_t kBatchPrefixCapacity = 256;
// The split-K sparse decode (kernels/build/python_kernels/qvac_grid/
// qsa_sparse_decode.py): the query heads of one KV head padded to the
// tensor-core tile, the selected tokens per inner step, and the fewest
// selected tokens one split covers.
constexpr std::int64_t kSplitRows = 16;
constexpr std::int64_t kSplitBlockN = 32;
constexpr std::int64_t kSplitMinChunk = 64;
constexpr char kSplitDecodeKernel[] =
    "qvac_grid_triton_kernels.qvac_grid.qsa_sparse_decode._qsa_sparse_decode_split";
constexpr char kSplitMergeKernel[] =
    "qvac_grid_triton_kernels.qvac_grid.qsa_sparse_decode._qsa_sparse_decode_merge";

// One scratch pair per paged KV pool (one pool per model runner and rank) and
// geometry, shared by every QSA layer bound to the pool. The layers run one
// after another on the compute stream and each packs the rows it reads
// (cu_seqlens_k) before FlashAttention reads them, so no layer reads another
// layer's rows. The draft model has its own
// runner and pool, hence its own pair. A layer without a pool owns its
// scratch.
// With split_parts > 0 the pair is the split-K workspaces instead; each layer
// merges its splits before the next layer writes them.
std::shared_ptr<const QsaPackedScratch> qsa_packed_scratch(
    const std::shared_ptr<PagedAttentionKvPool> &pool, std::int64_t rows,
    std::int64_t heads, std::int64_t head_dim, const at::TensorOptions &options,
    std::int64_t split_parts = 0) {
  const auto allocate = [&] {
    auto scratch = std::make_shared<QsaPackedScratch>();
    if (split_parts > 0) {
      scratch->split_acc =
          at::empty({split_parts, kSplitRows, head_dim}, options.dtype(at::kFloat));
      scratch->split_ml = at::empty({split_parts, 2, kSplitRows}, options.dtype(at::kFloat));
      return std::shared_ptr<const QsaPackedScratch>(std::move(scratch));
    }
    // Zeroed once: FlashAttention may load masked tail rows, which must never
    // hold NaN garbage; packing only ever writes finite cache values.
    scratch->key = at::zeros({rows, heads, head_dim}, options);
    scratch->value = at::zeros_like(scratch->key);
    return std::shared_ptr<const QsaPackedScratch>(std::move(scratch));
  };
  if (!pool) return allocate();
  struct Entry {
    std::weak_ptr<PagedAttentionKvPool> pool;
    std::int64_t rows;
    std::int64_t heads;
    std::int64_t head_dim;
    std::int64_t split_parts;
    at::ScalarType dtype;
    at::Device device;
    std::weak_ptr<const QsaPackedScratch> scratch;
  };
  static std::mutex mutex;
  static std::vector<Entry> entries;
  const std::lock_guard<std::mutex> lock(mutex);
  std::erase_if(entries, [](const Entry &entry) {
    return entry.pool.expired() || entry.scratch.expired();
  });
  const auto dtype = options.dtype().toScalarType();
  for (const auto &entry : entries) {
    // Ownership, not address, identifies the pool.
    if (entry.pool.owner_before(pool) || pool.owner_before(entry.pool) ||
        entry.rows != rows || entry.heads != heads || entry.head_dim != head_dim ||
        entry.split_parts != split_parts || entry.dtype != dtype ||
        entry.device != options.device())
      continue;
    if (auto scratch = entry.scratch.lock()) return scratch;
  }
  auto scratch = allocate();
  entries.push_back(
      Entry{pool, rows, heads, head_dim, split_parts, dtype, options.device(), scratch});
  return scratch;
}
constexpr std::string_view kTritonOptionsTail =
    "'debug': False, 'instrumentation_mode': ''}";
// flash_attn.cute 4.0.0b37's choices for this decode on SM90 (head dim 256,
// one query row per request, PackGQA by default), which size the kernel's
// tensormap workspace. The qsa_fa4_decode recipe compiles with these values
// as parameters and fails if FA4 chooses differently.
constexpr std::int64_t kFa4TileM = 128;
constexpr bool kFa4PackGqa = true;
// Above BIN_BATCH_SEARCH_THRESH query rows FA4 computes a tile cumsum
// (cu_total_m_blocks, its tile_cumsum kernel over cu_seqlens_q) and
// launches the variant compiled to take it.
constexpr std::int64_t kFa4MaxRowsWithoutTileCumsum = 256;

// flash_attn.cute interface._flash_attn_fwd: the SM90/SM100 varlen kernels
// rewrite a per-CTA copy of the V TMA descriptor, one 16 x int64 slot per
// CTA, bounded by the varlen scheduler grid for `rows` single-token
// sequences. Larger than one call needs is harmless: the kernel bounds its
// CTA index by the workspace size.
std::int64_t fa4_tensormap_workspace_ctas(std::int64_t rows, std::int64_t query_heads,
                                          std::int64_t kv_heads, int sms) {
  const std::int64_t q_per_kv = query_heads / kv_heads;
  const std::int64_t q_mult = kFa4PackGqa && q_per_kv > 1 ? q_per_kv : 1;
  const std::int64_t m_blocks_bound = rows * q_mult / kFa4TileM + 2 * rows + 1;
  const std::int64_t heads = q_mult > 1 ? kv_heads : query_heads;
  return std::max<std::int64_t>(m_blocks_bound * heads, 2 * std::int64_t{sms}) + 8;
}


struct DlView {
  std::vector<std::int64_t> shape;
  std::vector<std::int64_t> strides;
  DLTensor tensor{};

  explicit DlView(const at::Tensor &value) {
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
    case at::kInt:
      tensor.dtype = {kDLInt, 32, 1};
      break;
    case at::kLong:
      tensor.dtype = {kDLInt, 64, 1};
      break;
    default:
      throw std::invalid_argument("unsupported QSA TVM-FFI tensor dtype");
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
  explicit TvmStreamScope(const at::Device &device) : device_(device.index()) {
    if (cudaGetDevice(&previous_device_) != cudaSuccess ||
        cudaSetDevice(device_) != cudaSuccess) {
      throw std::runtime_error("failed to select device for QSA AOT call");
    }
    const auto stream = c10::cuda::getCurrentCUDAStream(device_);
    if (TVMFFIEnvSetStream(kDLCUDA, device_, stream.stream(),
                           &previous_stream_) != 0) {
      cudaSetDevice(previous_device_);
      throw std::runtime_error("TVMFFIEnvSetStream failed for QSA AOT call");
    }
  }

  ~TvmStreamScope() {
    TVMFFIEnvSetStream(kDLCUDA, device_, previous_stream_, nullptr);
    cudaSetDevice(previous_device_);
  }

private:
  std::int32_t device_;
  int previous_device_{};
  TVMFFIStreamHandle previous_stream_{nullptr};
};

void check_cuda(cudaError_t result, const char *operation) {
  if (result != cudaSuccess) {
    throw std::runtime_error(std::string(operation) + ": " +
                             cudaGetErrorString(result));
  }
}

std::shared_ptr<c10::cuda::CUDAStream> shared_indexer_stream(int device) {
  static std::mutex mutex;
  static std::unordered_map<int, std::weak_ptr<c10::cuda::CUDAStream>> streams;
  std::lock_guard<std::mutex> lock(mutex);
  if (auto existing = streams[device].lock())
    return existing;
  auto created = std::make_shared<c10::cuda::CUDAStream>(
      c10::cuda::getStreamFromPool(false, device));
  streams[device] = created;
  return created;
}

std::int64_t next_power_of_2(std::int64_t value) {
  std::int64_t power = 1;
  while (power < value)
    power <<= 1;
  return power;
}

std::int64_t ceil_div(std::int64_t value, std::int64_t divisor) {
  return (value + divisor - 1) / divisor;
}

std::string triton_options(std::int64_t num_warps) {
  return "{'num_warps': " + std::to_string(num_warps) + ", " +
         std::string(kTritonOptionsTail);
}

std::string triton_options(std::int64_t num_warps, std::int64_t num_stages) {
  return "{'num_warps': " + std::to_string(num_warps) +
         ", 'num_stages': " + std::to_string(num_stages) + ", " +
         std::string(kTritonOptionsTail);
}

// Sparse GQA launch configuration: (BLOCK_N, num_warps, num_stages) by total
// query rows; (32, 4, 2) in batch-invariant mode
// (--enable-deterministic-inference), else the H20 table when
// torch.cuda.get_device_name names an H20.
struct SparseGqaConfig {
  std::int64_t block_n;
  std::int64_t num_warps;
  std::int64_t num_stages;
};

SparseGqaConfig sparse_gqa_best_config(std::int64_t total_q, int device) {
  if (deterministic_inference())
    return {32, 4, 2};
  static std::mutex mutex;
  static std::unordered_map<int, bool> is_h20;
  bool h20 = false;
  {
    std::lock_guard<std::mutex> lock(mutex);
    auto found = is_h20.find(device);
    if (found == is_h20.end()) {
      cudaDeviceProp properties{};
      check_cuda(cudaGetDeviceProperties(&properties, device),
                 "cudaGetDeviceProperties(QSA sparse GQA config)");
      found = is_h20
                  .emplace(device, std::string_view(properties.name).find(
                                       "H20") != std::string_view::npos)
                  .first;
    }
    h20 = found->second;
  }
  if (h20) {
    if (total_q <= 32)
      return {32, 8, 2};
    if (total_q <= 64)
      return {64, 8, 2};
    if (total_q <= 1024)
      return {32, 4, 2};
    return {16, 1, 2};
  }
  if (total_q <= 32)
    return {32, 8, 2};
  if (total_q <= 64)
    return {64, 8, 2};
  if (total_q <= 128)
    return {64, 4, 2};
  if (total_q <= 512)
    return {32, 4, 2};
  return {16, 1, 2};
}

// _sparse_gqa_prefill, or _sparse_gqa_chunk_prefill when cu_k is defined:
// q/out [T, Hq, D], k/v [N, Hkv, D], indices [T, topk]. `grid_y` counts
// sequences; the launch covers every KV head of each (grid
// (max_q, sequences * num_kv_heads)).
void launch_sparse_gqa_prefill(const PackageKernels &kernels,
                               const at::Tensor &q, const at::Tensor &k,
                               const at::Tensor &v, const at::Tensor &out,
                               const at::Tensor &indices,
                               const at::Tensor &cu_q, const at::Tensor &cu_k,
                               const at::Tensor &kv_lens, float scale,
                               std::uint32_t grid_x, std::uint32_t grid_y,
                               CUstream stream) {
  const bool chunk = cu_k.defined();
  const std::int64_t total_q = q.size(0);
  const std::int64_t num_q_heads = q.size(1);
  const std::int64_t head_dim = q.size(2);
  const std::int64_t num_kv_heads = k.size(1);
  const std::int64_t group_size = num_q_heads / num_kv_heads;
  const std::int64_t block_m =
      std::max<std::int64_t>(16, next_power_of_2(group_size));
  const SparseGqaConfig config =
      sparse_gqa_best_config(total_q, kernels.device_index());
  TritonLaunchArgs args;
  args.pointer(q).pointer(k).pointer(v).pointer(out).pointer(indices).pointer(
      cu_q);
  if (chunk)
    args.pointer(cu_k).pointer(kv_lens);
  args.float32(scale)
      .integer(indices.size(-1))
      .constexpr_int(q.stride(0))
      .constexpr_int(q.stride(1))
      .constexpr_int(q.stride(2))
      .constexpr_int(k.stride(0))
      .constexpr_int(k.stride(1))
      .constexpr_int(k.stride(2))
      .constexpr_int(v.stride(0))
      .constexpr_int(v.stride(1))
      .constexpr_int(v.stride(2))
      .constexpr_int(out.stride(0))
      .constexpr_int(out.stride(1))
      .constexpr_int(out.stride(2))
      .constexpr_int(indices.stride(0))
      .constexpr_int(indices.dim() == 3 ? indices.stride(1) : 0)
      .constexpr_int(indices.dim() == 3 ? indices.stride(2) : indices.stride(1))
      .constexpr_int(num_kv_heads)   // NUM_KV_HEADS
      .constexpr_int(group_size)     // GROUP_SIZE
      .constexpr_int(block_m)        // BLOCK_M
      .constexpr_int(config.block_n) // BLOCK_N
      .constexpr_int(head_dim);      // HEAD_DIM
  // sparse_gqa_fwd_interface_triton_ck: K/V rows are packed per request.
  if (chunk)
    args.constexpr_bool(false);      // SLOT_INDICES
  kernels.launch_triton(
      chunk ? "_sparse_gqa_chunk_prefill" : "_sparse_gqa_prefill", args,
      triton_options(config.num_warps, config.num_stages),
      {grid_x, grid_y * static_cast<std::uint32_t>(num_kv_heads), 1}, stream);
}

// _fa2_valid_counts[(batch,)], num_warps=8.
void launch_fa2_valid_counts(const PackageKernels &kernels,
                             const at::Tensor &seq_lens,
                             const at::Tensor &indices,
                             const at::Tensor &counts, std::int64_t batch,
                             CUstream stream) {
  const std::int64_t topk = indices.size(1);
  TritonLaunchArgs args;
  args.pointer(seq_lens)
      .pointer(indices)
      .pointer(counts)
      .constexpr_int(topk)                    // topk
      .constexpr_int(indices.stride(0))       // stride_i
      .constexpr_int(next_power_of_2(topk));  // BLOCK_TOPK
  kernels.launch_triton(
      "_fa2_valid_counts", args, triton_options(8),
      {static_cast<std::uint32_t>(batch), 1, 1}, stream);
}

// _fa2_prefix_sum[(1,)] with BLOCK_B=next_power_of_2(batch), num_warps=8.
void launch_fa2_prefix_sum(const PackageKernels &kernels,
                           const at::Tensor &counts, const at::Tensor &cu_k,
                           std::int64_t batch, CUstream stream) {
  TritonLaunchArgs args;
  args.pointer(counts).pointer(cu_k).integer(batch).constexpr_int(
      next_power_of_2(batch));
  kernels.launch_triton("_fa2_prefix_sum", args, triton_options(8),
                        {1, 1, 1}, stream);
}

// _compact_kv[(batch, heads, cdiv(topk, 16))], BLOCK_D=next_power_of_2(dim),
// num_warps=8. The kernel adds pad_cols (runtime) and ZERO_FILL (constexpr,
// False).
// `heads` is the KV cache's heads dimension.
void launch_compact_kv(const PackageKernels &kernels, const at::Tensor &k,
                       const at::Tensor &v, const at::Tensor &req_to_token,
                       const at::Tensor &req_indices, const at::Tensor &indices,
                       const at::Tensor &seq_lens, const at::Tensor &cu_k,
                       const at::Tensor &out_k, const at::Tensor &out_v,
                       std::int64_t batch, std::int64_t heads,
                       CUstream stream) {
  constexpr std::int64_t kBlockTopK = 16;
  const std::int64_t topk = indices.size(1);
  const std::int64_t head_dim = out_k.size(-1);
  TritonLaunchArgs args;
  args.pointer(k)
      .pointer(v)
      .pointer(req_to_token)
      .pointer(req_indices)
      .pointer(indices)
      .pointer(seq_lens)
      .pointer(cu_k)
      .pointer(out_k)
      .pointer(out_v)
      .constexpr_int(topk)                 // topk
      .constexpr_int(heads)                // heads
      .constexpr_int(head_dim)             // dim
      .constexpr_int(req_to_token.stride(0)) // req_stride
      .constexpr_int(indices.stride(0))    // idx_stride
      .integer(static_cast<std::int32_t>(topk))          // pad_cols
      .constexpr_int(kBlockTopK)           // BLOCK_TOPK
      .constexpr_int(next_power_of_2(head_dim)) // BLOCK_D
      .constexpr_bool(false)               // ZERO_FILL
      .constexpr_int(next_power_of_2(topk)); // BLOCK_INDICES
  kernels.launch_triton(
      "_compact_kv", args, triton_options(8),
      {static_cast<std::uint32_t>(batch), static_cast<std::uint32_t>(heads),
       static_cast<std::uint32_t>(ceil_div(topk, kBlockTopK))},
      stream);
}

// fused_sigmoid_mul(attn_output, gate, inplace=True) with the strided 3-D
// gate [rows, heads, head_dim]: grid (rows, cdiv(hidden, BLOCK_H)),
// num_warps=4.
void launch_fused_sigmoid_mul(const PackageKernels &kernels,
                              const at::Tensor &attn_output,
                              const at::Tensor &gate, std::int64_t rows,
                              CUstream stream) {
  const std::int64_t head_dim = gate.size(2);
  const std::int64_t hidden_dim = gate.size(1) * head_dim;
  const std::int64_t block_h = rows < 1024 ? 1024 : 2048;
  TritonLaunchArgs args;
  args.pointer(attn_output)
      .pointer(attn_output)
      .pointer(gate)
      .integer(gate.stride(0))
      .integer(gate.stride(1))
      .constexpr_int(hidden_dim)
      .constexpr_int(head_dim)
      .constexpr_int(block_h)
      .none()                  // q_ptr (quant=False)
      .none()                  // s_ptr
      .constexpr_bool(false);  // QUANT
  kernels.launch_triton(
      "_fused_sigmoid_mul_kernel", args, triton_options(4),
      {static_cast<std::uint32_t>(rows),
       static_cast<std::uint32_t>(ceil_div(hidden_dim, block_h)), 1},
      stream);
}

} // namespace

namespace {

// LibTorch fallback for decode attention over compacted selected tokens when
// no packaged FlashAttention object exists for the device (for example FA4 on
// SM121). queries: [batch, heads, dim]; packed key/value: [batch*selected, 1,
// dim] with the first valid_counts[b] rows of every segment populated.
at::Tensor attend_packed_reference(const at::Tensor &queries,
                                   const at::Tensor &packed_key,
                                   const at::Tensor &packed_value,
                                   const at::Tensor &valid_counts,
                                   std::int64_t selected) {
  const std::int64_t batch = queries.size(0);
  [[maybe_unused]] const std::int64_t heads = queries.size(1);
  const std::int64_t dim = queries.size(2);
  const at::Tensor positions = at::arange(
      selected, at::TensorOptions().device(queries.device()).dtype(at::kInt));
  // Rows past each request's valid count hold stale or uninitialized memory
  // (FlashAttention never reads them through seqused_k); zero them so a zero
  // probability never meets a NaN value.
  const at::Tensor invalid_rows =
      positions.view({1, selected}) >=
      valid_counts.to(at::kInt).view({batch, 1}); // [B,S]
  const at::Tensor row_mask = invalid_rows.view({batch, selected, 1});
  const at::Tensor q = queries.to(at::kFloat).unsqueeze(2); // [B,H,1,D]
  const at::Tensor k = packed_key.view({batch, selected, dim})
                           .to(at::kFloat)
                           .masked_fill(row_mask, 0.0)
                           .unsqueeze(1); // [B,1,S,D]
  const at::Tensor v = packed_value.view({batch, selected, dim})
                           .to(at::kFloat)
                           .masked_fill(row_mask, 0.0)
                           .unsqueeze(1);
  at::Tensor scores = at::matmul(q, k.transpose(-1, -2)) /
                      std::sqrt(static_cast<double>(dim)); // [B,H,1,S]
  scores.masked_fill_(invalid_rows.view({batch, 1, 1, selected}),
                      -std::numeric_limits<float>::infinity());
  const at::Tensor probabilities = at::softmax(scores, -1);
  return at::matmul(probabilities, v).squeeze(2).to(queries.scalar_type());
}

} // namespace

QwenQsaAttentionDecode::QwenQsaAttentionDecode(
    TorchCheckpoint &checkpoint, const QwenModelConfig &config, std::string prefix, std::string qsa_aot_module,
    const at::Device &device, std::int64_t tensor_parallel_rank,
    std::int64_t tensor_parallel_size, std::int64_t state_slots,
    std::int64_t max_sequence_length, std::string flash_attention_ops,
    std::shared_ptr<PagedAttentionKvPool> kv_pool, bool defer_kv_pool,
    std::int64_t layer_id, ModelWeights *weights, std::int64_t verify_width)
    : config_(config), prepare_(checkpoint, config, prefix, device, tensor_parallel_rank,
               tensor_parallel_size, max_sequence_length, weights),
      layer_id_(layer_id), device_(device),
      local_query_heads_(config_.num_attention_heads / tensor_parallel_size),
      local_query_width_(local_query_heads_ * config_.head_dim),
      local_kv_heads_(prepare_.kv_heads()),
      max_sequence_length_(max_sequence_length), state_slots_(state_slots),
      state_lengths_(state_slots, 0), kv_pool_(std::move(kv_pool)) {
  dump_prefix_ = prefix;
  for (const char *part : {"language_model.", "self_attn."})
    if (const auto at = dump_prefix_.find(part); at != std::string::npos)
      dump_prefix_.erase(at, std::string(part).size());
  if (config_.num_attention_heads % tensor_parallel_size != 0 ||
      tensor_parallel_rank < 0 ||
      tensor_parallel_rank >= tensor_parallel_size || state_slots <= 0 ||
      max_sequence_length_ <= config_.indexer_budget) {
    throw std::invalid_argument(
        "QSA attention requires a valid TP rank and sequence capacity above indexer_budget");
  }
  LinearOptions options{.bias = false, .prefix = prefix + "o_proj", .device = device_,
      .tp_group = {tensor_parallel_rank, tensor_parallel_size},
      .kernels = &qwen_package_kernels(device_.index())};
  o_proj_ = qwen_load_linear(checkpoint, std::make_shared<RowParallelLinear>(
      config_.num_attention_heads * config_.head_dim, config_.hidden_size,
      options, true, false), weights);
  if (kv_pool_) {
    if (kv_pool_->state_slots() != state_slots_ ||
        kv_pool_->max_context_length() != max_sequence_length_ ||
        kv_pool_->state_to_token().device() != device_) {
      throw std::invalid_argument("QSA paged KV pool is incompatible");
    }
    kv_layer_ = kv_pool_->register_layer(AttentionKvKind::Qsa);
    key_cache_ = kv_pool_->key_cache(kv_layer_);
    value_cache_ = kv_pool_->value_cache(kv_layer_);
  } else if (!defer_kv_pool) {
    key_cache_ = at::zeros({state_slots, max_sequence_length_, config_.head_dim},
                           o_proj_->param("weight").data.options());
    value_cache_ = at::zeros_like(key_cache_);
  }
  // Every cache row holds this rank's KV heads; the compact-KV gather and
  // FA4 take the head count from it.
  if (key_cache_.defined() &&
      key_cache_.size(-1) != local_kv_heads_ * config_.head_dim) {
    throw std::invalid_argument(
        "QSA KV cache rows of " + std::to_string(key_cache_.size(-1)) +
        " values do not hold this rank's " + std::to_string(local_kv_heads_) +
        " KV heads of dimension " + std::to_string(config_.head_dim));
  }
  indexer_ = std::make_unique<QwenQsaIndexer>(
      checkpoint, config, prefix + "indexer.", qsa_aot_module, device, state_slots,
      max_sequence_length, kv_pool_, kv_layer_, defer_kv_pool, weights, verify_width);
  selected_token_capacity_ = (config_.indexer_budget + config_.indexer_compress_ratio - 1) +
      std::max<std::int64_t>(0, verify_width - 1);
  graph_cu_query_ =
      at::tensor(std::vector<std::int32_t>{0, 1},
                 at::TensorOptions().device(device_).dtype(at::kInt));
  graph_cu_key_ =
      at::tensor(std::vector<std::int32_t>{0, static_cast<std::int32_t>(selected_token_capacity_)},
                 at::TensorOptions().device(device_).dtype(at::kInt));
  const auto int_options = at::TensorOptions().device(device_).dtype(at::kInt);
  graph_valid_counts_ = at::empty({1}, int_options);
  graph_sequence_lengths_ = at::empty({1}, int_options);
  // The compact-kv token table (req_to_token) has the request-to-token capacity
  // as its row width, read as req_to_token.stride(0). A deferred pool binds its
  // table in bind_kv_pool_storage.
  graph_req_to_token_ = at::zeros({1, max_sequence_length_}, int_options);
  if (kv_pool_) {
    bind_compact_token_table(kv_pool_->qsa_compact_token_table());
  } else if (!defer_kv_pool) {
    bind_compact_token_table(
        at::arange(state_slots_ * max_sequence_length_, int_options)
            .view({state_slots_, max_sequence_length_}));
  }
  graph_req_indices_ = at::zeros({1}, int_options);
  verify_width_ = verify_width;
  // --enable-split-k-qsa-decode: decode and verify rows attend to their
  // selected K/V in place, split over the selection, with the package's
  // Triton kernel pair; nothing is compacted.
  split_k_decode_ = split_k_qsa_decode();
  if (split_k_decode_) {
    if (qsa_aot_module.empty())
      throw std::invalid_argument("--enable-split-k-qsa-decode needs the kernel package's QSA modules");
    const std::int64_t group = local_kv_heads_ > 0 ? local_query_heads_ / local_kv_heads_ : 0;
    if (group <= 0 || group > kSplitRows || group * local_kv_heads_ != local_query_heads_ ||
        config_.head_dim != next_power_of_2(config_.head_dim))
      throw std::invalid_argument(
          "--enable-split-k-qsa-decode supports up to " + std::to_string(kSplitRows) +
          " query heads per KV head and a power-of-two head dimension");
    int sms = 0;
    check_cuda(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device_.index()),
               "cudaDeviceGetAttribute(multiprocessor count)");
    sm_count_ = sms;
  } else {
    graph_packed_key_ = at::zeros(
        {selected_token_capacity_, local_kv_heads_, config_.head_dim},
        o_proj_->param("weight").data.options());
    graph_packed_value_ = at::zeros_like(graph_packed_key_);
  }
  if (!qsa_aot_module.empty()) {
    // The package compiles the Triton kernels (sparse GQA prefill, valid
    // counts, prefix sum, compact KV, sigmoid-mul) at run time for this
    // rank's head geometry (the attention-TP partition); the QSA AOT module
    // selects these production paths.
    kernels_ = &qwen_package_kernels(device_.index());
    sparse_prefill_available_ = true;
    sparse_chunk_prefill_available_ = true;
    compact_kv_available_ = true;
    sigmoid_mul_available_ = true;
    // The store_cache module of this rank's KV row width (the symmetric-row
    // thread policy), selected from the package manifest; missing coverage
    // fails, never compiles here.
    const std::int64_t row_bytes = local_kv_heads_ * config_.head_dim *
        static_cast<std::int64_t>(c10::elementSize(at::kBFloat16));
    std::int64_t threads = 32;
    if (row_bytes % threads == 0) {
      auto per_thread = row_bytes / threads;
      while (per_thread % 8 == 0 && 2 * per_thread >= 64) {
        threads *= 2;
        per_thread /= 2;
      }
    }
    const bool pdl = at::cuda::getDeviceProperties(device_.index())->major >= 9;
    store_kv_ = reinterpret_cast<void *>(kernels_->tvm_function(
        "kvcache_" + std::to_string(row_bytes) + "_" + std::to_string(row_bytes) + "_" +
            std::to_string(threads) + (pdl ? "_true" : "_false"),
        "store_cache"));
    // FlashAttention-4 varlen decode (flash_attn.cute) for the rank's query
    // and KV heads over the selected tokens, causal; compiled at run time
    // (one launch compiles it, so the recipe needs this GPU) and linked
    // against NVIDIA's CuTe DSL runtime. The split-K decode does not use it.
    if (!split_k_decode_) {
      fa4_entry_ =
          "{\"recipe\":\"fa4_varlen_decode\",\"parameters\":{\"batch\":10,"
          "\"query_heads\":" + std::to_string(config_.num_attention_heads / tensor_parallel_size) +
          ",\"kv_heads\":" + std::to_string(local_kv_heads_) +
          ",\"head_dim\":" + std::to_string(config_.head_dim) +
          ",\"max_seqlen_k\":" + std::to_string(selected_token_capacity_) +
          ",\"causal\":true,\"tile_m\":" + std::to_string(kFa4TileM) +
          ",\"pack_gqa\":" + (kFa4PackGqa ? "true" : "false") +
          ",\"max_batch_without_tile_cumsum\":" +
          std::to_string(kFa4MaxRowsWithoutTileCumsum) +
          ",\"function_name\":\"func\"}}";
      fa4_forward_ = reinterpret_cast<void *>(
          kernels_->cute_dsl_function("qsa_fa4_decode", fa4_entry_, "func"));
    }
  }
  // Without a deferred pool the request count is final now; otherwise the
  // resolved pool sizes these in register_kv_pool.
  if (!defer_kv_pool)
    allocate_request_workspace();
  if (!flash_attention_ops.empty()) {
    flash_attention_ =
        std::make_unique<FlashAttentionOps>(std::move(flash_attention_ops));
  }
  c10::cuda::CUDAGuard device_guard(device_);
  indexer_stream_ = shared_indexer_stream(device_.index());
  check_cuda(
      cudaEventCreateWithFlags(&indexer_input_ready_, cudaEventDisableTiming),
      "cudaEventCreate(QSA indexer input ready)");
  check_cuda(cudaEventCreateWithFlags(&indexer_done_, cudaEventDisableTiming),
             "cudaEventCreate(QSA indexer done)");
}

void QwenQsaAttentionDecode::run_fa4_decode(
    const at::Tensor &queries, const at::Tensor &packed_key,
    const at::Tensor &packed_value, at::Tensor &out, const at::Tensor &cu_query,
    const at::Tensor &cu_key, std::int64_t rows) const {
  // flash_attn.cute interface._flash_attn_fwd (4.0.0b37) on SM90 for this
  // varlen decode: no LSE, no seqused/page table/window/sink/block sparsity,
  // then cu_total_m_blocks (the tile cumsum, only above
  // BIN_BATCH_SEARCH_THRESH rows), cu_total_splits_m_blocks (None without
  // split scheduling metadata) and the per-CTA tensormap workspace.
  void *fa4_kernel = fa4_forward_;
  at::Tensor cu_total_m_blocks;
  if (rows > kFa4MaxRowsWithoutTileCumsum) {
    if (fa4_forward_tile_cumsum_ == nullptr || fa4_tile_cumsum_ == nullptr ||
        rows + 1 > fa4_cu_total_m_blocks_.size(0)) {
      throw std::runtime_error(
          "QSA FlashAttention-4 decode of " + std::to_string(rows) +
          " rows exceeds the row capacity its tile-cumsum variant was prepared for");
    }
    fa4_kernel = fa4_forward_tile_cumsum_;
    cu_total_m_blocks = fa4_cu_total_m_blocks_.narrow(0, 0, rows + 1);
  }
  DlView query_view(queries);
  DlView key_view(packed_key);
  DlView value_view(packed_value);
  DlView output_view(out);
  DlView cu_query_view(cu_query);
  DlView cu_key_view(cu_key);
  DlView tensormap_view(fa4_tensormap_workspace_);
  const float scale = 1.0F / std::sqrt(static_cast<float>(config_.head_dim));
  const tvm::ffi::Tuple<tvm::ffi::Any, tvm::ffi::Any> aux_data(nullptr, nullptr);
  TvmStreamScope stream_scope(device_);
  if (cu_total_m_blocks.defined()) {
    // FA4's tile cumsum over cu_seqlens_q (tile size tile_m, pack_gqa), called
    // as (cu_total_m_blocks, cu_total_splits_m_blocks=None, cu_seqlens,
    // seqused=None, num_splits_dynamic=None, virtual_batch_idx=None). FA4
    // also builds blocks_to_batch_idx, which the SM90 kernel does not take.
    DlView cumsum_view(cu_total_m_blocks);
    tvm::ffi::Function::InvokeExternC(
        nullptr, reinterpret_cast<TVMFFISafeCallType>(fa4_tile_cumsum_),
        cumsum_view.view(), nullptr, cu_query_view.view(), nullptr, nullptr, nullptr);
    tvm::ffi::Function::InvokeExternC(
        nullptr, reinterpret_cast<TVMFFISafeCallType>(fa4_kernel), query_view.view(),
        key_view.view(), value_view.view(), output_view.view(), nullptr, scale,
        cu_query_view.view(), cu_key_view.view(), nullptr, nullptr, nullptr, nullptr,
        nullptr, nullptr, nullptr, aux_data, cumsum_view.view(),
        /*cu_total_splits_m_blocks=*/nullptr, tensormap_view.view());
    return;
  }
  tvm::ffi::Function::InvokeExternC(
      nullptr, reinterpret_cast<TVMFFISafeCallType>(fa4_kernel), query_view.view(),
      key_view.view(), value_view.view(), output_view.view(), nullptr, scale,
      cu_query_view.view(), cu_key_view.view(), nullptr, nullptr, nullptr, nullptr,
      nullptr, nullptr, nullptr, aux_data, /*cu_total_m_blocks=*/nullptr,
      /*cu_total_splits_m_blocks=*/nullptr, tensormap_view.view());
}

std::int64_t QwenQsaAttentionDecode::split_k_splits(std::int64_t rows) const {
  const std::int64_t programs = std::max<std::int64_t>(1, rows * local_kv_heads_);
  const std::int64_t most =
      std::max<std::int64_t>(1, ceil_div(selected_token_capacity_, kSplitMinChunk));
  return std::clamp<std::int64_t>(ceil_div(2 * sm_count_, programs), 1, most);
}

at::Tensor QwenQsaAttentionDecode::run_split_k_decode(
    const at::Tensor &queries, const at::Tensor &gates, const at::Tensor &request_indices,
    const at::Tensor &sequence_lengths, const at::Tensor &valid_counts, std::int64_t rows,
    CUstream stream) const {
  if (!packed_scratch_ || !packed_scratch_->split_acc.defined())
    throw std::logic_error("QSA split-K decode workspaces are not allocated");
  if (queries.stride(2) != 1 || gates.stride(2) != 1)
    throw std::invalid_argument("QSA split-K decode needs unit-stride head dimensions");
  const std::int64_t splits = split_k_splits(rows);
  // Every split but the last covers `chunk` columns, a whole number of inner
  // steps; splits x chunk covers the selection capacity.
  const std::int64_t chunk =
      ceil_div(ceil_div(selected_token_capacity_, splits), kSplitBlockN) * kSplitBlockN;
  if (rows * local_kv_heads_ * splits > packed_scratch_->split_acc.size(0))
    throw std::out_of_range("QSA split-K decode of " + std::to_string(rows) +
                            " rows exceeds its workspace");
  const std::int64_t group = local_query_heads_ / local_kv_heads_;
  const at::Tensor &table = graph_req_to_token_source_;
  const at::Tensor &indices = last_selected_tokens_;
  const at::Tensor &acc = packed_scratch_->split_acc;
  const at::Tensor &ml = packed_scratch_->split_ml;
  constexpr double kLog2e = 1.4426950408889634;
  const auto scale_log2 =
      static_cast<float>(kLog2e / std::sqrt(static_cast<double>(config_.head_dim)));
  TritonLaunchArgs split;
  split.pointer(queries)
      .pointer(key_cache())
      .pointer(value_cache())
      .pointer(table)
      .pointer(request_indices)
      .pointer(indices)
      .pointer(sequence_lengths)
      .pointer(valid_counts)
      .pointer(acc)
      .pointer(ml)
      .integer(queries.stride(0))   // sq_m
      .integer(queries.stride(1))   // sq_h
      .float32(scale_log2)          // scale_log2
      .integer(chunk)               // chunk
      .constexpr_int(local_kv_heads_)
      .constexpr_int(group)
      .constexpr_int(config_.head_dim)
      .constexpr_int(table.stride(0))     // REQ_STRIDE
      .constexpr_int(indices.stride(0))   // IDX_STRIDE
      .constexpr_int(kSplitRows)          // BLOCK_M
      .constexpr_int(kSplitBlockN);       // BLOCK_N
  kernels_->launch_triton(kSplitDecodeKernel, split, triton_options(4, 2),
                          {static_cast<std::uint32_t>(rows),
                           static_cast<std::uint32_t>(local_kv_heads_),
                           static_cast<std::uint32_t>(splits)},
                          stream);
  at::Tensor out = at::empty({rows, local_query_heads_, config_.head_dim}, queries.options());
  TritonLaunchArgs merge;
  merge.pointer(acc)
      .pointer(ml)
      .pointer(gates)
      .pointer(out)
      .integer(gates.stride(0))     // sg_m
      .integer(gates.stride(1))     // sg_h
      .integer(out.stride(0))       // so_m
      .integer(out.stride(1))       // so_h
      .integer(splits)              // splits
      .constexpr_int(local_kv_heads_)
      .constexpr_int(group)
      .constexpr_int(config_.head_dim)
      .constexpr_int(kSplitRows);   // BLOCK_M
  kernels_->launch_triton(kSplitMergeKernel, merge, triton_options(4),
                          {static_cast<std::uint32_t>(rows),
                           static_cast<std::uint32_t>(local_kv_heads_), 1},
                          stream);
  return out;
}

void QwenQsaAttentionDecode::register_kv_pool(
    std::shared_ptr<PagedAttentionKvPool> kv_pool) {
  if (kv_pool_ || !kv_pool || key_cache_.defined() || value_cache_.defined())
    throw std::logic_error("QSA paged KV pool is already bound");
  if (kv_pool->state_slots() <= 0 || kv_pool->state_slots() > state_slots_ ||
      kv_pool->max_context_length() != max_sequence_length_ ||
      kv_pool->state_to_token().device() != device_)
    throw std::invalid_argument("QSA paged KV pool is incompatible");
  kv_pool_ = std::move(kv_pool);
  state_slots_ = kv_pool_->state_slots();
  state_lengths_.resize(static_cast<std::size_t>(state_slots_));
  kv_layer_ = kv_pool_->register_layer(AttentionKvKind::Qsa);
  indexer_->register_kv_pool(kv_pool_, kv_layer_);
  allocate_request_workspace();
}

// The multi-row workspaces are sized after the request pool (one row per
// request in batched decode, the verify width per request in TARGET_VERIFY),
// never from the unresolved pre-profile request limit.
void QwenQsaAttentionDecode::allocate_request_workspace() {
  if (row_capacity_ != 0)
    throw std::logic_error("QSA request workspaces are already allocated");
  row_capacity_ = state_slots_ * verify_width_;
  const std::int64_t row_capacity = row_capacity_;
  const auto int_options = at::TensorOptions().device(device_).dtype(at::kInt);
  batch_cu_query_ = at::arange(row_capacity + 1, int_options);
  batch_cu_key_ = at::empty({row_capacity + 1}, int_options);
  batch_valid_counts_ = at::empty({row_capacity}, int_options);
  batch_sequence_lengths_ = at::empty({row_capacity}, int_options);
  if (split_k_decode_) {
    // The split-K workspaces for the largest rows x KV heads x splits any
    // batch up to row_capacity_ rows launches; no compacted K/V copy.
    std::int64_t parts = 0;
    for (std::int64_t rows = 1; rows <= row_capacity; ++rows)
      parts = std::max(parts, rows * local_kv_heads_ * split_k_splits(rows));
    packed_scratch_ = qsa_packed_scratch(
        kv_pool_, 0, local_kv_heads_, config_.head_dim,
        o_proj_->param("weight").data.options(), parts);
    return;
  }
  // FA4 may issue vectorized loads from masked rows. Keep the fixed-capacity
  // tail finite so a masked zero probability can never multiply an
  // uninitialized NaN. CUDA-graph buffers already follow this contract.
  packed_scratch_ = qsa_packed_scratch(
      kv_pool_, row_capacity * selected_token_capacity_, local_kv_heads_,
      config_.head_dim, o_proj_->param("weight").data.options());
  batch_packed_key_ = packed_scratch_->key;
  batch_packed_value_ = packed_scratch_->value;
  if (fa4_forward_ == nullptr) return;
  if (row_capacity_ > kFa4MaxRowsWithoutTileCumsum) {
    fa4_forward_tile_cumsum_ = reinterpret_cast<void *>(
        kernels_->cute_dsl_function("qsa_fa4_decode", fa4_entry_, "func_tile_cumsum"));
    fa4_tile_cumsum_ = reinterpret_cast<void *>(
        kernels_->cute_dsl_function("qsa_fa4_decode", fa4_entry_, "tile_cumsum"));
    fa4_cu_total_m_blocks_ = at::empty({row_capacity_ + 1}, int_options);
  }
  // Allocated once, before any CUDA graph capture, for the largest batch
  // (row_capacity_ rows) this layer decodes.
  int sms = 0;
  check_cuda(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount,
                                    device_.index()),
             "cudaDeviceGetAttribute(multiprocessor count)");
  fa4_tensormap_workspace_ = at::empty(
      {fa4_tensormap_workspace_ctas(std::max<std::int64_t>(row_capacity_, 1),
                                    local_query_heads_, local_kv_heads_, sms),
       16},
      at::TensorOptions().device(device_).dtype(at::kLong));
}

void QwenQsaAttentionDecode::bind_kv_pool_storage() {
  if (!kv_pool_ || key_cache_.defined() || value_cache_.defined())
    throw std::logic_error("QSA paged KV pool registration is incomplete");
  key_cache_ = kv_pool_->key_cache(kv_layer_);
  value_cache_ = kv_pool_->value_cache(kv_layer_);
  if (key_cache_.size(-1) != local_kv_heads_ * config_.head_dim)
    throw std::invalid_argument("QSA paged KV pool head width is incompatible");
  indexer_->bind_kv_pool_storage();
  bind_compact_token_table(kv_pool_->qsa_compact_token_table());
}

void QwenQsaAttentionDecode::bind_compact_token_table(const at::Tensor& table) {
  if (table.dim() != 2 || table.size(1) < max_sequence_length_ ||
      table.scalar_type() != at::kInt)
    throw std::invalid_argument(
        "QSA compact-kv token table is narrower than the request-to-token capacity");
  graph_req_to_token_source_ = table;
  // The graph staging row shares the table's row width, so every launch
  // uses one _compact_kv specialization.
  if (graph_req_to_token_.size(1) != table.stride(0))
    graph_req_to_token_ = at::zeros({1, table.stride(0)}, table.options());
}

QwenQsaAttentionDecode::~QwenQsaAttentionDecode() {
  cudaSetDevice(device_.index());
  if (indexer_input_ready_ != nullptr)
    cudaEventDestroy(indexer_input_ready_);
  if (indexer_done_ != nullptr)
    cudaEventDestroy(indexer_done_);
}

void QwenQsaAttentionDecode::store_paged_kv(
    const at::Tensor &key, const at::Tensor &value, std::int64_t state_slot,
    const at::Tensor &logical_positions) {
  if (kv_pool_) {
    const at::Tensor locations =
        kv_pool_->locations_for_positions(state_slot, logical_positions);
    kv_pool_->store(kv_layer_, locations, key, value);
  } else {
    key_cache_.select(0, state_slot)
        .index_copy_(0, logical_positions.to(at::kLong), key);
    value_cache_.select(0, state_slot)
        .index_copy_(0, logical_positions.to(at::kLong), value);
  }
}

at::Tensor QwenQsaAttentionDecode::gather_paged_key(
    std::int64_t state_slot, const at::Tensor &logical_positions) const {
  if (kv_pool_) {
    return kv_pool_->gather_key(kv_layer_, kv_pool_->locations_for_positions(
                                               state_slot, logical_positions));
  }
  return key_cache_.select(0, state_slot)
      .index_select(0, logical_positions.to(at::kLong));
}

at::Tensor QwenQsaAttentionDecode::gather_paged_value(
    std::int64_t state_slot, const at::Tensor &logical_positions) const {
  if (kv_pool_) {
    return kv_pool_->gather_value(
        kv_layer_,
        kv_pool_->locations_for_positions(state_slot, logical_positions));
  }
  return value_cache_.select(0, state_slot)
      .index_select(0, logical_positions.to(at::kLong));
}

void QwenQsaAttentionDecode::store_graph_kv(
    const at::Tensor &key, const at::Tensor &value,
    const at::Tensor &cache_position, const at::Tensor &state_indices,
    const at::Tensor &physical_locations) {
  const at::Tensor storage_position =
      physical_locations.defined() ? physical_locations
      : kv_pool_
          ? kv_pool_->locations_for_positions(state_indices, cache_position)
          : state_indices.to(at::kLong) * max_sequence_length_ + cache_position;
  if (store_kv_ == nullptr) {
    if (kv_pool_) {
      kv_pool_->store(kv_layer_, storage_position, key, value);
    } else {
      key_cache_.view({-1, config_.head_dim}).index_copy_(0, storage_position, key);
      value_cache_.view({-1, config_.head_dim}).index_copy_(0, storage_position, value);
    }
    return;
  }
  const at::Tensor key_rows = key.view({key.size(0), -1});
  const at::Tensor value_rows = value.view({value.size(0), -1});
  const at::Tensor key_cache_rows =
      kv_pool_ ? key_cache_ : key_cache_.view({-1, config_.head_dim});
  const at::Tensor value_cache_rows =
      kv_pool_ ? value_cache_ : value_cache_.view({-1, config_.head_dim});
  DlView key_view(key_rows);
  DlView value_view(value_rows);
  DlView key_cache_view(key_cache_rows);
  DlView value_cache_view(value_cache_rows);
  DlView position_view(storage_position);
  TvmStreamScope stream(device_);
  tvm::ffi::Function::InvokeExternC(
      nullptr, reinterpret_cast<TVMFFISafeCallType>(store_kv_), key_view.view(),
      value_view.view(), key_cache_view.view(), value_cache_view.view(),
      // store_cache: size_limit, reserved_skip_index (the warp split is the
      // module's kNumThreads template argument).
      position_view.view(), key_cache_rows.size(0), -1);
}

at::Tensor QwenQsaAttentionDecode::gather_graph_key(
    const at::Tensor &state_indices,
    const at::Tensor &logical_positions) const {
  const at::Tensor logical = logical_positions.view({1, -1});
  const at::Tensor locations =
      kv_pool_
          ? kv_pool_->locations_for_positions(state_indices, logical)
          : state_indices.to(at::kLong).unsqueeze(1) * max_sequence_length_ +
                logical;
  const at::Tensor cache =
      kv_pool_ ? key_cache() : key_cache_.view({-1, config_.head_dim});
  return cache.index_select(0, locations.flatten());
}

at::Tensor QwenQsaAttentionDecode::gather_graph_value(
    const at::Tensor &state_indices,
    const at::Tensor &logical_positions) const {
  const at::Tensor logical = logical_positions.view({1, -1});
  const at::Tensor locations =
      kv_pool_
          ? kv_pool_->locations_for_positions(state_indices, logical)
          : state_indices.to(at::kLong).unsqueeze(1) * max_sequence_length_ +
                logical;
  const at::Tensor cache =
      kv_pool_ ? value_cache() : value_cache_.view({-1, config_.head_dim});
  return cache.index_select(0, locations.flatten());
}

void QwenQsaAttentionDecode::reset_state() {
  indexer_->reset_state();
  key_cache_.zero_();
  value_cache_.zero_();
  last_selected_tokens_ = at::Tensor();
  single_sequence_position_ = 0;
  std::fill(state_lengths_.begin(), state_lengths_.end(), 0);
}

void QwenQsaAttentionDecode::prepare_sequence(std::int64_t state_slot,
                                              std::int64_t prefix_length) {
  validate_qsa_restored_prefix(state_slot, state_slots_, prefix_length,
                               max_sequence_length_);
  state_lengths_[static_cast<std::size_t>(state_slot)] = prefix_length;
  indexer_->prepare_sequence(state_slot, prefix_length);
  last_selected_tokens_ = at::Tensor();
  if (state_slots_ == 1 && state_slot == 0) {
    single_sequence_position_ = prefix_length;
  }
}

void QwenQsaAttentionDecode::seed_prefix(const at::Tensor &hidden_states,
                                         const at::Tensor &positions,
                                         std::int64_t state_slot) {
  if (state_slot < 0 || state_slot >= state_slots_ ||
      hidden_states.dim() != 2 || hidden_states.size(1) != config_.hidden_size ||
      !qwen_valid_positions(positions) ||
      positions.size(1) != hidden_states.size(0) ||
      hidden_states.size(0) >= max_sequence_length_) {
    throw std::invalid_argument("invalid QSA attention prefix inputs");
  }
  const QwenPreparedQkv qkv = prepare_.forward(hidden_states, positions);
  const std::int64_t start = state_lengths_.at(state_slot);
  const at::Tensor logical_positions =
      at::arange(start, start + hidden_states.size(0), positions.options());
  store_paged_kv(qkv.key, qkv.value, state_slot, logical_positions);
  indexer_->seed_prefix(hidden_states, positions, state_slot);
  state_lengths_.at(state_slot) += hidden_states.size(0);
  if (state_slots_ == 1 && state_slot == 0) {
    single_sequence_position_ = state_lengths_.at(state_slot);
  }
}

at::Tensor
QwenQsaAttentionDecode::forward_prefill(const at::Tensor &hidden_states,
                                        const at::Tensor &positions,
                                        std::int64_t state_slot) {
  const std::int64_t tokens = hidden_states.size(0);
  if (state_slot < 0 || state_slot >= state_slots_ ||
      hidden_states.dim() != 2 || tokens <= 0 ||
      hidden_states.size(1) != config_.hidden_size || hidden_states.device() != device_ ||
      hidden_states.scalar_type() != at::kBFloat16 || !qwen_valid_positions(positions) || positions.size(1) != tokens ||
      positions.device() != device_ || positions.scalar_type() != at::kLong ||
      tokens >= max_sequence_length_) {
    throw std::invalid_argument("invalid QSA attention prefill inputs");
  }
  const std::int64_t prefix_tokens = state_lengths_.at(state_slot);
  const std::int64_t total_tokens = prefix_tokens + tokens;
  if (total_tokens >= max_sequence_length_) {
    throw std::out_of_range("QSA prefill chunk leaves no room for decode");
  }
  const QwenPreparedQkv qkv = prepare_.forward(hidden_states, positions);
  const at::Tensor logical_positions =
      at::arange(prefix_tokens, total_tokens, positions.options());
  store_paged_kv(qkv.key, qkv.value, state_slot, logical_positions);
  indexer_->seed_prefix(hidden_states, positions, state_slot);
  state_lengths_.at(state_slot) = total_tokens;
  if (state_slots_ == 1 && state_slot == 0) {
    single_sequence_position_ = total_tokens;
  }

  QsaForwardArgs args;
  args.core = this;
  args.kind = QsaForwardArgs::Kind::SinglePrefill;
  args.positions = positions;
  args.state_slot = state_slot;
  args.prefix_tokens = prefix_tokens;
  args.total_tokens = total_tokens;
  args.gate = qkv.gate;
  auto attended = dispatch_attention(qkv, args);

  return o_proj_->forward(attended.to(hidden_states.scalar_type()).flatten(1));
}

at::Tensor QwenQsaAttentionDecode::forward_prefill_packed(
    const at::Tensor &hidden_states, const at::Tensor &positions,
    const std::vector<std::int32_t> &start_locs,
    const std::vector<std::int32_t> &sequence_lens,
    const std::vector<std::int64_t> &state_slots,
    std::int64_t num_prefill_sequences) {
  const std::int64_t tokens = hidden_states.size(0);
  const std::int64_t batch = sequence_lens.size();
  if (batch <= 0 || start_locs.size() != sequence_lens.size() ||
      state_slots.size() != sequence_lens.size() || hidden_states.dim() != 2 ||
      tokens <= 0 || hidden_states.size(1) != config_.hidden_size ||
      hidden_states.device() != device_ ||
      hidden_states.scalar_type() != at::kBFloat16 || !qwen_valid_positions(positions) || positions.size(1) != tokens ||
      positions.device() != device_ || positions.scalar_type() != at::kLong) {
    throw std::invalid_argument("invalid packed QSA attention prefill inputs");
  }
  if (!indexer_->packed_prefill_available() || !sparse_prefill_available_) {
    throw std::runtime_error(
        "packed QSA prefill requires the QSA indexer AOT module and tensor "
        "parallel size 2");
  }
  if (num_prefill_sequences < 0) {
    num_prefill_sequences = batch;
  }
  if (num_prefill_sequences <= 0 || num_prefill_sequences > batch) {
    throw std::invalid_argument(
        "packed QSA prefill sequence boundary is invalid");
  }
  if (num_prefill_sequences < batch) {
    const std::int64_t prefill_tokens =
        start_locs[static_cast<std::size_t>(num_prefill_sequences)];
    if (prefill_tokens <= 0 || prefill_tokens >= tokens) {
      throw std::invalid_argument("mixed QSA packed token boundary is invalid");
    }
    for (std::int64_t sequence = num_prefill_sequences; sequence < batch;
         ++sequence) {
      if (sequence_lens[static_cast<std::size_t>(sequence)] != 1 ||
          start_locs[static_cast<std::size_t>(sequence)] !=
              prefill_tokens + sequence - num_prefill_sequences) {
        throw std::invalid_argument(
            "mixed QSA decode rows must be trailing one-token segments");
      }
    }
    const auto first_end = static_cast<std::size_t>(num_prefill_sequences);
    const std::vector<std::int32_t> prefill_starts(
        start_locs.begin(), start_locs.begin() + first_end);
    const std::vector<std::int32_t> prefill_lens(
        sequence_lens.begin(), sequence_lens.begin() + first_end);
    const std::vector<std::int64_t> prefill_slots(
        state_slots.begin(), state_slots.begin() + first_end);
    const at::Tensor prefill_output = forward_prefill_packed(
        hidden_states.narrow(0, 0, prefill_tokens),
        positions.narrow(1, 0, prefill_tokens), prefill_starts, prefill_lens,
        prefill_slots, num_prefill_sequences);
    const at::Tensor prefill_selected = last_selected_tokens_;

    const std::int64_t decode_rows = batch - num_prefill_sequences;
    const std::vector<std::int64_t> decode_slot_values(
        state_slots.begin() + first_end, state_slots.end());
    const at::Tensor decode_states =
        host_tensor(std::vector<std::int32_t>(decode_slot_values.begin(),
                                                   decode_slot_values.end()),
                    at::kInt, device_);
    const at::Tensor decode_output = forward(
        hidden_states.narrow(0, prefill_tokens, decode_rows),
        positions.narrow(1, prefill_tokens, decode_rows), decode_states);
    last_selected_tokens_ =
        at::cat({prefill_selected, last_selected_tokens_}, 0);
    return at::cat({prefill_output, decode_output}, 0);
  }

  const QwenPreparedQkv qkv = prepare_.forward(hidden_states, positions);
  last_selected_tokens_ = indexer_->forward_prefill_packed(
      hidden_states, positions, start_locs, sequence_lens, state_slots);
  QsaForwardArgs args;
  args.core = this;
  args.kind = QsaForwardArgs::Kind::PackedPrefill;
  args.positions = positions;
  args.start_locs = &start_locs;
  args.sequence_lens = &sequence_lens;
  args.state_slots = &state_slots;
  args.selected_tokens = last_selected_tokens_;
  auto attended = dispatch_attention(qkv, args);
  const auto gates = qkv.gate.view({tokens, local_query_heads_, config_.head_dim});
  const auto cu_stream = reinterpret_cast<CUstream>(
      c10::cuda::getCurrentCUDAStream(device_.index()).stream());
  if (sigmoid_mul_available_) {
    launch_fused_sigmoid_mul(*kernels_, attended, gates, tokens, cu_stream);
  } else {
    attended = attended.to(at::kFloat) * at::sigmoid(gates.to(at::kFloat));
  }
  if (debug_tensor_dump_enabled())
    debug_tensor_dump(dump_prefix_ + "attn", attended.flatten(1));
  return o_proj_->forward(attended.to(at::kBFloat16).flatten(1));
}

at::Tensor QwenQsaAttentionDecode::attend_prefill_packed(
    const QwenPreparedQkv &qkv, const at::Tensor &positions,
    const std::vector<std::int32_t> &start_locs,
    const std::vector<std::int32_t> &sequence_lens,
    const std::vector<std::int64_t> &state_slots,
    const at::Tensor &selected_tokens, QsaExtendPlan* plan) {
  const auto tokens = qkv.query.size(0);
  const std::int64_t batch = sequence_lens.size();
  std::int64_t cursor = 0;
  std::int64_t total_kv_tokens = 0;
  std::int64_t max_query_tokens = 0;
  bool has_prefix = false;
  std::vector<bool> seen(static_cast<std::size_t>(state_slots_), false);
  std::vector<std::int32_t> total_sequence_lens(batch);
  std::vector<std::int64_t> cu_query_values(static_cast<std::size_t>(batch + 1),
                                            0);
  std::vector<std::int64_t> cu_key_values(static_cast<std::size_t>(batch + 1),
                                          0);
  for (std::int64_t sequence = 0; sequence < batch; ++sequence) {
    const std::int64_t slot = state_slots[sequence];
    const std::int64_t count = sequence_lens[sequence];
    if (start_locs[sequence] != cursor || count <= 0 || slot < 0 ||
        slot >= state_slots_ || seen[static_cast<std::size_t>(slot)]) {
      throw std::invalid_argument(
          "packed QSA metadata must be gap-free with unique state slots");
    }
    seen[static_cast<std::size_t>(slot)] = true;
    const std::int64_t prefix = state_lengths_.at(slot);
    const std::int64_t total = prefix + count;
    if (prefix < 0 || total >= max_sequence_length_) {
      throw std::out_of_range("packed QSA prefill must fit the cache");
    }
    if (total > std::numeric_limits<std::int32_t>::max() ||
        cursor + count > std::numeric_limits<std::int32_t>::max() ||
        total_kv_tokens + total > std::numeric_limits<std::int32_t>::max()) {
      throw std::out_of_range("packed QSA prefill exceeds int32 kernel ABI");
    }
    has_prefix = has_prefix || prefix > 0;
    total_sequence_lens[sequence] = static_cast<std::int32_t>(total);
    cursor += count;
    total_kv_tokens += total;
    max_query_tokens = std::max(max_query_tokens, count);
    cu_query_values[sequence + 1] = cursor;
    cu_key_values[sequence + 1] = total_kv_tokens;
  }
  if (cursor != tokens) {
    throw std::invalid_argument(
        "packed QSA ranges must cover every request-major token row");
  }
  if (has_prefix && !sparse_chunk_prefill_available_) {
    throw std::runtime_error(
        "packed chunked QSA prefill runs the sparse GQA chunk-prefill "
        "kernel, which needs the QSA indexer AOT module and tensor parallel "
        "size 2");
  }

  if (plan) {
    std::vector<std::int64_t> prefixes;
    for (std::size_t i = 0; i < sequence_lens.size(); ++i)
      prefixes.push_back(total_sequence_lens[i] - sequence_lens[i]);
    plan->validate_sequences(sequence_lens, state_slots, prefixes);
  }

  const auto int_options = at::TensorOptions().device(device_).dtype(at::kInt);
  const auto long_options =
      at::TensorOptions().device(device_).dtype(at::kLong);
  const at::Tensor query_lengths = (plan ? plan->lengths : host_tensor(sequence_lens, at::kInt, device_));
  const at::Tensor slot_tensor = (plan ? plan->slots_int : host_tensor(std::vector<std::int32_t>(state_slots.begin(), state_slots.end()),
                                          at::kInt, device_));
  const at::Tensor query_sequence_ids = at::repeat_interleave(
      at::arange(batch, int_options), query_lengths.to(at::kLong), 0, tokens);
  const at::Tensor row_state_indices =
      slot_tensor.index_select(0, query_sequence_ids.to(at::kLong));

  // Full-attention projection, KV commit, and index projection each see all
  // packed rows exactly once. The position row is already request-relative.
  store_graph_kv(qkv.key, qkv.value, qwen_sequence_positions(positions), row_state_indices);

  const at::Tensor queries =
      qkv.query.view({tokens, local_query_heads_, config_.head_dim}).contiguous();
  const at::Tensor cu_query = (plan ? plan->cu_query : host_tensor(cu_query_values, at::kLong, device_));
  at::Tensor keys;
  at::Tensor values;
  at::Tensor cu_key;
  at::Tensor kv_lengths;
  if (!has_prefix) {
    keys = qkv.key.view({tokens, local_kv_heads_, config_.head_dim}).contiguous();
    values = qkv.value.view({tokens, local_kv_heads_, config_.head_dim}).contiguous();
  } else {
    const at::Tensor total_lengths =
        (plan ? plan->total_lengths : host_tensor(total_sequence_lens, at::kInt, device_));
    cu_key = (plan ? plan->cu_key : host_tensor(cu_key_values, at::kLong, device_));
    kv_lengths = total_lengths;
    const at::Tensor key_sequence_ids =
        at::repeat_interleave(at::arange(batch, int_options),
                              total_lengths.to(at::kLong), 0, total_kv_tokens);
    const at::Tensor packed_key_starts =
        at::repeat_interleave(cu_key.narrow(0, 0, batch).to(at::kLong),
                              total_lengths.to(at::kLong), 0, total_kv_tokens);
    const at::Tensor logical_key_positions =
        at::arange(total_kv_tokens, long_options) - packed_key_starts;
    const at::Tensor key_state_indices =
        slot_tensor.index_select(0, key_sequence_ids.to(at::kLong));
    const at::Tensor locations =
        kv_pool_ ? kv_pool_->locations_for_positions(key_state_indices,
                                                     logical_key_positions)
                 : key_state_indices.to(at::kLong) * max_sequence_length_ +
                       logical_key_positions;
    const at::Tensor flat_key_cache =
        kv_pool_ ? key_cache() : key_cache_.view({-1, config_.head_dim});
    const at::Tensor flat_value_cache =
        kv_pool_ ? value_cache() : value_cache_.view({-1, config_.head_dim});
    keys = flat_key_cache.index_select(0, locations.to(at::kLong))
               .view({total_kv_tokens, local_kv_heads_, config_.head_dim});
    values = flat_value_cache.index_select(0, locations.to(at::kLong))
                 .view({total_kv_tokens, local_kv_heads_, config_.head_dim});
  }

  at::Tensor attended = at::empty_like(queries);
  const float scale = 1.0F / std::sqrt(static_cast<float>(config_.head_dim));
  const auto stream = c10::cuda::getCurrentCUDAStream(device_.index());
  const auto cu_stream = reinterpret_cast<CUstream>(stream.stream());
  // _sparse_gqa_prefill derives request identity from cu_query and its
  // second grid dimension; all token indices remain request-relative. The
  // chunk kernel independently indexes cu_query/cu_key/kv_lengths by
  // program_id(1), so mixed prefix lengths share one launch safely.
  launch_sparse_gqa_prefill(*kernels_, queries, keys, values, attended,
                            selected_tokens, cu_query,
                            has_prefix ? cu_key : at::Tensor(),
                            has_prefix ? kv_lengths : at::Tensor(), scale,
                            static_cast<std::uint32_t>(max_query_tokens),
                            static_cast<std::uint32_t>(batch), cu_stream);

  for (std::int64_t sequence = 0; sequence < batch; ++sequence) {
    state_lengths_.at(state_slots[sequence]) = total_sequence_lens[sequence];
  }
  if (state_slots_ == 1 && state_slots.front() == 0) {
    single_sequence_position_ = total_sequence_lens.front();
  }
  return attended;
}

at::Tensor QwenQsaAttentionDecode::forward_breakable_prefill(
    const at::Tensor &hidden, const at::Tensor &positions,
    const QwenPrefillBatch &batch, std::size_t rank) {
  const auto padded = hidden.size(0);
  at::Tensor bridge;
  if (!prefill_topk_bridges_.empty() && prefill_topk_bridges_.back().size(0) >= padded)
    bridge = prefill_topk_bridges_.back().narrow(0, 0, padded);
  // The breakable QSA indexer: first warmup allocates the largest bridge,
  // subsequent buckets share it. Replays read the current holder.
  BreakableCudaGraph::eager({hidden, positions},
      [this, &batch, rank, padded, bridge](const auto &in) {
    const auto n = batch.num_tokens;
    const auto topk = indexer_->forward_prefill_packed(
        in[0].narrow(0, 0, n), in[1].narrow(1, 0, n),
        batch.metadata.start_locs, batch.metadata.sequence_lens,
        batch.metadata.state_slots, &batch.qsa_extend_plans.at(rank));
    auto output = bridge;
    if (!output.defined()) {
      output = at::empty({padded, topk.size(1)}, topk.options());
      prefill_topk_bridges_.push_back(output);
    }
    output.zero_();
    output.narrow(0, 0, n).copy_(topk);
    last_selected_tokens_ = output.narrow(0, 0, n);
    return BreakableCudaGraph::Tensors{};
  });
  if (!bridge.defined()) bridge = prefill_topk_bridges_.back().narrow(0, 0, padded);
  const auto qkv = prepare_.forward(hidden, positions);
  auto attended = at::empty({padded, local_query_heads_, config_.head_dim}, hidden.options());
  BreakableCudaGraph::eager({qkv.query, qkv.key, qkv.value, bridge, attended},
      [this, &batch, rank](const auto &in) {
    const auto n = batch.num_tokens;
    const QwenPreparedQkv live{in[0].narrow(0, 0, n), in[1].narrow(0, 0, n),
                               in[2].narrow(0, 0, n), {}};
    QsaForwardArgs args;
    args.core = this;
    args.kind = QsaForwardArgs::Kind::PackedPrefill;
    args.extend_plan = &batch.qsa_extend_plans.at(rank);
    args.positions = batch.positions.at(rank);
    args.start_locs = &batch.metadata.start_locs;
    args.sequence_lens = &batch.metadata.sequence_lens;
    args.state_slots = &batch.metadata.state_slots;
    args.selected_tokens = in[3].narrow(0, 0, n);
    const auto result = dispatch_attention(live, args);
    in[4].zero_();
    in[4].narrow(0, 0, n).copy_(result);
    return BreakableCudaGraph::Tensors{};
  });
  const auto gates = qkv.gate.view({padded, local_query_heads_, config_.head_dim});
  if (!sigmoid_mul_available_)
    throw std::runtime_error("breakable QSA prefill requires the fused gate kernel");
  launch_fused_sigmoid_mul(*kernels_, attended, gates, padded,
      reinterpret_cast<CUstream>(c10::cuda::getCurrentCUDAStream(device_.index()).stream()));
  return o_proj_->forward(attended.flatten(1));
}

at::Tensor QwenQsaAttentionDecode::forward(
    const at::Tensor &hidden_states, const at::Tensor &positions,
    const at::Tensor &state_indices,
    const QwenQsaDecodeGraphMetadata *graph_metadata,
    const at::Tensor &reused_selected_tokens, ForwardMode forward_mode) {
  if (hidden_states.dim() != 2 || hidden_states.size(1) != config_.hidden_size ||
      !qwen_valid_positions(positions) ||
      positions.size(1) != hidden_states.size(0) || state_indices.dim() != 1 ||
      state_indices.size(0) != hidden_states.size(0) ||
      state_indices.scalar_type() != at::kInt) {
    throw std::invalid_argument("invalid QSA attention decode inputs");
  }
  // The graph runner's warm-up and capture both take the graph paths.
  const bool capture_active = get_is_capture_mode();
  const bool graph_capture = capture_active && (hidden_states.size(0) == 1 ||
                                                graph_metadata != nullptr);
  if (reused_selected_tokens.defined() &&
      (reused_selected_tokens.dim() != 2 ||
       reused_selected_tokens.size(0) != hidden_states.size(0) ||
       reused_selected_tokens.scalar_type() != at::kInt ||
       reused_selected_tokens.device() != device_)) {
    throw std::invalid_argument("invalid reused QSA sparse indices");
  }
  std::unique_ptr<QwenQsaDecodeGraphMetadata> local_graph_metadata;
  if (graph_capture && graph_metadata == nullptr) {
    local_graph_metadata = std::make_unique<QwenQsaDecodeGraphMetadata>(
        make_qsa_decode_graph_metadata(positions));
    graph_metadata = local_graph_metadata.get();
  }
  QwenPreparedQkv qkv;
  if (reused_selected_tokens.defined()) {
    qkv = prepare_.forward(hidden_states, positions);
    last_selected_tokens_ = reused_selected_tokens;
  } else if (capture_active && indexer_stream_) {
    // During capture the QSA indexer reads the attention input on an alternate
    // stream while the main stream projects Q/K/V/gate.
    // The event edges are captured into the graph and the join occurs only
    // before sparse attention consumes the selected token indices.
    const auto main_stream = c10::cuda::getCurrentCUDAStream(device_.index());
    check_cuda(cudaEventRecord(indexer_input_ready_, main_stream.stream()),
               "cudaEventRecord(QSA indexer input ready)");
    check_cuda(
        cudaStreamWaitEvent(indexer_stream_->stream(), indexer_input_ready_, 0),
        "cudaStreamWaitEvent(QSA indexer fork)");
    {
      c10::cuda::CUDAStreamGuard indexer_guard(*indexer_stream_);
      last_selected_tokens_ =
          graph_capture
              ? indexer_->select_decode_graph(hidden_states, positions,
                                              state_indices, *graph_metadata)
              : indexer_->select_decode(hidden_states, positions,
                                        state_indices);
      check_cuda(cudaEventRecord(indexer_done_, indexer_stream_->stream()),
                 "cudaEventRecord(QSA indexer done)");
    }
    qkv = prepare_.forward(hidden_states, positions);
    check_cuda(cudaStreamWaitEvent(main_stream.stream(), indexer_done_, 0),
               "cudaStreamWaitEvent(QSA indexer join)");
  } else {
    qkv = prepare_.forward(hidden_states, positions);
    last_selected_tokens_ =
        indexer_->select_decode(hidden_states, positions, state_indices);
  }
  QsaForwardArgs args;
  args.core = this;
  args.positions = positions;
  args.request_indices = state_indices;
  args.graph_metadata = graph_capture ? graph_metadata : nullptr;
  args.forward_mode = forward_mode;
  args.gate = qkv.gate;
  auto attended = dispatch_attention(qkv, args);
  return o_proj_->forward(attended);
}

at::Tensor QsaAttnBackend::forward_decode(
    const at::Tensor& q, const at::Tensor& k, const at::Tensor& v,
    const RadixAttention&, ForwardBatch&, bool save, const AttentionForwardArgs* input) {
  const auto* args = dynamic_cast<const QsaForwardArgs*>(input);
  if (!args || !args->core || args->kind != QsaForwardArgs::Kind::Decode || !save)
    throw std::invalid_argument("invalid QSA decode arguments");
  auto& core = *args->core;
  const QwenPreparedQkv qkv{q, k.flatten(1), v.flatten(1), args->gate};
  const auto& positions = args->positions;
  const auto& state_indices = args->request_indices;
  const auto* graph_metadata = args->graph_metadata;
  const bool graph_capture = graph_metadata != nullptr;
  const at::Tensor queries =
      qkv.query.view({q.size(0), core.local_query_heads_, core.config_.head_dim});
  const at::Tensor gates =
      qkv.gate.view({q.size(0), core.local_query_heads_, core.config_.head_dim});
  if (graph_capture) {
    const at::Tensor &cache_position = graph_metadata->logical_positions;
    core.store_graph_kv(qkv.key, qkv.value, cache_position, state_indices,
                   graph_metadata->kv_cache_locations);
    // Paged attention for every batch size whose metadata comes from
    // QwenQsaGraphMetadataBuilder; the LibTorch singleton metadata keeps the
    // path below.
    if (q.size(0) > 1 ||
        graph_metadata->compressed_page_table.defined()) {
      const std::int64_t rows = q.size(0);
      if (core.split_k_decode_) {
        const auto stream = c10::cuda::getCurrentCUDAStream(core.device_.index());
        const auto cu_stream = reinterpret_cast<CUstream>(stream.stream());
        const at::Tensor valid_counts = core.batch_valid_counts_.narrow(0, 0, rows);
        launch_fa2_valid_counts(*core.kernels_, graph_metadata->sequence_lengths,
                                core.last_selected_tokens_, valid_counts, rows, cu_stream);
        const at::Tensor attended = core.run_split_k_decode(
            queries, gates, state_indices, graph_metadata->sequence_lengths, valid_counts, rows,
            cu_stream);
        debug_tensor_dump(core.dump_prefix_ + "attn", attended);
        return attended.flatten(1);
      }
      if (!core.compact_kv_available_ || core.fa4_forward_ == nullptr) {
        throw std::runtime_error(
            "the QSA target-verify graph needs the QSA indexer AOT module "
            "(compact KV) and FlashAttention-4 (tensor parallel size 2)");
      }
      at::Tensor packed_key =
          core.batch_packed_key_.narrow(0, 0, rows * core.selected_token_capacity_);
      at::Tensor packed_value =
          core.batch_packed_value_.narrow(0, 0, rows * core.selected_token_capacity_);
      // Per-layer valid counts and their prefix sum give cu_seqlens_k, and
      // _compact_kv fills exactly those rows of uninitialized scratch, so FA4
      // never reads the tail. The workspace is zeroed once at construction and
      // only ever holds finite values.
      const at::Tensor cu_query = core.batch_cu_query_.narrow(0, 0, rows + 1);
      at::Tensor cu_key = core.batch_cu_key_.narrow(0, 0, rows + 1);
      const auto stream = c10::cuda::getCurrentCUDAStream(core.device_.index());
      const auto cu_stream = reinterpret_cast<CUstream>(stream.stream());
      at::Tensor valid_counts = core.batch_valid_counts_.narrow(0, 0, rows);
      launch_fa2_valid_counts(*core.kernels_, graph_metadata->sequence_lengths,
                              core.last_selected_tokens_, valid_counts, rows,
                              cu_stream);
      launch_fa2_prefix_sum(*core.kernels_, valid_counts, cu_key, rows, cu_stream);
      launch_compact_kv(*core.kernels_, core.key_cache(), core.value_cache(),
                        core.graph_req_to_token_source_, state_indices,
                        core.last_selected_tokens_, graph_metadata->sequence_lengths,
                        cu_key, packed_key, packed_value, rows,
                        core.local_kv_heads_, cu_stream);

      at::Tensor attended = at::empty_like(queries);
      core.run_fa4_decode(queries, packed_key, packed_value, attended, cu_query, cu_key,
                     rows);
      debug_tensor_dump(core.dump_prefix_ + "attn", attended);
      if (core.sigmoid_mul_available_) {
        launch_fused_sigmoid_mul(*core.kernels_, attended, gates, rows, cu_stream);
      } else {
        attended = attended.to(at::kFloat) * at::sigmoid(gates.to(at::kFloat));
      }
      return attended.to(at::kBFloat16).flatten(1);
    }
    at::Tensor attended;
    if (core.split_k_decode_) {
      const auto stream = c10::cuda::getCurrentCUDAStream(core.device_.index());
      const auto cu_stream = reinterpret_cast<CUstream>(stream.stream());
      core.graph_valid_counts_ = core.batch_valid_counts_.narrow(0, 0, 1);
      launch_fa2_valid_counts(*core.kernels_, graph_metadata->sequence_lengths,
                              core.last_selected_tokens_, core.graph_valid_counts_, 1,
                              cu_stream);
      attended = core.run_split_k_decode(queries, gates, state_indices,
                                         graph_metadata->sequence_lengths,
                                         core.graph_valid_counts_, 1, cu_stream);
      debug_tensor_dump(core.dump_prefix_ + "attn", attended);
      return attended.flatten().unsqueeze(0);
    }
    if (core.compact_kv_available_) {
      // Frozen MTP selections can retain a partial compression group across a
      // boundary. Count the actual selected columns; the position-derived count
      // describes a newly computed selection.
      core.graph_valid_counts_ = core.batch_valid_counts_.narrow(0, 0, 1);
      const at::Tensor cu_key = core.batch_cu_key_.narrow(0, 0, 2);
      const auto stream = c10::cuda::getCurrentCUDAStream(core.device_.index());
      const auto cu_stream = reinterpret_cast<CUstream>(stream.stream());
      launch_fa2_valid_counts(*core.kernels_, graph_metadata->sequence_lengths,
                              core.last_selected_tokens_, core.graph_valid_counts_,
                              1, cu_stream);
      launch_fa2_prefix_sum(*core.kernels_, core.graph_valid_counts_, cu_key,
                           1, cu_stream);

      // Mirror the scheduler's authoritative direct logical slot into one
      // private staging row of the fixed-stride token table; compact-kv
      // always reads staging row 0. This avoids allocating and writing a
      // table-stride row for every slot.
      const at::Tensor selected_state = state_indices.to(at::kLong);
      core.graph_req_to_token_.narrow(1, 0, core.max_sequence_length_)
          .copy_(core.graph_req_to_token_source_.index_select(0, selected_state)
                     .narrow(1, 0, core.max_sequence_length_));
      launch_compact_kv(*core.kernels_, core.key_cache(), core.value_cache(),
                        core.graph_req_to_token_, core.graph_req_indices_,
                        core.last_selected_tokens_, graph_metadata->sequence_lengths,
                        cu_key, core.graph_packed_key_, core.graph_packed_value_,
                        1, core.local_kv_heads_, cu_stream);
      if (core.fa4_forward_ != nullptr) {
        attended = at::empty_like(queries);
        core.run_fa4_decode(queries, core.graph_packed_key_, core.graph_packed_value_, attended,
                       core.graph_cu_query_, cu_key, 1);
      } else if (core.flash_attention_) {
        attended = core.flash_attention_->varlen(
            queries, core.graph_packed_key_, core.graph_packed_value_, core.graph_cu_query_,
            core.graph_cu_key_, 1, core.selected_token_capacity_,
            1.0 / std::sqrt(static_cast<double>(core.config_.head_dim)),
            core.graph_valid_counts_);
      } else {
        attended = attend_packed_reference(
            queries, core.graph_packed_key_, core.graph_packed_value_,
            core.graph_valid_counts_, core.selected_token_capacity_);
      }
    } else {
      const at::Tensor selected =
          core.last_selected_tokens_.select(0, 0).clamp_min(0).to(at::kLong);
      const at::Tensor keys = core.gather_graph_key(state_indices, selected);
      const at::Tensor values = core.gather_graph_value(state_indices, selected);
      if (core.flash_attention_) {
        attended = core.flash_attention_->varlen(
            queries, keys.unsqueeze(1), values.unsqueeze(1), core.graph_cu_query_,
            core.graph_cu_key_, 1, core.selected_token_capacity_,
            1.0 / std::sqrt(static_cast<double>(core.config_.head_dim)),
            core.indexer_->last_valid_tokens());
      } else {
        attended = attend_packed_reference(
            queries, keys.unsqueeze(1), values.unsqueeze(1),
            core.indexer_->last_valid_tokens(), core.selected_token_capacity_);
      }
    }
    attended = attended.select(0, 0);
    debug_tensor_dump(core.dump_prefix_ + "attn", attended);
    if (core.sigmoid_mul_available_) {
      const auto stream = c10::cuda::getCurrentCUDAStream(core.device_.index());
      launch_fused_sigmoid_mul(*core.kernels_, attended, gates, 1,
                               reinterpret_cast<CUstream>(stream.stream()));
    } else {
      attended = attended.to(at::kFloat) *
                 at::sigmoid(gates.select(0, 0).to(at::kFloat));
    }
    return attended.to(at::kBFloat16).flatten().unsqueeze(0);
  }
  if (q.size(0) == 1 && core.state_slots_ == 1) {
    const std::int64_t position = core.single_sequence_position_++;
    if (position < 0 || position >= core.max_sequence_length_) {
      throw std::out_of_range("QSA single-sequence cache position is invalid");
    }
    const at::Tensor logical_position = at::full(
        {1}, position, at::TensorOptions().device(core.device_).dtype(at::kLong));
    core.store_paged_kv(qkv.key, qkv.value, 0, logical_position);
    const std::int64_t compressed_length = (position + 1) / 4;
    const std::int64_t valid =
        std::min<std::int64_t>(512, compressed_length) * 4 +
        (position + 1 - compressed_length * 4);
    const at::Tensor selected =
        core.last_selected_tokens_.select(0, 0).narrow(0, 0, valid).to(at::kLong);
    const at::Tensor keys = core.gather_paged_key(0, selected);
    const at::Tensor values = core.gather_paged_value(0, selected);
    at::Tensor attended;
    if (core.flash_attention_) {
      const at::Tensor cu_query =
          at::tensor(std::vector<std::int32_t>{0, 1},
                     at::TensorOptions().device(core.device_).dtype(at::kInt));
      const at::Tensor cu_key = at::tensor(
          std::vector<std::int32_t>{0, static_cast<std::int32_t>(valid)},
          at::TensorOptions().device(core.device_).dtype(at::kInt));
      attended = core.flash_attention_->varlen(
          queries, keys.unsqueeze(1), values.unsqueeze(1), cu_query, cu_key, 1,
          valid, 1.0 / std::sqrt(static_cast<double>(core.config_.head_dim)));
      attended = attended.select(0, 0).to(at::kFloat) *
                 at::sigmoid(gates.select(0, 0).to(at::kFloat));
    } else {
      const at::Tensor scores =
          at::matmul(queries.select(0, 0).to(at::kFloat),
                     keys.to(at::kFloat).transpose(0, 1)) /
          std::sqrt(static_cast<double>(core.config_.head_dim));
      const at::Tensor probabilities = at::softmax(scores, -1);
      attended = at::matmul(probabilities, values.to(at::kFloat)) *
                 at::sigmoid(gates.select(0, 0).to(at::kFloat));
    }
    return attended.to(at::kBFloat16).flatten().unsqueeze(0);
  }
  const std::int64_t batch = q.size(0);
  if (batch > core.row_capacity_ || batch > kBatchPrefixCapacity) {
    throw std::out_of_range("QSA eager batch exceeds fixed decode capacity");
  }
  if (!core.compact_kv_available_) {
    throw std::runtime_error(
        "batched QSA decode requires the QSA indexer AOT module");
  }

  const at::Tensor logical_positions = qwen_sequence_positions(positions);
  core.store_graph_kv(qkv.key, qkv.value, logical_positions, state_indices);
  at::Tensor sequence_lengths = core.batch_sequence_lengths_.narrow(0, 0, batch);
  sequence_lengths.copy_((logical_positions + 1).to(at::kInt));
  at::Tensor valid_counts = core.batch_valid_counts_.narrow(0, 0, batch);
  if (core.split_k_decode_) {
    const auto stream = c10::cuda::getCurrentCUDAStream(core.device_.index());
    const auto cu_stream = reinterpret_cast<CUstream>(stream.stream());
    launch_fa2_valid_counts(*core.kernels_, sequence_lengths, core.last_selected_tokens_,
                            valid_counts, batch, cu_stream);
    const at::Tensor attended = core.run_split_k_decode(
        queries, gates, state_indices, sequence_lengths, valid_counts, batch, cu_stream);
    debug_tensor_dump(core.dump_prefix_ + "attn", attended);
    return attended.flatten(1);
  }
  at::Tensor cu_key = core.batch_cu_key_.narrow(0, 0, batch + 1);
  const at::Tensor cu_query = core.batch_cu_query_.narrow(0, 0, batch + 1);
  at::Tensor packed_key =
      core.batch_packed_key_.narrow(0, 0, batch * core.selected_token_capacity_);
  at::Tensor packed_value =
      core.batch_packed_value_.narrow(0, 0, batch * core.selected_token_capacity_);
  // No reset: cu_seqlens_k bounds FA4 to the compacted rows, and the workspace
  // (zeroed at construction) only ever holds finite values.

  const auto stream = c10::cuda::getCurrentCUDAStream(core.device_.index());
  const auto cu_stream = reinterpret_cast<CUstream>(stream.stream());
  // qwen_sparse_fa2_cu_seqlens_triton, then
  // qwen_sparse_kv_extraction_compact_triton.
  launch_fa2_valid_counts(*core.kernels_, sequence_lengths, core.last_selected_tokens_,
                          valid_counts, batch, cu_stream);
  launch_fa2_prefix_sum(*core.kernels_, valid_counts, cu_key, batch, cu_stream);
  launch_compact_kv(*core.kernels_, core.key_cache(), core.value_cache(),
                    core.graph_req_to_token_source_, state_indices,
                    core.last_selected_tokens_, sequence_lengths, cu_key, packed_key,
                    packed_value, batch, core.local_kv_heads_, cu_stream);

  at::Tensor attended;
  if (core.fa4_forward_ != nullptr) {
    attended = at::empty_like(queries);
    core.run_fa4_decode(queries, packed_key, packed_value, attended, cu_query, cu_key,
                   batch);
  } else if (core.flash_attention_) {
    attended = core.flash_attention_->varlen(
        queries, packed_key, packed_value, cu_query, cu_key, 1,
        core.selected_token_capacity_, 1.0 / std::sqrt(static_cast<double>(core.config_.head_dim)));
  } else {
    attended = attend_packed_reference(queries, packed_key, packed_value,
                                       valid_counts, core.selected_token_capacity_);
  }
  debug_tensor_dump(core.dump_prefix_ + "attn", attended);
  if (core.sigmoid_mul_available_) {
    launch_fused_sigmoid_mul(*core.kernels_, attended, gates, batch, cu_stream);
  } else {
    attended = attended.to(at::kFloat) * at::sigmoid(gates.to(at::kFloat));
  }
  return attended.to(at::kBFloat16).flatten(1);
}

at::Tensor QsaAttnBackend::forward_extend(
    const at::Tensor& q, const at::Tensor& k, const at::Tensor& v,
    const RadixAttention& layer, ForwardBatch& batch, bool save, const AttentionForwardArgs* input) {
  const auto* args = dynamic_cast<const QsaForwardArgs*>(input);
  if (!args || !args->core || !save)
    throw std::invalid_argument("invalid QSA extend arguments");
  if (args->kind == QsaForwardArgs::Kind::Decode) {
    if (!is_target_verify(batch.forward_mode) && !is_draft_extend_v2(batch.forward_mode))
      throw std::invalid_argument("QSA paged extend requires verify or draft extend");
    return forward_decode(q, k, v, layer, batch, save, input);
  }
  auto& core = *args->core;
  // The existing single-sequence reference uses the original flattened KV.
  const QwenPreparedQkv qkv{q, k.flatten(1), v.flatten(1), args->gate};
  const auto& positions = args->positions;
  if (args->kind == QsaForwardArgs::Kind::PackedPrefill) {
    if (!args->start_locs || !args->sequence_lens || !args->state_slots)
      throw std::invalid_argument("missing QSA packed metadata");
    return core.attend_prefill_packed(qkv, positions, *args->start_locs,
        *args->sequence_lens, *args->state_slots, args->selected_tokens, args->extend_plan);
  }
  if (args->kind != QsaForwardArgs::Kind::SinglePrefill)
    throw std::invalid_argument("invalid QSA prefill operation");
  const auto tokens = q.size(0);
  const auto state_slot = args->state_slot;
  const auto prefix_tokens = args->prefix_tokens;
  const auto total_tokens = args->total_tokens;
  const at::Tensor queries =
      qkv.query.view({tokens, core.local_query_heads_, core.config_.head_dim}).contiguous();
  const at::Tensor gates =
      qkv.gate.view({tokens, core.local_query_heads_, core.config_.head_dim});
  at::Tensor attended;
  if (prefix_tokens > 0 && !core.sparse_chunk_prefill_available_) {
    throw std::runtime_error(
        "chunked QSA prefill runs the sparse GQA chunk-prefill kernel, "
        "which needs the QSA indexer AOT module and tensor parallel size 2");
  }
  if (core.sparse_prefill_available_ &&
      (prefix_tokens == 0 || core.sparse_chunk_prefill_available_)) {
    core.last_selected_tokens_ = core.indexer_->select_prefill(positions, state_slot);
    const at::Tensor keys =
        prefix_tokens == 0
            ? qkv.key.view({tokens, core.local_kv_heads_, core.config_.head_dim}).contiguous()
            : core.gather_paged_key(state_slot,
                               at::arange(total_tokens, positions.options()))
                  .view({total_tokens, core.local_kv_heads_, core.config_.head_dim});
    const at::Tensor values =
        prefix_tokens == 0
            ? qkv.value.view({tokens, core.local_kv_heads_, core.config_.head_dim}).contiguous()
            : core.gather_paged_value(state_slot,
                                 at::arange(total_tokens, positions.options()))
                  .view({total_tokens, core.local_kv_heads_, core.config_.head_dim});
    at::Tensor sparse_output = at::empty_like(queries);
    const at::Tensor cu_query = host_tensor(
        std::vector<std::int64_t>{0, tokens},
        at::kLong, core.device_);
    const float scale = 1.0F / std::sqrt(static_cast<float>(core.config_.head_dim));
    const auto stream = c10::cuda::getCurrentCUDAStream(core.device_.index());
    if (prefix_tokens == 0) {
      launch_sparse_gqa_prefill(
          *core.kernels_, queries, keys, values, sparse_output,
          core.last_selected_tokens_, cu_query, at::Tensor(), at::Tensor(), scale,
          static_cast<std::uint32_t>(tokens), 1,
          reinterpret_cast<CUstream>(stream.stream()));
    } else {
      const at::Tensor cu_key = host_tensor(
          std::vector<std::int64_t>{0, total_tokens},
          at::kLong, core.device_);
      const at::Tensor kv_lengths =
          at::full({1}, total_tokens,
                   at::TensorOptions().device(core.device_).dtype(at::kInt));
      launch_sparse_gqa_prefill(
          *core.kernels_, queries, keys, values, sparse_output,
          core.last_selected_tokens_, cu_query, cu_key, kv_lengths, scale,
          static_cast<std::uint32_t>(tokens), 1,
          reinterpret_cast<CUstream>(stream.stream()));
    }
    // The output gate, attn_output *= sigmoid(gate) in place, fused on CUDA.
    if (core.sigmoid_mul_available_) {
      launch_fused_sigmoid_mul(*core.kernels_, sparse_output, gates, tokens,
                               reinterpret_cast<CUstream>(stream.stream()));
      attended = sparse_output;
    } else {
      attended = sparse_output.to(at::kFloat) * at::sigmoid(gates.to(at::kFloat));
    }
    if (debug_tensor_dump_enabled())
      debug_tensor_dump(core.dump_prefix_ + "attn", attended.flatten(1));
  } else {
    // Reference-only fallback for component tests built without the release
    // artifact. Production TP2 builds take the exact sparse kernel.
    const at::Tensor keys = qkv.key.to(at::kFloat);
    const at::Tensor values = qkv.value.to(at::kFloat);
    at::Tensor scores =
        at::matmul(queries.to(at::kFloat), keys.transpose(0, 1)) /
        std::sqrt(static_cast<double>(core.config_.head_dim));
    const at::Tensor causal_mask =
        at::ones({tokens, tokens},
                 at::TensorOptions().device(core.device_).dtype(at::kBool))
            .triu(1)
            .unsqueeze(1);
    scores.masked_fill_(causal_mask, -std::numeric_limits<float>::infinity());
    const at::Tensor probabilities = at::softmax(scores, -1);
    attended = at::matmul(probabilities, values) * at::sigmoid(gates.to(at::kFloat));
  }
  return attended;
}

at::Tensor QwenQsaAttentionDecode::dispatch_attention(
    const QwenPreparedQkv& qkv, const QsaForwardArgs& args) {
  ForwardBatch batch;
  batch.forward_mode = args.forward_mode;
  RadixAttention layer(local_query_heads_, config_.head_dim,
      1.0 / std::sqrt(static_cast<double>(config_.head_dim)), local_kv_heads_, layer_id_);
  return layer.forward(qkv.query, qkv.key, qkv.value, batch, true, &args);
}

const at::Tensor &QwenQsaAttentionDecode::last_selected_tokens() const {
  return last_selected_tokens_;
}
const at::Tensor &QwenQsaAttentionDecode::key_cache() const {
  return kv_pool_ ? kv_pool_->key_cache(kv_layer_) : key_cache_;
}
const at::Tensor &QwenQsaAttentionDecode::value_cache() const {
  return kv_pool_ ? kv_pool_->value_cache(kv_layer_) : value_cache_;
}

const at::Tensor &QwenQsaAttentionDecode::graph_packed_key() const {
  return graph_packed_key_;
}

const at::Tensor &QwenQsaAttentionDecode::batch_packed_key() const {
  return batch_packed_key_;
}

const at::Tensor &QwenQsaAttentionDecode::graph_valid_counts() const {
  return graph_valid_counts_;
}

const at::Tensor &QwenQsaAttentionDecode::graph_cu_key() const {
  return graph_cu_key_;
}

const at::Tensor &QwenQsaAttentionDecode::graph_indexer_raw_key_cache() const {
  return indexer_->raw_key_cache();
}

const at::Tensor &
QwenQsaAttentionDecode::graph_indexer_rope_position_cache() const {
  return indexer_->rope_position_cache();
}

const at::Tensor &
QwenQsaAttentionDecode::graph_indexer_compressed_key_cache() const {
  return indexer_->compressed_key_cache();
}

} // namespace qvac_grid
