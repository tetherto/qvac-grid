#include "qvac_grid/layers/attention/qsa_sequence_capacity.h"
#include "qvac_grid/utils/host_tensor.h"
#include "qvac_grid/models/qwen4_exp/qwen_qsa_indexer.h"
#include "qvac_grid/models/qwen4_exp/qwen_positions.h"
#include "qvac_grid/layers/attention/qsa_decode_schedule.h"
#include "qvac_grid/model_executor/debug_tensor_dump.h"
#include "qvac_grid/model_executor/runtime_options.h"

#include "qvac_grid/kernels/batch_invariant_ops.h"
#include "qvac_grid/layers/rotary_embedding.h"
#include "qvac_grid/kernels/tvm_ffi_call.h"
#include "qvac_grid/models/qwen4_exp/qwen_package_kernels.h"
#include "qvac_grid/model_executor/speculative_decoding.h"
#include "qvac_grid/kernels/triton_specialization.h"

#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime_api.h>
#include <dlfcn.h>
#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/extra/c_env_api.h>
#include <tvm/ffi/function.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <map>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace qvac_grid {
namespace {

// The radix top-k row states of a device: one stable allocation shared by
// target/draft layers, also during graph capture.
at::Tensor topk_row_states(const at::Device& device) {
  static std::mutex mutex;
  static std::map<int, at::Tensor> buffers;
  const std::lock_guard lock(mutex);
  auto& buffer = buffers[device.index()];
  if (!buffer.defined())
    buffer = at::zeros({1024 * 1024}, at::TensorOptions().device(device).dtype(at::kByte));
  return buffer;
}

constexpr std::int64_t kCompressRatio = 4;
constexpr std::int64_t kTokenTopK = 2048;
constexpr std::int64_t kBlockTopK = kTokenTopK / kCompressRatio;
constexpr std::int64_t kCompressedPage = 16;
// The full-KV page the compressed pages come from (compressed page size *
// compress ratio).
constexpr std::int64_t kFullPage = kCompressedPage * kCompressRatio;
constexpr std::int64_t kPrefillLogitsBudgetBytes = 128 * 1024 * 1024;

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
    case at::kFloat:
      tensor.dtype = {kDLFloat, 32, 1};
      break;
    case at::kInt:
      tensor.dtype = {kDLInt, 32, 1};
      break;
    case at::kLong:
      tensor.dtype = {kDLInt, 64, 1};
      break;
    default:
      throw std::invalid_argument("unsupported TVM-FFI tensor dtype");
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
    if (cudaGetDevice(&previous_device_) != cudaSuccess) {
      throw std::runtime_error("cudaGetDevice failed for QSA AOT call");
    }
    if (previous_device_ != device_) {
      if (cudaSetDevice(device_) != cudaSuccess) {
        throw std::runtime_error("cudaSetDevice failed for QSA AOT call");
      }
      changed_device_ = true;
    }
    const auto stream = c10::cuda::getCurrentCUDAStream(device_);
    if (TVMFFIEnvSetStream(kDLCUDA, device_, stream.stream(), &previous_) !=
        0) {
      if (changed_device_)
        cudaSetDevice(previous_device_);
      throw std::runtime_error("TVMFFIEnvSetStream failed");
    }
  }
  ~TvmStreamScope() {
    TVMFFIEnvSetStream(kDLCUDA, device_, previous_, nullptr);
    if (changed_device_)
      cudaSetDevice(previous_device_);
  }

private:
  std::int32_t device_;
  int previous_device_{};
  bool changed_device_{false};
  TVMFFIStreamHandle previous_{nullptr};
};

void *load_symbol(void *module, const char *name) {
  dlerror();
  void *symbol = dlsym(module, name);
  if (const char *error = dlerror(); error != nullptr) {
    throw std::runtime_error(std::string("missing AOT symbol ") + name + ": " +
                             error);
  }
  return symbol;
}

std::shared_ptr<RotaryEmbedding> make_rope(const QwenModelConfig &config,
                                          const at::Device& device,
                                          std::int64_t max_positions) {
  json::Value::Array sections;
  for (auto section : config.mrope_section) sections.emplace_back(section);
  // The indexer shares attention's rotary dimension, not its head dimension.
  return get_rope({.head_size = config.indexer_head_dim,
      .rotary_dim = static_cast<std::int64_t>(config.head_dim * config.partial_rotary_factor),
      .max_position = max_positions, .base = config.rope_theta,
      .rope_scaling = json::Value(json::Value::Object{
          {"rope_type", json::Value(std::string("default"))},
          {"mrope_section", json::Value(std::move(sections))},
          {"mrope_interleaved", json::Value(config.mrope_interleaved)}}),
      .dtype = at::kFloat, .device = device});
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

// triton_expand_qsa_block_indices: one program per row, num_warps=8.
// block_indices / output are [rows, width]; a flat single-row tensor is
// viewed as [1, width] so the strides are those of a 2-D input.
void launch_expand_qsa_block_indices(std::int64_t ratio, std::int64_t budget,
                                     const PackageKernels &kernels,
                                     const at::Tensor &block_indices,
                                     const at::Tensor &query_positions,
                                     const at::Tensor &sequence_lengths,
                                     const at::Tensor &output,
                                     std::int64_t rows, CUstream stream) {
  const at::Tensor blocks =
      block_indices.dim() == 1 ? block_indices.unsqueeze(0) : block_indices;
  const at::Tensor out = output.dim() == 1 ? output.unsqueeze(0) : output;
  TritonLaunchArgs args;
  args.pointer(blocks)
      .pointer(query_positions)
      .pointer(sequence_lengths)
      .pointer(out)
      .constexpr_int(blocks.stride(0))              // block_stride
      .constexpr_int(out.stride(0))                 // output_stride
      .constexpr_int((budget / ratio))                    // BLOCK_TOPK
      .constexpr_int(ratio)                // COMPRESS_RATIO
      .constexpr_int(budget)                    // TOKEN_TOPK
      .constexpr_int((budget + ratio - 1))                    // FINAL_TOPK
      .constexpr_int(next_power_of_2((budget + ratio - 1)));  // OUTPUT_BLOCK_SIZE
  kernels.launch_triton(
      "_expand_qsa_block_indices_kernel", args,
      "{'num_warps': 8, 'debug': False, 'instrumentation_mode': ''}",
      {static_cast<std::uint32_t>(rows), 1, 1}, stream);
}

} // namespace

QwenQsaDecodeGraphMetadata
make_qsa_decode_graph_metadata(const at::Tensor &positions) {
  if (!positions.is_cuda() || !qwen_valid_positions(positions) ||
      positions.size(1) <= 0 || positions.scalar_type() != at::kLong) {
    throw std::invalid_argument("invalid QSA graph metadata positions");
  }
  QwenQsaDecodeGraphMetadata metadata;
  metadata.logical_positions = qwen_sequence_positions(positions);
  metadata.sequence_lengths = (metadata.logical_positions + 1).to(at::kInt);
  metadata.completed_groups =
      at::floor_divide(metadata.sequence_lengths, kCompressRatio);
  metadata.group_indices = at::clamp_min(metadata.completed_groups - 1, 0);
  metadata.group_locations =
      metadata.group_indices.unsqueeze(1) * kCompressRatio +
      at::arange(kCompressRatio,
                 at::TensorOptions().device(positions.device()).dtype(at::kInt))
          .unsqueeze(0);
  metadata.valid_tokens =
      at::clamp_max(metadata.completed_groups, kBlockTopK) * kCompressRatio +
      (metadata.sequence_lengths - metadata.completed_groups * kCompressRatio);
  // FA4 consumes the per-query sparse lengths through varlen metadata. Build
  // both prefix arrays once per rank during graph capture and share them
  // across all 12 QSA layers.
  const auto int_options =
      at::TensorOptions().device(positions.device()).dtype(at::kInt);
  if (positions.size(1) == 1) {
    // Preserve the established singleton decode/MTP capture exactly. The
    // speculative-paged tensors below are needed only by TARGET_VERIFY.
    metadata.cu_seqlens_k =
        at::cat({at::zeros_like(metadata.valid_tokens), metadata.valid_tokens});
  } else {
    metadata.group_eligible =
        at::remainder(metadata.sequence_lengths, kCompressRatio) == 0;
    metadata.cu_seqlens_q = at::arange(positions.size(1) + 1, int_options);
    metadata.cu_seqlens_k =
        at::constant_pad_nd(at::cumsum(metadata.valid_tokens, 0), {1, 0}, 0);
  }
  return metadata;
}

QwenQsaGraphMetadataBuilder::QwenQsaGraphMetadataBuilder(
    std::shared_ptr<PagedAttentionKvPool> kv_pool, const at::Device &device)
    : kv_pool_(std::move(kv_pool)), device_(device) {
  if (!kv_pool_ || !device_.is_cuda()) {
    throw std::invalid_argument(
        "QSA graph metadata builder requires a CUDA paged KV pool");
  }
  // _qsa_graph_row_metadata_kernel reads the request's full-KV page ids from
  // req_to_token at FULL_PAGE strides and turns them into compressed slots.
  if (kv_pool_->page_size() != kFullPage) {
    throw std::invalid_argument(
        "QSA graph metadata needs full-KV pages of " +
        std::to_string(kFullPage) + " tokens (" +
        std::to_string(kCompressedPage) + " compressed slots x compress ratio " +
        std::to_string(kCompressRatio) + "); the KV pool has " +
        std::to_string(kv_pool_->page_size()) + "-token pages");
  }
  kernels_ = &qwen_package_kernels(device_.index());
}

QwenQsaDecodeGraphMetadata QwenQsaGraphMetadataBuilder::decode(
    const at::Tensor &positions, const at::Tensor &request_indices) const {
  const std::int64_t rows = positions.dim() == 2 ? positions.size(1) : 0;
  if (!positions.is_cuda() || positions.device() != device_ ||
      positions.scalar_type() != at::kLong || rows <= 0 ||
      !qwen_valid_positions(positions, rows) ||
      request_indices.dim() != 1 || request_indices.size(0) != rows ||
      request_indices.device() != device_ ||
      request_indices.scalar_type() != at::kInt) {
    throw std::invalid_argument("invalid QSA DECODE metadata inputs");
  }
  const auto int_options = at::TensorOptions().device(device_).dtype(at::kInt);
  QwenQsaDecodeGraphMetadata metadata;
  // ForwardBatch.seq_lens: each row's length including the token it decodes.
  metadata.base_sequence_lengths =
      (qwen_sequence_positions(positions) + 1).contiguous();
  metadata.sequence_lengths = at::empty({rows}, int_options);
  metadata.prefix_lengths = at::empty({rows}, int_options);
  metadata.row_request_indices = at::empty({rows}, int_options);

  // launch_graph_metadata, mode 0 (decode): the row-metadata kernel builds
  // the row layout itself. No padding count: the graph runner's padding rows
  // already carry request slot 0 and length 1.
  constexpr std::int64_t kDecodeMode = 0;
  fill_row_metadata(metadata, request_indices, rows, /*batch=*/rows,
                    /*extend_len=*/0, kDecodeMode);
  return metadata;
}

QwenQsaDecodeGraphMetadata QwenQsaGraphMetadataBuilder::target_verify(
    const at::Tensor &positions, const at::Tensor &request_indices) const {
  // request_indices.size(0) requests, each verifying the same number of
  // consecutive tokens; positions holds the requests' rows in order.
  const std::int64_t rows = positions.dim() == 2 ? positions.size(1) : 0;
  const std::int64_t batch =
      request_indices.dim() == 1 ? request_indices.size(0) : 0;
  if (!positions.is_cuda() || positions.device() != device_ ||
      positions.scalar_type() != at::kLong || batch <= 0 ||
      rows <= batch || rows % batch != 0 ||
      !qwen_valid_positions(positions, rows) ||
      request_indices.device() != device_ ||
      request_indices.scalar_type() != at::kInt) {
    throw std::invalid_argument("invalid QSA TARGET_VERIFY metadata inputs");
  }
  const std::int64_t rows_per_request = rows / batch;

  const auto int_options = at::TensorOptions().device(device_).dtype(at::kInt);
  QwenQsaDecodeGraphMetadata metadata;
  metadata.base_sequence_lengths = qwen_sequence_positions(positions)
                                      .view({batch, rows_per_request})
                                      .select(1, 0)
                                      .contiguous();
  metadata.sequence_lengths = at::empty({rows}, int_options);
  metadata.prefix_lengths = at::empty({rows}, int_options);
  metadata.row_request_indices = at::empty({rows}, int_options);

  // launch_graph_metadata, mode 1 (target verify): extend_len is the draft
  // token count; the row-metadata kernel builds the row layout itself.
  constexpr std::int64_t kTargetVerifyMode = 1;
  fill_row_metadata(metadata, request_indices, rows, batch, rows_per_request,
                    kTargetVerifyMode);
  return metadata;
}

void QwenQsaGraphMetadataBuilder::fill_row_metadata(
    QwenQsaDecodeGraphMetadata &metadata, const at::Tensor &request_indices,
    std::int64_t rows, std::int64_t batch, std::int64_t extend_len,
    std::int64_t mode) const {
  const auto int_options = at::TensorOptions().device(device_).dtype(at::kInt);
  const auto long_options =
      at::TensorOptions().device(device_).dtype(at::kLong);
  const auto stream = c10::cuda::getCurrentCUDAStream(device_.index());
  const std::int64_t max_pages =
      (kv_pool_->max_context_length() + kv_pool_->page_size() - 1) /
      kv_pool_->page_size();
  metadata.completed_groups = at::empty({rows}, int_options);
  metadata.compressed_write_locations = at::empty({rows}, int_options);
  metadata.compressed_page_table = at::empty({rows, max_pages}, int_options);
  metadata.logical_positions = at::empty({rows}, int_options);
  metadata.pending_state_slots = at::empty({rows}, long_options);
  metadata.pending_ring_locations =
      at::empty({rows, kCompressRatio}, int_options);
  constexpr std::int64_t kPageBlock = 128;

  // _qsa_graph_row_metadata_kernel[(num_rows, cdiv(max_pages, 128))]:
  // FULL_PAGE is the full-KV page (qsa_compressed_page_size *
  // compress_ratio, the pool's page size as the constructor checks),
  // PAGE_BLOCK=128, num_warps=1; seq_offset 0 outside multi-step drafts.
  {
    const at::Tensor &req_to_token = kv_pool_->state_to_token();
    // ForwardBatch request-pool indices are int64 at this boundary.
    const at::Tensor request_pool = request_indices.to(at::kLong);
    TritonLaunchArgs args;
    args.pointer(metadata.sequence_lengths)
        .pointer(metadata.row_request_indices)
        .pointer(metadata.completed_groups)
        .pointer(metadata.compressed_write_locations)
        .pointer(metadata.compressed_page_table)
        .pointer(metadata.logical_positions)
        .pointer(metadata.pending_state_slots)
        .pointer(metadata.pending_ring_locations)
        .pointer(req_to_token)
        .integer(req_to_token.stride(0))
        .integer(max_pages)
        .constexpr_int(kCompressRatio) // RATIO
        .constexpr_int(kFullPage)      // FULL_PAGE
        .constexpr_int(kPageBlock)     // PAGE_BLOCK
        .pointer(metadata.base_sequence_lengths) // seq_lens_ptr
        .pointer(request_pool)                   // req_pool_ptr
        .pointer(metadata.prefix_lengths)        // row_prefix_lens_ptr
        .integer(batch)                          // bs
        .integer(0)                              // num_padding
        .integer(extend_len)
        .integer(0)                              // seq_offset
        .constexpr_int(mode);                    // MODE
    kernels_->launch_triton(
        "_qsa_graph_row_metadata_kernel", args,
        "{'num_warps': 1, 'debug': False, 'instrumentation_mode': ''}",
        {static_cast<std::uint32_t>(rows),
         static_cast<std::uint32_t>((max_pages + kPageBlock - 1) / kPageBlock), 1},
        reinterpret_cast<CUstream>(stream.stream()));
  }

  // The row-metadata kernel already returns the final raw-ring slot:
  // request_slot * RATIO + logical_position % RATIO.  Expanding it again
  // addresses beyond the four-entry-per-request cache at group boundaries.
  metadata.raw_cache_locations = metadata.pending_state_slots;
  metadata.raw_group_locations = metadata.pending_ring_locations;
  metadata.kv_cache_locations = kv_pool_->locations_for_positions(
      metadata.row_request_indices, metadata.logical_positions);
  // Builder-backed paged graphs always take the per-row path below:
  // graph_ring_group_locs and graph_write_locs drive compression, while each
  // QSA layer derives its FA2 valid counts and prefix sum from its selected
  // indices. Do not capture the fallback-only group arithmetic or duplicate
  // cu_seqlens calculation at this graph-metadata boundary.
}

QwenQsaIndexer::QwenQsaIndexer(TorchCheckpoint &checkpoint, const QwenModelConfig &config, std::string prefix,
                               std::string aot_module, const at::Device &device,
                               std::int64_t state_slots,
                               std::int64_t max_sequence_length,
                               std::shared_ptr<PagedAttentionKvPool> kv_pool,
                               std::size_t kv_layer, bool defer_kv_pool,
                               ModelWeights *weights, std::int64_t verify_width)
    : config_(config),
      rotary_dim_(static_cast<std::int64_t>(config.head_dim * config.partial_rotary_factor)),
      block_topk_(config.indexer_budget / config.indexer_compress_ratio),
      final_topk_(config.indexer_budget + config.indexer_compress_ratio - 1),
      prefill_block_q_(std::max<std::int64_t>(1, 128 / config.indexer_n_heads)),
      decode_kernel_heads_(std::max<std::int64_t>(8, (config.indexer_n_heads + 7) / 8 * 8)),
      device_(device), state_slots_(state_slots),
      max_sequence_length_(max_sequence_length),
      compressed_slots_per_state_((max_sequence_length + config_.indexer_compress_ratio - 1) /
                                  config_.indexer_compress_ratio),
      state_lengths_(state_slots, 0), kv_pool_(std::move(kv_pool)),
      kv_layer_(kv_layer), deferred_kv_pool_(defer_kv_pool) {
  dump_prefix_ = prefix;
  for (const char *part : {"language_model.", "self_attn."})
    if (const auto at = dump_prefix_.find(part); at != std::string::npos)
      dump_prefix_.erase(at, std::string(part).size());
  if (!device_.is_cuda() || state_slots_ <= 0 || max_sequence_length_ <= 0) {
    throw std::invalid_argument(
        "QSA indexer requires CUDA and positive cache sizes");
  }
  LinearOptions options{.bias = false, .prefix = prefix + "index_qk_proj",
      .device = device_, .kernels = aot_module.empty() ? nullptr : &qwen_package_kernels(device_.index())};
  index_qk_proj_ = qwen_load_linear(checkpoint, std::make_shared<ReplicatedLinear>(
      config_.hidden_size,
      (config_.indexer_n_heads + config_.indexer_kv_heads) * config_.indexer_head_dim,
      options), weights);
  q_norm_weight_ = qwen_weight_parameter(
      checkpoint, prefix + "q_layernorm.weight", device_, weights);
  k_norm_weight_ = qwen_weight_parameter(
      checkpoint, prefix + "k_layernorm.weight", device_, weights);
  if (index_qk_proj_->param("weight").data.sizes() !=
          at::IntArrayRef({(config_.indexer_n_heads + config_.indexer_kv_heads) * config_.indexer_head_dim, config_.hidden_size}) ||
      q_norm_weight_.sizes() != at::IntArrayRef({config_.indexer_head_dim}) ||
      k_norm_weight_.sizes() != at::IntArrayRef({config_.indexer_head_dim})) {
    throw std::runtime_error("invalid Qwen4Exp QSA checkpoint layout");
  }
  const auto rope = make_rope(config, device_, max_sequence_length_);
  cos_sin_cache_ = rope->cos_sin_cache;
  axis_map_ = rope->axis_map.to(at::kInt);
  const auto bf16 = at::TensorOptions().device(device_).dtype(at::kBFloat16);
  const bool pooled_layout = kv_pool_ || deferred_kv_pool_;
  const std::int64_t pending_slots =
      state_slots_ * (pooled_layout ? config_.indexer_compress_ratio : max_sequence_length_);
  raw_key_cache_ = at::zeros({pending_slots, config_.indexer_head_dim}, bf16);
  rope_position_cache_ =
      at::zeros({pending_slots, 3},
                at::TensorOptions().device(device_).dtype(at::kLong));
  if (kv_pool_) {
    if (kv_pool_->page_size() / config_.indexer_compress_ratio != kCompressedPage ||
        kv_pool_->page_size() % config_.indexer_compress_ratio != 0) {
      throw std::invalid_argument(
          "QSA full-KV page size must produce 16 compressed slots");
    }
    compressed_key_cache_ = kv_pool_->qsa_compressed_key_cache(kv_layer_);
  } else if (!deferred_kv_pool_) {
    compressed_key_cache_ =
        at::zeros({state_slots_ * compressed_slots_per_state_, config_.indexer_head_dim}, bf16);
  }
  graph_expanded_indices_ = at::empty(
      {1, final_topk_}, at::TensorOptions().device(device_).dtype(at::kInt));
  const std::int64_t pages_per_state =
      (compressed_slots_per_state_ + kCompressedPage - 1) / kCompressedPage;
  const auto int_options = at::TensorOptions().device(device_).dtype(at::kInt);
  graph_page_table_source_ = kv_pool_
                                 ? kv_pool_->page_table()
                             : deferred_kv_pool_
                                 ? at::Tensor()
                                 : at::arange(state_slots_ * pages_per_state,
                                              int_options)
                                       .view({state_slots_, pages_per_state});
  graph_page_table_ = at::empty({1, pages_per_state}, int_options);
  graph_group_positions_ =
      at::arange(0, max_sequence_length_, config_.indexer_compress_ratio,
                 at::TensorOptions().device(device_).dtype(at::kLong))
          .view({1, -1});
  graph_context_lengths_ = at::empty({1}, int_options);
  graph_logits_ =
      at::empty({1, pooled_layout ? graph_page_table_.size(1) * kCompressedPage
                                  : max_sequence_length_},
                at::TensorOptions().device(device_).dtype(at::kFloat));
  verify_width_ = verify_width;
  // A deferred pool sizes these from its resolved request count.
  if (!deferred_kv_pool_)
    allocate_request_workspace();

  if (!aot_module.empty()) {
    module_ = dlopen(aot_module.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (module_ == nullptr) {
      throw std::runtime_error(std::string("failed to load QSA AOT module: ") +
                               dlerror());
    }
    q_prep_ = load_symbol(module_, "__tvm_ffi_q_prep");
    k_compress_ = load_symbol(module_, "__tvm_ffi_k_compress");
    fast_topk_ = load_symbol(module_, "__tvm_ffi_fast_topk");
    // The package compiles the Triton index expansion and the TileLang MQA
    // kernels at run time, the latter with the heads, block_q and page_size
    // tilelang_qsa_mqa_prefill and tilelang_qsa_mqa_decode choose, including
    // their device/row-dependent CTA count. Compile each supported level
    // before graph capture.
    kernels_ = &qwen_package_kernels(device_.index());
    if (deterministic_inference()) {
      auto supported = tvm_ffi_call(
          kernels_->tvm_function("topk", "can_implement_filtered_topk"), device_);
      if (!supported.cast<bool>() || block_topk_ > 2048)
        throw std::runtime_error(
            "deterministic QSA requires FlashInfer FilteredTopK (k <= 2048, 128 KiB shared memory)");
      deterministic_topk_ = reinterpret_cast<void *>(
          kernels_->tvm_function("topk", "radix_topk_ragged_transform"));
      topk_row_states_ = topk_row_states(device_);
    }
    const auto mqa_entry = [](const std::string& function, const std::string& kwargs) {
      return "{\"module\":\"qvac_grid_triton_kernels.srt.layers.attention.qsa.mqa\","
             "\"function\":\"" + function + "\",\"tensor_args\":0,\"args\":[],"
             "\"kwargs\":{" + kwargs + "},\"kind\":\"cubin\"}";
    };
    const std::string head_dim = std::to_string(config_.indexer_head_dim);
    mqa_prefill_cubin_ = &kernels_->tilelang_cubin(mqa_entry(
        "_tilelang_qsa_mqa_prefill_kernel",
        "\"heads\":" + std::to_string(config_.indexer_n_heads) + ",\"head_dim\":" + head_dim +
            ",\"block_q\":" + std::to_string(prefill_block_q_)));
    mqa_mask_cubin_ = &kernels_->tilelang_cubin(mqa_entry("_tilelang_qsa_mqa_mask_kernel", ""));
    cudaDeviceProp properties{};
    if (cudaGetDeviceProperties(&properties, device_.index()) != cudaSuccess)
      throw std::runtime_error("cannot query QSA decode device SM count");
    mqa_decode_sms_ = properties.multiProcessorCount;
    for (const int ctas : qsa_decode_cta_levels) {
      mqa_decode_cubins_[ctas] = &kernels_->tilelang_cubin(mqa_entry(
          "_tilelang_qsa_mqa_decode_kernel",
          "\"heads\":" + std::to_string(decode_kernel_heads_) + ",\"head_dim\":" + head_dim +
              ",\"page_size\":" + std::to_string(kCompressedPage) +
              ",\"ctas_per_row\":" + std::to_string(ctas) +
              ",\"min_scored_len\":" +
              std::to_string(deterministic_inference() ? 0 : block_topk_)));
    }
  }
}

void QwenQsaIndexer::register_kv_pool(
    std::shared_ptr<PagedAttentionKvPool> kv_pool, std::size_t kv_layer) {
  if (kv_pool_ || !deferred_kv_pool_ || !kv_pool)
    throw std::logic_error("QSA indexer KV pool is already bound");
  if (kv_pool->page_size() / config_.indexer_compress_ratio != kCompressedPage ||
      kv_pool->page_size() % config_.indexer_compress_ratio != 0 ||
      kv_pool->state_slots() <= 0 || kv_pool->state_slots() > state_slots_)
    throw std::invalid_argument(
        "QSA full-KV pool is incompatible with the pending-state ring");
  kv_pool_ = std::move(kv_pool);
  state_slots_ = kv_pool_->state_slots();
  state_lengths_.resize(static_cast<std::size_t>(state_slots_));
  kv_layer_ = kv_layer;
  allocate_request_workspace();
}

// Multi-row graph workspace: one row per request in batched decode, the
// configured verify width per request in TARGET_VERIFY (graph buffers hold
// max_tokens = batch x tokens per request, after the request pool).
void QwenQsaIndexer::allocate_request_workspace() {
  if (graph_row_capacity_ != 0)
    throw std::logic_error("QSA indexer request workspaces are already allocated");
  const std::int64_t pages_per_state =
      (compressed_slots_per_state_ + kCompressedPage - 1) / kCompressedPage;
  const auto bf16 = at::TensorOptions().device(device_).dtype(at::kBFloat16);
  const auto int_options = at::TensorOptions().device(device_).dtype(at::kInt);
  graph_row_capacity_ = state_slots_ * verify_width_;
  batch_padded_query_ = at::zeros(
      {graph_row_capacity_, 1, decode_kernel_heads_, config_.indexer_head_dim}, bf16);
  batch_page_table_ =
      at::empty({graph_row_capacity_, pages_per_state}, int_options);
  batch_logits_ =
      at::empty({graph_row_capacity_, pages_per_state * kCompressedPage},
                at::TensorOptions().device(device_).dtype(at::kFloat));
  batch_expanded_indices_ =
      at::empty({graph_row_capacity_, final_topk_}, int_options);
  batch_compressed_keys_ = at::empty({graph_row_capacity_, config_.indexer_head_dim}, bf16);
}

void QwenQsaIndexer::bind_kv_pool_storage() {
  if (!kv_pool_ || compressed_key_cache_.defined())
    throw std::logic_error("QSA indexer KV pool registration is incomplete");
  compressed_key_cache_ = kv_pool_->qsa_compressed_key_cache(kv_layer_);
  graph_page_table_source_ = kv_pool_->page_table();
  deferred_kv_pool_ = false;
}

at::Tensor QwenQsaIndexer::raw_locations(
    const at::Tensor &state_slots, const at::Tensor &positions) const {
  if (kv_pool_)
    return state_slots.to(at::kLong) * config_.indexer_compress_ratio +
           at::remainder(positions.to(at::kLong), config_.indexer_compress_ratio);
  return state_slots.to(at::kLong) * max_sequence_length_ +
         positions.to(at::kLong);
}

QwenQsaIndexer::~QwenQsaIndexer() {
  if (module_ != nullptr)
    dlclose(module_);
}

void QwenQsaIndexer::reset_state() {
  raw_key_cache_.zero_();
  rope_position_cache_.zero_();
  compressed_key_cache_.zero_();
  last_query_ = at::Tensor();
  last_valid_tokens_ = at::Tensor();
  single_sequence_position_ = 0;
  std::fill(state_lengths_.begin(), state_lengths_.end(), 0);
}

void QwenQsaIndexer::prepare_sequence(std::int64_t state_slot,
                                      std::int64_t prefix_length) {
  validate_qsa_restored_prefix(state_slot, state_slots_, prefix_length,
                               max_sequence_length_);
  state_lengths_[static_cast<std::size_t>(state_slot)] = prefix_length;
  last_query_ = at::Tensor();
  last_valid_tokens_ = at::Tensor();
  if (state_slots_ == 1 && state_slot == 0) {
    single_sequence_position_ = prefix_length;
  }
}

at::Tensor QwenQsaIndexer::project_qk(const at::Tensor &hidden_states) const {
  at::Tensor projected =
      index_qk_proj_->forward(hidden_states).contiguous();
  if (debug_tensor_dump_enabled())
    debug_tensor_dump(dump_prefix_ + "index_qk_proj", projected);
  return projected;
}

at::Tensor QwenQsaIndexer::gemma_norm(const at::Tensor &input,
                                      const at::Tensor &weight) const {
  const at::Tensor fp32 = input.to(at::kFloat);
  return (fp32 * at::rsqrt(batch_invariant::mean(fp32.square(), {-1}, true, kernels_) + config_.rms_norm_eps) *
          (1.0 + weight.to(at::kFloat)))
      .to(input.scalar_type());
}

at::Tensor QwenQsaIndexer::apply_rope(const at::Tensor &input,
                                      const at::Tensor &positions) const {
  at::Tensor output = input.clone();
  const std::int64_t rows = output.size(0);
  const at::Tensor position_matrix =
      qwen_rope_positions(positions).transpose(0, 1).index_select(1, axis_map_.to(at::kLong));
  const at::Tensor flat_positions = position_matrix.flatten();
  const at::Tensor lanes =
      at::arange(rotary_dim_ / 2, position_matrix.options()).repeat({rows});
  const at::Tensor selected = cos_sin_cache_.index_select(0, flat_positions);
  const at::Tensor cosine =
      selected.gather(1, lanes.unsqueeze(1)).view({rows, 1, rotary_dim_ / 2});
  const at::Tensor sine =
      selected.gather(1, (lanes + rotary_dim_ / 2).unsqueeze(1))
          .view({rows, 1, rotary_dim_ / 2});
  const at::Tensor first = input.narrow(2, 0, rotary_dim_ / 2).to(at::kFloat);
  const at::Tensor second =
      input.narrow(2, rotary_dim_ / 2, rotary_dim_ / 2).to(at::kFloat);
  output.narrow(2, 0, rotary_dim_ / 2)
      .copy_((first * cosine - second * sine).to(input.scalar_type()));
  output.narrow(2, rotary_dim_ / 2, rotary_dim_ / 2)
      .copy_((second * cosine + first * sine).to(input.scalar_type()));
  return output;
}

at::Tensor QwenQsaIndexer::prepare_and_store(const at::Tensor &qk,
                                             const at::Tensor &positions,
                                             const at::Tensor &cache_locs,
                                             std::int64_t query_heads) {
  const std::int64_t rows = qk.size(0);
  if (query_heads < config_.indexer_n_heads) {
    throw std::invalid_argument("QSA query output has too few padded heads");
  }
  if (module_ == nullptr) {
    at::Tensor query = qk.narrow(1, 0, config_.indexer_n_heads * config_.indexer_head_dim)
                           .contiguous()
                           .view({rows, config_.indexer_n_heads, config_.indexer_head_dim});
    query = gemma_norm(query.view({-1, config_.indexer_head_dim}), q_norm_weight_)
                .view({rows, config_.indexer_n_heads, config_.indexer_head_dim});
    query = apply_rope(query, positions);
    const at::Tensor token_keys = qk.narrow(1, config_.indexer_n_heads * config_.indexer_head_dim, config_.indexer_head_dim);
    raw_key_cache_.index_copy_(0, cache_locs, token_keys);
    rope_position_cache_.index_copy_(0, cache_locs, qwen_rope_positions(positions).transpose(0, 1));
    if (query_heads == config_.indexer_n_heads)
      return query;
    at::Tensor padded = at::zeros({rows, query_heads, config_.indexer_head_dim}, qk.options());
    padded.narrow(1, 0, config_.indexer_n_heads).copy_(query);
    return padded;
  }

  // Decode passes q_heads_padded=8 so q_prep writes the real heads and
  // zero-fills the TileLang MQA padding heads in one launch.
  at::Tensor query = at::empty({rows, query_heads, config_.indexer_head_dim}, qk.options());
  DlView qk_view(qk);
  DlView query_view(query);
  DlView q_weight_view(q_norm_weight_);
  DlView cos_view(cos_sin_cache_);
  DlView axis_view(axis_map_);
  // q_prep reads the three M-RoPE axes (row stride preserved).
  const at::Tensor rope_positions = qwen_rope_positions(positions);
  DlView positions_view(rope_positions);
  DlView cache_locs_view(cache_locs);
  DlView raw_cache_view(raw_key_cache_);
  DlView rope_cache_view(rope_position_cache_);
  TvmStreamScope stream(device_);
  tvm::ffi::Function::InvokeExternC(
      nullptr, reinterpret_cast<TVMFFISafeCallType>(q_prep_), qk_view.view(),
      query_view.view(), q_weight_view.view(), cos_view.view(),
      axis_view.view(), positions_view.view(),
      static_cast<std::int64_t>(rope_positions.size(0)), cache_locs_view.view(),
      raw_cache_view.view(), rope_cache_view.view(), config_.indexer_n_heads, rotary_dim_,
      static_cast<float>(config_.rms_norm_eps));
  return query;
}

void QwenQsaIndexer::compress_groups(const at::Tensor &group_locs,
                                     const at::Tensor &write_locs) {
  compress_groups_from_source(raw_key_cache_, rope_position_cache_, group_locs,
                              write_locs);
}

void QwenQsaIndexer::compress_groups_from_source(
    const at::Tensor &source_keys, const at::Tensor &source_rope,
    const at::Tensor &group_locs, const at::Tensor &write_locs) {
  if (group_locs.size(0) == 0)
    return;
  if (module_ == nullptr) {
    at::Tensor pooled =
        batch_invariant::mean(
            source_keys.index_select(0, group_locs.flatten().to(at::kLong))
                .view({-1, config_.indexer_compress_ratio, config_.indexer_head_dim}).to(at::kFloat),
            {1}, false, kernels_)
            .to(at::kBFloat16);
    pooled = gemma_norm(pooled, k_norm_weight_).view({-1, 1, config_.indexer_head_dim});
    const at::Tensor group_positions =
        source_rope
            .index_select(0, group_locs.select(1, 0).to(at::kLong))
            .transpose(0, 1);
    pooled = apply_rope(pooled, group_positions).view({-1, config_.indexer_head_dim});
    compressed_key_cache_.index_copy_(0, write_locs.to(at::kLong), pooled);
    return;
  }

  DlView raw_cache_view(source_keys);
  DlView groups_view(group_locs);
  DlView rope_cache_view(source_rope);
  DlView cos_view(cos_sin_cache_);
  DlView axis_view(axis_map_);
  DlView k_weight_view(k_norm_weight_);
  DlView writes_view(write_locs);
  DlView compressed_view(compressed_key_cache_);
  TvmStreamScope stream(device_);
  tvm::ffi::Function::InvokeExternC(
      nullptr, reinterpret_cast<TVMFFISafeCallType>(k_compress_),
      raw_cache_view.view(), groups_view.view(), rope_cache_view.view(),
      cos_view.view(), axis_view.view(), k_weight_view.view(),
      writes_view.view(), compressed_view.view(), config_.indexer_compress_ratio, rotary_dim_,
      static_cast<float>(config_.rms_norm_eps));
}

void QwenQsaIndexer::compress_groups_decode_batch(const at::Tensor &group_locs,
                                                  const at::Tensor &write_locs,
                                                  const at::Tensor &eligible) {
  if (kv_pool_) {
    // Speculative rows can name the same completed group. Preserving the old
    // value with where/index_copy races a boundary row's new value against a
    // later non-boundary row's old value. The paged write plan sends
    // non-boundary rows to the reserved padding slot instead.
    compress_groups(group_locs,
                    at::where(eligible, write_locs, at::zeros_like(write_locs)));
    return;
  }
  const std::int64_t rows = group_locs.size(0);
  at::Tensor compressed = batch_compressed_keys_.narrow(0, 0, rows);
  if (module_ == nullptr) {
    at::Tensor pooled =
        batch_invariant::mean(
            raw_key_cache_.index_select(0, group_locs.flatten().to(at::kLong))
                .view({rows, config_.indexer_compress_ratio, config_.indexer_head_dim}).to(at::kFloat),
            {1}, false, kernels_)
            .to(at::kBFloat16);
    pooled = gemma_norm(pooled, k_norm_weight_).view({rows, 1, config_.indexer_head_dim});
    const at::Tensor group_positions =
        rope_position_cache_
            .index_select(0, group_locs.select(1, 0).to(at::kLong))
            .transpose(0, 1);
    compressed.copy_(
        apply_rope(pooled, group_positions).view({rows, config_.indexer_head_dim}));
  } else {
    const at::Tensor scratch_writes =
        at::arange(rows, at::TensorOptions().device(device_).dtype(at::kInt));
    DlView raw_cache_view(raw_key_cache_);
    DlView groups_view(group_locs);
    DlView rope_cache_view(rope_position_cache_);
    DlView cos_view(cos_sin_cache_);
    DlView axis_view(axis_map_);
    DlView k_weight_view(k_norm_weight_);
    DlView writes_view(scratch_writes);
    DlView compressed_view(batch_compressed_keys_);
    TvmStreamScope stream(device_);
    tvm::ffi::Function::InvokeExternC(
        nullptr, reinterpret_cast<TVMFFISafeCallType>(k_compress_),
        raw_cache_view.view(), groups_view.view(), rope_cache_view.view(),
        cos_view.view(), axis_view.view(), k_weight_view.view(),
        writes_view.view(), compressed_view.view(), config_.indexer_compress_ratio, rotary_dim_,
        static_cast<float>(config_.rms_norm_eps));
  }
  const at::Tensor writes = write_locs.to(at::kLong);
  // The unpooled component-test layout has no reserved padding slot. Only
  // completed groups participate in the write.
  const at::Tensor completed = at::nonzero(eligible).flatten();
  compressed_key_cache_.index_copy_(0, writes.index_select(0, completed),
                                   compressed.index_select(0, completed));
}

void QwenQsaIndexer::select_blocks_deterministic(
    const at::Tensor& scores, const at::Tensor& starts,
    const at::Tensor& lengths, at::Tensor& indices) {
  // radix_topk_ragged_transform: offsets are zero; row_starts select the score
  // interval. SMALL resolves ties before ascending index output.
  const auto offsets = at::zeros_like(starts);
  tvm_ffi_call(reinterpret_cast<TVMFFISafeCallType>(deterministic_topk_), device_,
               scores, indices, offsets, lengths, OwnedTensor{topk_row_states_},
               block_topk_, true, std::int64_t{1}, true, OwnedTensor{starts});
}

at::Tensor QwenQsaIndexer::select_blocks(const at::Tensor &scores,
                                         std::int64_t count) {
  if (module_ == nullptr) {
    return std::get<1>(at::topk(scores, count));
  }
  const at::Tensor score_matrix = scores.view({1, -1}).contiguous();
  const at::Tensor starts =
      at::zeros({1}, at::TensorOptions().device(device_).dtype(at::kInt));
  const at::Tensor lengths = at::full(
      {1}, scores.numel(), at::TensorOptions().device(device_).dtype(at::kInt));
  at::Tensor indices = at::empty(
      {1, block_topk_}, at::TensorOptions().device(device_).dtype(at::kInt));
  DlView score_view(score_matrix);
  DlView starts_view(starts);
  DlView indices_view(indices);
  DlView lengths_view(lengths);
  TvmStreamScope stream(device_);
  if (deterministic_topk_ != nullptr) {
    select_blocks_deterministic(score_matrix, starts, lengths, indices);
  } else {
    tvm::ffi::Function::InvokeExternC(
        nullptr, reinterpret_cast<TVMFFISafeCallType>(fast_topk_),
        score_view.view(), starts_view.view(), indices_view.view(),
        lengths_view.view());
  }
  return indices.flatten().narrow(0, 0, count).to(at::kLong);
}

at::Tensor QwenQsaIndexer::select_blocks_graph(const at::Tensor &scores,
                                               const at::Tensor &length) {
  if (module_ == nullptr) {
    throw std::runtime_error(
        "CUDA-graph QSA selection requires the AOT top-k module");
  }
  const at::Tensor score_matrix = scores.view({1, -1}).contiguous();
  const at::Tensor starts =
      at::zeros({1}, at::TensorOptions().device(device_).dtype(at::kInt));
  // fast_topk writes only the dynamic valid prefix. The fixed-shape graph
  // expands all 512 lanes before FlashAttention consumes last_valid_tokens,
  // so padding must contain a safe cache index rather than allocator garbage.
  at::Tensor indices = at::zeros(
      {1, block_topk_}, at::TensorOptions().device(device_).dtype(at::kInt));
  const at::Tensor lengths = length.to(at::kInt).view({1}).contiguous();
  DlView score_view(score_matrix);
  DlView starts_view(starts);
  DlView indices_view(indices);
  DlView lengths_view(lengths);
  TvmStreamScope stream(device_);
  if (deterministic_topk_ != nullptr) {
    select_blocks_deterministic(score_matrix, starts, lengths, indices);
  } else {
    tvm::ffi::Function::InvokeExternC(
        nullptr, reinterpret_cast<TVMFFISafeCallType>(fast_topk_),
        score_view.view(), starts_view.view(), indices_view.view(),
        lengths_view.view());
  }
  return indices.flatten();
}

at::Tensor
QwenQsaIndexer::select_blocks_decode_batch(const at::Tensor &scores,
                                           const at::Tensor &lengths) {
  const std::int64_t rows = scores.size(0);
  if (scores.dim() != 2 || lengths.dim() != 1 || lengths.size(0) != rows) {
    throw std::invalid_argument("invalid batched QSA top-k inputs");
  }
  if (module_ == nullptr) {
    const at::Tensor columns =
        at::arange(scores.size(1), lengths.options()).unsqueeze(0);
    const at::Tensor masked =
        scores.masked_fill(columns >= lengths.unsqueeze(1),
                           -std::numeric_limits<float>::infinity());
    return std::get<1>(at::topk(masked, block_topk_, 1))
        .to(at::kInt)
        .contiguous();
  }
  const at::Tensor starts =
      at::zeros({rows}, at::TensorOptions().device(device_).dtype(at::kInt));
  at::Tensor indices = at::zeros(
      {rows, block_topk_}, at::TensorOptions().device(device_).dtype(at::kInt));
  const at::Tensor valid_lengths = lengths.to(at::kInt).contiguous();
  const at::Tensor score_matrix = scores.contiguous();
  DlView score_view(score_matrix);
  DlView starts_view(starts);
  DlView indices_view(indices);
  DlView lengths_view(valid_lengths);
  TvmStreamScope stream(device_);
  if (deterministic_topk_ != nullptr) {
    select_blocks_deterministic(score_matrix, starts, valid_lengths, indices);
  } else {
    tvm::ffi::Function::InvokeExternC(
        nullptr, reinterpret_cast<TVMFFISafeCallType>(fast_topk_),
        score_view.view(), starts_view.view(), indices_view.view(),
        lengths_view.view());
  }
  return indices;
}

at::Tensor QwenQsaIndexer::select_blocks_prefill(const at::Tensor &scores,
                                                 const at::Tensor &row_starts,
                                                 const at::Tensor &row_ends) {
  if (scores.dim() != 2 || row_starts.dim() != 1 || row_ends.dim() != 1 ||
      row_starts.size(0) != scores.size(0) ||
      row_ends.size(0) != scores.size(0)) {
    throw std::invalid_argument("invalid QSA prefill top-k inputs");
  }
  const std::int64_t rows = scores.size(0);
  const at::Tensor starts = row_starts.to(at::kInt).contiguous();
  const at::Tensor lengths = (row_ends - row_starts).to(at::kInt).contiguous();
  at::Tensor indices =
      at::full({rows, block_topk_}, -1,
               at::TensorOptions().device(device_).dtype(at::kInt));
  if (module_ == nullptr) {
    for (std::int64_t row = 0; row < rows; ++row) {
      const std::int64_t start = starts.index({row}).item<std::int64_t>();
      const std::int64_t length = lengths.index({row}).item<std::int64_t>();
      const std::int64_t count = std::min(block_topk_, length);
      if (count > 0) {
        indices.index({row})
            .narrow(0, 0, count)
            .copy_(std::get<1>(
                       at::topk(scores.index({row}).narrow(0, start, length),
                                count))
                       .to(at::kInt));
      }
    }
    return indices;
  }
  const at::Tensor score_matrix = scores.contiguous();
  DlView score_view(score_matrix);
  DlView starts_view(starts);
  DlView indices_view(indices);
  DlView lengths_view(lengths);
  TvmStreamScope stream(device_);
  if (deterministic_topk_ != nullptr) {
    select_blocks_deterministic(score_matrix, starts, lengths, indices);
  } else {
    tvm::ffi::Function::InvokeExternC(
        nullptr, reinterpret_cast<TVMFFISafeCallType>(fast_topk_),
        score_view.view(), starts_view.view(), indices_view.view(),
        lengths_view.view());
  }
  return indices;
}

at::Tensor QwenQsaIndexer::select_prefill(const at::Tensor &positions,
                                          std::int64_t state_slot) {
  if (!last_query_.defined() || last_query_.dim() != 3 ||
      !qwen_valid_positions(positions) ||
      positions.size(1) != last_query_.size(0) ||
      positions.scalar_type() != at::kLong || positions.device() != device_ ||
      state_slot < 0 || state_slot >= state_slots_) {
    throw std::invalid_argument("invalid QSA prefill selection inputs");
  }
  if (kernels_ == nullptr) {
    throw std::runtime_error(
        "QSA sparse prefill selection requires the QSA indexer AOT module; "
        "the reference indexer has no MQA and index-expansion path");
  }

  const std::int64_t rows = last_query_.size(0);
  const at::Tensor query_positions = qwen_sequence_positions(positions).contiguous();
  const std::int64_t sequence_end = state_lengths_.at(state_slot);
  const std::int64_t groups = sequence_end / config_.indexer_compress_ratio;
  const auto int_options = at::TensorOptions().device(device_).dtype(at::kInt);
  const at::Tensor sequence_lengths =
      at::full({rows}, sequence_end, int_options);
  at::Tensor output = at::empty({rows, final_topk_}, int_options);

  const at::Tensor keys =
      kv_pool_
          ? compressed_key_cache().index_select(
                0, at::floor_divide(
                       kv_pool_->locations_for_positions(
                           state_slot,
                           at::arange(0, groups * config_.indexer_compress_ratio,
                                      config_.indexer_compress_ratio, positions.options())),
                       config_.indexer_compress_ratio))
          : compressed_key_cache_.narrow(
                0, state_slot * compressed_slots_per_state_, groups);
  std::int64_t row_chunk = 512;
  if (groups > 0) {
    const std::int64_t bytes_per_row = groups * sizeof(float);
    std::int64_t maximum_padded_rows = std::max<std::int64_t>(
        prefill_block_q_, kPrefillLogitsBudgetBytes / bytes_per_row);
    maximum_padded_rows = std::max<std::int64_t>(
        prefill_block_q_,
        (maximum_padded_rows / prefill_block_q_) * prefill_block_q_);
    row_chunk = std::min(rows, maximum_padded_rows);
  }
  for (std::int64_t begin = 0; begin < rows; begin += row_chunk) {
    const std::int64_t count = std::min(row_chunk, rows - begin);
    const at::Tensor chunk_positions = query_positions.narrow(0, begin, count);
    const at::Tensor row_starts = at::zeros({count}, int_options);
    const at::Tensor row_ends =
        at::clamp_max(at::floor_divide(chunk_positions + 1, config_.indexer_compress_ratio),
                      groups)
            .to(at::kInt)
            .contiguous();
    at::Tensor blocks;
    if (groups == 0) {
      blocks = at::full({count, block_topk_}, -1, int_options);
    } else {
      const std::int64_t padding =
          (prefill_block_q_ - count % prefill_block_q_) % prefill_block_q_;
      const std::int64_t padded_rows = count + padding;
      at::Tensor query = last_query_.narrow(0, begin, count).contiguous();
      at::Tensor padded_starts = row_starts;
      at::Tensor padded_ends = row_ends;
      if (padding > 0) {
        query = at::cat(
            {query, at::zeros({padding, config_.indexer_n_heads, config_.indexer_head_dim}, query.options())},
            0);
        padded_starts = at::cat(
            {row_starts, row_starts.narrow(0, count - 1, 1).expand({padding})},
            0);
        padded_ends = at::cat(
            {row_ends, row_ends.narrow(0, count - 1, 1).expand({padding})}, 0);
      }
      at::Tensor logits =
          at::zeros({padded_rows, groups},
                    at::TensorOptions().device(device_).dtype(at::kFloat));
      const at::Tensor flat_query = query.view({-1, config_.indexer_head_dim});
      CUdeviceptr prefill_ends_ptr =
          reinterpret_cast<CUdeviceptr>(padded_ends.data_ptr());
      CUdeviceptr keys_ptr = reinterpret_cast<CUdeviceptr>(keys.data_ptr());
      CUdeviceptr logits_ptr = reinterpret_cast<CUdeviceptr>(logits.data_ptr());
      CUdeviceptr query_ptr =
          reinterpret_cast<CUdeviceptr>(flat_query.data_ptr());
      CUdeviceptr prefill_starts_ptr =
          reinterpret_cast<CUdeviceptr>(padded_starts.data_ptr());
      std::int32_t key_count = static_cast<std::int32_t>(groups);
      std::int32_t prefill_row_count = static_cast<std::int32_t>(padded_rows);
      const auto stream = c10::cuda::getCurrentCUDAStream(device_.index());
      mqa_prefill_cubin_->launch(
          static_cast<std::uint32_t>(padded_rows / prefill_block_q_), 1, 1,
          {&prefill_ends_ptr, &keys_ptr, &logits_ptr, &query_ptr,
           &prefill_starts_ptr, &key_count, &prefill_row_count},
          reinterpret_cast<CUstream>(stream.stream()));
      at::Tensor scores = logits.narrow(0, 0, count);
      scores.div_(std::sqrt(static_cast<double>(config_.indexer_head_dim)));
      CUdeviceptr mask_ends_ptr =
          reinterpret_cast<CUdeviceptr>(row_ends.data_ptr());
      CUdeviceptr scores_ptr = reinterpret_cast<CUdeviceptr>(scores.data_ptr());
      CUdeviceptr mask_starts_ptr =
          reinterpret_cast<CUdeviceptr>(row_starts.data_ptr());
      std::int32_t mask_row_count = static_cast<std::int32_t>(count);
      mqa_mask_cubin_->launch(static_cast<std::uint32_t>(count), 1, 1,
                              {&mask_ends_ptr, &scores_ptr, &mask_starts_ptr,
                               &key_count, &mask_row_count},
                              reinterpret_cast<CUstream>(stream.stream()));
      blocks = select_blocks_prefill(scores, row_starts, row_ends);
    }

    at::Tensor selected = output.narrow(0, begin, count);
    const at::Tensor chunk_lengths = sequence_lengths.narrow(0, begin, count);
    const auto stream = c10::cuda::getCurrentCUDAStream(device_.index());
    launch_expand_qsa_block_indices(
        config_.indexer_compress_ratio, config_.indexer_budget,
        *kernels_, blocks, chunk_positions, chunk_lengths, selected, count,
        reinterpret_cast<CUstream>(stream.stream()));
  }
  return output;
}

at::Tensor QwenQsaIndexer::select_prefill_rows(
    const at::Tensor &queries, const at::Tensor &positions,
    const at::Tensor &query_sequence_ids,
    const at::Tensor &sequence_lengths, const at::Tensor &compressed_keys) {
  if (!queries.defined() || queries.dim() != 3) {
    throw std::invalid_argument("invalid packed QSA prefill query state");
  }
  const std::int64_t rows = queries.size(0);
  if (!qwen_valid_positions(positions) ||
      positions.size(1) != rows || positions.scalar_type() != at::kLong ||
      positions.device() != device_ || query_sequence_ids.dim() != 1 ||
      query_sequence_ids.size(0) != rows ||
      query_sequence_ids.scalar_type() != at::kInt ||
      query_sequence_ids.device() != device_ || sequence_lengths.dim() != 1 ||
      sequence_lengths.scalar_type() != at::kInt ||
      sequence_lengths.device() != device_ || compressed_keys.dim() != 2 ||
      compressed_keys.size(1) != config_.indexer_head_dim ||
      compressed_keys.scalar_type() != at::kBFloat16 ||
      compressed_keys.device() != device_) {
    throw std::invalid_argument("invalid packed QSA prefill selection inputs");
  }
  if (!packed_prefill_available()) {
    throw std::runtime_error(
        "packed QSA prefill selection requires the QSA indexer AOT module");
  }

  const auto int_options = at::TensorOptions().device(device_).dtype(at::kInt);
  const at::Tensor compressed_lengths =
      at::floor_divide(sequence_lengths, config_.indexer_compress_ratio);
  const at::Tensor compressed_cu =
      at::cat({at::zeros({1}, int_options),
               at::cumsum(compressed_lengths, 0).to(at::kInt)});
  const at::Tensor sequence_rows = query_sequence_ids.to(at::kLong);
  const at::Tensor row_starts =
      compressed_cu.index_select(0, sequence_rows).contiguous();
  const at::Tensor visible_blocks =
      at::floor_divide(qwen_sequence_positions(positions) + 1, config_.indexer_compress_ratio).to(at::kInt);
  const at::Tensor row_maximum =
      compressed_lengths.index_select(0, sequence_rows);
  const at::Tensor row_ends =
      (row_starts + at::minimum(visible_blocks, row_maximum)).contiguous();
  const at::Tensor sequence_lengths_for_rows =
      sequence_lengths.index_select(0, sequence_rows);
  at::Tensor output = at::empty({rows, final_topk_}, int_options);

  std::int64_t row_chunk = 512;
  if (compressed_keys.size(0) > 0) {
    const std::int64_t bytes_per_row = compressed_keys.size(0) * sizeof(float);
    std::int64_t maximum_padded_rows = std::max<std::int64_t>(
        prefill_block_q_, kPrefillLogitsBudgetBytes / bytes_per_row);
    maximum_padded_rows = std::max<std::int64_t>(
        prefill_block_q_,
        (maximum_padded_rows / prefill_block_q_) * prefill_block_q_);
    row_chunk = std::min(rows, maximum_padded_rows);
  }
  for (std::int64_t begin = 0; begin < rows; begin += row_chunk) {
    const std::int64_t count = std::min(row_chunk, rows - begin);
    const at::Tensor chunk_starts = row_starts.narrow(0, begin, count);
    const at::Tensor chunk_ends = row_ends.narrow(0, begin, count);
    at::Tensor blocks;
    if (compressed_keys.size(0) == 0) {
      blocks = at::full({count, block_topk_}, -1, int_options);
    } else {
      const std::int64_t padding =
          (prefill_block_q_ - count % prefill_block_q_) % prefill_block_q_;
      const std::int64_t padded_rows = count + padding;
      at::Tensor query = queries.narrow(0, begin, count).contiguous();
      at::Tensor padded_starts = chunk_starts;
      at::Tensor padded_ends = chunk_ends;
      if (padding > 0) {
        query = at::cat(
            {query, at::zeros({padding, config_.indexer_n_heads, config_.indexer_head_dim}, query.options())},
            0);
        padded_starts =
            at::cat({chunk_starts,
                     chunk_starts.narrow(0, count - 1, 1).expand({padding})},
                    0);
        padded_ends = at::cat(
            {chunk_ends, chunk_ends.narrow(0, count - 1, 1).expand({padding})},
            0);
      }
      at::Tensor logits =
          at::zeros({padded_rows, compressed_keys.size(0)},
                    at::TensorOptions().device(device_).dtype(at::kFloat));
      const at::Tensor flat_query = query.view({-1, config_.indexer_head_dim});
      CUdeviceptr ends_ptr =
          reinterpret_cast<CUdeviceptr>(padded_ends.data_ptr());
      CUdeviceptr keys_ptr =
          reinterpret_cast<CUdeviceptr>(compressed_keys.data_ptr());
      CUdeviceptr logits_ptr = reinterpret_cast<CUdeviceptr>(logits.data_ptr());
      CUdeviceptr query_ptr =
          reinterpret_cast<CUdeviceptr>(flat_query.data_ptr());
      CUdeviceptr starts_ptr =
          reinterpret_cast<CUdeviceptr>(padded_starts.data_ptr());
      std::int32_t key_count =
          static_cast<std::int32_t>(compressed_keys.size(0));
      std::int32_t prefill_row_count = static_cast<std::int32_t>(padded_rows);
      const auto stream = c10::cuda::getCurrentCUDAStream(device_.index());
      mqa_prefill_cubin_->launch(
          static_cast<std::uint32_t>(padded_rows / prefill_block_q_), 1, 1,
          {&ends_ptr, &keys_ptr, &logits_ptr, &query_ptr, &starts_ptr,
           &key_count, &prefill_row_count},
          reinterpret_cast<CUstream>(stream.stream()));
      at::Tensor scores = logits.narrow(0, 0, count);
      scores.div_(std::sqrt(static_cast<double>(config_.indexer_head_dim)));
      CUdeviceptr mask_ends_ptr =
          reinterpret_cast<CUdeviceptr>(chunk_ends.data_ptr());
      CUdeviceptr scores_ptr = reinterpret_cast<CUdeviceptr>(scores.data_ptr());
      CUdeviceptr mask_starts_ptr =
          reinterpret_cast<CUdeviceptr>(chunk_starts.data_ptr());
      std::int32_t mask_row_count = static_cast<std::int32_t>(count);
      mqa_mask_cubin_->launch(static_cast<std::uint32_t>(count), 1, 1,
                              {&mask_ends_ptr, &scores_ptr, &mask_starts_ptr,
                               &key_count, &mask_row_count},
                              reinterpret_cast<CUstream>(stream.stream()));
      blocks = select_blocks_prefill(scores, chunk_starts, chunk_ends);
    }

    at::Tensor selected = output.narrow(0, begin, count);
    const at::Tensor chunk_positions =
        qwen_sequence_positions(positions).narrow(0, begin, count).contiguous();
    const at::Tensor chunk_lengths =
        sequence_lengths_for_rows.narrow(0, begin, count);
    const auto stream = c10::cuda::getCurrentCUDAStream(device_.index());
    launch_expand_qsa_block_indices(
        config_.indexer_compress_ratio, config_.indexer_budget,
        *kernels_, blocks, chunk_positions, chunk_lengths, selected, count,
        reinterpret_cast<CUstream>(stream.stream()));
  }
  return output;
}

void QwenQsaIndexer::seed_prefix(const at::Tensor &hidden_states,
                                 const at::Tensor &positions,
                                 std::int64_t state_slot) {
  if (state_slot < 0 || state_slot >= state_slots_ ||
      hidden_states.dim() != 2 || hidden_states.size(1) != config_.hidden_size ||
      !qwen_valid_positions(positions) ||
      positions.size(1) != hidden_states.size(0) ||
      hidden_states.scalar_type() != at::kBFloat16 ||
      positions.scalar_type() != at::kLong ||
      hidden_states.device() != device_ || positions.device() != device_) {
    throw std::invalid_argument("invalid QSA prefix inputs");
  }
  const std::int64_t rows = hidden_states.size(0);
  if (rows >= max_sequence_length_) {
    throw std::out_of_range("QSA prefix leaves no room for a decode token");
  }
  const std::int64_t start = state_lengths_.at(state_slot);
  const std::int64_t end = start + rows;
  if (start < 0 || end >= max_sequence_length_) {
    throw std::out_of_range("QSA prefix chunk exceeds sequence capacity");
  }
  if (state_slots_ == 1 && state_slot == 0) {
    single_sequence_position_ = end;
  }
  const at::Tensor expected = at::arange(start, end, positions.options());
  if (!at::equal(qwen_sequence_positions(positions), expected)) {
    const at::Tensor actual = qwen_sequence_positions(positions).to(at::kCPU);
    throw std::invalid_argument(
        "QSA prefix chunk positions must be contiguous: cache_start=" +
        std::to_string(start) + " rows=" + std::to_string(rows) +
        " position_start=" +
        std::to_string(actual.select(0, 0).item<std::int64_t>()) +
        " position_end=" +
        std::to_string(actual.select(0, rows - 1).item<std::int64_t>()));
  }
  const std::int64_t groups = end / config_.indexer_compress_ratio - start / config_.indexer_compress_ratio;
  const bool crosses_pending_group = groups > 0 && start % config_.indexer_compress_ratio != 0;
  const at::Tensor prior_keys =
      crosses_pending_group ? raw_key_cache_.clone() : at::Tensor();
  const at::Tensor prior_rope =
      crosses_pending_group ? rope_position_cache_.clone() : at::Tensor();
  const at::Tensor cache_locs =
      raw_locations(at::full_like(expected, state_slot), expected);
  const at::Tensor qk = project_qk(hidden_states);
  last_query_ = prepare_and_store(qk, positions, cache_locs, config_.indexer_n_heads);
  const at::Tensor token_keys =
      qk.narrow(1, config_.indexer_n_heads * config_.indexer_head_dim, config_.indexer_head_dim).contiguous();
  // q_prep writes every row to the four-slot pending ring. A long extend has
  // repeated destinations, so finish with one deterministic write of the
  // sequence's last four rows. The ring is only pending state; completed
  // groups below are compressed directly from this extend's projected keys.
  const std::int64_t tail_count = std::min(rows, config_.indexer_compress_ratio);
  const at::Tensor tail_positions = expected.narrow(0, rows - tail_count,
                                                     tail_count);
  const at::Tensor tail_locs = raw_locations(
      at::full_like(tail_positions, state_slot), tail_positions);
  raw_key_cache_.index_copy_(
      0, tail_locs,
      token_keys.narrow(0, rows - tail_count, tail_count));
  rope_position_cache_.index_copy_(
      0, tail_locs,
      qwen_rope_positions(positions).transpose(0, 1).narrow(0, rows - tail_count, tail_count));
  if (groups > 0) {
    // An accepted speculative suffix may leave a partial four-token group.
    // Re-read that group's already stored leading rows together with the new
    // suffix, matching forward_prefill_packed's unaligned-prefix handling.
    const std::int64_t first_group_start =
        start / config_.indexer_compress_ratio * config_.indexer_compress_ratio;
    std::vector<std::int64_t> source_indices;
    source_indices.reserve(static_cast<std::size_t>(groups * config_.indexer_compress_ratio));
    const std::int64_t source_base = crosses_pending_group
                                         ? prior_keys.size(0)
                                         : 0;
    for (std::int64_t logical = first_group_start;
         logical < first_group_start + groups * config_.indexer_compress_ratio; ++logical) {
      source_indices.push_back(
          logical < start
              ? (kv_pool_ ? state_slot * config_.indexer_compress_ratio +
                                logical % config_.indexer_compress_ratio
                          : state_slot * max_sequence_length_ + logical)
              : source_base + logical - start);
    }
    const at::Tensor offsets =
        host_tensor(source_indices, at::kLong, positions.device())
            .view({groups, config_.indexer_compress_ratio});
    const at::Tensor writes =
        kv_pool_ ? at::floor_divide(
                       kv_pool_->locations_for_positions(
                           state_slot,
                           at::arange(start, start + groups * config_.indexer_compress_ratio,
                                      config_.indexer_compress_ratio, positions.options())),
                       config_.indexer_compress_ratio)
                       .to(at::kInt)
                 : at::arange(start / config_.indexer_compress_ratio,
                              start / config_.indexer_compress_ratio + groups,
                              positions.options().dtype(at::kInt)) +
                       state_slot * compressed_slots_per_state_;
    const at::Tensor source_keys =
        crosses_pending_group ? at::cat({prior_keys, token_keys}, 0)
                              : token_keys;
    const at::Tensor source_rope =
        crosses_pending_group
            ? at::cat({prior_rope, qwen_rope_positions(positions).transpose(0, 1)}, 0)
            : qwen_rope_positions(positions).transpose(0, 1).contiguous();
    compress_groups_from_source(source_keys, source_rope,
                                offsets.to(at::kInt), writes);
  }
  state_lengths_.at(state_slot) = end;
}

bool QwenQsaIndexer::packed_prefill_available() const noexcept {
  // The module's presence also builds the MQA and index-expansion kernels.
  return module_ != nullptr;
}

at::Tensor QwenQsaIndexer::forward_prefill_packed(
    const at::Tensor &hidden_states, const at::Tensor &positions,
    const std::vector<std::int32_t> &start_locs,
    const std::vector<std::int32_t> &sequence_lens,
    const std::vector<std::int64_t> &state_slots, QsaExtendPlan* plan) {
  const std::int64_t rows = hidden_states.size(0);
  const std::int64_t batch = sequence_lens.size();
  if (batch <= 0 || start_locs.size() != sequence_lens.size() ||
      state_slots.size() != sequence_lens.size() || hidden_states.dim() != 2 ||
      hidden_states.size(1) != config_.hidden_size ||
      hidden_states.scalar_type() != at::kBFloat16 ||
      hidden_states.device() != device_ || !qwen_valid_positions(positions) || positions.size(1) != rows ||
      positions.scalar_type() != at::kLong || positions.device() != device_) {
    throw std::invalid_argument("invalid packed QSA indexer prefill inputs");
  }
  if (!packed_prefill_available()) {
    throw std::runtime_error(
        "packed QSA indexer prefill requires the QSA indexer AOT module");
  }

  std::int64_t cursor = 0;
  std::int64_t total_groups_to_write = 0;
  std::vector<bool> seen(static_cast<std::size_t>(state_slots_), false);
  std::vector<std::int64_t> prefix_lengths(batch);
  std::vector<std::int32_t> groups_to_write(batch);
  std::vector<std::int32_t> final_group_counts(batch);
  std::vector<std::int32_t> final_lengths(batch);
  for (std::int64_t sequence = 0; sequence < batch; ++sequence) {
    const std::int64_t slot = state_slots[sequence];
    const std::int64_t count = sequence_lens[sequence];
    if (start_locs[sequence] != cursor || count <= 0 || slot < 0 ||
        slot >= state_slots_ || seen[static_cast<std::size_t>(slot)]) {
      throw std::invalid_argument(
          "packed QSA indexer metadata must be gap-free with unique slots");
    }
    seen[static_cast<std::size_t>(slot)] = true;
    const std::int64_t prefix = state_lengths_.at(slot);
    const std::int64_t end = prefix + count;
    if (prefix < 0 || end >= max_sequence_length_) {
      throw std::out_of_range("packed QSA prefix must fit the cache");
    }
    prefix_lengths[sequence] = prefix;
    groups_to_write[sequence] = static_cast<std::int32_t>(
        end / config_.indexer_compress_ratio - prefix / config_.indexer_compress_ratio);
    final_group_counts[sequence] =
        static_cast<std::int32_t>(end / config_.indexer_compress_ratio);
    final_lengths[sequence] = static_cast<std::int32_t>(end);
    total_groups_to_write += groups_to_write[sequence];
    cursor += count;
  }
  if (cursor != rows) {
    throw std::invalid_argument(
        "packed QSA indexer ranges must cover every token row");
  }

  if (plan) plan->prepare(start_locs, sequence_lens, state_slots, prefix_lengths,
      config_.indexer_compress_ratio, max_sequence_length_, raw_key_cache_.size(0),
      static_cast<bool>(kv_pool_), device_);

  const auto int_options = at::TensorOptions().device(device_).dtype(at::kInt);
  const auto long_options =
      at::TensorOptions().device(device_).dtype(at::kLong);
  const at::Tensor lengths = (plan ? plan->lengths : host_tensor(sequence_lens, at::kInt, device_));
  const at::Tensor slot_tensor = (plan ? plan->slots_long : host_tensor(state_slots, at::kLong, device_));
  const at::Tensor query_sequence_ids = at::repeat_interleave(
      at::arange(batch, int_options), lengths.to(at::kLong), 0, rows);
  const at::Tensor row_slots =
      slot_tensor.index_select(0, query_sequence_ids.to(at::kLong));
  const at::Tensor logical_positions = qwen_sequence_positions(positions);
  bool crosses_pending_group = false;
  for (std::int64_t sequence = 0; sequence < batch; ++sequence) {
    crosses_pending_group =
        crosses_pending_group ||
        (groups_to_write[sequence] > 0 &&
         prefix_lengths[sequence] % config_.indexer_compress_ratio != 0);
  }
  const at::Tensor prior_keys =
      crosses_pending_group ? raw_key_cache_.clone() : at::Tensor();
  const at::Tensor prior_rope =
      crosses_pending_group ? rope_position_cache_.clone() : at::Tensor();
  const at::Tensor cache_locs = raw_locations(row_slots, logical_positions);
  const at::Tensor qk = project_qk(hidden_states);
  // q stays local to token selection: retaining it on every layer pins prefill
  // activations between graph breaks.
  const at::Tensor query =
      prepare_and_store(qk, positions, cache_locs.contiguous(), config_.indexer_n_heads);
  const at::Tensor token_keys =
      qk.narrow(1, config_.indexer_n_heads * config_.indexer_head_dim, config_.indexer_head_dim).contiguous();
  std::vector<std::int64_t> tail_rows;
  std::vector<std::int64_t> tail_slots;
  std::vector<std::int64_t> tail_positions;
  tail_rows.reserve(static_cast<std::size_t>(batch * config_.indexer_compress_ratio));
  tail_slots.reserve(static_cast<std::size_t>(batch * config_.indexer_compress_ratio));
  tail_positions.reserve(static_cast<std::size_t>(batch * config_.indexer_compress_ratio));
  for (std::int64_t sequence = 0; sequence < batch; ++sequence) {
    const std::int64_t count = sequence_lens[sequence];
    const std::int64_t tail_count = std::min(count, config_.indexer_compress_ratio);
    for (std::int64_t offset = count - tail_count; offset < count; ++offset) {
      tail_rows.push_back(start_locs[sequence] + offset);
      tail_slots.push_back(state_slots[sequence]);
      tail_positions.push_back(prefix_lengths[sequence] + offset);
    }
  }
  const at::Tensor tail_row_tensor = (plan ? plan->tail_rows : host_tensor(tail_rows, at::kLong, device_));
  const at::Tensor tail_slot_tensor = (plan ? plan->tail_slots : host_tensor(tail_slots, at::kLong, device_));
  const at::Tensor tail_position_tensor =
      (plan ? plan->tail_positions : host_tensor(tail_positions, at::kLong, device_));
  const at::Tensor tail_locs =
      raw_locations(tail_slot_tensor, tail_position_tensor);
  raw_key_cache_.index_copy_(
      0, tail_locs, token_keys.index_select(0, tail_row_tensor));
  rope_position_cache_.index_copy_(
      0, tail_locs,
      qwen_rope_positions(positions).transpose(0, 1).index_select(0, tail_row_tensor));

  if (total_groups_to_write > 0) {
    const at::Tensor group_counts = (plan ? plan->group_counts : host_tensor(groups_to_write, at::kInt, device_));
    const at::Tensor group_sequence_ids = at::repeat_interleave(
        at::arange(batch, int_options), group_counts.to(at::kLong), 0,
        total_groups_to_write);
    const at::Tensor group_cu =
        at::cat({at::zeros({1}, long_options),
                 at::cumsum(group_counts.to(at::kLong), 0)});
    const at::Tensor packed_group_starts = at::repeat_interleave(
        group_cu.narrow(0, 0, batch), group_counts.to(at::kLong), 0,
        total_groups_to_write);
    const at::Tensor group_ordinals =
        at::arange(total_groups_to_write, long_options) - packed_group_starts;
    const at::Tensor prefix_tensor = (plan ? plan->prefix_lengths : host_tensor(prefix_lengths, at::kLong, device_));
    const at::Tensor first_group_starts =
        at::floor_divide(prefix_tensor, config_.indexer_compress_ratio) * config_.indexer_compress_ratio;
    const at::Tensor logical_group_starts =
        first_group_starts.index_select(0, group_sequence_ids.to(at::kLong)) +
        group_ordinals * config_.indexer_compress_ratio;
    const at::Tensor group_slots =
        slot_tensor.index_select(0, group_sequence_ids.to(at::kLong));
    std::vector<std::int64_t> source_indices;
    source_indices.reserve(
        static_cast<std::size_t>(total_groups_to_write * config_.indexer_compress_ratio));
    const std::int64_t source_base = crosses_pending_group
                                         ? prior_keys.size(0)
                                         : 0;
    for (std::int64_t sequence = 0; sequence < batch; ++sequence) {
      const std::int64_t first_group_start =
          prefix_lengths[sequence] / config_.indexer_compress_ratio * config_.indexer_compress_ratio;
      for (std::int64_t group = 0; group < groups_to_write[sequence]; ++group) {
        for (std::int64_t member = 0; member < config_.indexer_compress_ratio; ++member) {
          const std::int64_t logical =
              first_group_start + group * config_.indexer_compress_ratio + member;
          source_indices.push_back(
              logical < prefix_lengths[sequence]
                  ? (kv_pool_ ? state_slots[sequence] * config_.indexer_compress_ratio +
                                    logical % config_.indexer_compress_ratio
                              : state_slots[sequence] * max_sequence_length_ +
                                    logical)
                  : source_base + start_locs[sequence] +
                        logical - prefix_lengths[sequence]);
        }
      }
    }
    const at::Tensor group_locs =
        (plan ? plan->source_indices : host_tensor(source_indices, at::kLong, device_))
            .view({total_groups_to_write, config_.indexer_compress_ratio});
    at::Tensor write_locs;
    if (kv_pool_) {
      write_locs = at::floor_divide(kv_pool_->locations_for_positions(
                                        group_slots, logical_group_starts),
                                    config_.indexer_compress_ratio)
                       .to(at::kInt);
    } else {
      write_locs = (group_slots * compressed_slots_per_state_ +
                    at::floor_divide(logical_group_starts, config_.indexer_compress_ratio))
                       .to(at::kInt);
    }
    const at::Tensor source_keys =
        crosses_pending_group ? at::cat({prior_keys, token_keys}, 0)
                              : token_keys;
    const at::Tensor source_rope =
        crosses_pending_group
            ? at::cat({prior_rope, qwen_rope_positions(positions).transpose(0, 1)}, 0)
            : qwen_rope_positions(positions).transpose(0, 1).contiguous();
    compress_groups_from_source(source_keys, source_rope,
                                group_locs.to(at::kInt),
                                write_locs.contiguous());
  }

  for (std::int64_t sequence = 0; sequence < batch; ++sequence) {
    state_lengths_.at(state_slots[sequence]) = final_lengths[sequence];
  }
  if (state_slots_ == 1 && state_slots.front() == 0) {
    single_sequence_position_ = final_lengths.front();
  }

  const at::Tensor final_group_counts_tensor =
      (plan ? plan->final_group_counts : host_tensor(final_group_counts, at::kInt, device_));
  const std::int64_t total_final_groups = std::accumulate(
      final_group_counts.begin(), final_group_counts.end(), std::int64_t{0});
  at::Tensor compressed_keys = compressed_key_cache_.new_empty({0, config_.indexer_head_dim});
  if (total_final_groups > 0) {
    const at::Tensor group_sequence_ids = at::repeat_interleave(
        at::arange(batch, int_options), final_group_counts_tensor.to(at::kLong),
        0, total_final_groups);
    const at::Tensor group_cu =
        at::cat({at::zeros({1}, long_options),
                 at::cumsum(final_group_counts_tensor.to(at::kLong), 0)});
    const at::Tensor packed_group_starts = at::repeat_interleave(
        group_cu.narrow(0, 0, batch), final_group_counts_tensor.to(at::kLong),
        0, total_final_groups);
    const at::Tensor group_ordinals =
        at::arange(total_final_groups, long_options) - packed_group_starts;
    const at::Tensor group_slots =
        slot_tensor.index_select(0, group_sequence_ids.to(at::kLong));
    at::Tensor compressed_locs;
    if (kv_pool_) {
      compressed_locs =
          at::floor_divide(kv_pool_->locations_for_positions(
                               group_slots, group_ordinals * config_.indexer_compress_ratio),
                           config_.indexer_compress_ratio);
    } else {
      compressed_locs =
          group_slots * compressed_slots_per_state_ + group_ordinals;
    }
    compressed_keys =
        compressed_key_cache().index_select(0, compressed_locs.to(at::kLong));
  }
  return select_prefill_rows(query, positions, query_sequence_ids,
                             (plan ? plan->total_lengths : host_tensor(final_lengths, at::kInt, device_)),
                             compressed_keys);
}

at::Tensor QwenQsaIndexer::select_decode(const at::Tensor &hidden_states,
                                         const at::Tensor &positions,
                                         const at::Tensor &state_indices) {
  if (hidden_states.dim() != 2 || hidden_states.size(1) != config_.hidden_size ||
      !qwen_valid_positions(positions) ||
      positions.size(1) != hidden_states.size(0) || state_indices.dim() != 1 ||
      state_indices.size(0) != hidden_states.size(0) ||
      hidden_states.scalar_type() != at::kBFloat16 ||
      positions.scalar_type() != at::kLong ||
      state_indices.scalar_type() != at::kInt ||
      hidden_states.device() != device_ || positions.device() != device_ ||
      state_indices.device() != device_) {
    throw std::invalid_argument("invalid QSA decode inputs");
  }
  const std::int64_t rows = hidden_states.size(0);
  const at::Tensor logical = qwen_sequence_positions(positions);
  if (rows == 1 && state_slots_ == 1) {
    const std::int64_t position = single_sequence_position_;
    if (position < 0 || position >= max_sequence_length_) {
      throw std::out_of_range("QSA single-sequence position is out of range");
    }
    const at::Tensor logical_locs = at::full(
        {1}, position, at::TensorOptions().device(device_).dtype(at::kLong));
    const at::Tensor cache_locs =
        raw_locations(at::zeros_like(logical_locs), logical_locs);
    last_query_ =
        prepare_and_store(project_qk(hidden_states), positions, cache_locs,
                          config_.indexer_n_heads);

    if ((position + 1) % config_.indexer_compress_ratio == 0) {
      const std::int64_t start = position + 1 - config_.indexer_compress_ratio;
      const at::Tensor write_location =
          kv_pool_
              ? at::floor_divide(
                    kv_pool_->locations_for_positions(
                        0, at::full({1}, start,
                                    at::TensorOptions().device(device_).dtype(
                                        at::kLong))),
                    config_.indexer_compress_ratio)
                    .to(at::kInt)
              : at::full({1}, position / config_.indexer_compress_ratio,
                         at::TensorOptions().device(device_).dtype(at::kInt));
      const at::Tensor logical_group =
          at::arange(start, start + config_.indexer_compress_ratio,
                     at::TensorOptions().device(device_).dtype(at::kLong))
              .view({1, config_.indexer_compress_ratio});
      compress_groups(
          raw_locations(at::zeros_like(logical_group), logical_group)
              .to(at::kInt),
          write_location);
    }

    const std::int64_t compressed_length = (position + 1) / config_.indexer_compress_ratio;
    at::Tensor result = at::full(
        {final_topk_}, -1, at::TensorOptions().device(device_).dtype(at::kInt));
    std::int64_t write = 0;
    if (compressed_length > 0) {
      const at::Tensor keys =
          kv_pool_
              ? compressed_key_cache().index_select(
                    0, at::floor_divide(
                           kv_pool_->locations_for_positions(
                               0, at::arange(
                                      0, compressed_length * config_.indexer_compress_ratio,
                                      config_.indexer_compress_ratio,
                                      at::TensorOptions().device(device_).dtype(
                                          at::kLong))),
                           config_.indexer_compress_ratio))
              : compressed_key_cache_.narrow(0, 0, compressed_length);
      const at::Tensor scores =
          at::relu(at::matmul(last_query_.select(0, 0).to(at::kFloat),
                              keys.to(at::kFloat).transpose(0, 1)))
              .sum(0) /
          std::sqrt(static_cast<double>(config_.indexer_head_dim));
      const std::int64_t count = std::min(block_topk_, compressed_length);
      const at::Tensor blocks = select_blocks(scores, count);
      const at::Tensor expanded =
          (blocks.unsqueeze(1) * config_.indexer_compress_ratio +
           at::arange(config_.indexer_compress_ratio, blocks.options()).unsqueeze(0))
              .flatten()
              .to(at::kInt);
      result.narrow(0, 0, expanded.numel()).copy_(expanded);
      write = expanded.numel();
    }
    const std::int64_t tail_start =
        ((position + 1) / config_.indexer_compress_ratio) * config_.indexer_compress_ratio;
    const std::int64_t tail_count = position + 1 - tail_start;
    if (tail_count > 0) {
      result.narrow(0, write, tail_count)
          .copy_(
              at::arange(tail_start, tail_start + tail_count,
                         at::TensorOptions().device(device_).dtype(at::kInt)));
    }
    ++single_sequence_position_;
    return result.unsqueeze(0);
  }
  const at::Tensor cache_locs = raw_locations(state_indices, logical);
  last_query_ =
      prepare_and_store(project_qk(hidden_states), positions, cache_locs,
                        config_.indexer_n_heads);

  const at::Tensor sequence_lengths = (logical + 1).to(at::kInt).contiguous();
  const at::Tensor compressed_lengths =
      at::floor_divide(sequence_lengths, config_.indexer_compress_ratio).contiguous();
  // Run one compression call for the whole decode batch. Only rows that close a
  // group write a live cache slot; other rows write padding.
  const at::Tensor group_indices = at::clamp_min(compressed_lengths - 1, 0);
  const at::Tensor group_starts = group_indices * config_.indexer_compress_ratio;
  const at::Tensor logical_group_locations =
      group_starts.unsqueeze(1) +
      at::arange(config_.indexer_compress_ratio,
                 at::TensorOptions().device(device_).dtype(at::kInt))
          .unsqueeze(0);
  const at::Tensor group_locations = raw_locations(
      state_indices.unsqueeze(1).expand_as(logical_group_locations),
      logical_group_locations).to(at::kInt).contiguous();
  const at::Tensor write_locations =
      kv_pool_
          ? at::floor_divide(kv_pool_->locations_for_positions(
                                 state_indices, group_starts.to(at::kLong)),
                             config_.indexer_compress_ratio)
                .to(at::kInt)
          : state_indices * compressed_slots_per_state_ + group_indices;
  const at::Tensor eligible =
      at::remainder(sequence_lengths, config_.indexer_compress_ratio) == 0;
  compress_groups_decode_batch(group_locations,
                               write_locations.contiguous(), eligible);

  at::Tensor scores;
  if (!mqa_decode_cubins_.empty() && kv_pool_) {
    // The padding heads were zeroed at construction and are never written.
    at::Tensor padded_query = batch_padded_query_.narrow(0, 0, rows);
    padded_query.select(1, 0).narrow(1, 0, config_.indexer_n_heads).copy_(last_query_);
    at::Tensor page_table = batch_page_table_.narrow(0, 0, rows);
    page_table.copy_(kv_pool_->page_table_for_states(state_indices));
    scores = batch_logits_.narrow(0, 0, rows);
    float score_scale = std::sqrt(static_cast<float>(config_.indexer_head_dim));
    CUdeviceptr context_ptr =
        reinterpret_cast<CUdeviceptr>(compressed_lengths.data_ptr());
    CUdeviceptr cache_ptr =
        reinterpret_cast<CUdeviceptr>(compressed_key_cache().data_ptr());
    CUdeviceptr logits_ptr = reinterpret_cast<CUdeviceptr>(scores.data_ptr());
    CUdeviceptr page_table_ptr =
        reinterpret_cast<CUdeviceptr>(page_table.data_ptr());
    CUdeviceptr query_ptr =
        reinterpret_cast<CUdeviceptr>(padded_query.data_ptr());
    std::int32_t batch = static_cast<std::int32_t>(rows);
    std::int32_t max_model_len = static_cast<std::int32_t>(scores.size(1));
    std::int32_t max_pages = static_cast<std::int32_t>(page_table.size(1));
    std::int32_t pages = static_cast<std::int32_t>(
        compressed_key_cache_.size(0) / kCompressedPage);
    const auto stream = c10::cuda::getCurrentCUDAStream(device_.index());
    const int ctas = qsa_decode_ctas_per_row(rows, mqa_decode_sms_);
    mqa_decode_cubins_.at(ctas)->launch(
        static_cast<std::uint32_t>(rows), ctas, 1,
        {&context_ptr, &cache_ptr, &logits_ptr, &page_table_ptr, &query_ptr,
         &score_scale, &batch, &max_model_len, &max_pages, &pages},
        reinterpret_cast<CUstream>(stream.stream()));
  } else {
    at::Tensor keys;
    if (kv_pool_) {
      const at::Tensor group_positions =
          at::arange(compressed_slots_per_state_,
                     at::TensorOptions().device(device_).dtype(at::kLong))
              .unsqueeze(0)
              .expand({rows, -1}) *
          config_.indexer_compress_ratio;
      const at::Tensor locations = at::floor_divide(
          kv_pool_->locations_for_positions(state_indices, group_positions),
          config_.indexer_compress_ratio);
      keys = compressed_key_cache().index_select(0, locations.flatten())
                 .view({rows, compressed_slots_per_state_, config_.indexer_head_dim});
    } else {
      keys = compressed_key_cache()
                 .view({state_slots_, compressed_slots_per_state_, config_.indexer_head_dim})
                 .index_select(0, state_indices.to(at::kLong));
    }
    scores = at::relu(at::matmul(last_query_.to(at::kFloat),
                                 keys.to(at::kFloat).transpose(1, 2)))
                 .sum(1) /
             std::sqrt(static_cast<double>(config_.indexer_head_dim));
  }
  const at::Tensor blocks =
      select_blocks_decode_batch(scores, compressed_lengths);
  if (debug_tensor_dump_enabled()) {
    if (!mqa_decode_cubins_.empty() && kv_pool_) {
      debug_tensor_dump(dump_prefix_ + "indexer.decode_query",
                        batch_padded_query_.narrow(0, 0, rows));
      const std::int64_t length = compressed_lengths[0].item<std::int64_t>();
      const at::Tensor group_positions =
          at::arange(length, at::TensorOptions().device(device_).dtype(at::kLong)) *
          config_.indexer_compress_ratio;
      const at::Tensor locations = at::floor_divide(
          kv_pool_->locations_for_positions(state_indices[0].item<std::int64_t>(),
                                            group_positions),
          config_.indexer_compress_ratio);
      debug_tensor_dump(dump_prefix_ + "indexer.decode_keys",
                        compressed_key_cache().index_select(0, locations.flatten()).unsqueeze(0));
    }
    debug_tensor_dump(dump_prefix_ + "indexer.decode_lengths", compressed_lengths);
    debug_tensor_dump(dump_prefix_ + "indexer.decode_logits", scores);
    debug_tensor_dump(dump_prefix_ + "indexer.decode_blocks", blocks);
  }
  at::Tensor selected = batch_expanded_indices_.narrow(0, 0, rows);
  if (kernels_ != nullptr) {
    const auto stream = c10::cuda::getCurrentCUDAStream(device_.index());
    launch_expand_qsa_block_indices(
        config_.indexer_compress_ratio, config_.indexer_budget,
        *kernels_, blocks, logical, sequence_lengths, selected, rows,
        reinterpret_cast<CUstream>(stream.stream()));
  } else {
    const at::Tensor expanded =
        blocks.to(at::kLong).unsqueeze(2) * config_.indexer_compress_ratio +
        at::arange(config_.indexer_compress_ratio,
                   at::TensorOptions().device(device_).dtype(at::kLong))
            .view({1, 1, -1});
    const at::Tensor tail_offsets =
        at::arange(config_.indexer_compress_ratio - 1, logical.options()).unsqueeze(0);
    const at::Tensor tail_starts =
        compressed_lengths.to(at::kLong) * config_.indexer_compress_ratio;
    const at::Tensor tail_counts = logical + 1 - tail_starts;
    const at::Tensor tails = at::where(tail_offsets < tail_counts.unsqueeze(1),
                                       tail_starts.unsqueeze(1) + tail_offsets,
                                       -at::ones_like(tail_offsets));
    selected.copy_(
        at::cat({expanded.flatten(1).to(at::kInt), tails.to(at::kInt)}, 1));
  }
  last_valid_tokens_ =
      (at::clamp_max(compressed_lengths, block_topk_) * config_.indexer_compress_ratio +
       sequence_lengths - compressed_lengths * config_.indexer_compress_ratio)
          .to(at::kInt);
  debug_tensor_dump(dump_prefix_ + "indexer.decode_selected", selected);
  return selected;
}

at::Tensor QwenQsaIndexer::select_decode_graph(
    const at::Tensor &hidden_states, const at::Tensor &positions,
    const at::Tensor &state_indices,
    const QwenQsaDecodeGraphMetadata &metadata) {
  if (hidden_states.dim() != 2 || hidden_states.size(0) <= 0 ||
      hidden_states.size(1) != config_.hidden_size ||
      hidden_states.scalar_type() != at::kBFloat16 ||
      hidden_states.device() != device_ || !qwen_valid_positions(positions) || positions.size(1) != hidden_states.size(0) ||
      positions.scalar_type() != at::kLong || positions.device() != device_ ||
      state_indices.dim() != 1 ||
      state_indices.size(0) != hidden_states.size(0) ||
      state_indices.scalar_type() != at::kInt ||
      state_indices.device() != device_ ||
      metadata.logical_positions.size(0) != hidden_states.size(0)) {
    throw std::invalid_argument("invalid CUDA-graph QSA decode inputs");
  }

  const std::int64_t rows = hidden_states.size(0);
  // The serving graph is recorded only after a substantial prefix. Keeping
  // every shape fixed lets the replay consume a new GPU position value without
  // rebuilding host-side narrows or conditionals.
  const at::Tensor &logical = metadata.logical_positions;
  const at::Tensor raw_cache_locations = metadata.raw_cache_locations.defined()
                                             ? metadata.raw_cache_locations
                                             : raw_locations(state_indices, logical);
  last_query_ = prepare_and_store(project_qk(hidden_states), positions,
                                  raw_cache_locations, decode_kernel_heads_);

  // Metadata from QwenQsaGraphMetadataBuilder (launch_graph_metadata, every
  // batch size) takes the per-row path; the LibTorch singleton metadata keeps
  // the path below.
  if (rows > 1 || metadata.compressed_page_table.defined()) {
    if (rows > graph_row_capacity_) {
      throw std::out_of_range(
          "QSA target-verify graph exceeds fixed row capacity");
    }
    if (metadata.raw_group_locations.defined() &&
        metadata.compressed_write_locations.defined()) {
      // TARGET_VERIFY always runs fused compression/store. Rows that have not
      // completed a four-token group write the inert padding slot 0; no
      // read/where/scatter preservation chain belongs in the graph.
      compress_groups(metadata.raw_group_locations,
                      metadata.compressed_write_locations);
    } else {
      const at::Tensor group_locations = raw_locations(
          state_indices.unsqueeze(1).expand_as(metadata.group_locations),
          metadata.group_locations).to(at::kInt).contiguous();
      const at::Tensor write_locations =
          kv_pool_
              ? at::floor_divide(
                    kv_pool_->locations_for_positions(
                        state_indices,
                        metadata.group_locations.select(1, 0).to(at::kLong)),
                    config_.indexer_compress_ratio)
                    .to(at::kInt)
              : metadata.group_indices +
                    state_indices * compressed_slots_per_state_;
      compress_groups_decode_batch(group_locations, write_locations,
                                   metadata.group_eligible);
    }

    // q_prep wrote the real heads and zero-filled the padding heads.
    at::Tensor padded_query = last_query_.unsqueeze(1);
    at::Tensor page_table;
    if (metadata.compressed_page_table.defined()) {
      page_table = metadata.compressed_page_table;
    } else {
      page_table = batch_page_table_.narrow(0, 0, rows);
      page_table.copy_(graph_page_table_source_.index_select(
          0, state_indices.to(at::kLong)));
    }
    at::Tensor scores = batch_logits_.narrow(0, 0, rows);
    if (mqa_decode_cubins_.empty() || !kv_pool_) {
      throw std::runtime_error(
          "the QSA target-verify graph requires the QSA indexer AOT module and "
          "a paged KV pool");
    }
    float score_scale = std::sqrt(static_cast<float>(config_.indexer_head_dim));
    CUdeviceptr context_ptr =
        reinterpret_cast<CUdeviceptr>(metadata.completed_groups.data_ptr());
    CUdeviceptr cache_ptr =
        reinterpret_cast<CUdeviceptr>(compressed_key_cache().data_ptr());
    CUdeviceptr logits_ptr = reinterpret_cast<CUdeviceptr>(scores.data_ptr());
    CUdeviceptr page_table_ptr =
        reinterpret_cast<CUdeviceptr>(page_table.data_ptr());
    CUdeviceptr query_ptr =
        reinterpret_cast<CUdeviceptr>(padded_query.data_ptr());
    std::int32_t batch = static_cast<std::int32_t>(rows);
    std::int32_t max_model_len = static_cast<std::int32_t>(scores.size(1));
    std::int32_t max_pages = static_cast<std::int32_t>(page_table.size(1));
    std::int32_t pages = static_cast<std::int32_t>(
        compressed_key_cache_.size(0) / kCompressedPage);
    const auto stream = c10::cuda::getCurrentCUDAStream(device_.index());
    const int ctas = qsa_decode_ctas_per_row(rows, mqa_decode_sms_);
    mqa_decode_cubins_.at(ctas)->launch(
        static_cast<std::uint32_t>(rows), ctas, 1,
        {&context_ptr, &cache_ptr, &logits_ptr, &page_table_ptr, &query_ptr,
         &score_scale, &batch, &max_model_len, &max_pages, &pages},
        reinterpret_cast<CUstream>(stream.stream()));

    const at::Tensor blocks =
        select_blocks_decode_batch(scores, metadata.completed_groups);
    at::Tensor selected = batch_expanded_indices_.narrow(0, 0, rows);
    launch_expand_qsa_block_indices(
        config_.indexer_compress_ratio, config_.indexer_budget,
        *kernels_, blocks, logical, metadata.sequence_lengths, selected, rows,
        reinterpret_cast<CUstream>(stream.stream()));
    last_valid_tokens_ = metadata.valid_tokens;
    return selected;
  }

  const at::Tensor &completed_groups = metadata.completed_groups;
  const at::Tensor group_locations = raw_locations(
      state_indices.unsqueeze(1).expand_as(metadata.group_locations),
      metadata.group_locations).to(at::kInt).contiguous();
  const at::Tensor group_write_locations =
      kv_pool_ ? at::floor_divide(
                     kv_pool_->locations_for_positions(
                         state_indices,
                         metadata.group_locations.select(1, 0).to(at::kLong)),
                     config_.indexer_compress_ratio)
                     .to(at::kInt)
               : metadata.group_indices +
                     state_indices * compressed_slots_per_state_;
  // Only the step that completes a group compresses it; other rows write the
  // inert compressed slot 0, so a group already stored (possibly in a prefix
  // page another request shares) is never rewritten.
  const at::Tensor write_locations = at::where(
      at::remainder(metadata.sequence_lengths, config_.indexer_compress_ratio) == 0,
      group_write_locations, at::zeros_like(group_write_locations));
  compress_groups(group_locations, write_locations);

  // Score the fixed cache allocation. The radix top-k kernel reads
  // completed_groups as its dynamic valid length and ignores the unused tail.
  at::Tensor scores;
  graph_page_table_.copy_(
      graph_page_table_source_.index_select(0, state_indices.to(at::kLong)));
  if (!mqa_decode_cubins_.empty()) {
    CUdeviceptr context_ptr =
        reinterpret_cast<CUdeviceptr>(completed_groups.data_ptr());
    CUdeviceptr cache_ptr =
        reinterpret_cast<CUdeviceptr>(compressed_key_cache().data_ptr());
    CUdeviceptr logits_ptr =
        reinterpret_cast<CUdeviceptr>(graph_logits_.data_ptr());
    CUdeviceptr page_table_ptr =
        reinterpret_cast<CUdeviceptr>(graph_page_table_.data_ptr());
    CUdeviceptr query_ptr =
        reinterpret_cast<CUdeviceptr>(last_query_.data_ptr());
    float score_scale = std::sqrt(static_cast<float>(config_.indexer_head_dim));
    std::int32_t batch = 1;
    std::int32_t max_model_len =
        static_cast<std::int32_t>(graph_logits_.size(1));
    std::int32_t max_pages =
        static_cast<std::int32_t>(graph_page_table_.size(1));
    std::int32_t pages = static_cast<std::int32_t>(
        compressed_key_cache_.size(0) / kCompressedPage);
    const auto stream = c10::cuda::getCurrentCUDAStream(device_.index());
    const int ctas = qsa_decode_ctas_per_row(1, mqa_decode_sms_);
    mqa_decode_cubins_.at(ctas)->launch(
        1, ctas, 1,
        {&context_ptr, &cache_ptr, &logits_ptr, &page_table_ptr, &query_ptr,
         &score_scale, &batch, &max_model_len, &max_pages, &pages},
        reinterpret_cast<CUstream>(stream.stream()));
    scores = graph_logits_;
  } else {
    const at::Tensor keys =
        kv_pool_
            ? compressed_key_cache()
                  .index_select(0,
                                at::floor_divide(
                                    kv_pool_->locations_for_positions(
                                        state_indices, graph_group_positions_),
                                    config_.indexer_compress_ratio)
                                    .flatten())
                  .view({-1, config_.indexer_head_dim})
            : compressed_key_cache()
                  .view({state_slots_, compressed_slots_per_state_, config_.indexer_head_dim})
                  .index_select(0, state_indices.to(at::kLong))
                  .view({-1, config_.indexer_head_dim});
    scores = at::relu(at::matmul(last_query_.select(0, 0).to(at::kFloat),
                                 keys.to(at::kFloat).transpose(0, 1)))
                 .sum(0) /
             std::sqrt(static_cast<double>(config_.indexer_head_dim));
  }
  // select_blocks_graph requires the AOT module, which also builds the
  // index-expansion kernel.
  const at::Tensor blocks = select_blocks_graph(scores, completed_groups);
  const auto stream = c10::cuda::getCurrentCUDAStream(device_.index());
  launch_expand_qsa_block_indices(
        config_.indexer_compress_ratio, config_.indexer_budget,
      *kernels_, blocks, logical, metadata.sequence_lengths,
      graph_expanded_indices_, 1, reinterpret_cast<CUstream>(stream.stream()));
  last_valid_tokens_ = metadata.valid_tokens;
  return graph_expanded_indices_;
}

const at::Tensor &QwenQsaIndexer::last_query() const { return last_query_; }
const at::Tensor &QwenQsaIndexer::raw_key_cache() const {
  return raw_key_cache_;
}
const at::Tensor &QwenQsaIndexer::rope_position_cache() const {
  return rope_position_cache_;
}
const at::Tensor &QwenQsaIndexer::compressed_key_cache() const {
  return kv_pool_ ? kv_pool_->qsa_compressed_key_cache(kv_layer_) : compressed_key_cache_;
}
const at::Tensor &QwenQsaIndexer::last_valid_tokens() const {
  return last_valid_tokens_;
}

} // namespace qvac_grid
