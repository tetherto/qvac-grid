#include "qvac_grid/models/qwen4_exp/qwen_ple.h"
#include "qvac_grid/models/qwen4_exp/qwen_dp_rows.h"

#include "qvac_grid/model_executor/debug_tensor_dump.h"
#include "qvac_grid/models/qwen4_exp/qwen_hyperconnection.h"
#include "qvac_grid/kernels/batch_invariant_ops.h"
#include "qvac_grid/models/qwen4_exp/qwen_package_kernels.h"
#include "qvac_grid/distributed/nccl_group.h"
#include "qvac_grid/kernels/triton_specialization.h"
#include "qvac_grid/kernels/triton_call_abi.h"

#include <c10/cuda/CUDAStream.h>

#include <algorithm>
#include <array>
#include <bit>
#include <charconv>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace qvac_grid {
namespace {

// fused_qwen4_varlen_conv needs CUDA kernels; without a package (CPU) the layer
// takes the unfused path. A package must declare the call ABI.
bool packaged_varlen_ple(const PackageKernels* kernels) {
  if (!kernels) return false;
  require_triton_call_abi(*kernels, "qwen4_varlen_conv", "state_writeback_v1");
  return true;
}

std::pair<at::Tensor, at::Tensor> ple_track_tensors(
    const QwenExtendTrack* track, const std::vector<std::int64_t>& lengths,
    const at::Device& device) {
  if (!track || !track->any()) return {};
  std::vector<std::int64_t> slots, offsets;
  for (std::size_t i = 0; i < lengths.size(); ++i) {
    slots.push_back(std::max<std::int64_t>(0, track->slots.at(i)));
    offsets.push_back(track->aligned_offset(i, lengths[i]));
  }
  const auto options = at::TensorOptions().dtype(at::kLong);
  return {at::tensor(slots, options).to(device), at::tensor(offsets, options).to(device)};
}

std::int64_t next_power_of_two(std::int64_t value) {
  std::int64_t power = 1;
  while (power < value)
    power <<= 1;
  return power;
}
} // namespace

at::Tensor qwen_ple_varlen_convolution(
    PackageKernels& kernels, const at::Tensor& x, const at::Tensor& weight,
    const at::Tensor& state, const at::Tensor& slots,
    const at::Tensor& query_start, const at::Tensor& requests,
    const at::Tensor& offsets, std::int64_t dilation,
    const at::Tensor& track_slots, const at::Tensor& track_offsets) {
  const auto metadata = [&](const at::Tensor& t, std::int64_t n) {
    return t.defined() && t.device() == x.device() && t.scalar_type() == at::kLong &&
        t.dim() == 1 && t.numel() == n && t.is_contiguous();
  };
  if (!packaged_varlen_ple(&kernels) || !x.is_cuda() || x.dim() != 2 ||
      x.scalar_type() != at::kBFloat16 || !x.is_contiguous() ||
      weight.device() != x.device() || weight.scalar_type() != at::kBFloat16 ||
      weight.dim() != 3 || weight.size(0) != x.size(1) || weight.size(1) != 1 ||
      !weight.is_contiguous() || state.device() != x.device() || state.dim() != 3 ||
      (state.scalar_type() != at::kBFloat16 && state.scalar_type() != at::kFloat) ||
      !state.is_contiguous() || state.size(1) != x.size(1) || dilation <= 0 ||
      state.size(2) <= 0 || state.size(2) > 16 ||
      state.size(2) != (weight.size(2) - 1) * dilation || slots.dim() != 1 ||
      !metadata(slots, slots.numel()) || !metadata(query_start, slots.numel() + 1) ||
      !metadata(requests, x.size(0)) || !metadata(offsets, x.size(0)))
    throw std::invalid_argument("unsupported Qwen PLE packed-varlen convolution metadata");
  const bool tracked = track_slots.defined() || track_offsets.defined();
  if (tracked && (!metadata(track_slots, slots.numel()) || !metadata(track_offsets, slots.numel())))
    throw std::invalid_argument("invalid Qwen PLE packed-varlen tracking metadata");
  auto output = at::empty_like(x);
  const auto stream = reinterpret_cast<CUstream>(c10::cuda::getCurrentCUDAStream(x.get_device()).stream());
  if (x.size(0)) {
    TritonLaunchArgs args;
    args.pointer(x).pointer(weight).pointer(state).pointer(slots).pointer(query_start)
        .pointer(requests).pointer(offsets).pointer(output).integer(x.size(0))
        .constexpr_int(x.size(1)).constexpr_int(weight.size(2)).constexpr_int(dilation)
        .constexpr_int(state.size(2)).constexpr_int(128);
    kernels.launch_triton("_qwen4_varlen_conv_kernel", args,
        "{'debug': False, 'instrumentation_mode': ''}",
        {static_cast<std::uint32_t>(x.size(0)), static_cast<std::uint32_t>((x.size(1)+127)/128), 1}, stream);
  }
  if (slots.numel()) {
    TritonLaunchArgs args;
    args.pointer(x).pointer(state).pointer(slots).pointer(query_start)
        .pointer(tracked ? track_slots : slots).pointer(tracked ? track_offsets : slots)
        .constexpr_int(x.size(1)).constexpr_int(state.size(2)).constexpr_bool(tracked)
        .constexpr_int(64).constexpr_int(next_power_of_two(state.size(2)));
    kernels.launch_triton("_qwen4_varlen_state_writeback_kernel", args,
        "{'debug': False, 'instrumentation_mode': ''}",
        {static_cast<std::uint32_t>(slots.numel()), static_cast<std::uint32_t>((x.size(1)+63)/64), 1}, stream);
  }
  return output;
}

std::size_t QwenPleDecode::LookupIdsHash::operator()(
    const std::array<std::int64_t, 16> &ids) const noexcept {
  std::size_t hash = 1469598103934665603ULL;
  for (const std::int64_t id : ids) {
    hash ^= static_cast<std::size_t>(id);
    hash *= 1099511628211ULL;
  }
  return hash;
}

namespace {

// F.conv1d(x, conv1d.weight, bias=None, dilation=ngram_size, groups=channels).
at::Tensor short_conv1d(const at::Tensor &input, const at::Tensor &weight,
                         std::int64_t ngram_size) {
  constexpr std::array<std::int64_t, 1> stride{1};
  constexpr std::array<std::int64_t, 1> padding{0};
  const std::array<std::int64_t, 1> dilation{ngram_size};
  return at::conv1d(input, weight.to(input.scalar_type()), std::nullopt, stride,
                    padding, dilation, input.size(1));
}

// debug_tensor_dump points, named after the model modules.
void dump_ple(const std::string &prefix, const at::Tensor &key,
              const at::Tensor &value, const at::Tensor &key_norm,
              const at::Tensor &query_norm, const at::Tensor &gated_norm) {
  std::string name = prefix;
  if (const auto at = name.find("language_model."); at != std::string::npos)
    name.erase(at, std::string("language_model.").size());
  debug_tensor_dump(name + "key_proj", key);
  debug_tensor_dump(name + "value_proj", value);
  debug_tensor_dump(name + "norm_key", key_norm);
  debug_tensor_dump(name + "norm_query", query_norm);
  debug_tensor_dump(name + "norm_conv", gated_norm);
}

}  // namespace

QwenPleDecode::QwenPleDecode(TorchCheckpoint &checkpoint, const QwenModelConfig &config,
                             const at::Device &device, std::int64_t state_slots,
                             std::int64_t layer_index,
                             std::int64_t eos_token_id,
                             std::shared_ptr<MambaStatePool> state_pool,
                             bool pinned_gather, bool defer_state_pool,
                             std::shared_ptr<NcclGroup> embedding_group,
                             ModelWeights *weights, std::int64_t max_prefill_tokens)
    : config_(config),
      hyper_width_(config.hc_count * config.hidden_size),
      embedding_heads_((config.ngram_size - 1) * config.heads_per_ngram),
      embedding_head_dim_(config.ple_embed_dim / embedding_heads_),
      embedding_shard_rows_(checkpoint.tensor_info("model.language_model.layers." +
          std::to_string(layer_index) + ".ple.ple_embedding.ngram_embedding.shard_0.weight").shape.at(0)),
      state_width_((config.ple_conv_kernel_size - 1) * config.ngram_size),
      checkpoint_(checkpoint), device_(device),
      prefix_("model.language_model.layers." + std::to_string(layer_index) +
              ".ple."),
      eos_token_id_(eos_token_id),
      local_histories_(state_slots, {eos_token_id_, eos_token_id_}),
      state_pool_(std::move(state_pool)), state_slots_(state_slots),
      embedding_scale_(qwen_weight_parameter(
          checkpoint, prefix_ + "ple_embedding.ngram_embedding.weight_scale",
          device, weights)),
      norm_key_weight_(qwen_weight_parameter(
          checkpoint, prefix_ + "norm_key.weight", device, weights)),
      norm_query_weight_(qwen_weight_parameter(
          checkpoint, prefix_ + "norm_query.weight", device, weights)),
      norm_conv_weight_(qwen_weight_parameter(
          checkpoint, prefix_ + "norm_conv.weight", device, weights)),
      conv_weight_(qwen_weight_parameter(checkpoint, prefix_ + "conv1d.weight",
                                         device, weights)) {
  LinearOptions options{.bias = false, .prefix = prefix_ + "key_proj", .device = device_,
      .kernels = pinned_gather ? &qwen_package_kernels(device_.index()) : nullptr};
  key_proj_ = qwen_load_linear(checkpoint, std::make_shared<ReplicatedLinear>(
      config_.ple_embed_dim, hyper_width_, options), weights);
  options.prefix = prefix_ + "value_proj";
  value_proj_ = qwen_load_linear(checkpoint, std::make_shared<ReplicatedLinear>(
      config_.ple_embed_dim, config_.hidden_size, options), weights);
  if (!device_.is_cuda() || state_slots <= 0 || layer_index < 0 ||
      eos_token_id_ < 0 || embedding_scale_.numel() != 1 ||
      key_proj_->param("weight").data.sizes() != at::IntArrayRef({hyper_width_, config_.ple_embed_dim}) ||
      value_proj_->param("weight").data.sizes() != at::IntArrayRef({config_.hidden_size, config_.ple_embed_dim}) ||
      norm_key_weight_.sizes() != at::IntArrayRef({hyper_width_}) ||
      norm_query_weight_.sizes() != at::IntArrayRef({hyper_width_}) ||
      norm_conv_weight_.sizes() != at::IntArrayRef({hyper_width_}) ||
      conv_weight_.sizes() != at::IntArrayRef({hyper_width_, 1, config_.ple_conv_kernel_size})) {
    throw std::runtime_error("invalid Qwen4Exp PLE checkpoint layout");
  }
  const at::Tensor multipliers =
      checkpoint.load(prefix_ + "ple_embedding.layer_multipliers");
  const at::Tensor sizes =
      checkpoint.load(prefix_ + "ple_embedding.ngram_heads_vocab_sizes");
  const at::Tensor offsets =
      checkpoint.load(prefix_ + "ple_embedding.ngram_heads_offsets");
  if (multipliers.scalar_type() != at::kLong || multipliers.numel() != 3 ||
      sizes.scalar_type() != at::kLong || sizes.numel() != embedding_heads_ ||
      offsets.scalar_type() != at::kLong ||
      offsets.numel() != embedding_heads_) {
    throw std::runtime_error("invalid Qwen4Exp PLE hash metadata");
  }
  const auto *multiplier_data = multipliers.const_data_ptr<std::int64_t>();
  const auto *size_data = sizes.const_data_ptr<std::int64_t>();
  const auto *offset_data = offsets.const_data_ptr<std::int64_t>();
  for (std::int64_t i = 0; i < 3; ++i)
    multipliers_[i] = multiplier_data[i];
  for (std::int64_t i = 0; i < embedding_heads_; ++i) {
    vocab_sizes_[i] = size_data[i];
    offsets_[i] = offset_data[i];
  }
  if (pinned_gather) {
    const std::int64_t lookup_rows =
        offsets_.back() + vocab_sizes_.back();
    const std::int64_t shard_count =
        (lookup_rows + embedding_shard_rows_ - 1) / embedding_shard_rows_;
    std::vector<std::string> shard_names;
    shard_names.reserve(shard_count);
    for (std::int64_t shard = 0; shard < shard_count; ++shard) {
      shard_names.push_back(prefix_ +
                            "ple_embedding.ngram_embedding.shard_" +
                            std::to_string(shard) + ".weight");
    }
    embedding_vocab_end_ = lookup_rows;
    if (embedding_group) {
      if (!embedding_group->process_rank_mode() ||
          embedding_group->devices() != std::vector<int>{device_.index()}) {
        throw std::invalid_argument("PLE embedding group must own this process rank's device");
      }
      embedding_group_ = std::move(embedding_group);
      // VocabParallelEmbedding's default vocabulary padding, followed by TP
      // partitioning. Only real rows are pinned; masked IDs read local row 0.
      constexpr std::int64_t padding = 64;
      const auto tp = embedding_group_->world_size();
      const auto padded = (lookup_rows + padding - 1) / padding * padding;
      if (padded % tp != 0) {
        throw std::invalid_argument(
            "PLE padded vocabulary must be divisible by tensor-parallel size");
      }
      const auto rows_per_rank = padded / tp;
      embedding_vocab_start_ = embedding_group_->rank() * rows_per_rank;
      embedding_vocab_end_ = std::min(embedding_vocab_start_ + rows_per_rank, lookup_rows);
    }
    const auto cache_key = prefix_ + "ple_embedding.ngram_embedding";
    if (weights) {
      pinned_embedding_table_ = checkpoint.allocate_pinned_concatenated_rows(
          shard_names, cache_key, embedding_vocab_start_,
          embedding_vocab_end_ - embedding_vocab_start_);
      qwen_register_ple_shards(*weights, checkpoint, shard_names,
          pinned_embedding_table_, embedding_vocab_start_, embedding_vocab_end_);
    } else {
      pinned_embedding_table_ = checkpoint.load_pinned_concatenated_rows(
          shard_names, cache_key, embedding_vocab_start_,
          embedding_vocab_end_ - embedding_vocab_start_);
    }
    if (pinned_embedding_table_.scalar_type() != at::kFloat8_e4m3fn ||
        pinned_embedding_table_.dim() != 2 ||
        pinned_embedding_table_.size(1) != embedding_head_dim_ ||
        pinned_embedding_table_.size(0) != embedding_vocab_end_ - embedding_vocab_start_ ||
        !pinned_embedding_table_.is_pinned()) {
      throw std::runtime_error("invalid pinned Qwen4Exp PLE table");
    }
    // The Triton gather, n-gram hash and the packed prefill convolution,
    // compiled at run time by the Qwen4Exp kernel package.
    package_kernels_ = &qwen_package_kernels(device_.index());
    multipliers_gpu_ =
        at::tensor(std::vector<std::int64_t>(multipliers_.begin(),
                                             multipliers_.end()),
                   at::TensorOptions().dtype(at::kLong))
            .to(device_);
    vocab_sizes_gpu_ =
        at::tensor(std::vector<std::int64_t>(vocab_sizes_.begin(),
                                             vocab_sizes_.end()),
                   at::TensorOptions().dtype(at::kLong))
            .to(device_);
    offsets_gpu_ =
        at::tensor(std::vector<std::int64_t>(offsets_.begin(), offsets_.end()),
                   at::TensorOptions().dtype(at::kLong))
            .to(device_);
  }
  if (state_pool_) {
    if (state_pool_->slot_count() != state_slots ||
        state_pool_->device() != device_) {
      throw std::invalid_argument("incompatible PLE Mamba state pool");
    }
    state_layer_ = state_pool_->register_ple_layer(hyper_width_, state_width_,
                                                   eos_token_id_);
    conv_state_ = state_pool_->ple_convolution_state(state_layer_);
  } else if (!defer_state_pool) {
    conv_state_ =
        at::zeros({state_slots, hyper_width_, state_width_},
                  at::TensorOptions().device(device_).dtype(at::kBFloat16));
  }
  // This is deliberately persistent: startup now reserves the largest PLE
  // prefill activation rather than discovering the requirement on the first
  // long request. The scheduler exposes this capacity as a separate resource.
  if (max_prefill_tokens <= 0) throw std::invalid_argument("PLE requires positive --max-prefill-tokens");
  reserve_prefill_workspace(max_prefill_tokens);
}

void QwenPleDecode::reserve_prefill_workspace(std::int64_t tokens) {
  if (tokens <= prefill_workspace_capacity_tokens_) return;
  if (tokens > std::numeric_limits<std::int32_t>::max() / hyper_width_)
    throw std::invalid_argument("PLE prefill workspace exceeds its ABI");
  prefill_workspace_capacity_tokens_ = tokens;
  const auto gpu_long = at::TensorOptions().device(device_).dtype(at::kLong);
  prefill_sequence_ids_ =
      at::zeros({prefill_workspace_capacity_tokens_}, gpu_long);
  prefill_identity_offsets_ =
      at::arange(prefill_workspace_capacity_tokens_, gpu_long);
  prefill_token_offsets_ = prefill_identity_offsets_.clone();
}

void QwenPleDecode::bind_state_pool(
    std::shared_ptr<MambaStatePool> state_pool) {
  if (state_pool_ || !state_pool || conv_state_.defined())
    throw std::logic_error("Qwen PLE state pool is already bound");
  if (state_pool->slot_count() <= 0 || state_pool->device() != device_)
    throw std::invalid_argument("incompatible PLE Mamba state pool");
  state_pool_ = std::move(state_pool);
  state_slots_ = state_pool_->slot_count();
  state_layer_ = state_pool_->register_ple_layer(hyper_width_, state_width_,
                                                eos_token_id_);
  conv_state_ = state_pool_->ple_convolution_state(state_layer_);
}

void QwenPleDecode::reset_state() {
  std::fill(histories().begin(), histories().end(),
            std::array<std::int64_t, 2>{eos_token_id_, eos_token_id_});
  conv_state_.zero_();
  prepare_sequence();
}

void QwenPleDecode::prepare_sequence() {
  last_lookup_ids_.clear();
  last_lookup_ids_device_ = at::Tensor{};
}

void QwenPleDecode::copy_state_from(const QwenPleDecode &source) {
  if (histories().size() != source.histories().size() ||
      conv_state_.sizes() != source.conv_state_.sizes()) {
    throw std::invalid_argument("incompatible PLE state copy");
  }
  std::copy(source.histories().begin(), source.histories().end(),
            histories().begin());
  last_lookup_ids_ = source.last_lookup_ids_;
  last_lookup_ids_device_ = source.last_lookup_ids_device_;
  conv_state_.copy_(source.conv_state_.to(device_));
}

std::array<std::int64_t, 16>
QwenPleDecode::lookup_ids(std::int64_t token, std::int64_t state_slot) const {
  const auto history = histories();
  if (state_slot < 0 || state_slot >= static_cast<std::int64_t>(history.size()))
    throw std::out_of_range("PLE state slot is out of range");
  return lookup_ids(token, history[static_cast<std::size_t>(state_slot)]);
}

std::array<std::int64_t, 16>
QwenPleDecode::lookup_ids(std::int64_t token,
                          const std::array<std::int64_t, 2> &history) const {
  // _qwen4_ngram_hash_kernel: a context token at or before the latest EOS reads
  // as EOS (the n-gram restarts after it).
  const std::int64_t previous_1 = history[1];
  const std::int64_t previous_2 =
      history[0] == eos_token_id_ || history[1] == eos_token_id_ ? eos_token_id_
                                                                 : history[0];
  std::array<std::int64_t, 16> result{};
  for (std::int64_t head = 0; head < embedding_heads_; ++head) {
    std::uint64_t mixed = static_cast<std::uint64_t>(token) *
                          static_cast<std::uint64_t>(multipliers_[0]);
    mixed ^= static_cast<std::uint64_t>(previous_1) *
             static_cast<std::uint64_t>(multipliers_[1]);
    if (head >= 8) {
      mixed ^= static_cast<std::uint64_t>(previous_2) *
               static_cast<std::uint64_t>(multipliers_[2]);
    }
    const std::int64_t signed_mixed = std::bit_cast<std::int64_t>(mixed);
    std::int64_t remainder = signed_mixed % vocab_sizes_[head];
    if (remainder < 0)
      remainder += vocab_sizes_[head];
    result[head] = offsets_[head] + remainder;
  }
  return result;
}

at::Tensor
QwenPleDecode::gather_embedding(const std::array<std::int64_t, 16> &ids) {
  return gather_embeddings({ids}).select(0, 0);
}

at::Tensor QwenPleDecode::gather_embeddings(
    const std::vector<std::array<std::int64_t, 16>> &ids) {
  if (ids.empty())
    throw std::invalid_argument("PLE embedding gather requires token IDs");
  std::vector<at::Tensor> gathered(ids.size());
  std::vector<std::array<std::int64_t, 16>> misses;
  misses.reserve(ids.size());
  for (std::size_t index = 0; index < ids.size(); ++index) {
    const auto found = embedding_cache_.find(ids[index]);
    if (found != embedding_cache_.end()) {
      gathered[index] = found->second;
    } else if (std::find(misses.begin(), misses.end(), ids[index]) ==
               misses.end()) {
      misses.push_back(ids[index]);
    }
  }

  std::vector<std::string> names;
  std::vector<std::int64_t> rows;
  names.reserve(misses.size() * embedding_heads_);
  rows.reserve(misses.size() * embedding_heads_);
  for (const auto &token_ids : misses) {
    for (std::int64_t head = 0; head < embedding_heads_; ++head) {
      const std::int64_t shard = token_ids[head] / embedding_shard_rows_;
      names.push_back(prefix_ + "ple_embedding.ngram_embedding.shard_" +
                      std::to_string(shard) + ".weight");
      rows.push_back(token_ids[head] % embedding_shard_rows_);
    }
  }
  if (!misses.empty()) {
    const at::Tensor loaded =
        (checkpoint_.load_rows(names, rows, device_).to(at::kBFloat16) *
         embedding_scale_)
            .view({static_cast<std::int64_t>(misses.size()), config_.ple_embed_dim});
    for (std::size_t index = 0; index < misses.size(); ++index) {
      while (embedding_cache_.size() >= embedding_cache_capacity_) {
        embedding_cache_.erase(embedding_cache_order_.front());
        embedding_cache_order_.pop_front();
      }
      embedding_cache_order_.push_back(misses[index]);
      embedding_cache_.emplace(
          misses[index], loaded.select(0, static_cast<std::int64_t>(index)));
    }
  }
  for (std::size_t index = 0; index < ids.size(); ++index) {
    if (!gathered[index].defined())
      gathered[index] = embedding_cache_.at(ids[index]);
  }
  return at::stack(gathered);
}

at::Tensor QwenPleDecode::lookup_ids_tensor(
    const std::vector<std::array<std::int64_t, 16>> &ids) {
  std::vector<std::int64_t> flat;
  flat.reserve(ids.size() * embedding_heads_);
  for (const auto &row : ids)
    flat.insert(flat.end(), row.begin(), row.end());
  return at::tensor(flat, at::TensorOptions().dtype(at::kLong))
      .view({static_cast<std::int64_t>(ids.size()), embedding_heads_})
      .to(device_, true, true);
}

at::Tensor
QwenPleDecode::materialize_embedding(const at::Tensor &embedding_or_ids,
                                     const QwenDpRows *dp) {
  if (!package_kernels_ || embedding_or_ids.scalar_type() == at::kBFloat16) {
    if (dp)
      throw std::logic_error("Qwen4Exp PLE under attention DP requires the pinned-table lookup");
    return embedding_or_ids;
  }
  if (embedding_or_ids.dim() != 2 ||
      embedding_or_ids.size(1) != embedding_heads_ ||
      embedding_or_ids.scalar_type() != at::kLong ||
      embedding_or_ids.device() != device_) {
    throw std::invalid_argument("invalid Qwen4Exp PLE lookup IDs");
  }
  // The table is sharded over the whole TP group, so every rank looks up the
  // ids of every attention-DP shard.
  const at::Tensor ids = dp ? dp->gather(embedding_or_ids) : embedding_or_ids;
  const std::int64_t rows = ids.numel();
  at::Tensor output = at::empty(
      {rows, embedding_head_dim_},
      at::TensorOptions().device(device_).dtype(at::kBFloat16));
  // One program per id, the pinned table's address passed as an integer,
  // BLOCK_D next_power_of_2(embedding_dim), no launch options: the key holds
  // only Triton's debug and instrumentation_mode entries.
  if (rows > 0) {
    TritonLaunchArgs args;
    args.integer(static_cast<std::int64_t>(
            reinterpret_cast<std::uintptr_t>(pinned_embedding_table_.data_ptr())))
        .pointer(ids).pointer(output)
        .integer(embedding_head_dim_).integer(embedding_vocab_start_)
        .integer(embedding_vocab_end_)
        .constexpr_bool(pinned_embedding_table_.scalar_type() ==
                        at::kFloat8_e4m3fn)
        .constexpr_int(next_power_of_two(embedding_head_dim_));
    package_kernels_->launch_triton(
        "_gather_ple_embedding_from_pinned_kernel", args,
        "{'debug': False, 'instrumentation_mode': ''}",
        {static_cast<std::uint32_t>(rows), 1, 1},
        reinterpret_cast<CUstream>(
            c10::cuda::getCurrentCUDAStream(device_.index()).stream()));
  }
  if (embedding_group_) {
    std::vector<at::Tensor> rank_output{output};
    embedding_group_->all_reduce_sum(rank_output);
    output = std::move(rank_output.front());
  }
  output = output.view({ids.size(0), config_.ple_embed_dim}) * embedding_scale_;
  return dp ? dp->scatter(output, embedding_or_ids.size(0)) : output;
}

void QwenPleDecode::forward_idle(const QwenDpRows &dp) {
  // forward_idle: zero ids for this shard's MLP-synchronized rows.
  (void)materialize_embedding(
      at::zeros({dp.local_rows(), embedding_heads_},
                at::TensorOptions().device(device_).dtype(at::kLong)),
      &dp);
}

std::span<std::array<std::int64_t, 2>> QwenPleDecode::histories() {
  return state_pool_ ? state_pool_->ple_histories(state_layer_)
                     : std::span<std::array<std::int64_t, 2>>(local_histories_);
}

std::span<const std::array<std::int64_t, 2>> QwenPleDecode::histories() const {
  return state_pool_ ? std::as_const(*state_pool_).ple_histories(state_layer_)
                     : std::span<const std::array<std::int64_t, 2>>(local_histories_);
}

at::Tensor QwenPleDecode::grouped_norm(const at::Tensor &input,
                                       const at::Tensor &weight) const {
  // The JIT grouped_gemma_rmsnorm kernel (group hidden_size, a
  // multiple of 512).
  return qwen_grouped_gemma_rmsnorm(input.contiguous(), weight, config_.hidden_size, config_.rms_norm_eps, package_kernels_)
      .view({-1, config_.hc_count, config_.hidden_size});
}

at::Tensor QwenPleDecode::run_prefill_convolution(
    const at::Tensor &gated_norm, const at::Tensor &state_indices,
    const at::Tensor &sequence_ids, const at::Tensor &token_offsets,
    std::int64_t row_width) {
  const std::int64_t tokens = gated_norm.size(0);
  const std::int64_t batch = state_indices.size(0);
  if (gated_norm.dim() != 2 || gated_norm.size(1) != hyper_width_ ||
      gated_norm.scalar_type() != at::kBFloat16 ||
      gated_norm.device() != device_ || tokens <= 0 ||
      tokens > prefill_workspace_capacity_tokens_ || row_width <= 0 ||
      row_width > tokens || batch <= 0 ||
      sequence_ids.sizes() != at::IntArrayRef({tokens}) ||
      token_offsets.sizes() != at::IntArrayRef({tokens}) ||
      sequence_ids.scalar_type() != at::kLong ||
      token_offsets.scalar_type() != at::kLong ||
      state_indices.scalar_type() != at::kInt) {
    throw std::invalid_argument(
        "PLE prefill exceeds the reserved activation workspace");
  }
  // Short convolution (extend): scatter the rows into a
  // [requests, row_width, channels] grid, prepend each request's state, run the
  // depthwise dilated F.conv1d, gather the rows back and apply SiLU.
  at::Tensor padded = at::zeros({batch, row_width, hyper_width_}, gated_norm.options());
  padded.index_put_({sequence_ids, token_offsets}, gated_norm);
  const at::Tensor state =
      conv_state_.index_select(0, state_indices.to(at::kLong)).to(gated_norm.scalar_type());
  const at::Tensor conv_input = at::cat({state, padded.transpose(1, 2)}, -1);
  const at::Tensor conv_output =
      short_conv1d(conv_input, conv_weight_, config_.ngram_size)
          .transpose(1, 2);
  return at::silu(conv_output.index({sequence_ids, token_offsets}));
}

at::Tensor QwenPleDecode::forward(const at::Tensor &branch_states,
                                  const at::Tensor &token_ids,
                                  const at::Tensor &state_indices) {
  return forward_with_embedding(branch_states,
                                prepare_embedding(token_ids, state_indices),
                                state_indices);
}

at::Tensor QwenPleDecode::prepare_embedding(const at::Tensor &token_ids,
                                            const at::Tensor &state_indices) {
  const std::int64_t batch = token_ids.size(0);
  if (token_ids.dim() != 1 || state_indices.dim() != 1 ||
      state_indices.size(0) != batch || token_ids.device() != device_ ||
      state_indices.device() != device_ ||
      (token_ids.scalar_type() != at::kLong &&
       token_ids.scalar_type() != at::kInt) ||
      state_indices.scalar_type() != at::kInt) {
    throw std::invalid_argument("invalid Qwen4Exp PLE lookup inputs");
  }
  const auto cpu_long = at::TensorOptions().device(at::kCPU).dtype(at::kLong);
  const at::Tensor tokens_cpu = token_ids.to(cpu_long);
  const at::Tensor states_cpu = state_indices.to(cpu_long);
  const auto *tokens = tokens_cpu.const_data_ptr<std::int64_t>();
  const auto *states = states_cpu.const_data_ptr<std::int64_t>();
  const auto history = histories();
  last_lookup_ids_.clear();
  last_lookup_ids_device_ = at::Tensor{};
  last_lookup_ids_.reserve(batch);
  for (std::int64_t row = 0; row < batch; ++row) {
    if (states[row] < 0 ||
        states[row] >= static_cast<std::int64_t>(history.size())) {
      throw std::out_of_range("PLE state slot is out of range");
    }
    const auto ids = lookup_ids(tokens[row], states[row]);
    last_lookup_ids_.push_back(ids);
    history[states[row]] = {history[states[row]][1], tokens[row]};
  }
  return package_kernels_ ? lookup_ids_tensor(last_lookup_ids_)
                              : gather_embeddings(last_lookup_ids_);
}

at::Tensor QwenPleDecode::prepare_embedding_token(std::int64_t token_id,
                                                  std::int64_t state_slot) {
  if (state_slot < 0 ||
      state_slot >= static_cast<std::int64_t>(histories().size())) {
    throw std::out_of_range("PLE state slot is out of range");
  }
  const auto ids = lookup_ids(token_id, state_slot);
  last_lookup_ids_.clear();
  last_lookup_ids_device_ = at::Tensor{};
  last_lookup_ids_.push_back(ids);
  histories()[state_slot] = {histories()[state_slot][1], token_id};
  return package_kernels_ ? lookup_ids_tensor(last_lookup_ids_)
                              : gather_embedding(ids).unsqueeze(0);
}

void QwenPleDecode::upload_history(std::int64_t state_slot) {
  if (state_slot < 0 ||
      state_slot >= static_cast<std::int64_t>(histories().size())) {
    throw std::out_of_range("PLE state slot is out of range");
  }
  if (!history_device_.defined()) {
    history_device_ = at::zeros(
        {static_cast<std::int64_t>(histories().size()), 2},
        at::TensorOptions().device(device_).dtype(at::kLong));
  }
  const auto &history = histories()[static_cast<std::size_t>(state_slot)];
  history_device_.select(0, state_slot)
      .copy_(at::tensor({history[0], history[1]},
                        at::TensorOptions().dtype(at::kLong)),
             /*non_blocking=*/true);
}

at::Tensor
QwenPleDecode::target_verify_context(const at::Tensor &state_slots) const {
  if (!history_device_.defined() || state_slots.dim() != 1 ||
      state_slots.scalar_type() != at::kLong ||
      state_slots.device() != device_) {
    throw std::invalid_argument("invalid target-verify PLE context slots");
  }
  return history_device_.index_select(0, state_slots);
}

void QwenPleDecode::advance_history_device(const at::Tensor &state_slots,
                                           const at::Tensor &tokens,
                                           const at::Tensor &counts) {
  if (!history_device_.defined() || state_slots.dim() != 1 ||
      tokens.dim() != 2 || tokens.size(0) != state_slots.size(0) ||
      counts.sizes() != state_slots.sizes() ||
      state_slots.scalar_type() != at::kLong ||
      tokens.scalar_type() != at::kLong || counts.scalar_type() != at::kLong) {
    throw std::invalid_argument("invalid PLE history advance");
  }
  // [h0, h1, t0 .. t(w-1)]: after consuming c tokens the history is columns
  // c and c + 1.
  const at::Tensor sequence =
      at::cat({history_device_.index_select(0, state_slots), tokens}, 1);
  const at::Tensor columns =
      counts.unsqueeze(1) + at::arange(2, counts.options()).unsqueeze(0);
  history_device_.index_copy_(0, state_slots, sequence.gather(1, columns));
}

void QwenPleDecode::reserve_verify_context(std::int64_t rows, std::int64_t steps) {
  if (!state_pool_ || rows <= 0 || steps <= 0)
    throw std::logic_error("PLE verify context requires a bound state pool");
  if (!history_device_.defined())
    history_device_ = at::zeros({static_cast<std::int64_t>(histories().size()), 2},
                                at::TensorOptions().device(device_).dtype(at::kLong));
  verify_context_ = at::zeros({rows, steps, 2}, history_device_.options());
  state_pool_->bind_ngram_context(history_device_, verify_context_);
}

void QwenPleDecode::write_verify_context(const at::Tensor &state_slots,
                                         const at::Tensor &tokens) {
  const auto rows = state_slots.numel();
  if (!verify_context_.defined() || state_slots.dim() != 1 ||
      state_slots.scalar_type() != at::kLong || rows > verify_context_.size(0) ||
      tokens.numel() != rows * verify_context_.size(1))
    throw std::invalid_argument("invalid PLE verify context rows");
  const auto steps = verify_context_.size(1);
  // cat(history, tokens).unfold(1, context_len, 1)[:, 1:].
  const at::Tensor sequence = at::cat(
      {history_device_.index_select(0, state_slots),
       tokens.to(device_, at::kLong).view({rows, steps})}, 1);
  verify_context_.narrow(0, 0, rows).copy_(sequence.unfold(1, 2, 1).narrow(1, 1, steps));
}

void QwenPleDecode::advance_history(std::int64_t state_slot,
                                    std::span<const std::int64_t> tokens) {
  if (state_slot < 0 ||
      state_slot >= static_cast<std::int64_t>(histories().size())) {
    throw std::out_of_range("PLE state slot is out of range");
  }
  // The n-gram history is the last two consumed tokens, as the commit scatter
  // leaves it.
  auto &history = histories()[state_slot];
  for (const std::int64_t token : tokens)
    history = {history[1], token};
}

at::Tensor
QwenPleDecode::forward_with_embedding(const at::Tensor &branch_states,
                                      const at::Tensor &prepared_embedding,
                                      const at::Tensor &state_indices,
                                      const QwenDpRows *dp) {
  const at::Tensor embedding = materialize_embedding(prepared_embedding, dp);
  const std::int64_t batch = branch_states.size(0);
  if (branch_states.dim() != 2 || branch_states.size(1) != hyper_width_ ||
      branch_states.scalar_type() != at::kBFloat16 ||
      branch_states.device() != device_ || embedding.dim() != 2 ||
      embedding.sizes() != at::IntArrayRef({batch, config_.ple_embed_dim}) ||
      embedding.scalar_type() != at::kBFloat16 ||
      embedding.device() != device_ || state_indices.dim() != 1 ||
      state_indices.size(0) != batch || state_indices.device() != device_ ||
      state_indices.scalar_type() != at::kInt) {
    throw std::invalid_argument("invalid Qwen4Exp prepared PLE inputs");
  }
  const at::Tensor key =
      key_proj_->forward(embedding);
  const at::Tensor value =
      value_proj_->forward(embedding);
  const at::Tensor key_norm = grouped_norm(key, norm_key_weight_);
  const at::Tensor query_norm = grouped_norm(branch_states, norm_query_weight_);
  at::Tensor gate = (key_norm * query_norm).sum(-1, true) /
                    std::sqrt(static_cast<double>(config_.hidden_size));
  gate = at::sigmoid(at::sign(gate) *
                     at::sqrt(at::clamp_min(at::abs(gate), config_.rms_norm_eps)));
  const at::Tensor gated = gate * value.unsqueeze(1);
  const at::Tensor gated_norm =
      grouped_norm(gated, norm_conv_weight_).flatten(1);
  dump_ple(prefix_, key, value, key_norm, query_norm, gated_norm);
  const at::Tensor state_long = state_indices.to(at::kLong);
  const at::Tensor previous = conv_state_.index_select(0, state_long);
  const at::Tensor conv_input =
      at::cat({previous, gated_norm.unsqueeze(-1)}, 2);
  // Short convolution (decode): F.conv1d over [state, x].
  const at::Tensor convolution =
      short_conv1d(conv_input, conv_weight_, config_.ngram_size)
          .squeeze(-1);
  conv_state_.index_copy_(0, state_long, conv_input.narrow(2, 1, state_width_));
  const at::Tensor output = gated.flatten(1) + at::silu(convolution);
  return branch_states + output;
}

at::Tensor QwenPleDecode::forward_prefill(const at::Tensor &branch_states,
                                          const at::Tensor &token_ids,
                                          const at::Tensor &state_indices,
                                          const QwenExtendTrack *track) {
  const std::int64_t tokens_count = branch_states.size(0);
  if (branch_states.dim() != 2 || tokens_count <= 0 ||
      branch_states.size(1) != hyper_width_ ||
      branch_states.scalar_type() != at::kBFloat16 ||
      branch_states.device() != device_ || token_ids.dim() != 1 ||
      token_ids.size(0) != tokens_count || token_ids.device() != device_ ||
      (token_ids.scalar_type() != at::kLong &&
       token_ids.scalar_type() != at::kInt) ||
      state_indices.dim() != 1 || state_indices.size(0) != 1 ||
      state_indices.device() != device_ ||
      state_indices.scalar_type() != at::kInt) {
    throw std::invalid_argument("invalid Qwen4Exp PLE prefill inputs");
  }
  const std::int64_t state_slot =
      state_indices.to(at::kCPU).item<std::int32_t>();
  if (state_slot < 0 ||
      state_slot >= static_cast<std::int64_t>(histories().size())) {
    throw std::out_of_range("PLE prefill state slot is out of range");
  }
  const at::Tensor tokens_cpu = token_ids.to(at::kCPU).to(at::kLong);
  const auto *tokens = tokens_cpu.const_data_ptr<std::int64_t>();
  last_lookup_ids_.clear();
  last_lookup_ids_device_ = at::Tensor{};
  last_lookup_ids_.reserve(tokens_count);
  const bool tracked = track != nullptr && track->slots.at(0) >= 0;
  const std::int64_t track_offset = tracked ? track->aligned_offset(0, tokens_count) : -1;
  // The track slot's n-gram context is the history after the first track_offset
  // tokens.
  std::array<std::int64_t, 2> track_history = histories()[state_slot];
  for (std::int64_t token = 0; token < tokens_count; ++token) {
    last_lookup_ids_.push_back(lookup_ids(tokens[token], state_slot));
    histories()[state_slot] = {histories()[state_slot][1], tokens[token]};
    if (token + 1 == track_offset) track_history = histories()[state_slot];
  }
  if (tracked) histories()[track->slots[0]] = track_history;
  const at::Tensor embedding =
      package_kernels_
          ? materialize_embedding(lookup_ids_tensor(last_lookup_ids_))
          : gather_embeddings(last_lookup_ids_);
  return forward_prefill_with_embedding(branch_states, embedding,
                                        state_indices, false, track);
}

at::Tensor QwenPleDecode::forward_prefill_with_embedding(
    const at::Tensor &branch_states, const at::Tensor &prepared_embedding,
    const at::Tensor &state_indices, bool target_verify, const QwenExtendTrack *track) {
  const at::Tensor embedding = materialize_embedding(prepared_embedding);
  const std::int64_t tokens_count = branch_states.size(0);
  if (branch_states.dim() != 2 || tokens_count <= 0 ||
      branch_states.size(1) != hyper_width_ ||
      branch_states.scalar_type() != at::kBFloat16 ||
      branch_states.device() != device_ || embedding.dim() != 2 ||
      embedding.sizes() !=
          at::IntArrayRef({tokens_count, config_.ple_embed_dim}) ||
      embedding.scalar_type() != at::kBFloat16 ||
      embedding.device() != device_ || state_indices.dim() != 1 ||
      state_indices.size(0) < 1 ||
      (state_indices.size(0) != 1 &&
       (!target_verify || tokens_count % state_indices.size(0) != 0)) ||
      state_indices.device() != device_ ||
      state_indices.scalar_type() != at::kInt) {
    throw std::invalid_argument(
        "invalid prepared Qwen4Exp PLE prefill inputs");
  }
  // TARGET_VERIFY: state_indices.size(0) requests of equal row counts.
  const std::int64_t requests = state_indices.size(0);
  const std::int64_t rows_per_request = tokens_count / requests;
  const at::Tensor key =
      key_proj_->forward(embedding);
  const at::Tensor value =
      value_proj_->forward(embedding);
  const at::Tensor key_norm = grouped_norm(key, norm_key_weight_);
  const at::Tensor query_norm = grouped_norm(branch_states, norm_query_weight_);
  at::Tensor gated;
  if (target_verify && package_kernels_) {
    gated = at::empty_like(key_norm);
    TritonLaunchArgs args;
    args.pointer(key_norm).pointer(query_norm).pointer(value).pointer(gated)
        .constexpr_int(config_.hidden_size).constexpr_int(hyper_width_ / config_.hidden_size)
        .constexpr_int(std::bit_ceil(static_cast<std::uint64_t>(config_.hidden_size)));
    package_kernels_->launch_triton(
        "_qwen4_gate_reduce_kernel", args,
        "{'enable_fp_fusion': False, 'debug': False, 'instrumentation_mode': ''}",
        {static_cast<std::uint32_t>(tokens_count * (hyper_width_ / config_.hidden_size)), 1, 1},
        reinterpret_cast<CUstream>(c10::cuda::getCurrentCUDAStream(device_.index()).stream()));
  } else {
    at::Tensor gate = (key_norm * query_norm).sum(-1, true) /
                      std::sqrt(static_cast<double>(config_.hidden_size));
    gate = at::sigmoid(at::sign(gate) *
                       at::sqrt(at::clamp_min(at::abs(gate), config_.rms_norm_eps)));
    gated = gate * value.unsqueeze(1);
  }
  const at::Tensor gated_norm =
      grouped_norm(gated, norm_conv_weight_).flatten(1);
  dump_ple(prefix_, key, value, key_norm, query_norm, gated_norm);

  if (!target_verify && packaged_varlen_ple(package_kernels_) &&
      state_width_ > 0 && state_width_ <= 16) {
    const auto options = state_indices.options().dtype(at::kLong);
    const auto slots = state_indices.to(at::kLong);
    const auto query_start = at::arange(2, options) * tokens_count;
    const auto requests_map = at::zeros({tokens_count}, options);
    const auto offsets = at::arange(tokens_count, options);
    const auto [track_slots, track_offsets] = ple_track_tensors(track, {tokens_count}, device_);
    const auto convolution = qwen_ple_varlen_convolution(*package_kernels_, gated_norm,
        conv_weight_, conv_state_, slots, query_start, requests_map, offsets,
        config_.ngram_size, track_slots, track_offsets);
    return branch_states + (gated.flatten(1) + at::silu(convolution));
  }

  if (target_verify && package_kernels_ && rows_per_request <= 32) {
    if (!state_pool_ || !state_pool_->speculative_reserved() ||
        state_pool_->speculative_steps() != rows_per_request ||
        state_pool_->speculative_rows() < requests)
      throw std::logic_error("PLE TARGET_VERIFY speculative state is missing");
    const at::Tensor intermediate =
        state_pool_->packed_ple_intermediate_convolution_windows().select(
            0, static_cast<std::int64_t>(state_layer_));
    // Graph padding uses the reserved dummy state slot. Real requests have one
    // valid token per verify step (a uniform verify batch).
    const at::Tensor valid = state_indices.ne(0).unsqueeze(1)
                                 .expand({requests, rows_per_request})
                                 .contiguous().view({tokens_count});
    const at::Tensor conv_input = at::empty(
        {requests, hyper_width_, state_width_ + rows_per_request}, gated_norm.options());
    const auto stream = reinterpret_cast<CUstream>(
        c10::cuda::getCurrentCUDAStream(device_.index()).stream());
    const std::int64_t work = hyper_width_ * std::max(
        state_width_ + rows_per_request, rows_per_request * state_width_);
    TritonLaunchArgs prepare;
    prepare.pointer(gated_norm).pointer(conv_state_).pointer(state_indices)
        .pointer(valid).pointer(conv_input).pointer(intermediate)
        .integer(conv_state_.stride(0)).integer(conv_state_.stride(1))
        .integer(conv_state_.stride(2)).integer(state_indices.stride(0))
        .integer(intermediate.stride(0)).integer(intermediate.stride(1))
        .integer(intermediate.stride(2)).integer(intermediate.stride(3))
        .constexpr_int(hyper_width_).constexpr_int(rows_per_request)
        .constexpr_int(state_width_).constexpr_bool(true).constexpr_int(256);
    package_kernels_->launch_triton(
        "_qwen4_verify_conv_prepare_kernel", prepare,
        "{'debug': False, 'instrumentation_mode': ''}",
        {static_cast<std::uint32_t>(requests),
         static_cast<std::uint32_t>((work + 255) / 256), 1}, stream);
    const at::Tensor convolution = short_conv1d(conv_input, conv_weight_, config_.ngram_size);
    const at::Tensor residual = gated.flatten(1);
    at::Tensor output = at::empty_like(gated_norm);
    TritonLaunchArgs finish;
    finish.pointer(convolution).pointer(residual).pointer(valid).pointer(output)
        .integer(output.numel()).constexpr_int(hyper_width_)
        .constexpr_int(rows_per_request).constexpr_int(256);
    package_kernels_->launch_triton(
        "_qwen4_verify_conv_finish_kernel", finish,
        "{'enable_fp_fusion': False, 'debug': False, 'instrumentation_mode': ''}",
        {static_cast<std::uint32_t>((output.numel() + 255) / 256), 1, 1}, stream);
    return branch_states + output;
  }

  // The chunked-prefill causal convolution consumes the final nine normalized
  // values from the preceding chunk. reset_state() initializes this history to
  // zero, so the same path also covers the first chunk.
  const at::Tensor state_long = state_indices.to(at::kLong);
  // [requests, state_width_, width]: each request's committed history.
  const at::Tensor previous = conv_state_.index_select(0, state_long)
                                  .transpose(1, 2)
                                  .contiguous();
  at::Tensor sequence_ids =
      prefill_sequence_ids_.narrow(0, 0, tokens_count);
  at::Tensor token_offsets =
      prefill_token_offsets_.narrow(0, 0, tokens_count);
  const at::Tensor rows = prefill_identity_offsets_.narrow(0, 0, tokens_count);
  if (requests == 1) {
    sequence_ids.zero_();
    token_offsets.copy_(rows);
  } else {
    at::floor_divide_out(sequence_ids, rows, rows_per_request);
    at::remainder_out(token_offsets, rows, rows_per_request);
  }
  const at::Tensor convolution = run_prefill_convolution(
      gated_norm, state_indices, sequence_ids, token_offsets, rows_per_request);
  if (target_verify) {
    if (!state_pool_ || !state_pool_->speculative_reserved() ||
        state_pool_->speculative_steps() != rows_per_request ||
        state_pool_->speculative_rows() < requests)
      throw std::logic_error("PLE TARGET_VERIFY speculative state is missing");
    // Short convolution in TARGET_VERIFY: the live state stays the committed
    // prefix; the state after each verified token is a nine-wide window of
    // [previous nine | the verified rows], stored deduplicated (step t =
    // columns t .. t + 8) for the commit scatter.
    const at::Tensor windows =
        at::cat({previous,
                 gated_norm.view({requests, rows_per_request, -1})},
                1)
            .narrow(1, 1, state_width_ + rows_per_request - 1);
    state_pool_->ple_intermediate_convolution(state_layer_)
        .narrow(0, 0, requests)
        .copy_(windows.transpose(1, 2));
  } else {
    const at::Tensor history = previous.select(0, 0);
    const at::Tensor final_history =
        tokens_count >= state_width_
            ? gated_norm.narrow(0, tokens_count - state_width_, state_width_)
            : at::cat({history.narrow(0, tokens_count,
                                     state_width_ - tokens_count),
                       gated_norm},
                      0);
    if (track != nullptr && track->any())
      track_convolution(gated_norm, history, {0}, {tokens_count}, *track);
    conv_state_.index_copy_(0, state_long,
                            final_history.transpose(0, 1).unsqueeze(0));
  }
  // The PLE output (gated_value + conv_output) is added to the hidden states as
  // one term.
  return branch_states + (gated.flatten(1) + convolution);
}

at::Tensor QwenPleDecode::forward_target_verify_with_context(
    const at::Tensor &branch_states, const at::Tensor &token_ids,
    const at::Tensor &history_context, const at::Tensor &state_indices,
    const QwenDpRows *dp) {
  // history_context [requests, 2] (each request's last two consumed tokens),
  // token_ids the requests' verify rows in order.
  const std::int64_t requests =
      history_context.dim() == 2 ? history_context.size(0) : 0;
  if (!package_kernels_ || requests <= 0 || token_ids.dim() != 1 ||
      token_ids.size(0) % requests != 0 ||
      token_ids.scalar_type() != at::kLong || token_ids.device() != device_ ||
      history_context.size(1) != 2 ||
      history_context.scalar_type() != at::kLong ||
      history_context.device() != device_ ||
      state_indices.sizes() != at::IntArrayRef({requests})) {
    throw std::invalid_argument("invalid target-verify PLE context inputs");
  }
  const std::int64_t rows = token_ids.size(0);
  const at::Tensor sequence =
      at::cat({history_context, token_ids.view({requests, rows / requests})}, 1);
  const at::Tensor contexts =
      sequence.unfold(1, 3, 1).reshape({rows, 3}).contiguous();
  const at::Tensor lookup_ids = ngram_lookup_ids(contexts);
  return forward_prefill_with_embedding(
      branch_states, materialize_embedding(lookup_ids, dp), state_indices,
      /*target_verify=*/true);
}

at::Tensor QwenPleDecode::ngram_lookup_ids(const at::Tensor &contexts) const {
  const std::int64_t rows = contexts.size(0);
  at::Tensor lookup_ids = at::empty(
      {rows, embedding_heads_},
      at::TensorOptions().device(device_).dtype(at::kLong));
  // _qwen4_ngram_hash_kernel: NGRAM_SIZE 3, HEADS_PER_NGRAM 8, NGRAM_HEADS 16,
  // BLOCK_SIZE 256, grid cdiv(num_outputs, BLOCK_SIZE), num_warps 4.
  constexpr std::int64_t kHashBlock = 256;
  const std::int64_t num_outputs = lookup_ids.numel();
  TritonLaunchArgs args;
  args.pointer(contexts).pointer(multipliers_gpu_).pointer(vocab_sizes_gpu_)
      .pointer(offsets_gpu_).pointer(lookup_ids).integer(num_outputs)
      .integer(eos_token_id_).constexpr_int(contexts.size(1))
      .constexpr_int(embedding_heads_ / 2).constexpr_int(embedding_heads_)
      .constexpr_int(kHashBlock);
  package_kernels_->launch_triton(
      "_qwen4_ngram_hash_kernel", args,
      "{'num_warps': 4, 'debug': False, 'instrumentation_mode': ''}",
      {static_cast<std::uint32_t>((num_outputs + kHashBlock - 1) / kHashBlock),
       1, 1},
      reinterpret_cast<CUstream>(
          c10::cuda::getCurrentCUDAStream(device_.index()).stream()));
  return lookup_ids;
}

at::Tensor QwenPleDecode::prepare_embedding_device(const at::Tensor &token_ids,
                                                   const at::Tensor &state_indices) {
  // The decode n-gram path on the device (fused_qwen4_ngram_hash over each
  // request's last two consumed tokens and the new one), so a decode step can
  // launch before the previous step's token reaches the host.
  const std::int64_t batch = token_ids.size(0);
  if (!package_kernels_ || !history_device_.defined() || token_ids.dim() != 1 ||
      token_ids.scalar_type() != at::kLong || token_ids.device() != device_ ||
      state_indices.sizes() != at::IntArrayRef({batch}) ||
      state_indices.device() != device_) {
    throw std::invalid_argument("invalid device PLE decode inputs");
  }
  const at::Tensor slots = state_indices.to(at::kLong);
  const at::Tensor contexts =
      at::cat({history_device_.index_select(0, slots), token_ids.view({batch, 1})}, 1)
          .contiguous();
  const at::Tensor lookup_ids = ngram_lookup_ids(contexts);
  advance_history_device(slots, token_ids.view({batch, 1}),
                         at::ones({batch}, slots.options()));
  return lookup_ids;
}

at::Tensor QwenPleDecode::forward_prefill_packed(
    const at::Tensor &branch_states, const at::Tensor &token_ids,
    const at::Tensor &state_indices,
    const std::vector<std::int32_t> &start_locs,
    const std::vector<std::int32_t> &sequence_lens,
    const std::vector<std::int64_t> &state_slots,
    const QwenExtendTrack *track, PackedNgramPlan *plan,
    const at::Tensor &host_input_ids, const QwenDpRows *dp) {
  const std::int64_t tokens_count = branch_states.size(0);
  const std::int64_t batch = static_cast<std::int64_t>(sequence_lens.size());
  if (track != nullptr && (track->slots.size() != sequence_lens.size() ||
                           track->track_lengths.size() != sequence_lens.size())) {
    throw std::invalid_argument("packed PLE extend track does not match the rows");
  }
  if (branch_states.dim() != 2 || tokens_count <= 0 ||
      branch_states.size(1) != hyper_width_ ||
      branch_states.scalar_type() != at::kBFloat16 ||
      branch_states.device() != device_ || token_ids.dim() != 1 ||
      token_ids.size(0) != tokens_count || token_ids.device() != device_ ||
      (token_ids.scalar_type() != at::kLong &&
       token_ids.scalar_type() != at::kInt) ||
      batch <= 0 || start_locs.size() != sequence_lens.size() ||
      state_slots.size() != sequence_lens.size() || state_indices.dim() != 1 ||
      state_indices.size(0) != batch || state_indices.device() != device_ ||
      state_indices.scalar_type() != at::kInt) {
    throw std::invalid_argument("invalid packed Qwen4Exp PLE prefill inputs");
  }

  std::vector<std::int64_t> starts;
  std::vector<std::int64_t> lengths;
  starts.reserve(batch);
  lengths.reserve(batch);
  std::int64_t expected_start = 0;
  for (std::int64_t sequence = 0; sequence < batch; ++sequence) {
    const std::int64_t start = start_locs[sequence];
    const std::int64_t length = sequence_lens[sequence];
    if (start != expected_start || length <= 0 ||
        start > tokens_count - length) {
      throw std::invalid_argument(
          "packed PLE rows must be contiguous and request-major");
    }
    starts.push_back(start);
    lengths.push_back(length);
    expected_start += length;
  }
  if (expected_start != tokens_count) {
    throw std::invalid_argument(
        "packed PLE metadata does not cover every token row");
  }
  const auto history = histories();
  std::vector<bool> seen_slots(history.size(), false);
  last_lookup_ids_.clear();
  last_lookup_ids_device_ = at::Tensor{};
  last_lookup_ids_.reserve(tokens_count);
  for (std::int64_t sequence = 0; sequence < batch; ++sequence) {
    const std::int64_t state_slot = state_slots.at(sequence);
    if (state_slot < 0 ||
        state_slot >= static_cast<std::int64_t>(history.size())) {
      throw std::out_of_range("packed PLE state slot is out of range");
    }
    if (seen_slots[state_slot]) {
      throw std::invalid_argument(
          "packed PLE sequences must use distinct state slots");
    }
    seen_slots[state_slot] = true;
  }

  std::vector<std::vector<std::int64_t>> initial_history;
  initial_history.reserve(batch);
  for (const auto slot : state_slots)
    initial_history.push_back({history[slot][0], history[slot][1]});
  PackedNgramPlan local_plan;
  auto &inputs = plan ? *plan : local_plan;
  inputs.prepare(token_ids, state_indices, start_locs, sequence_lens, initial_history,
                 host_input_ids);
  const auto *tokens = inputs.host_tokens.const_data_ptr<std::int64_t>();

  for (std::int64_t sequence = 0; sequence < batch; ++sequence) {
    const std::int64_t state_slot = state_slots.at(sequence);
    std::array<std::int64_t, 2> rolling_history = history[state_slot];
    const bool tracked = track != nullptr && track->slots[sequence] >= 0;
    const std::int64_t track_offset =
        tracked ? track->aligned_offset(sequence, lengths[sequence]) : -1;
    std::array<std::int64_t, 2> track_history = rolling_history;
    const std::int64_t end = starts[sequence] + lengths[sequence];
    for (std::int64_t row = starts[sequence]; row < end; ++row) {
      if (!package_kernels_)
        last_lookup_ids_.push_back(lookup_ids(tokens[row], rolling_history));
      rolling_history = {rolling_history[1], tokens[row]};
      if (row - starts[sequence] + 1 == track_offset) track_history = rolling_history;
    }
    // Commit each request's n-gram state once, after all of its packed rows.
    history[state_slot] = rolling_history;
    if (tracked) history[track->slots[sequence]] = track_history;
  }

  // The shared forward plan supplies device contexts to the existing hash and
  // pinned-table gather. Host hashing remains a component-test path.
  if (package_kernels_) last_lookup_ids_device_ = ngram_lookup_ids(inputs.contexts);
  if (dp && !package_kernels_)
    throw std::logic_error("Qwen4Exp packed PLE under attention DP requires the kernel package");
  const at::Tensor embedding = package_kernels_
      ? materialize_embedding(last_lookup_ids_device_, dp)
      : gather_embeddings(last_lookup_ids_);
  const at::Tensor key =
      key_proj_->forward(embedding);
  const at::Tensor value =
      value_proj_->forward(embedding);
  const at::Tensor key_norm = grouped_norm(key, norm_key_weight_);
  const at::Tensor query_norm = grouped_norm(branch_states, norm_query_weight_);
  at::Tensor gate = (key_norm * query_norm).sum(-1, true) /
                    std::sqrt(static_cast<double>(config_.hidden_size));
  gate = at::sigmoid(at::sign(gate) *
                     at::sqrt(at::clamp_min(at::abs(gate), config_.rms_norm_eps)));
  const at::Tensor gated = gate * value.unsqueeze(1);
  const at::Tensor gated_norm =
      grouped_norm(gated, norm_conv_weight_).flatten(1);
  dump_ple(prefix_, key, value, key_norm, query_norm, gated_norm);

  const auto gpu_long = at::TensorOptions().device(device_).dtype(at::kLong);
  const auto &sequence_ids = inputs.sequence_ids;
  const auto &token_offsets = inputs.token_offsets;
  const auto &starts_gpu = inputs.starts_gpu;
  const auto &lengths_gpu = inputs.lengths_gpu;
  const auto &state_long = inputs.state_long;
  if (packaged_varlen_ple(package_kernels_) && state_width_ > 0 && state_width_ <= 16) {
    const auto query_start = at::cat({starts_gpu, (starts_gpu + lengths_gpu).slice(0, batch - 1, batch)});
    const auto [track_slots, track_offsets] = ple_track_tensors(track, lengths, device_);
    const auto convolution = qwen_ple_varlen_convolution(*package_kernels_, gated_norm,
        conv_weight_, conv_state_, state_long, query_start, sequence_ids, token_offsets,
        config_.ngram_size, track_slots, track_offsets);
    return branch_states + (gated.flatten(1) + at::silu(convolution));
  }
  const at::Tensor previous =
      conv_state_.index_select(0, state_long).transpose(1, 2).contiguous();
  const at::Tensor previous_rows =
      previous.view({batch * state_width_, hyper_width_});

  const at::Tensor convolution = run_prefill_convolution(
      gated_norm, state_indices, sequence_ids, token_offsets,
      *std::max_element(lengths.begin(), lengths.end()));

  // Gather each request's final nine columns without padding to max length,
  // then update all distinct recurrent slots in one index_copy_.
  const at::Tensor state_columns = at::arange(state_width_, gpu_long);
  const at::Tensor combined_positions =
      lengths_gpu.unsqueeze(1) + state_columns.unsqueeze(0);
  const at::Tensor sequence_grid =
      at::arange(batch, gpu_long).unsqueeze(1).expand({batch, state_width_});
  const at::Tensor previous_indices =
      (sequence_grid * state_width_ +
       at::clamp(combined_positions, 0, state_width_ - 1))
          .reshape({-1});
  const at::Tensor current_indices =
      (starts_gpu.unsqueeze(1) +
       at::clamp_min(combined_positions - state_width_, 0))
          .reshape({-1});
  const at::Tensor final_history_rows =
      at::where((combined_positions < state_width_).reshape({-1, 1}),
                previous_rows.index_select(0, previous_indices),
                gated_norm.index_select(0, current_indices));
  const at::Tensor final_history =
      final_history_rows.view({batch, state_width_, hyper_width_})
          .transpose(1, 2)
          .contiguous();
  if (track != nullptr && track->any())
    track_convolution(gated_norm, previous_rows, starts, lengths, *track);
  conv_state_.index_copy_(0, state_long, final_history);

  // The PLE output (gated_value + conv_output) is added to the hidden states as
  // one term.
  return branch_states + (gated.flatten(1) + convolution);
}

void QwenPleDecode::track_convolution(const at::Tensor &gated_norm,
                                      const at::Tensor &previous_rows,
                                      const std::vector<std::int64_t> &starts,
                                      const std::vector<std::int64_t> &lengths,
                                      const QwenExtendTrack &track) {
  // previous_rows: [rows * state_width_, width], row r's committed window.
  std::vector<std::int64_t> previous_index, current_index, from_previous, slots;
  for (std::size_t row = 0; row < starts.size(); ++row) {
    if (track.slots[row] < 0) continue;
    const std::int64_t offset = track.aligned_offset(row, lengths[row]);
    for (std::int64_t column = 0; column < state_width_; ++column) {
      const std::int64_t position = offset + column;  // in [previous nine | rows]
      from_previous.push_back(position < state_width_ ? 1 : 0);
      previous_index.push_back(static_cast<std::int64_t>(row) * state_width_ +
                               std::min<std::int64_t>(position, state_width_ - 1));
      current_index.push_back(starts[row] + std::max<std::int64_t>(position - state_width_, 0));
    }
    slots.push_back(track.slots[row]);
  }
  if (slots.empty()) return;
  const auto long_options = at::TensorOptions().dtype(at::kLong);
  const at::Tensor previous_gpu = at::tensor(previous_index, long_options).to(device_);
  const at::Tensor current_gpu = at::tensor(current_index, long_options).to(device_);
  const at::Tensor mask = at::tensor(from_previous, long_options).to(device_).to(at::kBool);
  const at::Tensor rows = at::where(mask.unsqueeze(1), previous_rows.index_select(0, previous_gpu),
                                    gated_norm.index_select(0, current_gpu));
  const auto count = static_cast<std::int64_t>(slots.size());
  conv_state_.index_put_({at::tensor(slots, long_options).to(device_)},
                         rows.view({count, state_width_, hyper_width_})
                             .transpose(1, 2)
                             .to(conv_state_.scalar_type()));
}

const std::vector<std::array<std::int64_t, 16>> &
QwenPleDecode::last_lookup_ids() const {
  if (last_lookup_ids_.empty() && last_lookup_ids_device_.defined()) {
    const auto host = last_lookup_ids_device_.to(at::kCPU).contiguous();
    const auto *ids = host.const_data_ptr<std::int64_t>();
    last_lookup_ids_.resize(host.size(0));
    for (std::int64_t row = 0; row < host.size(0); ++row)
      std::copy_n(ids + row * embedding_heads_, embedding_heads_,
                  last_lookup_ids_[row].begin());
  }
  return last_lookup_ids_;
}

} // namespace qvac_grid
