#include "qvac_grid/sampling/penaltylib.h"
#include "qvac_grid/utils/confidential_compute.h"

#include <algorithm>
#include <limits>
#include <stdexcept>

namespace qvac_grid {
namespace {

// Host values to the device without waiting for the stream (a pinned copy
// on CUDA devices).
template <typename T>
at::Tensor to_device_async(const std::vector<T>& values, at::ScalarType type,
                           const at::Device& device) {
  at::Tensor host = at::tensor(values, type);
  if (is_pin_memory_available(device)) host = host.pin_memory();
  return host.to(device, /*non_blocking=*/true);
}

}  // namespace

BatchedPenalizerOrchestrator::BatchedPenalizerOrchestrator(std::int64_t vocab_size,
                                                           const at::Device& device)
    : vocab_size_(vocab_size), device_(device) {
  if (vocab_size <= 0) throw std::invalid_argument("penalizers need a vocabulary size");
}

void BatchedPenalizerOrchestrator::allocate(Kind kind) {
  const auto f32 = at::TensorOptions().device(device_).dtype(at::kFloat);
  const auto i32 = f32.dtype(at::kInt);
  Penalizer& penalizer = penalizers_[kind];
  penalizer.host_values.assign(static_cast<std::size_t>(capacity_),
                               kind == kRepetition ? 1.0F : 0.0F);
  switch (kind) {
    case kFrequency:
    case kPresence:
      penalizer.cumulated = at::zeros({capacity_, vocab_size_}, f32);
      penalizer.values = at::zeros({capacity_, 1}, f32);
      break;
    case kRepetition:
      penalizer.cumulated = at::ones({capacity_, vocab_size_}, f32);
      penalizer.values = at::ones({capacity_, 1}, f32);
      break;
    case kMinNew:
      penalizer.cumulated = at::zeros({capacity_, vocab_size_}, f32);
      penalizer.values = at::zeros({capacity_, 1}, i32);
      penalizer.lengths = at::zeros({capacity_, 1}, i32);
      break;
    case kKinds:
      throw std::logic_error("invalid penalizer");
  }
}

void BatchedPenalizerOrchestrator::ensure_capacity(std::int64_t rows) {
  if (rows <= capacity_) return;
  const std::int64_t previous = capacity_;
  capacity_ = std::max(rows, 2 * capacity_);
  for (std::size_t kind = 0; kind < kKinds; ++kind) {
    Penalizer old = penalizers_[kind];
    if (!old.cumulated.defined()) continue;
    allocate(static_cast<Kind>(kind));
    Penalizer& grown = penalizers_[kind];
    grown.cumulated.narrow(0, 0, previous).copy_(old.cumulated);
    grown.values.narrow(0, 0, previous).copy_(old.values);
    if (old.lengths.defined()) grown.lengths.narrow(0, 0, previous).copy_(old.lengths);
    std::copy(old.host_values.begin(), old.host_values.end(), grown.host_values.begin());
  }
  uses_.resize(static_cast<std::size_t>(capacity_));
  // Lowest rows first.
  for (std::int64_t row = capacity_ - 1; row >= previous; --row) free_rows_.push_back(row);
}

void BatchedPenalizerOrchestrator::reset_row(Kind kind, std::int64_t row) {
  Penalizer& penalizer = penalizers_[kind];
  const double neutral = kind == kRepetition ? 1.0 : 0.0;
  penalizer.cumulated.select(0, row).fill_(neutral);
  penalizer.values.select(0, row).fill_(neutral);
  if (penalizer.lengths.defined()) penalizer.lengths.select(0, row).zero_();
  penalizer.host_values[static_cast<std::size_t>(row)] = static_cast<float>(neutral);
}

void BatchedPenalizerOrchestrator::invalidate_batch() const noexcept {
  batch_valid_ = false;
  batch_rows_.clear();
  batch_index_ = at::Tensor();
  for (at::Tensor& rows : batch_cumulated_) rows = at::Tensor();
}

std::int64_t BatchedPenalizerOrchestrator::prepare(const ResolvedSamplingParameters& params,
                                                   std::span<const std::int64_t> stop_token_ids) {
  // The penalizers these parameters require.
  std::array<bool, kKinds> uses{};
  uses[kFrequency] = params.frequency_penalty != 0.0F;
  uses[kPresence] = params.presence_penalty != 0.0F;
  uses[kRepetition] = params.repetition_penalty != 1.0F;
  uses[kMinNew] = params.min_new_tokens > 0;
  if (uses == std::array<bool, kKinds>{}) return -1;
  invalidate_batch();
  if (free_rows_.empty()) ensure_capacity(capacity_ + 1);
  const std::int64_t row = free_rows_.back();
  free_rows_.pop_back();
  for (std::size_t kind = 0; kind < kKinds; ++kind) {
    if (uses[kind] && !penalizers_[kind].cumulated.defined()) allocate(static_cast<Kind>(kind));
    if (penalizers_[kind].cumulated.defined()) reset_row(static_cast<Kind>(kind), row);
  }
  const auto set_value = [&](Kind kind, float value) {
    penalizers_[kind].values.select(0, row).fill_(value);
    penalizers_[kind].host_values[static_cast<std::size_t>(row)] = value;
  };
  if (uses[kFrequency]) set_value(kFrequency, params.frequency_penalty);
  if (uses[kPresence]) set_value(kPresence, params.presence_penalty);
  if (uses[kRepetition]) set_value(kRepetition, params.repetition_penalty);
  if (uses[kMinNew]) {
    Penalizer& min_new = penalizers_[kMinNew];
    min_new.values.select(0, row).fill_(static_cast<std::int64_t>(params.min_new_tokens));
    // stop_token_penalties: -inf on every stop token in the vocabulary.
    std::vector<std::int64_t> ids;
    for (const std::int64_t token : stop_token_ids)
      if (token >= 0 && token < vocab_size_) ids.push_back(token);
    if (!ids.empty())
      min_new.cumulated.select(0, row).index_fill_(
          0, to_device_async(ids, at::kLong, device_), -std::numeric_limits<float>::infinity());
  }
  uses_[static_cast<std::size_t>(row)] = uses;
  return row;
}

void BatchedPenalizerOrchestrator::release(std::int64_t row) {
  if (row < 0) return;
  if (row == 0 || row >= capacity_ ||
      uses_[static_cast<std::size_t>(row)] == std::array<bool, kKinds>{})
    throw std::invalid_argument("penalizer row is not held");
  uses_[static_cast<std::size_t>(row)] = {};
  free_rows_.push_back(row);
  invalidate_batch();
}

bool BatchedPenalizerOrchestrator::required(Kind kind, std::span<const std::int64_t> rows) const {
  if (!penalizers_[kind].cumulated.defined()) return false;
  for (const std::int64_t row : rows)
    if (row > 0 && uses_[static_cast<std::size_t>(row)][kind]) return true;
  return false;
}

at::Tensor BatchedPenalizerOrchestrator::device_rows(std::span<const std::int64_t> rows) const {
  std::vector<std::int64_t> index;
  index.reserve(rows.size());
  for (const std::int64_t row : rows) {
    if (row >= capacity_ || (row > 0 && uses_[static_cast<std::size_t>(row)] ==
                                            std::array<bool, kKinds>{}))
      throw std::invalid_argument("penalizer row is not held");
    index.push_back(row < 0 ? 0 : row);
  }
  return to_device_async(index, at::kLong, device_);
}

void BatchedPenalizerOrchestrator::cumulate_output_tokens(std::span<const std::int64_t> rows,
                                                          std::span<const std::int64_t> tokens) {
  if (rows.size() != tokens.size())
    throw std::invalid_argument("penalizer rows and tokens differ in length");
  std::vector<std::int64_t> held, ids;
  for (std::size_t i = 0; i < rows.size(); ++i) {
    if (rows[i] < 0) continue;
    if (tokens[i] < 0 || tokens[i] >= vocab_size_)
      throw std::out_of_range("penalized token is outside the vocabulary");
    held.push_back(rows[i]);
    ids.push_back(tokens[i]);
  }
  if (held.empty()) return;
  for (const std::int64_t row : held)
    if (row >= capacity_ || uses_[static_cast<std::size_t>(row)] == std::array<bool, kKinds>{})
      throw std::invalid_argument("penalizer row is not held");
  // Each (row, token) as one flat index into the rows, and, when every row is
  // in the cached batch, into the batch rows too: the same scatter updates
  // both.
  std::vector<std::int64_t> flat, batch_flat;
  flat.reserve(held.size());
  for (std::size_t i = 0; i < held.size(); ++i) flat.push_back(held[i] * vocab_size_ + ids[i]);
  bool batch_covers = batch_valid_;
  for (std::size_t i = 0; batch_covers && i < held.size(); ++i) {
    const auto position = std::find(batch_rows_.begin(), batch_rows_.end(), held[i]);
    if (position == batch_rows_.end()) {
      batch_covers = false;
    } else {
      batch_flat.push_back((position - batch_rows_.begin()) * vocab_size_ + ids[i]);
    }
  }
  if (!batch_covers) invalidate_batch();
  const at::Tensor flat_index = to_device_async(flat, at::kLong, device_);
  const at::Tensor batch_index =
      batch_covers ? to_device_async(batch_flat, at::kLong, device_) : at::Tensor();
  // Each prepared penalizer accumulates the output tokens: frequency
  // scatter_add_s its penalty, presence and repetition scatter_ theirs,
  // min_new_tokens counts the output.
  for (const Kind kind : {kFrequency, kPresence, kRepetition}) {
    if (!required(kind, held)) continue;
    Penalizer& penalizer = penalizers_[kind];
    std::vector<float> host;
    host.reserve(held.size());
    for (const std::int64_t row : held) host.push_back(penalizer.host_values[static_cast<std::size_t>(row)]);
    const at::Tensor penalties = to_device_async(host, at::kFloat, device_);
    const auto update = [&](at::Tensor cumulated, const at::Tensor& index) {
      at::Tensor flat_rows = cumulated.view({-1});
      if (kind == kFrequency)
        flat_rows.scatter_add_(0, index, penalties);
      else
        flat_rows.scatter_(0, index, penalties);
    };
    update(penalizer.cumulated, flat_index);
    if (batch_covers && batch_cumulated_[kind].defined()) update(batch_cumulated_[kind], batch_index);
  }
  if (required(kMinNew, held)) {
    Penalizer& min_new = penalizers_[kMinNew];
    min_new.lengths.view({-1}).scatter_add_(
        0, to_device_async(held, at::kLong, device_),
        at::ones({static_cast<std::int64_t>(held.size())}, min_new.lengths.options()));
  }
}

BatchedPenalizerOrchestrator::BatchPenalties BatchedPenalizerOrchestrator::gather(
    std::span<const std::int64_t> rows) const {
  BatchPenalties result;
  bool any = false;
  for (std::size_t kind = 0; kind < kKinds; ++kind) any |= required(static_cast<Kind>(kind), rows);
  if (!any) return result;
  // The batch's rows in batch order, gathered again only when its requests
  // changed.
  if (!batch_valid_ || !std::equal(rows.begin(), rows.end(), batch_rows_.begin(), batch_rows_.end())) {
    invalidate_batch();
    batch_index_ = device_rows(rows);
    for (std::size_t kind = 0; kind < kKinds; ++kind)
      if (required(static_cast<Kind>(kind), rows))
        batch_cumulated_[kind] = penalizers_[kind].cumulated.index_select(0, batch_index_);
    batch_rows_.assign(rows.begin(), rows.end());
    batch_valid_ = true;
  }
  result.frequency = batch_cumulated_[kFrequency];
  result.presence = batch_cumulated_[kPresence];
  result.scaling = batch_cumulated_[kRepetition];
  if (batch_cumulated_[kMinNew].defined()) {
    // The stop-token penalties of the rows still below min_new_tokens.
    const Penalizer& min_new = penalizers_[kMinNew];
    const at::Tensor mask = min_new.lengths.index_select(0, batch_index_) <
                            min_new.values.index_select(0, batch_index_);
    result.min_new = at::where(mask, batch_cumulated_[kMinNew], 0.0);
  }
  return result;
}

}  // namespace qvac_grid
