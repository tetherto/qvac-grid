#pragma once

#include "qvac_grid/model_loader/generation_config.h"

#include <ATen/ATen.h>

#include <array>
#include <cstdint>
#include <span>
#include <vector>

namespace qvac_grid {

// The device state of the frequency, presence, repetition and min_new_tokens
// penalizers, fed one output token per decode step (cumulate_output_tokens) and
// read per batch by SamplingBatchInfo.
//
// Each running request that needs a penalizer holds one row from prepare() to
// release(), so rows stay put while requests join and leave instead of being
// filtered and merged as the batch changes; a request that needs none holds no
// row and reads neutral penalties. The last batch's rows are also kept in batch
// order: while a batch keeps its requests, gather() returns them and
// cumulate_output_tokens() updates them with the rows, so a decode step copies
// no row; a batch with other requests gathers them again.
class BatchedPenalizerOrchestrator final {
 public:
  BatchedPenalizerOrchestrator(std::int64_t vocab_size, const at::Device& device);

  // A request joins the running batch (the _prepare of its row): zero
  // accumulators, its penalties, and the stop tokens min_new_tokens masks.
  // Returns its row, or -1 when it requires no penalizer.
  [[nodiscard]] std::int64_t prepare(const ResolvedSamplingParameters& params,
                                     std::span<const std::int64_t> stop_token_ids);
  // The request left the running batch (finished, aborted or retracted).
  void release(std::int64_t row);
  // cumulate_output_tokens: one output token per request; rows of -1 are
  // skipped.
  void cumulate_output_tokens(std::span<const std::int64_t> rows,
                              std::span<const std::int64_t> tokens);

  // One batch's penalties, one row per batch row, each undefined when no row
  // of the batch requires that penalizer. Read-only: they may be the cached
  // batch rows, which the next cumulate_output_tokens() updates in stream
  // order.
  struct BatchPenalties {
    at::Tensor frequency;  // f32 [B, V], subtracted
    at::Tensor min_new;    // f32 [B, V], 0 or -inf, added
    at::Tensor presence;   // f32 [B, V], subtracted
    at::Tensor scaling;    // f32 [B, V], repetition (x<0 ? x*s : x/s)
  };
  // The penalties of a batch whose row i is the request holding rows[i].
  [[nodiscard]] BatchPenalties gather(std::span<const std::int64_t> rows) const;

  [[nodiscard]] std::int64_t vocab_size() const noexcept { return vocab_size_; }

 private:
  enum Kind : std::size_t { kFrequency, kPresence, kRepetition, kMinNew, kKinds };
  struct Penalizer {
    at::Tensor cumulated;  // [capacity, V]; min_new: stop_token_penalties
    at::Tensor values;     // [capacity, 1]; the request's penalty or min_new_tokens
    at::Tensor lengths;    // min_new only: len_output_tokens [capacity, 1]
    std::vector<float> host_values;  // the penalty of each row, on the host
  };

  void ensure_capacity(std::int64_t rows);
  void allocate(Kind kind);
  void reset_row(Kind kind, std::int64_t row);
  [[nodiscard]] bool required(Kind kind, std::span<const std::int64_t> rows) const;
  [[nodiscard]] at::Tensor device_rows(std::span<const std::int64_t> rows) const;
  void invalidate_batch() const noexcept;

  std::int64_t vocab_size_;
  at::Device device_;
  // Row 0 is never handed out: it keeps neutral penalties for requests
  // without a row.
  std::int64_t capacity_ = 1;
  std::vector<std::int64_t> free_rows_;
  std::vector<Penalizer> penalizers_ = std::vector<Penalizer>(kKinds);
  // Per row: which penalizers the request holding it requires.
  std::vector<std::array<bool, kKinds>> uses_ = std::vector<std::array<bool, kKinds>>(1);
  // The last gathered batch: its rows, their device index, and the
  // cumulated rows of each penalizer it requires, in batch order.
  mutable std::vector<std::int64_t> batch_rows_;
  mutable at::Tensor batch_index_;
  mutable std::array<at::Tensor, kKinds> batch_cumulated_;
  mutable bool batch_valid_ = false;
};

}  // namespace qvac_grid
