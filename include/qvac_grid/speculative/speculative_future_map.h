#pragma once

#include "qvac_grid/managers/async_d2h_copy_worker.h"

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAEvent.h>
#include <c10/cuda/CUDAStream.h>
#include <array>
#include <memory>
#include <optional>
#include <span>

namespace qvac_grid {

// Per-request next-iteration relay (FutureMap) and GenerationBatchResult's
// pinned, event-gated result readback. The existing scheduler owns
// launch/collect order; this class owns tensor lifetimes. seed/resolve/publish
// run on one producer stream. Callers order external producers before it;
// recordStream extends lifetime, not data dependencies. The private copy stream
// is a leaf, never waited on by the producer. Under Confidential Computing a
// D2H copy blocks the issuing thread until the producer's work is done, so the
// result copies run on an AsyncD2HCopyWorker instead.
class SpeculativeFutureMap final {
 public:
  struct Inputs {
    at::Tensor seq_lens,bonus_tokens;
    at::Tensor seq_lens_cpu;
    std::optional<std::int64_t> seq_lens_sum;
  };
  struct Snapshot {
    at::Tensor values;  // CPU int64 [rows, 1 + width]: count, then tokens
    at::Tensor logprobs,top_values,top_indices;
  };
  SpeculativeFutureMap(const at::Device&,std::int64_t state_slots,
                       std::int64_t max_rows,std::int64_t width);
  ~SpeculativeFutureMap();
  void seed(std::int64_t slot,std::int64_t length,const at::Tensor& bonus);
  Inputs resolve(const at::Tensor& slots) const;
  // A host copy of the sequence lengths when the backend asks for one, separate
  // from result collection. CPU and device indices describe the same rows. The
  // existing producer ordering contract also applies to this call.
  Inputs resolve_for_prepare(const at::Tensor& slots,
      std::span<const std::int64_t> slots_cpu, bool needs_cpu_seq_lens);
  // A round may publish any positive width <= the configured maximum.
  // Snapshots keep the maximum stride; unused token/auxiliary columns are zero.
  std::size_t publish(const at::Tensor& slots,const at::Tensor& lengths,
                      const at::Tensor& bonus,const at::Tensor& counts,
                      const at::Tensor& tokens,const at::Tensor& logprobs={},
                      const at::Tensor& top_values={},const at::Tensor& top_indices={});
  Snapshot peek(std::size_t buffer) const;
  void release(std::size_t buffer);
 private:
  struct Buffer {
    bool busy{};
    std::size_t ticket{};
    std::int64_t rows{};
    at::Tensor host_values,device_values;
    at::Tensor logprobs,top_values,top_indices;
    at::Tensor device_logprobs,device_top_values,device_top_indices;
    at::cuda::CUDAEvent produced,copy_done;
    std::shared_ptr<HostCopyDone> host_copy;
  };
  void validate_slots(const at::Tensor&) const;
  void wait(const Buffer&) const;
  at::Device device_;
  std::int64_t state_slots_,max_rows_,width_;
  at::Tensor seq_lens_,bonus_tokens_;
  c10::cuda::CUDAStream copy_stream_;
  std::optional<c10::cuda::CUDAStream> prepare_copy_stream_;
  at::cuda::CUDAEvent prepare_ready_;
  at::Tensor seq_lens_cpu_pinned_;
  // event_loop_overlap keeps the previous result while launching the next.
  std::array<Buffer,2> buffers_;
  std::size_t next_ticket_{};
  std::unique_ptr<AsyncD2HCopyWorker> async_d2h_;
};

} // namespace qvac_grid
