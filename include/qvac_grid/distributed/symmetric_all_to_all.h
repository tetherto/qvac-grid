#pragma once

#include <ATen/ATen.h>

#include <cstdint>
#include <memory>
#include <span>

namespace qvac_grid {

class NcclGroup;

// NcclGroup::all_to_all_single with equal receive splits (every rank
// receives input_splits[its rank] rows from each rank), over the group's
// symmetric memory (torch symm_mem: CUDA IPC mappings and device signal
// pads). On the current stream, each rank stages its input in its symmetric
// buffer; after a device barrier, one multi-tensor copy gathers this rank's
// block from every rank's buffer (in pieces, round robin over the ranks);
// a closing barrier frees the buffers for the next exchange. Four
// operations per exchange of up to 4 MiB per block, against a copy per peer
// between two barriers. NCCL point-to-point instead stages through connection
// buffers per channel and peer, which stay for the life of the
// communicator; NCCL 2.30 opens up to 32 channels to each NVLink peer, about
// 2.2 GiB per rank on eight H100s.
// Pure data movement: the rows are bit-identical to NCCL's.
//
// Collective: every rank of the group calls each method at the same point
// with the same splits. Exchanges are ordered by the current stream, so one
// instance may serve several callers that run one at a time on that stream.
class SymmetricAllToAll final {
 public:
  // The group must be a process-rank group of at least two ranks whose
  // devices share CUDA IPC (an intra-node group).
  explicit SymmetricAllToAll(NcclGroup& group);
  ~SymmetricAllToAll();
  SymmetricAllToAll(const SymmetricAllToAll&) = delete;
  SymmetricAllToAll& operator=(const SymmetricAllToAll&) = delete;

  // Grows the staging buffer to at least `bytes` (an exchange stages its
  // whole input). Never while a CUDA graph is being captured: reserve the
  // largest exchange a graph records first.
  void reserve(std::int64_t bytes);
  [[nodiscard]] std::int64_t capacity_bytes() const noexcept;

  // `input` is [sum(input_splits), width], the rows for each rank in rank
  // order. Returns a new [world * input_splits[rank], width] tensor, block s
  // holding the rows rank s sent here. Grows the buffer first (outside
  // capture) when the exchange needs more; every rank sees the same splits,
  // so all grow.
  [[nodiscard]] at::Tensor exchange(const at::Tensor& input,
                                    std::span<const std::int64_t> input_splits);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

// Whether `group` can replace NCCL point-to-point with direct copies between
// its ranks' memory (SymmetricAllToAll, peer-mapped allocations): a
// process-rank group of at least two ranks with a custom all-reduce plane,
// which dispatch_custom_allreduce builds only for one fully NVLink-connected
// node. --disable-custom-all-reduce keeps NCCL.
[[nodiscard]] bool symmetric_peer_copies_available(const NcclGroup& group);

}  // namespace qvac_grid
