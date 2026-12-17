#pragma once

#include <functional>
#include <memory>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <vector>

namespace at { class Tensor; }
namespace qvac_grid {
struct ServerArgs;
struct ScheduleBatch;
struct SpecDecodePreparation;
struct SpecDecodePreparedLengths;
class TpModelWorker;
class EagleDraftWorker;
class PackageKernels;
class AotKernelPackage;
struct TpModelWorkerStartup;

// Borrowed structural fields the FutureMap relays for an input without extra
// relay state. The input owns the tensors; forward-only inputs do not expose
// this facet.
struct SpecInputRelayView {
  at::Tensor& future_indices;
  at::Tensor& bonus_tokens;
};

// SpecInput's batch lifecycle. The CPU scheduler supplies retained host
// indices; each input stages them on its device without coupling scheduling
// policy to tensors. Forward-only inputs reject these draft-state operations.
struct SpecInput {
  virtual ~SpecInput() = default;
  // Decode preparation delegates its stateful part to the input.
  // Scheduler-owned allocator/stream services are borrowed for this call.
  virtual SpecDecodePreparedLengths prepare_for_decode(
      ScheduleBatch&, const SpecDecodePreparation&);
  virtual SpecInputRelayView overlap_relay() {
    throw std::logic_error("speculative input does not support bonus-token relay");
  }
  virtual void filter_batch(std::span<const std::int64_t>) {
    throw std::logic_error("speculative input does not support batch filtering");
  }
  virtual void merge_batch(const SpecInput&) {
    throw std::logic_error("speculative input does not support batch merging");
  }
};

// Worker construction per speculative algorithm. Models supply their
// draft/backend construction; selection is shared.
using DSparkWorkerFactory = std::function<std::unique_ptr<TpModelWorker>(
    std::unique_ptr<TpModelWorker>)>;
// The staged target's resources an external DFLASH draft borrows: its kernel
// package (the draft's kernels ship in the target package) and the decode
// graph buckets resolved once the target's pools are sized (empty: eager).
struct DFlashTargetResources {
  const PackageKernels* kernels = nullptr;
  const AotKernelPackage* package = nullptr;
  std::function<std::vector<std::int64_t>()> decode_graph_batch_sizes;
};
// The target's startup for a DFLASH launch: its capture layers, installed
// before its weights load, and deferred pool/backend/graph phases that
// create_worker runs with the draft's. target_num_layers/num_loops come from
// the target checkpoint (model hook).
[[nodiscard]] TpModelWorkerStartup dflash_target_worker_startup(
    const ServerArgs&, std::int64_t target_num_layers, std::int64_t num_loops = 1);
[[nodiscard]] std::unique_ptr<TpModelWorker> create_worker(
    const ServerArgs&, std::unique_ptr<TpModelWorker> target,
    std::unique_ptr<EagleDraftWorker> draft = {},
    DSparkWorkerFactory dspark = {}, const DFlashTargetResources* dflash = nullptr);
}  // namespace qvac_grid
