#pragma once
#include "qvac_grid/layers/engram_config.h"
#include "qvac_grid/layers/dp_attention.h"
#include "qvac_grid/kernels/package_kernels.h"
#include "qvac_grid/distributed/peer_device_memory.h"
#include <functional>
#include <memory>

namespace qvac_grid {
class NcclGroup;
class SymmetricAllToAll;
// layers.engram.EngramEmbedding: row storage and lookup, independent of the
// caller's hash layout, checkpoint names, projection and residual gate.
class EngramEmbedding {
 public:
  EngramEmbedding(std::int64_t row_start, std::int64_t rows, std::int64_t dim,
      at::Device device, EngramConfig config, NcclGroup* group, bool mxfp4 = false);
  void finish_load();
  // `all_reduce` is the full-TP sum. Under attention DP (`dp` set) a non-peer
  // TP-sharded table takes the DP-sharded lookup: reduce_scatter and all_to_all
  // exchange ids and rows over TP when DP spans the TP group and the per-rank
  // counts are known; otherwise the global-buffer lookup (every DP rank's ids
  // in the global DP buffer, owned rows TP-summed, this shard's rows
  // returned). A peer-read table reads its own rows without a collective.
  at::Tensor forward(const PackageKernels& kernels, const at::Tensor& ids,
      const std::function<void(at::Tensor&)>& all_reduce,
      const DpAttentionRows* dp = nullptr) const;
  const EngramConfig& config() const {return config_;}
  // The all_to_all lookup's exchange runs over symmetric memory when its TP
  // group spans one node's process ranks with a custom all-reduce plane
  // (the IPC plane those collectives use; `--disable-custom-all-reduce`
  // keeps NCCL point-to-point). Collective, outside CUDA-graph capture:
  // shares `exchange` (tables whose lookups run one at a time on the
  // forward stream may share one) and reserves its receive buffer for
  // `max_local_rows` tokens per rank over `columns` hash columns. A no-op
  // for other lookups.
  void use_symmetric_exchange(std::shared_ptr<SymmetricAllToAll>& exchange,
                              std::int64_t max_local_rows, std::int64_t columns);
  at::Tensor weight, scale;
 private:
  std::int64_t start_, rows_, dim_;
  EngramConfig config_;
  NcclGroup* group_;
  std::unique_ptr<PeerDeviceMemory> peer_;
  std::shared_ptr<SymmetricAllToAll> exchange_;
  at::Tensor starts_, w_bias_, s_bias_;
  // This shard's rows of `ids`, zero for the rest.
  at::Tensor owned_rows(const PackageKernels& kernels, const at::Tensor& ids) const;
};
} // namespace qvac_grid
