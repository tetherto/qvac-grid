#pragma once

#include "qvac_grid/mem_cache/host_pool_payload.h"
#include "qvac_grid/mem_cache/l2_transfer.h"
#include <map>

namespace qvac_grid {
class PackageKernels;

// The two typed Mamba transfer calls. The package adapter resolves both before
// attachment and retains its owner through the callbacks.
struct MambaTransferKernels {
  using Call = std::function<void(const at::Tensor&, const at::Tensor&,
      const at::Tensor&, const at::Tensor&, std::int64_t, std::int64_t, std::int64_t)>;
  Call load;    // src, dst, src_indices, dst_indices, layer, bytes, layout_bytes
  Call backup;  // src_ptrs, dst, src_indices, dst_indices, bytes, layout_bytes, layers
};
MambaTransferKernels make_mamba_transfer_kernels(std::shared_ptr<const PackageKernels>);

// HiCache transfer calls, resolved once from package shape/device metadata.
// Empty callbacks mean C10 is selected for this geometry, never a missing-code
// fallback.
struct MHATransferKernels {
  using Copy = std::function<void(const at::Tensor&, const at::Tensor&,
      const at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&)>;
  Copy load;  // dst K/V, dst indices, src K/V, src indices (flattened rows)
  std::function<void(const at::Tensor&, const at::Tensor&, const at::Tensor&,
      const at::Tensor&, const at::Tensor&, const at::Tensor&,
      std::int64_t, std::int64_t)> backup;  // pointer tables; src/dst row bytes
  std::function<void(const at::Tensor&, const at::Tensor&, const at::Tensor&,
      const at::Tensor&, const at::Tensor&, const at::Tensor&,
      const at::Tensor&, const at::Tensor&, std::int64_t)> staged;
  // Page-unified host byte order; callbacks take shaped tensors.
  std::function<void(const at::Tensor&, const at::Tensor&, const at::Tensor&,
      const at::Tensor&, const at::Tensor&, std::int64_t)> unified_load;
  std::function<void(const at::Tensor&, const at::Tensor&, const at::Tensor&,
      const at::Tensor&, const at::Tensor&, const at::Tensor&)> unified_backup;
};
// element_bytes is the head-group row size for page_unified, the full row size
// for other layouts, matching the corresponding kernel specialization.
MHATransferKernels make_mha_transfer_kernels(std::shared_ptr<const PackageKernels>,
    std::int64_t element_bytes, std::int64_t page_size, const std::string& layout,
    bool device_rows_packed);

// MHA buffer transfer views. Target layers precede packed drafts, as in the MHA
// host pool. Tensor storage is retained by binding.
struct MHATransferBufferInfo {
  std::vector<at::Tensor> k_buffers, v_buffers;
  int target_layer_num = 0;
};

// Finished single-payload transfer views for the MLA and DSA host pools.
// Controller IDs (including packed drafts) map to compact physical host slots.
// Assembly validates typed descriptors before producing these views.
struct LayerTransferBufferInfo {
  std::vector<at::Tensor> buffers;
  std::map<int, int> layer_mapping;
  int target_layer_num = 0;  // device layer bound, not number of owned layers
  bool layer_sharded = false;
  std::int64_t dcp_size = 1, dcp_rank = 0;
};

// Single-payload register/TMA and staged copies. Resolution precedes host
// allocation; empty callbacks denote the geometry-selected C10 branches.
struct MLATransferKernels {
  using Copy = std::function<void(const at::Tensor&, const at::Tensor&,
      const at::Tensor&, const at::Tensor&)>;
  Copy one;  // dst, dst indices, src, src indices; flattened, possibly strided rows
  std::function<void(const at::Tensor&, const at::Tensor&, const at::Tensor&,
      const at::Tensor&, std::int64_t, std::int64_t)> all;  // pointer tables; src/dst strides
  std::function<void(const at::Tensor&, const at::Tensor&, const at::Tensor&,
      const at::Tensor&, const at::Tensor&, std::int64_t)> staged;
  std::function<void(const at::Tensor&, const at::Tensor&, const at::Tensor&,
      const at::Tensor&, std::int64_t)> unified_load;  // dst, host, src/dst indices, layer
  std::function<void(const at::Tensor&, const at::Tensor&, const at::Tensor&,
      const at::Tensor&, const at::Tensor&)> unified_backup;  // ptrs, src/dst pages, staging, host
};
MLATransferKernels make_mla_transfer_kernels(std::shared_ptr<const PackageKernels>,
    std::int64_t element_bytes, std::int64_t page_size, const std::string& layout,
    bool device_rows_packed, bool layer_sharded, bool index_pages = false);
std::shared_ptr<const L2PoolBinding> make_mla_kernel_l2_binding(
    std::shared_ptr<MLATokenToKVPoolHost> host, LayerTransferBufferInfo device,
    MLATransferKernels kernels);
std::shared_ptr<const L2PoolBinding> make_index_kernel_l2_binding(
    std::shared_ptr<DSAIndexerPoolHost> host, LayerTransferBufferInfo device,
    MLATransferKernels kernels);

std::shared_ptr<const L2PoolBinding> make_mla_direct_l2_binding(
    std::shared_ptr<MLATokenToKVPoolHost> host, LayerTransferBufferInfo device);
std::shared_ptr<const L2PoolBinding> make_index_direct_l2_binding(
    std::shared_ptr<DSAIndexerPoolHost> host, LayerTransferBufferInfo device);
// Explicit non-JIT branches, for qualification before production kernel
// selection. Missing JIT/staged specializations must never select these instead.
std::shared_ptr<const L2PoolBinding> make_mla_c10_l2_binding(
    std::shared_ptr<MLATokenToKVPoolHost> host, LayerTransferBufferInfo device);
std::shared_ptr<const L2PoolBinding> make_index_c10_l2_binding(
    std::shared_ptr<DSAIndexerPoolHost> host, LayerTransferBufferInfo device);

// Internal direct-backend portion of the typed host-pool transfer methods.
// Package loader must register the C10 ops before construction. These do not
// select an alternative backend when a kernel is missing.
std::shared_ptr<const L2PoolBinding> make_mha_direct_l2_binding(
    std::shared_ptr<MHATokenToKVPoolHost> host, MHATransferBufferInfo device);
// The non-JIT sgl-kernel branch. Caller resolves JIT/staged eligibility
// first; this is not a fallback for missing packaged kernels.
std::shared_ptr<const L2PoolBinding> make_mha_c10_l2_binding(
    std::shared_ptr<MHATokenToKVPoolHost> host, MHATransferBufferInfo device);
std::shared_ptr<const L2PoolBinding> make_mha_kernel_l2_binding(
    std::shared_ptr<MHATokenToKVPoolHost> host, MHATransferBufferInfo device,
    MHATransferKernels kernels);
std::shared_ptr<const L2PoolBinding> make_mamba_direct_l2_binding(
    std::shared_ptr<MambaPoolHost> host);
std::shared_ptr<const L2PoolBinding> make_mamba_kernel_l2_binding(
    std::shared_ptr<MambaPoolHost> host, MambaTransferKernels kernels);

// LogicalHostPool transfer methods: the anchor owns no payload, so backup/load
// are no-ops and indices pass through unchanged.
std::shared_ptr<const L2PoolBinding> make_logical_l2_binding(
    std::shared_ptr<HostKVCache> host, at::Device device);

// transfer_cache_dsv4_mla: token-granular copies between page-padded
// rows. Pointer tables are uint64 device tensors; indices are int64 device
// tensors.
using PagedTokenCopy = std::function<void(const at::Tensor& src_ptrs,
    const at::Tensor& dst_ptrs, const at::Tensor& src_indices, const at::Tensor& dst_indices)>;
// Empty when the package has no token copy built for this row geometry.
PagedTokenCopy make_paged_token_copy(std::shared_ptr<const PackageKernels>,
    std::int64_t page_slots, std::int64_t page_bytes);

// Paged/State host pool transfers. Logical indices are whole slot_page_size
// pages; rows convert per call. Unaligned transfers use token_copy only when
// the region is not page_aligned_only.
struct PagedTransferPolicy {
  std::string name;
  std::int64_t slot_page_size = 0;
  bool page_aligned_only = true;
  PagedTokenCopy token_copy;
};
std::shared_ptr<const L2PoolBinding> make_paged_kernel_l2_binding(
    std::shared_ptr<PagedHostPool> host, LayerTransferBufferInfo device,
    MLATransferKernels kernels, PagedTransferPolicy policy);
std::shared_ptr<const L2PoolBinding> make_paged_direct_l2_binding(
    std::shared_ptr<PagedHostPool> host, LayerTransferBufferInfo device,
    PagedTransferPolicy policy);

}  // namespace qvac_grid
