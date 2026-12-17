#pragma once

#include "qvac_grid/mem_cache/host_memory_budget.h"
#include "qvac_grid/mem_cache/host_pool_payload.h"
#include "qvac_grid/mem_cache/host_pool_sizing.h"

namespace qvac_grid {

// The hybrid pool assembler's typed construction boundary. The containing
// assembly scope owns its budget; allocator storage owns mapping/registration.
struct HostPoolConstruction {
  HostPoolSizing sizing;
  HostPagePolicy pages;
  HostMemorySampler sample;
  HostTensorAllocator allocate;
  // True when `allocate` registers payloads with CUDA (the serving mmap
  // allocator); the pools' dummy pages are pinned then.
  bool pin_memory = false;
};

std::shared_ptr<MHATokenToKVPoolHost> build_mha_host_pool(
    const HostPoolConstruction& construction, std::int64_t page_size,
    MHAHostGeometry geometry, std::string layout,
    std::optional<std::int64_t> host_token_capacity = {});

std::shared_ptr<MambaPoolHost> build_mamba_host_pool(
    const HostPoolConstruction& construction, MambaStateBufferInfo info,
    std::string layout, std::vector<MambaStateBufferInfo> drafts = {});

// The host pool receives a widened DCP page; capacity overrides are physical.
std::shared_ptr<MLATokenToKVPoolHost> build_mla_host_pool(
    const HostPoolConstruction& construction, std::int64_t page_size,
    MLAHostGeometry geometry, std::string layout,
    std::optional<std::int64_t> host_token_capacity = {}, std::int64_t dcp_size = 1);

// Compressed payload constructors: page counts are already resolved by the
// stack; each pool preflights its own mappings.
std::shared_ptr<PagedHostPool> build_paged_host_pool(
    const HostPoolConstruction& construction, const std::string& name,
    std::int64_t num_host_pages, std::int64_t slot_page_size,
    PagedHostGeometry geometry, std::string layout);
std::shared_ptr<StateHostPool> build_state_host_pool(
    const HostPoolConstruction& construction, const std::string& name,
    std::int64_t num_host_pages, std::int64_t swa_page_size,
    std::vector<StateBufferInfo> states, std::string layout);

// The derived index pool inherits the root's physical page count/size.
// It books padding in the same budget, without ratio sizing or another PP MIN.
std::shared_ptr<DSAIndexerPoolHost> build_index_host_pool(
    const HostPoolConstruction& construction, std::int64_t num_host_pages,
    std::int64_t transfer_page_size, IndexHostGeometry geometry,
    std::string layout, std::int64_t dcp_size = 1);

// QSA indexer host pool: one byte row per full-KV page and layer, indexed by
// the root's page numbers. It inherits the root's page count without ratio
// sizing and books its mapping in the scope.
std::shared_ptr<PagedHostPool> build_paged_index_host_pool(
    const HostPoolConstruction& construction, std::int64_t num_host_pages,
    std::int64_t slot_page_size, PagedHostGeometry geometry, std::string layout);

}  // namespace qvac_grid
