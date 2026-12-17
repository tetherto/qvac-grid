#include "qvac_grid/mem_cache/hybrid_pool_assembler.h"

#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>

namespace qvac_grid {
namespace {
using I = std::int64_t;
I preflight(const HostPoolConstruction& c, std::span<const I> lengths) {
  if (!c.allocate) throw std::invalid_argument("HiCache host allocator is missing");
  const auto admission = host_memory_preflight(lengths, c.pages, c.sample);
  if (admission.allocation_bytes > admission.available_bytes) {
    std::ostringstream message;
    message << std::fixed << std::setprecision(2)
            << "Not enough host memory available. Requesting "
            << admission.allocation_bytes / 1e9 << " GB but only have "
            << admission.available_bytes / 1e9
            << " GB free. Please reduce the size of the hierarchical cache.";
    throw std::invalid_argument(message.str());
  }
  return admission.allocation_bytes;
}
template <class Pool>
std::shared_ptr<Pool> pinned(std::shared_ptr<Pool> pool, const HostPoolConstruction& c) {
  pool->set_pin_memory(c.pin_memory);
  return pool;
}
}  // namespace

std::shared_ptr<MHATokenToKVPoolHost> build_mha_host_pool(
    const HostPoolConstruction& c, I page, MHAHostGeometry geometry,
    std::string layout, std::optional<I> explicit_capacity) {
  const auto row = mha_host_bytes_per_token(geometry);
  const auto size = resolve_host_pool_capacity(c.sizing, row, page, explicit_capacity);
  if (size > std::numeric_limits<I>::max() / row)
    throw std::overflow_error("HiCache MHA mapping length overflows int64");
  const I mapping[] = {size * row};  // Symmetric MHA: one fused K/V mapping
  const auto allocation_bytes = preflight(c, mapping);
  std::ostringstream message;
  message << "Allocating hierarchical KV host pool: " << size << " tokens, "
          << std::fixed << std::setprecision(2) << allocation_bytes / 1e9
          << " GB host memory.\n";
  std::cerr << message.str();
  return pinned(std::make_shared<MHATokenToKVPoolHost>(size, page, geometry, std::move(layout), c.allocate), c);
}

std::shared_ptr<MambaPoolHost> build_mamba_host_pool(
    const HostPoolConstruction& c, MambaStateBufferInfo info,
    std::string layout, std::vector<MambaStateBufferInfo> drafts) {
  info.validate();
  if (layout != "page_first" && layout != "page_first_direct")
    throw std::invalid_argument("Unsupported Mamba host layout: " + layout);
  I row = 0;
  for (auto bytes : mamba_host_mapping_lengths(1, info, drafts)) {
    if (bytes > std::numeric_limits<I>::max() - row)
      throw std::overflow_error("HiCache Mamba row length overflows int64");
    row += bytes;
  }
  const auto size = resolve_host_pool_capacity(c.sizing, row, 1);
  const auto allocation_bytes = preflight(c, mamba_host_mapping_lengths(size, info, drafts));
  std::ostringstream message;
  message << "Allocating " << std::fixed << std::setprecision(2)
          << allocation_bytes / 1e9 << " GB host memory for hierarchical Mamba cache ("
          << size << " state slots, layout=" << layout << ").\n";
  std::cerr << message.str();
  return pinned(std::make_shared<MambaPoolHost>(size, std::move(info), std::move(layout),
                                        c.allocate, std::move(drafts)), c);
}

std::shared_ptr<MLATokenToKVPoolHost> build_mla_host_pool(
    const HostPoolConstruction& c, I page, MLAHostGeometry geometry,
    std::string layout, std::optional<I> explicit_capacity, I dcp) {
  if (dcp < 1 || page <= 0 || page % dcp)
    throw std::invalid_argument("HiCache MLA page size must be a multiple of DCP size");
  const auto row = mla_host_bytes_per_token(geometry);
  const auto physical_page = page / dcp;
  const auto size = resolve_host_pool_capacity(c.sizing, row, physical_page, explicit_capacity);
  if (size > std::numeric_limits<I>::max() / row ||
      size > std::numeric_limits<I>::max() / dcp)
    throw std::overflow_error("HiCache MLA mapping or logical capacity overflows int64");
  const I mapping[] = {size * row};
  const auto allocation_bytes = preflight(c, mapping);
  std::ostringstream message;
  message << "Allocating hierarchical KV host pool: " << size << " tokens, "
          << std::fixed << std::setprecision(2) << allocation_bytes / 1e9
          << " GB host memory.\n";
  std::cerr << message.str();
  return pinned(std::make_shared<MLATokenToKVPoolHost>(size, physical_page, geometry,
                                              std::move(layout), c.allocate, dcp), c);
}

namespace {
void log_paged(const char* kind, const std::string& name, I bytes, I layers, I pages,
               I item_bytes, const std::string& layout) {
  std::ostringstream message;
  message << "Allocating " << std::fixed << std::setprecision(2) << bytes / 1e9
          << " GB host memory for " << kind << " pool '" << name << "' (layers="
          << layers << ", pages=" << pages << ", " << (kind[0] == 's' ? "state_page_bytes" : "item_bytes")
          << "=" << item_bytes << ", layout=" << layout << ").\n";
  std::cerr << message.str();
}
}  // namespace

std::shared_ptr<PagedHostPool> build_paged_host_pool(const HostPoolConstruction& c,
    const std::string& name, I pages, I page, PagedHostGeometry geometry, std::string layout) {
  if (pages <= 0 || page <= 0 || geometry.layers <= 0 || geometry.item_bytes <= 0)
    throw std::invalid_argument("Invalid paged host geometry for " + name);
  const auto bytes = preflight(c, paged_host_mapping_lengths(pages, geometry, layout));
  log_paged("paged", name, bytes, geometry.layers, pages, geometry.item_bytes, layout);
  return pinned(std::make_shared<PagedHostPool>(pages, page, geometry, std::move(layout), c.allocate), c);
}

std::shared_ptr<StateHostPool> build_state_host_pool(const HostPoolConstruction& c,
    const std::string& name, I pages, I page, std::vector<StateBufferInfo> states,
    std::string layout) {
  if (pages <= 0 || page <= 0 || states.empty())
    throw std::invalid_argument("Invalid state host geometry for " + name);
  const PagedHostGeometry geometry{static_cast<I>(states.size()), states.front().pages.size(1)};
  const auto bytes = preflight(c, paged_host_mapping_lengths(pages, geometry, layout));
  log_paged("state", name, bytes, geometry.layers, pages, geometry.item_bytes, layout);
  return pinned(std::make_shared<StateHostPool>(pages, page, std::move(states), std::move(layout), c.allocate), c);
}

std::shared_ptr<DSAIndexerPoolHost> build_index_host_pool(
    const HostPoolConstruction& c, I pages, I page, IndexHostGeometry geometry,
    std::string layout, I dcp) {
  if (pages <= 0 || page <= 0 || dcp <= 0)
    throw std::invalid_argument("Invalid index host page geometry");
  if (pages > std::numeric_limits<I>::max() / page ||
      pages * page > std::numeric_limits<I>::max() / dcp)
    throw std::overflow_error("HiCache index logical capacity overflows int64");
  const auto size = pages * page;
  const auto allocation_bytes = preflight(c, index_host_mapping_lengths(size, page, geometry));
  std::ostringstream message;
  message << "Allocating " << std::fixed << std::setprecision(2)
          << allocation_bytes / 1e9 << " GB host memory for DSA indexer (layout="
          << layout << ").\n";
  std::cerr << message.str();
  return pinned(std::make_shared<DSAIndexerPoolHost>(size, page, geometry,
                                            std::move(layout), c.allocate, dcp), c);
}

std::shared_ptr<PagedHostPool> build_paged_index_host_pool(
    const HostPoolConstruction& c, I pages, I page, PagedHostGeometry geometry,
    std::string layout) {
  if (pages <= 0 || page <= 0 || geometry.layers <= 0 || geometry.item_bytes <= 0)
    throw std::invalid_argument("Invalid paged index host geometry");
  if (pages > std::numeric_limits<I>::max() / page)
    throw std::overflow_error("HiCache paged index logical capacity overflows int64");
  const auto allocation_bytes = preflight(c, paged_host_mapping_lengths(pages, geometry, layout));
  std::ostringstream message;
  message << "Allocating " << std::fixed << std::setprecision(2)
          << allocation_bytes / 1e9 << " GB host memory for paged pool 'qsa_indexer' (layers="
          << geometry.layers << ", pages=" << pages << ", item_bytes=" << geometry.item_bytes
          << ", layout=" << layout << ").\n";
  std::cerr << message.str();
  return pinned(std::make_shared<PagedHostPool>(pages, page, geometry, std::move(layout), c.allocate), c);
}
}  // namespace qvac_grid
