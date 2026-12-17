#pragma once

// The actions a UnifiedTreeCore emits for the UnifiedRadixCache (the
// controller) to execute ("tree decides, cache executes").
//
// Implemented: the device frees and the SWA component's actions.
// FreeDeviceKV (cache-owned, deferrable)
// FreeDeviceKVFullOnly (cache-owned, deferrable)
// FreeComponentDeviceSlot (component-routed)
// RecoverSWAWithLockedFull (SWA, component-routed)
// SWARebuild (SWA, component-routed)
// FreeComponentHostSlot (component-routed; storage prefetch)
// BackupKV and UpdatePendingBackupOnNodeSplit retain insertion barriers.
//
// A tensor of pool indices is an IndexTensor: one int32 slot per element
// (FULL: KV token slots; SWA: SWA pool slots; MAMBA: one recurrent-state
// slot).

#include <cstdint>
#include <optional>
#include <variant>
#include <vector>

#include "qvac_grid/mem_cache/unified_cache/component_type.h"

namespace qvac_grid {
// Tree node id (also base_prefix_cache.h's).
using RadixNodeId = std::uint64_t;
}  // namespace qvac_grid

namespace qvac_grid::unified_cache {

using IndexTensor = std::vector<std::int32_t>;

// Free unreferenced device KV slots: one allocator free per tensor, SWA-aware
// when the allocator is.
struct FreeDeviceKV {
  std::vector<IndexTensor> indices;
};

// Free the full side only (one full-only free per tensor), for a duplicate
// whose SWA peers this request already released.
struct FreeDeviceKVFullOnly {
  std::vector<IndexTensor> indices;
};

// A component action: free only component_type's device slots; the cache
// routes it to that component's apply_component_action.
struct FreeComponentDeviceSlot {
  std::vector<IndexTensor> indices;
  ComponentType component_type = BASE_COMPONENT_TYPE;
};

// A component action: free component_type's host pages (int64 host-pool
// indices) through the storage release queue.
struct FreeComponentHostSlot {
  std::vector<std::vector<std::int64_t>> host_indices;
  ComponentType component_type = BASE_COMPONENT_TYPE;
};

// A component action for SWA: recover an SWA tombstone whose full side is
// locked: keep the locked full, point it at the incoming full's SWA slots, and
// free only the incoming full.
struct RecoverSWAWithLockedFull {
  RadixNodeId node_id = 0;
  IndexTensor kept_full;
  IndexTensor incoming_full;
  static constexpr ComponentType component_type = ComponentType::SWA;
};

// A component action for SWA: rebuild a node's SWA value by translating its
// source full value, then store it.
struct SWARebuild {
  RadixNodeId node_id = 0;
  IndexTensor source_value;
  static constexpr ComponentType component_type = ComponentType::SWA;
};

// SWA load-back restores the allocator mapping after component
// materialization; device slot ownership stays with the tree.
struct RebuildFullToSWAMapping {
  std::vector<IndexTensor> full_indices;
  std::vector<IndexTensor> swa_indices;
  ComponentType component_type = ComponentType::SWA;
};

// Cache-owned backup chain; write-through is root-first.
struct BackupKV {
  std::vector<RadixNodeId> node_ids;
};

// Relocate pending publication before routing FULL buffer dependencies.
struct UpdatePendingBackupOnNodeSplit {
  std::optional<RadixNodeId> ack_id;
  RadixNodeId old_node_id = 0;
  RadixNodeId new_node_id = 0;
  RadixNodeId new_child_node_id = 0;
  static constexpr ComponentType component_type = ComponentType::FULL;
};

// Run after insertion's other actions, retaining FULL KV on interior nodes.
struct MambaEvictExcessPathStates {
  RadixNodeId node_id = 0;
};

// Cache actions and component actions.
using CacheAction = std::variant<FreeDeviceKV, FreeDeviceKVFullOnly, FreeComponentDeviceSlot,
                                 RecoverSWAWithLockedFull, SWARebuild, MambaEvictExcessPathStates, RebuildFullToSWAMapping,
                                 BackupKV, UpdatePendingBackupOnNodeSplit, FreeComponentHostSlot>;

// isinstance(action, ComponentAction): the component a component-routed
// action names; nullopt for the cache-owned actions.
[[nodiscard]] inline std::optional<ComponentType> component_action_type(
    const CacheAction& action) {
  if (const auto* mapping = std::get_if<RebuildFullToSWAMapping>(&action)) {
    return mapping->component_type;
  }
  if (const auto* slot = std::get_if<FreeComponentDeviceSlot>(&action)) {
    return slot->component_type;
  }
  if (const auto* slot = std::get_if<FreeComponentHostSlot>(&action)) {
    return slot->component_type;
  }
  if (std::holds_alternative<RecoverSWAWithLockedFull>(action)) {
    return RecoverSWAWithLockedFull::component_type;
  }
  if (std::holds_alternative<SWARebuild>(action)) {
    return SWARebuild::component_type;
  }
  return std::nullopt;
}

}  // namespace qvac_grid::unified_cache
