#include "qvac_grid/distributed/custom_all_reduce_v2.h"

#include <algorithm>
#include <stdexcept>
#include <string>

namespace qvac_grid {
namespace {

constexpr std::int64_t kAlignBytes = 1024;     // _ALIGN_BYTES
constexpr std::int64_t kSemaphoreBytes = 128;  // _SEMAPHORE_BYTES

std::int64_t ceil_align(std::int64_t nbytes, std::int64_t align) {
  return (nbytes + align - 1) / align * align;
}

CustomAllReduceV2Heuristic parse_heuristic(const json::Value& value) {
  const auto& mc = value.at("mc").array();
  if (mc.size() != 2) throw std::runtime_error("custom_all_reduce_v2: mc must be [min, max]");
  return {value.at("one_shot_push_threshold").integer(),
          value.at("one_shot_pull_threshold").integer(),
          value.at("two_shot_pull_threshold").integer(), mc[0].integer(), mc[1].integer(),
          value.at("two_shot_push_threshold").integer()};
}

// A constant, {"sm_count": true} (num_sm) or {"sm_count": true, "max": N}
// (min(N, num_sm)); see tools/aot/custom_all_reduce_v2_config.py.
std::int64_t parse_blocks(const json::Value& value, std::int64_t sm_count) {
  if (value.is_number()) return value.integer();
  if (!value.at("sm_count").boolean())
    throw std::runtime_error("custom_all_reduce_v2: unsupported block count");
  const auto& fields = value.object();
  const auto cap = fields.find("max");
  return cap == fields.end() ? sm_count : std::min(cap->second.integer(), sm_count);
}

}  // namespace

std::int64_t custom_all_reduce_v2_two_shot_push_slot_bytes(std::int64_t nbytes,
                                                           std::int64_t world_size) noexcept {
  const std::int64_t vectors = 16 * world_size;
  return 32 * ((nbytes + vectors - 1) / vectors);
}

std::int64_t custom_all_reduce_v2_two_shot_push_max_bytes(std::int64_t slot_bytes,
                                                          std::int64_t world_size) noexcept {
  return world_size * 16 * (slot_bytes / 32);
}

std::int64_t CustomAllReduceV2Heuristic::max_push_bytes(std::int64_t world_size) const noexcept {
  return std::max(one_shot_push_threshold, custom_all_reduce_v2_two_shot_push_slot_bytes(
                                               two_shot_push_threshold, world_size));
}

std::int64_t CustomAllReduceV2Heuristic::max_pull_bytes() const noexcept {
  // The pull workspace hosts every pull-variant kernel.
  return std::max({one_shot_pull_threshold, two_shot_pull_threshold, mc_max_bytes});
}

CustomAllReduceV2Heuristic CustomAllReduceV2Heuristic::clip(
    std::int64_t max_push_bytes, std::int64_t max_pull_bytes,
    std::int64_t world_size) const noexcept {
  return {std::min(one_shot_push_threshold, max_push_bytes),
          std::min(one_shot_pull_threshold, max_pull_bytes),
          std::min(two_shot_pull_threshold, max_pull_bytes),
          std::min(mc_min_bytes, max_pull_bytes),
          std::min(mc_max_bytes, max_pull_bytes),
          std::min(two_shot_push_threshold,
                   custom_all_reduce_v2_two_shot_push_max_bytes(max_push_bytes, world_size))};
}

std::int64_t CustomAllReduceV2Config::max_push_bytes(std::int64_t world_size) const noexcept {
  return std::max(graph.max_push_bytes(world_size), eager.max_push_bytes(world_size));
}

std::int64_t CustomAllReduceV2Config::max_pull_bytes() const noexcept {
  return std::max(graph.max_pull_bytes(), eager.max_pull_bytes());
}

std::map<std::int64_t, CustomAllReduceV2Config> custom_all_reduce_v2_configs(
    const json::Value& table, std::int64_t sm_count) {
  if (sm_count <= 0) throw std::invalid_argument("custom_all_reduce_v2: invalid SM count");
  std::map<std::int64_t, CustomAllReduceV2Config> configs;
  // symm_workspace.py's shared epoch is the only communicator ABI.
  const auto abi = table.object().find("workspace_abi");
  if (abi == table.object().end() || abi->second.string() != "shared_epoch_v1")
    throw std::runtime_error("custom_all_reduce_v2: unsupported workspace ABI (requires shared_epoch_v1)");
  for (const auto& [world, entry] : table.at("world_sizes").object()) {
    CustomAllReduceV2Config config;
    config.workspace_sm_count = sm_count;
    config.graph = parse_heuristic(entry.at("graph"));
    config.eager = parse_heuristic(entry.at("eager"));
    config.num_push_blocks = parse_blocks(entry.at("num_push_blocks"), sm_count);
    config.num_pull_blocks = parse_blocks(entry.at("num_pull_blocks"), sm_count);
    if (const auto& mc = entry.at("num_mc_blocks"); !mc.is_null())
      config.num_mc_blocks = parse_blocks(mc, sm_count);
    configs.emplace(std::stoll(world), config);
  }
  if (configs.empty()) throw std::runtime_error("custom_all_reduce_v2: table lists no world size");
  return configs;
}

CustomAllReduceV2Layout custom_all_reduce_v2_layout(const CustomAllReduceV2Config& base,
                                                    std::int64_t world_size,
                                                    std::int64_t max_size) {
  if (world_size < 2) throw std::invalid_argument("custom_all_reduce_v2: world size must be > 1");
  CustomAllReduceV2Layout layout;
  const std::int64_t max_pull_size = std::min(base.max_pull_bytes(), max_size);
  const std::int64_t max_push_size = std::min(base.max_push_bytes(world_size), max_size);
  // Zero on the pull size opts out of the pull half (pull_enabled).
  const bool pull_enabled = max_pull_size > 0;
  layout.max_pull_size =
      pull_enabled ? ceil_align(std::max(max_pull_size, kAlignBytes), kAlignBytes) : 0;
  layout.max_push_size = ceil_align(std::max(max_push_size, kAlignBytes), kAlignBytes);
  layout.max_size = std::max(layout.max_pull_size, layout.max_push_size);
  layout.config = base;
  layout.config.graph = base.graph.clip(layout.max_push_size, layout.max_pull_size, world_size);
  layout.config.eager = base.eager.clip(layout.max_push_size, layout.max_pull_size, world_size);
  if (!pull_enabled) layout.config.num_mc_blocks.reset();

  layout.push_bytes = 2 * world_size * layout.max_push_size;  // 2 phases x world_size peers
  layout.pull_offset = layout.push_bytes;
  layout.semaphore_offset = layout.push_bytes + layout.max_pull_size;
  const std::int64_t semaphore_bytes =
      kSemaphoreBytes * std::max(base.workspace_sm_count, layout.config.num_pull_blocks);
  layout.total_bytes = layout.semaphore_offset + semaphore_bytes;
  return layout;
}

std::string_view custom_all_reduce_v2_algo_name(CustomAllReduceV2Algo algo) noexcept {
  switch (algo) {
    case CustomAllReduceV2Algo::OneShotPush:
      return "1shot_push";
    case CustomAllReduceV2Algo::OneShotPull:
      return "1shot_pull";
    case CustomAllReduceV2Algo::TwoShotPull:
      return "2shot_pull";
    case CustomAllReduceV2Algo::TwoShotPush:
      return "2shot_push";
  }
  return "";
}

std::optional<CustomAllReduceV2Choice> custom_all_reduce_v2_pick(
    const CustomAllReduceV2Config& config, std::int64_t nbytes, bool can_use_graph) noexcept {
  const auto& heuristic = can_use_graph ? config.graph : config.eager;
  const bool can_use_multicast = config.num_mc_blocks.has_value();
  if (nbytes <= heuristic.one_shot_push_threshold)
    return CustomAllReduceV2Choice{CustomAllReduceV2Algo::OneShotPush};
  if (nbytes <= heuristic.two_shot_push_threshold)
    return CustomAllReduceV2Choice{CustomAllReduceV2Algo::TwoShotPush};
  if (nbytes <= heuristic.one_shot_pull_threshold)
    return CustomAllReduceV2Choice{CustomAllReduceV2Algo::OneShotPull, can_use_graph};
  if (can_use_multicast && heuristic.mc_contains(nbytes))
    return CustomAllReduceV2Choice{CustomAllReduceV2Algo::TwoShotPull, false, true};
  if (nbytes <= heuristic.two_shot_pull_threshold)
    return CustomAllReduceV2Choice{CustomAllReduceV2Algo::TwoShotPull, can_use_graph};
  return std::nullopt;
}

std::int64_t custom_all_reduce_v2_size_invariant_bytes(
    const CustomAllReduceV2Config& config) noexcept {
  const bool multicast = config.num_mc_blocks.has_value();
  // The thresholds each accept a prefix of sizes; the multicast range
  // extends it only when it starts inside or right after that prefix.
  const auto limit = [multicast](const CustomAllReduceV2Heuristic& h) {
    std::int64_t prefix = std::max({h.one_shot_push_threshold, h.two_shot_push_threshold,
                                    h.one_shot_pull_threshold, h.two_shot_pull_threshold});
    if (multicast && h.mc_max_bytes > prefix && h.mc_min_bytes <= prefix + 16)
      prefix = h.mc_max_bytes;
    return prefix;
  };
  return std::min(limit(config.graph), limit(config.eager));
}

}  // namespace qvac_grid
