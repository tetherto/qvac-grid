#pragma once
#include <ATen/ATen.h>
#include <cstdint>

namespace qvac_grid {
struct ExpertLocationConfig {
  std::int64_t num_layers;
  std::int64_t num_logical_experts;
  std::int64_t ep_size = 1;
};

// Dense inverse lists use -1 for unused physical slots. CPU copies belong to
// the loader; device maps to the runner.
struct ExpertLocationMetadata {
  at::Tensor physical_to_logical_map, physical_to_logical_map_cpu;
  at::Tensor logical_to_all_physical_map, logical_to_all_physical_map_cpu;
  at::Tensor logical_to_all_physical_map_num_valid;
  std::int64_t ep_size;
  static ExpertLocationMetadata init_by_mapping(const at::Tensor& mapping,
      std::int64_t logical_experts, std::int64_t ep_size, at::Device device);
  static ExpertLocationMetadata init_trivial(ExpertLocationConfig, at::Device);
};
}  // namespace qvac_grid
