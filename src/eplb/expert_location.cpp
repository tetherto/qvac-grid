#include "qvac_grid/eplb/expert_location.h"
#include <algorithm>
#include <stdexcept>
#include <vector>

namespace qvac_grid {
ExpertLocationMetadata ExpertLocationMetadata::init_by_mapping(
    const at::Tensor& mapping, std::int64_t logical_experts,
    std::int64_t ep_size, at::Device device) {
  if (!mapping.defined() || mapping.dim() != 2 || mapping.size(0) <= 0 ||
      mapping.size(1) <= 0 || mapping.scalar_type() != at::kLong ||
      logical_experts <= 0 || ep_size <= 0 || mapping.size(1) % ep_size)
    throw std::invalid_argument("expert location requires int64 [layers, physical experts] and a divisible EP layout");
  auto cpu = mapping.to(at::kCPU).contiguous();
  const auto ids = cpu.accessor<std::int64_t, 2>();
  const auto layers = cpu.size(0), physical = cpu.size(1);
  std::int64_t replicas = 1;
  for (std::int64_t l = 0; l < layers; ++l) {
    std::vector<std::int64_t> count(logical_experts);
    for (std::int64_t p = 0; p < physical; ++p) {
      const auto logical = ids[l][p];
      if (logical < 0 || logical >= logical_experts)
        throw std::invalid_argument("expert location logical ID is out of range");
      replicas = std::max(replicas, ++count[logical]);
    }
  }
  auto inverse = at::full({layers, logical_experts, replicas}, -1, cpu.options());
  auto entries = inverse.accessor<std::int64_t, 3>();
  for (std::int64_t l = 0; l < layers; ++l) {
    std::vector<std::int64_t> count(logical_experts);
    for (std::int64_t p = 0; p < physical; ++p) {
      const auto logical = ids[l][p];
      entries[l][logical][count[logical]++] = p;
    }
  }
  auto forward_device = cpu.to(device);
  auto inverse_device = inverse.to(device);
  auto padded = at::constant_pad_nd(inverse_device, {0, physical - replicas}, -1);
  auto valid = at::count_nonzero(inverse_device.ne(-1), at::IntArrayRef{-1});
  return {forward_device, forward_device.cpu(), padded, padded.cpu(), valid, ep_size};
}

ExpertLocationMetadata ExpertLocationMetadata::init_trivial(
    ExpertLocationConfig config, at::Device device) {
  if (config.num_layers <= 0 || config.num_logical_experts <= 0)
    throw std::invalid_argument("expert location requires positive layer and expert counts");
  return init_by_mapping(at::arange(config.num_logical_experts, at::kLong)
      .repeat({config.num_layers, 1}), config.num_logical_experts, config.ep_size, device);
}
}  // namespace qvac_grid
