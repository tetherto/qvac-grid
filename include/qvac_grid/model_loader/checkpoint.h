#pragma once

#include "qvac_grid/model_loader/safetensors.h"

#include <cstddef>
#include <filesystem>
#include <memory>
#include <span>
#include <vector>
#include <string>
#include <string_view>

namespace qvac_grid {

struct CheckpointTensor {
  TensorInfo info;
  std::span<const std::byte> data;
};

class Checkpoint {
 public:
  explicit Checkpoint(const std::filesystem::path& model_directory);
  ~Checkpoint();

  Checkpoint(const Checkpoint&) = delete;
  Checkpoint& operator=(const Checkpoint&) = delete;
  Checkpoint(Checkpoint&&) noexcept;
  Checkpoint& operator=(Checkpoint&&) noexcept;

  [[nodiscard]] std::vector<std::string> tensor_names() const;
  [[nodiscard]] bool contains(std::string_view name) const;
  [[nodiscard]] CheckpointTensor tensor(std::string_view name);
  [[nodiscard]] std::size_t mapped_shard_count() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace qvac_grid
