#pragma once
#include <unordered_set>

#include <ATen/ATen.h>

#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "qvac_grid/model_loader/checkpoint.h"

namespace qvac_grid {

struct TensorNarrow {
  std::int64_t start = 0;
  std::int64_t length = 0;
};

// Adapts the existing mmap-backed safetensors reader to owning LibTorch
// tensors. No Python or Hugging Face loader is involved.
class TorchCheckpoint final {
 public:
  explicit TorchCheckpoint(const std::filesystem::path& model_directory);

  const std::filesystem::path& model_directory() const noexcept { return model_directory_; }

  [[nodiscard]] at::Tensor load(
      std::string_view name,
      const at::Device& device = at::Device(at::kCPU));

  [[nodiscard]] std::vector<std::string> tensor_names() const { return checkpoint_.tensor_names(); }
  [[nodiscard]] TensorInfo tensor_info(std::string_view name);
  [[nodiscard]] bool contains(std::string_view name) const { return checkpoint_.contains(name); }
  // A read-only CPU tensor over the mmap-backed source, valid while this
  // checkpoint lives: weight loaders narrow it and copy only their slice.
  [[nodiscard]] at::Tensor view(std::string_view name);

  // Materializes only the requested range from the mmap-backed source. This
  // avoids cloning a complete checkpoint tensor before TP/EP slicing.
  [[nodiscard]] at::Tensor load_narrow(
      std::string_view name,
      std::int64_t dimension,
      std::int64_t start,
      std::int64_t length,
      const at::Device& device = at::Device(at::kCPU));

  // Concatenates source ranges along one dimension while touching only those
  // ranges. Used by fused QKV layouts whose rank-local rows are disjoint.
  [[nodiscard]] at::Tensor load_narrows(
      std::string_view name,
      std::int64_t dimension,
      const std::vector<TensorNarrow>& ranges,
      const at::Device& device = at::Device(at::kCPU));

  // Builds one owning stacked tensor directly from mmap-backed sources without
  // first cloning every individual tensor.
  [[nodiscard]] at::Tensor load_stack(
      const std::vector<std::string>& names,
      const at::Device& device,
      std::optional<at::ScalarType> output_type = std::nullopt);

  // Copies one row without cloning the complete tensor. This is used by the
  // 51.2-GB mmap-backed PLE table, where only 16 FP8 rows are touched per
  // decode token.
  [[nodiscard]] at::Tensor load_row(
      std::string_view name,
      std::int64_t row,
      const at::Device& device = at::Device(at::kCPU));

  // Coalesces arbitrary mmap-backed rows into one pinned host buffer and one
  // H2D transfer. All source tensors must share dtype and row shape.
  [[nodiscard]] at::Tensor load_rows(
      const std::vector<std::string>& names,
      const std::vector<std::int64_t>& rows,
      const at::Device& device);

  // Materializes a set of row-sharded matrices as one stable pinned-host
  // table. The result is cached by table key and row range within this loader.
  // This is used by AOT kernels that gather directly from host UVA.
  // A row range loads only that TP shard, including ranges crossing files.
  // row_count == -1 selects all remaining rows. Ranges have separate cache
  // keys. Allocate the same cached pinned storage without reading weight
  // values; model parameter loaders fill its shard-overlap views.
  [[nodiscard]] at::Tensor allocate_pinned_concatenated_rows(
      const std::vector<std::string> &names, std::string cache_key,
      std::int64_t row_start = 0, std::int64_t row_count = -1);
  [[nodiscard]] at::Tensor load_pinned_concatenated_rows(
      const std::vector<std::string>& names, std::string cache_key,
      std::int64_t row_start = 0, std::int64_t row_count = -1);

  [[nodiscard]] std::size_t mapped_shard_count() const;

 private:
  std::filesystem::path model_directory_;
  Checkpoint checkpoint_;
  std::unordered_map<std::string, at::Tensor> pinned_tables_;
  std::unordered_set<std::string> loaded_pinned_tables_;
};

}  // namespace qvac_grid
