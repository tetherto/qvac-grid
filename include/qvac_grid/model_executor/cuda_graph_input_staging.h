#pragma once

// Graph-input staging shared by the CUDA graph adapters: a replay copies the
// live rows into the head of a captured input buffer, and reset_graph_padding
// resets only the padded tail [rows, capacity) to the slot's pad value (nothing
// for an unpadded replay). The head is overwritten every replay, so the buffer
// holds exactly what a whole-buffer reset followed by the copy would.

#include <ATen/ATen.h>
#include <ATen/ops/_foreach_copy.h>

#include <cstdint>
#include <map>
#include <stdexcept>
#include <vector>

namespace qvac_grid {
class PackageKernels;
// Copies small tensors with one runtime-compiled kernel when they pass its
// admission rules. False means these tensors need grouped ATen copies.
bool try_small_graph_copy(const PackageKernels&, const std::vector<at::Tensor>& destinations,
                          const std::vector<at::Tensor>& sources);

// Resets the padded tail [rows, capacity) to `pad` along `dim`.
inline void reset_graph_padding(const at::Tensor &buffer, std::int64_t rows,
                                const at::Scalar &pad = 0, std::int64_t dim = 0) {
  const std::int64_t capacity = buffer.size(dim);
  if (rows < 0 || rows > capacity)
    throw std::invalid_argument("graph input rows exceed the captured buffer");
  if (rows < capacity)
    buffer.narrow(dim, rows, capacity - rows).fill_(pad);
}

// fill_from for one slot: `source` fills the head along `dim`, the padded
// tail is reset to `pad`.
inline void stage_graph_rows(const at::Tensor &buffer, const at::Tensor &source,
                             const at::Scalar &pad = 0, std::int64_t dim = 0) {
  const std::int64_t rows = source.size(dim);
  reset_graph_padding(buffer, rows, pad, dim);
  if (rows > 0)
    buffer.narrow(dim, 0, rows).copy_(source);
}

// Batch small device fields by destination/source dtype. Large hidden-state
// buffers retain copy_ and its contiguous DMA path. Tensor handles keep
// temporary source metadata alive.
class GraphInputCopyBatch {
 public:
  explicit GraphInputCopyBatch(const PackageKernels* kernels = nullptr) : kernels_(kernels) {}
  void add_rows(const at::Tensor& buffer, const at::Tensor& source,
                const at::Scalar& pad = 0) {
    if (buffer.dim() == 0 || buffer.dim() != source.dim() ||
        buffer.sizes().slice(1) != source.sizes().slice(1) ||
        buffer.device() != source.device())
      throw std::invalid_argument("graph input copy requires matching row shapes and devices");
    reset_graph_padding(buffer, source.size(0), pad);
    if (source.size(0) == 0) return;
    auto& group = groups_[{buffer.scalar_type(), source.scalar_type()}];
    group.first.push_back(buffer.narrow(0, 0, source.size(0)));
    group.second.push_back(source);
    destinations_.push_back(group.first.back());
    sources_.push_back(source);
  }
  void copy() const {
    if (kernels_ && try_small_graph_copy(*kernels_, destinations_, sources_)) return;
    for (const auto& [types, tensors] : groups_)
      at::_foreach_copy_(tensors.first, tensors.second);
  }
 private:
  using Tensors = std::pair<std::vector<at::Tensor>, std::vector<at::Tensor>>;
  std::map<std::pair<at::ScalarType, at::ScalarType>, Tensors> groups_;
  const PackageKernels* kernels_;
  std::vector<at::Tensor> destinations_, sources_;
};

} // namespace qvac_grid
