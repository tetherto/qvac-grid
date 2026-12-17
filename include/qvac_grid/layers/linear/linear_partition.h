#pragma once

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include "qvac_grid/model_loader/torch_checkpoint.h"

namespace qvac_grid {

// LinearBase's checkpoint partition, applied before quantization processing.
// Packed projections partition each logical output independently. Replicas
// describe QKVParallelLinear's replicated KV heads when TP exceeds Hkv.
struct LinearPartition {
  enum class Kind { Replicated, Column, Row };
  Kind kind = Kind::Replicated;
  std::int64_t rank = 0;
  std::int64_t size = 1;
  std::vector<std::vector<std::int64_t>> output_groups;
  std::vector<std::int64_t> replicas;
  // ParallelLMHead pads the vocabulary before partitioning. Only the
  // unpadded source rows exist in the checkpoint; the remaining rows are 0.
  std::int64_t padded_rows = 0;

  [[nodiscard]] std::vector<TensorNarrow> ranges(std::int64_t rows,
                                                 std::size_t shard) const {
    if (size <= 0 || rank < 0 || rank >= size)
      throw std::invalid_argument("invalid linear TP rank/size");
    const auto replication = replicas.empty() ? 1 : replicas.at(shard);
    if (replication <= 0 || size % replication != 0)
      throw std::invalid_argument("invalid linear TP replication");
    const auto partitions = size / replication;
    const auto partition = rank / replication;
    const auto groups = output_groups.empty() ? std::vector<std::int64_t>{rows}
                                              : output_groups.at(shard);
    std::vector<TensorNarrow> result;
    std::int64_t offset = 0;
    for (const auto width : groups) {
      if (width <= 0 || width % partitions != 0)
        throw std::invalid_argument(
            "linear output group is not divisible by TP");
      result.push_back(
          {offset + partition * (width / partitions), width / partitions});
      offset += width;
    }
    if (offset != rows)
      throw std::invalid_argument(
          "linear output groups do not cover checkpoint rows");
    return result;
  }

  [[nodiscard]] at::Tensor load(TorchCheckpoint& checkpoint,
                                const std::string& name,
                                const at::Device& device,
                                std::size_t shard = 0) const {
    if (kind == Kind::Replicated || size == 1)
      return checkpoint.load(name, device);
    const auto info = checkpoint.tensor_info(name);
    if (kind == Kind::Column) {
      if (padded_rows > 0) {
        auto shape = info.shape;
        const auto source_rows = shape.at(0);
        if (padded_rows < source_rows || padded_rows % size != 0)
          throw std::invalid_argument("invalid padded vocabulary partition");
        shape[0] = padded_rows / size;
        auto result = at::zeros(
            shape, at::TensorOptions().device(device).dtype(
                       checkpoint.load_narrow(name, 0, 0, 1).scalar_type()));
        const auto begin = rank * shape[0];
        const auto count =
            std::max<std::int64_t>(0, std::min(shape[0], source_rows - begin));
        if (count > 0)
          result.narrow(0, 0, count)
              .copy_(checkpoint.load_narrow(name, 0, begin, count, device));
        return result;
      }
      return checkpoint.load_narrows(name, 0, ranges(info.shape.at(0), shard),
                                     device);
    }
    const auto columns = info.shape.at(1);
    if (size <= 0 || rank < 0 || rank >= size || columns % size != 0)
      throw std::invalid_argument(
          name + ": packed input dimension is not divisible by TP");
    return checkpoint.load_narrow(name, 1, rank * (columns / size),
                                  columns / size, device);
  }
};

}  // namespace qvac_grid
