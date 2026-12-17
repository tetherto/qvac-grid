#pragma once
#include "qvac_grid/model_loader/model_weights.h"

namespace qvac_grid {
inline WeightLoader gdn_conv_weight_loader(std::vector<std::int64_t> widths,
                                          std::int64_t tp_rank, std::int64_t tp_size) {
  return [widths, tp_rank, tp_size](Parameter& param, const at::Tensor& source, const LoadedShardId&) {
        std::int64_t src = 0, dst = 0;
        const auto flat = source.reshape({source.size(0), source.size(-1)});
        for (const auto width : widths) {
          const auto local = width / tp_size;
          param.data.narrow(0, dst, local).copy_(flat.narrow(0, src + tp_rank * local, local));
          src += width; dst += local;
        }
      };
}
inline WeightLoader gdn_head_weight_loader(std::int64_t tp_rank, std::int64_t tp_size) {
  return [tp_rank, tp_size](Parameter& param, const at::Tensor& source,
                                             const LoadedShardId&) {
    const auto width = source.size(0) / tp_size;
    param.data.copy_(source.narrow(0, tp_rank * width, width));
  };
}
}  // namespace qvac_grid
