#pragma once

#include "qvac_grid/layers/attention/gated_delta_layer.h"
#include "qvac_grid/layers/attention/gdn_kernel_dispatcher.h"
#include "qvac_grid/layers/attention/gdn_attention_metadata.h"

#include "qvac_grid/model_executor/piecewise_cuda_graph.h"

#include "qvac_grid/kernels/autotune_table.h"
#include "qvac_grid/mem_cache/mamba_state_pool.h"
#include "qvac_grid/kernels/package_kernels.h"
#include "qvac_grid/layers/linear/linear.h"
#include "qvac_grid/layers/linear/linear_partition.h"
#include "qvac_grid/model_loader/torch_checkpoint.h"

#include <ATen/ATen.h>
#include <c10/cuda/CUDAStream.h>

#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace qvac_grid {

class GatedDeltaNet final : private GatedDeltaLayer {
 public:
  GatedDeltaNet(ModelWeights& weights, const QuantizationConfig* quant_config,
                const std::string& prefix, std::int64_t pool_layer, GatedDeltaConfig config,
                const PackageKernels& kernels, const AutotuneTable& tuning,
                const at::Device& device, std::int64_t tp_rank = 0, std::int64_t tp_size = 1,
                LinearAttnBackends backends = {"triton", "triton", "triton"});

  [[nodiscard]] at::Tensor forward(const at::Tensor& hidden, const GatedDeltaBatch& batch,
                                   MambaStatePool& pool) const;

  using GatedDeltaLayer::set_piecewise_pool;
  using GatedDeltaLayer::piecewise_replays;

  // Input projections, also exposed for projection fixtures.
  using GatedDeltaLayer::input_projections;

  // Stages, for fixtures.
  using Stages = GDNForwardStages;
  [[nodiscard]] Stages forward_stages(const at::Tensor& hidden, const GatedDeltaBatch& batch,
                                      MambaStatePool& pool) const;

  void set_layer_id(std::int64_t id) { layer_id_ = id; }
 private:
  friend class GDNAttnBackend;
  std::int64_t layer_id_ = 0;
  [[nodiscard]] GDNLayerState layer_state(MambaStatePool& pool,
                                          bool target_verify) const;

  const PackageKernels& kernels_;
  GDNKernelDispatcher dispatcher_;
  const AutotuneTable& tuning_;
  std::int64_t pool_layer_;
};

}  // namespace qvac_grid
