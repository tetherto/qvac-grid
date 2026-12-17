#pragma once

#include "qvac_grid/models/glm5_next/glm5_next_executable_model.h"
#include "qvac_grid/model_loader/model_weights.h"
#include "qvac_grid/distributed/nccl_group.h"

namespace qvac_grid {
namespace layer_boundary { class LayerStack; }
class DpRowTransport;
struct Glm5NextGatherHook;
// `row_transport` (optional, over the TP group) carries the FFN's MAX_LEN
// attention-DP gather and reduce-scatter return where it applies.
layer_boundary::LayerStack glm5_next_layer_stack(const DpAttentionConfig&,
    std::shared_ptr<NcclGroup>, std::shared_ptr<NcclGroup>, const PackageKernels&,
    std::shared_ptr<DpRowTransport> row_transport = {},
    std::shared_ptr<Glm5NextGatherHook> gather_hook = {});

// One process-rank model: module ownership, checkpoint loading and
// per-forward DSA/KDA bindings. Captured callbacks retain the module owner.
// Image callbacks execute the same resident vision owner and TP reduction.
Glm5NextModelBindings make_glm5_next_model_bindings(
    const std::filesystem::path& model_directory, const Glm5NextConfig&,
    Glm5NextPools, std::shared_ptr<PackageKernels>, const AutotuneTable&,
    const at::Device&, LinearParallelGroup, std::shared_ptr<NcclGroup>,
    std::shared_ptr<class TopkV2Ops>, std::shared_ptr<class MultimemAllGatherer> = {},
    LinearAttnBackends = {"triton", "triton", "triton"},
    std::string moe_runner_backend = "marlin",
    std::optional<DpAttentionLogitsContext> dp_attention = std::nullopt,
    bool enable_dp_lm_head = false, std::int64_t ep_size = 1);
}  // namespace qvac_grid
