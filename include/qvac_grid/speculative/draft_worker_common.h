#pragma once

#include "qvac_grid/model_executor/model_runner.h"
#include "qvac_grid/layers/linear/linear.h"
#include "qvac_grid/layers/attention/attention_registry.h"
#include "qvac_grid/model_loader/kernel_manifest.h"
#include <filesystem>

namespace qvac_grid {
class DraftTpModelWorker;

// The sampler's owner releases captures before sampler teardown; the sampler is
// a typed callable.
ModelRunner::CaptureTailHook make_draft_sampler_capture_hook(
    std::function<void(const at::Tensor&, const at::Tensor&)>);

struct DFlashVerifyInput;
// The draft block's DFlashVerifyInput (no tokens, positions or mask; NULL
// hidden capture). Its uniform width drives the draft backend's verify plan,
// without the EAGLE query-tile hint.
std::shared_ptr<DFlashVerifyInput> make_draft_block_spec_info(
    std::int64_t draft_token_num, const at::Device& device);

// Uniform draft inputs for the decode CUDA graph runner. The existing runner
// owns graphs; this adapter owns only stable inputs and backend plans.
CudaGraphInit make_draft_decode_graph_init(ModelRunner&,
    std::vector<std::int64_t> batch_sizes, std::int64_t token_width,
    std::int64_t hidden_size, at::ScalarType dtype, std::shared_ptr<NcclGroup> capture_group);

// Resolved load_model inputs, not server flags. The caller supplies the
// target's absolute context length in ModelRunnerConfig and its existing TP
// group. Package/linear resources outlive the returned worker.
struct DraftModelOptions {
  std::filesystem::path checkpoint;
  LinearOptions linear;
  std::int64_t block_size = 0, page_size = 0, max_total_tokens = 0;
  std::int64_t target_vocab_size = 0;
  AttentionBackendSelection attention;
  KernelSelection kernel_selection;
  bool deterministic = false;
  std::optional<at::ScalarType> kv_dtype;
};

// Runs after backend/layout resolution. The ModelAdapter registry chooses the
// executable; the owning speculative worker initializes weights before
// allocating either model's pools.
std::unique_ptr<DraftTpModelWorker> build_draft_tp_worker(
    ModelRunnerConfig, DraftModelOptions, const AotKernelPackage&);
}  // namespace qvac_grid
