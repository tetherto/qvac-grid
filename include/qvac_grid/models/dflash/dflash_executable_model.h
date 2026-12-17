#pragma once

#include "qvac_grid/models/dflash/dflash_model.h"
#include "qvac_grid/model_executor/executable_model.h"
#include "qvac_grid/layers/attention/attention_registry.h"

namespace qvac_grid {
class ModelRunner;

// Resolved runner configuration, not additional server flags. Capacities come
// from the target/draft memory configurator; the worker owns their resolution.
struct DFlashExecutionOptions {
  std::filesystem::path checkpoint;
  LinearOptions linear;
  std::int64_t block_size = 0, page_size = 0, max_total_tokens = 0;
  std::int64_t target_vocab_size = 0;
  AttentionBackendSelection attention;
  KernelSelection kernel_selection;
  bool deterministic = false;
  std::optional<at::ScalarType> kv_dtype;
};

// Startup/forward adapter for the DFLASH draft model on the existing runner.
// The runner owns pools/backend. Target embedding/head and PackageKernels are
// borrowed and must outlive the draft. Construction allocates no CUDA tensors.
class DFlashExecutableModel final : public ExecutableModel {
 public:
  DFlashExecutableModel(ModelRunner&, DFlashModelConfig, DFlashExecutionOptions,
      const AotKernelPackage&);
  std::string_view architecture() const noexcept override { return architecture_; }
  std::int64_t vocab_size() const noexcept override { return vocab_size_; }
  void load_weights() override;
  void alloc_memory_pool() override;
  ModelMemoryLayout draft_memory_layout() const override;
  void configure_draft_capacity(std::int64_t tokens, std::int64_t page_size) override;
  std::unique_ptr<AttentionBackend> make_attention_backend() override;
  ModelRunnerOutput forward(ForwardBatch&, std::int64_t split_forward_count = 1) override;
  DFlashDraftModel& draft_model() const;
  DFlashModelHooks& dflash_model_hooks() override { return draft_model(); }
 private:
  ModelRunner& runner_;
  DFlashModelConfig config_;
  DFlashExecutionOptions options_;
  const AotKernelPackage& package_;
  std::string architecture_;
  std::int64_t vocab_size_ = 0;
  std::unique_ptr<DFlashDraftModel> model_;
  std::map<std::int64_t, std::size_t> layer_slots_;
};
}  // namespace qvac_grid
