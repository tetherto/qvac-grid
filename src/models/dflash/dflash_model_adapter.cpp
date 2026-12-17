#include "qvac_grid/models/dflash/dflash_model_adapter.h"
#include "qvac_grid/models/dflash/dflash_executable_model.h"
#include "qvac_grid/speculative/draft_worker_common.h"
#include "qvac_grid/model_executor/generation_runtime.h"
#include <fstream>
#include <sstream>

namespace qvac_grid {
namespace {
DFlashModelConfig read_config(const std::filesystem::path& directory) {
  const auto path = directory / "config.json";
  std::ifstream file(path);
  if (!file) throw std::runtime_error("cannot read draft configuration: " + path.string());
  std::ostringstream text;
  text << file.rdbuf();
  return DFlashModelConfig::from_json(json::parse(text.str()));
}

std::unique_ptr<ExecutableModel> make_draft(ModelRunner& runner,
    const DraftModelOptions& input, const AotKernelPackage& package) {
  auto config = read_config(input.checkpoint);
  DFlashExecutionOptions options;
  options.checkpoint = input.checkpoint;
  options.linear = input.linear;
  options.kv_dtype = input.kv_dtype;
  options.block_size = input.block_size;
  options.page_size = input.page_size;
  options.max_total_tokens = input.max_total_tokens;
  options.target_vocab_size = input.target_vocab_size;
  options.attention = input.attention;
  options.kernel_selection = input.kernel_selection;
  options.deterministic = input.deterministic;
  return std::make_unique<DFlashExecutableModel>(runner, std::move(config), std::move(options), package);
}

class DFlashModelAdapter final : public ModelAdapter {
 public:
  explicit DFlashModelAdapter(std::string architecture) : architecture_(std::move(architecture)) {}
  std::string_view architecture() const noexcept override { return architecture_; }
  std::string_view runtime_factory_id() const noexcept override { return "dflash"; }
  bool has_draft_model() const noexcept override { return false; }
  DraftModelFactory draft_model_factory() const noexcept override { return &make_draft; }
  void validate_checkpoint(const std::filesystem::path& directory, const ParallelConfig& parallel,
      std::int64_t, std::int64_t) const override {
    validate_parallel_config(parallel);
    (void)read_config(directory);
  }
  void validate_aot_package(const KernelManifest& manifest, const ParallelConfig&) const override {
    manifest.validate_production_abi();
  }
  std::unique_ptr<GenerationRuntime> create_generation_runtime(const ModelRuntimeContext&) const override {
    throw std::invalid_argument(architecture_ + " is a draft model; load it through a speculative worker");
  }
 private:
  std::string architecture_;
};
}  // namespace

std::vector<ModelAdapterEntry> dflash_model_adapter_entries() {
  return {
      {"DFlashDraftModel", []() -> std::unique_ptr<ModelAdapter> {
        return std::make_unique<DFlashModelAdapter>("DFlashDraftModel"); }},
      {"DFlash2DraftModel", []() -> std::unique_ptr<ModelAdapter> {
        return std::make_unique<DFlashModelAdapter>("DFlash2DraftModel"); }},
  };
}
}  // namespace qvac_grid
