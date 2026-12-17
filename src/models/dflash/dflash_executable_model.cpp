#include "qvac_grid/models/dflash/dflash_executable_model.h"
#include "qvac_grid/model_executor/model_runner.h"
#include "qvac_grid/layers/attention/flashattention_backend.h"
#include "qvac_grid/layers/attention/flashinfer_paged_attention.h"
#include "qvac_grid/layers/attention/paged_attention_backend.h"
#include <algorithm>
#include <stdexcept>

namespace qvac_grid {
DFlashExecutableModel::DFlashExecutableModel(ModelRunner& runner,
    DFlashModelConfig config, DFlashExecutionOptions options,
    const AotKernelPackage& package)
    : runner_(runner), config_(std::move(config)), options_(std::move(options)),
      package_(package), architecture_("DFlashDraftModel") {
  const auto& fields = config_.hf_config.object();
  const auto vocab = fields.find("vocab_size");
  // A missing vocab_size takes the target's; this does not rewrite hf_config or
  // change the draft's parameter shapes.
  vocab_size_ = vocab == fields.end() || vocab->second.is_null()
      ? options_.target_vocab_size : config_.vocab_size;
  if (const auto it = fields.find("architectures"); it != fields.end() &&
      !it->second.is_null() && !it->second.array().empty()) {
    architecture_ = it->second.array().front().string();
    for (const auto& name : it->second.array())
      if (name.string() == "DFlashDraftModel" || name.string() == "DFlash2DraftModel") {
        architecture_ = name.string();
        break;
      }
  }
  if (architecture_ != "DFlashDraftModel" && architecture_ != "DFlash2DraftModel")
    throw std::invalid_argument("unsupported DFlash draft architecture: " + architecture_);
  if (!options_.linear.kernels || options_.linear.device != runner_.device())
    throw std::invalid_argument("DFlash draft requires runner-local kernels and linear device");
  options_.attention.is_draft_worker = true;
}

void DFlashExecutableModel::load_weights() {
  if (model_) throw std::logic_error("DFlash draft weights already loaded");
  if (architecture_ == "DFlash2DraftModel")
    model_ = std::make_unique<DFlash2DraftModel>(config_, options_.linear);
  else model_ = std::make_unique<DFlashDraftModel>(config_, options_.linear);
  TorchCheckpoint checkpoint(options_.checkpoint);
  model_->load_weights(checkpoint);
  model_->set_block_size(options_.block_size);
}

DFlashDraftModel& DFlashExecutableModel::draft_model() const {
  if (!model_) throw std::logic_error("DFlash draft weights are not loaded");
  return *model_;
}

ModelMemoryLayout DFlashExecutableModel::draft_memory_layout() const {
  const auto tp = options_.linear.tp_group.world_size;
  const auto kv_heads = std::max<std::int64_t>(1, config_.num_kv_heads / tp);
  ModelMemoryLayout layout;
  layout.kv_page_size = options_.page_size;
  layout.kv_head_dim = config_.head_dim;
  layout.kv_dtype = options_.kv_dtype.value_or(options_.linear.params_dtype);
  layout.attention_layers.assign(config_.num_layers,
      AttentionKvLayerDescriptor{kv_heads, config_.head_dim, config_.head_dim,
                                 layout.kv_dtype});
  return layout;
}

void DFlashExecutableModel::configure_draft_capacity(std::int64_t tokens, std::int64_t page_size) {
  if (runner_.stage() != ModelRunner::Stage::kInitialized || tokens <= 0 || page_size <= 0)
    throw std::logic_error("draft capacity requires initialized weights and positive target capacities");
  options_.max_total_tokens = tokens;
  options_.page_size = page_size;
}

void DFlashExecutableModel::alloc_memory_pool() {
  draft_model();
  const auto layout = draft_memory_layout();
  const auto kv_heads = std::max<std::int64_t>(1,
      config_.num_kv_heads / options_.linear.tp_group.world_size);
  runner_.init_memory_pool(layout, options_.max_total_tokens, 0);
  auto& pool = *runner_.kv_pools().front();
  for (std::int64_t i = 0; i < config_.num_layers; ++i)
    layer_slots_[i] = pool.register_mha_layer(kv_heads);
}

std::unique_ptr<AttentionBackend> DFlashExecutableModel::make_attention_backend() {
  const auto tp = options_.linear.tp_group.world_size;
  const auto heads = config_.num_heads / tp;
  const auto kv_heads = std::max<std::int64_t>(1, config_.num_kv_heads / tp);
  // The draft binds FA3 or FlashInfer and rejects other backends (such as
  // Triton or TRT-LLM) loudly at startup.
  const auto resolved = resolve_attention_backend_strs(options_.attention);
  bool fa3 = false, flashinfer = false;
  for (const auto& backend : {resolved.prefill, resolved.decode}) {
    if (backend == "fa3") fa3 = true;
    else if (backend == "flashinfer") flashinfer = true;
    else throw std::invalid_argument("DFLASH draft attention backend '" + backend +
        "' is not implemented natively; pass --speculative-draft-attention-backend fa3 or flashinfer");
  }
  AttentionBackendContext context;
  auto& pool = *runner_.kv_pools().front();
  if (fa3)
    context.bind(FlashAttentionBackendParameters{package_, *options_.linear.kernels,
        options_.kernel_selection, pool, layer_slots_, heads, kv_heads,
        options_.deterministic, false, runner_.request_pool()->req_to_token()});
  if (flashinfer) {
    // A sliding-window layer gives the backend its window (SLIDING_WINDOW
    // wrapper dispatch).
    std::optional<std::int64_t> window;
    bool full_layers = false;
    for (std::int64_t layer = 0; layer < config_.num_layers; ++layer) {
      const auto size = config_.attention_params(layer).first;
      if (size >= 0) window = size; else full_layers = true;
    }
    const auto dtype = options_.linear.params_dtype;
    // The KV pool is token-major and req_to_token maps every token, so a
    // sliding-window draft indexes it with page size 1 even when the target
    // allocates in larger pages (GLM-5.3-Flash on SM100: 64).
    PagedAttentionGeometry geometry{flashinfer_batch_prefill_module(dtype, config_.head_dim, false),
        runner_.device(), heads, kv_heads, config_.head_dim, window ? 1 : options_.page_size};
    geometry.is_multimodal = false;
    geometry.req_to_token = runner_.request_pool()->req_to_token();
    if (window) {
      geometry.sliding_window_size = window;
      geometry.swa_module = flashinfer_batch_prefill_module(dtype, config_.head_dim, true);
      geometry.has_full_attention_layers = full_layers;
    }
    // Load the planned module before graph capture; a package without it
    // refuses the draft here, naming the missing operation.
    (void)options_.linear.kernels->tvm_function(
        window ? geometry.swa_module : geometry.module, "plan");
    context.bind(PagedAttentionBackendParameters{*options_.linear.kernels, std::move(geometry),
        &pool, layer_slots_});
  }
  AttentionBackendConfig config;
  config.is_draft_worker = true;
  return attention_backend_registry().build(resolved, config, context);
}

ModelRunnerOutput DFlashExecutableModel::forward(ForwardBatch& batch, std::int64_t) {
  // The draft returns hidden states; its worker applies the shared target
  // head/selector. Do not run a logits processor or sampler here.
  ModelRunnerOutput result;
  result.logits_output.hidden_states =
      draft_model().forward(batch.positions, batch, batch.input_embeds);
  return result;
}
}  // namespace qvac_grid
