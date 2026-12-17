#pragma once

#include <ATen/ATen.h>

#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string_view>
#include <vector>

#include "qvac_grid/model_executor/forward_batch.h"
#include "qvac_grid/layers/attention/attention_backend.h"
#include "qvac_grid/model_executor/cuda_graph_init.h"
#include "qvac_grid/mem_cache/dsa_kv_pool.h"

namespace qvac_grid {

struct LogitsProcessorOutput;
struct ModelRunnerOutput;
class RotaryEmbedding;
class VocabParallelEmbedding;
class ParallelLMHead;
class DFlashModelHooks;

// ModelRunner's recursive RoPE reservation: models expose their components
// and resolved context/speculative settings; the shared layer grows storage.
struct RotaryCacheReservation {
  std::vector<RotaryEmbedding*> caches;
  std::int64_t context_length = 0;
  std::int64_t speculative_steps = 0;
  std::int64_t speculative_drafts = 0;
};

// One attention layer's contribution to the paged KV pool.  These are
// logical storage descriptors, not model-family tags: the shared cache
// configurator prices the same descriptors that PagedAttentionKvPool later
// allocates.
struct AttentionKvLayerDescriptor {
  std::int64_t kv_heads = 0;
  std::int64_t key_head_dim = 0;
  std::int64_t value_head_dim = 0;
  at::ScalarType dtype = at::kBFloat16;
  // A QSA layer also stores compressed BF16 index keys.  Zero means no
  // compressed side cache.
  std::int64_t qsa_index_heads = 0;
  std::int64_t qsa_index_head_dim = 0;
  std::int64_t qsa_compress_ratio = 0;
};

// One recurrent layer's persistent state.  A GDN/Mamba layer has both
// convolution and temporal state; a short-convolution-only sibling leaves
// the temporal dimensions at zero.
struct RecurrentStateLayerDescriptor {
  std::int64_t convolution_width = 0;
  std::int64_t convolution_length = 0;
  at::ScalarType convolution_dtype = at::kBFloat16;
  std::int64_t state_heads = 0;
  std::int64_t state_value_dim = 0;
  std::int64_t state_key_dim = 0;
  at::ScalarType state_dtype = at::kBFloat16;
};

// The pools a model's ModelRunner allocates for it. Fixed-capacity models
// declare this from config before loading; profiled models provide it after
// weights load.
struct ModelMemoryLayout {
  // Logical per-layer storage used by KVCacheConfigurator.  EAGLE draft
  // layers scale the target attention cell in the configurator.
  std::vector<AttentionKvLayerDescriptor> attention_layers;
  // Optional draft layers when their physical KV representation differs
  // from the target.  Empty means the EAGLE layer-ratio rule is
  // sufficient; populated descriptors charge the actual draft pool.
  std::vector<AttentionKvLayerDescriptor> draft_attention_layers;
  // Alternate MLA/index storage, priced from the same descriptor that the
  // runner allocates. size/max_running_requests are resolved by the runner;
  // models supply geometry, global layers and the index-share mask here.
  std::optional<DsaKvPoolDescriptor> dsa_pool;
  // Draft DSA owns index keys even when target layers share them.
  std::optional<DsaKvPoolDescriptor> draft_dsa_pool;
  std::vector<RecurrentStateLayerDescriptor> recurrent_layers;
  // Paged attention KV, one PagedAttentionKvPool per rank. A page size of 0
  // means the model keeps its own cache: the runner allocates no pools,
  // hands batches to the model unchanged, and keeps only each request slot's
  // KV locations and recurrent slot (ModelRunner::request_token_locations).
  std::int64_t kv_page_size = 0;
  // Physical mapping width when the allocator reserves beyond the public context.
  std::optional<std::int64_t> request_row_capacity;
  std::int64_t kv_head_dim = 0;
  at::ScalarType kv_dtype = at::kBFloat16;
  bool defer_kv_storage = false;
  // Whether external request placement must also populate this pool's
  // device page tables. A host-planned attention model leaves this false;
  // a model whose kernels consume the paged tables enables it.
  bool external_kv_device_mapping = false;
  // Gated delta net state in the recurrent-state pool (MambaPool's conv and
  // temporal state per layer).
  std::int64_t gated_delta_layers = 0;
  std::int64_t gated_delta_conv_width = 0;
  std::int64_t gated_delta_conv_length = 0;
  std::int64_t gated_delta_value_heads = 0;
  std::int64_t gated_delta_value_dim = 0;
  std::int64_t gated_delta_key_dim = 0;
  at::ScalarType gated_delta_conv_dtype = at::kBFloat16;
  at::ScalarType gated_delta_state_dtype = at::kBFloat16;
  // Other per-slot state the model keeps in the recurrent pool.
  std::int64_t extra_state_layers = 0;
  std::int64_t extra_state_width = 0;
  std::int64_t extra_state_length = 0;
  // Per-step states TARGET_VERIFY writes (the recurrent pool's speculative
  // buffers); 0 for none.
  std::int64_t speculative_verify_steps = 0;
  // Optional explicit rows (including padding); zero retains the caller's
  // request capacity. Tree snapshots use the resolved EAGLE top-k.
  std::int64_t speculative_verify_rows = 0;
  std::int64_t speculative_verify_topk = 1;
  // --enable-linear-replayssm-spec: the GDN ReplaySSM ring length
  // (--linear-replayssm-cache-len; 0 = off) and the rank-local key heads of
  // its key records. The ring replaces the per-step SSM states.
  std::int64_t replayssm_spec_cache_len = 0;
  std::int64_t gated_delta_key_heads = 0;
  // The lossless GDN tuple verify (gdn_verify_tuples_enabled): FP32 (u, k, g)
  // per step replace the per-step SSM states; the convolution windows stay.
  bool speculative_verify_tuples = false;
};

// Model-family boundary: the forward contract a model family implements.
// Construction is CUDA-free; load_weights is the explicit point after which
// device initialization is permitted.
//
// ModelRunner drives the startup phases in order (ModelRunner.initialize,
// alloc_memory_pool, init_attention_backends, init_cuda_graphs); the model
// supplies only its part of each phase.
class ExecutableModel {
public:
  virtual ~ExecutableModel() = default;
  [[nodiscard]] virtual std::string_view architecture() const noexcept = 0;
  // Called by ModelRunner.initialize.
  virtual void load_weights() = 0;
  [[nodiscard]] virtual RotaryCacheReservation rotary_cache_reservation() const { return {}; }
  // ModelRunner.alloc_memory_pool: size the pools from free memory and
  // allocate them (ModelRunner::init_memory_pool), or the model's own cache.
  virtual void alloc_memory_pool() {}
  // ModelRunner.init_attention_backends: the backend over the allocated
  // pools; null for a model without one.
  [[nodiscard]] virtual std::unique_ptr<AttentionBackend> make_attention_backend() {
    return nullptr;
  }
  // capture_cuda_graphs: what to capture. The runner builds the runners.
  [[nodiscard]] virtual CudaGraphInit cuda_graph_init() { return {}; }
  // After every graph is captured (startup scratch state restored).
  virtual void after_cuda_graphs() {}
  [[nodiscard]] virtual ModelRunnerOutput forward(
      ForwardBatch &batch, std::int64_t split_forward_count = 1) = 0;
  // Optional staging for model-owned static inputs. Graph adapters that stage
  // their own inputs during execute_unplanned need no additional preparation.
  virtual void prepare_decode_graph(ForwardBatch&, std::int64_t) {}
  // Model-specific position/input preparation before shared target capture or
  // replay. Stable buffers and graph ownership remain in ModelRunner.
  virtual void prepare_speculative_graph_inputs(ForwardBatch&) {}
  // Executed before graph dispatch. Model code supplies its resident encoder
  // and normal text embedding/reduction to the shared merge/cache helper.
  virtual void prepare_multimodal_inputs(ForwardBatch& batch) {
    if (!batch.mm_inputs.empty())
      throw std::invalid_argument("this executable model does not support image inputs");
  }
  virtual void clear_multimodal_cache() {}
  // Rows of the logits an empty (idle) forward returns.
  [[nodiscard]] virtual std::int64_t vocab_size() const noexcept = 0;

  // Loaded external draft geometry, consumed by the target's existing
  // KVCacheConfigurator before pool allocation.
  virtual ModelMemoryLayout draft_memory_layout() const {
    throw std::invalid_argument("draft model does not expose its memory layout");
  }
  virtual void set_speculative_draft_layout(const ModelMemoryLayout&) {
    throw std::invalid_argument("target model does not support external draft pool sizing");
  }
  virtual void configure_draft_capacity(std::int64_t, std::int64_t) {
    throw std::invalid_argument("draft model does not support target-resolved pool capacity");
  }

  // Target model hook, installed by the speculative worker before graphs.
  virtual void set_dflash_layers_to_capture(std::span<const std::int64_t>) {
    throw std::invalid_argument("target model does not support DFlash auxiliary hidden capture");
  }
  virtual DFlashModelHooks& dflash_model_hooks() {
    throw std::invalid_argument("draft model does not expose DFlash context hooks");
  }
  // Borrowed model-owned modules, valid until model destruction. Callers
  // retain the module's TP collective policy.
  virtual const VocabParallelEmbedding& get_input_embeddings() const {
    throw std::invalid_argument("target model does not expose input embeddings");
  }
  virtual const ParallelLMHead& lm_head() const {
    throw std::invalid_argument("target model does not expose lm_head");
  }

  // Request-state hooks the ModelRunner calls for the slots it manages. A
  // model may keep per-slot state of its own (a draft's KV map, n-gram
  // history) that follows these events.
  // A sequence is about to start on state_slot.
  virtual void begin_sequence(std::int64_t /*state_slot*/) {}
  // state_slot's sequence now runs on recurrent_slot with prefix_length
  // tokens computed (after a start, an end, or a placement).
  virtual void prepare_sequence(std::int64_t /*state_slot*/,
                                std::int64_t /*prefix_length*/,
                                std::int64_t /*recurrent_slot*/) {}
  // state_slot's KV positions and recurrent slot belong to the request
  // allocator, prefix_length tokens of it cached.
  virtual void begin_external_sequence(std::int64_t /*state_slot*/,
                                       std::int64_t /*prefix_length*/) {}
  virtual void assign_kv_locations(std::int64_t /*state_slot*/,
                                   std::int64_t /*start*/,
                                   std::span<const std::int32_t> /*locations*/) {}
  // state_slot's sequence is about to end.
  virtual void end_sequence(std::int64_t /*state_slot*/) {}
  // A collected speculative step committed `consumed` verify inputs of
  // state_slot (now `length` tokens long) on the device. Host mirrors of
  // device-advanced state follow here.
  virtual void speculative_tokens_committed(std::int64_t /*state_slot*/,
                                            std::int64_t /*length*/,
                                            std::span<const std::int64_t> /*consumed*/) {}
  // The contents of recurrent slot `slot` were replaced (copied or cleared).
  virtual void recurrent_slot_changed(std::int64_t /*slot*/) {}
  // A model that keeps its own recurrent-state pool (kv_page_size 0): copy and
  // clear recurrent state by recurrent slot.
  virtual void copy_recurrent_slot(std::int64_t /*source*/, std::int64_t /*target*/) {
    throw std::logic_error("this model keeps no recurrent-state pool of its own");
  }
  virtual void clear_recurrent_slot(std::int64_t /*slot*/) {
    throw std::logic_error("this model keeps no recurrent-state pool of its own");
  }
  // Every slot was released.
  virtual void reset_state() {}
  // Releases CUDA graphs before the collectives shut down.
  virtual void release_cuda_graphs() {}
};

} // namespace qvac_grid
