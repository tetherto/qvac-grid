#include "qvac_grid/models/qwen3_5/qwen3_5_eagle_draft_worker.h"
#include "qvac_grid/model_executor/speculative_cuda_graph_runner.h"
#include "qvac_grid/observability/cuda_memory_usage.h"
#include "qvac_grid/model_executor/model_runner.h"
#include "qvac_grid/model_executor/forward_context.h"
#include "qvac_grid/model_executor/graph_shared_output.h"
#include "qvac_grid/kernels/tvm_ffi_call.h"
#include "qvac_grid/layers/attention/kv_indices.h"
#include "qvac_grid/mem_cache/kv_cache_dtype.h"
#include "qvac_grid/models/qwen3_5/qwen3_5_model_adapter.h"
#include "qvac_grid/utils/host_tensor.h"
#include "qvac_grid/speculative/speculative_aot_ops.h"
#include "qvac_grid/speculative/spec_utils.h"
#include "qvac_grid/mem_cache/mamba_state_pool.h"
#include "qvac_grid/entrypoints/http_json.h"
#include "qvac_grid/model_loader/kernel_manifest.h"
#include "qvac_grid/distributed/nccl_group.h"
#include "qvac_grid/layers/attention/attention_registry.h"
#include "qvac_grid/layers/attention/flashattention_backend.h"
#include <c10/cuda/CUDAGuard.h>
#include <algorithm>
#include <iostream>
#include <stdexcept>

namespace qvac_grid {
namespace {
at::Tensor to_i32(const std::vector<std::int32_t>& values, at::Device device) {
  return host_tensor(values, at::kInt, device);
}
at::Tensor to_i64(const std::vector<std::int64_t>& values, at::Device device) {
  return host_tensor(values, at::kLong, device);
}
}
// Typed model metadata stays behind Qwen's adapter; both phase runners call
// ExecutableModel::forward.
namespace {
struct DraftForwardInput final : AttentionSpecInput {
  FullAttentionBatch attention;
  at::Tensor selected, logit_rows;
};
}
class Qwen3_5EagleDraftWorker::DraftModel final : public ExecutableModel,
                                               public PrefillCudaGraphModel {
 public:
  DraftModel(ModelRunner& runner, Qwen3_5ExecutableModel& target)
      : inputs(static_cast<std::size_t>(runner.state_slots())), runner_(runner), target_(target) {}
  std::vector<DraftInput> inputs;
  void end_sequence(std::int64_t slot) override { inputs.at(static_cast<std::size_t>(slot)) = DraftInput{}; }
  void reset_state() override { for (auto& input : inputs) input = DraftInput{}; }
  std::string_view architecture() const noexcept override { return "Qwen3_5ForCausalLMMTP"; }
  std::int64_t vocab_size() const noexcept override { return target_.model_->config().vocab_size; }
  void load_weights() override {
    if (mtp_) throw std::logic_error("Qwen3.5 draft weights already loaded");
    mtp_ = std::make_unique<Qwen3_5Mtp>(target_.context_.model_directory,
        *target_.model_, target_.kernels_, target_.tuning_, target_.device_, runner_.group());
  }
  CudaGraphInit cuda_graph_init() override {
    CudaGraphInit init;
    if (!target_.options_.prefill_graph_buckets.empty()) {
      CudaGraphInit::Prefill prefill;
      prefill.token_buckets = target_.options_.prefill_graph_buckets;
      prefill.max_capture_tokens = std::min(
          target_.options_.context_length, target_.options_.max_total_tokens);
      prefill.breakable = true;
      prefill.supports_input_embeds = true;
      prefill.capture_barrier = [this] { if (runner_.group()) runner_.group()->barrier(); };
      prefill.model = this;
      init.prefill = std::move(prefill);
    }
    return init;
  }
  void capture_prefill_shape(std::int64_t padded, std::int64_t live) override {
    const auto i64 = at::TensorOptions().device(target_.device_).dtype(at::kLong);
    FullAttentionBatch attention;
    attention.num_tokens = live;
    attention.positions = at::arange(live, i64).expand({3, live});
    attention.out_cache_loc = at::arange(1, live + 1, i64);
    const auto qo = at::tensor({0, static_cast<std::int32_t>(live)}, at::kInt);
    attention.qo_indptr = qo.to(target_.device_);
    attention.kv_indptr = attention.qo_indptr;
    attention.kv_indices = attention.out_cache_loc.to(at::kInt);
    attention.kv_last_page_len = at::ones({1}, i64.dtype(at::kInt));
    std::shared_ptr<PagedAttentionPlan> plan =
        runner_.draft_extend_attention_backend().create_plan(false);
    plan->bind(attention);
    // The draft FA3 backend shares the target's request-to-token mapping.
    // Startup owns row zero and restores it before requests are admitted.
    target_.kv_pools_.front()->page_table().select(0, 0).narrow(0, 0, live)
        .copy_(attention.out_cache_loc);
    init_speculative_attention_metadata(plan, qo, qo, at::ones({1}, at::kInt),
        live, ForwardMode::EXTEND, at::zeros({1}, at::kLong));
    (void)prefill(at::zeros({live}, i64),
        at::zeros({live, target_.model_->config().hidden_size}, i64.dtype(at::kBFloat16)),
        attention, padded);
  }
  void finish_prefill_capture() override {
    prefill_attention_ = {};
    target_.kv_pools_.front()->page_table().select(0, 0).zero_();
  }
  void release_cuda_graphs() override { prefill_attention_ = {}; }
  ModelRunnerOutput forward(ForwardBatch& batch, std::int64_t) override {
    const auto input = std::dynamic_pointer_cast<DraftForwardInput>(batch.spec_info);
    if (!mtp_ || !input || !batch.hidden_states.defined() || runner_.kv_pools().empty() ||
        (batch.forward_mode != ForwardMode::EXTEND && batch.forward_mode != ForwardMode::DECODE &&
         batch.forward_mode != ForwardMode::DRAFT_EXTEND_V2))
      throw std::invalid_argument("Qwen3.5 draft requires loaded weights, pools and prepared draft inputs");
    auto hidden = batch.prefill_cuda_graph_num_tokens > 0
        ? prefill(batch.input_ids, batch.hidden_states, input->attention,
                  batch.prefill_cuda_graph_num_tokens, batch.input_embeds)
        : mtp_->forward_hidden(batch.input_ids, batch.hidden_states,
                               input->attention, *runner_.kv_pools().front(), batch.input_embeds);
    if (input->selected.defined()) hidden = hidden.index_select(0, input->selected);
    ModelRunnerOutput output;
    output.logits_output.hidden_states = hidden;
    output.logits_output.next_token_logits = mtp_->compute_logits(hidden,
        input->logit_rows.defined() ? input->logit_rows :
            at::arange(hidden.size(0), batch.input_ids.options()),
        batch.next_token_logits_buffer);
    output.state_updated = true;
    return output;
  }
 private:
  at::Tensor prefill(const at::Tensor& ids, const at::Tensor& hidden,
                     const FullAttentionBatch& attention, std::int64_t padded,
                     const at::Tensor& input_embeds = {}) {
    // Only metadata and model forwarding belong here. Capture, startup-only
    // shape admission, storage lifetime and replay use the shared runner.
    prefill_attention_ = attention;
    auto padded_ids = at::zeros({padded}, ids.options());
    padded_ids.narrow(0, 0, ids.numel()).copy_(ids);
    auto padded_hidden = at::zeros({padded, hidden.size(1)}, hidden.options());
    padded_hidden.narrow(0, 0, hidden.size(0)).copy_(hidden);
    const auto embeds = input_embeds.defined() ? input_embeds : target_.model_->embed_input_ids(ids);
    auto padded_embeds = at::zeros({padded, embeds.size(1)}, embeds.options());
    padded_embeds.narrow(0, 0, embeds.size(0)).copy_(embeds);
    auto positions = at::zeros({3, padded}, attention.positions.options());
    positions.narrow(1, 0, attention.num_tokens).copy_(
        attention.positions.narrow(1, 0, attention.num_tokens));
    ForwardContextScope scope(ForwardContext{*attention.backend});
    return runner_.prefill_graph_runner()->run_breakable(
        {padded_ids, padded_hidden, positions, padded_embeds}, [this](const auto& stable) {
          prefill_attention_.positions = stable[2];
          return BreakableCudaGraph::Tensors{mtp_->forward_hidden(stable[0], stable[1],
              prefill_attention_, *runner_.kv_pools().front(), stable[3])};
        }, [this](const auto& capture) {
          auto collectives = target_.model_->collective_graph_capture();
          capture();
          collectives.finish();
        })[0];
  }
  ModelRunner& runner_;
  Qwen3_5ExecutableModel& target_;
  std::unique_ptr<Qwen3_5Mtp> mtp_;
  FullAttentionBatch prefill_attention_;
};

void Qwen3_5EagleDraftWorker::load_weights() {
  ModelRunnerConfig config;
  config.devices = {target_.device_.index()};
  config.state_slots = target_.runner_.state_slots();
  config.max_sequence_length = target_.options_.context_length;
  config.init_collectives = false;
  config.group = target_.runner_.group();
  ModelFactory factory{[&](ModelRunner& runner) { return std::make_unique<DraftModel>(runner, target_); }};
  set_draft_worker(std::make_unique<DraftTpModelWorker>(std::make_unique<ModelRunner>(config, factory)));
  draft_runner().initialize();
}
at::ScalarType Qwen3_5EagleDraftWorker::kv_cache_dtype() const {
  // The mtp.* weights are unquantized (no quantization config): auto KV is
  // BF16, and an explicit fp8_e4m3 is FP8 with K/V scales 1.0.
  return qwen3_5_kv_cache_dtype(target_.context_.backend.kv_cache_dtype, nullptr);
}
const std::vector<std::shared_ptr<PagedAttentionKvPool>>&
Qwen3_5EagleDraftWorker::kv_pools() const {
  return draft_runner().kv_pools();
}

void Qwen3_5EagleDraftWorker::init_memory_pool() {
  auto& runner = draft_runner();
  runner.configure_request_capacity(target_.runner_.state_slots());
  ModelMemoryLayout layout;
  layout.kv_page_size = 1;
  layout.kv_head_dim = target_.local_config().head_dim;
  layout.kv_dtype = kv_cache_dtype();
  runner.bind_request_pool(target_.runner_.request_pool());
  runner.init_memory_pool(layout, target_.options_.max_total_tokens, 0);
  (void)runner.kv_pools().front()->register_mha_layer(target_.local_config().num_key_value_heads);
  runner.alloc_memory_pool();
  if (target_.options_.speculative_eagle_topk > 1) {
    target_.kv_pools_.front()->init_kv_copy_and_warmup(target_.kernels_);
  }
}
void Qwen3_5EagleDraftWorker::init_attention_backends() {
  const auto& config = target_.local_config();
  KernelSelection selection;
  selection.architecture = target_.model_->config().architecture;
  selection.sm_target = target_.package_->manifest().target();
  selection.tensor_parallel_size = target_.context_.parallel.tp_size;
  const auto& registry = attention_backend_registry();
  AttentionBackendContext backend_context;
  backend_context.bind(PagedAttentionBackendParameters{target_.kernels_,
      {config.full_attention_module(kv_cache_dtype() == at::kFloat8_e4m3fn), target_.device_, config.num_attention_heads,
       config.num_key_value_heads, config.head_dim, 1}});
  const auto& options = target_.options_;
  const auto resolved = resolve_attention_backend_strs(
      {options.attention_backend, options.prefill_attention_backend, options.decode_attention_backend});
  if (resolved.prefill == "fa3" || resolved.decode == "fa3")
    backend_context.bind(FlashAttentionBackendParameters{*target_.package_, target_.kernels_, selection,
        *draft_runner().kv_pools().front(), {{0, 0}}, config.num_attention_heads,
        config.num_key_value_heads, target_.context_.backend.enable_deterministic_inference,
        false, target_.kv_pools_.front()->state_to_token()});
  // Adaptive states share the draft decode backends of the longest chain.
  const std::int64_t max_steps =
      options.speculative_adaptive ? target_.max_draft_tokens() - 1 : options.speculative_num_steps;
  const DraftBackendFactory factory(registry,
      {options.attention_backend, options.prefill_attention_backend, options.decode_attention_backend},
      max_steps, "prefill", backend_context);
  draft_runner().set_draft_attention_backends(factory.create_decode_backends(),
                                              factory.create_draft_extend_backend());
  draft_runner().init_attention_backends();
  verify_attention_ = target_.prefill_backend_->create_plan(false);
  if (max_steps > 1)
    draft_decode_attention_ = draft_runner().draft_attention_backend(0, max_steps).create_plan(false);
  draft_extend_attention_ = draft_runner().draft_extend_attention_backend().create_plan(false);
  // decide_needs_cpu_seq_lens: the committed lengths stay on device unless a
  // target or draft backend reads the host mirror (draft trees always do).
  const auto sync_free = [](const AttentionBackend* backend) {
    return backend && !backend->needs_cpu_seq_lens;
  };
  device_spec_metadata_ = options.speculative_eagle_topk <= 1 &&
      sync_free(target_.attention_backend_) && sync_free(target_.prefill_backend_) &&
      sync_free(&draft_runner().draft_extend_attention_backend());
  for (std::int64_t step = 0; step + 1 < max_steps; ++step)
    device_spec_metadata_ = device_spec_metadata_ &&
        sync_free(&draft_runner().draft_attention_backend(step, max_steps));
}
SpeculativeDraftOutput Qwen3_5EagleDraftWorker::forward_draft(const at::Tensor& ids,
    const at::Tensor& hidden, const FullAttentionBatch& attention, const at::Tensor& selected,
    const at::Tensor& logit_rows, const at::Tensor& input_embeds,
    const at::Tensor& logits_buffer) {
  auto input = std::make_shared<DraftForwardInput>();
  input->attention = attention;
  input->selected = selected;
  input->logit_rows = logit_rows;
  ForwardBatch batch;
  batch.forward_mode = attention.decode ? ForwardMode::DECODE : attention.extend_mode;
  batch.input_ids = ids;
  batch.input_embeds = input_embeds;
  batch.hidden_states = hidden;
  batch.positions = attention.positions;
  batch.next_token_logits_buffer = logits_buffer;
  batch.spec_info = std::move(input);
  batch.forward_metadata_ready = true;
  auto output = draft_runner().forward_prepared(batch);
  return {output.logits_output.next_token_logits, output.logits_output.hidden_states};
}
SpeculativeDraftOutput Qwen3_5EagleDraftWorker::forward_target(Qwen3_5Batch& verify,
                                                               const at::Tensor& logits_buffer) {
  auto input = std::make_shared<Qwen3_5VerifyInput>();
  input->batch = verify;
  ForwardBatch batch;
  batch.forward_mode = ForwardMode::TARGET_VERIFY;
  batch.next_token_logits_buffer = logits_buffer;
  batch.spec_info = std::move(input);
  batch.forward_metadata_ready = true;
  auto output = target_.runner_.forward_prepared(batch);
  return {output.logits_output.next_token_logits, output.logits_output.hidden_states};
}

// One speculative attention batch built on the host: M-RoPE positions and
// KV write slots per query token and small index-gather descriptors.
struct Qwen3_5EagleDraftWorker::SpecHostAttention {
  std::vector<std::int64_t> positions, cache_loc;
  std::vector<std::int32_t> qo_indptr{0}, kv_indptr{0};
  std::vector<std::int64_t> req_pool_indices;
  std::vector<std::int32_t> kv_start_idx, kv_lens, kv_offsets;
  void append(std::int64_t request, std::int32_t start, std::int32_t count,
              std::int32_t offset) {
    req_pool_indices.push_back(request);
    kv_start_idx.push_back(start);
    kv_lens.push_back(count);
    kv_offsets.push_back(offset);
  }
  std::int64_t tokens = 0;
};

// Static inputs of the speculative graphs, sized for the largest bucket.
// Each is its own allocation, so every pointer is 16-byte aligned (Triton
// specializes on it).
struct Qwen3_5EagleDraftWorker::SpecGraphInputs {
  at::Tensor draft_tokens;  // int64 [bs, steps]: seed, then each step's argmax
  at::Tensor seed_hidden;   // bf16 [bs, H]
  std::vector<at::Tensor> draft_positions, draft_loc, draft_kv_indptr, draft_kv_indices;
  at::Tensor qo_one, qo_draft;  // int32 arange(bs + 1) * 1 and * draft tokens
  at::Tensor last_page;         // int32 ones [bs]
  at::Tensor rows, tokens;      // int64 arange(bs), arange(bs * draft tokens)
  at::Tensor verify_ids, verify_loc, verify_kv_indptr, verify_kv_indices;
  at::Tensor verify_slots, verify_query_start;  // int32 [bs], [bs + 1]
  // --enable-linear-replayssm-spec: each row's ring row (its request row,
  // padding -1; replayssm_ring_indices_list). Undefined without the ring.
  at::Tensor verify_ring;  // int32 [bs]
  at::Tensor extend_ids, extend_loc, extend_kv_indptr, extend_kv_indices, extend_select;
  // Draft trees: the seeds (topk_p, topk_index [bs, topk]); the verify
  // custom mask (packed bytes, byte indptr: the wrapper's custom_mask_buf
  // and mask_indptr_buf); the GDN tree links (int32 [bs, D] graph buffers).
  at::Tensor tree_topk_p, tree_topk_index;
  at::Tensor verify_mask, verify_mask_indptr;
  at::Tensor tree_next, tree_sibling, tree_parent;
};

// One bucket's graphs, their FlashInfer wrappers (planned in CUDA graph mode
// before each replay) and outputs.
struct Qwen3_5EagleDraftWorker::SpecGraphs {
  std::vector<std::shared_ptr<PagedAttentionPlan>> draft_attention;
  std::shared_ptr<PagedAttentionPlan> verify_attention, extend_attention;
  at::Tensor verify_hidden, verify_logits, next_hidden, next_logits;
  EagleDraftResults tree_draft;  // draft graph outputs (topk > 1)
};

struct Qwen3_5EagleDraftWorker::Step {
  std::vector<std::int64_t> state_slots, track_slots;
  std::vector<std::int64_t> seq_lens;
  std::int64_t bs = 0, pb = 0, D = 0;
  bool tree = false;
  SpecGraphs* graphs = nullptr;
  at::Tensor slots, verify_hidden, verify_loc, verify_logits;
  at::Tensor ring;  // ReplaySSM ring rows (request rows, padding -1)
  at::Tensor padded_candidates, tree_positions, tree_mask;
  at::Tensor retrieve_index, retrieve_next_token, retrieve_next_sibling;
  std::function<SpecHostAttention(std::int64_t,std::int64_t,std::int64_t,std::int64_t)> host_attention;
  std::function<FullAttentionBatch(std::int64_t,std::int64_t,
      const std::shared_ptr<PagedAttentionPlan>&,bool,std::int64_t,std::int64_t)> attention_batch;
  // One phase into graph static inputs: rows (first, tokens, pad_kv,
  // pad_position), then positions, cache locations, KV indptr/indices, plan.
  std::function<void(std::int64_t,std::int64_t,std::int64_t,std::int64_t,const at::Tensor&,
      const at::Tensor&,const at::Tensor&,const at::Tensor&,
      const std::shared_ptr<PagedAttentionPlan>&,ForwardMode)> stage;
};
Qwen3_5EagleDraftWorker::DraftInput& Qwen3_5EagleDraftWorker::draft_input(std::int64_t state_slot) {
  auto& inputs = static_cast<DraftModel&>(draft_runner().model()).inputs;
  if (state_slot < 0 || state_slot >= static_cast<std::int64_t>(inputs.size()))
    throw std::out_of_range("Qwen3.5 draft input slot is out of range");
  return inputs[static_cast<std::size_t>(state_slot)];
}

SpeculativeDraftOutput Qwen3_5EagleDraftWorker::forward_prefill(const at::Tensor& input_ids) {
  const auto& extend = target_.last_extend_;
  if (!extend.hidden.defined())
    throw std::logic_error("the draft prefill needs the last EXTEND forward's hidden states");
  if (input_ids.numel() != extend.tokens)
    throw std::invalid_argument("draft prefill input ids do not cover the EXTEND tokens");
  const auto i64 = at::TensorOptions().device(target_.device_).dtype(at::kLong);
  const auto rows = static_cast<std::int64_t>(extend.state_slots.size());
  std::vector<std::int64_t> last_rows;
  for (std::int64_t row = 0; row < rows; ++row)
    last_rows.push_back(extend.qo_indptr[static_cast<std::size_t>(row + 1)] - 1);
  const std::int64_t offset = extend.tokens;
  FullAttentionBatch attention;
  attention.num_tokens = offset;
  attention.positions = target_.positions_;
  attention.out_cache_loc = extend.out_cache_loc;
  attention.qo_indptr = to_i32(extend.qo_indptr, target_.device_);
  attention.kv_indptr = to_i32(extend.kv_indptr, target_.device_);
  attention.kv_indices = extend.kv_indices.to(at::kInt);
  attention.kv_last_page_len = at::ones({rows}, i64.dtype(at::kInt));
  draft_extend_attention_->bind(attention);
  init_speculative_attention_metadata(draft_extend_attention_, at::tensor(extend.qo_indptr, at::kInt),
      at::tensor(extend.kv_indptr, at::kInt), at::ones({rows}, at::kInt), offset, ForwardMode::EXTEND, at::tensor(extend.state_slots, at::kLong));
  // CaptureHiddenMode.LAST: the last position of each row seeds the draft:
  // fast_topk(renorm_draft_probs(logits), 1), i.e. torch.max over the
  // softmax (probabilities that round equal break ties unlike the logits).
  const at::Tensor last = to_i64(last_rows, target_.device_);
  at::Tensor input_embeds;
  if (extend.input_embeds.defined()) {
    std::vector<std::int64_t> lengths;
    for (std::int64_t row=0; row<rows; ++row)
      lengths.push_back(extend.qo_indptr[row+1]-extend.qo_indptr[row]);
    input_embeds = eagle_rotate_embeddings(extend.input_embeds, lengths,
        target_.model_->embed_input_ids(input_ids.index_select(0,last)));
  }
  at::Tensor seed_hidden;
  const at::Tensor seed_logits = device_timer_ctx(target_.runner_.device_timer(), "extend", [&] {
    const auto output = forward_draft(input_ids, extend.hidden, attention, last, {}, input_embeds);
    seed_hidden = output.hidden_states;
    return output.logits;
  });
  const at::Tensor probs = at::softmax(seed_logits, -1);
  if (target_.options_.speculative_eagle_topk > 1) {
    // fast_topk with topk > 1: torch.topk (sorted, descending).
    const auto [topk_p, topk_index] = at::topk(probs, target_.options_.speculative_eagle_topk, -1);
    for (std::int64_t row = 0; row < rows; ++row) {
      DraftInput& input = draft_input(extend.state_slots[static_cast<std::size_t>(row)]);
      input.topk_p = topk_p[row];
      input.topk_index = topk_index[row];
      input.token = at::zeros({1}, i64);
      input.hidden = seed_hidden[row].clone();
    }
    return {seed_logits, seed_hidden};
  }
  const at::Tensor seed = std::get<1>(probs.max(-1));
  for (std::int64_t row = 0; row < rows; ++row) {
    DraftInput& input = draft_input(extend.state_slots[static_cast<std::size_t>(row)]);
    input.token = seed.narrow(0, row, 1).clone();
    input.hidden = seed_hidden[row].clone();
  }
  return {seed_logits, seed_hidden};
}

bool Qwen3_5EagleDraftWorker::eagle_needs_host_bases() const {
  return !device_spec_metadata_ || target_.options_.speculative_eagle_topk > 1;
}

at::Tensor Qwen3_5EagleDraftWorker::eagle_draft(const at::Tensor&, const at::Tensor& bases,
    const at::Tensor&, const at::Tensor&, const SpeculativeStepState&, std::size_t,
    std::span<const std::int64_t> host_bases) {
  step_ = std::make_unique<Step>();
  step_->state_slots = active_slots_;
  const auto& spec_rows = step_->state_slots;
  const std::int64_t topk = target_.options_.speculative_eagle_topk;
  const bool tree = topk > 1;
  // Sync-free backends (needs_cpu_seq_lens false) build every phase's rows
  // from the device committed lengths: no readback, so this step is enqueued
  // while the previous one still runs. Host-planned rows use the worker's
  // committed host lengths, known once the previous step's acceptance is
  // read back, so their metadata overlaps that step's commit and extend.
  const bool device = device_spec_metadata_ && !tree;
  if (!device && host_bases.size() != spec_rows.size())
    throw std::logic_error("host-planned EAGLE draft requires each row's committed length");
  const auto i64 = at::TensorOptions().device(target_.device_).dtype(at::kLong);
  const auto i32 = i64.dtype(at::kInt);
  const std::int64_t D = draft_tokens_;
  const std::int64_t steps = steps_;
  const auto bs = static_cast<std::int64_t>(spec_rows.size());
  for (const auto& row : spec_rows) {
    const DraftInput& input = draft_input(row);
    if (!input.token.defined() || !input.hidden.defined())
      throw std::logic_error("EAGLE decode row without a draft seed");
  }
  // Each row's KV slots (get_alloc_len_per_decode: max(topk * num_steps,
  // num_draft_tokens) slots per request after its committed length, the
  // draft branches' and the verify tree's, page size 1), and its working
  // recurrent slot.
  std::vector<std::span<const std::int32_t>> row_kv;
  std::vector<std::int32_t> state_slots;
  std::vector<std::int64_t> seq_lens;
  const std::int64_t reserved = std::max(topk * steps, D);
  for (std::size_t i = 0; i < spec_rows.size(); ++i) {
    const auto row = spec_rows[i];
    // Device rows rely on eagle_reserve's host bound for the same slots.
    if (!device) {
      const auto seq_len = host_bases[i];
      row_kv.push_back(target_.runner_.request_token_locations(row));
      if (static_cast<std::int64_t>(row_kv.back().size()) < seq_len + reserved)
        throw std::logic_error("EAGLE step row's KV locations were not placed");
      seq_lens.push_back(seq_len);
    }
    state_slots.push_back(static_cast<std::int32_t>(target_.runner_.recurrent_state_slot(row)));
  }
  // CUDA graph bucket: verify, draft decode and draft extend all run on the
  // smallest captured batch size >= bs, lm_head included. Padded rows
  // (cuda_graph_buffer_registry, the draft runners' execute) have position 0,
  // KV write slot 0, recurrent slot -1 and seq_len 1; beyond the largest
  // bucket the step runs unpadded.
  std::int64_t pb = bs;
  {
    const auto& buckets = target_.options_.decode_graph_buckets;
    const auto bucket = std::lower_bound(buckets.begin(), buckets.end(), bs);
    if (bucket != buckets.end()) pb = *bucket;
  }
  for (std::int64_t pad = bs; pad < pb; ++pad) state_slots.push_back(-1);
  const at::Tensor slots = to_i32(state_slots, target_.device_);
  // A request-scoped ReplaySSM ring is indexed by the rows' request rows.
  at::Tensor ring;
  if (target_.state_pools_.front()->replayssm_spec_reserved()) {
    std::vector<std::int32_t> rows(static_cast<std::size_t>(pb), -1);
    for (std::size_t i = 0; i < spec_rows.size(); ++i)
      rows[i] = static_cast<std::int32_t>(spec_rows[i]);
    ring = to_i32(rows, target_.device_);
  }
  // Device rows: request rows (padding reads row 0), committed lengths
  // (padding 0) and M-RoPE deltas, all host-known except the lengths.
  at::Tensor device_requests, device_bases, device_offsets;
  if (device) {
    std::vector<std::int64_t> requests(spec_rows.begin(), spec_rows.end()), offsets;
    bool shifted = false;
    for (const auto slot : spec_rows) {
      const auto delta = target_.mrope_deltas_.contains(slot) ? target_.mrope_deltas_.at(slot) : 0;
      offsets.push_back(delta);
      shifted = shifted || delta != 0;
    }
    requests.resize(static_cast<std::size_t>(pb), 0);
    offsets.resize(static_cast<std::size_t>(pb), 0);
    device_requests = to_i64(requests, target_.device_);
    device_bases = at::constant_pad_nd(bases.to(at::kLong), {0, pb - bs});
    if (shifted) device_offsets = to_i64(offsets, target_.device_);
  }

  // Attention over each row's KV up to position seq_len + first + tokens,
  // `tokens` query tokens per row starting at seq_len + first. Padded rows
  // attend to pad_kv entries of slot 0 at position pad_position.
  const auto host_attention = [this, bs, pb, row_kv, seq_lens, spec_rows = step_->state_slots](std::int64_t first, std::int64_t tokens, std::int64_t pad_kv,
                                   std::int64_t pad_position) {
    SpecHostAttention host;
    for (std::int64_t row = 0; row < bs; ++row) {
      const auto& kv = row_kv[static_cast<std::size_t>(row)];
      const std::int64_t seq = seq_lens[static_cast<std::size_t>(row)];
      for (std::int64_t t = 0; t < tokens; ++t) {
        const auto slot=spec_rows[row];
        const auto delta=target_.mrope_deltas_.contains(slot) ? target_.mrope_deltas_.at(slot) : 0;
        host.positions.push_back(seq + first + t + delta);
        host.cache_loc.push_back(kv[static_cast<std::size_t>(seq + first + t)]);
      }
      host.tokens += tokens;
      host.qo_indptr.push_back(static_cast<std::int32_t>(host.tokens));
      host.append(spec_rows[row], 0, seq + first + tokens, host.kv_indptr.back());
      host.kv_indptr.push_back(host.kv_indptr.back() + seq + first + tokens);
    }
    for (std::int64_t row = bs; row < pb; ++row) {
      host.positions.insert(host.positions.end(), static_cast<std::size_t>(tokens), pad_position);
      host.cache_loc.insert(host.cache_loc.end(), static_cast<std::size_t>(tokens), 0);
      host.tokens += tokens;
      host.qo_indptr.push_back(static_cast<std::int32_t>(host.tokens));
      host.append(0, 0, pad_kv, host.kv_indptr.back());
      host.kv_indptr.push_back(host.kv_indptr.back() + pad_kv);
    }
    return host;
  };
  // Eager (no captured bucket): fresh tensors, planned from the host indptrs.
  const auto attention_batch = [this, host_attention, pb, i64](std::int64_t first, std::int64_t tokens,
                                   const std::shared_ptr<PagedAttentionPlan>& wrapper, bool decode,
                                   std::int64_t pad_kv, std::int64_t pad_position) {
    const SpecHostAttention host = host_attention(first, tokens, pad_kv, pad_position);
    const std::int64_t index = host.tokens;
    target_.positions_.narrow(1, 0, index).copy_(to_i64(host.positions, target_.device_).expand({3, index}));
    const at::Tensor qo_host = at::tensor(host.qo_indptr, at::kInt);
    const at::Tensor kv_ptr_host = at::tensor(host.kv_indptr, at::kInt);
    const at::Tensor last_page_host = at::ones({pb}, at::kInt);
    FullAttentionBatch attention;
    attention.decode = decode;
    attention.num_tokens = index;
    attention.positions = target_.positions_;
    attention.out_cache_loc = to_i64(host.cache_loc, target_.device_);
    attention.qo_indptr = qo_host.to(target_.device_);
    attention.kv_indptr = at::empty({pb + 1}, i64.dtype(at::kInt));
    attention.kv_indices = build_spec_kv_indices(host, {}, attention.kv_indptr);
    attention.kv_last_page_len = last_page_host.to(target_.device_);
    wrapper->bind(attention);
    attention.extend_mode = wrapper == verify_attention_
        ? ForwardMode::TARGET_VERIFY : ForwardMode::DRAFT_EXTEND_V2;
    init_speculative_attention_metadata(wrapper, qo_host, kv_ptr_host, last_page_host, index,
        decode ? ForwardMode::DECODE :
          wrapper == verify_attention_ ? ForwardMode::TARGET_VERIFY : ForwardMode::DRAFT_EXTEND_V2,
        at::tensor(host.req_pool_indices, at::kLong));
    return attention;
  };
  const auto stage = [this, host_attention, device, pb, bs, device_requests, device_bases,
                      device_offsets](std::int64_t first, std::int64_t tokens, std::int64_t pad_kv,
      std::int64_t pad_position, const at::Tensor& positions, const at::Tensor& cache_loc,
      const at::Tensor& kv_indptr, const at::Tensor& kv_indices,
      const std::shared_ptr<PagedAttentionPlan>& wrapper, ForwardMode mode) {
    if (device)
      stage_device_attention(device_requests, device_bases, device_offsets, bs, first, tokens,
                             pad_kv, pad_position, positions, cache_loc, wrapper, mode);
    else
      stage_spec_attention(host_attention(first, tokens, pad_kv, pad_position), positions,
                           cache_loc, kv_indptr, kv_indices, wrapper, pb, mode);
  };
  // Eager device rows: fresh write locations; no FlashInfer KV indices.
  const auto device_attention_batch = [this, pb, bs, device_requests, device_bases, device_offsets](
      std::int64_t first, std::int64_t tokens, const std::shared_ptr<PagedAttentionPlan>& wrapper,
      bool decode, std::int64_t pad_kv, std::int64_t pad_position) {
    const auto rows = eagle_device_attention(target_.kv_pools_.front()->state_to_token(),
        device_requests, device_bases, device_offsets, bs, first, tokens, pad_kv, pad_position);
    const std::int64_t index = pb * tokens;
    target_.positions_.narrow(1, 0, index).copy_(rows.positions.expand({3, index}));
    const at::Tensor qo_host = at::arange(0, (pb + 1) * tokens, tokens, at::TensorOptions().dtype(at::kInt));
    FullAttentionBatch attention;
    attention.decode = decode;
    attention.num_tokens = index;
    attention.positions = target_.positions_;
    attention.out_cache_loc = rows.cache_loc;
    attention.qo_indptr = qo_host.to(target_.device_, /*non_blocking=*/true);
    wrapper->bind(attention);
    attention.extend_mode = wrapper == verify_attention_
        ? ForwardMode::TARGET_VERIFY : ForwardMode::DRAFT_EXTEND_V2;
    init_speculative_device_attention_metadata(wrapper, qo_host, rows.kv_lens, index,
        decode ? ForwardMode::DECODE :
          wrapper == verify_attention_ ? ForwardMode::TARGET_VERIFY : ForwardMode::DRAFT_EXTEND_V2,
        device_requests);
    return attention;
  };
  SpecGraphs* graphs = nullptr;
  if (const auto found = spec_graphs_.find(pb); found != spec_graphs_.end())
    graphs = found->second.get();

  // draft: speculative_num_steps - 1 MTP decode steps from the seed.
  std::vector<at::Tensor> seeds;
  std::vector<at::Tensor> seed_hidden;
  for (const auto& row : spec_rows) {
    const DraftInput& input = draft_input(row);
    seeds.push_back(input.token);
    seed_hidden.push_back(input.hidden);
  }
  std::vector<std::int64_t> bonus;
  bonus.resize(spec_rows.size(), 0);
  bonus.resize(static_cast<std::size_t>(pb), 0);
  // The verify input: candidates [bs * D] (node 0 the newest output), and for
  // a draft tree its positions, attention mask and retrieve links
  // (build_tree_kernel_efficient); a linear chain is the tree whose node i's
  // only child is i + 1.
  at::Tensor padded_candidates, tree_positions, tree_mask;
  at::Tensor retrieve_index = at::arange(bs * D, i64).view({bs, D});
  at::Tensor retrieve_next_token = at::arange(1, D + 1, i64).repeat({bs, 1});
  retrieve_next_token.select(1, D - 1).fill_(-1);
  at::Tensor retrieve_next_sibling = at::full({bs, D}, -1, i64);
  if (tree) {
    // draft_forward with topk > 1 (spec_tree_draft); padded rows draft token
    // 0 from a zero hidden state, positions 0 advancing one per step, KV
    // length step + 1.
    const std::int64_t R = pb * topk;
    // Branch j of row b writes slot seq_len + j * steps + step and attends
    // to the prefix and its own slots so far (assign_draft_cache_locs /
    // generate_draft_decode_kv_indices: by branch row, not tree ancestry).
    const auto tree_step_host = [&](std::int64_t step) {
      SpecHostAttention host;
      for (std::int64_t row = 0; row < bs; ++row) {
        const auto& kv = row_kv[static_cast<std::size_t>(row)];
        const std::int64_t seq = seq_lens[static_cast<std::size_t>(row)];
        for (std::int64_t j = 0; j < topk; ++j) {
          const auto slot=spec_rows[row];
          const auto delta=target_.mrope_deltas_.contains(slot) ? target_.mrope_deltas_.at(slot) : 0;
          host.positions.push_back(seq + step + delta);
          host.cache_loc.push_back(kv[static_cast<std::size_t>(seq + j * steps + step)]);
          host.qo_indptr.push_back(static_cast<std::int32_t>(++host.tokens));
          host.append(spec_rows[row], 0, seq, host.kv_indptr.back());
          host.append(spec_rows[row], seq + j * steps, step + 1,
                      host.kv_indptr.back() + seq);
          host.kv_indptr.push_back(host.kv_indptr.back() + seq + step + 1);
        }
      }
      for (std::int64_t pad = bs * topk; pad < R; ++pad) {
        host.positions.push_back(step);
        host.cache_loc.push_back(0);
        host.qo_indptr.push_back(static_cast<std::int32_t>(++host.tokens));
        host.append(0, 0, step + 1, host.kv_indptr.back());
        host.kv_indptr.push_back(host.kv_indptr.back() + step + 1);
      }
      return host;
    };
    std::vector<at::Tensor> p, index;
    for (const auto& row : spec_rows) {
      const DraftInput& input = draft_input(row);
      p.push_back(input.topk_p);
      index.push_back(input.topk_index);
    }
    EagleDraftResults draft;
    if (graphs) {
      auto& in = *spec_inputs_;
      in.tree_topk_p.narrow(0, 0, pb).zero_();
      in.tree_topk_index.narrow(0, 0, pb).zero_();
      in.tree_topk_p.narrow(0, 0, bs).copy_(at::stack(p));
      in.tree_topk_index.narrow(0, 0, bs).copy_(at::stack(index));
      const at::Tensor seed = in.seed_hidden.narrow(0, 0, pb);
      seed.narrow(0, bs, pb - bs).zero_();
      seed.narrow(0, 0, bs).copy_(at::stack(seed_hidden));
      for (std::int64_t step = 0; step + 1 < steps; ++step) {
        const auto s = static_cast<std::size_t>(step);
        stage_spec_attention(tree_step_host(step), in.draft_positions[s], in.draft_loc[s],
                             in.draft_kv_indptr[s], in.draft_kv_indices[s],
                             graphs->draft_attention[s], R, ForwardMode::DECODE);
      }
      if (!graphs->draft_attention.empty())
        device_timer_ctx(target_.runner_.device_timer(), "eagle_draft",
                         [&] { draft_runner().speculative_graph_runner()->replay(SpeculativeCudaGraphRunner::Phase::Draft, pb); });
      else spec_draft_body(pb, *graphs);
      draft = graphs->tree_draft;
    } else {
      at::Tensor topk_p = at::zeros({pb, topk}, i64.dtype(at::kFloat));
      at::Tensor topk_index = at::zeros({pb, topk}, i64);
      topk_p.narrow(0, 0, bs).copy_(at::stack(p));
      topk_index.narrow(0, 0, bs).copy_(at::stack(index));
      at::Tensor hidden = at::stack(seed_hidden);
      if (pb > bs) hidden = at::cat({hidden, hidden.new_zeros({pb - bs, hidden.size(1)})});
      draft = spec_tree_draft(topk_p, topk_index, hidden, [&](std::int64_t step) {
        const SpecHostAttention host = tree_step_host(step);
        target_.positions_.narrow(1, 0, R).copy_(to_i64(host.positions, target_.device_).expand({3, R}));
        const at::Tensor qo_host = at::tensor(host.qo_indptr, at::kInt);
        const at::Tensor kv_ptr_host = at::tensor(host.kv_indptr, at::kInt);
        const at::Tensor last_page_host = at::ones({R}, at::kInt);
        FullAttentionBatch attention;
        attention.decode = true;
        attention.num_tokens = R;
        attention.positions = target_.positions_;
        attention.out_cache_loc = to_i64(host.cache_loc, target_.device_);
        attention.qo_indptr = qo_host.to(target_.device_);
        attention.kv_indptr = at::empty({R + 1}, i64.dtype(at::kInt));
        attention.kv_indices = build_spec_kv_indices(host, {}, attention.kv_indptr);
        attention.kv_last_page_len = last_page_host.to(target_.device_);
        draft_decode_attention_->bind(attention);
        init_speculative_attention_metadata(draft_decode_attention_, qo_host, kv_ptr_host,
            last_page_host, R, ForwardMode::DECODE, at::tensor(host.req_pool_indices, at::kLong));
        return attention;
      }, target_.runner_.device_timer());
    }
    std::int64_t seq_sum = 0;
    for (const auto seq : seq_lens) seq_sum += seq;
    auto built = build_tree_kernel_efficient(target_.kernels_,
        to_i64(bonus, target_.device_),
        draft.parent_list.narrow(0, 0, bs).contiguous(),
        draft.top_scores_index.narrow(0, 0, bs).contiguous(),
        draft.draft_tokens, to_i64(seq_lens, target_.device_),
        seq_sum, topk, steps, D);
    tree_mask = built.tree_mask;
    tree_positions = built.positions;
    retrieve_index = built.retrieve_index;
    retrieve_next_token = built.retrieve_next_token;
    retrieve_next_sibling = built.retrieve_next_sibling;
    padded_candidates = built.draft_tokens.view({pb, D});
  } else {
  // Padded rows: token 0, zero hidden, positions 0 advancing one per step
  // (draft_topk1_postprocess), KV length step + 1.
  at::Tensor draft_tokens;
  if (graphs) {
    auto& in = *spec_inputs_;
    draft_tokens = in.draft_tokens.narrow(0, 0, pb);
    draft_tokens.zero_();
    // Zero steps (adaptive): the verify carries only the bonus token.
    if (steps > 0) draft_tokens.select(1, 0).narrow(0, 0, bs).copy_(at::cat(seeds));
    const at::Tensor seed = in.seed_hidden.narrow(0, 0, pb);
    seed.narrow(0, bs, pb - bs).zero_();
    seed.narrow(0, 0, bs).copy_(at::stack(seed_hidden));
    for (std::int64_t step = 0; step + 1 < steps; ++step) {
      const auto s = static_cast<std::size_t>(step);
      stage(step, 1, step + 1, step, in.draft_positions[s], in.draft_loc[s],
            in.draft_kv_indptr[s], in.draft_kv_indices[s], graphs->draft_attention[s],
            ForwardMode::DECODE);
    }
    if (!graphs->draft_attention.empty())
      device_timer_ctx(target_.runner_.device_timer(), "eagle_draft",
                       [&] { draft_runner().speculative_graph_runner()->replay(SpeculativeCudaGraphRunner::Phase::Draft, pb); });
  } else {
  draft_tokens = at::zeros({pb, steps}, i64);
  if (steps > 0) draft_tokens.select(1, 0).narrow(0, 0, bs).copy_(at::cat(seeds));
  at::Tensor hidden = at::stack(seed_hidden);
  if (pb > bs) hidden = at::cat({hidden, hidden.new_zeros({pb - bs, hidden.size(1)})});
  for (std::int64_t step = 0; step + 1 < steps; ++step) {
    const FullAttentionBatch attention = device
        ? device_attention_batch(step, 1, draft_decode_attention_, /*decode=*/true, step + 1, step)
        : attention_batch(step, 1, draft_decode_attention_, /*decode=*/true, step + 1, step);
    at::Tensor logits;
    device_timer_ctx(target_.runner_.device_timer(), "decode", [&] {
      const auto output = forward_draft(draft_tokens.select(1, step).contiguous(), hidden, attention);
      hidden = output.hidden_states;
      logits = output.logits;
    });
    draft_tokens.select(1, step + 1).copy_(logits.argmax(-1));
  }
  }
  padded_candidates =
      at::cat({to_i64(bonus, target_.device_).view({pb, 1}), draft_tokens}, 1).contiguous();
  }

  step_->bs = bs; step_->pb = pb; step_->D = D;
  step_->tree = tree; step_->slots = slots; step_->graphs = graphs;
  step_->ring = ring;
  step_->seq_lens = seq_lens;
  step_->host_attention = host_attention; step_->stage = stage;
  if (device) step_->attention_batch = device_attention_batch;
  else step_->attention_batch = attention_batch;
  step_->padded_candidates = padded_candidates;
  step_->tree_positions = tree_positions; step_->tree_mask = tree_mask;
  step_->retrieve_index = retrieve_index;
  step_->retrieve_next_token = retrieve_next_token;
  step_->retrieve_next_sibling = retrieve_next_sibling;
  return padded_candidates.narrow(0, 0, bs).narrow(1, 1, D - 1);
}

std::optional<EagleVerifyInput> Qwen3_5EagleDraftWorker::eagle_verify_input() const {
  if (!step_->tree) return std::nullopt;
  return EagleVerifyInput{{}, step_->retrieve_index, step_->retrieve_next_token,
      step_->retrieve_next_sibling, step_->seq_lens, steps_, step_->tree_positions};
}

EagleForwardOutput Qwen3_5EagleDraftWorker::eagle_verify(const at::Tensor& candidates,
    const at::Tensor&, const at::Tensor&, const at::Tensor&) {
  const auto bs = step_->bs, pb = step_->pb, D = step_->D;
  const auto i64 = at::TensorOptions().device(target_.device_).dtype(at::kLong);
  auto* graphs = step_->graphs;
  const auto& slots = step_->slots;
  const auto& host_attention = step_->host_attention;
  const auto& attention_batch = step_->attention_batch;
  auto padded_candidates = step_->padded_candidates;
  padded_candidates.narrow(0, 0, bs).copy_(candidates.view({bs, D}));
  const bool tree = step_->tree;
  const auto& tree_positions = step_->tree_positions;
  auto rope_tree_positions = tree_positions;
  if (tree && target_.model_->config().is_mrope_enabled) {
    std::vector<std::int64_t> deltas;
    for (const auto slot:step_->state_slots)
      deltas.push_back(target_.mrope_deltas_.contains(slot) ? target_.mrope_deltas_.at(slot) : 0);
    rope_tree_positions = tree_positions + to_i64(deltas,target_.device_).repeat_interleave(D);
  }
  const auto& tree_mask = step_->tree_mask;
  const auto& retrieve_next_token = step_->retrieve_next_token;
  const auto& retrieve_next_sibling = step_->retrieve_next_sibling;
  // Draft trees: tree positions, and the custom mask (padded rows attend to
  // all their 1 + D entries, generate_attn_arg_prefill's True padding)
  // packed for FlashInfer (segment_packbits).
  const auto stage_tree = [&](const SpecHostAttention& host, PagedAttentionPlan& wrapper) {
    target_.positions_.narrow(1, 0, bs * D).copy_(rope_tree_positions.expand({3, bs * D}));
    at::Tensor mask = tree_mask;
    if (pb > bs) mask = at::cat({mask, at::ones({(pb - bs) * D * (1 + D)}, mask.options())});
    const PackedAttentionMask packed = flashinfer_pack_custom_mask(
        target_.kernels_, mask, at::tensor(host.qo_indptr, at::kInt), at::tensor(host.kv_indptr, at::kInt));
    wrapper.set_custom_mask(packed.packed, packed.indptr);
  };
  // GDN tree links of the verify rows (padded rows' are never read: their
  // recurrent slot is -1).
  const auto tree_links = [&](GatedDeltaBatch& gdn) {
    if (!tree) return;
    at::Tensor next = retrieve_next_token, sibling = retrieve_next_sibling;
    if (pb > bs) {
      next = at::cat({next, at::zeros({pb - bs, D}, i64)});
      sibling = at::cat({sibling, at::zeros({pb - bs, D}, i64)});
    }
    gdn.retrieve_next_token = next;
    gdn.retrieve_next_sibling = sibling;
    gdn.retrieve_parent_token = at::empty_like(next);
  };
  at::Tensor verify_hidden, verify_logits, verify_loc;
  device_timer_ctx(target_.runner_.device_timer(), "target_verify", [&] {
  if (graphs) {
    auto& in = *spec_inputs_;
    in.verify_ids.narrow(0, 0, pb * D).copy_(padded_candidates.view({pb * D}));
    // Draft trees also pack their custom mask from the host indptrs.
    const SpecHostAttention verify_host = tree ? host_attention(0, D, 1 + D, 0) : SpecHostAttention{};
    if (tree)
      stage_spec_attention(verify_host, target_.positions_, in.verify_loc, in.verify_kv_indptr,
                           in.verify_kv_indices, graphs->verify_attention, pb, ForwardMode::TARGET_VERIFY);
    else
      step_->stage(0, D, 1 + D, 0, target_.positions_, in.verify_loc, in.verify_kv_indptr,
                   in.verify_kv_indices, graphs->verify_attention, ForwardMode::TARGET_VERIFY);
    in.verify_slots.narrow(0, 0, pb).copy_(slots);
    if (step_->ring.defined()) in.verify_ring.narrow(0, 0, pb).copy_(step_->ring);
    std::vector<std::int32_t> query_start;
    for (std::int64_t row = 0; row <= pb; ++row)
      query_start.push_back(static_cast<std::int32_t>(std::min(row, bs) * D));
    in.verify_query_start.narrow(0, 0, pb + 1).copy_(to_i32(query_start, target_.device_));
    if (tree) {
      target_.positions_.narrow(1, 0, bs * D).copy_(rope_tree_positions.expand({3, bs * D}));
      at::Tensor mask = tree_mask;
      if (pb > bs) mask = at::cat({mask, at::ones({(pb - bs) * D * (1 + D)}, mask.options())});
      stage_verify_mask(verify_host, mask, pb);
      // Replay metadata: the real rows' links (padded rows keep stale ones).
      in.tree_next.narrow(0, 0, bs).copy_(retrieve_next_token);
      in.tree_sibling.narrow(0, 0, bs).copy_(retrieve_next_sibling);
    }
    target_.runner_.speculative_graph_runner()->replay(SpeculativeCudaGraphRunner::Phase::Verify, pb);
    verify_hidden = graphs->verify_hidden;
    verify_logits = graphs->verify_logits.narrow(0, 0, bs * D);
    verify_loc = in.verify_loc.narrow(0, 0, bs * D);
  } else {
    Qwen3_5Batch verify;
    verify.input_ids = padded_candidates.view({pb * D});
    const SpecHostAttention host = tree ? host_attention(0, D, 1 + D, 0) : SpecHostAttention{};
    verify.attention =
        attention_batch(0, D, verify_attention_, /*decode=*/false, 1 + D, 0);
    if (tree) stage_tree(host, *verify_attention_);
    verify.linear_attention = GatedDeltaBatch::target_verify_step(
        slots, D, verify_intermediate_indices_.narrow(0, 0, pb), bs);
    verify.linear_attention.replay_indices = step_->ring;
    verify.attention.extend_mode = ForwardMode::TARGET_VERIFY;
    verify.attention.backend = target_.attention_backend_;
    verify.linear_attention.backend = target_.attention_backend_;
    tree_links(verify.linear_attention);
    verify.last_token_rows = at::arange(pb * D, i64);
    const auto output = forward_target(verify);
    verify_hidden = output.hidden_states;
    verify_attention_->set_custom_mask({}, {});
    verify_logits = output.logits.narrow(0, 0, bs * D);
    verify_loc = verify.attention.out_cache_loc.narrow(0, 0, bs * D);
  }
  });

  step_->verify_hidden = verify_hidden;
  step_->verify_loc = verify_loc; step_->verify_logits = verify_logits;
  return {verify_logits, verify_hidden.narrow(0, 0, bs * D), {}};
}

void Qwen3_5EagleDraftWorker::eagle_commit_device(const SpeculativeStep& step,
    const at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&,
    const at::Tensor& accept_lens, const at::Tensor& bases, const at::Tensor& accept_index) {
  const auto bs = step_->bs, D = step_->D;
  const auto& slots = step_->slots;
  const auto& verify_loc = step_->verify_loc;
  // commit_mamba_states_after_verify.
  const auto track_interval = step.track_interval;
  // The interval is configured even without a radix cache; only actual
  // destinations enable tracking.
  const bool track = !step.track_slots.empty();
  commit_mamba_states_after_verify(target_.kernels_, target_.state_pools_.front().get(),
      slots.narrow(0, 0, bs), accept_lens, accept_index, D,
      track ? bases.to(at::kLong) : at::Tensor(),
      track ? to_i64(step.track_slots, target_.device_) : at::Tensor(), track_interval,
      step_->ring.defined() ? step_->ring.narrow(0, 0, bs) : at::Tensor());
  if (step_->tree) move_accepted_kv(accept_index, verify_loc, D);
}

EagleForwardOutput Qwen3_5EagleDraftWorker::eagle_extend(const at::Tensor& predict,
    const at::Tensor&, const at::Tensor& hidden, const at::Tensor&, const at::Tensor& select_index) {
  const auto bs = step_->bs, pb = step_->pb, D = step_->D;
  const auto i64 = at::TensorOptions().device(target_.device_).dtype(at::kLong);
  const auto topk = target_.options_.speculative_eagle_topk;
  const auto& spec_rows = step_->state_slots;
  auto* graphs = step_->graphs;
  const auto& attention_batch = step_->attention_batch;
  const bool tree = step_->tree;
  auto verify_hidden = step_->verify_hidden;
  verify_hidden.narrow(0, 0, bs * D).copy_(hidden);
  at::Tensor next_hidden, next_logits;
  // Draft extend for decode: the draft over the verified window, seeded at
  // each row's last accepted position.
  {
    // Padded rows: D queries over one KV entry, select index at the last
    // of their D rows (the runner's initial select_index).
    at::Tensor window_ids = predict.to(at::kLong);
    if (pb > bs) window_ids = at::cat({window_ids, at::zeros({(pb - bs) * D}, i64)});
    at::Tensor select_last = select_index - at::arange(0, bs * D, D, i64);
    if (pb > bs) select_last = at::cat({select_last, at::full({pb - bs}, D - 1, i64)});
    const at::Tensor select = at::arange(0, pb * D, D, i64) + select_last;
    if (graphs) {
      auto& in = *spec_inputs_;
      in.extend_ids.narrow(0, 0, pb * D).copy_(window_ids);
      in.extend_select.narrow(0, 0, pb).copy_(select);
      step_->stage(0, D, 1, 0, target_.positions_, in.extend_loc, in.extend_kv_indptr,
                   in.extend_kv_indices, graphs->extend_attention, ForwardMode::DRAFT_EXTEND_V2);
      device_timer_ctx(target_.runner_.device_timer(), "eagle_draft_extend",
                       [&] { draft_runner().speculative_graph_runner()->replay(SpeculativeCudaGraphRunner::Phase::Extend, pb); });
      next_hidden = graphs->next_hidden;
      next_logits = graphs->next_logits;
    } else {
      const FullAttentionBatch attention =
          attention_batch(0, D, draft_extend_attention_, /*decode=*/false, 1, 0);
      device_timer_ctx(target_.runner_.device_timer(), "draft_extend_v2", [&] {
        const auto output = forward_draft(window_ids, verify_hidden, attention, select);
        next_hidden = output.hidden_states;
        next_logits = output.logits;
      });
    }
    if (tree) {
      // renorm_draft_probs (softmax), fast_topk.
      const auto [topk_p, topk_index] =
          at::topk(at::softmax(next_logits.narrow(0, 0, bs), -1), topk, -1);
      for (std::int64_t row = 0; row < bs; ++row) {
        DraftInput& input = draft_input(spec_rows[static_cast<std::size_t>(row)]);
        input.topk_p = topk_p[row];
        input.topk_index = topk_index[row];
        input.hidden = next_hidden[row].clone();
      }
    } else {
      const at::Tensor next = next_logits.argmax(-1);
      for (std::int64_t row = 0; row < bs; ++row) {
        DraftInput& input = draft_input(spec_rows[static_cast<std::size_t>(row)]);
        input.token = next.narrow(0, row, 1).clone();
        input.hidden = next_hidden[row].clone();
      }
    }
  }

  return {next_logits.narrow(0, 0, bs), next_hidden.narrow(0, 0, bs).clone(), {}};
}

EagleDraftResults Qwen3_5EagleDraftWorker::spec_tree_draft(
    at::Tensor topk_p, at::Tensor topk_index, at::Tensor hidden,
    const std::function<FullAttentionBatch(std::int64_t)>& attention,
    DeviceTimer* device_timer) {
  // draft_forward with topk > 1: every step's topk branches per request,
  // select_top_k_tokens re-ranking the topk^2 expansions by cumulative
  // probability, then organize_draft_results.
  const std::int64_t topk = target_.options_.speculative_eagle_topk;
  const std::int64_t steps = steps_;
  const std::int64_t D = draft_tokens_;
  at::Tensor scores, input_ids;
  std::vector<at::Tensor> score_list, token_list, parents_list;
  for (std::int64_t step = 0; step < steps; ++step) {
    auto selected = select_top_k_tokens(step, topk_p, topk_index, hidden, scores, topk);
    input_ids = selected.input_ids;
    hidden = selected.hidden_states;
    scores = selected.scores;
    score_list.push_back(selected.tree_info.scores);
    token_list.push_back(selected.tree_info.tokens);
    parents_list.push_back(selected.tree_info.parents);
    if (step == steps - 1) break;
    const auto step_attention = attention(step);
    at::Tensor logits;
    device_timer_ctx(device_timer, "decode", [&] {
      const auto output = forward_draft(input_ids, hidden, step_attention);
      hidden = output.hidden_states;
      logits = output.logits;
    });
    // renorm_draft_probs (softmax), fast_topk.
    const at::Tensor probs =
        at::softmax(logits, -1);
    std::tie(topk_p, topk_index) = at::topk(probs, topk, -1);
  }
  return organize_draft_results(score_list, token_list, parents_list, D);
}

void Qwen3_5EagleDraftWorker::move_accepted_kv(const at::Tensor& accept_index,
                                              const at::Tensor& verify_loc,
                                              std::int64_t draft_tokens) {
  move_accept_tokens_to_target_kvcache(*target_.kv_pools_.front(),
      accept_index, verify_loc, draft_tokens);
}

void Qwen3_5EagleDraftWorker::stage_verify_mask(const SpecHostAttention& host,
                                               const at::Tensor& mask,
                                               std::int64_t batch_size) {
  // plan() with a custom mask in CUDA graph mode: segment_packbits, then the
  // packed mask and its indptr into custom_mask_buf / mask_indptr_buf.
  auto& in = *spec_inputs_;
  const PackedAttentionMask packed = flashinfer_pack_custom_mask(
      target_.kernels_, mask, at::tensor(host.qo_indptr, at::kInt), at::tensor(host.kv_indptr, at::kInt));
  if (packed.packed.size(0) > in.verify_mask.size(0))
    throw std::logic_error("speculative graph custom mask buffer is too small");
  in.verify_mask.narrow(0, 0, packed.packed.size(0)).copy_(packed.packed);
  in.verify_mask_indptr.narrow(0, 0, batch_size + 1).copy_(packed.indptr);
}

at::Tensor Qwen3_5EagleDraftWorker::build_spec_kv_indices(
    const SpecHostAttention& host, at::Tensor indices, const at::Tensor& indptr) const {
  if (!indices.defined())
    indices = at::empty({host.kv_indptr.back()},
        at::TensorOptions().device(target_.device_).dtype(at::kInt));
  if (indices.numel() < host.kv_indptr.back())
    throw std::logic_error("speculative graph KV index buffer is too small");
  const auto upload = [&](const auto& values, at::ScalarType dtype) {
    return at::tensor(values, at::TensorOptions().dtype(dtype))
        .pin_memory().to(target_.device_, /*non_blocking=*/true);
  };
  if (indptr.defined()) {
    std::vector<std::int32_t> lengths;
    for (std::size_t row = 1; row < host.kv_indptr.size(); ++row)
      lengths.push_back(host.kv_indptr[row] - host.kv_indptr[row - 1]);
    create_kv_indptr(upload(lengths, at::kInt), indptr);
  }
  create_flashinfer_kv_indices(target_.kernels_, target_.kv_pools_.front()->state_to_token(),
      upload(host.req_pool_indices, at::kLong), upload(host.kv_lens, at::kInt),
      upload(host.kv_offsets, at::kInt), indices, upload(host.kv_start_idx, at::kInt),
      host.kv_indptr.back());
  return indices;
}

void Qwen3_5EagleDraftWorker::stage_spec_attention(const SpecHostAttention& host,
                                                  const at::Tensor& positions,
                                                  const at::Tensor& cache_loc,
                                                  const at::Tensor& kv_indptr,
                                                  const at::Tensor& kv_indices,
                                                  const std::shared_ptr<PagedAttentionPlan>& wrapper,
                                                  std::int64_t batch_size, ForwardMode mode) {
  // Before a replay: the step into the graph's static inputs, then the
  // bucket's wrapper planned from the host indptrs.
  const std::int64_t n = host.tokens;
  positions.narrow(1, 0, n).copy_(to_i64(host.positions, target_.device_).expand({3, n}));
  cache_loc.narrow(0, 0, n).copy_(to_i64(host.cache_loc, target_.device_));
  build_spec_kv_indices(host, kv_indices, kv_indptr.narrow(0, 0, batch_size + 1));
  init_speculative_attention_metadata(wrapper, at::tensor(host.qo_indptr, at::kInt),
      at::tensor(host.kv_indptr, at::kInt), at::ones({batch_size}, at::kInt), n,
      mode, at::tensor(host.req_pool_indices, at::kLong));
}

void Qwen3_5EagleDraftWorker::stage_device_attention(const at::Tensor& requests,
    const at::Tensor& bases, const at::Tensor& position_offsets, std::int64_t live,
    std::int64_t first, std::int64_t tokens, std::int64_t pad_kv, std::int64_t pad_position,
    const at::Tensor& positions, const at::Tensor& cache_loc,
    const std::shared_ptr<PagedAttentionPlan>& wrapper, ForwardMode mode) {
  // replay_prepare without the host mirror: positions, write locations and
  // the plan's persistent metadata, all from device lengths.
  const auto rows = requests.numel();
  const auto n = rows * tokens;
  const auto device_rows = eagle_device_attention(target_.kv_pools_.front()->state_to_token(),
      requests, bases, position_offsets, live, first, tokens, pad_kv, pad_position);
  positions.narrow(1, 0, n).copy_(device_rows.positions.expand({3, n}));
  cache_loc.narrow(0, 0, n).copy_(device_rows.cache_loc);
  init_speculative_device_attention_metadata(wrapper,
      at::arange(0, (rows + 1) * tokens, tokens, at::TensorOptions().dtype(at::kInt)),
      device_rows.kv_lens, n, mode, requests);
}

FullAttentionBatch Qwen3_5EagleDraftWorker::spec_graph_attention(
    const at::Tensor& positions, const at::Tensor& cache_loc, const at::Tensor& qo_indptr,
    const at::Tensor& kv_indptr, const at::Tensor& kv_indices, std::int64_t batch_size,
    std::int64_t tokens_per_row, const PagedAttentionPlan& wrapper, bool decode) const {
  FullAttentionBatch attention;
  attention.decode = decode;
  attention.num_tokens = batch_size * tokens_per_row;
  attention.positions = positions;
  attention.out_cache_loc = cache_loc.narrow(0, 0, attention.num_tokens);
  attention.qo_indptr = qo_indptr.narrow(0, 0, batch_size + 1);
  attention.kv_indptr = kv_indptr.narrow(0, 0, batch_size + 1);
  attention.kv_indices = kv_indices;
  attention.kv_last_page_len = spec_inputs_->last_page.narrow(0, 0, batch_size);
  wrapper.bind(attention);
  return attention;
}

void Qwen3_5EagleDraftWorker::spec_draft_body(std::int64_t batch_size, SpecGraphs& graphs) {
  auto& in = *spec_inputs_;
  const std::int64_t topk = target_.options_.speculative_eagle_topk;
  if (topk > 1) {
    // draft_forward with topk > 1 over batch_size * topk branch rows.
    const std::int64_t R = batch_size * topk;
    graphs.tree_draft = spec_tree_draft(
        in.tree_topk_p.narrow(0, 0, batch_size), in.tree_topk_index.narrow(0, 0, batch_size),
        in.seed_hidden.narrow(0, 0, batch_size), [&](std::int64_t step) {
          const auto s = static_cast<std::size_t>(step);
          return spec_graph_attention(in.draft_positions[s], in.draft_loc[s], in.qo_one,
                                      in.draft_kv_indptr[s], in.draft_kv_indices[s], R, 1,
                                      *graphs.draft_attention[s], true);
        });
    return;
  }
  // draft_forward, topk 1: speculative_num_steps - 1 MTP decode steps, each
  // lm_head and argmax (draft_topk1_postprocess) writing the next column.
  const at::Tensor tokens = in.draft_tokens.narrow(0, 0, batch_size);
  at::Tensor hidden = in.seed_hidden.narrow(0, 0, batch_size);
  for (std::size_t step = 0; step < graphs.draft_attention.size(); ++step) {
    const FullAttentionBatch attention = spec_graph_attention(
        in.draft_positions[step], in.draft_loc[step], in.qo_one, in.draft_kv_indptr[step],
        in.draft_kv_indices[step], batch_size, 1, *graphs.draft_attention[step], true);
    const auto column = static_cast<std::int64_t>(step);
    const auto output = forward_draft(tokens.select(1, column).contiguous(), hidden, attention,
                                      {}, in.rows.narrow(0, 0, batch_size));
    hidden = output.hidden_states;
    tokens.select(1, column + 1).copy_(output.logits.argmax(-1));
  }
}

void Qwen3_5EagleDraftWorker::spec_verify_body(std::int64_t batch_size, SpecGraphs& graphs) {
  // The target verify forward (TARGET_VERIFY) with lm_head over every row.
  auto& in = *spec_inputs_;
  const std::int64_t D = draft_tokens_;
  Qwen3_5Batch verify;
  verify.input_ids = in.verify_ids.narrow(0, 0, batch_size * D);
  verify.attention = spec_graph_attention(target_.positions_, in.verify_loc, in.qo_draft,
                                          in.verify_kv_indptr, in.verify_kv_indices, batch_size,
                                          D, *graphs.verify_attention, false);
  GatedDeltaBatch& gdn = verify.linear_attention;
  gdn.target_verify = true;
  verify.attention.extend_mode = ForwardMode::TARGET_VERIFY;
  verify.attention.backend = target_.attention_backend_;
  gdn.backend = target_.attention_backend_;
  gdn.draft_tokens = D;
  gdn.num_sequences = batch_size;
  gdn.num_tokens = batch_size * D;
  gdn.cache_indices = in.verify_slots.narrow(0, 0, batch_size);
  gdn.intermediate_indices = verify_intermediate_indices_.narrow(0, 0, batch_size);
  gdn.query_start_loc = in.verify_query_start.narrow(0, 0, batch_size + 1);
  if (in.verify_ring.defined()) gdn.replay_indices = in.verify_ring.narrow(0, 0, batch_size);
  // Captured in capture mode, like the decode graphs: in_proj_ba overlaps
  // in_proj_qkvz on the alt stream.
  gdn.alt_stream = target_.alt_stream_;
  if (target_.options_.speculative_eagle_topk > 1) {
    gdn.retrieve_next_token = in.tree_next.narrow(0, 0, batch_size);
    gdn.retrieve_next_sibling = in.tree_sibling.narrow(0, 0, batch_size);
    gdn.retrieve_parent_token = in.tree_parent.narrow(0, 0, batch_size);
  }
  verify.last_token_rows = in.tokens.narrow(0, 0, batch_size * D);
  const auto output = forward_target(verify, graph_shared_output_->get_logits_buffer(
      target_.model_->config().vocab_size, batch_size * D));
  graphs.verify_hidden = output.hidden_states;
  graphs.verify_logits = output.logits;
}

void Qwen3_5EagleDraftWorker::spec_extend_body(std::int64_t batch_size, SpecGraphs& graphs) {
  // DRAFT_EXTEND_V2 over the verified window on the verify hidden states;
  // the logits processor prunes to select_index before lm_head.
  auto& in = *spec_inputs_;
  const std::int64_t D = draft_tokens_;
  FullAttentionBatch attention = spec_graph_attention(
      target_.positions_, in.extend_loc, in.qo_draft, in.extend_kv_indptr, in.extend_kv_indices,
      batch_size, D, *graphs.extend_attention, false);
  attention.extend_mode = ForwardMode::DRAFT_EXTEND_V2;
  const auto output = forward_draft(in.extend_ids.narrow(0, 0, batch_size * D),
      graphs.verify_hidden, attention, in.extend_select.narrow(0, 0, batch_size),
      in.rows.narrow(0, 0, batch_size), {},
      graph_shared_output_->get_logits_buffer(target_.model_->config().vocab_size, batch_size));
  graphs.next_hidden = output.hidden_states;
  graphs.next_logits = output.logits;
}

void Qwen3_5EagleDraftWorker::init_cuda_graphs() {
  draft_runner().init_cuda_graphs();
  for (const auto& [phase, usage] : draft_runner().memory_usage.graph_memory_usage)
    target_.runner_.memory_usage.draft_graph_memory_usage[phase] += usage;
  if (target_.options_.speculative_adaptive) select_graph_variant(steps_);
  capture_graphs(target_.options_.decode_graph_buckets);
}

// One adaptive runtime state: its graph inputs and per-bucket graphs; the
// shared runners hold the matching capture variant.
struct Qwen3_5EagleDraftWorker::SpecState {
  std::unique_ptr<SpecGraphInputs> inputs;
  std::map<std::int64_t, std::unique_ptr<SpecGraphs>> graphs;
};

void Qwen3_5EagleDraftWorker::select_graph_variant(std::int64_t steps) {
  if (!target_.runner_.speculative_graph_runner())
    target_.runner_.set_speculative_graph_runner(
        std::make_unique<SpeculativeCudaGraphRunner>(target_.device_.index()));
  target_.runner_.speculative_graph_runner()->select_variant(steps);
  graphs(target_.device_.index()).select_variant(steps);
}

void Qwen3_5EagleDraftWorker::swap_state(std::int64_t steps) {
  if (steps == steps_) return;
  auto parked = std::make_unique<SpecState>();
  parked->inputs = std::move(spec_inputs_);
  parked->graphs = std::move(spec_graphs_);
  spec_graphs_.clear();
  parked_states_[steps_] = std::move(parked);
  if (const auto found = parked_states_.find(steps); found != parked_states_.end()) {
    spec_inputs_ = std::move(found->second->inputs);
    spec_graphs_ = std::move(found->second->graphs);
    parked_states_.erase(found);
  }
  steps_ = steps;
  draft_tokens_ = steps + 1;
  select_graph_variant(steps);
}

void Qwen3_5EagleDraftWorker::eagle_build_runtime_state(
    std::int64_t steps, const std::optional<std::vector<std::int64_t>>& cuda_graph_bs) {
  if (target_.options_.speculative_eagle_topk != 1 || steps + 1 > target_.max_draft_tokens())
    throw std::invalid_argument("Qwen3.5 adaptive runtime state needs a chain within the sized width");
  const auto previous = steps_;
  const double before = available_gpu_memory_gb(target_.device_.index());
  swap_state(steps);
  capture_graphs(cuda_graph_bs.value_or(std::vector<std::int64_t>{}));
  swap_state(previous);
  std::cerr << "Built adaptive runtime state steps=" << steps << ": mem="
            << before - available_gpu_memory_gb(target_.device_.index()) << "GB\n";
}

void Qwen3_5EagleDraftWorker::eagle_apply_runtime_state(std::int64_t steps) {
  swap_state(steps);
}

std::optional<double> Qwen3_5EagleDraftWorker::eagle_graph_round_ms(std::int64_t steps,
                                                                    std::int64_t batch) {
  // Replays the state's captured graphs on their capture-time padding rows
  // (KV slot 0, recurrent slot -1), as capture warmup itself does.
  const auto previous = steps_;
  swap_state(steps);
  std::optional<double> result;
  if (const auto found = spec_graphs_.find(batch); found != spec_graphs_.end()) {
    auto& draft = graphs(target_.device_.index());
    auto& verify = *target_.runner_.speculative_graph_runner();
    const bool drafts = !found->second->draft_attention.empty();
    const auto round = [&] {
      if (drafts) draft.replay(SpeculativeCudaGraphRunner::Phase::Draft, batch);
      verify.replay(SpeculativeCudaGraphRunner::Phase::Verify, batch);
      draft.replay(SpeculativeCudaGraphRunner::Phase::Extend, batch);
    };
    const auto stream = c10::cuda::getCurrentCUDAStream(target_.device_.index());
    for (int i = 0; i < 3; ++i) round();
    at::cuda::CUDAEvent start(cudaEventDefault), stop(cudaEventDefault);
    constexpr int kRounds = 20;
    start.record(stream);
    for (int i = 0; i < kRounds; ++i) round();
    stop.record(stream);
    stop.synchronize();
    result = static_cast<double>(start.elapsed_time(stop)) / kRounds;
  }
  swap_state(previous);
  return result;
}

void Qwen3_5EagleDraftWorker::capture_graphs(const std::vector<std::int64_t>& buckets) {
  double capture_available = available_gpu_memory_gb(target_.device_.index());
  const auto record_memory = [&](const char* phase, bool draft) {
    const double available = available_gpu_memory_gb(target_.device_.index());
    auto& usage = draft ? target_.runner_.memory_usage.draft_graph_memory_usage
                        : target_.runner_.memory_usage.graph_memory_usage;
    usage[phase] += capture_available - available;
    capture_available = available;
  };
  if (buckets.empty()) return;
  const std::int64_t max_bs = buckets.back();
  const std::int64_t D = draft_tokens_;
  const std::int64_t steps = steps_;
  // Sized to the widest verify forward's rows and allocated before capture;
  // the capture bodies only narrow it.
  graph_shared_output_ = GraphSharedOutput::for_device(target_.device_, max_bs * D);
  (void)graph_shared_output_->get_logits_buffer(target_.model_->config().vocab_size, max_bs * D);
  const auto i32 = at::TensorOptions().device(target_.device_).dtype(at::kInt);
  const auto i64 = at::TensorOptions().device(target_.device_).dtype(at::kLong);
  const auto& config = target_.model_->local_config();
  const std::int64_t topk = target_.options_.speculative_eagle_topk;
  const std::int64_t kv_capacity = target_.options_.max_total_tokens + max_bs * (D + 2) + 1;
  // Draft decode rows: topk branches per request, each over its prefix.
  const std::int64_t max_rows = max_bs * topk;
  auto in = std::make_unique<SpecGraphInputs>();
  in->draft_tokens = at::zeros({max_bs, steps}, i64);
  in->seed_hidden = at::zeros({max_bs, config.hidden_size}, i64.dtype(at::kBFloat16));
  for (std::int64_t step = 0; step + 1 < steps; ++step) {
    in->draft_positions.push_back(at::zeros({3, max_rows}, i64));
    in->draft_loc.push_back(at::zeros({max_rows}, i64));
    in->draft_kv_indptr.push_back(at::zeros({max_rows + 1}, i32));
    in->draft_kv_indices.push_back(at::zeros({kv_capacity * topk}, i32));
  }
  in->qo_one = at::arange(max_rows + 1, i32);
  in->qo_draft = at::arange(0, (max_bs + 1) * D, D, i32);
  in->last_page = at::ones({max_rows}, i32);
  if (topk > 1) {
    in->tree_topk_p = at::zeros({max_bs, topk}, i64.dtype(at::kFloat));
    in->tree_topk_index = at::zeros({max_bs, topk}, i64);
    // cuda_graph_custom_mask: max_num_tokens * max_context_len bytes.
    in->verify_mask = at::zeros({max_bs * D * target_.options_.context_length}, i64.dtype(at::kByte));
    in->verify_mask_indptr = at::zeros({max_bs + 1}, i32);
    in->tree_next = at::zeros({max_bs, D}, i32);
    in->tree_sibling = at::zeros({max_bs, D}, i32);
    in->tree_parent = at::zeros({max_bs, D}, i32);
  }
  in->rows = at::arange(max_bs, i64);
  in->tokens = at::arange(max_bs * D, i64);
  in->verify_ids = at::zeros({max_bs * D}, i64);
  in->verify_loc = at::zeros({max_bs * D}, i64);
  in->verify_kv_indptr = at::zeros({max_bs + 1}, i32);
  in->verify_kv_indices = at::zeros({kv_capacity}, i32);
  in->verify_slots = at::full({max_bs}, -1, i32);
  if (target_.state_pools_.front()->replayssm_spec_reserved())
    in->verify_ring = at::full({max_bs}, -1, i32);
  in->verify_query_start = at::zeros({max_bs + 1}, i32);
  in->extend_ids = at::zeros({max_bs * D}, i64);
  in->extend_loc = at::zeros({max_bs * D}, i64);
  in->extend_kv_indptr = at::zeros({max_bs + 1}, i32);
  in->extend_kv_indices = at::zeros({kv_capacity}, i32);
  in->extend_select = at::arange(0, max_bs * D, D, i64) + (D - 1);
  spec_inputs_ = std::move(in);

  // Capture rows are all padding: KV slot 0, recurrent slot -1, the padded
  // lengths each runner fills in.
  const auto padded = [&](std::int64_t batch_size, std::int64_t tokens, std::int64_t pad_kv,
                          std::int64_t pad_position) {
    SpecHostAttention host;
    for (std::int64_t row = 0; row < batch_size; ++row) {
      host.positions.insert(host.positions.end(), static_cast<std::size_t>(tokens), pad_position);
      host.cache_loc.insert(host.cache_loc.end(), static_cast<std::size_t>(tokens), 0);
      host.tokens += tokens;
      host.qo_indptr.push_back(static_cast<std::int32_t>(host.tokens));
      host.append(0, 0, pad_kv, host.kv_indptr.back());
      host.kv_indptr.push_back(host.kv_indptr.back() + pad_kv);
    }
    return host;
  };
  if (!target_.runner_.speculative_graph_runner())
    target_.runner_.set_speculative_graph_runner(
        std::make_unique<SpeculativeCudaGraphRunner>(target_.device_.index()));
  auto& target_graph_runner = *target_.runner_.speculative_graph_runner();
  auto& graph_runner = graphs(target_.device_.index());
  const c10::cuda::CUDAStream capture_stream =
      c10::cuda::getStreamFromPool(false, target_.device_.index());
  // get_stream("alt"): the target verify forward is captured in capture mode.
  // Later adaptive states keep the startup state's stream.
  if (parked_states_.empty())
    target_.alt_stream_ = c10::cuda::getStreamFromPool(false, target_.device_.index());
  auto& inputs = *spec_inputs_;
  record_memory("target_verify", false);
  for (auto bucket = buckets.rbegin(); bucket != buckets.rend(); ++bucket) {
    const std::int64_t batch_size = *bucket;
    auto graphs = std::make_unique<SpecGraphs>();
    for (std::int64_t step = 0; step + 1 < steps; ++step)
      graphs->draft_attention.push_back(draft_runner().draft_attention_backend(step, steps).create_plan(true));
    graphs->verify_attention = target_.prefill_backend_->create_plan(true);
    graphs->extend_attention = draft_runner().draft_extend_attention_backend().create_plan(true);
    // Capture rows through the same metadata path replay uses.
    const auto stage_padded = [&](std::int64_t rows, std::int64_t tokens, std::int64_t pad_kv,
        std::int64_t pad_position, const at::Tensor& positions, const at::Tensor& cache_loc,
        const at::Tensor& kv_indptr, const at::Tensor& kv_indices,
        const std::shared_ptr<PagedAttentionPlan>& wrapper, ForwardMode mode) {
      if (!device_spec_metadata_) {
        stage_spec_attention(padded(rows, tokens, pad_kv, pad_position), positions, cache_loc,
                             kv_indptr, kv_indices, wrapper, rows, mode);
        return;
      }
      const at::Tensor zeros = at::zeros({rows}, i64);
      stage_device_attention(zeros, zeros, {}, 0, 0, tokens, pad_kv, pad_position, positions,
                             cache_loc, wrapper, mode);
    };
    for (std::int64_t step = 0; step + 1 < steps; ++step) {
      const auto s = static_cast<std::size_t>(step);
      stage_padded(batch_size * topk, 1, step + 1, step, inputs.draft_positions[s],
                   inputs.draft_loc[s], inputs.draft_kv_indptr[s], inputs.draft_kv_indices[s],
                   graphs->draft_attention[s], ForwardMode::DECODE);
    }
    const SpecHostAttention verify_host = padded(batch_size, D, 1 + D, 0);
    stage_padded(batch_size, D, 1 + D, 0, target_.positions_, inputs.verify_loc,
                 inputs.verify_kv_indptr, inputs.verify_kv_indices, graphs->verify_attention,
                 ForwardMode::TARGET_VERIFY);
    if (topk > 1) {
      // The verify wrapper reads the custom mask from the static buffers
      // (all True for the capture's padding rows).
      graphs->verify_attention->set_custom_mask(
          inputs.verify_mask, inputs.verify_mask_indptr.narrow(0, 0, batch_size + 1));
      stage_verify_mask(verify_host, at::ones({batch_size * D * (1 + D)}, i64.dtype(at::kBool)),
                        batch_size);
    }
    inputs.verify_query_start.narrow(0, 0, batch_size + 1)
        .copy_(at::arange(0, (batch_size + 1) * D, D, i32));
    c10::cuda::getCurrentCUDAStream(target_.device_.index()).synchronize();
    {
      const c10::cuda::CUDAStreamGuard guard(capture_stream);
      // Each forward twice before capture (lazy module loads, cuBLASLt
      // heuristics).
      // One step drafts only the seed: no draft decode forward, and no draft
      // graph (the draft runner exists only for steps > 1).
      if (!graphs->draft_attention.empty()) {
        graph_runner.capture(SpeculativeCudaGraphRunner::Phase::Draft, batch_size,
            capture_stream, [&] { spec_draft_body(batch_size, *graphs); });
        record_memory("draft_decode", true);
      }
      target_graph_runner.capture(SpeculativeCudaGraphRunner::Phase::Verify, batch_size,
            capture_stream, [&] { spec_verify_body(batch_size, *graphs); });
      record_memory("target_verify", false);
    }
    capture_stream.synchronize();
    // The extend stage reuses the verify positions region and reads the
    // verify graph's hidden output.
    stage_padded(batch_size, D, 1, 0, target_.positions_, inputs.extend_loc,
                 inputs.extend_kv_indptr, inputs.extend_kv_indices, graphs->extend_attention,
                 ForwardMode::DRAFT_EXTEND_V2);
    c10::cuda::getCurrentCUDAStream(target_.device_.index()).synchronize();
    {
      const c10::cuda::CUDAStreamGuard guard(capture_stream);
      graph_runner.capture(SpeculativeCudaGraphRunner::Phase::Extend, batch_size,
            capture_stream, [&] { spec_extend_body(batch_size, *graphs); });
      record_memory("draft_extend", true);
    }
    capture_stream.synchronize();
    spec_graphs_.emplace(batch_size, std::move(graphs));
  }
  std::cerr << "Qwen3.5 runtime: captured speculative (draft, verify, draft extend) CUDA graphs "
               "for steps " << steps << ", batch sizes";
  for (const std::int64_t batch_size : buckets) std::cerr << ' ' << batch_size;
  std::cerr << '\n';
}


std::optional<EagleStepConfig> Qwen3_5EagleDraftWorker::step_config() {
  ops_ = std::make_unique<SpeculativeAotOps>(target_.kernels_);
  const auto& options = target_.options_;
  std::optional<EagleAdaptiveConfig> adaptive;
  if (options.speculative_adaptive) {
    adaptive = EagleAdaptiveConfig{options.speculative_adaptive_config, options.speculative_num_steps,
        options.decode_graph_buckets.empty() ? std::nullopt
            : std::optional<std::vector<std::int64_t>>(options.decode_graph_buckets),
        options.speculative_adaptive_policy, std::nullopt};
    if (options.speculative_adaptive_policy == "cost") {
      // The package's recorded per-GPU table, keyed like the autotune tables.
      cudaDeviceProp properties{};
      if (cudaGetDeviceProperties(&properties, target_.device_.index()) != cudaSuccess)
        throw std::runtime_error("could not query the device for the speculative cost table");
      const auto& config = target_.model_->local_config();
      const json::Value::Object runtime{
          {"device_name", json::Value(std::string(properties.name))},
          {"tp_size", json::Value(static_cast<std::int64_t>(target_.context_.parallel.tp_size))},
          {"hidden_size", json::Value(config.hidden_size)},
          {"num_hidden_layers", json::Value(config.num_hidden_layers)}};
      const auto& files = target_.package_->manifest().data_files();
      if (std::any_of(files.begin(), files.end(),
                      [](const PackageDataFile& f) { return f.name == "speculative_costs"; }))
        adaptive->costs = select_speculative_cost_table(target_.kernels_.data("speculative_costs"), runtime);
      if (!adaptive->costs)
        std::cerr << "speculative cost table: none recorded for "
                  << http_json::serialize_json(json::Value(runtime)) << "; measuring graphs\n";
    }
  }
  return EagleStepConfig{this, ops_.get(), target_.device_, {target_.device_.index()},
      target_.runner_.state_slots(), target_.max_draft_tokens(),
      &target_.runner_.sampler(), &target_.kernels_, std::move(adaptive)};
}
void Qwen3_5EagleDraftWorker::prepare_step(std::span<const std::int64_t> slots) {
  active_slots_.assign(slots.begin(), slots.end());
}
std::vector<EagleSeed> Qwen3_5EagleDraftWorker::extend_prefill(
    std::span<const SpeculativePrefillRequest> requests) {
  if (requests.empty()) return {};
  const auto& extend = target_.last_extend_;
  if (requests.size() != extend.state_slots.size())
    throw std::invalid_argument("Qwen3.5 draft prefill does not match the target batch");
  std::vector<at::Tensor> ids;
  for (std::size_t row = 0; row < requests.size(); ++row) {
    const auto& r = requests[row];
    const auto count = r.token_ids.numel();
    if (r.state_slot != extend.state_slots[row] || count <= 0 ||
        count != extend.qo_indptr[row + 1] - extend.qo_indptr[row])
      throw std::invalid_argument("Qwen3.5 draft prefill row differs from target metadata");
    ids.push_back(count == 1 ? r.tail_token : at::cat({r.token_ids.narrow(0, 1, count - 1), r.tail_token}));
  }
  const auto output = forward_prefill(at::cat(ids));
  std::vector<EagleSeed> seeds;
  for (std::size_t row = 0; row < requests.size(); ++row) {
    const auto& r = requests[row];
    if (r.seed)
      seeds.push_back({r.state_slot, r.start + r.token_ids.numel(), r.tail_token,
          {output.logits.narrow(0, row, 1), output.hidden_states.narrow(0, row, 1)}, {}});
  }
  return seeds;
}
std::int64_t Qwen3_5EagleDraftWorker::eagle_max_batch() const {
  return target_.options_.max_running_requests;
}
bool Qwen3_5EagleDraftWorker::eagle_sequence_ready(std::int64_t slot) const {
  return target_.runner_.kv_sequence_active(slot);
}
std::int64_t Qwen3_5EagleDraftWorker::eagle_recurrent_slot(std::int64_t slot) const {
  return target_.runner_.recurrent_state_slot(slot);
}
bool Qwen3_5EagleDraftWorker::eagle_reserve(std::int64_t slot, std::int64_t length) {
  return length <= static_cast<std::int64_t>(target_.runner_.request_token_locations(slot).size());
}
void Qwen3_5EagleDraftWorker::eagle_commit_host(const SpeculativeStep&, std::size_t,
    std::int64_t, std::int64_t, std::int64_t, std::span<const std::int64_t>) {
  // Scheduler complete_verify_rows owns the target placement ledger. Keep its
  // reserved lookahead while the next device step is in flight.
}
void Qwen3_5EagleDraftWorker::eagle_abort(std::int64_t slot) noexcept {
  try { draft_input(slot) = {}; } catch (...) {}
}
void Qwen3_5EagleDraftWorker::eagle_broadcast(at::Tensor& values) {
  if (auto group = target_.runner_.group(); group && group->process_rank_mode())
    group->broadcast(values, 0);
}
void Qwen3_5EagleDraftWorker::eagle_sync_acceptance(
    at::Tensor& predicts, at::Tensor& indices, at::Tensor& counts) {
  if (auto group = target_.runner_.group(); group && group->process_rank_mode()) {
    group->broadcast(predicts, 0); group->broadcast(indices, 0); group->broadcast(counts, 0);
  }
}

Qwen3_5EagleDraftWorker::Qwen3_5EagleDraftWorker(Qwen3_5ExecutableModel& target)
    : target_(target), steps_(target.options().speculative_num_steps),
      draft_tokens_(target.options().speculative_num_draft_tokens) {}
Qwen3_5EagleDraftWorker::~Qwen3_5EagleDraftWorker() {
  release_graphs();
  target_.draft_ = nullptr;
}
void Qwen3_5EagleDraftWorker::release_graphs() {
  target_.runner_.release_speculative_graphs();
  EagleDraftWorker::release_graphs();
  step_.reset();
  spec_graphs_.clear();
  spec_inputs_.reset();
  parked_states_.clear();
}
void Qwen3_5EagleDraftWorker::end_sequence(std::int64_t slot) {
  draft_runner().end_kv_sequence(slot);
}
const PackageKernels& Qwen3_5EagleDraftWorker::kernels() const { return target_.kernels_; }
Sampler& Qwen3_5EagleDraftWorker::sampler() { return target_.runner_.sampler(); }
} // namespace qvac_grid
