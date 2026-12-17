#include "qvac_grid/models/glm5_next/glm5_next_draft_model.h"
#include "qvac_grid/models/glm5_next/glm5_next_weight_loader.h"
#include "qvac_grid/model_executor/forward_context.h"
#include "qvac_grid/model_executor/decode_graph_schedule.h"
#include "qvac_grid/distributed/nccl_group.h"
#include "qvac_grid/speculative/eagle_utils.h"
#include "qvac_grid/utils/host_tensor.h"
#include "qvac_grid/layers/moe/shared_experts.h"
#include "qvac_grid/layers/moe/unquantized.h"
#include "qvac_grid/kernels/kernel_backend_defaults.h"
#include <c10/cuda/CUDAException.h>
#include <algorithm>
#include <limits>
#include <numeric>

namespace qvac_grid {
Glm5NextDraftModel::Glm5NextDraftModel(const std::filesystem::path& directory,
    const Glm5NextConfig& config, std::shared_ptr<PackageKernels> kernels,
    const at::Device& device, LinearParallelGroup parallel,
    std::shared_ptr<RequestToTokenPool> requests, std::shared_ptr<DSATokenToKVPool> pool,
    std::shared_ptr<FlashAttentionOps> attention, std::shared_ptr<TopkV2Ops> topk,
    Operation embed, Operation head, Operation reduce, Glm5NextNextNMoeBackends moe_backends,
    const std::optional<DpAttentionLogitsContext>& dp, bool dp_lm_head,
    std::function<at::Tensor(const at::Tensor&, const ForwardBatch&)> dp_head)
    : directory_(directory), config_(config), kernels_(std::move(kernels)), device_(device),
      dp_(dp ? std::optional(dp->config) : std::nullopt),
      attention_parallel_(dp ? LinearParallelGroup{dp->attn_tp_group->rank(),
          dp->attn_tp_group->world_size()} : parallel), dp_head_(std::move(dp_head)), requests_(std::move(requests)), pool_(std::move(pool)),
      attention_(std::move(attention)), topk_(std::move(topk)),
      embed_(std::move(embed)), head_(std::move(head)) {
  if (!kernels_ || !topk_ || !embed_ || !head_ || !reduce ||
      static_cast<bool>(requests_)!=static_cast<bool>(pool_))
    throw std::invalid_argument("GLM draft requires shared target IO/request rows, TP reduction and speculative draft storage");
  // The draft constructs its own embedding before the decoder;
  // EAGLE shares the target vocabulary only after pool profiling/allocation.
  const auto mapper = glm5_next_nextn_hf_to_native_mapper(config_.integer("num_hidden_layers"));
  quant_ = get_quant_config(directory_, glm5_next_packed_modules_mapping(), &mapper);
  tuning_ = std::make_unique<AutotuneTable>(kernels_->data("tuning"),
      std::vector<int>{static_cast<int>(device_.index())});
  VocabParallelOptions vocabulary{.prefix = "model.embed_tokens", .device = device_,
      .tp_group = parallel, .kernels = kernels_.get(), .tuning = tuning_.get()};
  vocabulary.use_attn_tp_group = dp.has_value();
  vocabulary.attn_tp_group = attention_parallel_;
  embedding_ = std::make_unique<VocabParallelEmbedding>(config_.integer("vocab_size"),
      config_.integer("hidden_size"), vocabulary);
  // Glm5NextForConditionalGenerationNextN uses the DeepSeek-V3 NextN gate,
  // whose declared fusion architecture differs from this wrapper. Resolve that
  // gate separately for the draft, before building its layers.
  const auto shared = resolve_shared_experts_config(
      moe_runner_disables_shared_expert_fusion(moe_backends.draft),
      [] { return std::optional<std::string>{"Config does not support fused shared expert(s)."}; },
      [&] { return config_.integer("n_shared_experts"); });
  // The BF16 TRT-LLM draft runner has no local expert offset: its experts stay
  // tensor-sharded over the whole group (replicated across expert ranks), as
  // the V4.1 draft's. Triton partitions them like the target's.
  moe_backends.ep_size = dp && !UnquantizedFusedMoEMethod::uses_flashinfer_trtllm(moe_backends.draft)
      ? dp->config.topology.moe_ep_size() : 1;
  moe_backends.enable_shared_expert_fusion = shared.num_fused_shared_experts > 0;
  model_=std::make_unique<Glm5NextNextNModel>(weights_,config_,*kernels_,device_,parallel,pool_,topk_,
      reduce,reduce,std::move(moe_backends),dp);
  vocabulary.use_attn_tp_group = dp_lm_head;
  vocabulary.quant_config = quant_.get();
  vocabulary.prefix = "model.shared_head.head";
  head_module_ = std::make_unique<ParallelLMHead>(config_.integer("vocab_size"),
      config_.integer("hidden_size"), vocabulary);
  if (requests_) bind_pools(requests_,pool_);
}
Glm5NextDraftModel::~Glm5NextDraftModel() = default;
void Glm5NextDraftModel::bind_pools(std::shared_ptr<RequestToTokenPool> requests,
    std::shared_ptr<DSATokenToKVPool> pool) {
  if (extend_backend_ || !requests || !pool || requests->req_to_token().device()!=device_ ||
      requests->size()!=pool->descriptor().max_running_requests || pool->descriptor().tail_extra_slots<=0)
    throw std::invalid_argument("GLM draft pool binding requires matching profiled storage and no existing backend");
  model_->bind_pool(pool);requests_=std::move(requests);pool_=std::move(pool);
  graph_request_capacity_ = aligned_cuda_graph_request_capacity(
      requests_->size(), dp_ ? dp_->topology.attn_tp_size() : 1);
  lengths_.assign(requests_->size()+1,-1);mapped_=lengths_;
  extend_backend_=make_backend();
  if (loaded_) { embedding_.reset(); head_module_.reset(); }
}
void Glm5NextDraftModel::set_attention_options(DsaAttentionOptions options) {
  if (extend_backend_) throw std::logic_error("GLM draft attention options follow pool binding");
  attention_options_ = std::move(options);
}
std::unique_ptr<AttentionBackend> Glm5NextDraftModel::make_backend() {
  DsaAttentionOptions options;
  if (attention_options_) {
    options = *attention_options_;
  } else {
    int major=0;
    C10_CUDA_CHECK(cudaDeviceGetAttribute(&major,cudaDevAttrComputeCapabilityMajor,device_.index()));
    options.use_gdc = major >= 9;
  }
  options.index_topk = config_.integer("index_topk");
  options.local_heads = config_.integer("num_attention_heads") / attention_parallel_.world_size;
  options.max_queries = std::max(options.max_queries, graph_request_capacity_);
  AttentionBackendContext context;
  context.bind(DsaAttentionBackendParameters{*pool_, *requests_, *kernels_, attention_, options, topk_});
  auto backend = attention_backend_registry().create("dsa", context);
  backend->init_cuda_graph_state(graph_request_capacity_,
      graph_request_capacity_ * pool_->descriptor().tail_extra_slots);
  return backend;
}
void Glm5NextDraftModel::load_weights() {
  if (loaded_) throw std::logic_error("GLM draft weights already loaded");
  TorchCheckpoint checkpoint(directory_);
  glm5_next_load_checkpoint(weights_,checkpoint,config_.integer("num_hidden_layers"),true,
      config_.integer("n_routed_experts"),model_->num_fused_shared_experts(),true);
  // The draft iterator intentionally omits vocabulary weights, but the
  // loader still processes every quantized module before memory profiling.
  head_module_->process_weights_after_loading();
  loaded_=true;
  if (requests_) { embedding_.reset(); head_module_.reset(); }
}
std::size_t Glm5NextDraftModel::slot_index(std::int64_t slot) const {
  if (!extend_backend_) throw std::logic_error("GLM draft operation before profiled pool binding");
  if (slot<=0 || slot>requests_->size()) throw std::invalid_argument("GLM draft request row exceeds shared pool");
  return static_cast<std::size_t>(slot);
}
bool Glm5NextDraftModel::begin_sequence(std::int64_t) {
  throw std::invalid_argument("GLM draft requires scheduler-owned external KV placement");
}
void Glm5NextDraftModel::begin_external_sequence(std::int64_t slot,std::int64_t prefix) {
  const auto i=slot_index(slot);
  if (lengths_[i]>=0 || prefix<0 || prefix>requests_->max_context_length())
    throw std::invalid_argument("GLM draft external row is active or prefix exceeds context");
  lengths_[i]=mapped_[i]=prefix;
}
void Glm5NextDraftModel::assign_locations(std::int64_t slot,std::int64_t start,std::span<const std::int32_t> loc) {
  const auto i=slot_index(slot);
  if (lengths_[i]<0 || start<0 || start>mapped_[i] ||
      loc.size()>static_cast<std::size_t>(requests_->max_context_length()-start) ||
      std::any_of(loc.begin(),loc.end(),[&](auto v){return v<=0 || v>=pool_->get_key_buffer(0).size(0);}))
    throw std::invalid_argument("GLM draft KV placement is not contiguous or exceeds its shared physical slots");
  // The target writes req_to_token once; the draft borrows the same table.
  mapped_[i]=std::max(mapped_[i],start+static_cast<std::int64_t>(loc.size()));
}
bool Glm5NextDraftModel::reserve_sequence(std::int64_t slot,std::int64_t length) {
  const auto i=slot_index(slot);
  if (lengths_[i]<0 || length<0) throw std::invalid_argument("GLM draft reserve on inactive row or negative length");
  return length<=mapped_[i];
}
void Glm5NextDraftModel::truncate_sequence(std::int64_t slot,std::int64_t length) {
  const auto i=slot_index(slot);
  if (lengths_[i]<0 || length<0 || length>mapped_[i])
    throw std::invalid_argument("GLM draft truncate exceeds scheduler placement");
  lengths_[i]=length;
}
void Glm5NextDraftModel::end_sequence(std::int64_t slot) {
  const auto i=slot_index(slot); lengths_[i]=mapped_[i]=-1;
}
std::int64_t Glm5NextDraftModel::sequence_length(std::int64_t slot) const { return lengths_[slot_index(slot)]; }

SpeculativeDraftOutput Glm5NextDraftModel::forward(ForwardBatch& batch,
    const at::Tensor& ids,const at::Tensor& hidden,AttentionBackend& backend,
    const at::Tensor& carry,const at::Tensor& select) {
  if (!loaded_) throw std::logic_error("GLM draft forward before weight loading");
  if (ids.dim()!=1 || ids.scalar_type()!=at::kLong || ids.device()!=device_ ||
      hidden.sizes()!=at::IntArrayRef({ids.numel(),config_.integer("hidden_size")}) ||
      hidden.scalar_type()!=at::kBFloat16 || hidden.device()!=device_ || batch.num_tokens()!=ids.numel())
    throw std::invalid_argument("GLM draft requires device token IDs and aligned BF16 target hidden rows");
  ForwardContextScope scope({backend});
  if (dp_step_) {
    const auto logical_rows = ids.numel();
    batch.input_ids = ids;
    if (!batch.spec_info) batch.spec_info = std::make_shared<DsaDraftInput>();
    const bool prefill = batch.is_extend_in_batch || batch.forward_mode == ForwardMode::EXTEND;
    if (prefill) {
      ScheduleBatch sync;
      sync.is_extend_in_batch = true;
      sync.global_num_tokens = dp_step_->num_tokens;
      sync.global_num_tokens_for_logprob = dp_step_->num_tokens_for_logprob;
      batch.init_mlp_sync_fields(sync, logical_rows);
    } else {
      batch.init_speculative_mlp_sync_fields(dp_step_->num_tokens, dp_step_->num_tokens_for_logprob, false);
    }
    const bool draft_extend = is_draft_extend_v2(batch.forward_mode);
    const auto fill = draft_extend ? batch.spec_info->num_tokens_per_req() + index_kpool()
                                   : backend.get_cuda_graph_seq_len_fill_value();
    batch.prepare_mlp_sync_batch(*dp_, fill, kernels_.get());
    const auto pad = [&](const at::Tensor& value, std::int64_t rows, int tail) {
      if (!value.defined() || value.size(0) >= rows) return value;
      auto shape = value.sizes().vec();
      shape.front() = rows - value.size(0);
      return at::cat({value, at::full(shape, tail, value.options())});
    };
    if (draft_extend) {
      auto& spec = static_cast<DsaDraftInput&>(*batch.spec_info);
      spec.num_accept_tokens = pad(spec.num_accept_tokens, batch.batch_size, spec.draft_token_num);
    }
    if (!is_idle(batch.forward_mode)) {
      // As in DP1, live decode/extend lengths are on device. Select the
      // full-context DSA metadata for these eager speculative forwards.
      batch.can_run_decode_cuda_graph = !prefill;
      backend.init_forward_metadata(batch);
    }
    auto embedding = batch.input_embeds.defined() ? batch.input_embeds : embed_(batch.input_ids);
    auto output = model_->forward(embedding, pad(hidden, batch.num_tokens(), 0),
        batch, pad(carry, batch.num_tokens(), -1));
    auto real = output.hidden.narrow(0, 0, logical_rows);
    topk_rows_ = output.topk_indices;
    if (topk_rows_.defined()) topk_rows_ = topk_rows_.narrow(0, 0, logical_rows);
    auto chosen = select.defined() ? real.index_select(0, select) : real;
    topk_last_ = topk_rows_.defined() && select.defined() ? topk_rows_.index_select(0, select) : topk_rows_;
    // The eager draft extend projects the full window and then selects the
    // accepted position. The captured runner supplies select_index to the head.
    auto logits = dp_head_(draft_extend ? real : chosen, batch);
    if (draft_extend) logits = logits.index_select(0, select);
    LogitsProcessorOutput restored;
    batch.post_forward_mlp_sync_batch(restored);
    return {logits, chosen};
  }
  batch.input_ids=ids;
  backend.init_forward_metadata_in_graph(batch);
  auto output=model_->forward(batch.input_embeds.defined()?batch.input_embeds:embed_(ids),hidden,batch,carry);
  topk_rows_=output.topk_indices;
  auto chosen=select.defined()?output.hidden.index_select(0,select):output.hidden;
  topk_last_=topk_rows_.defined()?(select.defined()?topk_rows_.index_select(0,select):topk_rows_):at::Tensor();
  return {dp_head_ ? dp_head_(chosen, batch) : head_(chosen), chosen};
}
void Glm5NextDraftModel::forward_idle(ForwardMode phase, std::int64_t width, AttentionBackend& backend) {
  if (!dp_step_) throw std::logic_error("idle draft requires a synchronized DP round");
  auto b = ForwardBatch::init_new(ScheduleBatch{}, device_);
  b.is_extend_in_batch = phase == ForwardMode::EXTEND;
  auto spec = std::make_shared<DsaDraftInput>();
  spec->draft_token_num = width;
  b.spec_info = std::move(spec);
  auto hidden = at::empty({0, hidden_size()}, b.input_ids.options().dtype(at::kBFloat16));
  // Padding may replace b.input_ids. Keep an owning handle to the logical inputs.
  const auto ids = b.input_ids;
  (void)forward(b, ids, hidden, backend);
}
SpeculativeDraftOutput Glm5NextDraftModel::prefill(const at::Tensor& ids,
    const at::Tensor& pos,const at::Tensor& hidden,std::int64_t slot) {
  const std::int64_t start=lengths_[slot_index(slot)];
  const auto n=ids.numel();
  if (n>std::numeric_limits<std::int32_t>::max()) throw std::invalid_argument("GLM draft prefill exceeds int32 rows");
  const std::int32_t count=n;
  return prefill_batch(ids,pos,hidden,{&slot,1},{&start,1},{&count,1});
}
SpeculativeDraftOutput Glm5NextDraftModel::prefill_batch(const at::Tensor& ids,
    const at::Tensor& pos,const at::Tensor& hidden,std::span<const std::int64_t> slots,
    std::span<const std::int64_t> starts,std::span<const std::int32_t> counts,
    const at::Tensor& input_embeds) {
  if (slots.empty() || slots.size()!=starts.size() || slots.size()!=counts.size() ||
      ids.dim()!=1 || pos.sizes()!=ids.sizes() || pos.scalar_type()!=at::kLong || pos.device()!=device_)
    throw std::invalid_argument("GLM draft prefill requires packed request-major tokens/positions");
  ScheduleBatch sb; sb.forward_mode=ForwardMode::EXTEND;
  sb.req_pool_indices.assign(slots.begin(),slots.end());
  sb.extend_seq_lens=std::vector<std::int32_t>(counts.begin(),counts.end());
  sb.extend_prefix_lens=std::vector<std::int32_t>{};
  std::int64_t total=0; std::vector<std::int64_t> selected;
  for (std::size_t i=0;i<slots.size();++i) {
    const auto row=slot_index(slots[i]);
    if (lengths_[row]!=starts[i] || starts[i]<0 || counts[i]<=0 ||
        starts[i]>std::numeric_limits<std::int32_t>::max() || !reserve_sequence(slots[i],starts[i]+counts[i]))
      throw std::invalid_argument("GLM draft prefill is unplaced or discontinuous");
    sb.seq_lens.push_back(starts[i]+counts[i]);
    sb.extend_prefix_lens->push_back(starts[i]);
    total+=counts[i]; selected.push_back(total-1);
  }
  if (total!=ids.numel()) throw std::invalid_argument("GLM draft packed prefill count differs from token rows");
  if (input_embeds.defined() && (input_embeds.sizes()!=hidden.sizes() ||
      input_embeds.scalar_type()!=at::kBFloat16 || input_embeds.device()!=device_))
    throw std::invalid_argument("GLM draft image embeddings must match target hidden rows");
  sb.input_ids.assign(total,0); sb.out_cache_loc.assign(total,0);
  auto b=ForwardBatch::init_new(sb,device_);
  b.input_ids=ids; b.positions=pos;
  const auto last=host_tensor(selected,at::kLong,device_);
  auto spec=std::make_shared<DsaDraftInput>();
  spec->dsa_seed_topk_capture=at::empty(
      {static_cast<std::int64_t>(slots.size()),config_.integer("index_topk")+config_.integer("index_kpool")-1},
      ids.options().dtype(at::kInt));
  spec->dsa_seed_topk_select=last;
  b.spec_info=spec;
  if (input_embeds.defined()) {
    // The worker rotated IDs per request. Reuse target image rows, and look
    // up only the appended vocabulary tails.
    b.input_embeds=eagle_rotate_embeddings(input_embeds,
        std::vector<std::int64_t>(counts.begin(),counts.end()),embed_(ids.index_select(0,last)));
  }
  auto row_per_token=at::repeat_interleave(b.req_pool_indices,b.extend_seq_lens,0,total);
  b.out_cache_loc=requests_->req_to_token().index({row_per_token.to(at::kLong),pos}).to(at::kLong);
  if (!dp_step_) extend_backend_->init_forward_metadata(b);
  auto output=forward(b,ids,hidden,*extend_backend_,{},last);
  topk_last_=spec->dsa_seed_topk_capture;
  for (std::size_t i=0;i<slots.size();++i) lengths_[slots[i]]=starts[i]+counts[i];
  return output;
}

ForwardBatch Glm5NextDraftModel::graph_batch(ForwardMode mode,const at::Tensor& pos,
    const at::Tensor& slots,const at::Tensor& select) const {
  if (!extend_backend_) throw std::logic_error("GLM draft graph before profiled pool binding");
  const bool extend=is_draft_extend_v2(mode);
  const auto n=slots.numel(), width=extend?pool_->descriptor().tail_extra_slots:1;
  if ((!is_decode(mode) && !extend) || slots.dim()!=1 || n<=0 || n>graph_request_capacity_ ||
      (slots.scalar_type()!=at::kInt && slots.scalar_type()!=at::kLong) || slots.device()!=device_ ||
      pos.sizes()!=at::IntArrayRef({n*width}) || pos.scalar_type()!=at::kLong || pos.device()!=device_ ||
      (extend && (!select.defined() || select.sizes()!=at::IntArrayRef({n}) ||
        select.scalar_type()!=at::kLong || select.device()!=device_)))
    throw std::invalid_argument("GLM draft graph input shape, mode or device is unsupported");
  ForwardBatch b;
  b.forward_mode=mode; b.device=device_; b.batch_size=n;
  b.input_ids=at::zeros_like(pos); b.positions=pos;
  b.req_pool_indices=slots.to(at::kLong);
  b.seq_lens=(pos.view({n,width}).select(1,width-1)+1).to(at::kInt);
  // CPU copies describe only capture padding, as in the graph buffers.
  // Full-context tables and all live length arithmetic use device tensors.
  b.req_pool_indices_cpu.assign(n,0); b.seq_lens_cpu.assign(n,width);
  b.can_run_decode_cuda_graph=true;
  auto repeated=at::repeat_interleave(b.req_pool_indices,width,0);
  b.out_cache_loc=requests_->req_to_token().index({repeated,pos}).to(at::kLong);
  if (extend) {
    auto spec = std::make_shared<DsaDraftInput>();
    spec->draft_token_num = width;
    spec->num_accept_tokens = (select.remainder(width) + 1).to(at::kInt);
    b.spec_info = std::move(spec);
  }
  return b;
}
AttentionBackend& Glm5NextDraftModel::draft_attention_backend(std::size_t step,std::size_t drafts) {
  if (!extend_backend_) throw std::logic_error("GLM draft backend before profiled pool binding");
  if (drafts<2 || drafts+1!=static_cast<std::size_t>(pool_->descriptor().tail_extra_slots) || step>=drafts-1)
    throw std::invalid_argument("GLM draft steps differ from reserved speculative width");
  while (decode_backends_.size()<drafts-1) decode_backends_.push_back(make_backend());
  return *decode_backends_[step];
}
AttentionBackend& Glm5NextDraftModel::draft_extend_attention_backend() {
  if (!extend_backend_) throw std::logic_error("GLM draft backend before profiled pool binding");
  return *extend_backend_;
}
SpeculativeDraftOutput Glm5NextDraftModel::decode(const at::Tensor& ids,const at::Tensor& pos,
    const at::Tensor& hidden,std::int64_t slot,bool reuse) {
  slot_index(slot);
  const auto slots=host_tensor(std::vector<std::int32_t>{static_cast<std::int32_t>(slot)},at::kInt,device_);
  const auto state=step_state();
  return decode_graph(ids,pos,hidden,slots,reuse?&state:nullptr);
}
SpeculativeDraftOutput Glm5NextDraftModel::decode_batch(const at::Tensor& ids,const at::Tensor& pos,
    const at::Tensor& hidden,const at::Tensor& slots) { return decode_graph(ids,pos,hidden,slots); }
SpeculativeDraftOutput Glm5NextDraftModel::decode_graph(const at::Tensor& ids,const at::Tensor& pos,
    const at::Tensor& hidden,const at::Tensor& slots,const SpeculativeStepState* reused) {
  auto batch=graph_batch(ForwardMode::DECODE,pos,slots);
  auto& backend=*extend_backend_;
  backend.init_forward_metadata_out_graph(batch);
  if (reused && reused->size()>1) throw std::invalid_argument("GLM draft owns one process-rank carry tensor");
  return forward(batch,ids,hidden,backend,reused && !reused->empty()?reused->front():at::Tensor());
}
at::Tensor Glm5NextDraftModel::draft_graph(const at::Tensor& seed,const at::Tensor& positions,
    const at::Tensor& hidden,const at::Tensor& slots,const SpeculativeStepState& carry,
    std::size_t drafts,std::span<ForwardBatch> batches) {
  const auto n=slots.numel();
  if (drafts<1 || drafts+1!=static_cast<std::size_t>(pool_->descriptor().tail_extra_slots) ||
      batches.size()!=drafts-1 || seed.sizes()!=at::IntArrayRef({n}) ||
      seed.scalar_type()!=at::kLong || seed.device()!=device_ ||
      positions.sizes()!=at::IntArrayRef({static_cast<std::int64_t>(drafts-1)*n}) || carry.size()>1)
    throw std::invalid_argument("GLM draft requires a top-k-one seed and prepared per-step metadata");
  auto chain=at::empty({n,static_cast<std::int64_t>(drafts)},seed.options());
  chain.select(1,0).copy_(seed);
  auto current=seed, states=hidden;
  auto reused=carry.empty()?at::Tensor():carry.front();
  for (std::size_t step=0;step+1<drafts;++step) {
    auto& b=batches[step];
    b.positions=positions.narrow(0,step*n,n);
    auto output=forward(b,current,states,draft_attention_backend(step,drafts),reused);
    // The first iteration's top-k selection is reused across the remaining
    // top-k-one steps when prefill supplied no seed selection.
    if (!reused.defined()) reused=topk_rows_;
    current=output.logits.argmax(-1).to(at::kLong); states=output.hidden_states;
    chain.select(1,step+1).copy_(current);
  }
  return chain.reshape({-1});
}
SpeculativeStepState Glm5NextDraftModel::step_state() const {
  return topk_last_.defined()?SpeculativeStepState{topk_last_}:SpeculativeStepState{};
}
SpeculativeStepState Glm5NextDraftModel::step_state_rows() const {
  return topk_rows_.defined()?SpeculativeStepState{topk_rows_}:SpeculativeStepState{};
}
SpeculativeDraftOutput Glm5NextDraftModel::extend_graph(const at::Tensor& ids,
    const at::Tensor& positions,const at::Tensor& hidden,const at::Tensor& slots,
    const at::Tensor& select,ForwardBatch& batch) {
  if (!is_draft_extend_v2(batch.forward_mode) || batch.batch_size!=slots.numel() ||
      positions.sizes()!=ids.sizes() || select.sizes()!=slots.sizes())
    throw std::invalid_argument("GLM draft extension requires a prepared fixed-width accepted-row batch");
  batch.positions=positions;
  return forward(batch,ids,hidden,draft_extend_attention_backend(),{},select);
}
}  // namespace qvac_grid
