#include "qvac_grid/models/deepseek_v4/deepseek_v4_attn_backend.h"
#include "qvac_grid/model_executor/forward_context.h"
#include "qvac_grid/layers/dp_attention.h"
#include "qvac_grid/layers/logits_processor.h"
#include "qvac_grid/distributed/nccl_group.h"
#include "qvac_grid/models/deepseek_v4/deepseek_v4_executable_model.h"

#include <stdexcept>
#include <utility>

namespace qvac_grid {

void DeepseekV4DSparkExecutableModel::load_weights() {
  if (model_ || !loader_) throw std::logic_error("DSpark weights already loaded or loader missing");
  if (!weights_) throw std::logic_error("DSpark draft weight storage missing");
  model_ = loader_(*weights_);
  loader_ = {};
  if (!model_) throw std::logic_error("DSpark loader returned no model");
}
DeepseekV4ForCausalLMDSpark& DeepseekV4DSparkExecutableModel::model() const {
  if (!model_) throw std::logic_error("DSpark draft weights are not loaded");
  return *model_;
}
void DeepseekV4DSparkExecutableModel::bind_cache(DeepseekV4TokenToKvPool& cache) {
  if (cache_) throw std::logic_error("DSpark cache already bound");
  cache.storage().transfer_dspark_storage(swa_storage_);
  cache_ = &cache;
}
std::vector<DevicePoolInfo> DeepseekV4DSparkExecutableModel::get_device_pool_infos() const {
  if (!cache_) throw std::logic_error("DSpark cache is not bound");
  std::vector<std::int64_t> stages;
  for (std::size_t stage = 0; stage < swa_storage_.size(); ++stage) stages.push_back(stage);
  std::vector<DevicePoolInfo> result;
  result.push_back({"swa", "swa", std::move(stages),
      PagedBufferInfo::from_buffers(swa_storage_, cache_->layout().swa_page_size, "v4", 0)});
  return result;
}
void DeepseekV4DSparkExecutableModel::set_dp_attention(DeepseekV4DpAttention dp_attention) {
  if (dp_ || !dp_attention.tp || !dp_attention.attn_tp || !dp_attention.kernels ||
      dp_attention.config.topology.attn_dp_size() <= 1)
    throw std::invalid_argument("DSpark attention DP requires its groups, kernels and DP > 1");
  dp_ = std::move(dp_attention);
}

ModelRunnerOutput DeepseekV4DSparkExecutableModel::forward(ForwardBatch& batch, std::int64_t splits) {
  // Attention DP: the draft batch is MLP-synchronized
  // and every stage's MoE gathers all shards' rows.
  std::optional<DeepseekV4LayerCall> dp_call;
  if (dp_ && batch.global_num_tokens_cpu) {
    if (!model_ || !batch.dp_padding_mode)
      throw std::logic_error("DSpark attention DP requires an MLP-synchronized batch");
    dp_call.emplace(make_deepseek_v4_dp_layer_call(
        batch, *dp_, [this](at::Tensor& tensor) { reduce_(tensor); }));
  }
  if (batch.forward_mode == ForwardMode::IDLE) {
    // dspark_worker_v2 run_idle_participation: draft attention has no rows,
    // the stages' MoE still joins the DP gather.
    if (splits != 1 || !dp_call)
      throw std::invalid_argument("DSpark IDLE draft requires an attention-DP batch");
    model_->forward_idle(*dp_call);
    ModelRunnerOutput output;
    output.state_updated = true;
    return output;
  }
  if (auto staged_input = std::dynamic_pointer_cast<DeepseekV4DSparkInput>(batch.spec_info)) {
    // The shared DSparkWorker's draft phase: base logits only; the worker
    // runs the Markov steps.
    if (splits != 1 || batch.forward_mode != ForwardMode::TARGET_VERIFY ||
        !staged_input->metadata || !model_ || !cache_)
      throw std::invalid_argument("DSpark draft requires TARGET_VERIFY with staged window metadata");
    ForwardBatch staged = batch;
    auto metadata = std::make_shared<DSV4MetadataInput>();
    metadata->metadata = staged_input->metadata;
    staged.spec_info = std::move(metadata);
    get_attn_backend().init_forward_metadata_out_graph(staged);
    ModelRunnerOutput output;
    output.logits_output.next_token_logits = model_->base_logits(
        batch.input_ids, staged_input->metadata->core, *cache_, staged_input->requests,
        dp_call ? *dp_call : reduce_);
    output.state_updated = true;
    return output;
  }
  if (dp_call) throw std::invalid_argument("DSpark attention DP serves the shared DSparkWorker only");
  auto input = std::dynamic_pointer_cast<DSparkForwardInput>(batch.spec_info);
  if (splits != 1 || batch.forward_mode != ForwardMode::TARGET_VERIFY || !input ||
      !input->metadata || !input->requests || input->requests->empty() || !model_ || !cache_)
    throw std::invalid_argument("DSpark draft requires TARGET_VERIFY with loaded model, cache and typed proposal inputs");
  if (!input->metadata_staged) {
    auto metadata = std::make_shared<DSV4MetadataInput>();
    metadata->metadata = std::make_shared<DSV4BackendMetadata>();
    metadata->metadata->core = *input->metadata;
    ForwardBatch staged = batch;
    staged.spec_info = metadata;
    get_attn_backend().init_forward_metadata_out_graph(staged);
  }
  if (input->temperatures.defined() != input->greedy_mask.defined())
    throw std::invalid_argument("DSpark proposal requires both temperature and greedy mask");
  if (input->temperatures.defined())
    proposal_ = model_->propose_sampled_block(batch.input_ids, *input->metadata, *cache_,
        *input->requests, input->temperatures, input->greedy_mask, reduce_, gather_, input->logits_out);
  else if (input->unpooled)
    proposal_ = model_->propose_greedy_block(batch.input_ids, input->prefix, *input->metadata,
        reduce_, gather_, input->logits_out);
  else
    proposal_ = model_->propose_greedy_block(batch.input_ids, *input->metadata, *cache_,
        *input->requests, reduce_, gather_, input->logits_out);
  ModelRunnerOutput output;
  output.logits_output.hidden_states = proposal_.draft_hidden;
  output.logits_output.next_token_logits = proposal_.corrected_logits;
  output.state_updated = true;
  return output;
}
DSparkProposal DeepseekV4DSparkExecutableModel::propose(ModelRunner& runner,
    const at::Tensor& anchors, const DSV4AttnMetadata& metadata,
    const std::vector<DeepseekV4RequestAllocation>& requests,
    const at::Tensor& temperatures, const at::Tensor& greedy_mask,
    const at::Tensor& logits_out, bool metadata_staged, bool unpooled, std::int64_t prefix) {
  auto input = std::make_shared<DSparkForwardInput>();
  input->metadata = &metadata; input->requests = &requests;
  input->temperatures = temperatures; input->greedy_mask = greedy_mask;
  input->logits_out = logits_out; input->metadata_staged = metadata_staged;
  input->unpooled = unpooled; input->prefix = prefix;
  ForwardBatch batch;
  batch.forward_mode = ForwardMode::TARGET_VERIFY;
  batch.batch_size = metadata.batch_size;
  batch.input_ids = anchors;
  batch.device = anchors.device();
  batch.spec_info = std::move(input);
  batch.forward_metadata_ready = true;
  (void)runner.forward_prepared(batch);
  return proposal_;
}

DeepseekV4ExecutableModel::DeepseekV4ExecutableModel(
    Loader load,
    std::int64_t vocab_size,
    DeepseekV4ForCausalLM::AllReduce all_reduce,
    DeepseekV4ForCausalLM::AllGather all_gather,
    std::int64_t layer_limit)
    : load_(std::move(load)),
      vocab_size_(vocab_size),
      all_reduce_(std::move(all_reduce)),
      all_gather_(std::move(all_gather)),
      layer_limit_(layer_limit) {
  if (!load_) throw std::invalid_argument("the DeepSeek adapter requires a target loader");
}

void DeepseekV4ExecutableModel::set_dp_attention(DpAttention dp_attention) {
  if (dp_ || !dp_attention.tp || !dp_attention.attn_tp || !dp_attention.kernels ||
      dp_attention.config.topology.attn_dp_size() <= 1)
    throw std::invalid_argument("DeepSeek attention DP requires its groups, kernels and DP > 1");
  dp_ = std::move(dp_attention);
}

DeepseekV4LayerCall DeepseekV4ExecutableModel::dp_layer_call(ForwardBatch& batch) const {
  if (!dp_) throw std::logic_error("DeepSeek attention DP requires an MLP-synchronized batch");
  return make_deepseek_v4_dp_layer_call(batch, *dp_,
                                        [this](at::Tensor& tensor) { all_reduce_(tensor); });
}

void DeepseekV4ExecutableModel::load_weights() {
  if (model_) throw std::logic_error("DeepSeek target weights are already loaded");
  model_ = &load_();
}

void DeepseekV4ExecutableModel::bind_cache(std::unique_ptr<DeepseekV4TokenToKvPool> cache,
                                           DeepseekV4ForCausalLMDSpark* draft) {
  if (!model_ || owned_cache_ || !cache)
    throw std::logic_error("the DeepSeek adapter binds one page pool, after loading");
  owned_cache_ = std::move(cache);
  cache_ = owned_cache_.get();
  draft_ = draft;
}

void DeepseekV4ExecutableModel::alloc_memory_pool() {
  if (!owned_cache_)
    throw std::logic_error("the DeepSeek adapter requires a page pool");
}

ModelRunnerOutput DeepseekV4ExecutableModel::forward(
    ForwardBatch& batch, std::int64_t split_forward_count) {
  if (split_forward_count != 1 && layer_limit_ == 0) {
    throw std::invalid_argument(
        "pipeline-parallel layer range is not configured");
  }
  if (auto staged_input = std::dynamic_pointer_cast<DeepseekV4DSparkInput>(batch.spec_info)) {
    // The shared DSparkWorker's verify phase: every window's gathered logits
    // and the DSpark target hidden states for the draft injection.
    if (split_forward_count != 1 || batch.forward_mode != ForwardMode::TARGET_VERIFY ||
        !staged_input->metadata)
      throw std::invalid_argument("DeepSeek DSpark verify requires staged window metadata");
    ForwardBatch staged = batch;
    auto metadata = std::make_shared<DSV4MetadataInput>();
    metadata->metadata = staged_input->metadata;
    staged.spec_info = std::move(metadata);
    get_attn_backend().init_forward_metadata_out_graph(staged);
    // Attention DP: the MLP-synchronized window (padding rows read and write
    // the sink) and DP logits on the LM head's group.
    std::optional<DeepseekV4LayerCall> dp_call;
    if (dp_ && batch.global_num_tokens_cpu) dp_call.emplace(dp_layer_call(batch));
    last_output_ = model_->forward_target_verify(
        batch.input_ids, staged_input->metadata->core, dp_call ? *dp_call : all_reduce_,
        *cache_, staged_input->requests);
    ModelRunnerOutput output;
    if (dp_call) {
      const LogitsMetadata logits_metadata = LogitsMetadata::from_forward_batch(batch);
      output.logits_output.next_token_logits =
          model_->logits(last_output_.hidden_states, all_gather_, &logits_metadata);
    } else {
      output.logits_output.next_token_logits = model_->logits(last_output_.hidden_states, all_gather_);
    }
    output.logits_output.hidden_states = last_output_.dspark_target_hidden;
    output.state_updated = true;
    return output;
  }
  // Attention DP (an MLP-synchronized batch): the layers' transports carry
  // this forward's DP rows; attention and mHC run on the real local rows, the
  // MLP-sync padding exists only in the MoE transport, and an empty shard
  // still enters every MoE and logits gather.
  std::optional<DeepseekV4LayerCall> dp_call;
  at::Tensor input_ids = batch.input_ids, positions = batch.positions;
  std::int64_t real_rows = batch.input_ids.defined() ? batch.input_ids.size(0) : 0;
  if (dp_ && batch.global_num_tokens_cpu) {
    if (!batch.original_num_tokens)
      throw std::logic_error("DeepSeek attention DP requires an MLP-synchronized batch");
    real_rows = *batch.original_num_tokens;
    dp_call.emplace(dp_layer_call(batch));
    input_ids = input_ids.narrow(0, 0, real_rows);
    positions = positions.narrow(0, 0, real_rows);
    if (real_rows == 0) {
      model_->forward_idle(*dp_call);
      ModelRunnerOutput idle;
      idle.state_updated = true;
      LogitsMetadata logits_metadata = LogitsMetadata::from_forward_batch(batch);
      idle.logits_output.next_token_logits = model_->logits(
          at::empty({0, model_->hidden_size()}, model_->hidden_options()), all_gather_,
          &logits_metadata);
      return idle;
    }
  }
  const DeepseekV4LayerCall& call = dp_call ? *dp_call : all_reduce_;
  if (requests_ == nullptr || requests_->empty()) {
    throw std::invalid_argument("DeepSeek forward has no bound requests");
  }
  const auto* attention_input = dynamic_cast<const DSV4MetadataInput*>(batch.spec_info.get());
  const auto* metadata = attention_input && attention_input->metadata
      ? &attention_input->metadata->core : nullptr;
  if (metadata && !batch.forward_metadata_ready) get_attn_backend().init_forward_metadata_out_graph(batch);
  ModelRunnerOutput result;
  result.state_updated = true;
  // ModelRunner chose a captured breakable prefill bucket (EXTEND, or MIXED
  // whose rows are all prefill rows); never under attention DP.
  const std::int64_t prefill_graph_tokens = batch.prefill_cuda_graph_num_tokens;
  if (prefill_graph_tokens > 0 && dp_call)
    throw std::logic_error("DeepSeek breakable prefill graphs do not serve attention DP");
  switch (batch.forward_mode) {
    case ForwardMode::EXTEND:
    case ForwardMode::SPLIT_PREFILL:
      if (row_lengths_ != nullptr) {
        // Several requests' EXTEND spans packed into one forward, as one
        // EXTEND ForwardBatch.
        if (batch.forward_mode != ForwardMode::EXTEND ||
            num_prefill_reqs_ != requests_->size()) {
          throw std::invalid_argument("DeepSeek packed extend has non-prefill rows");
        }
        last_output_ = prefill_graph_tokens > 0
            ? run_prefill_graph(input_ids, positions, prefill_graph_tokens)
            : model_->forward_mixed(
                  input_ids, positions, call, *cache_, *requests_,
                  *row_lengths_, num_prefill_reqs_);
        break;
      }
      if (requests_->size() != 1) {
        throw std::invalid_argument("DeepSeek extend without row lengths is one request");
      }
      last_output_ = prefill_graph_tokens > 0
          ? run_prefill_graph(input_ids, positions, prefill_graph_tokens)
          : model_->forward_prefill(
                input_ids, positions, call, *cache_,
                requests_->front());
      break;
    case ForwardMode::DECODE:
      last_output_ = model_->forward_decode(
          input_ids, positions, call, *cache_,
          *requests_);
      if (batch_logits_) {
        if (draft_)
          for (std::size_t row = 0; row < requests_->size(); ++row)
            draft_->inject_target_hidden(
                last_output_.dspark_target_hidden.narrow(0, row, 1),
                batch.positions.narrow(0, row, 1), *cache_, (*requests_)[row]);
        if (dp_call) {
          const LogitsMetadata logits_metadata = LogitsMetadata::from_forward_batch(batch);
          result.logits_output.next_token_logits =
              model_->logits(last_output_.hidden_states, all_gather_, &logits_metadata);
        } else {
          result.logits_output.next_token_logits =
              model_->logits(last_output_.hidden_states, all_gather_);
        }
      }
      break;
    case ForwardMode::MIXED:
      if (row_lengths_ == nullptr) {
        throw std::invalid_argument("DeepSeek mixed forward has no row lengths");
      }
      if (prefill_graph_tokens > 0 && num_prefill_reqs_ != requests_->size())
        throw std::logic_error("DeepSeek prefill graph MIXED batch has decode rows");
      last_output_ = prefill_graph_tokens > 0
          ? run_prefill_graph(input_ids, positions, prefill_graph_tokens)
          : model_->forward_mixed(
                input_ids, positions, call, *cache_, *requests_,
                *row_lengths_, num_prefill_reqs_);
      break;
    case ForwardMode::TARGET_VERIFY:
      if (metadata == nullptr) {
        throw std::invalid_argument("DeepSeek target verify has no metadata");
      }
      last_output_ = model_->forward_target_verify(
          input_ids, *metadata, call, *cache_, *requests_);
      break;
    default:
      throw std::invalid_argument("DeepSeek adapter does not serve this mode");
  }
  if (batch_logits_ && (batch.forward_mode == ForwardMode::EXTEND ||
                        batch.forward_mode == ForwardMode::MIXED)) {
    // Every row's target hidden states feed the DSpark draft; MIXED's
    // trailing decode rows have extend length one. Both modes prune to each
    // row's last token, with one LM head and TP gather.
    if (draft_) {
      if (row_lengths_ == nullptr) {
        // The real rows' positions (MLP-synchronized padding excluded).
        draft_->inject_target_hidden(last_output_.dspark_target_hidden, positions,
                                     *cache_, requests_->front());
      } else {
        std::int64_t offset = 0;
        for (std::size_t row = 0; row < requests_->size(); ++row) {
          const auto length = (*row_lengths_)[row];
          draft_->inject_target_hidden(
              last_output_.dspark_target_hidden.narrow(0, offset, length),
              batch.positions.narrow(0, offset, length), *cache_, (*requests_)[row]);
          offset += length;
        }
      }
    }
    LogitsMetadata logits_metadata = dp_call ? LogitsMetadata::from_forward_batch(batch)
                                             : LogitsMetadata{};
    logits_metadata.forward_mode = ForwardMode::EXTEND;
    logits_metadata.extend_seq_lens = batch.extend_seq_lens;
    result.logits_output.next_token_logits =
        model_->logits(last_output_.hidden_states, all_gather_, &logits_metadata);
  }
  result.logits_output.hidden_states = last_output_.hidden_states;
  return result;
}

ModelRunnerOutput DeepseekV4ExecutableModel::run_batch(
    ModelRunner& runner, ForwardBatch& batch,
    const std::vector<DeepseekV4RequestAllocation>& requests,
    const std::vector<std::int64_t>* row_lengths) {
  if (row_lengths != nullptr && row_lengths->size() != requests.size())
    throw std::invalid_argument("DeepSeek packed batch row lengths differ from its requests");
  requests_ = &requests;
  row_lengths_ = row_lengths;
  num_prefill_reqs_ = static_cast<std::size_t>(batch.num_prefill_reqs);
  batch_logits_ = true;
  const auto unbind = [this] {
    requests_ = nullptr;
    row_lengths_ = nullptr;
    num_prefill_reqs_ = 0;
    batch_logits_ = false;
  };
  try {
    auto result = runner.forward(batch);
    unbind();
    return result;
  } catch (...) {
    unbind();
    throw;
  }
}

DeepseekV4ModelOutput DeepseekV4ExecutableModel::run(
    ModelRunner& runner,
    ForwardMode mode,
    const at::Tensor& input_ids,
    const at::Tensor& positions,
    const std::vector<DeepseekV4RequestAllocation>& requests,
    const DSV4AttnMetadata* metadata,
    const std::vector<std::int64_t>* row_lengths,
    std::size_t num_prefill_reqs,
    std::int64_t split_forward_count, bool metadata_staged) {
  requests_ = &requests;
  row_lengths_ = row_lengths;
  num_prefill_reqs_ = num_prefill_reqs;
  ForwardBatch batch;
  if (metadata) {
    auto input = std::make_shared<DSV4MetadataInput>();
    input->metadata = std::make_shared<DSV4BackendMetadata>();
    input->metadata->core = *metadata;
    batch.spec_info = std::move(input);
  }
  batch.forward_mode = mode;
  batch.batch_size = static_cast<std::int64_t>(requests.size());
  batch.num_prefill_reqs = static_cast<std::int64_t>(num_prefill_reqs);
  batch.input_ids = input_ids;
  batch.positions = positions;
  if (input_ids.defined()) batch.device = input_ids.device();
  if (metadata && mode == ForwardMode::TARGET_VERIFY) {
    if (!metadata_staged) {
      ForwardContextScope context({*runner.attention_backend()});
      get_attn_backend().init_forward_metadata_out_graph(batch);
    }
    batch.forward_metadata_ready = true;
    (void)runner.forward_prepared(batch);
  } else {
    (void)runner.forward(batch, split_forward_count);
  }
  requests_ = nullptr;
  row_lengths_ = nullptr;
  return last_output_;
}

}  // namespace qvac_grid
