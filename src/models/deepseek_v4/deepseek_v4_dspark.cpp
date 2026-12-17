#include "qvac_grid/models/deepseek_v4/deepseek_v4_dspark.h"
#include "qvac_grid/layers/norm/rms_norm.h"

#include "qvac_grid/layers/quantization/fp8.h"

#include <ATen/Functions.h>

#include <algorithm>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace qvac_grid {

std::int64_t dspark_draft_query_tokens(
    const DeepseekV4ModelConfig& config) noexcept {
  // query_token_num = gamma if sample_from_anchor else gamma + 1.
  return config.dspark_sample_from_anchor ? config.dspark_block_size
                                          : config.dspark_block_size + 1;
}

DSV4AttnMetadata dspark_draft_query_metadata(
    const DSV4AttnMetadata& verify_metadata, std::int64_t query_tokens) {
  const std::int64_t batch = verify_metadata.batch_size;
  const std::int64_t window = verify_metadata.block_size;
  if (batch <= 0 || window <= 0 || query_tokens <= 0 ||
      query_tokens > window ||
      verify_metadata.graph_bucket != batch * window) {
    throw std::invalid_argument("invalid DSpark verify-window metadata");
  }
  if (query_tokens == window) return verify_metadata;
  // Keep the leading query_token_num rows (positions and cache locations) of
  // every request's verify block.  Per-token tensors are laid out
  // [batch * window, ...] request-major (make_dsv4_attn_metadata_batch).
  const auto rows = [&](const at::Tensor& tensor) {
    if (!tensor.defined() || tensor.dim() == 0 ||
        tensor.size(0) != batch * window) {
      return tensor;
    }
    std::vector<std::int64_t> shape(tensor.sizes().begin(),
                                    tensor.sizes().end());
    std::vector<std::int64_t> split{batch, window};
    split.insert(split.end(), shape.begin() + 1, shape.end());
    shape.front() = batch * query_tokens;
    return tensor.view(split).narrow(1, 0, query_tokens).reshape(shape)
        .contiguous();
  };
  DSV4AttnMetadata draft;
  draft.page_size = verify_metadata.page_size;
  draft.batch_size = batch;
  draft.block_size = query_tokens;
  draft.graph_bucket = batch * query_tokens;
  draft.c4_phase = verify_metadata.c4_phase;
  draft.c128_graph_regime = verify_metadata.c128_graph_regime;
  draft.prefix_lens = verify_metadata.prefix_lens;
  draft.request_slots = rows(verify_metadata.request_slots);
  draft.positions_causal = rows(verify_metadata.positions_causal);
  draft.seq_lens_causal = rows(verify_metadata.seq_lens_causal);
  draft.raw_out_loc = rows(verify_metadata.raw_out_loc);
  draft.page_table = rows(verify_metadata.page_table);
  draft.swa_out_cache_loc = rows(verify_metadata.swa_out_cache_loc);
  draft.swa_page_indices = rows(verify_metadata.swa_page_indices);
  draft.swa_topk_lengths = rows(verify_metadata.swa_topk_lengths);
  draft.c4_out_loc = rows(verify_metadata.c4_out_loc);
  draft.c4_positions = rows(verify_metadata.c4_positions);
  draft.c4_topk_lengths_raw = rows(verify_metadata.c4_topk_lengths_raw);
  draft.c4_topk_lengths_clamp1 = rows(verify_metadata.c4_topk_lengths_clamp1);
  draft.c4_sparse_topk_lengths = rows(verify_metadata.c4_sparse_topk_lengths);
  draft.c4_boundary_rows = verify_metadata.c4_boundary_rows;
  draft.c4_boundary_slots = verify_metadata.c4_boundary_slots;
  draft.c4_boundary_locations = verify_metadata.c4_boundary_locations;
  draft.c128_out_loc = rows(verify_metadata.c128_out_loc);
  draft.c128_positions = rows(verify_metadata.c128_positions);
  draft.c128_topk_lengths_raw = rows(verify_metadata.c128_topk_lengths_raw);
  draft.c128_page_indices = rows(verify_metadata.c128_page_indices);
  draft.c128_topk_lengths_clamp1 =
      rows(verify_metadata.c128_topk_lengths_clamp1);
  // The FlashMLA schedule and paged plans are per forward and per row
  // count; the draft forward records its own (refresh_dsv4_attn_metadata
  // semantics), never the verify window's.
  return draft;
}

std::int64_t dspark_draft_noise_key(std::uint64_t random_seed) noexcept {
  constexpr std::uint64_t kDraftNoiseDomain = 0x2D2A9C317E44B1F3ULL;
  return static_cast<std::int64_t>((random_seed ^ kDraftNoiseDomain) &
                                   0x7FFFFFFFFFFFFFFFULL);
}

at::Tensor dspark_markov_step_bias(const at::Tensor& markov_w1,
                                   const at::Tensor& local_markov_w2,
                                   const at::Tensor& previous_tokens) {
  // get_prev_embeddings gives the bf16 markov_w1 rows; F.linear with the
  // local bf16 markov_w2 keeps the bias in bf16 (the step add upcasts it).
  const at::Tensor latent = markov_w1.index_select(
      0, previous_tokens.to(at::kLong)).to(at::kBFloat16);
  return at::linear(latent, local_markov_w2);
}

std::pair<at::Tensor, at::Tensor> dspark_draft_markov_block(
    const DeepseekAotOps& ops, const DSparkMarkovShard& shard,
    const std::function<at::Tensor(const at::Tensor&)>& step_bias,
    const at::Tensor& base_local_logits, std::int64_t gamma,
    const at::Tensor& anchor_tokens, const at::Tensor& step_temperatures,
    const DSparkDraftNoise& noise, at::Tensor logits_out,
    const DeepseekV4ForCausalLM::AllReduce& all_reduce,
    const DeepseekV4ForCausalLM::AllGather& all_gather) {
  const std::int64_t batch = anchor_tokens.numel();
  const std::int64_t local_vocab = base_local_logits.dim() == 2
      ? base_local_logits.size(1) : 0;
  if (batch <= 0 || gamma <= 0 || !step_bias ||
      base_local_logits.dim() != 2 ||
      base_local_logits.size(0) != batch * gamma ||
      local_vocab * shard.world_size != shard.vocab_size ||
      shard.vocab_start != shard.rank * local_vocab ||
      !base_local_logits.is_contiguous() ||
      step_temperatures.scalar_type() != at::kFloat ||
      step_temperatures.dim() != 1 || step_temperatures.size(0) != batch ||
      !step_temperatures.is_contiguous() || !noise.offset.defined() ||
      (shard.world_size > 1 && (!all_reduce || !all_gather))) {
    throw std::invalid_argument("invalid DSpark Markov block");
  }
  // step_logits_width: the kept step logits span the whole vocabulary,
  // gathered over the shards (sharded_accept is off on CUDA).
  if (!logits_out.defined()) {
    logits_out = at::empty({batch, gamma, shard.vocab_size},
                           base_local_logits.options().dtype(at::kFloat));
  } else if (logits_out.sizes() !=
                 at::IntArrayRef({batch, gamma, shard.vocab_size}) ||
             logits_out.scalar_type() != at::kFloat ||
             logits_out.stride(2) != 1) {
    throw std::invalid_argument("invalid DSpark step-logits buffer");
  }
  const at::Tensor base = base_local_logits.view({batch, gamma, local_vocab});
  at::Tensor previous = anchor_tokens.to(at::kLong).view({batch});
  std::vector<at::Tensor> tokens;
  tokens.reserve(gamma);
  for (std::int64_t step = 0; step < gamma; ++step) {
    DeepseekAotOps::MarkovSampleStepArgs args;
    args.base_logits = base.select(1, step);
    args.bias = step_bias(previous);
    args.temperatures = step_temperatures;
    args.key = noise.key;
    args.offset = noise.offset;
    args.step = step;
    // The head's step logits dtype: float32.
    args.step_dtype = at::kFloat;
    args.logits_out = logits_out.select(1, step);
    // Rows sample at their temperatures whenever the step logits are kept.
    args.has_sampled_rows = true;
    if (shard.world_size > 1) {
      // The rank's slice [start, start + width) and the NCCL vocabulary
      // gather (the NVLink gather is DeepSeek-V4.1 only).
      args.vocab_start = shard.vocab_start;
      args.gather_logits = all_gather;
    }
    at::Tensor next = ops.markov_sample_step(args);
    if (shard.world_size > 1) {
      // tp_sync.sync(SpecTpSyncSite.DSPARK_DRAFT): rank 0's tokens.
      if (shard.rank != 0) next.zero_();
      all_reduce(next);
    }
    tokens.push_back(next);
    previous = std::move(next);
  }
  noise.offset.add_(1);
  return {at::stack(tokens, 1), std::move(logits_out)};
}

DSparkV4MarkovHead::DSparkV4MarkovHead(
    const DeepseekV4Weights& weights,
    const DeepseekV4ModelConfig& config,
    DeepseekAotOps& ops,
    std::int64_t tensor_parallel_rank,
    std::int64_t tensor_parallel_size)
    : w1_(&weights.tensor("markov_head.markov_w1.weight")),
      ops_(&ops),
      gamma_(config.dspark_block_size) {
  const at::Tensor& w2 = weights.tensor("markov_head.markov_w2.weight");
  const std::int64_t local_vocab = config.vocab_size / tensor_parallel_size;
  shard_ = {.vocab_size = config.vocab_size,
            .vocab_start = tensor_parallel_rank * local_vocab,
            .rank = tensor_parallel_rank,
            .world_size = tensor_parallel_size};
  if (w1_->sizes() != at::IntArrayRef(
          {config.vocab_size, config.dspark_markov_rank}) ||
      w2.sizes() != at::IntArrayRef(
          {config.vocab_size, config.dspark_markov_rank}) ||
      gamma_ <= 0 || local_vocab * tensor_parallel_size != config.vocab_size ||
      shard_.vocab_start % 4 != 0) {
    throw std::runtime_error("invalid DSpark Markov-head checkpoint ABI");
  }
  // configure_tp_shard (SGLANG_DSPARK_OPT_MARKOV_W2_TP_SHARD) keeps this
  // rank's lm_head vocabulary rows of markov_w2, a bf16 nn.Linear
  // (SGLANG_DSPARK_OPT_MARKOV_W2_BF16).
  local_w2_ = w2.narrow(0, shard_.vocab_start, local_vocab)
                  .to(at::kBFloat16).contiguous();
}

at::Tensor DSparkV4MarkovHead::step_bias(
    const at::Tensor& previous_tokens) const {
  return dspark_markov_step_bias(*w1_, local_w2_, previous_tokens);
}

std::pair<at::Tensor, at::Tensor> DSparkV4MarkovHead::draft_markov_block(
    const at::Tensor& base_local_logits, const at::Tensor& anchor_tokens,
    const at::Tensor& step_temperatures, const DSparkDraftNoise& noise,
    at::Tensor logits_out,
    const DeepseekV4ForCausalLM::AllReduce& all_reduce,
    const DeepseekV4ForCausalLM::AllGather& all_gather) const {
  return dspark_draft_markov_block(
      *ops_, shard_,
      [this](const at::Tensor& previous) { return step_bias(previous); },
      base_local_logits, gamma_, anchor_tokens, step_temperatures, noise,
      std::move(logits_out), all_reduce, all_gather);
}

at::Tensor DSparkV4MarkovHead::previous_embeddings(
    const at::Tensor& token_ids) const {
  return w1_->index_select(0, token_ids.to(at::kLong)).to(at::kBFloat16);
}

DSparkV4Stage::DSparkV4Stage(
    DeepseekV4Weights& weights,
    const DeepseekV4ModelConfig& config,
    DeepseekAotOps& ops,
    DeepGemmAot& deep_gemm,
    FlashMlaAot& flash_mla,
    std::int64_t stage_id,
    std::int64_t tensor_parallel_rank,
    std::int64_t tensor_parallel_size,
    at::Tensor shared_freqs) {
  if (stage_id < 0 || stage_id >=
          static_cast<std::int64_t>(config.dspark_target_layer_ids.size())) {
    throw std::invalid_argument("invalid DSpark stage id");
  }
  layer_ = std::make_unique<DeepseekV4DecoderLayer>(
      weights, config, ops, deep_gemm, flash_mla,
      "stages." + std::to_string(stage_id), stage_id,
      tensor_parallel_rank, tensor_parallel_size,
      // DSparkV4StageMixin: boundary_mhc_fusions=False (and no cross-layer
      // fusion, which native does not run for the stages either).
      /*boundary_mhc_fusions=*/false, std::move(shared_freqs));
}

at::Tensor DSparkV4Stage::forward_one(
    const at::Tensor& residual,
    const at::Tensor& input_ids,
    const at::Tensor& positions,
    const DeepseekV4ForCausalLM::AllReduce& all_reduce) const {
  return layer_->forward_decode(residual, input_ids, positions, all_reduce);
}

void DSparkV4Stage::forward_idle(
    const DeepseekV4ForCausalLM::AllReduce& call) const {
  // Attention contributes zeros on IDLE; only the MoE gathers.
  layer_->forward_idle(call);
}

at::Tensor DSparkV4Stage::forward_block(
    const at::Tensor& residual, const at::Tensor& input_ids,
    const DSV4AttnMetadata& metadata,
    const DeepseekV4ForCausalLM::AllReduce& all_reduce) const {
  return layer_->forward_dspark_block(
      residual, input_ids, metadata, all_reduce);
}

at::Tensor DSparkV4Stage::forward_block(
    const at::Tensor& residual, const at::Tensor& input_ids,
    const DSV4AttnMetadata& metadata,
    const DeepseekV4ForCausalLM::AllReduce& all_reduce,
    DeepseekV4TokenToKvPool& cache,
    const std::vector<DeepseekV4RequestAllocation>& requests) const {
  return layer_->forward_dspark_block(
      residual, input_ids, metadata, all_reduce, cache, requests);
}

void DSparkV4Stage::inject_target_hidden(
    const at::Tensor& hidden, const at::Tensor& positions) const {
  layer_->inject_target_hidden(hidden, positions);
}

void DSparkV4Stage::inject_target_hidden(
    const at::Tensor& hidden, const at::Tensor& positions,
    DeepseekV4TokenToKvPool& cache,
    const DeepseekV4RequestAllocation& request) const {
  layer_->inject_target_hidden(hidden, positions, cache, request);
}

void DSparkV4Stage::inject_target_hidden_graph(
    const at::Tensor& hidden, const at::Tensor& positions,
    const at::Tensor& commit_lens) const {
  layer_->inject_target_hidden_graph(hidden, positions, commit_lens);
}

void DSparkV4Stage::inject_target_hidden_graph(
    const at::Tensor& hidden, const DSV4AttnMetadata& metadata,
    const at::Tensor& commit_lens, DeepseekV4TokenToKvPool& cache,
    const std::vector<DeepseekV4RequestAllocation>& requests) const {
  layer_->inject_target_hidden_graph(
      hidden, metadata, commit_lens, cache, requests);
}

void DSparkV4Stage::inject_target_kv_graph(
    const at::Tensor& kv, const DSV4AttnMetadata& metadata,
    const at::Tensor& commit_lens, DeepseekV4TokenToKvPool& cache,
    const std::vector<DeepseekV4RequestAllocation>& requests) const {
  layer_->inject_target_kv_graph(
      kv, metadata, commit_lens, cache, requests);
}

void DSparkV4Stage::reserve_cache(std::int64_t max_total_tokens) const {
  layer_->reserve_single_request_cache(max_total_tokens);
}

void DSparkV4Stage::truncate_cache(std::int64_t sequence_length) const {
  layer_->truncate_single_request_cache(sequence_length);
}

void DSparkV4Stage::set_cache_length(std::int64_t sequence_length) const {
  layer_->set_single_request_cache_length(sequence_length);
}

const at::Tensor& DSparkV4Stage::freqs_real() const noexcept {
  return layer_->freqs_real();
}

DeepseekV4ForCausalLMDSpark::DeepseekV4ForCausalLMDSpark(
    DeepseekV4Weights& weights,
    const DeepseekV4ModelConfig& config,
    DeepseekAotOps& ops,
    DeepGemmAot& deep_gemm,
    FlashMlaAot& flash_mla,
    std::int64_t tensor_parallel_rank,
    std::int64_t tensor_parallel_size,
    std::uint64_t random_seed)
    : config_(&config), ops_(&ops), deep_gemm_(&deep_gemm),
      rank_(tensor_parallel_rank),
      world_size_(tensor_parallel_size) {
  config.validate_tensor_parallel(world_size_);
  // Under attention DP the embedding is replicated and the LM head moves to
  // attention TP with --enable-dp-lm-head.
  const DeepseekV4AttentionParallel& attention = weights.attention_parallel();
  dp_attention_ = attention.dp_attention();
  VocabParallelOptions vocab_options{.prefix = "model.embed_tokens",
      .device = weights.device(), .tp_group = {rank_, world_size_},
      .kernels = &deep_gemm.kernels(), .enable_tp = !dp_attention_};
  embedding_ = std::make_unique<VocabParallelEmbedding>(config.vocab_size, config.hidden_size, vocab_options);
  vocab_options.prefix = "lm_head";
  vocab_options.enable_tp = true;
  vocab_options.use_attn_tp_group = attention.enable_dp_lm_head;
  if (attention.enable_dp_lm_head)
    vocab_options.attn_tp_group = LinearParallelGroup{weights.attention_tp_rank(),
                                                      weights.attention_tp_size()};
  lm_head_ = std::make_unique<ParallelLMHead>(config.vocab_size, config.hidden_size, vocab_options);
  // DeepseekV4Weights owns these pre-sharded tensors; target and DSpark
  // share storage.
  if (embedding_->param("weight").data.sizes() != weights.tensor("model.embed_tokens.weight").sizes() ||
      lm_head_->param("weight").data.sizes() != weights.tensor("lm_head.weight").sizes())
    throw std::runtime_error("DeepSeek pre-sharded vocabulary does not match shared padded partitions");
  embedding_->param("weight").data = weights.tensor("model.embed_tokens.weight");
  lm_head_->param("weight").data = weights.tensor("lm_head.weight");
  embedding_->process_weights_after_loading();
  lm_head_->process_weights_after_loading();
  // DSparkV4StageMixin: stage 0's main_proj (ReplicatedLinear).
  main_projection_ = std::make_unique<ReplicatedLinear>(
      config.hidden_size *
          static_cast<std::int64_t>(config.dspark_target_layer_ids.size()),
      config.hidden_size,
      deepseek_v4_linear_options(weights, deep_gemm.kernels(),
                                 "stages.0.main_proj"));
  deepseek_v4_load_linear(*main_projection_, weights, {"stages.0.main_proj"});
  main_norm_ = weights.tensor("stages.0.main_norm.weight")
                   .to(at::kBFloat16).contiguous();
  const std::int64_t last =
      static_cast<std::int64_t>(config.dspark_target_layer_ids.size()) - 1;
  const std::string last_prefix = "stages." + std::to_string(last);
  hc_head_fn_ = &weights.tensor(last_prefix + ".hc_head_fn");
  hc_head_base_ = &weights.tensor(last_prefix + ".hc_head_base");
  hc_head_scale_ = &weights.tensor(last_prefix + ".hc_head_scale");
  final_norm_ = &weights.tensor(last_prefix + ".norm.weight");
  confidence_weight_ = &weights.tensor("confidence_head.proj.weight");
  if (main_norm_.numel() != config.hidden_size ||
      final_norm_->numel() != config.hidden_size) {
    throw std::runtime_error("invalid DSpark model-boundary checkpoint ABI");
  }
  at::Tensor shared_freqs;
  stages_.reserve(config.dspark_target_layer_ids.size());
  for (std::int64_t stage = 0; stage <= last; ++stage) {
    auto value = std::make_unique<DSparkV4Stage>(
        weights, config, ops, deep_gemm, flash_mla, stage,
        rank_, world_size_, shared_freqs);
    if (!shared_freqs.defined()) shared_freqs = value->freqs_real();
    stages_.push_back(std::move(value));
  }
  // CommitKvProj stacks the stages' block-FP8 wkv linears once and runs
  // stage 0's quant_method.w8a8_block_fp8_linear on the stack: one DeepGEMM
  // call during target-state commit.
  std::vector<at::Tensor> wkv_weights;
  std::vector<at::Tensor> wkv_scales;
  wkv_weights.reserve(stages_.size());
  wkv_scales.reserve(stages_.size());
  for (const auto& stage : stages_) {
    const ReplicatedLinear& wkv = stage->wkv();
    // Block-quantized FP8 rows, whole blocks.
    const auto block = wkv.quant_config()
                           ? wkv.quant_config()->weight_block_size()
                           : std::nullopt;
    if (!dynamic_cast<const Fp8LinearMethod*>(&wkv.quant_method()) || !block ||
        wkv.param("weight").data.size(0) % (*block)[0] != 0) {
      throw std::runtime_error(
          "DSpark CommitKvProj supports block-FP8 wkv only (needed for " +
          wkv.prefix() + ")");
    }
    const at::Tensor& weight = wkv.param("weight").data;
    if (stage == stages_.front()) commit_kv_width_ = weight.size(0);
    if (weight.size(0) != commit_kv_width_) {
      throw std::runtime_error("inconsistent DSpark packed WKV dimensions");
    }
    wkv_weights.push_back(weight);
    wkv_scales.push_back(wkv.param("weight_scale_inv").data);
  }
  commit_wkv_weight_ = at::cat(wkv_weights, 0).contiguous();
  // The stacked scales are kept MN-major (contiguous after transposing), and
  // the GEMM reads them in that layout.
  commit_wkv_scale_ = at::cat(wkv_scales, 0);
  if (commit_wkv_scale_.dim() >= 2 && commit_wkv_scale_.stride(-2) != 1)
    commit_wkv_scale_ = commit_wkv_scale_.transpose(-2, -1).contiguous().transpose(-2, -1);
  // markov_w2 follows the LM head's group.
  markov_ = attention.enable_dp_lm_head
      ? std::make_unique<DSparkV4MarkovHead>(weights, config, ops, weights.attention_tp_rank(),
                                             weights.attention_tp_size())
      : std::make_unique<DSparkV4MarkovHead>(weights, config, ops, rank_, world_size_);
  // The draft noise: the seed's key and a zero int64 offset on the draft
  // device.
  noise_.key = dspark_draft_noise_key(random_seed);
  noise_.offset = at::zeros(
      {1}, embedding_->param("weight").data.options().dtype(at::kLong));
}

void DeepseekV4ForCausalLMDSpark::set_draft_noise_offset(
    std::int64_t offset) const {
  noise_.offset.fill_(offset);
}

void DeepseekV4ForCausalLMDSpark::reserve_graph_step_logits(
    std::int64_t max_batch_size) {
  if (max_batch_size <= 0) {
    throw std::invalid_argument("invalid DSpark graph step-logits rows");
  }
  if (graph_step_logits_.defined()) {
    // Captured draft graphs keep the buffer's address.
    if (graph_step_logits_.size(0) < max_batch_size) {
      throw std::logic_error(
          "DSpark graph step-logits buffer was sized for " +
          std::to_string(graph_step_logits_.size(0)) +
          " rows before a graph bucket of " + std::to_string(max_batch_size));
    }
    return;
  }
  // [max_bs, gamma, vocab] in the head's step dtype (float32).
  graph_step_logits_ = at::empty(
      {max_batch_size, config_->dspark_block_size, markov_->vocab_size()},
      embedding_->param("weight").data.options().dtype(at::kFloat));
}

at::Tensor DeepseekV4ForCausalLMDSpark::graph_step_logits(
    std::int64_t batch_size) const {
  if (!graph_step_logits_.defined() || batch_size <= 0 ||
      batch_size > graph_step_logits_.size(0)) {
    throw std::logic_error("DSpark graph step-logits buffer is not reserved");
  }
  return graph_step_logits_.narrow(0, 0, batch_size);
}

at::Tensor DeepseekV4ForCausalLMDSpark::rms_norm(
    const at::Tensor& input, const at::Tensor& weight) const {
  return qvac_grid::rms_norm(ops_->kernels(), input.contiguous(), weight, config_->rms_norm_eps);
}

at::Tensor DeepseekV4ForCausalLMDSpark::project_commit_kv(
    const at::Tensor& input) const {
  // commit_kv_proj_fused: stage 0's wkv quant_method.w8a8_block_fp8_linear
  // on the stacked weight (UE8M0 activation scales for a scale_fmt "ue8m0"
  // checkpoint, as every Fp8LinearMethod linear).
  const ReplicatedLinear& wkv = stages_.front()->wkv();
  return static_cast<const Fp8LinearMethod&>(wkv.quant_method())
      .w8a8_block_fp8_linear(*wkv.kernels(), input.contiguous(),
                             commit_wkv_weight_, commit_wkv_scale_,
                             std::nullopt);
}

at::Tensor DeepseekV4ForCausalLMDSpark::embed(
    const at::Tensor& input_ids,
    const DeepseekV4ForCausalLM::AllReduce& all_reduce) const {
  at::Tensor output = embedding_->forward(input_ids);
  // A replicated (attention-DP) embedding has no partial sum.
  if (!dp_attention_) all_reduce(output);
  return output;
}

void DeepseekV4ForCausalLMDSpark::forward_idle(
    const DeepseekV4ForCausalLM::AllReduce& call) const {
  if (!call.dp_rows())
    throw std::logic_error("DSpark idle forward requires an attention-DP layer call");
  for (const auto& stage : stages_) stage->forward_idle(call);
}

at::Tensor dspark_hc_head(const at::Tensor& residual, const at::Tensor& hc_fn,
                          const at::Tensor& hc_scale, const at::Tensor& hc_base,
                          double norm_eps, double hc_eps) {
  if (residual.dim() != 3 || hc_fn.dim() != 2 ||
      hc_fn.size(1) != residual.size(1) * residual.size(2) ||
      hc_fn.scalar_type() != at::kFloat || hc_scale.scalar_type() != at::kFloat ||
      hc_base.scalar_type() != at::kFloat) {
    throw std::invalid_argument("invalid DSpark hc head inputs");
  }
  // The draft's hc head in plain ATen operators (the target's head uses the
  // Triton mhc_head kernel instead); there is no compiled kernel for it.
  const at::Tensor x = residual.flatten(-2).to(at::kFloat);
  const at::Tensor rsqrt = at::rsqrt(x.square().mean(-1, true) + norm_eps);
  const at::Tensor mixes = at::linear(x, hc_fn) * rsqrt;
  const at::Tensor pre = at::sigmoid(mixes * hc_scale + hc_base) + hc_eps;
  const at::Tensor y = at::sum(pre.unsqueeze(-1) * x.view(residual.sizes()), -2);
  return y.to(residual.scalar_type());
}

at::Tensor DeepseekV4ForCausalLMDSpark::collapse_hc(
    const at::Tensor& residual) const {
  return dspark_hc_head(residual, *hc_head_fn_, *hc_head_scale_,
                        *hc_head_base_, config_->rms_norm_eps, config_->hc_eps);
}

void DeepseekV4ForCausalLMDSpark::reserve_cache(
    std::int64_t max_total_tokens) const {
  for (const auto& stage : stages_) stage->reserve_cache(max_total_tokens);
}

void DeepseekV4ForCausalLMDSpark::inject_target_hidden(
    const at::Tensor& target_hidden, const at::Tensor& positions) const {
  if (target_hidden.dim() != 2 || target_hidden.size(0) != positions.size(0) ||
      target_hidden.size(1) != main_projection_->input_size()) {
    throw std::invalid_argument("invalid DSpark target hidden states");
  }
  // DSpark attention is SWA-only. Older target features cannot be observed by
  // any proposal, so project exactly the live ring instead of materializing a
  // prompt-sized draft projection that the store would immediately drop.
  const std::int64_t retained = std::min<std::int64_t>(
      target_hidden.size(0), config_->sliding_window);
  at::Tensor live_hidden = target_hidden
      .narrow(0, target_hidden.size(0) - retained, retained).contiguous();
  at::Tensor live_positions = positions
      .narrow(0, positions.size(0) - retained, retained).contiguous();
  at::Tensor projected = rms_norm(
      main_projection_->forward(live_hidden), main_norm_);
  for (const auto& stage : stages_) {
    stage->inject_target_hidden(projected, live_positions);
  }
}

void DeepseekV4ForCausalLMDSpark::inject_target_hidden(
    const at::Tensor& target_hidden, const at::Tensor& positions,
    DeepseekV4TokenToKvPool& cache,
    const DeepseekV4RequestAllocation& request) const {
  if (target_hidden.dim() != 2 || target_hidden.size(0) != positions.size(0) ||
      target_hidden.size(1) != main_projection_->input_size() ||
      !cache.active(request)) {
    throw std::invalid_argument(
        "invalid pooled DSpark target hidden states");
  }
  const std::int64_t retained = std::min<std::int64_t>(
      target_hidden.size(0), config_->sliding_window);
  at::Tensor live_hidden = target_hidden
      .narrow(0, target_hidden.size(0) - retained, retained).contiguous();
  at::Tensor live_positions = positions
      .narrow(0, positions.size(0) - retained, retained).contiguous();
  at::Tensor projected = rms_norm(
      main_projection_->forward(live_hidden), main_norm_);
  for (const auto& stage : stages_) {
    stage->inject_target_hidden(
        projected, live_positions, cache, request);
  }
}

void DeepseekV4ForCausalLMDSpark::inject_target_hidden_graph(
    const at::Tensor& target_hidden, const at::Tensor& positions,
    const at::Tensor& commit_lens) const {
  if (target_hidden.dim() != 2 || target_hidden.size(0) != positions.size(0) ||
      target_hidden.size(1) != main_projection_->input_size() ||
      commit_lens.dim() != 1 || commit_lens.numel() != 1) {
    throw std::invalid_argument("invalid graph DSpark target hidden states");
  }
  at::Tensor projected = rms_norm(
      main_projection_->forward(target_hidden.contiguous()), main_norm_);
  for (const auto& stage : stages_) {
    stage->inject_target_hidden_graph(projected, positions, commit_lens);
  }
}

void DeepseekV4ForCausalLMDSpark::inject_target_hidden_graph(
    const at::Tensor& target_hidden, const DSV4AttnMetadata& metadata,
    const at::Tensor& commit_lens, DeepseekV4TokenToKvPool& cache,
    const std::vector<DeepseekV4RequestAllocation>& requests) const {
  if (target_hidden.dim() != 2 ||
      target_hidden.size(0) != metadata.graph_bucket ||
      target_hidden.size(1) != main_projection_->input_size() ||
      commit_lens.dim() != 1 ||
      commit_lens.numel() != metadata.batch_size ||
      requests.size() != static_cast<std::size_t>(metadata.batch_size)) {
    throw std::invalid_argument(
        "invalid pooled graph DSpark target hidden states");
  }
  at::Tensor projected = rms_norm(
      main_projection_->forward(target_hidden.contiguous()), main_norm_);
  at::Tensor kv_all = project_commit_kv(projected);
  for (std::size_t stage = 0; stage < stages_.size(); ++stage) {
    stages_[stage]->inject_target_kv_graph(
        kv_all.narrow(1, static_cast<std::int64_t>(stage) * commit_kv_width_,
                      commit_kv_width_),
        metadata, commit_lens, cache, requests);
  }
}

void DeepseekV4ForCausalLMDSpark::truncate_cache(
    std::int64_t sequence_length) const {
  for (const auto& stage : stages_) stage->truncate_cache(sequence_length);
}

void DeepseekV4ForCausalLMDSpark::set_cache_length(
    std::int64_t sequence_length) const {
  for (const auto& stage : stages_) stage->set_cache_length(sequence_length);
}

namespace {

// The draft block's own metadata: its query_token_num leading rows of each
// request's verify window (sample_from_anchor=false keeps all of them), with
// the FlashMLA schedule recorded per draft forward, never the verify
// window's.
const DSV4AttnMetadata& draft_query_view(
    const DSV4AttnMetadata& verify_metadata, std::int64_t query_tokens,
    DSV4AttnMetadata& storage) {
  if (query_tokens == verify_metadata.block_size) return verify_metadata;
  storage = dspark_draft_query_metadata(verify_metadata, query_tokens);
  return storage;
}

}  // namespace

const DSV4AttnMetadata& DeepseekV4ForCausalLMDSpark::draft_attention_metadata(
    const DSV4AttnMetadata& verify_metadata, DeepseekV4TokenToKvPool& cache,
    DSV4AttnMetadata& storage) const {
  // The DSpark draft runner's target-verify metadata (paged SWA): the DSpark
  // SWA page indices replace the causal per-row SWA window. Every row of a
  // request's block reads the last min(prefix, window) context positions and
  // then all of the block's rows.
  const std::int64_t query_tokens = dspark_draft_query_tokens(*config_);
  storage = query_tokens == verify_metadata.block_size
                ? verify_metadata
                : dspark_draft_query_metadata(verify_metadata, query_tokens);
  reset_dsv4_flashmla_schedule(storage);
  const at::Tensor& req_to_token = cache.request_pool().req_to_token();
  if (!swa_valid_from_.defined() ||
      swa_valid_from_.size(0) != req_to_token.size(0)) {
    // The draft pool's swa_valid_from: zero unless a ring restarts or PD
    // writes it, neither of which native serves.
    swa_valid_from_ = at::zeros(
        {req_to_token.size(0)},
        req_to_token.options().dtype(at::kLong));
  }
  constexpr std::int64_t kPageIndexAlignedSize = 64;
  const std::int64_t window = config_->sliding_window;
  const std::int64_t width =
      (window + query_tokens + kPageIndexAlignedSize - 1) /
      kPageIndexAlignedSize * kPageIndexAlignedSize;
  const std::int64_t rows = storage.graph_bucket;
  const auto i32 = storage.seq_lens_causal.options().dtype(at::kInt);
  storage.swa_page_indices = at::empty({rows, 1, width}, i32);
  storage.swa_topk_lengths = at::empty({rows}, i32);
  ops_->build_dspark_swa_page_indices(
      req_to_token, cache.full_to_swa_index_mapping(),
      storage.request_slots.to(at::kLong).contiguous(),
      storage.seq_lens_causal.to(at::kInt).contiguous(),
      storage.raw_out_loc.to(at::kLong).contiguous(), swa_valid_from_,
      query_tokens, window, storage.swa_page_indices.view({rows, width}),
      storage.swa_topk_lengths);
  return storage;
}

at::Tensor DeepseekV4ForCausalLMDSpark::draft_block_ids(
    const at::Tensor& anchor_tokens, std::int64_t batch_size) const {
  // A (bs, query_token_num) block of the mask (noise) token whose column 0
  // carries the bonus/anchor token.  With sample_from_anchor the block holds
  // gamma rows (anchor + gamma - 1 noise tokens); otherwise gamma + 1 rows
  // (anchor + gamma noise tokens).
  const std::int64_t query_tokens = dspark_draft_query_tokens(*config_);
  at::Tensor ids_2d = at::full(
      {batch_size, query_tokens}, config_->dspark_noise_token_id,
      anchor_tokens.options().dtype(at::kLong));
  ids_2d.select(1, 0).copy_(anchor_tokens.to(at::kLong).view({batch_size}));
  return ids_2d.flatten().contiguous();
}

at::Tensor DeepseekV4ForCausalLMDSpark::select_draft_hidden(
    const at::Tensor& residual, std::int64_t batch_size) const {
  const std::int64_t query_tokens = dspark_draft_query_tokens(*config_);
  if (residual.dim() != 3 ||
      residual.size(0) != batch_size * query_tokens ||
      residual.size(1) != config_->hc_mult ||
      residual.size(2) != config_->hidden_size) {
    throw std::invalid_argument("invalid DSpark draft hidden rows");
  }
  if (config_->dspark_sample_from_anchor) {
    // Every query row (the anchor row included) feeds the head, so the
    // Markov step k samples draft token k + 1 from the row at position
    // prefix + k.
    return residual.contiguous();
  }
  // The anchor query exists only to align DSpark attention; the gamma noise
  // rows feed the head.
  return residual
      .view({batch_size, query_tokens, config_->hc_mult,
             config_->hidden_size})
      .narrow(1, 1, config_->dspark_block_size)
      .flatten(0, 1).contiguous();
}

DSparkProposal DeepseekV4ForCausalLMDSpark::propose_from_hidden(
    const at::Tensor& residual, const at::Tensor& anchor_tokens,
    std::int64_t batch_size, const at::Tensor& step_temperatures,
    const at::Tensor& logits_out,
    const DeepseekV4ForCausalLM::AllReduce& all_reduce,
    const DeepseekV4ForCausalLM::AllGather& all_gather) const {
  // compute_base_logits: collapse_hc_head, the last stage's norm, then the
  // local (TP-sharded, SGLANG_DSPARK_OPT_MARKOV_W2_TP_SHARD) lm_head logits;
  // draft_markov_block picks the tokens.
  at::Tensor selected = select_draft_hidden(residual, batch_size);
  at::Tensor post_hc;
  try {
    post_hc = collapse_hc(selected);
  } catch (const std::exception& error) {
    throw std::runtime_error(std::string("DSpark hc head: ") + error.what());
  }
  at::Tensor normalized = rms_norm(post_hc, *final_norm_);
  at::Tensor local_base = lm_head_->logits(normalized);
  std::pair<at::Tensor, at::Tensor> block;
  try {
    block = markov_->draft_markov_block(
        local_base, anchor_tokens, step_temperatures, noise_, logits_out,
        all_reduce, all_gather);
  } catch (const std::exception& error) {
    throw std::runtime_error(std::string("DSpark Markov head: ") + error.what());
  }
  return {
      .draft_tokens = std::move(block.first),
      .corrected_logits = std::move(block.second),
      .draft_hidden = post_hc.contiguous(),
  };
}

namespace {

// resolve_draft_params with no sampling info (a greedy batch): step
// temperature 0 on every row.
at::Tensor greedy_step_temperatures(const at::Tensor& anchor_tokens) {
  return at::zeros({anchor_tokens.numel()},
                   anchor_tokens.options().dtype(at::kFloat));
}

}  // namespace

DSparkProposal DeepseekV4ForCausalLMDSpark::propose_greedy(
    const at::Tensor& anchor_token,
    std::int64_t prefix_length,
    const DeepseekV4ForCausalLM::AllReduce& all_reduce,
    const DeepseekV4ForCausalLM::AllGather& all_gather,
    const at::Tensor& logits_out) const {
  const std::int64_t query_tokens = dspark_draft_query_tokens(*config_);
  at::Tensor ids = draft_block_ids(anchor_token, 1);
  std::vector<at::Tensor> hidden;
  hidden.reserve(query_tokens);
  // draft_positions = positions_2d[:, :query_token_num]: row k sits at
  // prefix + k in both forms.  The draft shares the target's embedding
  // table.
  for (std::int64_t offset = 0; offset < query_tokens; ++offset) {
    at::Tensor token = ids.narrow(0, offset, 1);
    at::Tensor position = at::full(
        {1}, prefix_length + offset, ids.options());
    at::Tensor residual;
    try {
      residual = embed(token, all_reduce)
                     .unsqueeze(1)
                     .repeat({1, config_->hc_mult, 1})
                     .contiguous();
    } catch (const std::exception& error) {
      throw std::runtime_error(
          "DSpark embed query " + std::to_string(offset) + ": " + error.what());
    }
    for (std::size_t stage_id = 0; stage_id < stages_.size(); ++stage_id) {
      try {
        residual = stages_[stage_id]->forward_one(
            residual, token, position, all_reduce);
      } catch (const std::exception& error) {
        throw std::runtime_error(
            "DSpark stage " + std::to_string(stage_id) +
            " query " + std::to_string(offset) + ": " + error.what());
      }
    }
    hidden.push_back(std::move(residual));
  }
  DSparkProposal proposal = propose_from_hidden(
      at::cat(hidden, 0), anchor_token, 1,
      greedy_step_temperatures(anchor_token), logits_out, all_reduce,
      all_gather);
  truncate_cache(prefix_length);
  return proposal;
}

DSparkProposal DeepseekV4ForCausalLMDSpark::propose_greedy_block(
    const at::Tensor& anchor_token, std::int64_t prefix_length,
    const DSV4AttnMetadata& metadata,
    const DeepseekV4ForCausalLM::AllReduce& all_reduce,
    const DeepseekV4ForCausalLM::AllGather& all_gather,
    const at::Tensor& logits_out) const {
  // Callers hand over the target verify-window metadata (gamma + 1 rows);
  // the draft runs on its own query_token_num rows.
  const std::int64_t verify_window = config_->dspark_block_size + 1;
  if (metadata.batch_size != 1 || metadata.block_size != verify_window ||
      metadata.graph_bucket != verify_window ||
      metadata.positions_causal.numel() != verify_window) {
    throw std::invalid_argument("invalid DSpark block metadata");
  }
  DSV4AttnMetadata sliced_metadata;
  const DSV4AttnMetadata& draft_metadata = draft_query_view(
      metadata, dspark_draft_query_tokens(*config_), sliced_metadata);
  at::Tensor ids = draft_block_ids(anchor_token, 1);
  at::Tensor residual = embed(ids, all_reduce)
                            .unsqueeze(1)
                            .repeat({1, config_->hc_mult, 1})
                            .contiguous();
  for (std::size_t stage_id = 0; stage_id < stages_.size(); ++stage_id) {
    const auto& stage = stages_[stage_id];
    residual = stage->forward_block(
        residual, ids, draft_metadata, all_reduce);
  }
  DSparkProposal proposal = propose_from_hidden(
      residual, anchor_token, 1, greedy_step_temperatures(anchor_token),
      logits_out, all_reduce, all_gather);
  truncate_cache(prefix_length);
  return proposal;
}

DSparkProposal DeepseekV4ForCausalLMDSpark::propose_greedy_block(
    const at::Tensor& anchor_tokens, const DSV4AttnMetadata& metadata,
    DeepseekV4TokenToKvPool& cache,
    const std::vector<DeepseekV4RequestAllocation>& requests,
    const DeepseekV4ForCausalLM::AllReduce& all_reduce,
    const DeepseekV4ForCausalLM::AllGather& all_gather,
    const at::Tensor& logits_out) const {
  const std::int64_t verify_window = config_->dspark_block_size + 1;
  const std::int64_t batch_size = metadata.batch_size;
  if (metadata.block_size != verify_window ||
      metadata.graph_bucket != batch_size * verify_window ||
      anchor_tokens.numel() != batch_size ||
      requests.size() != static_cast<std::size_t>(batch_size)) {
    throw std::invalid_argument("invalid pooled DSpark block metadata");
  }
  DSV4AttnMetadata draft_storage;
  const DSV4AttnMetadata& draft_metadata =
      draft_attention_metadata(metadata, cache, draft_storage);
  at::Tensor ids = draft_block_ids(anchor_tokens, batch_size);
  at::Tensor residual = embed(ids, all_reduce)
                            .unsqueeze(1)
                            .repeat({1, config_->hc_mult, 1})
                            .contiguous();
  for (const auto& stage : stages_) {
    residual = stage->forward_block(
        residual, ids, draft_metadata, all_reduce, cache, requests);
  }
  return propose_from_hidden(
      residual, anchor_tokens, batch_size,
      greedy_step_temperatures(anchor_tokens), logits_out, all_reduce,
      all_gather);
}

DSparkProposal DeepseekV4ForCausalLMDSpark::propose_sampled_block(
    const at::Tensor& anchor_tokens, const DSV4AttnMetadata& metadata,
    DeepseekV4TokenToKvPool& cache,
    const std::vector<DeepseekV4RequestAllocation>& requests,
    const at::Tensor& temperatures, const at::Tensor& greedy_mask,
    const DeepseekV4ForCausalLM::AllReduce& all_reduce,
    const DeepseekV4ForCausalLM::AllGather& all_gather,
    const at::Tensor& logits_out) const {
  const std::int64_t verify_window = config_->dspark_block_size + 1;
  const std::int64_t batch = metadata.batch_size;
  if (metadata.block_size != verify_window ||
      metadata.graph_bucket != batch * verify_window ||
      anchor_tokens.numel() != batch ||
      requests.size() != static_cast<std::size_t>(batch) ||
      temperatures.numel() != batch || greedy_mask.numel() != batch) {
    throw std::invalid_argument("invalid sampled pooled DSpark metadata");
  }
  // resolve_draft_params: temperatures clamped to 1e-5, greedy rows
  // (top_k <= 1) at step temperature 0.
  const at::Tensor clamped =
      temperatures.to(at::kFloat).view({batch}).clamp_min(1e-5);
  const at::Tensor step_temperatures = at::where(
      greedy_mask.view({batch}).to(at::kBool),
      at::zeros({}, clamped.options()), clamped).contiguous();
  DSV4AttnMetadata draft_storage;
  const DSV4AttnMetadata& draft_metadata =
      draft_attention_metadata(metadata, cache, draft_storage);
  at::Tensor ids = draft_block_ids(anchor_tokens, batch);
  at::Tensor residual = embed(ids, all_reduce)
                            .unsqueeze(1)
                            .repeat({1, config_->hc_mult, 1})
                            .contiguous();
  for (const auto& stage : stages_) {
    residual = stage->forward_block(
        residual, ids, draft_metadata, all_reduce, cache, requests);
  }
  return propose_from_hidden(
      residual, anchor_tokens, batch, step_temperatures, logits_out,
      all_reduce, all_gather);
}

at::Tensor DeepseekV4ForCausalLMDSpark::base_logits(
    const at::Tensor& ids, const DSV4AttnMetadata& metadata,
    DeepseekV4TokenToKvPool& cache,
    const std::vector<DeepseekV4RequestAllocation>& requests,
    const DeepseekV4ForCausalLM::AllReduce& all_reduce) const {
  const std::int64_t batch = metadata.batch_size;
  const std::int64_t query_tokens = dspark_draft_query_tokens(*config_);
  if (metadata.block_size != config_->dspark_block_size + 1 ||
      metadata.graph_bucket != batch * metadata.block_size ||
      ids.numel() != batch * query_tokens ||
      requests.size() != static_cast<std::size_t>(batch)) {
    throw std::invalid_argument("invalid shared DSpark draft block");
  }
  DSV4AttnMetadata draft_storage;
  const DSV4AttnMetadata& draft_metadata =
      draft_attention_metadata(metadata, cache, draft_storage);
  const at::Tensor flat_ids = ids.flatten().contiguous();
  at::Tensor residual = embed(flat_ids, all_reduce)
                            .unsqueeze(1)
                            .repeat({1, config_->hc_mult, 1})
                            .contiguous();
  for (const auto& stage : stages_) {
    residual = stage->forward_block(residual, flat_ids, draft_metadata,
                                    all_reduce, cache, requests);
  }
  // compute_base_logits over every query row: collapse_hc_head, the last
  // stage's norm and the local lm_head.
  return lm_head_->logits(rms_norm(collapse_hc(residual), *final_norm_))
      .contiguous();
}

at::Tensor DeepseekV4ForCausalLMDSpark::step_bias(
    const at::Tensor& previous_tokens) const {
  return markov_->step_bias(previous_tokens);
}

at::Tensor DeepseekV4ForCausalLMDSpark::confidence(
    const at::Tensor& draft_hidden,
    const at::Tensor& previous_tokens) const {
  if (draft_hidden.dim() != 2 || previous_tokens.dim() != 1 ||
      draft_hidden.size(0) != previous_tokens.size(0)) {
    throw std::invalid_argument("invalid DSpark confidence input");
  }
  // Checkpoint confidence projection consumes hidden + Markov embedding.
  // The serving gate treats sigmoid output as an optional budget hint only.
  at::Tensor markov_embed = markov_->previous_embeddings(previous_tokens);
  at::Tensor joined = at::cat({draft_hidden, markov_embed}, -1);
  return at::sigmoid(at::matmul(
      joined.to(confidence_weight_->scalar_type()), confidence_weight_->t()));
}

DSparkAcceptResult dspark_accept_greedy(
    const at::Tensor& candidates,
    const at::Tensor& target_logits,
    std::int64_t max_commit_tokens) {
  if (candidates.dim() != 1 || target_logits.dim() != 2 ||
      target_logits.size(0) != candidates.size(0) + 1) {
    throw std::invalid_argument("invalid DSpark greedy verification tensors");
  }
  at::Tensor target_tokens = target_logits.argmax(-1).to(at::kLong);
  // Resolve the whole acceptance window in one device operation, with a
  // single host-visible completion point; individual Tensor::item() calls
  // serialize the replay stream once per candidate and dominate short
  // speculative blocks.
  at::Tensor resolved = at::cat({candidates, target_tokens}, 0)
                            .to(at::kCPU)
                            .contiguous();
  const auto* resolved_values = resolved.const_data_ptr<std::int64_t>();
  const std::int64_t candidate_count = candidates.size(0);
  std::int64_t accepted = 0;
  while (accepted < candidate_count &&
         resolved_values[accepted] ==
             resolved_values[candidate_count + accepted]) {
    ++accepted;
  }
  std::int64_t commit = 1 + accepted;
  if (max_commit_tokens >= 0) commit = std::min(commit, max_commit_tokens);
  std::vector<at::Tensor> output;
  if (accepted > 0) output.push_back(candidates.narrow(0, 0, accepted));
  at::Tensor bonus = target_tokens.narrow(0, accepted, 1);
  output.push_back(bonus);
  return {
      .accepted_draft_tokens = accepted,
      .commit_length = commit,
      .bonus_token = resolved_values[candidate_count + accepted],
      .output_tokens = at::cat(output, 0),
  };
}

DSparkAcceptResult dspark_accept_sampling(
    const at::Tensor& candidates,
    const at::Tensor& target_logits,
    const at::Tensor& draft_logits,
    double temperature,
    const at::Tensor& uniforms,
    std::int64_t max_commit_tokens) {
  if (candidates.dim() != 1 || target_logits.dim() != 2 ||
      draft_logits.dim() != 2 ||
      target_logits.size(0) != candidates.size(0) + 1 ||
      draft_logits.size(0) != candidates.size(0) ||
      target_logits.size(1) != draft_logits.size(1) ||
      uniforms.dim() != 1 || uniforms.size(0) < candidates.size(0) + 1 ||
      !(temperature > 0.0)) {
    throw std::invalid_argument("invalid DSpark sampling verification tensors");
  }
  at::Tensor target_probs = at::softmax(target_logits.to(at::kFloat) /
                                         temperature, -1);
  at::Tensor draft_probs = at::softmax(draft_logits.to(at::kFloat) /
                                        temperature, -1);
  at::Tensor random = uniforms.to(at::kCPU, at::kDouble).contiguous();
  const auto* random_values = random.const_data_ptr<double>();
  std::int64_t accepted = 0;
  for (; accepted < candidates.size(0); ++accepted) {
    const std::int64_t token = candidates[accepted].item<std::int64_t>();
    const double p = target_probs[accepted][token].item<double>();
    const double q = draft_probs[accepted][token].item<double>();
    if (random_values[accepted] > std::min(1.0, p / std::max(q, 1e-20)))
      break;
  }
  at::Tensor distribution;
  if (accepted == candidates.size(0)) {
    distribution = target_probs[accepted];
  } else {
    distribution = at::clamp_min(
        target_probs[accepted] - draft_probs[accepted], 0.0);
    const double total = distribution.sum().item<double>();
    distribution = total > 0.0
        ? distribution / total
        : target_probs[accepted];
  }
  at::Tensor cdf = distribution.to(at::kCPU, at::kDouble).cumsum(0);
  const double draw = random_values[candidates.size(0)];
  std::int64_t bonus = at::searchsorted(
      cdf, at::tensor(draw, cdf.options()), true).item<std::int64_t>();
  bonus = std::min<std::int64_t>(bonus, distribution.numel() - 1);
  std::vector<at::Tensor> output;
  if (accepted > 0) output.push_back(candidates.narrow(0, 0, accepted));
  output.push_back(at::tensor(
      {bonus}, candidates.options().dtype(at::kLong)));
  std::int64_t commit = 1 + accepted;
  if (max_commit_tokens >= 0) commit = std::min(commit, max_commit_tokens);
  return {
      .accepted_draft_tokens = accepted,
      .commit_length = commit,
      .bonus_token = bonus,
      .output_tokens = at::cat(output, 0),
  };
}

}  // namespace qvac_grid
