#include "qvac_grid/models/deepseek_v4/deepseek_v4_attn_backend.h"
#include "qvac_grid/layers/attention/attention_registry.h"
#include "qvac_grid/layers/radix_attention.h"

namespace qvac_grid {
namespace {
const DSV4AttentionArgs& arguments(const AttentionForwardArgs* args) {
  auto* result = dynamic_cast<const DSV4AttentionArgs*>(args);
  if (!result || !result->kernels)
    throw std::invalid_argument("DeepSeek attention requires FlashMLA arguments");
  return *result;
}
}

void reset_dsv4_flashmla_schedule(DSV4AttnMetadata &metadata) {
  metadata.c1_flashmla_scheduler_metadata = at::Tensor{};
  metadata.c1_flashmla_num_splits = at::Tensor{};
  metadata.c4_flashmla_scheduler_metadata = at::Tensor{};
  metadata.c4_flashmla_num_splits = at::Tensor{};
  metadata.c128_flashmla_scheduler_metadata = at::Tensor{};
  metadata.c128_flashmla_num_splits = at::Tensor{};
  metadata.c4_paged_mqa_metadata = at::Tensor{};
}

void refresh_dsv4_attn_metadata(DeepseekAotOps &ops,
                                const DeepseekV4ModelConfig &config,
                                const DeepseekV4TokenToKvPool &cache,
                                DSV4AttnMetadata &metadata) {
  // The FlashMLA split plan depends on the live sequence lengths. A plan left
  // over from an eager warm-up (or from a previous replay) would otherwise be
  // baked into the captured graph and replayed for every later request bound
  // to this bucket, which truncated attention for longer sequences.
  reset_dsv4_flashmla_schedule(metadata);
  if (metadata.batch_size <= 0 || metadata.batch_size > 256 ||
      metadata.block_size <= 0 ||
      metadata.graph_bucket != metadata.batch_size * metadata.block_size ||
      metadata.prefix_lens.numel() != metadata.batch_size ||
      metadata.request_slots.numel() != metadata.graph_bucket) {
    throw std::invalid_argument("invalid graph-resident DSV4 metadata");
  }
  ops.build_block_seq_lens(metadata.prefix_lens, metadata.block_size,
                           metadata.seq_lens_causal);
  // Padded sequence lengths are filled with the backend sentinel (1). Row
  // zero is the reserved request sink, including
  // every token of a padded verification block. Apply this after rebuilding
  // lengths so device-side prefix progression cannot revive padding.
  metadata.seq_lens_causal.masked_fill_(metadata.request_slots.eq(0), 1);
  ops.build_page_table_positions(
      cache.request_pool().req_to_token(), metadata.request_slots,
      metadata.seq_lens_causal, metadata.positions_causal, metadata.page_table,
      metadata.swa_topk_lengths, metadata.page_size, config.sliding_window);

  const at::Tensor request_mapping = cache.request_pool().req_to_token();
  // Flat req_to_token offsets (slot * stride + position, promoted to int64),
  // the rows' full locations, and their SWA locations; each conversion
  // happens inside the copy into the graph-resident tensor.
  const at::Tensor linear_locations = at::add(
      metadata.positions_causal, metadata.request_slots, request_mapping.stride(0));
  metadata.raw_out_loc.copy_(request_mapping.flatten().index_select(0, linear_locations));
  metadata.swa_out_cache_loc.copy_(
      cache.full_to_swa_index_mapping().index_select(0, metadata.raw_out_loc));
  ops.build_causal_swa_page_indices(
      request_mapping, cache.full_to_swa_index_mapping(),
      metadata.request_slots, metadata.seq_lens_causal,
      metadata.swa_page_indices, config.sliding_window);
  ops.init_compressed_attn_metadata(
      metadata.seq_lens_causal, metadata.positions_causal, metadata.raw_out_loc,
      metadata.page_table, metadata.c4_out_loc, metadata.c4_positions,
      metadata.c4_topk_lengths_raw, metadata.c4_topk_lengths_clamp1,
      metadata.c128_out_loc, metadata.c128_positions,
      metadata.c128_topk_lengths_raw, metadata.c128_topk_lengths_clamp1,
      metadata.c128_page_indices, metadata.page_size);
  // c4_topk_lengths_clamp1 is max(raw, 1) from init_compressed_attn_metadata;
  // the sparse lengths clamp that, not the raw lengths. The indexer and the
  // Top-K v2 plan below keep the RAW lengths.
  at::clamp_max_out(metadata.c4_sparse_topk_lengths,
                    metadata.c4_topk_lengths_clamp1, config.index_topk);
  if (!metadata.c4_topk_v2_metadata.defined()) {
    metadata.c4_topk_v2_metadata =
        at::empty({metadata.c4_topk_lengths_raw.size(0) + 1, 2},
                  metadata.c4_topk_lengths_raw.options());
  }
  ops.plan_topk_v2(metadata.c4_topk_lengths_raw, metadata.c4_topk_v2_metadata);
  const at::Tensor final_lengths =
      metadata.seq_lens_causal.view({metadata.batch_size, metadata.block_size})
          .select(1, metadata.block_size - 1)
          .to(at::kLong)
          .contiguous();
  const at::Tensor request_indices =
      metadata.request_slots.view({metadata.batch_size, metadata.block_size})
          .select(1, 0)
          .to(at::kLong)
          .contiguous();
  if (metadata.forward_mode == ForwardMode::DECODE) {
    if (metadata.block_size != 1 || metadata.graph_bucket != metadata.batch_size)
      throw std::invalid_argument("ordinary DSV4 decode requires one token per request");
    metadata.c4_decode_compress_metadata = ops.prepare_compress_decode_paged(
        request_indices, request_mapping, final_lengths, 4,
        cache.layout().swa_page_size, cache.layout().c4_state_ring_size,
        cache.full_to_swa_index_mapping(), false);
    metadata.c128_decode_compress_metadata = ops.prepare_compress_decode_paged(
        request_indices, request_mapping, final_lengths, 128,
        cache.layout().swa_page_size, cache.layout().c128_state_ring_size,
        cache.full_to_swa_index_mapping(), false);
    return;
  }
  const at::Tensor extend_lengths = at::full(
      {metadata.batch_size}, metadata.block_size, final_lengths.options());
  // Verify compressor plans consume prefix + extend length. The padded prefix
  // sentinel is 1; using the attention sentinel alone underflows
  // prefix = seq - extend.
  final_lengths.masked_fill_(request_indices.eq(0), 1 + metadata.block_size);
  metadata.c4_verify_compress_metadata = ops.prepare_compress_prefill_paged(
      request_indices, request_mapping, final_lengths, extend_lengths,
      metadata.graph_bucket, 4, cache.layout().swa_page_size,
      cache.layout().c4_state_ring_size, cache.full_to_swa_index_mapping(),
      false, true);
  metadata.c128_verify_compress_metadata = ops.prepare_compress_prefill_paged(
      request_indices, request_mapping, final_lengths, extend_lengths,
      metadata.graph_bucket, 128, cache.layout().swa_page_size,
      cache.layout().c128_state_ring_size, cache.full_to_swa_index_mapping(),
      false, true);
}

const DSV4PrefillMetadata& DeepseekV4AttnBackend::prepare_prefill_metadata(
    const at::Tensor& request_indices, const at::Tensor& sequence_lengths,
    const at::Tensor& extend_lengths, std::int64_t tokens,
    std::optional<double> mem_fraction_static) {
  if (!ops_ || !pool_)
    throw std::logic_error("DeepSeek prefill metadata requires a bound pool");
  forward_metadata.reset();
  auto metadata = std::make_shared<DSV4PrefillBackendMetadata>();
  metadata->core = {
      .c4_compress_metadata = ops_->prepare_compress_prefill_paged(
          request_indices, pool_->request_pool().req_to_token(),
          sequence_lengths, extend_lengths, tokens, 4,
          pool_->layout().swa_page_size, pool_->layout().c4_state_ring_size,
          pool_->full_to_swa_index_mapping(), false, false),
      .c128_compress_metadata = ops_->prepare_compress_prefill_paged(
          request_indices, pool_->request_pool().req_to_token(),
          sequence_lengths, extend_lengths, tokens, 128,
          pool_->layout().swa_page_size, pool_->layout().c128_state_ring_size,
          pool_->full_to_swa_index_mapping(), false, false),
      .mem_fraction_static = mem_fraction_static,
  };
  forward_metadata = metadata;
  return metadata->core;
}

void DeepseekV4AttnBackend::init_forward_metadata(ForwardBatch& batch) {
  if (!batch.spec_info) return;
  AttentionBackend::init_forward_metadata(batch);
}
void DeepseekV4AttnBackend::init_forward_metadata_out_graph(ForwardBatch& batch, bool) {
  if (const auto* input = dynamic_cast<const DSV4LowRatioInput*>(batch.spec_info.get())) {
    if (!input->metadata)throw std::invalid_argument("DeepSeek low-ratio metadata is missing");
    forward_metadata=input->metadata;
    return;
  }
  const auto* input = dynamic_cast<const DSV4MetadataInput*>(batch.spec_info.get());
  if (!input || !input->metadata)
    throw std::invalid_argument("DeepSeek attention requires forward metadata");
  forward_metadata = input->metadata;
}
void DeepseekV4AttnBackend::init_forward_metadata_in_graph(ForwardBatch& batch) {
  if (auto metadata=std::dynamic_pointer_cast<DSV4LowRatioMetadata>(forward_metadata)) {
    if(metadata->graph_owned) {
      if(!ops_ || !low_)throw std::logic_error("low-ratio graph metadata requires a bound backend");
      prepare_low_ratio_decode_metadata(*ops_,*metadata,low_->window_,low_->topk_);
    }
    return;
  }
  auto metadata = std::dynamic_pointer_cast<DSV4BackendMetadata>(forward_metadata);
  const auto* input = dynamic_cast<const DSV4MetadataInput*>(batch.spec_info.get());
  if (!ops_ || !config_ || !pool_ || !metadata || !input)
    throw std::logic_error("DeepSeek metadata backend has no pool or prepared inputs");
  if (input->prefix_lens.defined()) metadata->core.prefix_lens.copy_(input->prefix_lens);
  refresh_dsv4_attn_metadata(*ops_, *config_, *pool_, metadata->core);
}
void DeepseekV4AttnBackend::on_after_cuda_graph_warmup() {
  if (auto metadata=std::dynamic_pointer_cast<DSV4LowRatioMetadata>(forward_metadata))
    metadata->schedules={};
  if (auto metadata = std::dynamic_pointer_cast<DSV4BackendMetadata>(forward_metadata))
    reset_dsv4_flashmla_schedule(metadata->core);
}

at::Tensor DeepseekV4AttnBackend::forward(const at::Tensor& q,
    const at::Tensor& k, const at::Tensor& v, const RadixAttention& layer,
    ForwardBatch& batch, bool save, const AttentionForwardArgs* input) {
  // Target verify and DSpark use the paged sparse operator too. Forward mode
  // alone does not distinguish that layout from ordinary sparse prefill.
  return arguments(input).paged
      ? forward_decode(q, k, v, layer, batch, save, input)
      : forward_extend(q, k, v, layer, batch, save, input);
}

at::Tensor DeepseekV4AttnBackend::forward_extend(const at::Tensor& q,
    const at::Tensor& k, const at::Tensor&, const RadixAttention& layer,
    ForwardBatch&, bool, const AttentionForwardArgs* input) {
  const auto& args = arguments(input);
  auto output = args.kernels->sparse_prefill(q, args.kv, args.indices, layer.scaling,
      layer.v_head_dim, args.sink, args.lengths);
  if (output.empty()) throw std::runtime_error("FlashMLA sparse prefill returned no output");
  auto result = output.front();
  if (args.prefill_result) *args.prefill_result = std::move(output);
  return result;
}

at::Tensor DeepseekV4AttnBackend::forward_decode(const at::Tensor& q,
    const at::Tensor& k, const at::Tensor&, const RadixAttention& layer,
    ForwardBatch&, bool, const AttentionForwardArgs* input) {
  const auto& args = arguments(input);
  at::Tensor scheduler = args.scheduler ? *args.scheduler : at::Tensor{};
  at::Tensor splits = args.splits ? *args.splits : at::Tensor{};
  if (splits.defined() && splits.numel() != q.size(0) + 1) {
    scheduler = at::Tensor{};
    splits = at::Tensor{};
  }
  auto output = args.kernels->sparse_decode(q, args.kv, args.indices, args.lengths,
      args.sink, scheduler, splits, args.extra_cache, args.extra_indices,
      args.extra_lengths, layer.v_head_dim, layer.scaling);
  if (args.scheduler) *args.scheduler = output.scheduler_metadata;
  if (args.splits) *args.splits = output.num_splits;
  if (args.logsumexp) *args.logsumexp = output.logsumexp;
  return output.output;
}

void register_compressed_attention_backend(AttentionBackendRegistry& registry) {
  registry.register_backend("dsv4", [](const AttentionBackendContext& context) {
    const auto& p = context.get<DSV4AttentionBackendParameters>("dsv4");
    return std::make_unique<DeepseekV4AttnBackend>(p.ops, p.config, p.pool);
  });
}
std::unique_ptr<AttentionBackend> make_dsv4_attention_backend(
    DeepseekAotOps& ops, const DeepseekV4ModelConfig& config,
    DeepseekV4TokenToKvPool& pool, bool draft) {
  const auto& registry = attention_backend_registry();
  AttentionBackendContext context;
  context.bind(DSV4AttentionBackendParameters{ops, config, pool});
  if (draft) {
    AttentionBackendSelection selection;
    selection.draft_attention_backend = "dsv4";
    return DraftBackendFactory(registry, selection, 1, "prefill", context).create_draft_extend_backend();
  }
  return registry.build({"dsv4", "dsv4", false}, {}, context);
}
}  // namespace qvac_grid
