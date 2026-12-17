#include "qvac_grid/models/qwen4_exp/qwen_qsa_attn_backend.h"
#include "qvac_grid/models/qwen4_exp/qwen_positions.h"
#include "qvac_grid/layers/attention/attention_registry.h"
#include "qvac_grid/layers/attention/gdn_attn_backend.h"

namespace qvac_grid {

void QsaAttnBackend::bind_pools(
    std::span<const std::shared_ptr<PagedAttentionKvPool>> pools,
    std::span<const int> devices) {
  if (pools.size() != devices.size())
    throw std::invalid_argument("QSA metadata requires one pool per local rank");
  std::vector<std::unique_ptr<QwenQsaGraphMetadataBuilder>> builders;
  for (std::size_t rank = 0; rank < devices.size(); ++rank)
    builders.push_back(std::make_unique<QwenQsaGraphMetadataBuilder>(
        pools[rank], at::Device(at::kCUDA, devices[rank])));
  builders_ = std::move(builders);
}

void QsaAttnBackend::init_forward_metadata(ForwardBatch& batch) {
  // Every non-speculative mode (decode and each extend: ordinary, mixed,
  // split prefill, DLLM) plans from the batch itself.
  const bool ordinary = is_decode(batch.forward_mode) ||
      is_extend_without_speculative(batch.forward_mode);
  // A uniform verify input (DFLASH) is staged by the model's verify forward
  // from its rows and positions, as the NEXTN verify is.
  const bool uniform_verify = is_target_verify(batch.forward_mode) && batch.spec_info &&
      batch.spec_info->uniform_verify_tokens() > 0;
  if ((ordinary || uniform_verify) && !dynamic_cast<QsaMetadataInput*>(batch.spec_info.get()))
    return;
  AttentionBackend::init_forward_metadata(batch);
}

void QsaAttnBackend::init_forward_metadata_out_graph(ForwardBatch& batch, bool in_capture) {
  auto* input = dynamic_cast<QsaMetadataInput*>(batch.spec_info.get());
  if (!input || input->positions.empty() ||
      input->positions.size() != input->request_indices.size() ||
      (!input->devices.empty() && input->devices.size() != input->positions.size()))
    throw std::invalid_argument("QSA graph metadata requires rank-local inputs");
  if (!is_decode(batch.forward_mode) && !is_target_verify(batch.forward_mode) &&
      batch.forward_mode != ForwardMode::DRAFT_EXTEND_V2)
    throw std::invalid_argument("QSA graph metadata requires decode, target verify or draft extend");
  for (std::size_t rank = 0; rank < input->positions.size(); ++rank) {
    const auto& positions = input->positions[rank];
    const auto& requests = input->request_indices[rank];
    if (!qwen_valid_positions(positions) ||
        positions.size(1) <= 0 || requests.dim() != 1 || requests.size(0) <= 0 ||
        positions.size(1) % requests.size(0) != 0 ||
        (is_decode(batch.forward_mode) && positions.size(1) != requests.size(0)))
      throw std::invalid_argument("invalid QSA graph metadata row geometry");
  }
  active_graph_input_ = input->graph_owned
      ? std::dynamic_pointer_cast<QsaMetadataInput>(batch.spec_info) : nullptr;
  if (input->graph_owned && !in_capture && input->captured_metadata) {
    forward_metadata = input->captured_metadata;
  } else {
    forward_metadata = std::make_shared<QsaIndexerMetadata>();
  }
}

void QsaAttnBackend::init_forward_metadata_in_graph(ForwardBatch& batch) {
  auto* spec = dynamic_cast<QsaMetadataInput*>(batch.spec_info.get());
  if (!spec) throw std::invalid_argument("missing QSA graph metadata inputs");
  auto& input = *spec;
  auto metadata = std::dynamic_pointer_cast<QsaIndexerMetadata>(forward_metadata);
  if (!metadata || !metadata->ranks.empty() || !metadata->row_request_indices.empty())
    throw std::logic_error("QSA graph metadata must be prepared before recording");
  const bool verify = is_target_verify(batch.forward_mode);
  for (std::size_t rank = 0; rank < input.positions.size(); ++rank) {
    const auto positions = input.devices.empty() ? input.positions[rank]
        : input.positions[rank].to(at::Device(at::kCUDA, input.devices.at(rank)));
    const auto requests = input.devices.empty() ? input.request_indices[rank]
        : input.request_indices[rank].to(at::Device(at::kCUDA, input.devices.at(rank)));
    if (batch.forward_mode == ForwardMode::DRAFT_EXTEND_V2) {
      // Preserve the existing draft-extend kernel path: only row expansion
      // moves here. Supplying decode metadata would change its attention path.
      metadata->row_request_indices.push_back(
          requests.repeat_interleave(positions.size(1) / requests.size(0)));
    } else if (has_paged_builders(input.positions.size())) {
      metadata->ranks.push_back(verify
          ? builders_[rank]->target_verify(positions, requests)
          : builders_[rank]->decode(positions, requests));
      if (verify)
        metadata->row_request_indices.push_back(metadata->ranks.back().row_request_indices);
    } else {
      metadata->ranks.push_back(make_qsa_decode_graph_metadata(positions));
      if (verify)
        metadata->row_request_indices.push_back(
            requests.repeat_interleave(positions.size(1) / requests.size(0)));
    }
  }
  if (input.graph_owned) input.captured_metadata = std::move(metadata);
}

IndexerMetadata* QsaAttnBackend::get_indexer_metadata(std::int64_t, ForwardBatch&) {
  return dynamic_cast<QsaIndexerMetadata*>(forward_metadata.get());
}

void QsaAttnBackend::on_after_cuda_graph_warmup() {
  // The shared runner calls in_graph twice for warmup and once for capture,
  // with a single out_graph preparation. Warmup tensors must not survive as
  // captured metadata or prevent the next invocation from building its own.
  // Older buckets remain retained: only this warmup's metadata is discarded.
  if (auto input = active_graph_input_.lock()) input->captured_metadata.reset();
  if (forward_metadata)
    forward_metadata = std::make_shared<QsaIndexerMetadata>();
}

void register_qsa_attention_backend(AttentionBackendRegistry& registry) {
  registry.register_backend("qsa", [](const AttentionBackendContext&) {
    return std::make_unique<QsaAttnBackend>();
  });
}

std::unique_ptr<AttentionBackend> make_qsa_attention_backend(
    std::vector<std::int64_t> full_layers, QsaAttnBackend*& qsa) {
  AttentionBackendConfig config;
  config.hybrid_gdn = true;
  config.qsa = true;
  config.full_attention_layer_ids = std::move(full_layers);
  AttentionBackendContext context;
  context.bind(GDNAttentionBackendParameters{});
  auto backend = attention_backend_registry().build({"fa3", "fa3", false}, config, context);
  auto& hybrid = dynamic_cast<HybridLinearAttnBackend&>(*backend);
  qsa = &dynamic_cast<QsaAttnBackend&>(hybrid.backend_for_layer(config.full_attention_layer_ids.at(0)));
  return backend;
}

std::unique_ptr<AttentionBackend> make_qsa_draft_attention_backend(
    QsaAttnBackend*& qsa) {
  AttentionBackendSelection selection;
  selection.draft_attention_backend = "qsa";
  auto backend = DraftBackendFactory(attention_backend_registry(), std::move(selection), 1)
      .create_draft_extend_backend();
  qsa = &dynamic_cast<QsaAttnBackend&>(*backend);
  return backend;
}

std::vector<std::unique_ptr<AttentionBackend>> make_qsa_draft_decode_backends(
    std::int64_t steps) {
  AttentionBackendSelection selection;
  selection.draft_attention_backend = "qsa";
  return DraftBackendFactory(attention_backend_registry(), std::move(selection), steps)
      .create_decode_backends();
}

}  // namespace qvac_grid
