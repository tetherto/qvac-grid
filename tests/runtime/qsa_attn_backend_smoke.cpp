#include "qvac_grid/models/qwen4_exp/qwen_qsa_attn_backend.h"
#include "qvac_grid/layers/attention/attention_registry.h"
#include "qvac_grid/model_executor/forward_context.h"
#include "qvac_grid/layers/radix_attention.h"

#include <iostream>

using namespace qvac_grid;
namespace {
void require(bool value, const char* message) {
  if (!value) throw std::runtime_error(message);
}
template<class F> void rejected(F&& f) {
  try { f(); } catch (const std::invalid_argument&) { return; }
  throw std::runtime_error("invalid QSA input was accepted");
}
}
int main() {
  try {
    QsaAttnBackend* leaf = nullptr;
    auto backend = make_qsa_attention_backend({2, 5}, leaf);
    auto& hybrid = dynamic_cast<HybridLinearAttnBackend&>(*backend);
    require(leaf && &hybrid.backend_for_layer(2) == leaf &&
            &hybrid.backend_for_layer(5) == leaf, "QSA full-layer selection");
    require(&hybrid.backend_for_layer(0) != leaf, "GDN child selection");
    QsaAttnBackend* draft_leaf = nullptr;
    auto draft = make_qsa_draft_attention_backend(draft_leaf);
    require(draft_leaf && draft.get() == draft_leaf && draft_leaf != leaf,
            "draft owns an independent QSA backend without GDN");
    require(draft->children().empty() &&
            draft->prefill_attention_backend_str == "qsa" &&
            draft->decode_attention_backend_str == "qsa", "draft QSA stamp");
    require(make_qsa_draft_decode_backends(1).empty(), "one-step draft has no decode children");
    auto steps = make_qsa_draft_decode_backends(4);
    require(steps.size() == 3, "one backend per executed draft step");
    for (std::size_t i = 0; i < steps.size(); ++i) {
      require(dynamic_cast<QsaAttnBackend*>(steps[i].get()) &&
              steps[i]->decode_attention_backend_str == "qsa", "QSA draft child");
      for (std::size_t j = 0; j < i; ++j)
        require(steps[i].get() != steps[j].get(), "independent draft steps");
    }
    {
      ForwardContextScope target_scope(ForwardContext{*backend});
      {
        ForwardContextScope draft_scope(ForwardContext{*draft});
        require(&get_attn_backend() == draft_leaf, "draft context selection");
      }
      require(&get_attn_backend() == backend.get(), "target context restoration");
    }
    ForwardBatch batch;
    require(leaf->get_indexer_metadata(0, batch) == nullptr, "uninitialized metadata");
    rejected([&] { leaf->init_forward_metadata_out_graph(batch); });
    auto input = std::make_shared<QsaMetadataInput>();
    input->positions = {at::zeros({3, 4}, at::kLong)};
    input->request_indices = {at::zeros({2}, at::kInt)};
    batch.spec_info = input;
    batch.forward_mode = ForwardMode::DECODE;
    rejected([&] { leaf->init_forward_metadata_out_graph(batch); });
    batch.forward_mode = ForwardMode::TARGET_VERIFY;
    leaf->init_forward_metadata_out_graph(batch, true);
    auto first = leaf->forward_metadata;
    require(dynamic_cast<QsaIndexerMetadata*>(first.get()) != nullptr,
            "typed metadata allocation");
    require(leaf->get_indexer_metadata(5, batch) != nullptr, "indexer metadata hook");
    leaf->init_forward_metadata_out_graph(batch, true);
    require(first != leaf->forward_metadata, "each captured step needs stable storage");
    auto warmup = std::dynamic_pointer_cast<QsaIndexerMetadata>(leaf->forward_metadata);
    warmup->ranks.emplace_back();
    warmup->row_request_indices.push_back(at::zeros({4}, at::kInt));
    std::weak_ptr<QsaIndexerMetadata> warmup_lifetime = warmup;
    warmup.reset();
    backend->on_after_cuda_graph_warmup();
    require(warmup_lifetime.expired(), "warmup metadata must be released");
    auto* next = dynamic_cast<QsaIndexerMetadata*>(leaf->get_indexer_metadata(5, batch));
    require(next && next->ranks.empty() && next->row_request_indices.empty(),
            "warmup must leave metadata ready for the next in-graph invocation");
    backend->on_after_cuda_graph_warmup();
    require(leaf->get_indexer_metadata(5, batch) != nullptr,
            "repeated warmup preserves typed metadata");
    input->graph_owned = true;
    auto bucket = std::make_shared<QsaIndexerMetadata>();
    bucket->ranks.emplace_back();
    input->captured_metadata = bucket;
    leaf->init_forward_metadata_out_graph(batch);
    require(leaf->forward_metadata == bucket, "replay selects the bucket metadata");
    auto second_input = std::make_shared<QsaMetadataInput>(*input);
    auto second_bucket = std::make_shared<QsaIndexerMetadata>();
    second_input->captured_metadata = second_bucket;
    batch.spec_info = second_input;
    leaf->init_forward_metadata_out_graph(batch);
    require(leaf->forward_metadata == second_bucket && input->captured_metadata == bucket,
            "switching buckets preserves previously captured tensors");
    backend->on_after_cuda_graph_warmup();
    require(!second_input->captured_metadata && input->captured_metadata == bucket,
            "warmup releases only the active bucket metadata");
    std::weak_ptr<QsaIndexerMetadata> lifetime = bucket;
    bucket.reset();
    input->captured_metadata.reset();
    require(lifetime.expired(), "backend must not retain destroyed ordinary graph buckets");
    batch.spec_info = input;
    input->positions[0] = at::zeros({3, 5}, at::kLong);
    rejected([&] { leaf->init_forward_metadata_out_graph(batch); });
    input->positions[0] = at::zeros({3, 4}, at::kLong);
    input->request_indices[0] = at::tensor({1, 2}, at::kInt);
    batch.forward_mode = ForwardMode::DRAFT_EXTEND_V2;
    leaf->init_forward_metadata_out_graph(batch, true);
    leaf->init_forward_metadata_in_graph(batch);
    auto extend = std::dynamic_pointer_cast<QsaIndexerMetadata>(leaf->forward_metadata);
    require(extend->ranks.empty(), "draft extend preserves its existing kernel path");
    require(at::equal(extend->row_request_indices.front(), at::tensor({1, 1, 2, 2}, at::kInt)),
            "draft extend expands request-major rows");
    leaf->on_after_cuda_graph_warmup();
    input->graph_owned = false;
    input->captured_metadata.reset();
    extend.reset();
    leaf->init_forward_metadata(batch);
    std::weak_ptr<AttentionMetadata> eager_lifetime = leaf->forward_metadata;
    leaf->init_forward_metadata(batch);
    require(eager_lifetime.expired(), "eager forwards must not accumulate captured metadata");
    ForwardContextScope context(ForwardContext{*backend});
    RadixAttention layer(2, 4, 0.5, 1, 2);
    auto q = at::zeros({1, 2, 4});
    batch.forward_mode = ForwardMode::DECODE;
    rejected([&] { (void)layer.forward(q, {}, {}, batch); });
    batch.forward_mode = ForwardMode::EXTEND;
    rejected([&] { (void)layer.forward(q, {}, {}, batch); });
    std::cout << "QSA backend selection, metadata and dispatch validation passed\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
