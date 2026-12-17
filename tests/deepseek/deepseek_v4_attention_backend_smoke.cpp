#include "qvac_grid/models/deepseek_v4/deepseek_v4_attn_backend.h"
#include "qvac_grid/model_executor/forward_context.h"
#include "qvac_grid/layers/radix_attention.h"

#include <iostream>

using namespace qvac_grid;
namespace {
void require(bool condition, const char* message) {
  if (!condition) throw std::runtime_error(message);
}
}
int main() {
  try {
    DeepseekV4AttnBackend target, draft;
    ForwardBatch batch;
    batch.forward_mode = ForwardMode::TARGET_VERIFY;
    auto input = std::make_shared<DSV4MetadataInput>();
    input->metadata = std::make_shared<DSV4BackendMetadata>();
    auto& core = input->metadata->core;
    core.prefix_lens = at::tensor({7, 8}, at::kLong);
    core.c4_flashmla_scheduler_metadata = at::ones({2}, at::kInt);
    core.c4_flashmla_num_splits = at::ones({3}, at::kInt);
    batch.spec_info = input;
    target.init_forward_metadata_out_graph(batch, true);
    require(target.forward_metadata == input->metadata, "capture metadata ownership");
    require(target.get_indexer_metadata(0, batch) == input->metadata.get(),
        "indexer did not receive the selected metadata");
    auto retained = target.forward_metadata;
    {
      ForwardContextScope outer({target});
      try {
        ForwardContextScope inner({draft});
        ForwardBatch invalid;
        draft.init_forward_metadata_out_graph(invalid);
        throw std::runtime_error("missing input was accepted");
      } catch (const std::invalid_argument&) {}
      require(&get_attn_backend() == &target, "draft failure leaked its context");
      target.on_after_cuda_graph_warmup();
    }
    require(!has_forward_context(), "target context leaked");
    require(!core.c4_flashmla_scheduler_metadata.defined() &&
        !core.c4_flashmla_num_splits.defined(), "warmup schedule retained");
    require(core.prefix_lens.equal(at::tensor({7, 8}, at::kLong)),
        "warmup changed graph inputs");
    auto next = std::make_shared<DSV4MetadataInput>();
    next->metadata = std::make_shared<DSV4BackendMetadata>();
    batch.spec_info = next;
    target.init_forward_metadata_out_graph(batch);
    require(target.forward_metadata != retained, "metadata leaked between buckets");
    batch.spec_info = input;
    target.init_forward_metadata_out_graph(batch);
    require(target.forward_metadata == retained, "replay did not select captured metadata");
    require(!target.late_layer_num_tokens(batch), "V4 unexpectedly selected a late tail");
    bool tail_rejected = false;
    try { target.enter_late_layer_tail(batch); }
    catch (const std::logic_error&) { tail_rejected = true; }
    require(tail_rejected, "unimplemented V4.1 tail silently accepted");
    // The same backend owns ratio-1/2 metadata and graph schedules. Capture
    // and replay preserve storage, replace request values and discard warmup
    // plans without changing the caller's speculative envelope.
    auto low_input=std::make_shared<DSV4LowRatioInput>();
    low_input->metadata=std::make_shared<DSV4LowRatioMetadata>();
    auto& low=*low_input->metadata;
    low.decode=true;low.max_sequence_length=128;
    low.positions=at::zeros({2},at::kLong);
    low.requests=at::zeros({2},at::kLong);
    low.swa_locations=at::zeros({2},at::kInt);
    low.swa_indices=at::zeros({2,64},at::kInt);
    low.swa_lengths=at::ones({2},at::kInt);
    for(int ratio:{1,2}) {
      low.compressed_locations[ratio]=at::zeros({2},at::kLong);
      low.lengths[ratio]=at::ones({2},at::kInt);
      low.attention_lengths[ratio]=at::ones({2},at::kInt);
      low.schedules[ratio].metadata=at::ones({2},at::kInt);
      low.schedules[ratio].splits=at::ones({3},at::kInt);
    }
    batch.spec_info=low_input;target.init_forward_metadata(batch);
    require(target.forward_metadata==low_input->metadata,"low-ratio metadata ownership");
    require(target.get_indexer_metadata(0,batch)==low_input->metadata.get(),"low-ratio indexer metadata");
    auto live=std::make_shared<DSV4LowRatioMetadata>();
    live->decode=true;live->max_sequence_length=128;live->positions=at::zeros({2},at::kLong);
    live->requests=at::tensor({3,4},at::kLong);
    live->swa_locations=at::tensor({7,8},at::kInt);
    live->swa_indices=at::full({2,64},9,at::kInt);live->swa_lengths=at::full({2},10,at::kInt);
    for(int ratio:{1,2}) {
      live->compressed_locations[ratio]=at::full({2},11,at::kLong);
      live->lengths[ratio]=at::full({2},12,at::kInt);
      live->attention_lengths[ratio]=at::full({2},6,at::kInt);
    }
    auto query=at::ones({2,4,8},at::kBFloat16);
    const auto* padded_address=low.query_padding.query(query,64).data_ptr();
    const auto* length_address=low.attention_lengths[2].data_ptr();
    const auto* address=low.swa_indices.data_ptr();
    DeepseekV4AttnBackend::refresh_decode_graph_metadata(low,*live);
    require(low.swa_indices.data_ptr()==address && low.swa_indices.equal(live->swa_indices),"low-ratio replay changed storage or missed live values");
    require(low.requests.equal(live->requests) && low.lengths[2].equal(live->lengths[2]),"low-ratio replay request values");
    require(low.attention_lengths[2].data_ptr()==length_address &&
        low.attention_lengths[2].equal(live->attention_lengths[2]),"low-ratio replay attention lengths");
    require(low.query_padding.query(query,64).data_ptr()==padded_address,"low-ratio replay lost query padding");
    target.on_after_cuda_graph_warmup();
    require(low.query_padding.query(query,64).data_ptr()==padded_address,"warmup lost query padding");
    require(!low.schedules[1].metadata.defined() && !low.schedules[2].splits.defined(),"low-ratio warmup schedule retained");
    bool capacity_rejected=false;live->max_sequence_length=129;
    try {DeepseekV4AttnBackend::refresh_decode_graph_metadata(low,*live);}
    catch(const std::invalid_argument&) {capacity_rejected=true;}
    require(capacity_rejected,"low-ratio graph capacity change accepted");
    RadixAttention layer(1, 4, 0.5, 1, 0);
    bool rejected = false;
    try {
      target.forward_decode({}, {}, {}, layer, batch, true, nullptr);
    } catch (const std::invalid_argument&) { rejected = true; }
    require(rejected, "missing sparse inputs were accepted");
    std::cout << "DeepSeek backend lifecycle: PASS\n";
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
