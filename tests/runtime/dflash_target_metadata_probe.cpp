#include "qvac_grid/layers/attention/gdn_attn_backend.h"
#include "qvac_grid/speculative/dflash_info.h"
#include "qvac_grid/utils/json.h"
#include <ATen/Parallel.h>
#include <iostream>
using namespace qvac_grid;
using V = json::Value;
namespace {
void tensor(const at::Tensor& t) {
  if (!t.defined()) { std::cout << "null"; return; }
  const auto h = t.to(at::kCPU, at::kLong).contiguous().flatten();
  std::cout << '[';
  for (std::int64_t i=0; i<h.numel(); ++i) {
    if(i) std::cout << ',';
    std::cout << h.const_data_ptr<std::int64_t>()[i];
  }
  std::cout << ']';
}
}
int main() {
  at::set_num_threads(1);
  GDNAttnBackend backend;
  for (std::string line; std::getline(std::cin,line);) try {
    const auto c=json::parse(line);
    const at::Device device(c.at("device").string());
    const auto n=c.at("n").integer(), width=c.at("width").integer();
    const auto capacity=c.at("capacity").integer(), mutation=c.at("mutation").integer();
    const auto options=at::TensorOptions().device(device).dtype(at::kLong);
    auto mapping=(at::arange(32,options)*3+mutation).to(at::kInt);
    backend.bind_request_state_resolver([mapping](const at::Tensor& ids) {
      return mapping.index_select(0,ids.to(at::kLong));
    },capacity);
    ForwardBatch batch;
    batch.batch_size=n;batch.device=device;batch.forward_mode=ForwardMode::TARGET_VERIFY;
    batch.input_ids=at::arange(n*width,options);
    batch.req_pool_indices=(at::arange(n,options)*2+mutation).remainder(32);
    if(c.at("strided").boolean())
      batch.req_pool_indices=at::stack({batch.req_pool_indices,batch.req_pool_indices},1).select(1,0);
    if(c.at("tracking").boolean())batch.mamba_track_indices=at::arange(n,options)+100+mutation;
    batch.spec_info=std::make_shared<DFlashVerifyInput>(batch.input_ids,at::Tensor{},width);
    backend.init_forward_metadata(batch);
    const auto prepared=backend.verify_metadata();
    const auto saved=prepared.cache_indices.clone();
    const auto slots=backend.forward_state_slots(n,batch.mamba_track_indices);
    TORCH_CHECK(prepared.cache_indices.is_same(slots.working) ||
        at::equal(prepared.cache_indices,slots.working),"working slots changed");
    TORCH_CHECK(prepared.target_verify && prepared.draft_tokens==width &&
        prepared.num_sequences==n && prepared.num_tokens==n*width &&
        !prepared.retrieve_parent_token.defined(),"uniform verify contract changed");
    // Feature-off and legacy prepared EAGLE metadata must not be reinitialized.
    auto ordinary=batch;ordinary.spec_info=std::make_shared<AttentionSpecInput>();
    const auto owner=backend.forward_metadata;
    backend.init_forward_metadata(ordinary);
    TORCH_CHECK(backend.forward_metadata==owner,"legacy metadata changed");
    // Reuse the same backend with a changed request table. Old graph/forward
    // outputs retain their original resolved storage and checkpoint absence.
    mapping.add_(7);
    backend.init_forward_metadata(batch);
    TORCH_CHECK(at::equal(prepared.cache_indices,saved),"old forward was overwritten");
    // Captured buckets must refresh live slots and restore their own metadata
    // after another bucket, including the -1 padded-state/query-tail rules.
    if (n > 0) {
    GDNAttnBackend graph_backend;
    auto graph_mapping = mapping.clone();
    graph_backend.bind_request_state_resolver([graph_mapping](const at::Tensor& requests) {
      return graph_mapping.index_select(0, requests.to(at::kLong));
    }, capacity);
    auto graph = batch;
    graph.can_run_decode_cuda_graph = true;
    graph.global_num_token_non_padded_cpu = n * width;
    graph_backend.init_forward_metadata_out_graph(graph, true);
    graph_backend.init_forward_metadata_in_graph(graph);
    const auto captured = graph_backend.forward_metadata;
    const auto static_slots = graph_backend.verify_metadata().cache_indices;
    auto other = graph;
    other.batch_size = n + 1;
    other.input_ids = at::zeros({(n + 1) * width}, options);
    other.req_pool_indices = at::zeros({n + 1}, options);
    other.mamba_track_indices = at::Tensor{};
    other.global_num_token_non_padded_cpu = (n + 1) * width;
    graph_backend.init_forward_metadata_out_graph(other, true);
    graph_mapping.add_(11);
    graph.global_num_token_non_padded_cpu = (n - 1) * width;
    graph_backend.init_forward_metadata_out_graph(graph);
    graph_backend.init_forward_metadata_in_graph(graph);
    auto expected = graph_mapping.index_select(0, graph.req_pool_indices);
    expected.slice(0, n - 1).fill_(-1);
    TORCH_CHECK(graph_backend.forward_metadata == captured &&
        graph_backend.verify_metadata().cache_indices.is_same(static_slots) &&
        at::equal(static_slots, expected), "captured recurrent slots were stale or rebound");
    TORCH_CHECK(at::equal(graph_backend.verify_metadata().query_start_loc,
        (at::arange(n + 1, options.dtype(at::kInt)) * width).clamp_max((n - 1) * width)),
        "captured recurrent query padding differs from T");
    }
    std::cout << '[';
    tensor(prepared.query_start_loc);std::cout << ',';tensor(slots.working);
    std::cout << ',';tensor(slots.track);std::cout << ',';tensor(slots.ring);
    std::cout << ',';tensor(prepared.intermediate_indices);
    std::cout << ',';tensor(backend.verify_metadata().cache_indices);
    std::cout << "]\n";
  } catch(const std::exception& e) {std::cerr<<e.what()<<'\n';return 1;}
}
