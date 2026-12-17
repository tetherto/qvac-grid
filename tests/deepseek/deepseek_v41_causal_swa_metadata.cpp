#include "qvac_grid/models/deepseek_v4/deepseek_v4_attn_backend.h"
#include "qvac_grid/kernels/aot_kernel_package.h"
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAFunctions.h>
#include <ATen/cuda/CUDAGraph.h>
#include <c10/cuda/CUDAStream.h>
#include <cstdlib>
#include <iostream>

using namespace qvac_grid;
namespace {
void check(bool value,const char* message) {if(!value)throw std::runtime_error(message);}
void expect(const std::pair<at::Tensor,at::Tensor>& output,
            const std::vector<std::int32_t>& rows,const std::vector<std::int32_t>& lengths) {
  auto indices=output.first.cpu(),actual_lengths=output.second.cpu();
  check(at::equal(indices.slice(1,0,4),at::tensor(rows,at::kInt).view({4,4})),
        "causal metadata lost newest-first positions or the request mapping");
  check(at::all(indices.slice(1,4)==-1).item<bool>(),"aligned SWA padding must stay invalid");
  check(at::equal(actual_lengths,at::tensor(lengths,at::kInt)),"causal window lengths differ");
}
}
int main() {
  const char* path=std::getenv("QVAC_GRID_TEST_DEEPSEEK_V41_PACKAGE");
  if(!path || !*path || c10::cuda::device_count()==0)return 77;
  try {
    c10::cuda::CUDAGuard guard(0);
    AotKernelPackage package(KernelManifest::from_file(std::filesystem::path(path)/"manifest.json"),path);
    DeepseekAotOps ops(package,0);
    auto table=at::arange(256,256+3*64,at::kInt).view({3,64});table[0].zero_();
    table[1][1]=700;table[1][3]=900;table[2][6]=600;table=table.cuda();
    auto mapping=at::arange(1024,at::kLong)*2;mapping[700]=13;mapping[900]=17;mapping[600]=19;mapping=mapping.cuda();
    auto requests=at::tensor({1L,1L,2L,0L},at::kLong).cuda();
    auto positions=at::tensor({0L,2L,7L,1L},at::kLong).cuda();
    expect(deepseek_v41_causal_swa_metadata(ops,table,mapping,requests,positions,4),
           {640,-1,-1,-1,644,13,640,-1,782,19,778,776,0,0,-1,-1},{1,3,4,2});
    // Changed positions, including a sliding-window boundary and padding slot,
    // use the same kernel identity without retaining the preceding batch.
    positions.copy_(at::tensor({4L,5L,1L,0L},at::kLong).cuda());
    expect(deepseek_v41_causal_swa_metadata(ops,table,mapping,requests,positions,4),
           {648,17,644,13,650,648,17,644,770,768,-1,-1,0,-1,-1,-1},{4,4,2,1});
    auto stream=c10::cuda::getStreamFromPool(false,0);
    c10::cuda::CUDAStreamGuard stream_guard(stream);
    stream.synchronize();
    at::cuda::CUDAGraph graph;graph.capture_begin(at::cuda::graph_pool_handle());
    auto captured=deepseek_v41_causal_swa_metadata(ops,table,mapping,requests,positions,4);
    graph.capture_end();graph.replay();
    expect(captured,{648,17,644,13,650,648,17,644,770,768,-1,-1,0,-1,-1,-1},{4,4,2,1});
    positions.copy_(at::tensor({0L,2L,7L,1L},at::kLong).cuda());
    requests.copy_(at::tensor({2L,1L,1L,0L},at::kLong).cuda());
    graph.replay();
    expect(captured,{768,-1,-1,-1,644,13,640,-1,654,652,650,648,0,0,-1,-1},{1,3,4,2});
    // The backend's complete decode metadata must read changed lengths,
    // request rows and pool mappings from one captured graph. Cross both a
    // compression boundary and the long-context region of the serving gate.
    DSV4LowRatioMetadata metadata;metadata.decode=true;
    metadata.positions=at::tensor({0L,2047L,8191L,0L},at::kLong).cuda();
    metadata.request_slots=at::tensor({1L,1L,2L,0L},at::kLong).cuda();
    metadata.raw_locations=at::tensor({16384L,18431L,40959L,0L},at::kLong).cuda();
    metadata.request_table=at::arange(3*16384,at::kInt).view({3,16384}).cuda();
    metadata.request_table[0].zero_();
    metadata.full_to_swa=(at::arange(3*16384,at::kLong)*2).cuda();
    auto verify=[&] {
      auto pos=metadata.positions.cpu(),req=metadata.request_slots.cpu();
      auto raw=metadata.raw_locations.cpu(),table=metadata.request_table.cpu();
      auto mapping=metadata.full_to_swa.cpu();
      std::vector<std::int32_t> indices,lengths;
      for(int i=0;i<4;++i) {
        const auto position=pos[i].item<std::int64_t>();
        lengths.push_back(std::min<std::int64_t>(position+1,4));
        for(int j=0;j<4;++j)indices.push_back(position<j ? -1 :
            mapping[table[req[i].item<std::int64_t>()][position-j].item<std::int32_t>()].item<std::int64_t>());
      }
      expect({metadata.swa_indices,metadata.swa_lengths},indices,lengths);
      check(at::equal(metadata.requests.cpu(),req),"captured request rows are stale");
      check(at::equal(metadata.swa_locations.cpu(),mapping.index_select(0,raw).to(at::kInt)),
            "captured output locations are stale");
      for(int ratio:{1,2}) {
        const auto causal=pos+1;
        check(at::equal(metadata.compressed_locations[ratio].cpu(),
              low_ratio_compression_locations(ratio,causal,raw)),"captured compression boundary is stale");
        const auto expected=at::floor_divide(causal,ratio).to(at::kInt);
        check(at::equal(metadata.lengths[ratio].cpu(),expected),"captured indexer lengths are stale");
        check(at::equal(metadata.attention_lengths[ratio].cpu(),expected.clamp(1,2048)),
              "captured attention lengths are stale");
      }
    };
    prepare_low_ratio_decode_metadata(ops,metadata,4,2048);stream.synchronize();
    at::cuda::CUDAGraph decode_graph;
    decode_graph.capture_begin(at::cuda::graph_pool_handle());
    prepare_low_ratio_decode_metadata(ops,metadata,4,2048);
    decode_graph.capture_end();decode_graph.replay();verify();
    metadata.positions.copy_(at::tensor({8192L,2048L,16383L,0L},at::kLong).cuda());
    metadata.request_slots.copy_(at::tensor({2L,1L,1L,0L},at::kLong).cuda());
    metadata.raw_locations.copy_(at::tensor({40960L,18432L,32767L,0L},at::kLong).cuda());
    metadata.request_table[2][8192].fill_(17);metadata.full_to_swa[17].fill_(29);
    decode_graph.replay();verify();
    std::cout<<"V41 causal SWA: two changed-input batches, request/window boundaries and aligned padding exact\n";
  } catch(const std::exception& error) {std::cerr<<error.what()<<'\n';return 1;}
}
