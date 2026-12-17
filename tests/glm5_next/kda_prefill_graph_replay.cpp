#include "qvac_grid/layers/attention/kda_prefill_graph.h"
#include "qvac_grid/kernels/autotune_table.h"
#include "qvac_grid/models/qwen4_exp/qwen_package_kernels.h"
#include "qvac_grid/model_loader/torch_checkpoint.h"
#include "qvac_grid/model_executor/multi_device_cuda_graph.h"
#include <c10/cuda/CUDAGuard.h>
#include <fstream>
#include <iostream>
#include <utility>
using namespace qvac_grid;
namespace {
std::vector<std::int64_t> ints(const json::Value& x) {
  std::vector<std::int64_t> r; for(const auto& v:x.array()) r.push_back(v.integer()); return r;
}
void exact(const at::Tensor& x,const at::Tensor& y,const std::string& name) {
  if(x.sizes()!=y.sizes() || x.scalar_type()!=y.scalar_type() ||
      !at::equal(x.contiguous().view(at::kByte),y.contiguous().view(at::kByte)))
    throw std::runtime_error(name+" differs from pinned static KDA chain");
}
}
int main(int argc,char** argv) {
  try {
    const auto* manifest=argc==4?argv[1]:std::getenv("QVAC_GRID_TEST_MARLIN_MANIFEST");
    const auto* path=argc==4?argv[3]:std::getenv("QVAC_GRID_TEST_KDA_PREFILL_GRAPH_FIXTURE");
    if(!manifest || !path) { std::cout<<"QVAC_GRID_TEST_SKIPPED: KDA prefill fixture and manifest required\n"; return 77; }
    const auto index_device=argc==4?std::stoi(argv[2]):0;
    const at::Device device(at::kCUDA,index_device); const c10::cuda::CUDAGuard guard(device);
    const auto& kernels=qwen_package_kernels(index_device,manifest);
    std::ifstream stream(std::string(path)+"/cases.json");
    auto cases=json::parse(std::string(std::istreambuf_iterator<char>(stream),{}));
    TorchCheckpoint fixture(path);
    std::int64_t local_requests = 0;
    for (const auto& row : cases.array())
      local_requests = std::max(local_requests, static_cast<std::int64_t>(
          row.object().at("lengths").array().size()));
    const auto local_limit = kda_prefill_graph_request_limit(local_requests);
    for (const auto& [cap, track] : {std::pair{kda_prefill_graph_max_seqs, true},
                                    std::pair{local_limit, true}, std::pair{local_limit, false}}) {
      std::unique_ptr<KDAPrefillGraphMetadata> metadata;
      std::unique_ptr<MultiDeviceCudaGraph> graph;
      std::unique_ptr<FlashInferKDAPrefill> flashinfer;
      at::Tensor input,a,b,al,dt,weight,conv,state;
      std::int64_t bucket=0,index=0;
      for(const auto& row:cases.array()) {
        const auto& c=row.object(); const auto p="case"+std::to_string(index++)+".";
        const auto get=[&](const char* n){return fixture.load(p+n,device);};
        const auto next=c.at("bucket").integer();
        const bool fi=c.contains("backend") && c.at("backend").string()=="flashinfer";
        const bool capture=next!=bucket;
        if(capture) {
          graph.reset(); bucket=next;
          metadata=std::make_unique<KDAPrefillGraphMetadata>(bucket,track,device,cap,fi);
          if(fi && !flashinfer) flashinfer=std::make_unique<FlashInferKDAPrefill>(kernels,-5.0);
          input=get("input"); a=get("a"); b=get("b"); al=get("al"); dt=get("dt");
          weight=get("weight"); conv=get("conv"); state=get("state");
        }
        // Fixed-size state/parameter buffers are reused across changing batch plans.
        if(conv.sizes()!=get("conv").sizes()) throw std::runtime_error("fixture changed physical state capacity");
        const auto restore=[&] {
          input.copy_(get("input")); a.copy_(get("a")); b.copy_(get("b")); al.copy_(get("al")); dt.copy_(get("dt"));
          weight.copy_(get("weight")); conv.copy_(get("conv")); state.copy_(get("state"));
        };
        restore();
        const auto lengths = ints(c.at("lengths"));
        const auto prefixes = ints(c.at("prefixes"));
        const auto slots = get("slots");
        if (track)
          metadata->fill(lengths, prefixes, slots, ints(c.at("track_lengths")),
              ints(c.at("track_slots")), 3);
        else
          metadata->fill(lengths, prefixes, slots);
        if (cap == kda_prefill_graph_max_seqs) {
          exact(metadata->packed,get("packed"),p+"tables");
          exact(metadata->batch.has_initial_state,get("initial"),p+"initial state flags");
        }
        AutotuneTable tuning(json::Value(json::Value::Object{{"triton",c.at("tuning")}}));
        const auto run=[&] {return metadata->forward(kernels,tuning,input,weight,conv,state,a,b,al,dt,-5.0,
            fi?flashinfer.get():nullptr);};
        const auto check=[&](const at::Tensor& out,const std::string& mode) {
          const auto expected = [&](const char* before, const char* after) {
            auto result = get(after);
            if (track) return result;
            // Only live state slots are written when the cache has no snapshot buffer.
            const auto indices = slots.to(at::kLong);
            return get(before).index_copy_(0, indices, result.index_select(0, indices));
          };
          exact(out, get("output"), p+mode+" output");
          exact(conv, expected("conv", "conv_after"), p+mode+" conv");
          exact(state, expected("state", "state_after"), p+mode+" recurrence/snapshots");
        };
        check(run()," eager"); restore();
        if(capture) { graph=std::make_unique<MultiDeviceCudaGraph>(std::vector<int>{index_device}); graph->capture(run); restore(); }
        graph->replay(); graph->synchronize(); check(graph->output()," graph");
        std::cout<<"PASS "<<p<<" request limit "<<cap<<" track "<<track<<": static tables/output/state/snapshots eager and changed-plan graph\n";
      }
      if(index!=8 && index!=16) throw std::runtime_error("incomplete KDA graph fixtures");
    }
  } catch(const std::exception& e) { std::cerr<<e.what()<<'\n'; return 1; }
}
