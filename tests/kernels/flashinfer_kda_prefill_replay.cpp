#include "qvac_grid/layers/attention/flashinfer_kda_prefill.h"
#include "qvac_grid/layers/attention/kda_attn_backend.h"
#include "qvac_grid/kernels/autotune_table.h"
#include "qvac_grid/model_loader/torch_checkpoint.h"
#include <ATen/cuda/CUDAGraph.h>
#include <c10/cuda/CUDAGuard.h>
#include <iostream>

using namespace qvac_grid;
int main(int argc, char** argv) {
  try {
    if (argc != 4) throw std::invalid_argument("usage: flashinfer_kda_prefill_replay MANIFEST DEVICE FIXTURE");
    const at::Device device(at::kCUDA, std::stoi(argv[2]));
    c10::cuda::CUDAGuard guard(device);
    c10::cuda::CUDAStreamGuard stream(c10::cuda::getStreamFromPool(false, device.index()));
    auto package = std::make_shared<AotKernelPackage>(KernelManifest::from_file(argv[1]),
        std::filesystem::path(argv[1]).parent_path());
    PackageKernels kernels(package, device.index());
    TorchCheckpoint fixture(argv[3]);
    int cases = 0;
    for (; fixture.contains("case" + std::to_string(cases) + ".meta"); ++cases) {
      const auto prefix = "case" + std::to_string(cases) + ".";
      const auto get = [&](const std::string& name) { return fixture.load(prefix + name, device); };
      const auto meta = fixture.load(prefix + "meta", at::kCPU);
      FlashInferKDAPrefill kernel(kernels, fixture.load(prefix + "lower_bound", at::kCPU).item<double>());
      auto q = get("q"), k = get("k"), v = get("v"), g = get("gate"), b = get("beta");
      auto al = get("a_log"), dt = get("dt_bias"), state = get("state"), track = get("track");
      const auto slots = get("indices"), cu = get("cu_seqlens");
      FlashInferKDAPrefill::Checkpoints checkpoints{track, get("track_rows"),
          get("checkpoint_cu_starts"), get("checkpoint_indices"), meta[3].item<std::int64_t>()};
      // Replay the native dispatcher and host checkpoint planner against the
      // same recorded fixture, including non-contiguous pool slots.
      const auto cpu_cu=cu.to(at::kCPU).to(at::kLong).contiguous();
      const auto* offsets=cpu_cu.data_ptr<std::int64_t>();
      std::vector<std::int64_t> lengths, prefixes, tracked, destinations;
      for(std::int64_t i=0;i<cpu_cu.numel()-1;++i) {
        const auto len=offsets[i+1]-offsets[i];
        lengths.push_back(len); prefixes.push_back(i*256);
        tracked.push_back(len>256?i*256+257:-1); destinations.push_back(i+1);
      }
      const auto plan=make_kda_track_metadata(lengths,prefixes,tracked,destinations,device,
          meta[3].item<std::int64_t>(),true);
      if(!at::equal(plan.batch_rows,checkpoints.track_rows) ||
          !at::equal(plan.checkpoint_cu_starts,checkpoints.cu_starts) ||
          !at::equal(plan.checkpoint_indices,checkpoints.indices))
        throw std::runtime_error("native KDA checkpoint plan differs from upstream");
      auto batch=GatedDeltaBatch::extend(lengths,prefixes,slots);
      KDAKernelDispatcher dispatcher(kernels,{"triton","flashinfer","triton"},
          fixture.load(prefix+"lower_bound",at::kCPU).item<double>());
      // FlashInfer selects its own engine; this branch must not consult a
      // package's Triton tuning data (SM103 has none for chunked prefill).
      AutotuneTable tuning(json::parse("{}"));
      const auto forward = [&] { return kernel.forward(q,k,v,g,b,al,dt,state,slots,cu,&checkpoints); };
      const auto check = [&](const at::Tensor& output, const std::string& suffix) {
        for (const auto& pair : {std::pair{output, "output"}, {state, "state_out"}, {track, "track_out"}}) {
          const auto expected = get(std::string(pair.second) + suffix);
          if (pair.first.sizes() != expected.sizes() || pair.first.scalar_type() != expected.scalar_type() ||
              !at::equal(pair.first.contiguous().view(at::kByte), expected.contiguous().view(at::kByte)))
            throw std::runtime_error("FlashInfer KDA mismatch: " + prefix + pair.second + suffix);
        }
      };
      check(forward(), "");
      state.copy_(get("state")); track.copy_(get("track"));
      check(dispatcher.extend(tuning,q,k,v,g,b,al,dt,state,batch,
          fixture.load(prefix+"lower_bound",at::kCPU).item<double>(),track,plan.chunk_indices,&checkpoints).output, "");
      // Without snapshots the same core must leave the same final pool/output.
      state.copy_(get("state"));
      auto plain = kernel.forward(q,k,v,g,b,al,dt,state,slots,cu);
      check(plain, "");
      state.copy_(get("state")); track.copy_(get("track"));
      at::cuda::CUDAGraph graph;
      graph.capture_begin();
      auto output = forward();
      graph.capture_end();
      for (const auto& suffix : {std::string("2"), std::string("")}) {
        q.copy_(get("q" + suffix)); k.copy_(get("k" + suffix)); v.copy_(get("v" + suffix));
        g.copy_(get("gate" + suffix)); b.copy_(get("beta" + suffix));
        al.copy_(get("a_log" + suffix)); dt.copy_(get("dt_bias" + suffix));
        state.copy_(get("state" + suffix)); track.copy_(get("track" + suffix));
        graph.replay(); check(output, suffix);
      }
      std::cout << "PASS " << prefix << "eager/changed/restored graph output, pool, snapshots\n" << std::flush;
    }
    if (!cases) throw std::runtime_error("empty FlashInfer KDA fixture");
    std::cout << "PASS " << cases << " FlashInfer KDA cases\n";
    return 0;
  } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
