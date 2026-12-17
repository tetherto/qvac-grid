#include "qvac_grid/models/glm5_next/glm5_next_nextn.h"
#include "qvac_grid/models/glm5_next/glm5_next_weight_loader.h"
#include <ATen/Context.h>
#include <ATen/cuda/CUDAGraph.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cstdlib>
#include <iostream>

using namespace qvac_grid;
namespace {
void exact(const at::Tensor& actual, const at::Tensor& expected, const std::string& label) {
  if (actual.sizes() != expected.sizes() || actual.scalar_type() != expected.scalar_type() ||
      !at::equal(actual.contiguous().reshape({-1}).view(at::kByte),expected.contiguous().reshape({-1}).view(at::kByte)))
    throw std::runtime_error("NEXTN MoE differs from pinned upstream: " + label +
        " max_abs=" + std::to_string(actual.numel() ? (actual.to(at::kFloat)-expected.to(at::kFloat)).abs().max().item<double>() : 0));
}
}
int main() {
  try {
    const auto* manifest = std::getenv("QVAC_GRID_TEST_DSA_MANIFEST");
    const auto* model = std::getenv("QVAC_GRID_TEST_GLM5_NEXT_MODEL");
    const auto* fixture_directory = std::getenv("QVAC_GRID_TEST_GLM5_NEXT_NEXTN_MOE_FIXTURE");
    if (!manifest || !model || !fixture_directory) {
      std::cout << "QVAC_GRID_TEST_SKIPPED: NEXTN MoE fixture, checkpoint and package required\n"; return 77;
    }
    const c10::cuda::CUDAGuard guard(0);
    at::globalContext().setAllowTF32CuBLAS(false);
    const at::Device device(at::kCUDA,0);
    auto package = std::make_shared<AotKernelPackage>(KernelManifest::from_file(manifest),std::filesystem::path(manifest).parent_path());
    PackageKernels kernels(package,0);
    const auto config = Glm5NextConfig::from_model_directory(model);
    TorchCheckpoint checkpoint(model);
    int checks = 0;
    for (int rank = 0; rank < 4; ++rank) {
      ModelWeights weights;
      Glm5NextNextNMoE moe(weights,config,kernels,device,rank,4);
      glm5_next_load_checkpoint(weights,checkpoint,config.integer("num_hidden_layers"),false,
          config.integer("n_routed_experts"),config.integer("n_shared_experts"),true);
      TorchCheckpoint fixture(std::filesystem::path(fixture_directory)/("tp4rank"+std::to_string(rank)));
      for (int n : {0,1,4,8,16,17,32,33,65,257,512}) {
        const auto get = [&](int variant, const std::string& key) {
          return fixture.load("n"+std::to_string(n)+".v"+std::to_string(variant)+"."+key,device);
        };
        auto x = get(0,"input");
        const auto verify = [&](int variant, const StandardTopKOutput& routed, const at::Tensor& output) {
          const auto label = "rank="+std::to_string(rank)+" rows="+std::to_string(n)+" variant="+std::to_string(variant);
          exact(routed.router_logits,get(variant,"logits"),label+" logits");
          exact(routed.topk_weights,get(variant,"weights"),label+" weights");
          exact(routed.topk_ids,get(variant,"ids"),label+" ids");
          exact(output,get(variant,"output"),label+" output"); checks += 4;
        };
        for (int variant : {0,1}) {
          x.copy_(get(variant,"input"));
          auto routing = moe.route(x);
          auto output = moe.forward(x);
          verify(variant,routing,output);
          if (n && output.data_ptr() != x.data_ptr()) throw std::runtime_error("NEXTN MoE lost upstream inplace output");
        }
        if (n) {
          const c10::cuda::CUDAStreamGuard stream(c10::cuda::getStreamFromPool(false,0));
          C10_CUDA_CHECK(cudaDeviceSynchronize());
          at::cuda::CUDAGraph graph;
          graph.capture_begin(at::cuda::graph_pool_handle(),cudaStreamCaptureModeThreadLocal);
          auto routing = moe.route(x);
          auto output = moe.forward(x);
          graph.capture_end();
          for (int variant : {0,1}) {
            x.copy_(get(variant,"input")); graph.replay(); verify(variant,routing,output);
          }
        }
        std::cout << "PASS NEXTN MoE rank=" << rank << " rows=" << n << '\n';
      }
    }
    std::cout << "PASS " << checks << " exact NEXTN MoE checks, eager and changed-input graphs\n";
    return 0;
  } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
