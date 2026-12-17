#include "qvac_grid/model_executor/model_runner.h"
#include "qvac_grid/managers/overlap_utils.h"
#include "qvac_grid/model_executor/cuda_graph_runner.h"
#include <c10/cuda/CUDAFunctions.h>
#include <filesystem>
#include <iostream>

using namespace qvac_grid;
namespace {
void require(bool ok, const char* message) {
  if (!ok) throw std::runtime_error(message);
}
class Graph final : public CudaGraphModel {
 public:
  explicit Graph(at::Tensor input): input_(std::move(input)) {}
  void prepare_capture() override { input_.zero_(); }
  at::Tensor prepare_replay(ForwardBatch& batch) override {
    input_.copy_(batch.input_ids);
    return {};
  }
  void restore_replay(ForwardBatch&, const at::Tensor&) override {}
  at::Tensor forward() override {
    auto logits=at::full({2,64},-100,input_.options().dtype(at::kFloat));
    return logits.scatter_(1,(input_+1).unsqueeze(1),100);
  }
 private:
  at::Tensor input_;
};
class Model final : public ExecutableModel {
 public:
  std::string_view architecture() const noexcept override { return "device-decode-test"; }
  std::int64_t vocab_size() const noexcept override { return 64; }
  void load_weights() override {}
  ModelRunnerOutput forward(ForwardBatch&,std::int64_t) override {
    throw std::runtime_error("device decode fell through to eager execution");
  }
  void prepare_decode_graph(ForwardBatch& batch,std::int64_t) override {
    // Request order changes between the two in-flight batches.
    auto expected=at::tensor(batch.req_pool_indices_cpu,at::kLong)*10+1;
    require(at::equal(batch.out_cache_loc.cpu(),expected),
            "shared decode did not use scheduler KV placement");
    ++launches;
  }
  CudaGraphInit cuda_graph_init() override {
    CudaGraphInit init;
    CudaGraphInit::Decode decode;
    decode.batch_sizes={2};
    decode.make_model=[](const DecodeGraphKey&) {
      return std::make_unique<Graph>(at::zeros({2},
          at::TensorOptions().device(at::kCUDA).dtype(at::kLong)));
    };
    init.decode=std::move(decode);
    return init;
  }
  int launches=0;
};
}
int main(int argc,char** argv) {
  if (!c10::cuda::device_count() || argc!=2 || !std::filesystem::exists(argv[1])) return 77;
  try {
    const std::filesystem::path manifest(argv[1]);
    auto package=std::make_shared<AotKernelPackage>(KernelManifest::from_file(manifest),manifest.parent_path());
    PackageKernels kernels(package,0);
    ModelRunnerConfig config;
    config.devices={0};config.state_slots=5;config.max_sequence_length=8;
    config.init_collectives=false;config.sampling_kernels=&kernels;
    config.sampling_backend=SamplingBackend::kPyTorch;
    Model* model=nullptr;
    ModelFactory factory;
    factory.make_model=[&](ModelRunner&) {
      auto value=std::make_unique<Model>();model=value.get();return value;
    };
    ModelRunner runner(config,factory);
    runner.initialize();runner.alloc_memory_pool();
    runner.init_attention_backends();runner.init_cuda_graphs();
    for (std::int64_t row : {1,2}) {
      runner.begin_external_sequence(row,row,0);
      const std::vector<std::int32_t> locations{static_cast<std::int32_t>(row*10+1)};
      runner.assign_kv_locations(row,0,locations);
    }
    ResolvedSamplingParameters params;params.top_k=1;
    std::vector<SamplingRow> rows(2);for (auto& row:rows) row.params=&params;
    const at::Device device(at::kCUDA,0);
    SamplingBatchInfo sampling(rows,64,device,nullptr,false);
    DecodeInput input;
    input.token_ids=at::tensor(std::vector<std::int64_t>{10,20},at::kLong).to(device);
    auto host=at::full({2},-1,at::TensorOptions().dtype(at::kLong).pinned_memory(true));
    input.host_token_ids={host.narrow(0,0,1),host.narrow(0,1,1)};
    const std::vector<std::int64_t> a{1,2},b{2,1},positions{0,0},seeds{-1,-1};
    auto first=runner.launch_decode_step(a,positions,{}, {},&sampling,&input);
    auto second=runner.launch_decode_step(b,positions,seeds,{},&sampling);
    require(model->launches==2 && host.eq(-1).all().item<bool>(),
            "first decode waited for prefill host collection");
    host.copy_(at::tensor(std::vector<std::int64_t>{10,20},at::kLong));
    require(first.input && first.input->host_token_ids[1].item<std::int64_t>()==20,
            "pending prefill host ownership was lost");
    const auto x=runner.decode_relay().collect(first),y=runner.decode_relay().collect(second);
    require(x[0].token_id==11 && x[1].token_id==21 && y[0].token_id==22 && y[1].token_id==12,
            "shared graph relay consumed stale or reordered prefill tokens");
    std::cout<<"PASS: shared runner KV placement, device prefill input, two in-flight graphs\n";
  } catch(const std::exception& e) {std::cerr<<e.what()<<'\n';return 1;}
}
