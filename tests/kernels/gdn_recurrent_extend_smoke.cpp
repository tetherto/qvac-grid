#include "qvac_grid/layers/attention/gdn_kernel_dispatcher.h"
#include "qvac_grid/layers/attention/gdn_attention_metadata.h"
#include "qvac_grid/models/qwen4_exp/qwen_package_kernels.h"
#include "qvac_grid/model_loader/safetensors.h"
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime_api.h>
#include <ATen/cuda/CUDAGraph.h>
#include <iostream>
#include <cstring>
#include <stdexcept>
namespace {

at::Tensor load(const qvac_grid::SafetensorsFile& file, const std::string& name,
                const at::Device& device) {
  const qvac_grid::TensorInfo& info = file.tensor(name);
  at::ScalarType type;
  if (info.dtype == "BF16") type = at::kBFloat16;
  else if (info.dtype == "F32") type = at::kFloat;
  else if (info.dtype == "I32") type = at::kInt;
  else if (info.dtype == "I64") type = at::kLong;
  else throw std::runtime_error("unexpected fixture dtype " + info.dtype);
  at::Tensor host = at::empty(info.shape, at::TensorOptions().dtype(type));
  const auto bytes = file.data(name);
  if (bytes.size() != static_cast<std::size_t>(host.nbytes()))
    throw std::runtime_error("fixture size mismatch for " + name);
  std::memcpy(host.data_ptr(), bytes.data(), bytes.size());
  return host.to(device);
}

}  // namespace


int main(int argc, char** argv) {
  try {
    if (argc != 4) throw std::invalid_argument("usage: gdn_recurrent_extend_smoke MANIFEST DEVICE FIXTURE");
    const at::Device device(at::kCUDA, std::stoi(argv[2]));
    c10::cuda::CUDAGuard guard(device);
    const auto& kernels = qvac_grid::qwen_package_kernels(device.index(), argv[1]);
    qvac_grid::GDNKernelDispatcher dispatcher(kernels);
    const qvac_grid::SafetensorsFile fixture(argv[3]);
    int count = 0;
    for (; fixture.tensors().contains("case" + std::to_string(count) + ".q"); ++count) {
      const auto prefix = "case" + std::to_string(count) + ".";
      const auto get = [&](const char* name) { return load(fixture, prefix + name, device); };
      const auto q=get("q"), k=get("k"), v=get("v"), g=get("g"), beta=get("beta");
      auto indices=get("indices");
      const auto before=get("initial_state"), expected=get("state"), output=get("output");
      auto state=before.clone();
      const auto check = [&](const at::Tensor& actual) {
        if (!at::equal(actual,output) || !at::equal(state,expected))
          throw std::runtime_error(prefix + "recurrent output/state mismatch");
      };
      check(dispatcher.recurrent_extend(q,k,v,g,beta,state,indices));
      const auto strided = [](const at::Tensor& input) {
        auto shape=input.sizes().vec(); shape.back()*=2;
        auto backing=at::empty(shape,input.options());
        auto view=backing.slice(-1,1,shape.back(),2);
        view.copy_(input); return view;
      };
      state.copy_(before);
      check(dispatcher.recurrent_extend(strided(q),strided(k),strided(v),strided(g),
                                       strided(beta),state,strided(indices)));
      c10::cuda::getCurrentCUDAStream(device.index()).synchronize();
      const auto stream=c10::cuda::getStreamFromPool(false,device.index());
      c10::cuda::CUDAStreamGuard stream_guard(stream);
      at::cuda::CUDAGraph graph;
      graph.capture_begin();
      state.copy_(before);
      auto captured=dispatcher.recurrent_extend(q,k,v,g,beta,state,indices);
      graph.capture_end(); graph.replay(); stream.synchronize();
      check(captured);
      // Change the selected rows after capture: replay must consume device
      // indices, and leave every other pool row unchanged.
      indices.sub_(1);
      state.copy_(before);
      auto changed=dispatcher.recurrent_extend(q,k,v,g,beta,state,indices);
      auto changed_state=state.clone();
      graph.replay(); stream.synchronize();
      if (!at::equal(captured,changed) || !at::equal(state,changed_state))
        throw std::runtime_error(prefix + "dynamic graph state indices mismatch");
      std::cout << prefix << " output/state/strides/graph/dynamic indices exact\n";
    }
    if (count != 54) throw std::runtime_error("expected 54 recurrent extend cases");
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n'; return 1;
  }
}
