#include "qvac_grid/layers/attention/flashinfer_gdn_kernel.h"
#include "qvac_grid/layers/attention/gdn_attention_metadata.h"
#include "qvac_grid/layers/attention/gdn_kernel_dispatcher.h"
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
    if (argc != 4) throw std::invalid_argument("usage: flashinfer_gdn_decode_smoke MANIFEST DEVICE FIXTURE");
    const at::Device device(at::kCUDA, std::stoi(argv[2]));
    c10::cuda::CUDAGuard guard(device);
    const auto& kernels = qvac_grid::qwen_package_kernels(device.index(), argv[1]);
    qvac_grid::FlashInferGDNKernel kernel(kernels);
    const qvac_grid::SafetensorsFile fixture(argv[3]);
    int count = 0;
    for (; fixture.tensors().contains("case" + std::to_string(count) + ".q"); ++count) {
      const auto prefix = "case" + std::to_string(count) + ".";
      const auto get = [&](const char* name) { return load(fixture, prefix + name, device); };
      const auto q=get("q"), k=get("k"), v=get("v"), a=get("a"), b=get("b");
      const auto alog=get("a_log"), dt=get("dt_bias"), indices=get("indices");
      const auto before=get("initial_state"), expected=get("state"), output=get("output");
      const bool pool=get("state_pool").cpu().item<std::int64_t>() != 0;
      auto state=before.clone();
      if (q.size(3) != 128 || v.size(3) != 128) {
        bool rejected = false;
        try { (void)kernel.decode(q,k,v,a,b,alog,dt,state,indices,pool); }
        catch (const std::invalid_argument& e) {
          rejected = std::string(e.what()).find("head dimensions 128 only") != std::string::npos;
        }
        if (!rejected) throw std::runtime_error("unqualified head width accepted");
        rejected = false;
        try {
          qvac_grid::GDNKernelDispatcher invalid(kernels, {"flashinfer","triton","triton"},
              qvac_grid::GDNKernelConfig{device,q.size(2),v.size(2),q.size(3),v.size(3)});
        } catch (const std::invalid_argument&) { rejected = true; }
        if (!rejected) throw std::runtime_error("unqualified dispatcher head width accepted");
        std::cout << prefix << " unqualified width rejected before compilation\n";
        continue;
      }
      const auto check = [&](const at::Tensor& actual) {
        if (!at::equal(actual,output) || !at::equal(state,expected))
          throw std::runtime_error(prefix + "FlashInfer decode output/state mismatch");
      };
      check(kernel.decode(q,k,v,a,b,alog,dt,state,indices,pool));
      const auto strided = [](const at::Tensor& input) {
        auto shape = input.sizes().vec(); shape.back() *= 2;
        auto backing = at::empty(shape, input.options());
        auto view = backing.slice(-1, 1, shape.back(), 2);
        view.copy_(input); return view;
      };
      state.copy_(before);
      check(kernel.decode(strided(q),strided(k),strided(v),strided(a),strided(b),
                          strided(alog),strided(dt),state,strided(indices),pool));
      int major = 0;
      if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device.index()) != cudaSuccess)
        throw std::runtime_error("device capability query failed");
      if (pool == (major >= 10)) {
        qvac_grid::GDNKernelDispatcher dispatcher(kernels, {"flashinfer","triton","triton"},
            qvac_grid::GDNKernelConfig{device,q.size(2),v.size(2),q.size(3),v.size(3)});
        const auto mixed = at::cat({q.flatten(1),k.flatten(1),v.flatten(1)}, 1);
        state.copy_(before);
        check(dispatcher.packed_decode(mixed,a.flatten(1),b.flatten(1),alog,dt,state,indices,
                                      q.size(2),q.size(3),v.size(3)));
      }
      c10::cuda::getCurrentCUDAStream(device.index()).synchronize();
      const auto stream = c10::cuda::getStreamFromPool(false, device.index());
      c10::cuda::CUDAStreamGuard stream_guard(stream);
      at::cuda::CUDAGraph graph;
      graph.capture_begin();
      state.copy_(before);
      auto captured=kernel.decode(q,k,v,a,b,alog,dt,state,indices,pool);
      graph.capture_end(); graph.replay(); stream.synchronize();
      check(captured);
      std::cout << prefix << " output/state/strides/graph bit-identical\n";
    }
    if (count != 12) throw std::runtime_error("expected twelve FlashInfer decode cases");
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n'; return 1;
  }
}
