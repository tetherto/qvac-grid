#include "qvac_grid/layers/attention/flashinfer_gdn_kernel.h"
#include "qvac_grid/layers/attention/gdn_attention_metadata.h"
#include "qvac_grid/layers/attention/gdn_kernel_dispatcher.h"
#include "qvac_grid/models/qwen4_exp/qwen_package_kernels.h"
#include "qvac_grid/model_loader/safetensors.h"
#include <c10/cuda/CUDAGuard.h>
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
    if (argc != 4) throw std::invalid_argument("usage: flashinfer_gdn_mtp_smoke MANIFEST DEVICE FIXTURE");
    const at::Device device(at::kCUDA, std::stoi(argv[2]));
    c10::cuda::CUDAGuard guard(device);
    qvac_grid::FlashInferGDNKernel kernel(qvac_grid::qwen_package_kernels(device.index(), argv[1]));
    for (const auto shape : {qvac_grid::GDNKernelConfig{device,0,24,128,128},
                             qvac_grid::GDNKernelConfig{device,8,23,128,128},
                             qvac_grid::GDNKernelConfig{device,8,24,0,128}}) {
      bool rejected = false;
      try {
        qvac_grid::GDNKernelDispatcher invalid(
            qvac_grid::qwen_package_kernels(device.index(), argv[1]),
            {"triton","flashinfer","flashinfer"},shape);
      } catch (const std::invalid_argument&) { rejected = true; }
      if (!rejected) throw std::runtime_error("invalid GDN head configuration accepted");
    }
    const qvac_grid::SafetensorsFile fixture(argv[3]);
    int count = 0;
    for (; fixture.tensors().contains("case" + std::to_string(count) + ".q"); ++count) {
      const auto prefix = "case" + std::to_string(count) + ".";
      const auto get = [&](const char* name) { return load(fixture, prefix + name, device); };
      const auto q=get("q"), k=get("k"), v=get("v"), a=get("a"), b=get("b");
      const auto alog=get("a_log"), dt=get("dt_bias"), indices=get("indices");
      const auto before=get("initial_state"), expected=get("state"), expected_inter=get("intermediate");
      const bool disable=get("disable_state_update").cpu().item<std::int64_t>() != 0;
      auto state=before.clone(), inter=at::full_like(expected_inter, -19.);
      const auto output=kernel.target_verify(q,k,v,a,b,alog,dt,state,indices,inter,disable);
      if (!at::equal(output,get("output")) || !at::equal(state,expected) || !at::equal(inter,expected_inter))
        throw std::runtime_error(prefix + "FlashInfer MTP output/state mismatch");
      // Projection slices carry noncontiguous strides and may start at an
      // unaligned offset; the compiled recipe must receive prepared inputs.
      const auto strided = [](const at::Tensor& input) {
        auto shape = input.sizes().vec(); shape.back() *= 2;
        auto backing = at::empty(shape, input.options());
        auto view = backing.slice(-1, 1, shape.back(), 2);
        view.copy_(input); return view;
      };
      state.copy_(before); inter.fill_(-19.);
      const auto sliced = kernel.target_verify(strided(q),strided(k),strided(v),
          strided(a),strided(b),strided(alog),strided(dt),state,strided(indices),inter,disable);
      if (!at::equal(sliced,get("output")) || !at::equal(state,expected) || !at::equal(inter,expected_inter))
        throw std::runtime_error(prefix + "FlashInfer MTP strided input mismatch");
      // A contiguous 16-byte offset satisfies the old check, but violates
      // the 32-byte FlashInfer input alignment contract.
      auto storage = at::empty({alog.numel() + 4}, alog.options());
      auto offset_log = storage.narrow(0, 4, alog.numel());
      offset_log.copy_(alog);
      state.copy_(before); inter.fill_(-19.);
      const auto aligned = kernel.target_verify(q,k,v,a,b,offset_log,dt,state,indices,inter,disable);
      if (!at::equal(aligned,get("output")) || !at::equal(state,expected) || !at::equal(inter,expected_inter))
        throw std::runtime_error(prefix + "FlashInfer MTP 32-byte alignment mismatch");
      if (disable) {
        const auto B = q.size(0), T = q.size(1);
        auto batch = qvac_grid::GatedDeltaBatch::target_verify_step(
            indices, T, at::arange(B, indices.options()));
        const auto packed = [&](const at::Tensor& tensor) {
          return tensor.flatten(0, 1).unsqueeze(0);
        };
        for (const auto& backends : {
            qvac_grid::LinearAttnBackends{"flashinfer", "triton", "flashinfer"},
            qvac_grid::LinearAttnBackends{"triton", "flashinfer", "flashinfer"}}) {
          if (backends.prefill == "flashinfer" && v.size(2) <= 16) continue;
          qvac_grid::GDNKernelDispatcher dispatcher(
              qvac_grid::qwen_package_kernels(device.index(), argv[1]),
              backends,
              qvac_grid::GDNKernelConfig{device,q.size(2),v.size(2),q.size(3),v.size(3)});
          state.copy_(before); inter.fill_(-19.);
          auto result = dispatcher.target_verify(packed(q),packed(k),packed(v),
              a.flatten(0,1),b.flatten(0,1),alog,dt,state,inter,batch,false);
          if (!at::equal(result,packed(get("output"))) || !at::equal(state,before) ||
              !at::equal(inter,expected_inter))
            throw std::runtime_error(prefix + "dispatcher FlashInfer verify mismatch");
        }
        for (int layout = 0; layout < 3; ++layout) {
          // Direct positional rows, permuted pool-owned rows, and a graph
          // bucket whose padded tail exceeds the intermediate pool.
          if (layout == 2 && B == 1) continue;
          const auto pool_rows = layout == 1 ? B + 2 : layout == 2 ? B - 1 : B;
          auto shape = expected_inter.sizes().vec(); shape[0] = pool_rows;
          auto pool = at::full(shape, -19., expected_inter.options());
          auto expected_pool = pool.clone();
          batch.intermediate_indices = layout == 1
              ? at::arange(1, B + 1, indices.options()).flip(0).contiguous()
              : at::arange(B, indices.options());
          if (layout == 1)
            expected_pool.index_copy_(0, batch.intermediate_indices.to(at::kLong), expected_inter);
          else expected_pool.copy_(expected_inter.narrow(0, 0, pool_rows));
          state.copy_(before);
          const auto run = [&] {
            return kernel.target_verify(packed(q),packed(k),packed(v),a.flatten(0,1),
                b.flatten(0,1),alog,dt,state,pool,batch,layout == 1);
          };
          auto result = run();
          if (!at::equal(result,packed(get("output"))) || !at::equal(state,before) ||
              !at::equal(pool,expected_pool))
            throw std::runtime_error(prefix + "packed verify pool layout " + std::to_string(layout));
          c10::cuda::getCurrentCUDAStream(device.index()).synchronize();
          const auto verify_stream = c10::cuda::getStreamFromPool(false, device.index());
          c10::cuda::CUDAStreamGuard verify_guard(verify_stream);
          at::cuda::CUDAGraph verify_graph;
          verify_graph.capture_begin();
          pool.fill_(-19.);
          result = run();
          verify_graph.capture_end(); verify_graph.replay(); verify_stream.synchronize();
          if (!at::equal(result,packed(get("output"))) || !at::equal(state,before) ||
              !at::equal(pool,expected_pool))
            throw std::runtime_error(prefix + "packed verify graph layout " + std::to_string(layout));
        }
      }
      c10::cuda::getCurrentCUDAStream(device.index()).synchronize();
      // Warmed recipe must replay without compiling or loading during capture.
      const auto stream = c10::cuda::getStreamFromPool(false, device.index());
      c10::cuda::CUDAStreamGuard stream_guard(stream);
      at::cuda::CUDAGraph graph;
      graph.capture_begin();
      state.copy_(before); inter.fill_(-19.);
      auto captured=kernel.target_verify(q,k,v,a,b,alog,dt,state,indices,inter,disable);
      graph.capture_end(); graph.replay(); stream.synchronize();
      if (!at::equal(captured,get("output")) || !at::equal(state,expected) || !at::equal(inter,expected_inter))
        throw std::runtime_error(prefix + "FlashInfer MTP graph mismatch");
      std::cout << prefix << " output/state/intermediate/graph bit-identical\n";
    }
    if (!count) throw std::runtime_error("empty GDN fixture");
    return 0;
  } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
