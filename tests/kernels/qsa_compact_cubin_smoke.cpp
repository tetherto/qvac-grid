#include <ATen/ATen.h>
#include <ATen/cuda/CUDAGraph.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda.h>
#include <cuda_runtime_api.h>
#include <torch/torch.h>

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <vector>

#include "qvac_grid/models/qwen4_exp/qwen_package_kernels.h"
#include "qvac_grid/models/qwen4_exp/qwen_mtp_sparse_indices.h"
#include "qvac_grid/kernels/triton_specialization.h"

int main(int argc, char** argv) {
  try {
    if (argc != 2) {
      std::cerr << "usage: " << argv[0] << " QWEN_PACKAGE_MANIFEST\n";
      return 2;
    }
    if (!torch::cuda::is_available()) throw std::runtime_error("CUDA unavailable");
    at::manual_seed(20260914);
    const at::Device device(at::kCUDA, 0);
    constexpr std::int64_t capacity = 131072;
    constexpr std::int64_t sequence_length = 10001;
    constexpr std::int64_t selected = 2054;
    constexpr std::int64_t valid = 2049;
    constexpr std::int64_t dimension = 256;
    const auto bf16 = at::TensorOptions().device(device).dtype(at::kBFloat16);
    const auto i32 = at::TensorOptions().device(device).dtype(at::kInt);

    at::Tensor key = at::zeros({capacity, 1, dimension}, bf16);
    at::Tensor value = at::zeros_like(key);
    key.narrow(0, 0, sequence_length)
        .copy_(at::randn({sequence_length, 1, dimension}, bf16));
    value.narrow(0, 0, sequence_length)
        .copy_(at::randn({sequence_length, 1, dimension}, bf16));
    const at::Tensor req_to_token = at::arange(capacity, i32).view({1, -1});
    const at::Tensor req_indices = at::zeros({1}, i32);
    at::Tensor indices = at::full({1, selected}, -1, i32);
    indices.narrow(1, 0, valid).copy_(at::arange(valid, i32).view({1, -1}));
    const at::Tensor lengths = at::full({1}, sequence_length, i32);
    const at::Tensor cu_key = at::tensor(
        std::vector<std::int32_t>{0, valid}, i32);
    at::Tensor packed_key = at::empty({selected, 1, dimension}, bf16);
    at::Tensor packed_value = at::empty_like(packed_key);

    // The Qwen4Exp kernel package compiles _compact_kv at run time.
    qvac_grid::PackageKernels& kernels =
        qvac_grid::qwen_package_kernels(device.index(), argv[1]);
    // qwen_sparse_kv_extraction_compact_triton for one request: grid
    // (batch, heads, cdiv(topk, 16)), num_warps=8. _compact_kv's pad_cols
    // argument (= topk) is ignored with ZERO_FILL=False but still passed.
    const auto launch_compact = [&](CUstream stream) {
      qvac_grid::TritonLaunchArgs args;
      args.pointer(key)
          .pointer(value)
          .pointer(req_to_token)
          .pointer(req_indices)
          .pointer(indices)
          .pointer(lengths)
          .pointer(cu_key)
          .pointer(packed_key)
          .pointer(packed_value)
          .constexpr_int(selected)               // topk
          .constexpr_int(1)                      // heads
          .constexpr_int(dimension)              // dim
          .constexpr_int(req_to_token.stride(0)) // req_stride
          .constexpr_int(indices.stride(0))      // idx_stride
          .integer(selected)                     // pad_cols
          .constexpr_int(16)                     // BLOCK_TOPK
          .constexpr_int(dimension)              // BLOCK_D
          .constexpr_bool(false)                 // ZERO_FILL
          .constexpr_int(4096);                  // BLOCK_INDICES
      kernels.launch_triton(
          "_compact_kv", args,
          "{'num_warps': 8, 'debug': False, 'instrumentation_mode': ''}",
          {1, 1, static_cast<std::uint32_t>((selected + 15) / 16)}, stream);
    };
    const auto previous_stream =
        c10::cuda::getCurrentCUDAStream(device.index());
    if (cudaStreamSynchronize(previous_stream.stream()) != cudaSuccess) {
      throw std::runtime_error("compact cubin setup synchronization failed");
    }
    // Eager launch first: a missing specialization is compiled outside the
    // capture. The graph replay below must then reproduce the result.
    launch_compact(reinterpret_cast<CUstream>(previous_stream.stream()));
    if (cudaStreamSynchronize(previous_stream.stream()) != cudaSuccess) {
      throw std::runtime_error("compact warm-up synchronization failed");
    }
    packed_key.zero_();
    packed_value.zero_();
    if (cudaStreamSynchronize(previous_stream.stream()) != cudaSuccess) {
      throw std::runtime_error("compact reset synchronization failed");
    }
    const auto stream = c10::cuda::getStreamFromPool(false, device.index());
    c10::cuda::setCurrentCUDAStream(stream);
    at::cuda::CUDAGraph graph(true);
    graph.capture_begin(
        at::cuda::graph_pool_handle(), cudaStreamCaptureModeThreadLocal);
    launch_compact(reinterpret_cast<CUstream>(stream.stream()));
    graph.capture_end();
    if (!graph.has_graph_exec()) graph.instantiate();  // LibTorch 2.14 keep_graph
    graph.replay();
    if (cudaStreamSynchronize(stream.stream()) != cudaSuccess) {
      throw std::runtime_error("compact cubin synchronization failed");
    }
    c10::cuda::setCurrentCUDAStream(previous_stream);

    const at::Tensor selected_long =
        indices.narrow(1, 0, valid).flatten().to(at::kLong);
    const at::Tensor expected_key = key.index_select(0, selected_long);
    const at::Tensor expected_value = value.index_select(0, selected_long);
    double key_error =
        (packed_key.narrow(0, 0, valid).to(at::kFloat) -
         expected_key.to(at::kFloat))
            .abs()
            .max()
            .item<double>();
    double value_error =
        (packed_value.narrow(0, 0, valid).to(at::kFloat) -
         expected_value.to(at::kFloat))
            .abs()
            .max()
            .item<double>();
    // MTP appends three draft columns after the padded selection.
    // Replay into different sentinels so omitted rows cannot pass by reuse.
    auto frozen = at::full({1, selected - 3}, -1, i32);
    frozen.narrow(1, 0, valid - 3)
        .copy_(at::arange(valid - 3, i32).view({1, -1}));
    const auto captured = at::full({1}, valid - 3, i32);
    const auto first = qvac_grid::lookup_mtp_sparse_indices(
        frozen, captured, captured, 3);
    if (first[0][selected - 3].item<int>() != valid - 3 ||
        first[0][selected - 2].item<int>() != -1 ||
        first[0][selected - 1].item<int>() != -1 ||
        frozen[0][selected - 4].item<int>() != -1)
      throw std::runtime_error("MTP lookup did not mask future tail columns");
    indices.copy_(qvac_grid::lookup_mtp_sparse_indices(
        frozen, captured, captured + 2, 3));
    packed_key.fill_(-17);
    packed_value.fill_(19);
    graph.replay();
    if (cudaStreamSynchronize(previous_stream.stream()) != cudaSuccess)
      throw std::runtime_error("padded-tail replay synchronization failed");
    key_error = std::max(key_error,
        (packed_key.narrow(0, 0, valid).to(at::kFloat) -
         expected_key.to(at::kFloat)).abs().max().item<double>());
    value_error = std::max(value_error,
        (packed_value.narrow(0, 0, valid).to(at::kFloat) -
         expected_value.to(at::kFloat)).abs().max().item<double>());
    std::cout << "component=qsa_compact_cubin_graph\n"
              << "valid_tokens=" << valid << "\n"
              << "key_max_abs_error=" << key_error << "\n"
              << "value_max_abs_error=" << value_error << "\n";
    return key_error == 0.0 && value_error == 0.0 ? 0 : 3;
  } catch (const std::exception& error) {
    std::cerr << error.what() << "\n";
    return 4;
  }
}
