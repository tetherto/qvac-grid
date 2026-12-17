#include "qvac_grid/models/deepseek_v4/deepseek_v4_attn_backend.h"
#include "qvac_grid/kernels/aot_kernel_package.h"
#include "qvac_grid/models/deepseek_v4/deepseek_aot_ops.h"
#include "qvac_grid/models/deepseek_v4/deepseek_v4_attention.h"
#include "qvac_grid/models/deepseek_v4/deepseek_v4_model_config.h"
#include "qvac_grid/models/deepseek_v4/deepseek_v4_request_cache.h"
#include "deepseek_test_kv_allocator.h"
#include "qvac_grid/model_loader/kernel_manifest.h"
#include "qvac_grid/model_executor/multi_device_cuda_graph.h"

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAGraph.h>
#include <c10/cuda/CUDAGuard.h>

#include <algorithm>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void require(bool value, const char* message) {
  if (!value) throw std::runtime_error(message);
}

}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc != 5) {
      throw std::runtime_error(
          "usage: deepseek_v4_graph_metadata_smoke MODEL MANIFEST "
          "ARTIFACT_DIR DEVICE");
    }
    const char* ptx_jit = std::getenv("CUDA_DISABLE_PTX_JIT");
    require(ptx_jit != nullptr && std::string(ptx_jit) == "1",
            "CUDA_DISABLE_PTX_JIT=1 is required");
    const int device = std::stoi(argv[4]);
    c10::cuda::CUDAGuard guard(device);
    const qvac_grid::DeepseekV4ModelConfig config =
        qvac_grid::DeepseekV4ModelConfig::from_model_directory(argv[1]);
    qvac_grid::AotKernelPackage package(
        qvac_grid::KernelManifest::from_file(argv[2]), argv[3]);
    package.preflight("DeepseekV4ForCausalLMDSpark", "sm90", 4);
    qvac_grid::DeepseekAotOps ops(package, device);
    constexpr std::int64_t kMaxRequests = 8;
    constexpr std::int64_t kContext = 1024;
    constexpr std::int64_t kBlock = 6;
    qvac_grid::DeepseekV4TokenToKvPool cache(
        config, kMaxRequests, kContext, 64, kBlock,
        at::Device(at::kCUDA, device), 64);
    qvac_grid::test::DeepseekTestKvAllocator allocator(cache);

    std::vector<qvac_grid::DeepseekV4RequestAllocation> requests;
    std::vector<std::int64_t> prefixes;
    for (std::int64_t index = 0; index < kMaxRequests; ++index) {
      auto request = cache.allocate_request();
      require(request.has_value(), "cannot allocate metadata request");
      const std::int64_t prefix = 257 + index;
      require(cache.reserve(*request, kContext, false).has_value(),
              "cannot reserve metadata request");
      requests.push_back(*request);
      prefixes.push_back(prefix);
    }

    const auto cpu_i64 = at::TensorOptions().device(at::kCPU).dtype(at::kLong);
    std::int64_t total_nodes = 0;
    for (std::int64_t bucket = 1; bucket <= kMaxRequests; ++bucket) {
      std::vector<qvac_grid::DeepseekV4RequestAllocation> active_requests(
          requests.begin(), requests.begin() + bucket);
      std::vector<std::int64_t> active_prefixes(
          prefixes.begin(), prefixes.begin() + bucket);
      qvac_grid::DeepseekV4AttnBackend backend(ops, config, cache);
      auto input = std::make_shared<qvac_grid::DSV4MetadataInput>();
      input->metadata = std::make_shared<qvac_grid::DSV4BackendMetadata>();
      auto& metadata = input->metadata->core;
      metadata = qvac_grid::make_dsv4_attn_metadata_batch(
          config, cache, active_requests, active_prefixes, kBlock);
      qvac_grid::ForwardBatch batch;
      batch.forward_mode = qvac_grid::ForwardMode::TARGET_VERIFY;
      batch.spec_info = input;
      backend.init_forward_metadata(batch);
      backend.on_after_cuda_graph_warmup();
      qvac_grid::MultiDeviceCudaGraph graph(
          {device}, at::cuda::graph_pool_handle());
      graph.capture([&]() {
        backend.init_forward_metadata_in_graph(batch);
        return metadata.raw_out_loc;
      });

      for (auto& prefix : active_prefixes) ++prefix;
      metadata.prefix_lens.copy_(
          at::tensor(active_prefixes, cpu_i64).to(at::Device(at::kCUDA, device)),
          true);
      graph.replay();
      graph.synchronize();
      total_nodes += static_cast<std::int64_t>(graph.node_count());

      const at::Tensor seq = metadata.seq_lens_causal.cpu();
      const at::Tensor positions = metadata.positions_causal.cpu();
      const at::Tensor raw = metadata.raw_out_loc.cpu();
      const at::Tensor page_table = metadata.page_table.cpu();
      const at::Tensor request_to_token =
          cache.request_pool().req_to_token().cpu();
      const at::Tensor c4 = metadata.c4_topk_lengths_raw.cpu();
      const at::Tensor c128 = metadata.c128_topk_lengths_raw.cpu();
      const at::Tensor c4_clamp1 = metadata.c4_topk_lengths_clamp1.cpu();
      const at::Tensor c4_sparse = metadata.c4_sparse_topk_lengths.cpu();
      const at::Tensor c128_clamp1 = metadata.c128_topk_lengths_clamp1.cpu();
      const auto* seq_data = seq.const_data_ptr<std::int32_t>();
      const auto* pos_data = positions.const_data_ptr<std::int32_t>();
      const auto* raw_data = raw.const_data_ptr<std::int64_t>();
      const auto* c4_data = c4.const_data_ptr<std::int32_t>();
      const auto* c128_data = c128.const_data_ptr<std::int32_t>();
      const auto* c4_clamp1_data = c4_clamp1.const_data_ptr<std::int32_t>();
      const auto* c4_sparse_data = c4_sparse.const_data_ptr<std::int32_t>();
      const auto* c128_clamp1_data = c128_clamp1.const_data_ptr<std::int32_t>();
      const auto* mapping = request_to_token.const_data_ptr<std::int32_t>();
      const auto* pages = page_table.const_data_ptr<std::int32_t>();
      for (std::int64_t request = 0; request < bucket; ++request) {
        const std::int64_t slot = active_requests[request].request.slot;
        for (std::int64_t column = 0; column < kBlock; ++column) {
          const std::int64_t row = request * kBlock + column;
          const std::int64_t expected_seq =
              active_prefixes[request] + column + 1;
          const std::int32_t expected_raw =
              mapping[slot * request_to_token.stride(0) + expected_seq - 1];
          require(seq_data[row] == expected_seq &&
                      pos_data[row] == expected_seq - 1 &&
                      raw_data[row] == expected_raw &&
                      c4_data[row] == expected_seq / 4 &&
                      c128_data[row] == expected_seq / 128,
                  "captured DSV4 raw metadata differs from upstream layout");
          require(pages[row * page_table.stride(0)] ==
                      mapping[slot * request_to_token.stride(0)] / 256,
                  "captured DSV4 page table differs from request mapping");
          // clamp1 = max(raw, 1) and c4_sparse = min(clamp1, index_topk).
          const std::int32_t c4_raw = c4_data[row];
          const std::int32_t c128_raw = c128_data[row];
          require(c4_clamp1_data[row] == std::max(c4_raw, 1) &&
                      c4_sparse_data[row] ==
                          std::min(std::max(c4_raw, 1),
                                   static_cast<std::int32_t>(
                                       config.index_topk)) &&
                      c128_clamp1_data[row] == std::max(c128_raw, 1),
                  "captured DSV4 clamped Top-K lengths differ from upstream");
        }
      }
      require(graph.output().data_ptr() == metadata.raw_out_loc.data_ptr(),
              "captured raw metadata output address changed");
      require(metadata.c4_topk_v2_metadata.defined() &&
                  metadata.c4_topk_v2_metadata.dim() == 2 &&
                  metadata.c4_topk_v2_metadata.size(0) ==
                      metadata.c4_topk_lengths_raw.size(0) + 1 &&
                  metadata.c4_topk_v2_metadata.size(1) == 2 &&
                  metadata.c4_topk_v2_metadata.scalar_type() == at::kInt,
              "captured Top-K v2 plan has an unexpected layout");

      // Replay with sequence lengths below one compressed token: the raw
      // lengths reach 0 while every FlashMLA length stays >= 1, and the
      // page-index rows keep >= 64 columns of -1 so the single scheduled
      // block is fully masked.
      {
        std::vector<std::int64_t> short_prefixes(
            static_cast<std::size_t>(bucket));
        for (std::int64_t request = 0; request < bucket; ++request)
          short_prefixes[static_cast<std::size_t>(request)] = 1 + request;
        metadata.prefix_lens.copy_(
            at::tensor(short_prefixes, cpu_i64)
                .to(at::Device(at::kCUDA, device)));
        graph.replay();
        graph.synchronize();
        const at::Tensor short_seq = metadata.seq_lens_causal.cpu();
        const at::Tensor short_c4 = metadata.c4_topk_lengths_raw.cpu();
        const at::Tensor short_c4_clamp1 =
            metadata.c4_topk_lengths_clamp1.cpu();
        const at::Tensor short_c4_sparse =
            metadata.c4_sparse_topk_lengths.cpu();
        const at::Tensor short_c128 = metadata.c128_topk_lengths_raw.cpu();
        const at::Tensor short_c128_clamp1 =
            metadata.c128_topk_lengths_clamp1.cpu();
        const at::Tensor short_c128_pages =
            metadata.c128_page_indices.cpu().contiguous();
        require(short_c128_pages.dim() == 3 &&
                    short_c128_pages.size(2) >= 64,
                "C128 page indices narrower than one FlashMLA block");
        const auto* short_seq_data = short_seq.const_data_ptr<std::int32_t>();
        const auto* short_c4_data = short_c4.const_data_ptr<std::int32_t>();
        const auto* short_c4_clamp1_data =
            short_c4_clamp1.const_data_ptr<std::int32_t>();
        const auto* short_c4_sparse_data =
            short_c4_sparse.const_data_ptr<std::int32_t>();
        const auto* short_c128_data =
            short_c128.const_data_ptr<std::int32_t>();
        const auto* short_c128_clamp1_data =
            short_c128_clamp1.const_data_ptr<std::int32_t>();
        const auto* short_pages_data =
            short_c128_pages.const_data_ptr<std::int32_t>();
        const std::int64_t page_width = short_c128_pages.size(2);
        bool saw_zero_c4 = false;
        for (std::int64_t row = 0; row < bucket * kBlock; ++row) {
          const std::int32_t expected_seq = static_cast<std::int32_t>(
              short_prefixes[static_cast<std::size_t>(row / kBlock)] +
              row % kBlock + 1);
          const std::int32_t c4_raw = expected_seq / 4;
          saw_zero_c4 = saw_zero_c4 || c4_raw == 0;
          require(short_seq_data[row] == expected_seq &&
                      short_c4_data[row] == c4_raw &&
                      short_c4_clamp1_data[row] == std::max(c4_raw, 1) &&
                      short_c4_sparse_data[row] == std::max(c4_raw, 1) &&
                      short_c128_data[row] == 0 &&
                      short_c128_clamp1_data[row] == 1,
                  "short-sequence DSV4 lengths are not clamped like upstream");
          for (std::int64_t column = 0; column < 64; ++column) {
            require(short_pages_data[row * page_width + column] == -1,
                    "C128 page indices for an empty request are not masked");
          }
        }
        require(saw_zero_c4, "short-sequence replay did not cover c4 raw 0");
        metadata.prefix_lens.copy_(
            at::tensor(active_prefixes, cpu_i64)
                .to(at::Device(at::kCUDA, device)));
        graph.replay();
        graph.synchronize();
      }

      if (bucket >= 2) {
        std::reverse(active_requests.begin(), active_requests.end());
        std::reverse(active_prefixes.begin(), active_prefixes.end());
        std::vector<std::int64_t> rebound_slots;
        rebound_slots.reserve(static_cast<std::size_t>(bucket * kBlock));
        for (const auto& request : active_requests)
          rebound_slots.insert(rebound_slots.end(), kBlock,
                               request.request.slot);
        metadata.request_slots.copy_(at::tensor(rebound_slots, cpu_i64)
                                         .to(at::Device(at::kCUDA, device)));
        metadata.prefix_lens.copy_(at::tensor(active_prefixes, cpu_i64)
                                       .to(at::Device(at::kCUDA, device)));
        graph.replay();
        graph.synchronize();
        const at::Tensor rebound_raw = metadata.raw_out_loc.cpu();
        const auto* rebound_data = rebound_raw.const_data_ptr<std::int64_t>();
        for (std::int64_t request = 0; request < bucket; ++request) {
          const auto slot = active_requests[request].request.slot;
          for (std::int64_t column = 0; column < kBlock; ++column) {
            const auto expected = mapping[
                slot * request_to_token.stride(0) +
                active_prefixes[request] + column];
            require(rebound_data[request * kBlock + column] == expected,
                    "captured DSV4 metadata did not rebind request slots");
          }
        }
      }
    }
    // Padding must remain a sink even when device-side prefix progression
    // advances every row, and must not need a lease at full live capacity.
    for (const std::int64_t width : {std::int64_t{1}, kBlock}) {
      std::cerr << "padding replay width=" << width << '\n';
      auto sink = cache.allocate_padding_request();
      require(sink && sink->request.slot == 0, "padding took a live lease");
      require(cache.reserve(*sink, kContext, false).has_value(),
              "full-capacity padding reserve failed");
      auto padded = qvac_grid::make_dsv4_attn_metadata_batch(
          config, cache, {requests.front(), *sink}, {257, 257}, width);
      if (width == 1) padded.forward_mode = qvac_grid::ForwardMode::DECODE;
      qvac_grid::refresh_dsv4_attn_metadata(ops, config, cache, padded);
      qvac_grid::MultiDeviceCudaGraph graph({device}, at::cuda::graph_pool_handle());
      graph.capture([&]() {
        qvac_grid::refresh_dsv4_attn_metadata(ops, config, cache, padded);
        return padded.raw_out_loc;
      });
      for (int wave = 0; wave < 3; ++wave) {
        padded.prefix_lens.add_(1);
        graph.replay();
        graph.synchronize();
        require(padded.seq_lens_causal.narrow(0, width, width).eq(1).all().item<bool>(),
                "graph replay revived padded sequence lengths");
        for (const auto& field : {padded.positions_causal, padded.raw_out_loc,
                                  padded.swa_out_cache_loc}) {
          require(field.narrow(0, width, width).eq(0).all().item<bool>(),
                  "graph padding escaped the sink");
        }
        require(padded.seq_lens_causal[0].item<int>() == 259 + wave,
                "padding changed a live sequence length");
      }
      cache.release(*sink);
      require(cache.active(requests.front()), "padding released a live lease");
    }
    // A width-one verify batch must keep prefill plans; ordinary decode
    // explicitly selects DecodePlan, whose live GPU fields cross boundaries.
    auto one_verify = qvac_grid::make_dsv4_attn_metadata_batch(
        config, cache, requests, prefixes, 1);
    qvac_grid::refresh_dsv4_attn_metadata(ops, config, cache, one_verify);
    require(one_verify.c4_verify_compress_metadata.plan.defined() &&
                !one_verify.c4_decode_compress_metadata.plan.defined(),
            "one-token verify was mistaken for ordinary decode");
    auto decode = qvac_grid::make_dsv4_attn_metadata_batch(
        config, cache, requests, prefixes, 1);
    decode.forward_mode = qvac_grid::ForwardMode::DECODE;
    qvac_grid::refresh_dsv4_attn_metadata(ops, config, cache, decode);
    require(!decode.c4_verify_compress_metadata.plan.defined(),
            "ordinary decode built a verify plan");
    qvac_grid::MultiDeviceCudaGraph decode_graph({device}, at::cuda::graph_pool_handle());
    decode_graph.capture([&]() {
      qvac_grid::refresh_dsv4_attn_metadata(ops, config, cache, decode);
      return decode.c4_decode_compress_metadata.plan;
    });
    const auto* stable_plan = decode.c4_decode_compress_metadata.plan.data_ptr();
    for (int wave = 0; wave < 6; ++wave) {
      std::vector<std::int64_t> live_prefixes{1, 3, 126, 127, 128, 254, 255, 768};
      std::vector<std::int64_t> slots;
      for (std::size_t row = 0; row < requests.size(); ++row) {
        live_prefixes[row] += wave;
        slots.push_back(requests[(row + wave) % requests.size()].request.slot);
      }
      decode.prefix_lens.copy_(at::tensor(live_prefixes, cpu_i64));
      decode.request_slots.copy_(at::tensor(slots, cpu_i64));
      decode_graph.replay();
      decode_graph.synchronize();
      const auto final_lengths = decode.seq_lens_causal.to(at::kLong);
      const auto c4 = ops.prepare_compress_decode_paged(
          decode.request_slots, cache.request_pool().req_to_token(), final_lengths,
          4, cache.layout().swa_page_size, cache.layout().c4_state_ring_size,
          cache.full_to_swa_index_mapping(), false);
      const auto c128 = ops.prepare_compress_decode_paged(
          decode.request_slots, cache.request_pool().req_to_token(), final_lengths,
          128, cache.layout().swa_page_size, cache.layout().c128_state_ring_size,
          cache.full_to_swa_index_mapping(), false);
      require(stable_plan == decode.c4_decode_compress_metadata.plan.data_ptr() &&
                  at::equal(decode.c4_decode_compress_metadata.plan, c4.plan) &&
                  at::equal(decode.c128_decode_compress_metadata.plan, c128.plan),
              "ordinary decode graph used stale phase/page/slot metadata");
    }
    std::cout << "deepseek_v4_graph_metadata_smoke: PASS buckets=1-8 nodes="
              << total_nodes << '\n';
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "deepseek_v4_graph_metadata_smoke: FAIL: "
              << error.what() << '\n';
    return 1;
  }
}
