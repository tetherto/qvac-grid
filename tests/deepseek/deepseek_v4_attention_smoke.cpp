#include "qvac_grid/kernels/aot_kernel_package.h"
#include "qvac_grid/kernels/deep_gemm_aot.h"
#include "qvac_grid/kernels/package_kernels.h"
#include "qvac_grid/models/deepseek_v4/deepseek_aot_ops.h"
#include "qvac_grid/models/deepseek_v4/deepseek_v4_attention.h"
#include "qvac_grid/models/deepseek_v4/deepseek_v4_bounded_topk.h"
#include "qvac_grid/models/deepseek_v4/deepseek_v4_model_config.h"
#include "qvac_grid/models/deepseek_v4/deepseek_v4_weights.h"
#include "qvac_grid/kernels/flash_mla_aot.h"
#include "qvac_grid/model_loader/kernel_manifest.h"
#include "qvac_grid/layers/attention/mqa_logits_utils.h"
#include "deepseek_test_kv_allocator.h"

#include <ATen/ATen.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime_api.h>

#include <cstdint>
#include <memory>
#include <optional>
#include <utility>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {
std::uint64_t hash(const at::Tensor &value) {
  const at::Tensor bytes = value.cpu().contiguous().view(at::kByte);
  const auto *data = bytes.const_data_ptr<std::uint8_t>();
  std::uint64_t result = 14695981039346656037ULL;
  for (std::int64_t i = 0; i < bytes.numel(); ++i) {
    result ^= data[i];
    result *= 1099511628211ULL;
  }
  return result;
}
void require(bool value, const char *message) {
  if (!value)
    throw std::runtime_error(message);
}

void check_swa_prefix(qvac_grid::DeepseekV4MqaAttention& attention,
                      qvac_grid::DeepseekAotOps& ops,
                      const qvac_grid::DeepseekV4ModelConfig& config,
                      const at::Tensor& input, std::int64_t batch_size) {
  // A radix hit can end at a page boundary before the trailing SWA window.
  qvac_grid::DeepseekV4TokenToKvPool pool(
      config, batch_size, 1024, 2 * batch_size, 0, input.device(), 2 * batch_size);
  qvac_grid::test::DeepseekTestKvAllocator allocator(pool);
  const auto prefix = pool.layout().page_size;
  const auto length = prefix + config.sliding_window + 1;
  std::vector<qvac_grid::DeepseekV4MixedRow> rows;
  for (std::int64_t i = 0; i < batch_size; ++i) {
    const auto request = pool.allocate_request();
    require(request && pool.reserve(*request, length).has_value(),
            "cannot allocate paged attention fixture");
    pool.commit(*request, length);
    rows.push_back({*request, i * length, length, true, qvac_grid::DSV4PrefillMetadata{}});
  }
  const auto positions = at::arange(length, input.options().dtype(at::kLong));
  const auto packed_positions = positions.repeat({batch_size});
  const auto prompt = input.narrow(0, 0, batch_size)
                          .repeat_interleave(length, 0);
  const auto& request = rows.back().request;
  const auto prefix_positions =
      positions.narrow(0, prefix - config.sliding_window, config.sliding_window);
  const auto prefix_locations = pool.swa_locations(request, prefix_positions);
  const auto extend_positions = positions.slice(0, prefix);
  const auto extend_input = prompt.narrow(0, rows.back().offset + prefix, length - prefix);
  const auto complete_and_reuse_prefix = [&](std::uint8_t fill) {
    pool.swa_buffer(0).fill_(fill);
    if (batch_size == 1) {
      (void)attention.forward_prefill(prompt, positions, pool, request, {});
    } else {
      auto batch = rows;
      (void)attention.forward_mixed(prompt, packed_positions, pool, batch);
    }
    auto saved = ops.dequantize_k_cache_paged(
        pool.swa_buffer(0), prefix_locations, pool.layout().swa_page_size);
    auto warm =
        attention.forward_prefill(extend_input, extend_positions, pool, request, {});
    return std::pair{std::move(saved), std::move(warm)};
  };
  const auto first = complete_and_reuse_prefix(0);
  const auto second = complete_and_reuse_prefix(1);
  require(at::equal(first.first, second.first),
          "paged prefill left stale KV in a reusable SWA prefix");
  require(at::equal(first.second, second.second),
          "paged prefill changed warm attention with cache history");
  for (const auto& row : rows) allocator.release(row.request);
}
} // namespace

int main(int argc, char **argv) {
  try {
    const bool swa_prefix = argc == 6 && std::string_view(argv[5]) == "--swa-prefix";
    if (argc != 5 && !swa_prefix) {
      throw std::runtime_error("usage: deepseek_v4_attention_smoke MODEL "
                               "MANIFEST ARTIFACT_DIR DEVICE [--swa-prefix]");
    }
    require(std::getenv("CUDA_DISABLE_PTX_JIT") &&
                std::string(std::getenv("CUDA_DISABLE_PTX_JIT")) == "1",
            "CUDA_DISABLE_PTX_JIT=1 is required");
    constexpr std::int64_t kMib = 1024 * 1024;
    // The MQA logits utilities, checked on their arithmetic.
    namespace mql = qvac_grid::mqa_logits;
    require(mql::row_bytes(4096) == 16384 && mql::row_bytes(4097) == 17408,
            "MQA logits row alignment mismatch");
    require(!mql::needs_budget_check(8192, 976) &&
                mql::needs_budget_check(8192, 977),
            "MQA logits budget threshold mismatch");
    constexpr std::int64_t k80GiB = 80LL * 1024 * kMib;
    require(mql::static_budget_bytes(k80GiB, 0.75) == 4096 * kMib &&
                mql::static_budget_bytes(k80GiB, std::nullopt) ==
                    static_cast<std::int64_t>(k80GiB * 0.3),
            "MQA logits static budget mismatch");
    require(!mql::rows_per_chunk(8192, 16384, 128 * kMib) &&
                mql::rows_per_chunk(8192, 262144, 128 * kMib) == 512 &&
                mql::rows_per_chunk(3, 1000, 2999) == 2 &&
                !mql::rows_per_chunk(1, 1000000, 10),
            "MQA logits row chunk mismatch");
    require(mql::should_chunk(8192, 4096, [] { return std::int64_t{100}; }) ==
                    std::pair<bool, std::int64_t>{true, 100} &&
                mql::should_chunk(100, 100,
                                  []() -> std::int64_t {
                                    throw std::logic_error("budget queried");
                                  }) == std::pair<bool, std::int64_t>{false, 0},
            "MQA logits chunk decision mismatch");
    const auto bounded_plan = qvac_grid::detail::make_dsv4_bounded_topk_plan(
        4096, 1024, 64, 128, 64, 512, 64 * kMib, 4096);
    require(bounded_plan && bounded_plan->rows_per_chunk == 963 &&
                bounded_plan->pages_per_chunk == 128 &&
                bounded_plan->candidate_capacity == 4096,
            "bounded C4 Top-K plan mismatch");
    require(!qvac_grid::detail::make_dsv4_bounded_topk_plan(
                4096, 1024, 32, 128, 64, 512, 64 * kMib, 4096),
            "unsupported bounded Top-K shape was accepted");
    require(!qvac_grid::detail::make_dsv4_bounded_topk_plan(
                4096, 1024, 64, 128, 64, 512, 64 * kMib, 511),
            "undersized candidate capacity was accepted");
    const int device = std::stoi(argv[4]);
    c10::cuda::CUDAGuard guard(device);
    const auto config =
        qvac_grid::DeepseekV4ModelConfig::from_model_directory(argv[1]);
    qvac_grid::DeepseekV4Weights weights(argv[1], config, 0, 4,
                                   at::Device(at::kCUDA, device));
    weights.load_target(1);
    qvac_grid::AotKernelPackage package(qvac_grid::KernelManifest::from_file(argv[2]),
                                  argv[3]);
    package.preflight("DeepseekV4ForCausalLM", "sm90", 4);
    qvac_grid::DeepseekAotOps ops(package, device);
    // DeepGEMM kernels are compiled by the PackageKernels sidecar.
    qvac_grid::PackageKernels deep_gemm_kernels(
        std::shared_ptr<const qvac_grid::AotKernelPackage>(&package, [](const auto*) {}), device);
    qvac_grid::DeepGemmAot& deep_gemm = deep_gemm_kernels.deep_gemm();
    qvac_grid::FlashMlaAot flash_mla(package, device);
    qvac_grid::DeepseekV4MqaAttention attention(weights, config, ops, deep_gemm,
                                          flash_mla, 0, 0, 4);
    const auto options = at::TensorOptions()
                             .device(at::Device(at::kCUDA, device))
                             .dtype(at::kBFloat16);
    const at::Tensor input =
        at::sin(at::arange(5 * config.hidden_size, options.dtype(at::kFloat)) *
                0.001)
            .to(at::kBFloat16)
            .reshape({5, config.hidden_size})
            .contiguous();
    if (swa_prefix) {
      check_swa_prefix(attention, ops, config, input, 1);
      check_swa_prefix(attention, ops, config, input, 2);
      return 0;
    }
    const at::Tensor positions =
        at::tensor({0, 1, 7, 63, 4097}, options.dtype(at::kLong));
    const auto prepared = attention.prepare(input, positions);
    const at::Tensor projected = attention.forward_prefill(input, positions);
    require(prepared.q_lora.sizes() == at::IntArrayRef({5, config.q_lora_rank}),
            "q_lora shape mismatch");
    require(prepared.q.sizes() ==
                at::IntArrayRef(
                    {5, config.num_attention_heads / 4, config.head_dim}),
            "Q shape mismatch");
    require(prepared.kv.sizes() == at::IntArrayRef({5, config.head_dim}),
            "KV shape mismatch");
    require(projected.sizes() == at::IntArrayRef({5, config.hidden_size}),
            "attention projection shape mismatch");
    require(cudaDeviceSynchronize() == cudaSuccess,
            "DeepSeek MQA preparation failed");
    std::cout << "component=deepseek_v4_mqa_prepare\n"
              << "q_lora_sum="
              << prepared.q_lora.to(at::kFloat).sum().item<float>() << "\n"
              << "q_sum=" << prepared.q.to(at::kFloat).sum().item<float>()
              << "\n"
              << "kv_sum=" << prepared.kv.to(at::kFloat).sum().item<float>()
              << "\n"
              << "projected_sum="
              << projected.to(at::kFloat).sum().item<float>() << "\n"
              << "q_lora_fnv1a=" << hash(prepared.q_lora) << "\n"
              << "q_fnv1a=" << hash(prepared.q) << "\n"
              << "kv_fnv1a=" << hash(prepared.kv) << "\n"
              << "projected_fnv1a=" << hash(projected) << "\n";
    // The checkpoint's scale_fmt "ue8m0": wqkv_a, wq_b and wo_b quantize
    // their activations with power-of-two scales.
    require(hash(prepared.q_lora) == 13137827771620566658ULL,
            "q_lora numerical fixture mismatch");
    require(hash(prepared.q) == 15256104655800693737ULL,
            "query numerical fixture mismatch");
    require(hash(prepared.kv) == 12187716124998038530ULL,
            "KV numerical fixture mismatch");
    require(hash(projected) == 16774185915960896966ULL,
            "uncompressed attention numerical fixture mismatch");

    return 0;
  } catch (const std::exception &error) {
    std::cerr << "deepseek_v4_attention_smoke: FAIL: " << error.what() << '\n';
    return 1;
  }
}
