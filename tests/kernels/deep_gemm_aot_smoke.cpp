#include "qvac_grid/kernels/aot_kernel_package.h"
#include "qvac_grid/layers/quantization/fp8.h"
#include "qvac_grid/kernels/deep_gemm_aot.h"
#include "qvac_grid/kernels/package_kernels.h"
#include "qvac_grid/models/deepseek_v4/deepseek_aot_ops.h"
#include "qvac_grid/models/deepseek_v4/deepseek_v4_bounded_topk.h"
#include "qvac_grid/model_loader/kernel_manifest.h"

#include <ATen/ATen.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime_api.h>

#include <cstdlib>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>

namespace {

void require(bool condition, const char *message) {
  if (!condition)
    throw std::runtime_error(message);
}

} // namespace

int main(int argc, char **argv) {
  try {
    if (argc != 4) {
      throw std::runtime_error(
          "usage: deep_gemm_aot_smoke MANIFEST ARTIFACT_DIR DEVICE");
    }
    const char *ptx_jit = std::getenv("CUDA_DISABLE_PTX_JIT");
    require(ptx_jit != nullptr && std::string(ptx_jit) == "1",
            "CUDA_DISABLE_PTX_JIT=1 is required");
    const int device = std::stoi(argv[3]);
    c10::cuda::CUDAGuard guard(device);
    qvac_grid::AotKernelPackage package(qvac_grid::KernelManifest::from_file(argv[1]),
                                  argv[2]);
    package.preflight("DeepseekV4ForCausalLM", "sm90", 4);
    // DeepGEMM kernels are compiled by the PackageKernels sidecar.
    qvac_grid::PackageKernels deep_gemm_kernels(
        std::shared_ptr<const qvac_grid::AotKernelPackage>(&package, [](const auto*) {}), device);
    qvac_grid::DeepGemmAot& deep_gemm = deep_gemm_kernels.deep_gemm();

    at::manual_seed(17);
    const auto options =
        at::TensorOptions().device(at::kCUDA, device).dtype(at::kFloat);
    const at::Tensor input = at::randn({2, 257, 8}, options);
    const at::Tensor output = deep_gemm.transpose_fp32(input);
    require(output.sizes() == input.sizes(), "transpose changed logical shape");
    require(output.stride(1) == 1 && output.stride(2) == 260,
            "transpose did not produce upstream TMA-aligned strides");
    require(at::allclose(output, input, 0.0, 0.0),
            "DeepGEMM AOT transpose differs from upstream tensor layout copy");

    qvac_grid::DeepseekAotOps deepseek_ops(package, device);
    const auto bf16_options = options.dtype(at::kBFloat16);
    const at::Tensor a_source = at::randn({5, 4096}, bf16_options) * 0.1;
    const at::Tensor b_source = at::randn({256, 4096}, bf16_options) * 0.1;
    const auto [a_fp8, a_scale] =
        qvac_grid::per_token_group_quant_fp8(deepseek_ops.kernels(), a_source.contiguous(), 128);
    at::Tensor b_blocks =
        b_source.to(at::kFloat).view({2, 128, 32, 128}).permute({0, 2, 1, 3});
    at::Tensor b_scale = b_blocks.abs().amax({2, 3}).clamp_min(1.0e-10) / 448.0;
    at::Tensor b_fp8 = (b_blocks / b_scale.unsqueeze(-1).unsqueeze(-1))
                           .clamp(-448.0, 448.0)
                           .to(at::kFloat8_e4m3fn)
                           .permute({0, 2, 1, 3})
                           .reshape({256, 4096})
                           .contiguous();
    const at::Tensor gemm =
        deep_gemm.fp8_gemm(a_fp8, a_scale, b_fp8, b_scale.contiguous());
    const at::Tensor a_dequant =
        a_fp8.to(at::kFloat) * a_scale.repeat_interleave(128, 1);
    const at::Tensor b_dequant = b_fp8.to(at::kFloat).view({2, 128, 32, 128}) *
                                 b_scale.view({2, 1, 32, 1});
    const at::Tensor gemm_reference =
        at::matmul(a_dequant, b_dequant.reshape({256, 4096}).t())
            .to(at::kBFloat16);
    require(at::allclose(gemm, gemm_reference, 0.02, 0.02),
            "DeepGEMM AOT FP8 GEMM differs from dequantized reference");
    // The same B scales stored MN-major select the MN-major kernel, which
    // reads the same values: the output is identical.
    const at::Tensor b_scale_mn = b_scale.t().contiguous().t();
    require(b_scale_mn.stride(0) == 1 && b_scale_mn.stride(1) == 2,
            "MN-major B scales have unexpected strides");
    require(at::equal(deep_gemm.fp8_gemm(a_fp8, a_scale, b_fp8, b_scale_mn), gemm),
            "DeepGEMM AOT FP8 GEMM with MN-major B scales differs from K-major");

    const at::Tensor einsum_a_source =
        (at::randn({5, 2, 4096}, bf16_options) * 0.1).contiguous();
    const auto [einsum_a_fp8_flat, einsum_a_scale] =
        qvac_grid::per_token_group_quant_fp8(deepseek_ops.kernels(), einsum_a_source.flatten(0, 1), 128);
    const at::Tensor einsum_b_source =
        (at::randn({2, 1024, 4096}, bf16_options) * 0.1).contiguous();
    at::Tensor einsum_b_blocks = einsum_b_source.to(at::kFloat)
                                     .view({2, 8, 128, 32, 128})
                                     .permute({0, 1, 3, 2, 4});
    at::Tensor einsum_b_scale =
        einsum_b_blocks.abs().amax({3, 4}).clamp_min(1.0e-10) / 448.0;
    at::Tensor einsum_b_fp8 =
        (einsum_b_blocks / einsum_b_scale.unsqueeze(-1).unsqueeze(-1))
            .clamp(-448.0, 448.0)
            .to(at::kFloat8_e4m3fn)
            .permute({0, 1, 3, 2, 4})
            .reshape({2, 1024, 4096})
            .contiguous();
    const at::Tensor einsum = deep_gemm.fp8_einsum_bhr_hdr_bhd(
        einsum_a_fp8_flat.view({5, 2, 4096}), einsum_a_scale, einsum_b_fp8,
        einsum_b_scale.contiguous());
    const at::Tensor einsum_a_dequant =
        einsum_a_fp8_flat.to(at::kFloat) *
        einsum_a_scale.repeat_interleave(128, 1);
    const at::Tensor einsum_b_dequant =
        einsum_b_fp8.to(at::kFloat).view({2, 8, 128, 32, 128}) *
        einsum_b_scale.view({2, 8, 1, 32, 1});
    const at::Tensor einsum_reference =
        at::bmm(einsum_a_dequant.view({5, 2, 4096}).permute({1, 0, 2}),
                einsum_b_dequant.reshape({2, 1024, 4096}).transpose(1, 2))
            .permute({1, 0, 2})
            .to(at::kBFloat16);
    require(at::allclose(einsum, einsum_reference, 0.02, 0.02),
            "DeepGEMM AOT FP8 einsum differs from dequantized reference");

    const at::Tensor hc_residual = at::randn({65, 16384}, bf16_options);
    const at::Tensor hc_weight = at::randn({24, 16384}, options) * 0.01;
    const auto hc =
        deep_gemm.hc_prenorm(hc_residual, hc_weight.contiguous(), 1);
    const at::Tensor hc_small = at::randn({3, 16384}, bf16_options);
    const auto hc_split64 =
        deep_gemm.hc_prenorm(hc_small, hc_weight.contiguous(), 64);
    const at::Tensor hc_dot_reference =
        at::matmul(hc_residual.to(at::kFloat), hc_weight.t());
    const at::Tensor hc_square_reference =
        hc_residual.to(at::kFloat).square().sum(1);
    require(at::allclose(hc.dot, hc_dot_reference, 0.02, 0.02),
            "DeepGEMM AOT HC dot output differs from TF32 reference");
    require(at::allclose(hc.square_sum, hc_square_reference, 0.01, 0.01),
            "DeepGEMM AOT HC square sum differs from reference");
    const at::Tensor hc_small_dot_reference =
        at::matmul(hc_small.to(at::kFloat), hc_weight.t());
    const at::Tensor hc_small_square_reference =
        hc_small.to(at::kFloat).square().sum(1);
    require(
        at::allclose(hc_split64.dot.sum(0), hc_small_dot_reference, 0.02, 0.02),
        "DeepGEMM split-64 HC dot output differs from TF32 reference");
    require(at::allclose(hc_split64.square_sum.sum(0),
                         hc_small_square_reference, 0.01, 0.01),
            "DeepGEMM split-64 HC square sum differs from reference");

    const at::Tensor mqa_q = (at::randn({5, 64, 128}, options) * 0.1)
                                 .to(at::kFloat8_e4m3fn)
                                 .contiguous();
    const at::Tensor mqa_k = (at::randn({600, 128}, options) * 0.1)
                                 .to(at::kFloat8_e4m3fn)
                                 .contiguous();
    at::Tensor mqa_scale = at::zeros({600}, options);
    mqa_scale.copy_(at::rand({600}, options) * 0.2 + 0.9);
    const at::Tensor mqa_weights = at::randn({5, 64}, options).contiguous();
    const at::Tensor mqa_start = at::zeros({5}, options.dtype(at::kInt));
    const at::Tensor mqa_end =
        at::tensor({100, 256, 511, 512, 600}, options.dtype(at::kInt));
    const at::Tensor mqa = deep_gemm.fp8_mqa_logits(
        mqa_q, mqa_k, mqa_scale, mqa_weights, mqa_start, mqa_end, 640);
    at::Tensor mqa_reference =
        at::matmul(mqa_q.to(at::kFloat), mqa_k.to(at::kFloat).t());
    mqa_reference.relu_();
    mqa_reference.mul_(mqa_weights.unsqueeze(-1));
    mqa_reference = mqa_reference.sum(1) * mqa_scale.unsqueeze(0);
    for (std::int64_t row = 0; row < 5; ++row) {
      const std::int64_t end = mqa_end[row].item<std::int32_t>();
      require(at::allclose(mqa[row].narrow(0, 0, end),
                           mqa_reference[row].narrow(0, 0, end), 5.0e-3,
                           1.0e-3),
              "DeepGEMM AOT MQA logits differ from weighted-ReLU reference");
    }

    constexpr std::int64_t paged_tokens = 9000;
    constexpr std::int64_t page_size = 64;
    constexpr std::int64_t paged_pages =
        (paged_tokens + page_size - 1) / page_size;
    const at::Tensor paged_q = (at::randn({3, 1, 64, 128}, options) * 0.1)
                                   .to(at::kFloat8_e4m3fn)
                                   .contiguous();
    const at::Tensor paged_k = (at::randn({paged_tokens, 128}, options) * 0.1)
                                   .to(at::kFloat8_e4m3fn)
                                   .contiguous();
    const at::Tensor paged_scale =
        (at::rand({paged_tokens}, options) * 0.2 + 0.9).contiguous();
    const at::Tensor paged_weights = at::randn({3, 64}, options).contiguous();
    at::Tensor packed = at::zeros({paged_pages, page_size * (128 + 4)},
                                  options.dtype(at::kByte));
    // Each page row holds page_size FP8 keys followed by their float scales,
    // so pages are not contiguous with each other: view them per page and
    // copy the zero-padded token range in.
    const std::int64_t padded_tokens = paged_pages * page_size;
    packed.narrow(1, 0, page_size * 128)
        .view(at::kFloat8_e4m3fn)
        .view({paged_pages, page_size, 128})
        .copy_(at::constant_pad_nd(paged_k.view(at::kByte),
                                   {0, 0, 0, padded_tokens - paged_tokens})
                   .view(at::kFloat8_e4m3fn)
                   .view({paged_pages, page_size, 128}));
    packed.narrow(1, page_size * 128, page_size * 4)
        .view(at::kFloat)
        .view({paged_pages, page_size})
        .copy_(at::constant_pad_nd(paged_scale,
                                   {0, padded_tokens - paged_tokens})
                   .view({paged_pages, page_size}));
    const at::Tensor paged_lengths =
        at::tensor({511, 8192, static_cast<std::int32_t>(paged_tokens)},
                   options.dtype(at::kInt));
    const at::Tensor paged_table =
        at::arange(paged_pages, options.dtype(at::kInt))
            .unsqueeze(0)
            .contiguous();
    const at::Tensor repeated_table = paged_table.repeat({3, 1}).contiguous();
    const at::Tensor lengths_2d = paged_lengths.unsqueeze(1).contiguous();
    at::Tensor dense_paged = deep_gemm.fp8_paged_mqa_logits(
        paged_q, packed, paged_weights, lengths_2d, repeated_table,
        deepseek_ops.paged_mqa_metadata(lengths_2d), paged_pages * page_size);
    const at::Tensor paged_columns =
        at::arange(paged_pages * page_size, options.dtype(at::kLong));
    dense_paged.masked_fill_(
        paged_columns.unsqueeze(0).ge(lengths_2d.to(at::kLong)),
        -std::numeric_limits<float>::infinity());
    auto [dense_values, dense_indices] =
        at::topk(dense_paged, 512, 1, true, false);
    dense_indices = at::where(at::isfinite(dense_values), dense_indices,
                              at::full_like(dense_indices, -1));
    const auto bounded = qvac_grid::try_dsv4_bounded_paged_topk(
        deepseek_ops, deep_gemm, paged_q, packed, paged_weights, paged_lengths,
        paged_table, page_size, 512);
    require(bounded.has_value(),
            "bounded paged Top-K unexpectedly requested dense fallback");
    require(at::equal(std::get<0>(bounded->sort(1)),
                      std::get<0>(dense_indices.to(at::kInt).sort(1))),
            "bounded paged Top-K differs from dense exact selection");

    require(cudaDeviceSynchronize() == cudaSuccess,
            "DeepGEMM AOT launch failed");
    std::cout << "deep_gemm_aot_smoke: PASS shape=" << output.sizes()
              << " strides=" << output.strides() << " fp8_gemm=" << gemm.sizes()
              << " fp8_einsum=" << einsum.sizes()
              << " hc_prenorm=" << hc.dot.sizes()
              << " hc_prenorm_split64=" << hc_split64.dot.sizes()
              << " mqa=" << mqa.sizes()
              << " bounded_paged_topk=" << bounded->sizes() << '\n';
    return 0;
  } catch (const std::exception &error) {
    std::cerr << "deep_gemm_aot_smoke: FAIL: " << error.what() << '\n';
    return 1;
  }
}
