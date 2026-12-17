// The V4.1 two-batch attention tail runs each child's output projection, mHC
// post, FFN mix and combine on its rows with the parent's kernel selection.
// Every child result must have the bits of the same rows of the parent call:
// the grouped wo_a GEMM, the block-FP8 wo_b linear, and the three mHC steps.
//
//   Set QVAC_GRID_TEST_TBO_MANIFEST to the V4.1 package manifest.
#include "qvac_grid/kernels/aot_kernel_package.h"
#include "qvac_grid/layers/quantization/fp8.h"
#include "qvac_grid/model_loader/kernel_manifest.h"
#include "qvac_grid/models/deepseek_v4/deepseek_v4_hyperconnection.h"
#include "qvac_grid/models/deepseek_v41/deepseek_v41_attention.h"
#include "qvac_grid/kernels/package_kernels.h"
#include "qvac_grid/layers/norm/rms_norm.h"
#include "qvac_grid/layers/rotary_embedding.h"

#include <ATen/ATen.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime_api.h>

#include <array>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <string>
#include <utility>
#include <vector>

namespace {
std::int64_t differing(const at::Tensor& a, const at::Tensor& b) {
  if (a.sizes() != b.sizes() || a.scalar_type() != b.scalar_type()) return -1;
  const auto bits = a.element_size() == 2 ? at::kShort : a.element_size() == 4 ? at::kInt : at::kByte;
  return a.contiguous().view(bits).ne(b.contiguous().view(bits)).sum().item<std::int64_t>();
}
}  // namespace

int main() {
  const char* manifest_env = std::getenv("QVAC_GRID_TEST_TBO_MANIFEST");
  int devices = 0;
  if (!manifest_env || !std::filesystem::is_regular_file(manifest_env) ||
      cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0)
    return 77;
  try {
    const std::filesystem::path manifest(manifest_env);
    c10::cuda::CUDAGuard guard(0);
    const at::Device device(at::kCUDA, 0);
    auto package = std::make_shared<qvac_grid::AotKernelPackage>(
        qvac_grid::KernelManifest::from_file(manifest), manifest.parent_path());
    qvac_grid::PackageKernels kernels(package, 0);
    qvac_grid::DeepseekAotOps ops(*package, 0);
    at::manual_seed(20261201);
    const auto bf16 = at::TensorOptions().device(device).dtype(at::kBFloat16);
    const auto f32 = at::TensorOptions().device(device).dtype(at::kFloat);
    // V4.1 attention DP: 64 heads of 512, 8 groups, o_lora_rank 1024,
    // hidden 5120, hc_mult 4. Children split the 4096-row local chunk; the
    // uneven split covers a sequence-boundary split.
    const std::int64_t parent = 4096, hidden = 5120, hc = 4, heads = 64, dim = 512, groups = 8, rank = 1024;
    int failures = 0;
    auto check = [&](const std::string& name, const at::Tensor& expected, const at::Tensor& actual) {
      const auto changed = differing(expected, actual);
      std::cout << name << ": " << changed << "/" << expected.numel() << " differing words\n";
      failures += changed != 0;
    };
    for (const std::int64_t first : {std::int64_t{2048}, std::int64_t{1536}}) {
      const auto tag = "split " + std::to_string(first) + " ";
      const std::array<std::pair<std::int64_t, std::int64_t>, 2> children{
          std::pair{std::int64_t{0}, first}, std::pair{first, parent - first}};
      // wo_a: the token-major grouped GEMM on a padded-head attention output.
      const auto padded = at::randn({parent, 2 * heads, dim}, bf16);
      const auto attention = padded.narrow(1, 0, heads);
      const auto wo_a = (at::randn({groups * rank, heads * dim / groups}, bf16) * 0.02).contiguous();
      const auto absorbed = qvac_grid::deepseek_v41_wo_a_token_major(attention, wo_a, groups, rank);
      std::vector<at::Tensor> parts;
      for (const auto& [start, count] : children)
        parts.push_back(qvac_grid::deepseek_v41_wo_a_token_major(
            attention.narrow(0, start, count), wo_a, groups, rank));
      check(tag + "wo_a", absorbed, at::cat(parts));
      // wo_b: block-FP8 linear (UE8M0 activation groups of 32 and 128).
      for (const std::int64_t group : {std::int64_t{32}, std::int64_t{128}}) {
        const auto input = absorbed.flatten(1).contiguous();
        const auto k = input.size(1);
        const auto weight = (at::randn({hidden, k}, f32) * 60.0).to(at::kFloat8_e4m3fn).contiguous();
        const auto scale = (at::rand({(hidden + group - 1) / group, k / group}, f32) * 1.0e-3 + 1.0e-4).contiguous();
        const auto full = qvac_grid::deepgemm_w8a8_block_fp8_linear(kernels, input, weight, scale, true, group);
        parts.clear();
        for (const auto& [start, count] : children)
          parts.push_back(qvac_grid::deepgemm_w8a8_block_fp8_linear(
              kernels, input.narrow(0, start, count).contiguous(), weight, scale, true, group));
        check(tag + "wo_b group " + std::to_string(group), full, at::cat(parts));
      }
      // Attention head: block-FP8 wqkv_a (5120 -> 1280 + 512) and wq_b
      // (1280 -> 64 x 512), the q_lora RMSNorm, and the Q RoPE written in
      // place over full rows or into a shared query buffer per child.
      for (const auto& [k, n] : {std::pair<std::int64_t, std::int64_t>{hidden, 1280 + dim},
                                 std::pair<std::int64_t, std::int64_t>{1280, heads * dim}}) {
        for (const std::int64_t group : {std::int64_t{32}, std::int64_t{128}}) {
          const auto input = at::randn({parent, k}, bf16);
          const auto weight = (at::randn({n, k}, f32) * 60.0).to(at::kFloat8_e4m3fn).contiguous();
          const auto scale = (at::rand({(n + group - 1) / group, k / group}, f32) * 1.0e-3 + 1.0e-4).contiguous();
          const auto full = qvac_grid::deepgemm_w8a8_block_fp8_linear(kernels, input, weight, scale, true, group);
          parts.clear();
          for (const auto& [start, count] : children)
            parts.push_back(qvac_grid::deepgemm_w8a8_block_fp8_linear(
                kernels, input.narrow(0, start, count).contiguous(), weight, scale, true, group));
          check(tag + "head linear " + std::to_string(k) + "x" + std::to_string(n) + " group " +
                std::to_string(group), full, at::cat(parts));
        }
      }
      {
        const auto q_lora = at::randn({parent, 1280}, bf16);
        const auto weight = (at::rand({1280}, f32) + 0.5).to(at::kBFloat16);
        const auto full = qvac_grid::rms_norm(kernels, q_lora, weight, 1e-6);
        parts.clear();
        for (const auto& [start, count] : children)
          parts.push_back(qvac_grid::rms_norm(kernels, q_lora.narrow(0, start, count), weight, 1e-6));
        check(tag + "q_lora rms_norm", full, at::cat(parts));
      }
      {
        const auto q = at::randn({parent, heads, dim}, bf16);
        const auto freqs = at::randn({8192, 64}, f32);
        const auto positions = at::randint(0, 8192, {parent}, at::TensorOptions().device(device).dtype(at::kLong));
        auto in_place = q.clone();
        qvac_grid::complex_rope_out(kernels, in_place, in_place, freqs, positions);
        auto shared = at::empty_like(q);
        for (const auto& [start, count] : children)
          qvac_grid::complex_rope_out(kernels, q.narrow(0, start, count), shared.narrow(0, start, count),
                                      freqs, positions.narrow(0, start, count));
        check(tag + "q rope", in_place, shared);
      }
      // mHC: post (attention boundary), mix stats and combine (FFN boundary).
      const qvac_grid::DeepseekHyperconnectionParams params{.hc_mult = hc, .hidden_size = hidden,
          .rms_norm_eps = 1e-6, .hc_eps = 1e-6, .post_mult_value = 2.0, .sinkhorn_iters = 20};
      const auto mix = (2 + hc) * hc;
      qvac_grid::DeepseekV4Hyperconnection hyper(kernels, ops,
          (at::randn({mix, hc * hidden}, f32) * 0.01).contiguous(), at::rand({3}, f32) + 0.5,
          at::randn({mix}, f32) * 0.1, (at::rand({hidden}, f32) + 0.5).to(at::kBFloat16), params, true, true, true);
      const auto residual = at::randn({parent, hc, hidden}, bf16);
      const auto output = at::randn({parent, hidden}, bf16);
      const auto stats = hyper.mix_stats(residual);
      const auto posted = hyper.post(output, residual, stats).residual;
      const auto combined = hyper.combine({posted, stats.pre});
      auto posted_parts = at::empty_like(residual);
      auto combined_parts = at::empty({parent, hidden}, bf16);
      std::vector<at::Tensor> pre, post, comb;
      for (const auto& [start, count] : children) {
        const auto part = [&](const at::Tensor& t) { return t.narrow(0, start, count); };
        (void)hyper.post(part(output), part(residual), {part(stats.pre), part(stats.post), part(stats.combine)},
                         parent, part(posted_parts));
        const auto child = hyper.mix_stats(part(residual), {}, parent);
        pre.push_back(child.pre); post.push_back(child.post); comb.push_back(child.combine);
        (void)hyper.combine({part(posted), part(stats.pre)}, parent, part(combined_parts));
      }
      check(tag + "mhc post", posted, posted_parts);
      check(tag + "mix pre", stats.pre, at::cat(pre));
      check(tag + "mix post", stats.post, at::cat(post));
      check(tag + "mix combine", stats.combine, at::cat(comb));
      check(tag + "combine", combined, combined_parts);
    }
    std::cout << (failures ? "two-batch tail rows differ\n" : "two-batch tail rows match the parent\n");
    return failures != 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
