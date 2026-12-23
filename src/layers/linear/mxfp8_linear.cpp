#include "qvac_grid/layers/linear/mxfp8_linear.h"

#include "qvac_grid/entrypoints/http_json.h"
#include "qvac_grid/kernels/tvm_ffi_call.h"

#include <algorithm>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace qvac_grid {
namespace {

bool has_data(const PackageKernels& kernels, std::string_view name) {
  const auto& files = kernels.manifest().data_files();
  return std::any_of(files.begin(), files.end(), [&](const auto& f) { return f.name == name; });
}

// FlashInfer's AutoTuner is process-wide. Layers without an explicit table
// share the package table loaded once per device.
const AutotuneTable* shared_package_tuning(const PackageKernels& kernels,
                                           const at::Device& device) {
  if (!has_data(kernels, "tuning")) return nullptr;
  static std::mutex mutex;
  static std::map<std::pair<const PackageKernels*, int>, std::unique_ptr<AutotuneTable>> tables;
  std::lock_guard lock(mutex);
  auto& table = tables[{&kernels, static_cast<int>(device.index())}];
  if (!table)
    table = std::make_unique<AutotuneTable>(kernels.data("tuning"),
                                            std::vector<int>{static_cast<int>(device.index())});
  return table.get();
}

}  // namespace

std::string package_mxfp8_dense_gemm_backend(const PackageKernels& kernels) {
  if (!has_data(kernels, "kernel_dispatch")) return {};
  const auto& policy = kernels.data("kernel_dispatch").object();
  const auto found = policy.find("mxfp8_dense_gemm");
  if (found == policy.end()) return {};
  const auto backend = found->second.object().at("backend").string();
  if (backend != "flashinfer_cutedsl")
    throw std::invalid_argument("package MXFP8 dense GEMM backend " + backend +
                                " is not ported (flashinfer_cutedsl is)");
  return backend;
}

FlashinferMxfp8Linear::FlashinferMxfp8Linear(at::Tensor weight, const at::Tensor& weight_scale,
                                             std::int64_t block_n, const PackageKernels& kernels,
                                             const AutotuneTable* tuning, bool tuned_tactics)
    : kernels_(kernels),
      tuning_(tuning),
      tuned_tactics_(tuned_tactics),
      device_(weight.device()),
      weight_(weight.contiguous()),
      out_features_(weight_.size(0)),
      in_features_(weight_.size(1)),
      quantize_(kernels, weight_.device(), weight_.size(1), Mxfp8ScaleLayout::Swizzled128x4) {
  if (weight_.dim() != 2 || weight_.scalar_type() != at::kFloat8_e4m3fn || !weight_.is_cuda())
    throw std::invalid_argument("MXFP8 weight must be CUDA FP8 E4M3 [N, K]");
  // _check_mm_mxfp8_problem_size requires N,K >= 128 and K divisible by 32;
  // smaller outputs may contain NaN or Inf.
  if (out_features_ < 128 || in_features_ < 128 || in_features_ % 32)
    throw std::invalid_argument("mm_mxfp8 requires N >= 128, K >= 128 and K % 32 == 0; got N=" +
                                std::to_string(out_features_) + ", K=" +
                                std::to_string(in_features_));
  weight_scale_ = swizzle_mxfp8_scales_128x4(
      block_fp8_scale_to_mxfp8_e8m0(weight_scale, out_features_, in_features_, block_n)
          .to(device_));
  // No alpha: the runner uses its cached FP32 one.
  alpha_ = at::ones({1}, at::TensorOptions().device(device_).dtype(at::kFloat));
  if (tuned_tactics_ && !tuning_) tuning_ = shared_package_tuning(kernels_, device_);
  // Resolve each tuned bucket before serving, so prefill cannot trigger
  // compilation. The buckets' kernels are built side by side first.
  if (tuned_tactics_ && tuning_) {
    std::vector<std::int64_t> buckets;
    for (const char* runner : {"CuteDSLMxfp8GemmRunner", "CuteDSLMxfp8WarpSplitKRunner"})
      for (const auto bucket : tuning_->flashinfer_value_buckets(
               "mxfp8_gemm", runner, out_features_, in_features_))
        buckets.push_back(bucket);
    std::vector<std::string> entries;
    for (const auto bucket : buckets)
      entries.push_back(entry(AutotuneTable::hybrid_bucket(bucket)));
    kernels_.prepare_cute_dsl("flashinfer_mm_mxfp8", entries);
    for (const auto bucket : buckets) (void)gemm(bucket);
  }
}

std::string FlashinferMxfp8Linear::entry(std::int64_t m) const {
  json::Value::Object parameters{{"M", json::Value(m)}, {"N", json::Value(out_features_)},
                                 {"K", json::Value(in_features_)}};
  // AutoTuner.choose_one picks the cached tactic for (mxfp8_gemm, runner,
  // bucket(M), N, K), or -1 for the fallback. pin_tactic always uses -1.
  // CuteDSLMxfp8WarpSplitKRunner competes for M <= 16; the table names the winner.
  if (tuned_tactics_ && tuning_) {
    const auto* warp = m <= 16 ? tuning_->flashinfer_tactic_value(
        "mxfp8_gemm", "CuteDSLMxfp8WarpSplitKRunner", m, out_features_, in_features_) : nullptr;
    if (warp) {
      parameters.emplace("tactic", *warp);
      parameters.emplace("runner", json::Value(std::string("warp_splitk")));
    } else if (const auto* tactic = tuning_->flashinfer_tactic_value(
            "mxfp8_gemm", "CuteDSLMxfp8GemmRunner", m, out_features_, in_features_))
      parameters.emplace("tactic", *tactic);
  }
  return http_json::serialize_json(json::Value(json::Value::Object{
      {"recipe", json::Value(std::string("flashinfer_mm_mxfp8"))},
      {"parameters", json::Value(std::move(parameters))}}));
}

const FlashinferMxfp8Linear::Gemm& FlashinferMxfp8Linear::gemm(std::int64_t m) const {
  // One kernel per bucket(M): the tuned winner is keyed by the bucket, and the
  // fallback's tiling does not change within a bucket.
  m = AutotuneTable::hybrid_bucket(m);
  std::lock_guard lock(mutex_);
  if (const auto found = gemms_.find(m); found != gemms_.end()) return found->second;
  json::Value metadata;
  const auto function = kernels_.cute_dsl_function("flashinfer_mm_mxfp8", entry(m), "mm_mxfp8",
                                                   &metadata);
  const auto& selected = metadata.object();
  const auto warp = selected.find("warp_splitk");
  return gemms_.emplace(m, Gemm{function, selected.at("swap_ab").boolean(),
                                warp != selected.end() && warp->second.boolean()})
      .first->second;
}

at::Tensor FlashinferMxfp8Linear::forward(const Mxfp8Activation& x) const {
  if (x.values.dim() != 2 || x.values.size(1) != in_features_ ||
      x.values.scalar_type() != at::kFloat8_e4m3fn || !x.values.is_contiguous() ||
      x.scales.scalar_type() != at::kByte || x.scales.dim() != 1)
    throw std::invalid_argument("MXFP8 linear takes E4M3 [M, K] with flat 128x4 UE8M0 scales");
  const std::int64_t m = x.values.size(0);
  const auto sf_cols = (in_features_ / 32 + 3) / 4 * 4;
  if (x.scales.numel() != (m + 127) / 128 * 128 * sf_cols)
    throw std::invalid_argument("MXFP8 activation scales are not 128x4 swizzled for M rows");
  at::Tensor out = at::empty({m, out_features_}, x.values.options().dtype(at::kBFloat16));
  if (m == 0) return out;
  const auto& selected = gemm(m);
  if (selected.warp_splitk) {
    // run_mxfp8_warp_splitk reads the E4M3 bytes as int16 pairs.
    tvm_ffi_call(selected.function, device_, weight_.view(at::kShort),
                 x.values.view(at::kShort), weight_scale_, x.scales, out);
    return out;
  }
  // CuteDSLMxfp8GemmRunner.forward swaps weight and x into a column-major
  // output. sf_m/sf_n count 128-row blocks; sf_k counts four-column groups.
  const auto kernel_m = selected.swap_ab ? out_features_ : m;
  const auto kernel_n = selected.swap_ab ? m : out_features_;
  const auto sf_m = (kernel_m + 127) / 128, sf_n = (kernel_n + 127) / 128;
  const auto sf_k = (in_features_ / 32 + 3) / 4;
  auto launch_out = selected.swap_ab ? out.as_strided(out.sizes(), {1, m}) : out;
  tvm_ffi_call(selected.function, device_, selected.swap_ab ? weight_ : x.values,
               selected.swap_ab ? x.values : weight_, launch_out, sf_m, sf_n, sf_k,
               selected.swap_ab ? weight_scale_.data_ptr() : x.scales.data_ptr(),
               selected.swap_ab ? x.scales.data_ptr() : weight_scale_.data_ptr(), alpha_);
  return out;
}

at::Tensor FlashinferMxfp8Linear::forward(const at::Tensor& x) const {
  if (x.size(-1) != in_features_ || x.scalar_type() != at::kBFloat16)
    throw std::invalid_argument("MXFP8 linear expects a bf16 [..., K] input");
  auto output_shape = x.sizes().vec();
  output_shape.back() = out_features_;
  const auto x_2d = x.reshape({-1, in_features_}).contiguous();
  if (const auto& staged = mxfp8_staged(); staged.input && staged.input == x_2d.data_ptr() &&
      staged.rows == x_2d.size(0) && staged.k == in_features_)
    return forward(staged.activation).view(output_shape);
  return forward(quantize_(x_2d)).view(output_shape);
}

}  // namespace qvac_grid
