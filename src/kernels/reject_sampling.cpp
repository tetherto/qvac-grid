#include "qvac_grid/kernels/reject_sampling.h"
#include "qvac_grid/kernels/package_kernels.h"

#include <ATen/cuda/CUDAContextLight.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <algorithm>
#include <bit>
#include <map>
#include <mutex>
#include <tuple>

namespace qvac_grid {
namespace {
constexpr const char* module = "sglang.kernels.ops.speculative.reject_sampling.";
void strides(TritonLaunchArgs& a, const ChainSamplingInput& x) {
  for (const auto& t : {x.candidates, x.retrieve_index, x.uniforms,
                        x.target_probs, x.draft_probs})
    for (auto stride : t.strides()) a.integer(stride);
}
void validate(const PackageKernels& kernels, const ChainSamplingInput& x) {
  TORCH_CHECK(x.candidates.dim() == 2 && x.target_probs.dim() == 3,
      "chain sampling requires candidates [batch,slots] and probabilities [batch,slots,vocab]");
  const auto bs=x.candidates.size(0), slots=x.candidates.size(1), vocab=x.target_probs.size(2);
  TORCH_CHECK(bs > 0 && slots > 0 && vocab > 0 &&
      x.target_probs.sizes() == at::IntArrayRef({bs,slots,vocab}) &&
      x.draft_probs.sizes() == at::IntArrayRef({bs,slots-1,vocab}) &&
      x.retrieve_index.sizes() == x.candidates.sizes() &&
      x.accept_index.sizes() == x.candidates.sizes() &&
      x.uniforms.sizes() == at::IntArrayRef({bs,slots-1}) &&
      x.final_uniforms.sizes() == at::IntArrayRef({bs}) &&
      x.accept_token_num.sizes() == at::IntArrayRef({bs}) &&
      x.predicts.sizes() == at::IntArrayRef({bs*slots}),
      "invalid chain sampling tensor shapes");
  for (const auto& t : {x.predicts,x.accept_index,x.accept_token_num,x.candidates,
       x.retrieve_index,x.uniforms,x.final_uniforms,x.target_probs,x.draft_probs})
    TORCH_CHECK(t.is_cuda() && t.get_device()==kernels.device_index(),
        "chain sampling requires the package CUDA device");
  TORCH_CHECK(x.predicts.is_contiguous() && x.accept_index.is_contiguous() &&
      x.accept_token_num.is_contiguous() && x.final_uniforms.is_contiguous() &&
      x.retrieve_index.is_contiguous(), "chain sampling requires contiguous output/index rows");
  for (const auto& t : {x.uniforms,x.final_uniforms,x.target_probs,x.draft_probs})
    TORCH_CHECK(t.scalar_type()==at::kFloat, "chain sampling requires float32 probabilities/uniforms");
  for (const auto& t : {x.predicts,x.accept_index,x.accept_token_num})
    TORCH_CHECK(t.scalar_type()==at::kInt, "chain sampling requires int32 outputs");
  for (const auto& t : {x.candidates,x.retrieve_index})
    TORCH_CHECK(t.scalar_type()==at::kInt || t.scalar_type()==at::kLong,
        "chain sampling requires integer candidates/indices");
}
struct SplitScratch { at::Tensor sums, result, arrived; };
SplitScratch split_scratch(const at::Tensor& probs, std::int64_t tiles,
                          std::int64_t rows, cudaStream_t stream) {
  // Graphs retain these addresses after capture. Never replace an entry.
  using Key=std::tuple<int,std::uintptr_t,std::int64_t>;
  static std::mutex mutex;
  static std::map<Key,SplitScratch> cache;
  std::lock_guard lock(mutex);
  const Key key{probs.get_device(),reinterpret_cast<std::uintptr_t>(stream),tiles};
  if (auto it=cache.find(key); it!=cache.end()) return it->second;
  cudaStreamCaptureStatus status;
  C10_CUDA_CHECK(cudaStreamIsCapturing(stream,&status));
  if (status != cudaStreamCaptureStatusNone) return {};
  SplitScratch scratch{at::empty({rows,tiles},probs.options()),
      at::empty({rows},probs.options().dtype(at::kInt)),
      at::zeros({rows},probs.options().dtype(at::kInt))};
  cache.emplace(key,scratch);
  return scratch;
}
}

void launch_speculative_sampling_classic(const PackageKernels& kernels,
    const ChainSamplingInput& x, bool block_verification) {
  validate(kernels,x);
  const c10::cuda::CUDAGuard guard(x.candidates.device());
  const auto vocab=x.target_probs.size(2), slots=x.candidates.size(1);
  const auto reduce=std::min<std::int64_t>(std::bit_ceil(static_cast<std::uint64_t>(vocab)),32768);
  TritonLaunchArgs a;
  a.pointer(x.predicts).pointer(x.accept_index).pointer(x.accept_token_num)
      .pointer(x.candidates).pointer(x.retrieve_index).pointer(x.uniforms)
      .pointer(x.final_uniforms).pointer(x.target_probs).pointer(x.draft_probs);
  strides(a,x);
  a.constexpr_int(slots).constexpr_int(vocab).constexpr_int(4096)
      .constexpr_bool(block_verification).constexpr_int(reduce);
  const auto stream=c10::cuda::getCurrentCUDAStream(x.candidates.get_device()).stream();
  kernels.launch_triton(std::string(module)+"speculative_sampling_classic_kernel",a,
      block_verification && reduce>4096
          ? "{'num_warps': 8, 'debug': False, 'instrumentation_mode': ''}"
          : "{'num_warps': 4, 'debug': False, 'instrumentation_mode': ''}",
      {static_cast<std::uint32_t>(x.candidates.size(0)),1,1},reinterpret_cast<CUstream>(stream));
}

bool chain_speculative_sampling(const PackageKernels& kernels,
    const ChainSamplingInput& x, bool block_verification) {
  validate(kernels,x);
  const c10::cuda::CUDAGuard guard(x.candidates.device());
  const auto bs=x.candidates.size(0), slots=x.candidates.size(1), vocab=x.target_probs.size(2);
  const auto tiles=(vocab+4095)/4096;
  const auto stream=c10::cuda::getCurrentCUDAStream(x.candidates.get_device()).stream();
  const auto sms=at::cuda::getDeviceProperties(x.candidates.get_device())->multiProcessorCount;
  if (!block_verification && tiles>=2 && bs<sms) {
    auto scratch=split_scratch(x.target_probs,tiles,sms,stream);
    if (scratch.sums.defined()) {
      const auto constants=[&](TritonLaunchArgs& a) {
        strides(a,x);
        a.constexpr_int(slots).constexpr_int(vocab).constexpr_int(4096).constexpr_int(tiles);
      };
      TritonLaunchArgs sum;
      sum.pointer(x.predicts).pointer(x.accept_index).pointer(x.accept_token_num)
          .pointer(x.candidates).pointer(x.retrieve_index).pointer(x.uniforms)
          .pointer(x.target_probs).pointer(x.draft_probs).pointer(scratch.sums).pointer(scratch.result);
      constants(sum);
      TritonLaunchArgs cdf;
      cdf.pointer(x.predicts).pointer(x.candidates).pointer(x.retrieve_index)
          .pointer(x.uniforms).pointer(x.final_uniforms).pointer(x.target_probs)
          .pointer(x.draft_probs).pointer(scratch.sums).pointer(scratch.result).pointer(scratch.arrived);
      constants(cdf);
      for (auto [name,args] : {std::pair{"_split_sum_kernel",&sum},std::pair{"_split_cdf_kernel",&cdf}})
        kernels.launch_triton(std::string(module)+name,*args,
            "{'num_warps': 4, 'debug': False, 'instrumentation_mode': ''}",
            {static_cast<std::uint32_t>(bs),static_cast<std::uint32_t>(tiles),1},reinterpret_cast<CUstream>(stream));
      return true;
    }
  }
  launch_speculative_sampling_classic(kernels,x,block_verification);
  return false;
}
}  // namespace qvac_grid
