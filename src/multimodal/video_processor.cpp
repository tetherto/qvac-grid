#include "qvac_grid/multimodal/video_processor.h"

#include <ATen/ops/_upsample_bicubic2d_aa.h>
#include <ATen/ops/_upsample_bilinear2d_aa.h>
#include <ATen/ops/_upsample_nearest_exact2d.h>
#include <cmath>

namespace qvac_grid {
namespace {
void check_cancelled(const std::function<bool()>& cancelled) {
  if(cancelled && cancelled()) throw std::runtime_error("video preprocessing cancelled");
}
at::Tensor resize_frames(at::Tensor frames,std::int64_t h,std::int64_t w,std::int64_t mode,
    bool legacy_cast=false) {
  if(h<=0 || w<=0) throw std::invalid_argument("invalid video resize dimensions");
  if(frames.size(2)==h && frames.size(3)==w) return frames;
  if(mode==0) return at::_upsample_nearest_exact2d(frames,{h,w});
  // torchvision's uint8 CPU resize uses ATen's native uint8 kernels when
  // available. The generic bilinear path and CUDA path round a float result.
  const auto capability=at::get_cpu_capability();
  bool native=frames.device().is_cpu() &&
      (mode==3 || capability=="AVX2" || capability=="AVX512");
#if defined(__aarch64__) || defined(__arm64__)
  native=frames.device().is_cpu();
#endif
  // legacy_cast follows torchvision.transforms.functional (v1), which casts
  // uint8 to float even on a CPU with native uint8 resize support.
  native=native && !legacy_cast;
  auto input=native?frames:frames.to(at::kFloat);
  at::Tensor output;
  if(mode==2) output=at::_upsample_bilinear2d_aa(input,{h,w},false);
  else if(mode==3) output=at::_upsample_bicubic2d_aa(input,{h,w},false);
  else throw std::invalid_argument("unsupported video resample");
  if(native) return output;
  if(mode==3) output.clamp_(0,255);
  return output.round().to(at::kByte);
}
} // namespace

PreprocessedVideo preprocess_video(VideoDecoder& decoder,const VideoPreprocessOptions& options,
    const std::function<bool()>& cancelled) {
  check_cancelled(cancelled);
  auto frames=decoder.get_frames_at(options.frame_indices,cancelled).data.permute({0,3,1,2});
  check_cancelled(cancelled);
  frames=resize_frames(frames,options.height,options.width,2,true);
  const auto& metadata=decoder.metadata();
  return {std::move(frames),metadata.average_fps,
    metadata.total_frames/metadata.average_fps,metadata.total_frames,options.frame_indices};
}

std::vector<double> video_timestamps(std::span<const std::int64_t> indices,
    double fps,std::int64_t temporal_patch_size) {
  if(indices.empty() || !std::isfinite(fps) || fps<=0 || temporal_patch_size<=0)
    throw std::invalid_argument("invalid video timestamp metadata");
  std::vector<double> result;
  for(std::size_t i=0;i<indices.size();i+=temporal_patch_size) {
    const auto last=std::min(indices.size()-1,i+temporal_patch_size-1);
    result.push_back((indices[i]/fps+indices[last]/fps)/2);
  }
  return result;
}

VideoProcessor::VideoProcessor(VideoProcessorConfig config,at::Device device)
    :config_(std::move(config)),device_(device) {
  const auto& c=config_;
  if(c.patch_size<=0 || c.temporal_patch_size<=0 || c.merge_size<=0 ||
      (c.do_rescale && !std::isfinite(c.rescale_factor)) ||
      (c.do_normalize && (c.mean.empty() || c.mean.size()!=c.std.size() ||
       (c.mean.size()!=1 && c.mean.size()!=3))))
    throw std::invalid_argument("invalid video processor configuration");
  if(c.do_normalize) {
    for(auto x:c.mean) if(!std::isfinite(x)) throw std::invalid_argument("invalid video mean");
    for(auto x:c.std) if(!std::isfinite(x) || x==0) throw std::invalid_argument("invalid video std");
  }
  if((!device.is_cpu() && !device.is_cuda()) || (device.is_cuda() && device.index()<0))
    throw std::invalid_argument("video preprocessing requires CPU or an indexed CUDA device");
}

VideoProcessorOutput VideoProcessor::preprocess(const PreprocessedVideo& video,
    const VideoResizePolicy& resize_policy,const std::function<bool()>& cancelled) const {
  const auto& c=config_;
  const auto& source=video.frames;
  if(!source.defined() || source.scalar_type()!=at::kByte || source.dim()!=4 ||
      source.size(0)<=0 || source.size(1)!=3 || source.size(2)<=0 || source.size(3)<=0 ||
      source.size(0)!=static_cast<std::int64_t>(video.frames_indices.size()))
    throw std::invalid_argument("video processor requires TCHW RGB uint8 frames and matching indices");
  check_cancelled(cancelled);
  auto value=source.to(device_);
  auto h=value.size(2),w=value.size(3);
  if(c.do_resize) {
    if(!resize_policy) throw std::invalid_argument("video resize policy is missing");
    std::tie(h,w)=resize_policy(value.size(0),h,w);
    value=resize_frames(value,h,w,c.resample);
  }
  const auto factor=c.patch_size*c.merge_size;
  if(h%factor || w%factor) throw std::invalid_argument("video dimensions must be divisible by patch_size * merge_size");
  // Frames stay uint8 when both transforms are disabled. Otherwise float
  // conversion owns the copy that normalization mutates.
  if(c.do_rescale || c.do_normalize)
    value=normalization_.rescale_and_normalize(value.to(at::kFloat),c.do_rescale,
        c.rescale_factor,c.do_normalize,c.mean,c.std);
  const auto count=value.size(0),pad=(c.temporal_patch_size-count%c.temporal_patch_size)%c.temporal_patch_size;
  if(pad) value=at::cat({value,value.slice(0,count-1,count).expand({pad,-1,-1,-1})},0);
  const auto t=value.size(0)/c.temporal_patch_size,gh=h/c.patch_size,gw=w/c.patch_size;
  auto patches=value.reshape({t,c.temporal_patch_size,3,gh/c.merge_size,c.merge_size,
      c.patch_size,gw/c.merge_size,c.merge_size,c.patch_size})
    .permute({0,3,6,4,7,2,1,5,8})
    .reshape({t*gh*gw,3*c.temporal_patch_size*c.patch_size*c.patch_size});
  check_cancelled(cancelled);
  return {patches.to(at::kCPU).contiguous(),{t,gh,gw},
    video_timestamps(video.frames_indices,video.fps,c.temporal_patch_size)};
}
} // namespace qvac_grid
