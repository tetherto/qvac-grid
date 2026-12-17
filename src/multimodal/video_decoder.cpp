#include "qvac_grid/multimodal/video_decoder.h"
#include "qvac_grid/utils/json.h"
#include "qvac_grid/common/sha256.h"

#include <ATen/core/dispatch/Dispatcher.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <cstdlib>
#include <fstream>
#include <dlfcn.h>
#include <limits>
#include <mutex>
#include <optional>

namespace qvac_grid {
namespace {
std::mutex library_mutex;
std::optional<VideoDecoderLibraries> loaded_libraries;

c10::Stack call(const char* name, c10::Stack args) {
  const auto op=c10::Dispatcher::singleton().findSchemaOrThrow(name, "");
  const auto& schema=op.schema();
  for(auto i=args.size();i<schema.arguments().size();++i) {
    const auto& value=schema.arguments()[i].default_value();
    if(!value) throw std::runtime_error(std::string("missing torchcodec argument: ")+schema.arguments()[i].name());
    args.push_back(*value);
  }
  op.callBoxed(&args);
  return args;
}
void require_libraries() {
  {
    std::lock_guard lock(library_mutex);
    if(loaded_libraries) return;
  }
  const auto* path=std::getenv("QVAC_GRID_VIDEO_LIBRARY_MANIFEST");
  if(!path || !*path) throw std::invalid_argument("video decoding requires QVAC_GRID_VIDEO_LIBRARY_MANIFEST locating pinned torchcodec core/custom-ops libraries and FFmpeg");
  std::ifstream stream(path);
  if(!stream) throw std::invalid_argument("cannot read video decoder library manifest");
  const auto config=json::parse(std::string(std::istreambuf_iterator<char>(stream),{}));
  load_video_decoder_libraries({config.at("core").string(),config.at("custom_ops").string(),
      config.at("core_sha256").string(),config.at("custom_ops_sha256").string()});
}
void verify(const std::filesystem::path& path,const std::string& digest) {
  if(digest.size()!=64 || sha256_file(path)!=digest)
    throw std::invalid_argument("video decoder library SHA-256 mismatch: "+path.string());
}
} // namespace

void load_video_decoder_libraries(const VideoDecoderLibraries& libraries) {
  std::lock_guard lock(library_mutex);
  verify(libraries.core,libraries.core_sha256);
  verify(libraries.custom_ops,libraries.custom_ops_sha256);
  if(loaded_libraries) {
    if(libraries.core_sha256!=loaded_libraries->core_sha256 ||
       libraries.custom_ops_sha256!=loaded_libraries->custom_ops_sha256)
      throw std::invalid_argument("cannot replace torchcodec libraries in a running process");
    return;
  }
  // torch.ops.load_library uses dlopen too. Never unload registered operators:
  // their function pointers and tensor deleters outlive this call.
  for(const auto& path:{libraries.core,libraries.custom_ops}) {
    if(!dlopen(path.c_str(),RTLD_NOW|RTLD_GLOBAL))
      throw std::invalid_argument("cannot load video decoder library "+path.string()+": "+dlerror());
  }
  for(const auto* name:{"torchcodec_ns::create_from_tensor", "torchcodec_ns::add_video_stream",
      "torchcodec_ns::get_container_json_metadata", "torchcodec_ns::get_stream_json_metadata",
      "torchcodec_ns::get_frames_at_indices"})
    (void)c10::Dispatcher::singleton().findSchemaOrThrow(name, "");
  loaded_libraries=libraries;
}

VideoDecoder::VideoDecoder(std::string_view bytes,at::Device device) {
  require_libraries();
  if(bytes.empty() || bytes.size()>static_cast<std::size_t>(std::numeric_limits<std::int64_t>::max()))
    throw std::invalid_argument("video input must contain encoded media bytes");
  if(!device.is_cpu() && (!device.is_cuda() || device.index()<0))
    throw std::invalid_argument("video decoding requires CPU or an indexed CUDA device");
  source_=at::empty({static_cast<std::int64_t>(bytes.size())},at::kByte);
  std::memcpy(source_.mutable_data_ptr(),bytes.data(),bytes.size());
  decoder_=call("torchcodec_ns::create_from_tensor",{source_,std::string("exact")}).at(0).toTensor();
  const auto container=json::parse(call("torchcodec_ns::get_container_json_metadata",{decoder_}).at(0).toStringRef());
  if(!container.object().contains("bestVideoStreamIndex"))
    throw std::invalid_argument("media contains no video stream");
  const auto stream=container.at("bestVideoStreamIndex").integer();
  const auto info=json::parse(call("torchcodec_ns::get_stream_json_metadata",{decoder_,stream}).at(0).toStringRef());
  metadata_={info.at("numFrames").integer(),info.at("height").integer(),info.at("width").integer(),
             info.at("averageFps").number(),info.at("durationSeconds").number()};
  if(metadata_.total_frames<=0 || metadata_.height<=0 || metadata_.width<=0 ||
      !std::isfinite(metadata_.average_fps) || metadata_.average_fps<=0)
    throw std::invalid_argument("video requires nonempty frames and a positive finite frame rate");
  // Explicit stream, layout, thread count, exact seek mode and CUDA variant:
  // torchcodec maps its public beta/nvdec spelling to the dispatcher's default
  // variant.
  call("torchcodec_ns::add_video_stream",{decoder_,std::int64_t(1),std::string("NHWC"),stream,device.str()});
}

VideoFrames VideoDecoder::get_frames_at(std::span<const std::int64_t> indices,
    const std::function<bool()>& cancelled) {
  if(cancelled && cancelled()) throw std::invalid_argument("video request cancelled");
  if(indices.empty()) throw std::invalid_argument("video frame selection must be nonempty");
  for(const auto index:indices) if(index<0 || index>=metadata_.total_frames)
    throw std::invalid_argument("video frame index is outside the stream");
  const auto ids=at::tensor(std::vector<std::int64_t>(indices.begin(),indices.end()),at::kLong);
  auto result=call("torchcodec_ns::get_frames_at_indices",{decoder_,ids});
  if(cancelled && cancelled()) throw std::invalid_argument("video request cancelled");
  return {result.at(0).toTensor(),result.at(1).toTensor(),result.at(2).toTensor()};
}

std::vector<std::int64_t> video_frame_indices(std::int64_t total,std::int64_t count) {
  if(total<=0 || count<=0 || count>total)
    throw std::invalid_argument("sampled video frame count must be in [1, total_frames]");
  std::vector<std::int64_t> result;
  result.reserve(count);
  // Match NumPy's floating step and truncation, including its exact endpoint.
  const double step=count==1?0:static_cast<double>(total-1)/(count-1);
  for(std::int64_t i=0;i<count;++i) {
    const auto index=i==count-1 && count>1?total-1:static_cast<std::int64_t>(i*step);
    if(result.empty() || result.back()!=index) result.push_back(index);
  }
  return result;
}
std::vector<std::int64_t> sample_video_frames(std::int64_t total,double average_fps,
    double desired_fps,std::int64_t max_frames) {
  if(total<=0 || !std::isfinite(average_fps) || !std::isfinite(desired_fps))
    throw std::invalid_argument("invalid video sampling metadata");
  const auto duration=average_fps>0?total/average_fps:0;
  const auto raw=std::floor(duration*std::min(desired_fps,average_fps));
  const auto bounded=std::max(1.0,std::min({static_cast<double>(max_frames),raw,static_cast<double>(total)}));
  return video_frame_indices(total,static_cast<std::int64_t>(bounded));
}
} // namespace qvac_grid
