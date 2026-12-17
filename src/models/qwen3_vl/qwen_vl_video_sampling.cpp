#include "qvac_grid/models/qwen3_vl/qwen_vl_video_sampling.h"
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace qvac_grid {
std::int64_t qwen_vl_smart_nframes(const json::Value::Object& options,
    std::int64_t total,double video_fps) {
  if(total<=0 || !std::isfinite(video_fps) || video_fps<=0)
    throw std::invalid_argument("invalid video frame count or frame rate");
  auto value=[&](const char* key,double fallback) {
    const auto it=options.find(key);
    const auto v=it==options.end()?fallback:it->second.number();
    if(!std::isfinite(v)) throw std::invalid_argument("video sampling option must be finite");
    return v;
  };
  if(options.contains("fps") && options.contains("nframes"))
    throw std::invalid_argument("Only accept either fps or nframes");
  double frames;
  if(options.contains("nframes")) {
    // Python round(x/2)*2, ties to even independent of the host FP mode.
    const auto x=value("nframes",0)/2, f=std::floor(x), d=x-f;
    frames=(f+(d>0.5 || (d==0.5 && std::fmod(f,2)!=0)))*2;
  } else {
    const auto minimum=std::ceil(value("min_frames",4)/2)*2;
    const auto maximum=std::floor(value("max_frames",std::min<std::int64_t>(768,total))/2)*2;
    frames=std::floor(std::min({std::min(std::max(total/video_fps*value("fps",2),minimum),maximum),static_cast<double>(total)})/2)*2;
  }
  if(frames<2 || frames>total || frames>=static_cast<double>(std::numeric_limits<std::int64_t>::max()))
    throw std::invalid_argument("nframes should be in interval [2, total_frames]");
  return static_cast<std::int64_t>(frames);
}
} // namespace qvac_grid
