#pragma once

#include <ATen/ATen.h>
#include <filesystem>
#include <functional>
#include <span>
#include <string>
#include <vector>

namespace qvac_grid {

// torchcodec's compiled C++ operators, loaded without Python. Both files must
// come from the same package; keep them loaded while any decoder or returned
// tensor exists. Paths are deployment data, not defaults.
struct VideoDecoderLibraries {
  std::filesystem::path core, custom_ops;
  std::string core_sha256, custom_ops_sha256;
};
void load_video_decoder_libraries(const VideoDecoderLibraries&);

struct VideoMetadata {
  std::int64_t total_frames = 0, height = 0, width = 0;
  double average_fps = 0, duration_seconds = 0;
};
struct VideoFrames {
  at::Tensor data; // NHWC RGB uint8; independently owned by the caller.
  at::Tensor pts_seconds, duration_seconds; // CPU float64, one per frame.
};

// Media bytes have already passed the shared local/base64 loader; the decoder
// never opens URLs or local paths. One instance belongs to one processor
// worker.
class VideoDecoder {
 public:
  explicit VideoDecoder(std::string_view bytes, at::Device device = at::Device(at::kCPU));
  VideoDecoder(const VideoDecoder&) = delete;
  VideoDecoder& operator=(const VideoDecoder&) = delete;
  VideoDecoder(VideoDecoder&&) = default;
  VideoDecoder& operator=(VideoDecoder&&) = default;
  const VideoMetadata& metadata() const noexcept { return metadata_; }
  VideoFrames get_frames_at(std::span<const std::int64_t> indices,
      const std::function<bool()>& cancelled = {});
 private:
  at::Tensor source_, decoder_;
  VideoMetadata metadata_;
};

// np.linspace(0, total_frames - 1, num=count, dtype=np.int64), unique.
std::vector<std::int64_t> video_frame_indices(std::int64_t total_frames,
                                             std::int64_t count);
// Frame indices at min(desired_fps, average_fps) over the video's duration,
// capped at max_frames; model-specific policies live in the model.
std::vector<std::int64_t> sample_video_frames(std::int64_t total_frames,
    double average_fps, double desired_fps, std::int64_t max_frames);
} // namespace qvac_grid
