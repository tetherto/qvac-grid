#pragma once

#include "qvac_grid/multimodal/multimodal_preprocess_cache.h"
#include <any>
#include <functional>

namespace qvac_grid {
struct ServerArgs;

// Model-owned decode, artifact construction and prompt composition. Shared
// coordination knows neither tensor layouts nor placeholder/position rules.
class MultimodalProcessorModel {
 public:
  virtual ~MultimodalProcessorModel() = default;
  virtual std::any decode(std::string_view bytes) const = 0;
  virtual std::any decode_media(const ImageData& media, std::string_view bytes) const {
    if (media.modality!="image") throw std::invalid_argument("processor does not support " + media.modality);
    return decode(bytes);
  }
  virtual std::vector<MultimodalDataItem> prepare_artifact_batch(
      const std::vector<std::any>& media) const = 0;
  // Models may identify an artifact's typed encoder-input tuple before the
  // common processor scope is bound. Ordinary items resolve at finalization.
  virtual void identify_artifact(MultimodalDataItem&, std::string_view) const {}
  virtual MultimodalProcessorOutput compose(
      const std::vector<std::uint32_t>& ids,
      std::vector<MultimodalDataItem> artifacts) const = 0;
};

struct MultimodalProcessorOptions {
  std::size_t processor_workers = 1, io_workers = 4, cache_bytes = 0;
  bool trust_content_hashes = false;
  std::optional<std::size_t> image_limit, video_limit;
  std::string fingerprint;
  std::function<std::string(std::string_view)> load;
};

// Shared multimodal processing with a preprocess cache. Callers may cancel
// while a cache-miss producer continues for its other waiters.
class MultimodalProcessor {
 public:
  MultimodalProcessor(MultimodalProcessorOptions options,
      std::shared_ptr<const MultimodalProcessorModel> model);
  ~MultimodalProcessor();
  MultimodalProcessor(const MultimodalProcessor&) = delete;
  MultimodalProcessor& operator=(const MultimodalProcessor&) = delete;
  MultimodalProcessorOutput process(const std::vector<std::uint32_t>& ids,
      const std::vector<ImageData>& images,
      const std::function<bool()>& cancelled = {});
  void clear_preprocess_cache();
  MultimodalPreprocessCache::Stats cache_stats() const;
 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};
} // namespace qvac_grid
