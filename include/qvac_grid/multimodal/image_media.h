#pragma once
#include "qvac_grid/multimodal/multimodal.h"
#include <ATen/ATen.h>
#include <chrono>
#include <functional>

namespace qvac_grid {
struct MediaPolicy {
  std::vector<std::string> allowed_media_domains;
  std::size_t media_url_max_file_size_mb = 64;
  std::chrono::milliseconds timeout{3000};
};
// Resolve inline data/local paths afresh (HTTP(S) is unsupported) on every untrusted lookup. Caller-owned hash
// metadata never substitutes for the bytes handed to a decoder.
std::string load_image_bytes(std::string_view source, const MediaPolicy& policy = {},
    const std::function<bool()>& cancelled = {});
at::Tensor decode_image_rgb(std::string_view bytes);
} // namespace qvac_grid
