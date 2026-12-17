#pragma once

#include "qvac_grid/utils/json.h"
#include "qvac_grid/multimodal/multimodal_buffer.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace qvac_grid {

// Qualified model capability: prompt image encoding may feed ordinary EXTEND
// before speculative rounds. Verify/draft still consume vocabulary IDs only.
enum class ImageSpeculativeMode { Unsupported, PrefillOnly };

// CPU feature transport: owned bytes, never borrowed tokenizer-worker memory.
// Deliberately independent of LibTorch so the existing request/rank IPC owns it.
struct MultimodalTensor {
  std::string dtype;
  std::vector<std::int64_t> shape;
  MultimodalBuffer data;
  void validate() const;
  bool operator==(const MultimodalTensor&) const = default;
};

struct MultimodalDataItem {
  std::string modality = "image";
  std::uint64_t hash = 0;
  std::optional<std::array<std::byte, 32>> identity;
  std::array<std::int64_t, 4> pad_values{};
  // Inclusive offsets.
  std::vector<std::array<std::int64_t, 2>> offsets;
  MultimodalTensor feature;
  std::map<std::string, MultimodalTensor> model_specific_data;
  std::optional<std::string> processor_fingerprint;

  // Zero pads denote unresolved raw features (no pad value yet).
  // A resolved hash of zero still has nonzero pads and remains valid.
  bool has_pad_values() const noexcept { return pad_values[0]!=0; }
  void set_pad_value();
  void set_hash(std::uint64_t value);
  void set_identity(std::span<const std::byte> value);
  bool bind_processor_fingerprint(std::string_view value);
  // Dense CPU tensor contract; offsets/routing are request metadata.
  void resolve_input_identity(std::optional<std::uint64_t> hint = {});
  void resolve_artifact_identity(std::span<const MultimodalTensor> feature_inputs,
                                 std::string_view source_namespace);
  std::string cache_key() const;
  bool operator==(const MultimodalDataItem&) const = default;
};

struct MultimodalProcessorOutput {
  std::vector<MultimodalDataItem> mm_items;
  std::vector<std::int64_t> input_ids, padded_input_ids;
  std::int64_t im_token_id = 0, im_start_id = 0, im_end_id = 0;
  // Optional axis-major [3, prompt length], and scalar [1,1] delta.
  // Empty positions retain the model's ordinary scalar language positions.
  std::vector<std::int64_t> mrope_positions;
  std::int64_t mrope_position_delta = 0;
  // Scheduler side: hash raw CPU features before prefix lookup. Already
  // resolved artifact identities stay.
  void finalize();
  void validate() const;
  bool operator==(const MultimodalProcessorOutput&) const = default;
};

std::vector<std::int64_t> pad_mm_tokens(
    std::span<const std::int64_t> ids,
    std::span<const MultimodalDataItem> items);
std::string parse_mm_content_hash(std::string_view value);
std::string mm_content_digest(std::string_view bytes);
// Keep bool/int/float distinct, sort mapping keys by their canonical
// representation, and encode float64 bits, not decimals.
std::string canonical_mm_json(const json::Value& value);
std::string build_mm_artifact_key(std::string_view content_digest,
    std::string_view modality, std::string_view processor_fingerprint,
    const json::Value& preprocess_kwargs);
// The identity of an item without feature contents, from its existing hash and
// namespace: the full 32-byte digest whose big-endian value is the item hash.
std::array<std::byte, 32> resolve_mm_item_identity(std::optional<std::uint64_t> existing_hash,
    std::optional<std::string_view> artifact_key);
std::string multimodal_cache_namespace(std::span<const MultimodalDataItem>,
    std::optional<std::string_view> user_salt = {});

// Used within both frontend->rank0 requests and rank0->followers steps.
std::vector<std::byte> serialize_multimodal(const MultimodalProcessorOutput& value);
// Measure with an empty sink, or write directly into an enclosing IPC frame.
// Inline tensors retain v1 bytes; local shared handles select v2. Shared
// handles are single-delivery per declared reader. The sink consumes each span
// synchronously; no feature pointers escape.
std::size_t write_multimodal(const MultimodalProcessorOutput& value,
    const std::function<void(std::span<const std::byte>)>& sink = {});
MultimodalProcessorOutput deserialize_multimodal(std::span<const std::byte> bytes);

struct ImageData {
  std::string url;
  std::string detail = "auto";
  std::optional<std::string> content_hash;
  json::Value::Object options;
  std::string modality = "image";
};
// These functions collect ordered media without fetching it. Serving activation
// remains owned by the model adapter.
void validate_image_source(std::string_view source);
ImageData parse_image_data(const json::Value& value);
// Validates chat media content before media parsing/loading.
void validate_chat_media_content(const json::Value& messages, bool is_multimodal);
std::vector<ImageData> collect_chat_media(const json::Value& messages);
std::vector<ImageData> collect_generate_media(const json::Value& request);
std::vector<ImageData> collect_chat_images(const json::Value& messages);
std::vector<ImageData> collect_generate_images(const json::Value& request);

} // namespace qvac_grid
