#pragma once

// Translations between Responses-API wire shapes and the chat internals.
//
// * `custom` tools carry a freeform text payload instead of JSON-object
//   arguments. Each is offered to the model as a function tool with a single
//   string property, and the resulting call is turned back into a
//   `custom_tool_call`.
// * `reasoning.encrypted_content` is the opaque blob a `store=false` client
//   replays to hand a reasoning trace back to the server.

#include <optional>
#include <string>
#include <string_view>

#include <nlohmann/json.hpp>

namespace qvac_grid::http::responses {

using Ordered = nlohmann::ordered_json;

inline constexpr std::string_view kCustomToolInputKey = "input";
inline constexpr std::string_view kDeveloperBlockLabel = "Developer instructions:";
inline constexpr std::string_view kReasoningStatePrefix = "sglang-reasoning-v1.";

// custom_tool_parameters: the single-string schema of the shim function tool.
[[nodiscard]] Ordered custom_tool_parameters();

// custom_tool_description: the description and a `grammar` format folded into
// one blob (the grammar is described to the model, not enforced). nullopt when
// there is nothing to describe.
[[nodiscard]] std::optional<std::string>
custom_tool_description(const Ordered &description, const Ordered &tool_format);

// encode_custom_tool_input: json.dumps({"input": payload}, ensure_ascii=False).
[[nodiscard]] std::string encode_custom_tool_input(std::string_view payload);

// decode_custom_tool_input: the payload from a completed shim call's
// arguments, or the raw arguments when they are not the wrapper.
[[nodiscard]] std::string decode_custom_tool_input(std::string_view arguments);

// decode_custom_tool_input_prefix: the longest fully decodable prefix of the
// payload in a partial argument buffer.
[[nodiscard]] std::string decode_custom_tool_input_prefix(std::string_view buffer);

// label_developer_content: prefix a developer message's text with its tier.
[[nodiscard]] Ordered label_developer_content(const Ordered &content);

// encode_reasoning_state / decode_reasoning_state: the `sglang-reasoning-v1.`
// blob, URL-safe base64 of a zlib stream of the UTF-8 trace. The encoder
// writes stored (uncompressed) deflate blocks; the decoder inflates any zlib
// stream, so blobs written by any zlib compressor decode too.
[[nodiscard]] std::string encode_reasoning_state(std::string_view text);
[[nodiscard]] std::optional<std::string> decode_reasoning_state(const Ordered &blob);

// First-party zlib (RFC 1950/1951) used by the reasoning-state blob.
[[nodiscard]] std::string zlib_store(std::string_view data);
[[nodiscard]] std::optional<std::string> zlib_inflate(std::string_view stream);

// Python json.dumps(value, ensure_ascii=False) with the default separators.
[[nodiscard]] std::string python_json_dumps(const Ordered &value);

}  // namespace qvac_grid::http::responses
