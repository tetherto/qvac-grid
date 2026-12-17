#pragma once

#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace qvac_grid {

// Implementation of a checkpoint's tokenizer.json: byte-level BPE with added
// tokens, after one of the three pre-tokenizer layouts packaged checkpoints
// use, chosen from the file: a
// Unicode split regex with NFC normalization, or 1-3 digit groups and CJK runs
// before that split with no normalization, or a letter-only word split with
// 1-3 digit groups and checkpoint-selected normalization. Other layouts reject.
// Serving has no Python dependency.
class Tokenizer {
 public:
  explicit Tokenizer(const std::filesystem::path& model_directory);
  ~Tokenizer();

  Tokenizer(const Tokenizer&) = delete;
  Tokenizer& operator=(const Tokenizer&) = delete;
  Tokenizer(Tokenizer&&) noexcept;
  Tokenizer& operator=(Tokenizer&&) noexcept;

  [[nodiscard]] std::vector<std::uint32_t> encode(
      std::string_view text) const;
  // Hugging Face encode(add_special_tokens=...): apply tokenizer.json's
  // post_processor to a single sequence when requested.
  [[nodiscard]] std::vector<std::uint32_t> encode(
      std::string_view text, bool add_special_tokens) const;
  // The text encoded without splitting out added tokens (the tokenizer with
  // an empty added vocabulary, as the DeepSeek V4 prompt renderer encodes a
  // prompt's plain regions).
  [[nodiscard]] std::vector<std::uint32_t> encode_plain(
      std::string_view text) const;
  // The id of the added token spelled `content`, if there is one.
  [[nodiscard]] std::optional<std::uint32_t> added_token_id(
      std::string_view content) const;
  // Literal get_vocab lookup (including added tokens), without BPE encoding.
  [[nodiscard]] std::optional<std::uint32_t> token_id(std::string_view) const;
  [[nodiscard]] std::optional<std::string> special_token(std::string_view role) const;
  [[nodiscard]] std::optional<std::uint32_t> special_token_id(std::string_view role) const;
  // Startup-only HF add_special_tokens: retain an existing ID, otherwise
  // append one; update encode/decode and backend_json before sharing readers.
  std::uint32_t set_special_token(std::string_view role, std::string_view content);
  // Whether `id` is an added token (special or not).
  [[nodiscard]] bool is_added_token(std::uint32_t id) const;
  // IDs without a vocabulary entry decode to nothing, as in tokenizers.
  [[nodiscard]] std::string decode(
      const std::vector<std::uint32_t>& token_ids,
      bool skip_special_tokens = false) const;
  [[nodiscard]] std::string decode(
      std::span<const std::uint32_t> token_ids,
      bool skip_special_tokens = false) const;
  [[nodiscard]] std::size_t vocabulary_size() const;
  [[nodiscard]] const std::vector<std::string>& encoded_vocabulary() const;
  [[nodiscard]] const std::string& backend_json() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace qvac_grid
