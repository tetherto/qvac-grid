#include "qvac_grid/mem_cache/storage_hash.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <stdexcept>

#include "qvac_grid/common/sha256.h"

namespace qvac_grid::mem_cache {
namespace {

using Digest = std::array<unsigned char, 32>;
constexpr char kHex[] = "0123456789abcdef";

int hex_value(char c) {
  if (c >= '0' && c <= '9') return c - '0';
  if (c >= 'a' && c <= 'f') return c - 'a' + 10;
  if (c >= 'A' && c <= 'F') return c - 'A' + 10;
  return -1;
}

// get_hash_str: bytes.fromhex(prior_hash) if prior_hash else None; the
// binding requires exactly 32 bytes.
std::optional<Digest> parse_prior(std::optional<std::string_view> prior_hash) {
  if (!prior_hash || prior_hash->empty()) return std::nullopt;
  if (prior_hash->size() != 64)
    throw std::invalid_argument("prior_digest must be exactly 32 bytes");
  Digest digest{};
  for (std::size_t i = 0; i < digest.size(); ++i) {
    const int high = hex_value((*prior_hash)[2 * i]);
    const int low = hex_value((*prior_hash)[2 * i + 1]);
    if (high < 0 || low < 0) throw std::invalid_argument("prior_hash is not hexadecimal");
    digest[i] = static_cast<unsigned char>(high << 4 | low);
  }
  return digest;
}

std::string to_hex(const Digest& digest) {
  std::string out(64, '0');
  for (std::size_t i = 0; i < digest.size(); ++i) {
    out[2 * i] = kHex[digest[i] >> 4];
    out[2 * i + 1] = kHex[digest[i] & 15];
  }
  return out;
}

// hash_binding.cpp has_wide_tokens: int64 ids arrive as u64 words.
bool has_wide_tokens(std::span<const std::int64_t> tokens) {
  bool wide = false;
  for (const std::int64_t token : tokens) {
    if (token < 0) throw std::out_of_range("token id must be a non-negative int64");
    wide |= static_cast<std::uint64_t>(token) > UINT32_MAX;
  }
  return wide;
}

// hash_binding.cpp hash_page / hash_wide_page.
void hash_page(std::span<const std::int64_t> tokens, std::optional<Digest>& prior,
               std::vector<unsigned char>& bytes) {
  const bool wide = has_wide_tokens(tokens);
  const std::size_t width = wide ? 8 : 4;
  bytes.resize(tokens.size() * width);
  for (std::size_t i = 0; i < tokens.size(); ++i) {
    const auto value = static_cast<std::uint64_t>(tokens[i]);
    for (std::size_t b = 0; b < width; ++b)
      bytes[i * width + b] = static_cast<unsigned char>(value >> (8 * b));
  }
  Sha256 hash;
  if (prior) hash.update(prior->data(), prior->size());
  if (wide) {
    // An odd byte count separates wide encoding from legacy u32 pages.
    const unsigned char tag = 0xff;
    hash.update(&tag, 1);
  }
  if (!bytes.empty()) hash.update(bytes.data(), bytes.size());
  prior = hash.digest();
}

void append_part(Sha256& digest, std::optional<std::string_view> part) {
  if (!part) {
    const unsigned char absent = 0;
    digest.update(&absent, 1);
    return;
  }
  std::array<unsigned char, 9> header{1};
  const auto length = static_cast<std::uint64_t>(part->size());
  for (std::size_t b = 0; b < 8; ++b) header[1 + b] = static_cast<unsigned char>(length >> (8 * b));
  digest.update(header.data(), header.size());
  digest.update(*part);
}

}  // namespace

std::string get_hash_str(std::span<const std::int64_t> token_ids,
                         std::optional<std::string_view> prior_hash) {
  auto prior = parse_prior(prior_hash);
  std::vector<unsigned char> bytes;
  hash_page(token_ids, prior, bytes);
  return to_hex(*prior);
}

std::vector<std::string> get_hash_str(std::span<const std::int64_t> token_ids,
                                      std::optional<std::string_view> prior_hash,
                                      std::size_t page_size) {
  if (page_size == 0) throw std::invalid_argument("page_size must be positive");
  auto prior = parse_prior(prior_hash);
  std::vector<std::string> hashes;
  hashes.reserve((token_ids.size() + page_size - 1) / page_size);
  std::vector<unsigned char> bytes;
  for (std::size_t start = 0; start < token_ids.size(); start += page_size) {
    hash_page(token_ids.subspan(start, std::min(page_size, token_ids.size() - start)), prior, bytes);
    hashes.push_back(to_hex(*prior));
  }
  return hashes;
}

std::optional<std::string> storage_namespace_seed(std::optional<std::string_view> extra_key,
                                                  std::optional<std::string_view> cache_salt) {
  if (!extra_key && !cache_salt) return std::nullopt;
  Sha256 digest;
  digest.update("sglang-cache-namespace-v1");
  append_part(digest, extra_key);
  append_part(digest, cache_salt);
  return digest.finish();
}

std::vector<std::string> get_storage_hash_str(std::span<const std::int64_t> token_ids,
                                              std::optional<std::string_view> extra_key,
                                              std::optional<std::string_view> cache_salt,
                                              std::optional<std::string_view> prior_hash,
                                              std::size_t page_size) {
  if (!prior_hash) {
    const auto seed = storage_namespace_seed(extra_key, cache_salt);
    if (seed) return get_hash_str(token_ids, std::string_view(*seed), page_size);
  }
  return get_hash_str(token_ids, prior_hash, page_size);
}

std::pair<NodeHashValue, NodeHashValue> split_node_hash_value(
    const NodeHashValue& child_hash_value, std::size_t split_len, std::size_t page_size) {
  if (!child_hash_value) return {std::nullopt, std::nullopt};
  const std::size_t split_pages =
      std::min(page_size == 1 ? split_len : split_len / page_size, child_hash_value->size());
  const auto cut = child_hash_value->begin() + static_cast<std::ptrdiff_t>(split_pages);
  return {std::vector<std::string>(child_hash_value->begin(), cut),
          std::vector<std::string>(cut, child_hash_value->end())};
}

}  // namespace qvac_grid::mem_cache
