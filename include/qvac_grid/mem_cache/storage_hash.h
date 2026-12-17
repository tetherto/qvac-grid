#pragma once

// HiCache storage page keys. Each page digest is SHA-256 of the prior 32-byte
// digest, then the page's tokens as u32 LE; any id above u32 hashes the page as
// a 0xff tag plus u64 LE words. Digests use the built-in AOT Sha256. Keys are
// single-unit int64 tokens: EAGLE bigram keys are pruned from the tree.

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace qvac_grid::mem_cache {

// get_hash_str(page_size=None): one digest over every token.
// prior_hash is a 64-hex digest; absent or empty starts a new chain.
[[nodiscard]] std::string get_hash_str(std::span<const std::int64_t> token_ids,
                                       std::optional<std::string_view> prior_hash = {});
// get_hash_str(page_size=P): one chained digest per page; a partial last
// page hashes its own tokens. Throws std::invalid_argument for P == 0.
[[nodiscard]] std::vector<std::string> get_hash_str(std::span<const std::int64_t> token_ids,
                                                    std::optional<std::string_view> prior_hash,
                                                    std::size_t page_size);

// The request namespace seed; nullopt when both parts are absent.
[[nodiscard]] std::optional<std::string> storage_namespace_seed(
    std::optional<std::string_view> extra_key, std::optional<std::string_view> cache_salt);

// get_storage_hash_str: a chain without prior_hash starts at the seed.
[[nodiscard]] std::vector<std::string> get_storage_hash_str(
    std::span<const std::int64_t> token_ids, std::optional<std::string_view> extra_key,
    std::optional<std::string_view> cache_salt, std::optional<std::string_view> prior_hash,
    std::size_t page_size);

using NodeHashValue = std::optional<std::vector<std::string>>;
// split_node_hash_value: (new prefix node's hashes, remaining child's hashes).
[[nodiscard]] std::pair<NodeHashValue, NodeHashValue> split_node_hash_value(
    const NodeHashValue& child_hash_value, std::size_t split_len, std::size_t page_size);

}  // namespace qvac_grid::mem_cache
