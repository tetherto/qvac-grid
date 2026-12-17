#pragma once

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace qvac_grid {

// A stop regex: validation, maximum match length and re.search-compatible
// search. PCRE2's interpreter is used; its JIT is never enabled.
class StopRegex {
 public:
  struct Match { std::size_t position, length; };
  explicit StopRegex(std::string_view pattern);
  [[nodiscard]] std::optional<Match> search(std::string_view text) const;
  [[nodiscard]] std::int64_t max_length() const noexcept;
 private:
  struct Impl;
  std::shared_ptr<const Impl> impl_;
};

[[nodiscard]] std::int64_t stop_regex_max_len(const std::vector<std::string>& patterns);

}  // namespace qvac_grid
