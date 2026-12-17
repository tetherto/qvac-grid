#include "qvac_grid/mem_cache/storage/lru_file_evictor.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <iostream>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <stdexcept>
#include <sys/stat.h>
#include <sys/statvfs.h>

namespace qvac_grid {
namespace {

constexpr std::int64_t kInt64Max = std::numeric_limits<std::int64_t>::max();

std::string_view strip(std::string_view s) {
  const auto space = [](char c) { return c == ' ' || (c >= '\t' && c <= '\r'); };
  while (!s.empty() && space(s.front())) s.remove_prefix(1);
  while (!s.empty() && space(s.back())) s.remove_suffix(1);
  return s;
}

bool is_digit(char c) { return c >= '0' && c <= '9'; }

// Saturating non-negative accumulation (the result only bounds disk use, so a
// saturated cap behaves like an exact one).
std::int64_t sat_mul_add(std::int64_t value, std::int64_t mul, std::int64_t add) {
  if (value > (kInt64Max - add) / mul) return kInt64Max;
  return value * mul + add;
}

// Python int(str) after strip: optional sign, digits with single underscores.
std::optional<std::int64_t> python_int(std::string_view s) {
  bool negative = false;
  if (!s.empty() && (s.front() == '+' || s.front() == '-')) {
    negative = s.front() == '-';
    s.remove_prefix(1);
  }
  if (s.empty() || !is_digit(s.front()) || !is_digit(s.back())) return std::nullopt;
  std::int64_t value = 0;
  for (std::size_t i = 0; i < s.size(); ++i) {
    if (s[i] == '_') {
      if (!is_digit(s[i + 1])) return std::nullopt;
      continue;
    }
    if (!is_digit(s[i])) return std::nullopt;
    value = sat_mul_add(value, 10, s[i] - '0');
  }
  return negative ? -value : value;
}

// float(raw) for eviction_ratio / metadata_ttl.
std::optional<double> python_float(const json::Value& value) {
  if (value.is_boolean()) return value.boolean() ? 1.0 : 0.0;
  if (value.is_number()) return value.number();
  if (!value.is_string()) return std::nullopt;
  std::string text(strip(value.string()));
  text.erase(std::remove(text.begin(), text.end(), '_'), text.end());
  if (text.empty() || text.find_first_of("xXpP") != std::string::npos) return std::nullopt;
  char* end = nullptr;
  errno = 0;
  const double parsed = std::strtod(text.c_str(), &end);
  if (end != text.c_str() + text.size()) return std::nullopt;
  return parsed;
}

}  // namespace

std::int64_t human_readable_int(std::string_view raw) {
  const auto value = strip(raw);
  static constexpr std::pair<std::string_view, std::int64_t> kIec[] = {
      {"Ki", std::int64_t{1} << 10}, {"Mi", std::int64_t{1} << 20},
      {"Gi", std::int64_t{1} << 30}, {"Ti", std::int64_t{1} << 40}};
  static constexpr std::pair<std::string_view, std::int64_t> kSi[] = {
      {"k", 1000}, {"M", 1000000}, {"G", 1000000000}, {"T", 1000000000000}};
  const auto suffixed = [&](std::string_view suffix) {
    return value.size() > suffix.size() && value.ends_with(suffix);
  };
  // (\d+(?:\.\d+)?)(Ki|Mi|Gi|Ti|k|M|G|T)
  const auto parse_number = [](std::string_view number)
      -> std::optional<std::pair<std::string_view, std::string_view>> {
    const auto dot = number.find('.');
    const auto whole = number.substr(0, dot);
    const auto frac = dot == std::string_view::npos ? std::string_view{} : number.substr(dot + 1);
    if (whole.empty() || !std::all_of(whole.begin(), whole.end(), is_digit)) return std::nullopt;
    if (dot != std::string_view::npos &&
        (frac.empty() || !std::all_of(frac.begin(), frac.end(), is_digit)))
      return std::nullopt;
    return std::pair{whole, frac};
  };
  for (const auto& [suffix, multiplier] : kIec) {
    if (!suffixed(suffix)) continue;
    const auto number = value.substr(0, value.size() - suffix.size());
    const auto parts = parse_number(number);
    if (!parts) break;
    if (number.find('.') != std::string_view::npos)
      throw std::invalid_argument("Decimals are not allowed with IEC suffixes like '" +
                                  std::string(suffix) + "'.");
    std::int64_t whole = 0;
    for (char c : parts->first) whole = sat_mul_add(whole, 10, c - '0');
    return whole > kInt64Max / multiplier ? kInt64Max : whole * multiplier;
  }
  for (const auto& [suffix, multiplier] : kSi) {
    if (!suffixed(suffix)) continue;
    const auto parts = parse_number(value.substr(0, value.size() - suffix.size()));
    if (!parts) break;
    // int(Decimal(number) * multiplier): exact, truncated toward zero.
    std::int64_t whole = 0;
    for (char c : parts->first) whole = sat_mul_add(whole, 10, c - '0');
    std::int64_t result = whole > kInt64Max / multiplier ? kInt64Max : whole * multiplier;
    std::int64_t scale = multiplier;
    for (char c : parts->second) {
      if (scale < 10) break;  // remaining digits are below one unit
      scale /= 10;
      const auto add = (c - '0') * scale;
      result = result > kInt64Max - add ? kInt64Max : result + add;
    }
    return result;
  }
  if (auto parsed = python_int(value)) return *parsed;
  throw std::invalid_argument("Invalid integer value: '" + std::string(value) +
                              "'. Use a plain integer, SI suffixes (1k, 1M), or IEC suffixes "
                              "(1Ki, 1Mi). Suffixes are case-sensitive.");
}

std::int64_t parse_size_to_bytes(const json::Value* value) {
  if (value == nullptr || value->is_null()) return 0;
  if (value->is_boolean()) return value->boolean() ? 1 : 0;
  if (value->is_number()) {
    if (value->is_integer()) return std::max<std::int64_t>(0, value->integer());
    const double number = value->number();
    if (std::isnan(number)) {
      std::cerr << "HiCache: Invalid size nan for HiCacheFile; disabling.\n";
      return 0;
    }
    if (number <= 0) return 0;
    if (number >= static_cast<double>(kInt64Max)) return kInt64Max;
    return std::max<std::int64_t>(0, static_cast<std::int64_t>(number));
  }
  if (value->is_string()) {
    const auto s = strip(value->string());
    if (s.empty() || s == "0") return 0;
    try {
      return std::max<std::int64_t>(0, human_readable_int(s));
    } catch (const std::invalid_argument&) {
    }
  }
  std::cerr << "HiCache: Invalid size for HiCacheFile; disabling.\n";
  return 0;
}

LRUFileEvictor::LRUFileEvictor(std::string file_path, std::vector<std::string> owned_suffixes,
                               std::int64_t tp_rank, const json::Value::Object* extra_config,
                               std::function<void(const std::string&)> on_evict)
    : file_path_(std::move(file_path)), owned_suffixes_(std::move(owned_suffixes)),
      tp_rank_(tp_rank), on_evict_(std::move(on_evict)) {
  load_config(extra_config ? *extra_config : json::Value::Object{});
  eviction_enabled_ = max_size_bytes_ > 0 || min_free_bytes_ > 0;
  if (!eviction_enabled_) return;
  // Clamp max_size to the filesystem capacity.
  if (const auto fs = fs_stats(); fs && max_size_bytes_ > 0) {
    const auto safe_max = std::max<std::int64_t>(0, fs->first - min_free_bytes_);
    if (max_size_bytes_ > safe_max) {
      std::cerr << "HiCache: HiCacheFile max_size exceeds filesystem capacity; clamping to "
                << safe_max << " B.\n";
      max_size_bytes_ = safe_max;
    }
  }
  scan_existing_files();
  std::lock_guard lock(mutex_);
  if (max_size_bytes_ > 0 && total_bytes_ > max_size_bytes_) evict_locked(0);
  if (min_free_bytes_ > 0) enforce_free_space_locked(0);
  std::cerr << "HiCache: HiCacheFile eviction enabled: cap=" << max_size_bytes_
            << " B, watermark=" << eviction_ratio_ << ", min_free=" << min_free_bytes_
            << " B, existing=" << total_bytes_ << " B (" << lru_.size() << " entries)\n";
}

void LRUFileEvictor::load_config(const json::Value::Object& extra) {
  const auto get = [&](const char* key) -> const json::Value* {
    const auto it = extra.find(key);
    return it == extra.end() || it->second.is_null() ? nullptr : &it->second;
  };
  max_size_bytes_ = parse_size_to_bytes(get("max_size"));
  const json::Value default_min_free(std::string("0"));
  const auto* min_free = get("min_free_space");
  min_free_bytes_ = parse_size_to_bytes(min_free ? min_free : &default_min_free);
  eviction_ratio_ = 0.9;
  if (const auto* ratio = get("eviction_ratio")) {
    if (const auto parsed = python_float(*ratio)) eviction_ratio_ = *parsed;
  }
  if (!(eviction_ratio_ > 0.0 && eviction_ratio_ <= 1.0)) eviction_ratio_ = 0.9;
}

bool LRUFileEvictor::owns(const std::string& suffixed_key) const {
  return std::any_of(owned_suffixes_.begin(), owned_suffixes_.end(),
                     [&](const std::string& suffix) { return suffixed_key.ends_with(suffix); });
}

std::int64_t LRUFileEvictor::total_bytes() const {
  std::lock_guard lock(mutex_);
  return total_bytes_;
}

std::vector<std::pair<std::string, std::int64_t>> LRUFileEvictor::entries() const {
  std::lock_guard lock(mutex_);
  return {lru_.begin(), lru_.end()};
}

void LRUFileEvictor::push_mru_locked(const std::string& key, std::int64_t bytes) {
  lru_.emplace_back(key, bytes);
  index_[key] = std::prev(lru_.end());
}

void LRUFileEvictor::erase_locked(const std::string& key) {
  const auto it = index_.find(key);
  if (it == index_.end()) return;
  total_bytes_ -= it->second->second;
  lru_.erase(it->second);
  index_.erase(it);
}

bool LRUFileEvictor::reserve(const std::string& suffixed_key, std::int64_t value_bytes,
                             const std::string& key) {
  if (!eviction_enabled_) return true;
  if (!owns(suffixed_key)) {
    std::cerr << "HiCache: HiCacheFile rank " << tp_rank_ << " does not own key " << key
              << "; not caching it because file eviction is enabled.\n";
    return false;
  }
  if (max_size_bytes_ > 0 && value_bytes > max_size_bytes_) {
    std::cerr << "HiCache: HiCacheFile: value " << value_bytes << " B exceeds cap "
              << max_size_bytes_ << " B; not caching " << key << '\n';
    return false;
  }
  std::lock_guard lock(mutex_);
  if (max_size_bytes_ > 0 && total_bytes_ + value_bytes > max_size_bytes_) {
    evict_locked(value_bytes);
    if (total_bytes_ + value_bytes > max_size_bytes_) {
      std::cerr << "HiCache: HiCacheFile: no evictable space for " << value_bytes
                << " B under cap " << max_size_bytes_ << " B; not caching " << key << '\n';
      return false;
    }
  }
  if (min_free_bytes_ > 0 && !enforce_free_space_locked(value_bytes)) {
    std::cerr << "HiCache: HiCacheFile: filesystem hosting '" << file_path_
              << "' would fall below min_free=" << min_free_bytes_ << " B after writing "
              << value_bytes << " B; refusing " << key << " to avoid OOM/ENOSPC.\n";
    return false;
  }
  // Pre-reserve at MRU so a concurrent evict won't grab this slot.
  erase_locked(suffixed_key);
  push_mru_locked(suffixed_key, value_bytes);
  pending_writes_.insert(suffixed_key);
  total_bytes_ += value_bytes;
  return true;
}

void LRUFileEvictor::commit(const std::string& suffixed_key) {
  if (!eviction_enabled_) return;
  std::lock_guard lock(mutex_);
  pending_writes_.erase(suffixed_key);
}

void LRUFileEvictor::abort(const std::string& suffixed_key) {
  if (!eviction_enabled_) return;
  std::lock_guard lock(mutex_);
  erase_locked(suffixed_key);
  pending_writes_.erase(suffixed_key);
}

void LRUFileEvictor::touch(const std::string& suffixed_key, const std::string& tensor_path) {
  if (!eviction_enabled_ || !owns(suffixed_key)) return;
  {
    std::lock_guard lock(mutex_);
    if (const auto it = index_.find(suffixed_key); it != index_.end()) {
      lru_.splice(lru_.end(), lru_, it->second);
      return;
    }
  }
  struct stat st {};
  if (::stat(tensor_path.c_str(), &st) != 0) return;
  std::lock_guard lock(mutex_);
  if (const auto it = index_.find(suffixed_key); it != index_.end()) {
    lru_.splice(lru_.end(), lru_, it->second);
  } else {
    push_mru_locked(suffixed_key, st.st_size);
    total_bytes_ += st.st_size;
  }
}

void LRUFileEvictor::clear() {
  std::lock_guard lock(mutex_);
  lru_.clear();
  index_.clear();
  pending_writes_.clear();
  total_bytes_ = 0;
}

std::optional<std::pair<std::int64_t, std::int64_t>> LRUFileEvictor::fs_stats() const {
  struct statvfs st {};
  if (::statvfs(file_path_.c_str(), &st) != 0) return std::nullopt;
  return std::pair{static_cast<std::int64_t>(st.f_blocks) * static_cast<std::int64_t>(st.f_frsize),
                   static_cast<std::int64_t>(st.f_bavail) * static_cast<std::int64_t>(st.f_frsize)};
}

bool LRUFileEvictor::enforce_free_space_locked(std::int64_t value_bytes) {
  if (min_free_bytes_ <= 0) return true;
  auto fs = fs_stats();
  if (!fs) return true;
  // Unlinks free space; credit reclaimed bytes instead of re-probing.
  const auto free = fs->second;
  evict_while([&](std::int64_t reclaimed) {
    return (free + reclaimed) - value_bytes < min_free_bytes_;
  });
  fs = fs_stats();
  if (!fs) return true;
  return fs->second - value_bytes >= min_free_bytes_;
}

void LRUFileEvictor::scan_existing_files() {
  std::error_code error;
  std::filesystem::directory_iterator it(file_path_, error);
  if (error) return;
  struct Entry { double mtime; std::string stem; std::int64_t size; };
  std::vector<Entry> entries;
  for (const auto& entry : it) {
    const auto name = entry.path().filename().string();
    if (!name.ends_with(".bin")) continue;
    auto stem = name.substr(0, name.size() - 4);
    if (!owns(stem)) continue;
    struct stat st {};
    if (::stat(entry.path().c_str(), &st) != 0) continue;
    // Modification time: seconds plus nanoseconds as one double.
    const double mtime = static_cast<double>(st.st_mtim.tv_sec) +
                         static_cast<double>(st.st_mtim.tv_nsec) * 1e-9;
    entries.push_back({mtime, std::move(stem), static_cast<std::int64_t>(st.st_size)});
  }
  std::stable_sort(entries.begin(), entries.end(),
                   [](const Entry& a, const Entry& b) { return a.mtime < b.mtime; });
  for (auto& e : entries) {
    erase_locked(e.stem);
    push_mru_locked(e.stem, e.size);
    total_bytes_ += e.size;
  }
}

std::pair<LRUFileEvictor::EvictOutcome, std::int64_t> LRUFileEvictor::evict_one_lru_locked() {
  if (lru_.empty()) return {EvictOutcome::Stop, 0};
  auto [stem, size] = lru_.front();
  if (pending_writes_.contains(stem)) {
    // Keep in-flight reservations at MRU; their file isn't committed yet.
    lru_.splice(lru_.end(), lru_, lru_.begin());
    return {EvictOutcome::Skipped, 0};
  }
  const auto path = file_path_ + "/" + stem + ".bin";
  std::int64_t freed = 0;
  if (std::remove(path.c_str()) == 0) {
    freed = size;
  } else if (errno != ENOENT) {
    std::cerr << "HiCache: HiCacheFile eviction failed for " << stem << '\n';
    return {EvictOutcome::Stop, 0};  // stays at the LRU end
  }
  if (on_evict_) on_evict_(stem);
  index_.erase(stem);
  lru_.pop_front();
  total_bytes_ -= size;
  return {EvictOutcome::Evicted, freed};
}

template <typename Continue>
std::int64_t LRUFileEvictor::evict_while(Continue should_continue) {
  std::int64_t reclaimed = 0;
  auto attempts_left = lru_.size();
  while (!lru_.empty() && attempts_left > 0 && should_continue(reclaimed)) {
    const auto [outcome, freed] = evict_one_lru_locked();
    if (outcome == EvictOutcome::Stop) break;
    if (outcome == EvictOutcome::Skipped) {
      --attempts_left;
      continue;
    }
    reclaimed += freed;
    attempts_left = lru_.size();
  }
  return reclaimed;
}

void LRUFileEvictor::evict_locked(std::int64_t needed_bytes) {
  if (max_size_bytes_ <= 0) return;
  const auto target = std::max<std::int64_t>(
      0, static_cast<std::int64_t>(static_cast<double>(max_size_bytes_) * eviction_ratio_) -
             needed_bytes);
  evict_while([&](std::int64_t) { return total_bytes_ > target; });
}

}  // namespace qvac_grid
