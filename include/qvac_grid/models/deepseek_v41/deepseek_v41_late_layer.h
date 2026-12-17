#pragma once
#include <algorithm>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <vector>

namespace qvac_grid {
struct DeepseekV41LateLayerLayout {
  std::vector<std::int64_t> rows, lengths, floors;
};
// DSpark's FULL marker requests indexed auxiliary features, not full decoder
// rows. Prompt logprob readers still retain their whole extend.
inline std::vector<bool> deepseek_v41_late_layer_whole_extend(
    const std::vector<std::int64_t>& extend_lengths,bool full_hidden_states,
    bool dspark,const std::optional<std::vector<std::int64_t>>& logprob_starts={}) {
  if(extend_lengths.empty() ||
     (logprob_starts && logprob_starts->size()!=extend_lengths.size()) ||
     std::any_of(extend_lengths.begin(),extend_lengths.end(),[](auto n){return n<=0;}))
    throw std::invalid_argument("invalid V4.1 whole-extend readers");
  if(full_hidden_states && !dspark)return std::vector<bool>(extend_lengths.size(),true);
  if(!logprob_starts)return {};
  std::vector<bool> whole;whole.reserve(extend_lengths.size());
  for(std::size_t i=0;i<extend_lengths.size();++i)whole.push_back((*logprob_starts)[i]<extend_lengths[i]);
  return std::any_of(whole.begin(),whole.end(),[](bool value){return value;})?whole:std::vector<bool>{};
}
// Whole-extend readers retain plain windows; ordinary requests keep their
// last window rows with a common replay floor.
inline DeepseekV41LateLayerLayout deepseek_v41_late_layer_layout(
    const std::vector<std::int64_t>& sequence_lengths,
    const std::vector<std::int64_t>& extend_lengths, std::int64_t window,
    const std::vector<bool>& whole = {}) {
  if (window <= 0 || sequence_lengths.empty() ||
      sequence_lengths.size() != extend_lengths.size() ||
      (!whole.empty() && whole.size() != extend_lengths.size()))
    throw std::invalid_argument("invalid V4.1 late-layer layout");
  DeepseekV41LateLayerLayout result;
  std::int64_t offset = 0;
  for (std::size_t r = 0; r < extend_lengths.size(); ++r) {
    const auto n = extend_lengths[r], s = sequence_lengths[r];
    if (n <= 0 || s < n) throw std::invalid_argument("invalid V4.1 late-layer extent");
    const bool full = !whole.empty() && whole[r];
    const auto t = full ? n : std::min(n, window);
    const auto floor = std::max<std::int64_t>(0, full ? s - t - window : s - window);
    result.lengths.push_back(t);
    for (std::int64_t i = n - t; i < n; ++i) {
      result.rows.push_back(offset + i);
      result.floors.push_back(floor);
    }
    offset += n;
  }
  return result;
}
// The late-layer tail lengths summed: the rows of
// deepseek_v41_late_layer_layout, from the extend lengths alone.
inline std::int64_t deepseek_v41_late_layer_tail_rows(
    const std::vector<std::int64_t>& extend_lengths, std::int64_t window,
    const std::vector<bool>& whole = {}) {
  if (window <= 0 || (!whole.empty() && whole.size() != extend_lengths.size()))
    throw std::invalid_argument("invalid V4.1 late-layer tail");
  std::int64_t rows = 0;
  for (std::size_t r = 0; r < extend_lengths.size(); ++r) {
    if (extend_lengths[r] <= 0) throw std::invalid_argument("invalid V4.1 late-layer extent");
    rows += !whole.empty() && whole[r] ? extend_lengths[r] : std::min(extend_lengths[r], window);
  }
  return rows;
}
}  // namespace qvac_grid
