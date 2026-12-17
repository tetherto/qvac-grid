#include "qvac_grid/layers/attention/qsa_extend_plan.h"
#include "qvac_grid/utils/host_tensor.h"

#include <algorithm>
#include <limits>
#include <set>
#include <stdexcept>
#include <type_traits>

namespace qvac_grid {

void QsaExtendPlan::validate_sequences(
    const std::vector<std::int32_t>& lens,
    const std::vector<std::int64_t>& slots,
    const std::vector<std::int64_t>& prefixes) const {
  if (!lengths.defined() || lengths_ != lens || slots_ != slots || prefixes_ != prefixes)
    throw std::logic_error("QSA extend plan reused with different sequences");
}

void QsaExtendPlan::prepare(
    const std::vector<std::int32_t>& starts,
    const std::vector<std::int32_t>& lens,
    const std::vector<std::int64_t>& slots,
    const std::vector<std::int64_t>& prefixes,
    std::int64_t ratio, std::int64_t capacity, std::int64_t prior_rows,
    bool paged, const at::Device& device) {
  if (lengths.defined()) {
    validate_sequences(lens, slots, prefixes);
    if (starts_ != starts || ratio_ != ratio || capacity_ != capacity ||
        prior_rows_ != prior_rows || paged_ != paged || lengths.device() != device)
      throw std::logic_error("QSA extend plan reused with different geometry");
    return;
  }
  const auto n = lens.size();
  if (!n || starts.size() != n || slots.size() != n || prefixes.size() != n ||
      ratio <= 0 || capacity <= 0 || prior_rows < 0)
    throw std::invalid_argument("invalid QSA extend geometry");
  std::int64_t cursor = 0, kv_cursor = 0;
  std::set<std::int64_t> seen;
  bool crosses = false;
  for (std::size_t i = 0; i < n; ++i) {
    if (starts[i] != cursor || lens[i] <= 0 || prefixes[i] < 0 ||
        prefixes[i] >= capacity || lens[i] >= capacity - prefixes[i] ||
        slots[i] < 0 || slots[i] > std::numeric_limits<std::int32_t>::max() ||
        !seen.insert(slots[i]).second)
      throw std::invalid_argument("QSA extend rows must be dense with unique slots");
    cursor += lens[i];
    kv_cursor += prefixes[i] + lens[i];
    if (cursor > std::numeric_limits<std::int32_t>::max() ||
        kv_cursor > std::numeric_limits<std::int32_t>::max())
      throw std::invalid_argument("QSA extend exceeds int32 kernel metadata");
    crosses |= prefixes[i] % ratio != 0 &&
        (prefixes[i] + lens[i]) / ratio > prefixes[i] / ratio;
  }

  // Two owning uploads, one per ABI dtype. All layer metadata is a view.
  std::vector<std::int32_t> ints;
  std::vector<std::int64_t> longs;
  auto append = [](auto& dst, const auto& values) {
    // Separately uploaded tensors give every pointer the alignment used by
    // Triton's divisible-by-16 specialization. Preserve that class for packed
    // views too, independently of the request count.
    using Element = typename std::decay_t<decltype(dst)>::value_type;
    constexpr std::size_t alignment = 16 / sizeof(Element);
    dst.resize((dst.size() + alignment - 1) / alignment * alignment);
    const auto start = static_cast<std::int64_t>(dst.size());
    dst.insert(dst.end(), values.begin(), values.end());
    return start;
  };
  std::vector<std::int32_t> slots32(slots.begin(), slots.end()), totals, groups, final_groups;
  std::vector<std::int64_t> query_cu{0}, key_cu{0}, rows, tail_slot, positions, sources;
  for (std::size_t i = 0; i < n; ++i) {
    const auto end = prefixes[i] + lens[i];
    totals.push_back(static_cast<std::int32_t>(end));
    groups.push_back(static_cast<std::int32_t>(end / ratio - prefixes[i] / ratio));
    final_groups.push_back(static_cast<std::int32_t>(end / ratio));
    query_cu.push_back(query_cu.back() + lens[i]);
    key_cu.push_back(key_cu.back() + end);
    for (std::int64_t j = lens[i] - std::min<std::int64_t>(lens[i], ratio); j < lens[i]; ++j) {
      rows.push_back(starts[i] + j);
      tail_slot.push_back(slots[i]);
      positions.push_back(prefixes[i] + j);
    }
    for (std::int64_t g = 0; g < groups.back(); ++g)
      for (std::int64_t m = 0; m < ratio; ++m) {
        const auto logical = prefixes[i] / ratio * ratio + g * ratio + m;
        sources.push_back(logical < prefixes[i]
            ? (paged ? slots[i] * ratio + logical % ratio : slots[i] * capacity + logical)
            : (crosses ? prior_rows : 0) + starts[i] + logical - prefixes[i]);
      }
  }
  const auto li = append(ints, lens), si = append(ints, slots32), ti = append(ints, totals);
  const auto gi = append(ints, groups), fi = append(ints, final_groups);
  const auto sl = append(longs, slots), qc = append(longs, query_cu), kc = append(longs, key_cu);
  const auto tr = append(longs, rows), ts = append(longs, tail_slot), tp = append(longs, positions);
  const auto pr = append(longs, prefixes), so = append(longs, sources);
  const auto gpu_int = host_tensor(ints, at::kInt, device);
  const auto gpu_long = host_tensor(longs, at::kLong, device);
  lengths = gpu_int.narrow(0, li, n); slots_int = gpu_int.narrow(0, si, n);
  total_lengths = gpu_int.narrow(0, ti, n); group_counts = gpu_int.narrow(0, gi, n);
  final_group_counts = gpu_int.narrow(0, fi, n);
  slots_long = gpu_long.narrow(0, sl, n); cu_query = gpu_long.narrow(0, qc, n + 1);
  cu_key = gpu_long.narrow(0, kc, n + 1); tail_rows = gpu_long.narrow(0, tr, rows.size());
  tail_slots = gpu_long.narrow(0, ts, rows.size()); tail_positions = gpu_long.narrow(0, tp, rows.size());
  prefix_lengths = gpu_long.narrow(0, pr, n); source_indices = gpu_long.narrow(0, so, sources.size());
  starts_ = starts; lengths_ = lens; slots_ = slots; prefixes_ = prefixes;
  ratio_ = ratio; capacity_ = capacity; prior_rows_ = prior_rows; paged_ = paged;
}

}  // namespace qvac_grid
