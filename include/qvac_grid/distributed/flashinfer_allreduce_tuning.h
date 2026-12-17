#pragma once

// One-shot or two-shot for FlashInfer's TRT-LLM all-reduce, and the per-GPU
// limit a package's `flashinfer_allreduce` data file may set for the plain
// all-reduce.

#include "qvac_grid/utils/json.h"

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace qvac_grid {

class NcclGroup;
class PackageKernels;

// FlashInfer's TRT-LLM all-reduce choice for use_oneshot=None on a bf16
// input: the communication size in MiB
// (token_num * hidden_dim * 2 * world_size * 2 bytes) is compared with a
// per-world-size limit (world sizes 2, 4 and 8 only; any other throws), then
// a Lamport size above MAX_COMM_SIZE forces two-shot, which needs more tokens
// than ranks. `oneshot_max_comm_mib`, when set, replaces the heuristic's
// limit; a two-shot choice it makes for no more tokens than ranks stays
// one-shot.
[[nodiscard]] bool flashinfer_use_oneshot(std::int64_t token_num, std::int64_t hidden_dim,
                                          std::int64_t world_size,
                                          std::optional<double> oneshot_max_comm_mib = std::nullopt);

// The one-shot limit (MiB of FlashInfer's communication size) of the
// `flashinfer_allreduce` table entry whose device_name is every rank's device
// and whose world_size is `world_size`; nullopt when none matches. A malformed
// table or two entries for one device and world size throw.
[[nodiscard]] std::optional<double> flashinfer_allreduce_oneshot_max_comm_mib(
    const json::Value& table, const std::vector<std::string>& device_names,
    std::int64_t world_size);

// Plain all-reduce input sizes, in bytes, that the custom all-reduce
// (CustomAllReduceV2) takes before FlashInfer's (both bounds inclusive).
struct AllReduceByteRange {
  std::int64_t min_bytes{};
  std::int64_t max_bytes{};
};

// The optional `custom_all_reduce_first` entry of a `flashinfer_allreduce`
// table whose device_name is every rank's device and whose world_size is
// `world_size`; nullopt when the table has no such list or no entry matches.
// A malformed entry or two entries for one device and world size throw.
[[nodiscard]] std::optional<AllReduceByteRange> flashinfer_allreduce_custom_first_bytes(
    const json::Value& table, const std::vector<std::string>& device_names,
    std::int64_t world_size);

// Sets `group`'s plain FlashInfer all-reduce to the matching entries of the
// package's `flashinfer_allreduce` data file: the one-shot limit, and the
// sizes the group's custom all-reduce takes first. Nothing when the group has
// no FlashInfer all-reduce, the package has no such file or no entry matches.
// Collective in process-rank mode (gathers the rank devices): every rank
// calls it at the same point.
void apply_flashinfer_allreduce_tuning(NcclGroup& group, const PackageKernels& kernels,
                                       std::string_view log_prefix);

}  // namespace qvac_grid
