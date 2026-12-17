#pragma once
#include <ATen/ATen.h>
#include <array>
#include <cstdint>
#include <memory>
#include <optional>
namespace qvac_grid {
class NcclGroup;
class PackageKernels;
// The MAX_LEN attention-DP MoE transport over the TP group's custom
// all-reduce planes, for groups of one rank per attention-DP shard
// (attention TP 1), in place of an NCCL all-gather of the equal per-shard
// slots and a full all-reduce plus dp_scatter of the summed MoE output. This
// transport (AGENTS.md section 3) keeps every bit of both:
// - all_gather: the pinned NVLink pull all-gather (multicast stores into a
//   symmetric buffer this transport owns), pure data movement;
// - reduce_scatter: the reduce-scatter half of the custom all-reduce's
//   2shot_pull, run only when all_reduce_sum would run that 2shot_pull
//   (NcclGroup::custom_two_shot_pull_multicast), so each rank's rows equal
//   the all-reduce's there without the all-gather half, the copy out and
//   the scatter.
// - ring_reduce_scatter: for a return the caller runs as an NCCL
//   reduce-scatter (an expert-parallel MoE), the same sum over the pull
//   plane, added in the ring's order. Taken only when the group's NCCL
//   reduce-scatter proved to add in that order (checked once, at make).
// Chosen by plane capability and the package's kernels, never by model name.
class DpRowTransport {
 public:
  // Collective (symmetric allocation): every rank calls it at the same
  // point, outside CUDA-graph capture. Null when the group has one rank, no
  // custom all-reduce with multicast and a pull plane, or the package lacks
  // the bfloat16 pull all-gather or the group's world-size reduce-scatter.
  // `max_rows` bounds one rank's gathered rows (its decode/verify rows).
  static std::shared_ptr<DpRowTransport> make(std::shared_ptr<NcclGroup> group,
                                              const PackageKernels& kernels, std::int64_t width,
                                              at::ScalarType dtype, std::int64_t max_rows,
                                              bool reduce_scatter_any_size = false);
  // Whether the package ships the kernels make() needs for this world size.
  [[nodiscard]] static bool packaged(const PackageKernels& kernels, int world_size);
  virtual ~DpRowTransport() = default;
  // Whether `x` has this transport's row shape and type (device, dtype,
  // width, 2-D, contiguous); callers keep NCCL for anything else.
  [[nodiscard]] virtual bool accepts(const at::Tensor& x) const noexcept = 0;
  // Every rank's equal `local` slot, rank-major, as a view of this
  // transport's symmetric buffer, valid until its next all_gather; nullopt
  // (caller gathers with NCCL) when `local` exceeds the buffer.
  virtual std::optional<at::Tensor> all_gather(const at::Tensor& local) = 0;
  // The same for rows held as four columns that together are one row of this
  // transport, with the package's dp_column_gather `kernel`: every rank's rows
  // of each column, as views of the symmetric buffer under the same lifetime.
  // Column `by_group` (-1: none) is held as [k, rows] and returned as
  // [k, world * rows]; rows * element size must be a multiple of 16 bytes.
  virtual std::optional<std::array<at::Tensor, 4>> all_gather(void* kernel,
                                                              const std::array<at::Tensor, 4>& columns,
                                                              std::int64_t by_group = -1) = 0;
  // This rank's equal slot of all_reduce_sum(global) into `local` when the
  // group's all-reduce would run 2shot_pull for `global`; false (nothing
  // touched) otherwise. Made with reduce_scatter_any_size, it also runs the
  // multicast 2shot_pull reduce-scatter for any other size the pull plane
  // holds (the all-reduce's push range in decode): the same sum, summed in
  // the pull order instead of the push all-reduce's. A model opts in, since
  // the order changes the last bits.
  virtual bool reduce_scatter(at::Tensor& local, const at::Tensor& global) = 0;
  // This rank's staging memory for a decode-sized reduce_scatter of `rows`
  // rows per rank, as a [world * rows, width] tensor: partials written there
  // and passed as `global` skip the staging copy. Valid until the group's next
  // pull collective; undefined for sizes the sparse or NCCL return takes.
  virtual at::Tensor stage(std::int64_t rows) = 0;
  // The same for a prefill-sized return of an expert-parallel MoE, where
  // `ids` ([rows, topk] int32) are the experts of this rank's own rows and
  // rank r holds [r, r + 1) * experts_per_rank: the next reduce_scatter of
  // that memory reads a peer's row only if the peer holds one of its experts.
  // Every rank must decide alike; undefined where the sparse return declines.
  virtual at::Tensor sparse_stage(std::int64_t rows, const at::Tensor& ids, std::int64_t experts_per_rank) = 0;
  // This rank's equal slot of the group's NCCL reduce-scatter of `global`
  // into `local` (which may be that slot of `global`), bit for bit; false
  // (nothing touched) when the package lacks the kernel, the group's NCCL
  // ring adds in another order, or `global` exceeds the pull plane.
  virtual bool ring_reduce_scatter(at::Tensor& local, const at::Tensor& global) = 0;
  // This rank's staging memory for a ring_reduce_scatter of `rows` rows per
  // rank, as a [world * rows, width] tensor: partials written there and
  // passed as `global` skip the staging copy (`local` must then be other
  // memory). Valid until the next collective of this transport. Undefined
  // when ring_reduce_scatter would decline that size.
  virtual at::Tensor ring_stage(std::int64_t rows) = 0;
  [[nodiscard]] virtual std::uint64_t gathers() const noexcept = 0;
  [[nodiscard]] virtual std::uint64_t reduce_scatters() const noexcept = 0;
  [[nodiscard]] virtual std::uint64_t ring_reduce_scatters() const noexcept = 0;
  // Whether ring_reduce_scatter can be taken (kernel packaged, order proved).
  [[nodiscard]] virtual bool ring_order_verified() const noexcept = 0;
};
}  // namespace qvac_grid
