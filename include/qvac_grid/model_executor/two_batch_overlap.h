#pragma once

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAEvent.h>
#include <array>
#include <functional>
#include <span>
#include <vector>

namespace qvac_grid {
class NcclGroup;

// Prefer a sequence boundary; split a sequence at half the tokens when that
// boundary is too imbalanced.
std::int64_t tbo_split_tokens(std::span<const std::int32_t> lengths, double threshold);

// Two child batches share a compute stream. Their gathers and returns use a
// single communication stream so every rank submits collectives in the same order.
class TwoBatchOverlap {
 public:
  TwoBatchOverlap(NcclGroup&, const std::vector<std::int64_t>& counts,
                  const std::vector<std::int64_t>& first, int device);
  // Child inputs occupy adjacent slices of one buffer. Shared experts run
  // per child; the grouped routed experts consume both slices in one launch.
  using Transform = std::function<at::Tensor(const at::Tensor&)>;
  using RoutedExperts = std::function<at::Tensor(const at::Tensor&, const at::Tensor&)>;
  using FinishChild = std::function<at::Tensor(std::int64_t start, at::Tensor slot, const at::Tensor& shared)>;
  using DeferredExperts = std::function<FinishChild(const at::Tensor&, const at::Tensor&)>;
  at::Tensor forward_deferred(const at::Tensor& local, const Transform& route,
                              const Transform& shared, const DeferredExperts& routed,
                              bool defer_second = false);
  // defer_second: return once the first child's rows are back; the second
  // child's return stays in flight until join_second().
  at::Tensor forward(const at::Tensor& local, const Transform& route,
                     const Transform& shared, const RoutedExperts& routed,
                     bool defer_second = false);
  void join_second();
  // Joins the deferred return now; the next join_second() is then a no-op.
  void join_second_early();
  // This rank's first-child rows.
  std::int64_t first_rows() const;
  // Start a child's gather once its rows of `local` (the whole local operand
  // later passed to forward) are final; children start in order, and forward
  // gathers the rest. The gathered bytes and their order are unchanged.
  void issue_gather(std::size_t child, const at::Tensor& local);

 private:
  NcclGroup& group_;
  c10::cuda::CUDAStream comm_;
  std::array<std::vector<std::int64_t>, 2> sizes_;
  std::array<std::int64_t, 2> totals_{};
  at::cuda::CUDAEvent input_ready_, routes_ready_, finished_;
  at::cuda::CUDAEvent first_gathered_, gathered_, computed_, second_ready_;
  std::array<at::cuda::CUDAEvent, 2> returned_;
  at::Tensor hidden_, routes_;
  std::size_t issued_ = 0;
  bool deferred_ = false;
  bool joined_early_ = false;
};
}  // namespace qvac_grid
