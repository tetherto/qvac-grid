#include "qvac_grid/layers/attention/gdn_verify_tuples.h"

#include "qvac_grid/kernels/package_kernels.h"
#include "qvac_grid/kernels/triton_specialization.h"

#include <c10/cuda/CUDAStream.h>

#include <cstdint>
#include <stdexcept>

namespace qvac_grid {
namespace {

// _reconstruct_ssm_from_tuples' fixed tile: 32 values per program, the whole
// key dimension, four warps (the warp count only spreads the tile over lanes;
// every element runs its own scalar recurrence).
constexpr std::int64_t kValueTile = 32;

std::int64_t cdiv(std::int64_t a, std::int64_t b) { return (a + b - 1) / b; }
std::int64_t next_power_of_2(std::int64_t x) {
  std::int64_t n = 1;
  while (n < x) n <<= 1;
  return n;
}
std::uint32_t u32(std::int64_t x) { return static_cast<std::uint32_t>(x); }

void validate(const at::Tensor& temporal, const GDNVerifyTuples& tuples) {
  if (temporal.dim() != 5 || !tuples.defined() || tuples.u.dim() != 5 ||
      tuples.k.dim() != 5 || tuples.g.dim() != 4)
    throw std::invalid_argument("GDN tuple replay requires packed [layers, ...] state and tuples");
  const auto layers = temporal.size(0), hv = temporal.size(2);
  const auto v = temporal.size(3), k = temporal.size(4);
  for (const auto* t : {&tuples.u, &tuples.k, &tuples.g})
    if (t->size(0) != layers || t->size(1) != tuples.u.size(1) ||
        t->size(2) != tuples.u.size(2) || t->size(3) != hv ||
        t->scalar_type() != at::kFloat || t->device() != temporal.device())
      throw std::invalid_argument("GDN verify tuples do not match the recurrent state");
  if (tuples.u.size(4) != v || tuples.k.size(4) != k)
    throw std::invalid_argument("GDN verify tuples do not match the state's value/key dimensions");
}

}  // namespace

std::string gdn_verify_tuple_replay_options() {
  return "{'num_warps': 4, 'debug': False, 'instrumentation_mode': ''}";
}

TritonLaunchArgs gdn_verify_tuple_replay_args(const at::Tensor& temporal,
    const GDNVerifyTuples& tuples, const at::Tensor& slots, const at::Tensor& destinations,
    const at::Tensor& rows, const at::Tensor& steps) {
  const auto v = temporal.size(3), k = temporal.size(4);
  TritonLaunchArgs args;
  args.pointer(temporal).pointer(tuples.u).pointer(tuples.k).pointer(tuples.g)
      .pointer(slots).pointer(destinations).pointer(rows).pointer(steps)
      .integer(v).integer(k).integer(temporal.size(1)).integer(tuples.u.size(1))
      .constexpr_int(tuples.u.size(2)).constexpr_int(kValueTile)
      .constexpr_int(next_power_of_2(k)).constexpr_int(cdiv(v, kValueTile))
      // NVIDIA pins the verify kernel's rounding with mul.rn/fma.rn PTX.
      .constexpr_bool(true);
  for (const auto* t : {&temporal, &tuples.u, &tuples.k, &tuples.g})
    for (std::int64_t d = 0; d < t->dim(); ++d) args.integer(t->stride(d));
  return args;
}

void replay_gdn_verify_tuples(const PackageKernels& kernels, const at::Tensor& temporal,
    const GDNVerifyTuples& tuples, const at::Tensor& slots, const at::Tensor& rows,
    const at::Tensor& steps, const at::Tensor& destinations) {
  validate(temporal, tuples);
  const auto requests = slots.numel();
  if (slots.dim() != 1 || rows.sizes() != slots.sizes() || steps.sizes() != slots.sizes() ||
      (destinations.defined() && destinations.sizes() != slots.sizes()))
    throw std::invalid_argument("GDN tuple replay requires one slot, row and step per request");
  if (requests == 0) return;
  const auto pool = slots.to(at::kLong).contiguous();
  const auto dest = destinations.defined() ? destinations.to(at::kLong).contiguous() : pool;
  const auto row = rows.to(at::kLong).contiguous();
  const auto step = steps.to(at::kInt).contiguous();
  auto args = gdn_verify_tuple_replay_args(temporal, tuples, pool, dest, row, step);
  const auto layers = temporal.size(0), hv = temporal.size(2), v = temporal.size(3);
  kernels.launch_triton(kGDNVerifyTupleReplayKernel, args, gdn_verify_tuple_replay_options(),
      {u32(layers), u32(requests), u32(hv * cdiv(v, kValueTile))},
      reinterpret_cast<CUstream>(
          c10::cuda::getCurrentCUDAStream(temporal.device().index()).stream()));
}

}  // namespace qvac_grid
