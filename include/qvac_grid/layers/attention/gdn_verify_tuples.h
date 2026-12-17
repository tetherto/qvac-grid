#pragma once

#include <ATen/ATen.h>

#include <string>

namespace qvac_grid {
class PackageKernels;
class TritonLaunchArgs;

// The lossless GDN tuple verify (a linear draft chain with the Triton
// verify kernel). Instead of a full [HV, V, K] state snapshot
// per draft step, target verify stores the step's corrected value
// u = beta * (v - k^T * decayed h), its L2-normalized key k and its log-decay
// g, all FP32 whatever the state dtype. The commit replays
// h = fma(k, u, mul.rn(h, exp(g))) from the pre-verify slot state through the
// accepted step, which is bit-identical to scattering the snapshot. Request
// rows, not state slots, index the tuples. Per layer, or with every layer
// packed in front: u [rows, steps, HV, V], k [rows, steps, HV, K],
// g [rows, steps, HV].
struct GDNVerifyTuples {
  at::Tensor u, k, g;
  [[nodiscard]] bool defined() const noexcept { return u.defined(); }
  [[nodiscard]] GDNVerifyTuples layer(std::int64_t index) const {
    return {u.select(0, index), k.select(0, index), g.select(0, index)};
  }
};

// _reconstruct_ssm_from_tuples: for every request i, replay the steps
// 0 .. steps[i] of tuple row rows[i] onto temporal[:, slots[i]] and store the
// state into temporal[:, destinations[i]] (in place when `destinations` is
// undefined). temporal [layers, slots, HV, V, K]; tuples packed over the same
// layers. Rows whose step is negative, or whose slot, destination or tuple row
// is out of range (a -1 padding row), are left untouched. Every replay reads
// the pre-verify state, so a replay into another slot (a checkpoint) must run
// before the in-place one.
void replay_gdn_verify_tuples(const PackageKernels& kernels, const at::Tensor& temporal,
    const GDNVerifyTuples& tuples, const at::Tensor& slots, const at::Tensor& rows,
    const at::Tensor& steps, const at::Tensor& destinations = {});
// _recon_kernel's launch arguments (int64 slots, destinations and rows, int32
// steps) and options, for the warm-up keys.
[[nodiscard]] TritonLaunchArgs gdn_verify_tuple_replay_args(const at::Tensor& temporal,
    const GDNVerifyTuples& tuples, const at::Tensor& slots, const at::Tensor& destinations,
    const at::Tensor& rows, const at::Tensor& steps);
[[nodiscard]] std::string gdn_verify_tuple_replay_options();
inline constexpr char kGDNVerifyTupleReplayKernel[] = "_recon_kernel";

}  // namespace qvac_grid
