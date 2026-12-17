// CPU checks of the nv_cutedsl KDA verify contract and call construction
// (fused_kda_decode_mtp_dspark). Only the fp32 recurrent state is supported:
// GLM-5-Next rejects --mamba-ssm-dtype other than float32. No CUDA needed.
#include "qvac_grid/layers/attention/kda_cutedsl_verify.h"
#include <iostream>
#include <stdexcept>
#include <string>

using namespace qvac_grid;
namespace {
void check(bool ok, const std::string& what) {
  if (!ok) throw std::runtime_error("FAILED: " + what);
}
struct Case {
  std::int64_t H = 2, K = 128, V = 128, W = 4, N = 3, D = 4, slots = 9, rows = 4;
  at::Tensor fused, qkv, a, b, weight, conv, state, scratch, windows, a_log, dt, inter, cache, cu;
  explicit Case(std::int64_t requests = 3) : N(requests) {
    const auto bf16 = at::TensorOptions().dtype(at::kBFloat16), f32 = at::TensorOptions().dtype(at::kFloat);
    const auto channels = H * (2 * K + V), T = N * D;
    // GLM's fused projection: qkv, beta and gate are strided column views.
    fused = at::zeros({T, channels + H + H * K}, bf16);
    qkv = fused.narrow(1, 0, channels);
    b = fused.narrow(1, channels, H);
    a = fused.narrow(1, channels + H, H * K);
    weight = at::zeros({channels, W}, f32);
    conv = at::zeros({slots, W - 1, channels}, bf16);
    state = at::zeros({slots, H, V, K}, f32);
    scratch = at::zeros({rows, D, H, V, K}, f32);
    windows = at::zeros({rows, D, W - 1, channels}, bf16);
    a_log = at::zeros({1, 1, H, 1}, f32);
    dt = at::zeros({H * K}, f32);
    inter = at::arange(N, at::TensorOptions().dtype(at::kInt));
    cache = at::arange(1, N + 1, at::TensorOptions().dtype(at::kInt));
    cu = at::arange(0, N * D + 1, D, at::TensorOptions().dtype(at::kInt));
  }
  KDACuteDslVerifyInputs inputs() const {
    return {qkv, a, b, weight, conv, state, scratch, windows, D, false, false, -5.0};
  }
};
}  // namespace

int main() {
  try {
    Case c;
    auto in = c.inputs();
    check(kda_nv_cutedsl_verify_supported(10, in), "GLM chain verify on SM10x satisfies the contract");
    check(!kda_nv_cutedsl_verify_supported(9, in), "only compute capability 10.x");
    check(!kda_nv_cutedsl_verify_supported(12, in), "SM12x is outside the contract");
    auto x = in; x.has_parent = true;
    check(!kda_nv_cutedsl_verify_supported(10, x), "tree verify takes Triton");
    x = in; x.draft_tokens = 1;
    check(!kda_nv_cutedsl_verify_supported(10, x), "draft width >= 2");
    x = in; x.draft_tokens = 9;
    check(!kda_nv_cutedsl_verify_supported(10, x), "draft width <= 8");
    x = in; x.lower_bound.reset();
    check(!kda_nv_cutedsl_verify_supported(10, x), "safe-gate lower bound required");
    x = in; x.has_bias = true;
    check(!kda_nv_cutedsl_verify_supported(10, x), "convolution bias unsupported");
    x = in; x.conv_weight = c.weight.to(at::kBFloat16);
    check(!kda_nv_cutedsl_verify_supported(10, x), "FP32 convolution weights required");
    x = in; x.a = c.a.to(at::kFloat);
    check(!kda_nv_cutedsl_verify_supported(10, x), "BF16 gate required");
    x = in; x.ssm_states = at::zeros({c.slots, c.H, 64, 64}, at::TensorOptions().dtype(at::kFloat));
    check(!kda_nv_cutedsl_verify_supported(10, x), "128-wide heads required");
    x = in; x.ssm_states = c.state.transpose(-1, -2);
    check(!kda_nv_cutedsl_verify_supported(10, x), "K-contiguous recurrent state required");
    x = in; x.intermediate_ssm = c.scratch.narrow(1, 0, 3);
    check(!kda_nv_cutedsl_verify_supported(10, x), "scratch holds every draft step");
    x = in; x.intermediate_ssm = at::Tensor();
    check(!kda_nv_cutedsl_verify_supported(10, x), "scratch required without a ReplaySSM ring");
    x = in; x.conv_weight = at::zeros({c.H * 384, 3}, at::TensorOptions().dtype(at::kFloat));
    check(!kda_nv_cutedsl_verify_supported(10, x), "kernel width 4 only");

    auto call = make_kda_nv_cutedsl_verify_call(in, c.a_log, c.dt, c.inter, c.cache, c.cu);
    check(call.arguments.size() == 29, "29 kernel arguments");
    const auto T = c.N * c.D;
    check(call.output.sizes() == at::IntArrayRef({1, T, c.H, 128}) &&
          call.output.scalar_type() == at::kBFloat16 && call.output.is_contiguous(),
          "output is empty_like(x_v): contiguous [1, T, H, V]");
    check(call.arguments[1].sizes() == at::IntArrayRef({1, T, c.H, 128}) &&
          call.arguments[1].stride(1) == c.fused.size(1), "x_q stays a strided view of the projection");
    check(call.arguments[3].data_ptr() ==
          static_cast<void*>(static_cast<at::BFloat16*>(c.fused.data_ptr()) + 2 * c.H * 128),
          "x_v views the value columns");
    check(call.arguments[7].sizes() == at::IntArrayRef({c.slots, c.H * 128, 3}), "cs_q transposed [slots, q_dim, W-1]");
    check(call.arguments[13].sizes() == at::IntArrayRef({1, T, c.H}), "beta [1, T, H]");
    check(call.arguments[10].sizes() == at::IntArrayRef({c.H}), "A_log flattened");
    check(call.arguments[17].sizes() == at::IntArrayRef({c.rows, c.D, c.H * 128, 3}), "intermediate conv q");
    check(call.arguments[22].data_ptr() == call.arguments[17].data_ptr() &&
          call.arguments[25].dim() == 3 && call.arguments[26].data_ptr() == call.arguments[3].data_ptr() &&
          call.arguments[27].data_ptr() == call.arguments[12].data_ptr() &&
          call.arguments[28].data_ptr() == call.arguments[20].data_ptr(),
          "ring, output-norm and ring-index operands use upstream's placeholders");
    check(call.arguments[20].scalar_type() == at::kInt && call.arguments[21].scalar_type() == at::kInt,
          "slot and query indices are int32");
    for (const auto* needle : {"\"recipe\":\"sglang_kda_mtp_verify\"", "\"H\":2", "\"N\":3",
                               "\"num_spec\":3", "\"lower_bound\":-5.0", "\"scale\":0.088388347648318",
                               "kernels/ops/attention/kda_decode_mtp.py"})
      check(call.entry.find(needle) != std::string::npos, std::string("entry carries ") + needle);
    check(call.entry.find("onorm_eps") == std::string::npos, "no output norm unless asked");
    auto normed = in;
    normed.output_norm_gate = at::zeros({T, c.H * 128}, at::TensorOptions().dtype(at::kBFloat16));
    normed.output_norm_weight = at::ones({128}, at::TensorOptions().dtype(at::kFloat));
    normed.output_norm_eps = 1e-5;
    auto fused_norm = make_kda_nv_cutedsl_verify_call(normed, c.a_log, c.dt, c.inter, c.cache, c.cu);
    check(fused_norm.arguments.size() == 29 &&
          fused_norm.arguments[26].data_ptr() == normed.output_norm_gate.data_ptr() &&
          fused_norm.arguments[26].sizes() == at::IntArrayRef({1, T, c.H, 128}) &&
          fused_norm.arguments[27].data_ptr() == normed.output_norm_weight.data_ptr() &&
          fused_norm.entry.find("\"onorm_eps\":") != std::string::npos, "the output norm rides its own operands");
    auto replay = in;
    replay.intermediate_ssm = at::Tensor();
    const auto f32 = at::TensorOptions().dtype(at::kFloat), bf16 = at::TensorOptions().dtype(at::kBFloat16);
    replay.ring = {at::zeros({c.rows, c.H, 16, 128}, bf16), at::zeros({c.rows, c.H, 16, 128}, bf16),
                   at::zeros({c.rows, c.H, 16, 128}, f32), at::zeros({c.rows, c.H, 16}, f32)};
    check(kda_nv_cutedsl_verify_supported(10, replay), "a ReplaySSM ring replaces the scratch");
    auto ringed = make_kda_nv_cutedsl_verify_call(replay, c.a_log, c.dt, c.inter, c.cache, c.cu);
    check(ringed.arguments.size() == 29 &&
          ringed.arguments[15].sizes() == at::IntArrayRef({c.slots, 1, c.H, 128, 128}) &&
          ringed.arguments[22].data_ptr() == replay.ring.raw_v.data_ptr() &&
          ringed.arguments[23].data_ptr() == replay.ring.raw_k.data_ptr() &&
          ringed.arguments[24].data_ptr() == replay.ring.gate.data_ptr() &&
          ringed.arguments[25].data_ptr() == replay.ring.beta.data_ptr() &&
          ringed.arguments[28].data_ptr() == c.inter.data_ptr() &&
          ringed.entry.find("\"cache_ring\":true") != std::string::npos, "the ring has its own rows");
    replay.ring = {replay.ring.raw_v.narrow(2, 0, 3), replay.ring.raw_k.narrow(2, 0, 3),
                   replay.ring.gate.narrow(2, 0, 3), replay.ring.beta.narrow(2, 0, 3)};
    check(!kda_nv_cutedsl_verify_supported(10, replay), "the ring holds every draft step");
    // Graph buckets and batch sizes compile separately.
    Case two(2);
    auto other = make_kda_nv_cutedsl_verify_call(two.inputs(), two.a_log, two.dt, two.inter,
                                                 two.cache, two.cu);
    check(other.entry != call.entry, "batch size is part of the compiled identity");
    bool rejected = false;
    try {
      (void)make_kda_nv_cutedsl_verify_call(in, c.a_log, c.dt, c.inter, c.cache,
          at::arange(0, 6, 1, at::TensorOptions().dtype(at::kInt)));
    } catch (const std::invalid_argument&) { rejected = true; }
    check(rejected, "non-uniform token counts are rejected");
    std::cout << "KDA nv_cutedsl verify contract and call construction passed\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
