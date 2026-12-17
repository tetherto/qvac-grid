// The lossless GDN tuple verify against the snapshot
// verify it replaces, on the Qwen4Exp TP2 head geometry: the verify outputs,
// the state replayed from the tuples after every draft step, and the states
// both commits (the Qwen4Exp one and the shared commit_verify_states, with
// checkpoint slots) leave in every slot must be bitwise equal.
#include "qvac_grid/layers/attention/gdn_attention_metadata.h"
#include "qvac_grid/layers/attention/gdn_kernel_dispatcher.h"
#include "qvac_grid/layers/attention/gdn_verify_tuples.h"
#include "qvac_grid/mem_cache/mamba_state_pool.h"
#include "qvac_grid/models/qwen4_exp/qwen_package_kernels.h"
#include "qvac_grid/models/qwen4_exp/qwen_speculative_commit.h"

#include <ATen/ATen.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/cuda.h>

#include <cstdint>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

using namespace qvac_grid;
namespace {

constexpr std::int64_t kLayers = 2, kSlots = 9, kRows = 6, kSteps = 4;
constexpr std::int64_t kKeyHeads = 8, kValueHeads = 24, kKey = 128, kValue = 128;
constexpr std::int64_t kConvWidth = 16, kConvWindow = 3;

void exact(const at::Tensor& actual, const at::Tensor& expected, const std::string& what) {
  if (actual.sizes() != expected.sizes() || !at::equal(actual, expected)) {
    std::string detail;
    if (actual.sizes() == expected.sizes())
      detail = " (" + std::to_string((actual != expected).sum().item<std::int64_t>()) +
               " elements differ)";
    throw std::runtime_error(what + " is not bitwise equal to the snapshot path" + detail);
  }
}

void expect_throw(const auto& call, const std::string& what) {
  bool thrown = false;
  try { call(); } catch (const std::exception&) { thrown = true; }
  if (!thrown) throw std::runtime_error(what + " was accepted");
}

std::unique_ptr<MambaStatePool> make_pool(const at::Device& device, bool tuples) {
  auto pool = std::make_unique<MambaStatePool>(kSlots - 1, device);
  pool->reserve_gdn_layers(kLayers, kConvWidth, kConvWindow, kValueHeads, kValue, kKey,
                           at::kBFloat16, at::kFloat);
  for (std::int64_t layer = 0; layer < kLayers; ++layer)
    (void)pool->register_gdn_layer(kConvWidth, kConvWindow, kValueHeads, kValue, kKey,
                                   at::kBFloat16, at::kFloat);
  pool->reserve_speculative(kRows, kSteps, 1, /*intermediate_temporal=*/!tuples);
  if (tuples) pool->reserve_verify_tuples();
  return pool;
}

at::Tensor device_ints(const std::vector<std::int64_t>& values, at::ScalarType type,
                       const at::Device& device) {
  return at::tensor(values, at::TensorOptions().dtype(at::kLong)).to(type).to(device);
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) {
    std::cerr << "usage: " << argv[0] << " QWEN_PACKAGE_MANIFEST\n";
    return 2;
  }
  if (!torch::cuda::is_available()) {
    std::cout << "QVAC_GRID_TEST_SKIPPED: CUDA is unavailable\n";
    return 0;
  }
  try {
    const at::Device device(at::kCUDA, 0);
    c10::cuda::CUDAGuard guard(device);
    const auto& kernels = qwen_package_kernels(device.index(), argv[1]);
    const GDNKernelDispatcher dispatcher(kernels, {"triton", "triton", "triton"},
        GDNKernelConfig{device, kKeyHeads, kValueHeads, kKey, kValue});
    at::manual_seed(7);
    const auto f32 = at::TensorOptions().device(device).dtype(at::kFloat);
    const auto bf16 = f32.dtype(at::kBFloat16);

    auto snapshots = make_pool(device, false);
    auto tuples = make_pool(device, true);
    const auto initial = at::randn(snapshots->packed_gdn_temporal().sizes(), f32) * 0.05;
    const auto initial_conv = at::randn(snapshots->packed_gdn_convolution().sizes(), bf16);
    const auto reset = [&] {
      for (auto* pool : {snapshots.get(), tuples.get()}) {
        pool->packed_gdn_temporal().copy_(initial);
        pool->packed_gdn_convolution().copy_(initial_conv);
      }
    };
    reset();
    if (tuples->packed_gdn_intermediate_temporal().defined() ||
        tuples->packed_gdn_verify_tuples().u.sizes() !=
            at::IntArrayRef({kLayers, kRows, kSteps, kValueHeads, kValue}) ||
        tuples->packed_gdn_verify_tuples().k.sizes() !=
            at::IntArrayRef({kLayers, kRows, kSteps, kValueHeads, kKey}) ||
        tuples->packed_gdn_verify_tuples().g.sizes() !=
            at::IntArrayRef({kLayers, kRows, kSteps, kValueHeads}))
      throw std::runtime_error("the tuple pool must hold (u, k, g) rows instead of snapshots");

    // Four requests and one graph-padding row (slot -1, an empty query range).
    const std::vector<std::int64_t> slot_values{3, 1, 5, 2, -1};
    const std::int64_t sequences = 5, real = 4, tokens = sequences * kSteps;
    const auto cache_indices = device_ints(slot_values, at::kInt, device);
    const auto rows = at::arange(sequences, cache_indices.options());
    const auto batch = GatedDeltaBatch::target_verify_step(cache_indices, kSteps, rows, real);
    const auto q = at::randn({1, tokens, kKeyHeads, kKey}, bf16);
    const auto k = at::randn({1, tokens, kKeyHeads, kKey}, bf16);
    const auto v = at::randn({1, tokens, kValueHeads, kValue}, bf16);
    const auto a = at::randn({tokens, kValueHeads}, bf16);
    const auto b = at::randn({tokens, kValueHeads}, bf16);
    const auto a_log = at::randn({kValueHeads}, f32) * 0.5;
    const auto dt_bias = at::randn({kValueHeads}, f32);
    for (std::int64_t layer = 0; layer < kLayers; ++layer) {
      const auto snapshot_out = dispatcher.target_verify(q, k, v, a, b, a_log, dt_bias,
          snapshots->gdn_temporal_state(layer), snapshots->gdn_intermediate_temporal(layer),
          batch, /*pdl=*/false);
      const auto tuple_out = dispatcher.target_verify(q, k, v, a, b, a_log, dt_bias,
          tuples->gdn_temporal_state(layer), at::Tensor(), batch, /*pdl=*/false,
          tuples->gdn_verify_tuples(layer));
      exact(tuple_out, snapshot_out, "layer " + std::to_string(layer) + " verify output");
      expect_throw([&] {
        (void)dispatcher.target_verify(q, k, v, a, b, a_log, dt_bias,
            tuples->gdn_temporal_state(layer), snapshots->gdn_intermediate_temporal(layer),
            batch, false, tuples->gdn_verify_tuples(layer));
      }, "a verify writing both snapshots and tuples");
    }
    exact(tuples->packed_gdn_temporal(), initial, "the verify-time state (no state update)");

    // Every draft step replayed into spare slots against its snapshot.
    const auto sources = cache_indices.slice(0, 0, real);
    const auto destinations = device_ints({4, 6, 7, 8}, at::kLong, device);
    const auto tuple_rows = at::arange(real, f32.dtype(at::kLong));
    for (std::int64_t step = 0; step < kSteps; ++step) {
      replay_gdn_verify_tuples(kernels, tuples->packed_gdn_temporal(),
          tuples->packed_gdn_verify_tuples(), sources, tuple_rows,
          at::full({real}, step, cache_indices.options()), destinations);
      for (std::int64_t row = 0; row < real; ++row)
        exact(tuples->packed_gdn_temporal().select(1, destinations[row].item<std::int64_t>()),
              snapshots->packed_gdn_intermediate_temporal().select(1, row).select(1, step),
              "row " + std::to_string(row) + " step " + std::to_string(step) + " replay");
    }

    // Commits with checkpoint slots: a step of -1 commits nothing, a
    // checkpoint slot of -1 tracks nothing.
    const auto steps = device_ints({0, 3, -1, 2}, at::kInt, device);
    const auto track_slots = device_ints({6, -1, 7, 8}, at::kInt, device);
    const auto track_steps = device_ints({1, 2, 0, -1}, at::kInt, device);
    reset();
    for (auto* pool : {snapshots.get(), tuples.get()})
      commit_speculative_states(*pool, sources, steps, track_slots, track_steps);
    exact(tuples->packed_gdn_temporal(), snapshots->packed_gdn_temporal(),
          "the Qwen4Exp commit's states");
    exact(tuples->packed_gdn_convolution(), snapshots->packed_gdn_convolution(),
          "the Qwen4Exp commit's convolution windows");
    exact(tuples->packed_gdn_temporal().select(1, 5), initial.select(1, 5),
          "an uncommitted slot");

    reset();
    const VerifyCommitSteps commit{steps.to(at::kLong), track_steps.to(at::kLong)};
    for (auto* pool : {snapshots.get(), tuples.get()})
      commit_verify_states(kernels, *pool, sources, commit, track_slots.to(at::kLong));
    exact(tuples->packed_gdn_temporal(), snapshots->packed_gdn_temporal(),
          "commit_verify_states' states");
    exact(tuples->packed_gdn_convolution(), snapshots->packed_gdn_convolution(),
          "commit_verify_states' convolution windows");
    torch::cuda::synchronize(device.index());
  } catch (const std::exception& error) {
    std::cerr << "error: " << error.what() << '\n';
    return 1;
  }
  std::cout << "component=gdn_tuple_verify_replay\nstatus=pass\n";
  return 0;
}
