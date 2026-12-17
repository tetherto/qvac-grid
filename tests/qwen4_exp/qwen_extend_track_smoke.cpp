// Prefix-cache tracking during extend (mamba-state and PLE track snapshots):
// a tracked row's GDN conv/SSM state and PLE short-conv state and n-gram
// history land in its track slot as they stood after the row's aligned
// length. Each check compares the track slot with a second layer that
// prefilled only that many tokens. Under --enable-deterministic-inference
// (batch-invariant linears, Triton GDN chunk states) they must be equal, the
// SSM of an unaligned row to the reference rounded to bf16 (the Triton chunk
// states are kept in bf16); in the default mode the GDN SSM comes from
// FlashInfer's checkpoint kernel (the reference prefill runs FlashInfer's CP
// kernel), so it is compared within reduction-order tolerance.
#include <ATen/ATen.h>
#include <torch/torch.h>

#include <cstdint>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "qvac_grid/layers/attention/gated_delta_net.h"
#include "qvac_grid/mem_cache/mamba_state_pool.h"
#include "qvac_grid/models/qwen4_exp/qwen_extend_track.h"
#include "qvac_grid/models/qwen4_exp/qwen_gated_delta.h"
#include "qvac_grid/models/qwen4_exp/qwen_model_config.h"
#include "qvac_grid/models/qwen4_exp/qwen_package_kernels.h"
#include "qvac_grid/models/qwen4_exp/qwen_ple.h"
#include "qvac_grid/model_executor/runtime_options.h"
#include "qvac_grid/model_loader/torch_checkpoint.h"

namespace {

constexpr std::int64_t kSlots = 8;  // state slots 0..7

double max_difference(const at::Tensor &left, const at::Tensor &right) {
  return (left.to(at::kFloat) - right.to(at::kFloat)).abs().max().item<double>();
}

at::Tensor slot_indices(std::vector<std::int32_t> slots, const at::Device &device) {
  return at::tensor(slots, at::TensorOptions().dtype(at::kInt)).to(device);
}

struct Result {
  double conv = 0.0;
  double ssm = 0.0;
  // Unaligned rows against the reference rounded to bf16, the dtype the
  // Triton chunk states h are kept in.
  double ssm_bf16 = 0.0;
  bool aligned_final_exact = true;
};

// rows: (length, track length or -1); the reference layer prefills each
// tracked row's aligned prefix alone.
Result check_gdn(qvac_grid::TorchCheckpoint &checkpoint, const qvac_grid::GatedDeltaConfig& config, const std::string &common_ops,
                 const at::Device &device, const std::vector<std::pair<std::int64_t, std::int64_t>> &rows) {
  auto make = [&]() {
    return std::make_unique<qvac_grid::QwenGatedDeltaDecode>(
        checkpoint, config, "model.language_model.layers.0.linear_attn.", common_ops, device, 0, 2, kSlots);
  };
  auto tracked = make();
  auto reference = make();
  std::vector<std::int64_t> lengths, track_lengths, track_slots, working;
  std::vector<std::int32_t> starts, lens32;
  std::int64_t total = 0;
  for (std::size_t row = 0; row < rows.size(); ++row) {
    starts.push_back(static_cast<std::int32_t>(total));
    lengths.push_back(rows[row].first);
    lens32.push_back(static_cast<std::int32_t>(rows[row].first));
    track_lengths.push_back(rows[row].second);
    working.push_back(static_cast<std::int64_t>(1 + row));
    track_slots.push_back(rows[row].second >= 0 ? static_cast<std::int64_t>(4 + row) : -1);
    total += rows[row].first;
  }
  const at::Tensor hidden =
      (at::randn({total, 2560}, at::TensorOptions().device(device)) * 0.2).to(at::kBFloat16);
  const qvac_grid::GatedDeltaExtendTrack track = qvac_grid::make_gated_delta_extend_track(
      lengths, std::vector<std::int64_t>(rows.size(), 0), track_lengths, track_slots, working,
      /*conv_state_len=*/3, /*chunk=*/64, tracked->chunk_state_layout(), device);
  std::vector<std::int32_t> working32(working.begin(), working.end());
  if (rows.size() == 1) {
    (void)tracked->forward_prefill(hidden, slot_indices(working32, device), working[0], &track);
  } else {
    (void)tracked->forward_prefill_packed(hidden, slot_indices(working32, device), starts, lens32,
                                          working, &track);
  }
  Result result;
  for (std::size_t row = 0; row < rows.size(); ++row) {
    if (track_slots[row] < 0) continue;
    const std::int64_t aligned = track_lengths[row] / 64 * 64;
    const auto reference_slot = static_cast<std::int32_t>(1 + row);
    (void)reference->forward_prefill(hidden.narrow(0, starts[row], aligned),
                                     slot_indices({reference_slot}, device), reference_slot);
    result.conv = std::max(result.conv,
                           max_difference(tracked->convolution_state().select(0, track_slots[row]),
                                          reference->convolution_state().select(0, reference_slot)));
    const at::Tensor got = tracked->recurrent_state().select(0, track_slots[row]);
    const at::Tensor want = reference->recurrent_state().select(0, reference_slot);
    result.ssm = std::max(result.ssm, max_difference(got, want));
    if (aligned != lengths[row])
      result.ssm_bf16 =
          std::max(result.ssm_bf16, max_difference(got, want.to(at::kBFloat16).to(at::kFloat)));
    if (aligned == lengths[row])
      result.aligned_final_exact =
          result.aligned_final_exact &&
          at::equal(tracked->recurrent_state().select(0, track_slots[row]),
                    tracked->recurrent_state().select(0, working[row]));
  }
  return result;
}

struct PleResult {
  double conv = 0.0;
  bool history_equal = true;
};

PleResult check_ple(qvac_grid::TorchCheckpoint &checkpoint, const at::Device &device,
                    const std::vector<std::pair<std::int64_t, std::int64_t>> &rows) {
  auto tracked_pool = std::make_shared<qvac_grid::MambaStatePool>(kSlots - 1, device);
  auto reference_pool = std::make_shared<qvac_grid::MambaStatePool>(kSlots - 1, device);
  qvac_grid::QwenPleDecode tracked(checkpoint, qvac_grid::QwenModelConfig::from_model_directory(checkpoint.model_directory()), device, kSlots, 1, 248044, tracked_pool, true);
  qvac_grid::QwenPleDecode reference(checkpoint, qvac_grid::QwenModelConfig::from_model_directory(checkpoint.model_directory()), device, kSlots, 1, 248044, reference_pool, true);
  qvac_grid::QwenExtendTrack track;
  std::vector<std::int32_t> starts, lens32;
  std::vector<std::int64_t> working;
  std::int64_t total = 0;
  for (std::size_t row = 0; row < rows.size(); ++row) {
    starts.push_back(static_cast<std::int32_t>(total));
    lens32.push_back(static_cast<std::int32_t>(rows[row].first));
    working.push_back(static_cast<std::int64_t>(1 + row));
    track.slots.push_back(rows[row].second >= 0 ? static_cast<std::int64_t>(4 + row) : -1);
    track.track_lengths.push_back(rows[row].second);
    total += rows[row].first;
  }
  const at::Tensor branches =
      (at::randn({total, 4 * 2560}, at::TensorOptions().device(device)) * 0.2).to(at::kBFloat16);
  const at::Tensor tokens =
      at::randint(1000, 150000, {total}, at::TensorOptions().device(device).dtype(at::kLong));
  std::vector<std::int32_t> working32(working.begin(), working.end());
  if (rows.size() == 1)
    (void)tracked.forward_prefill(branches, tokens, slot_indices(working32, device), &track);
  else
    (void)tracked.forward_prefill_packed(branches, tokens, slot_indices(working32, device), starts,
                                         lens32, working, &track);
  PleResult result;
  for (std::size_t row = 0; row < rows.size(); ++row) {
    if (track.slots[row] < 0) continue;
    const std::int64_t aligned = track.aligned_offset(row, rows[row].first);
    const auto reference_slot = static_cast<std::int32_t>(1 + row);
    (void)reference.forward_prefill(branches.narrow(0, starts[row], aligned),
                                    tokens.narrow(0, starts[row], aligned),
                                    slot_indices({reference_slot}, device));
    result.conv = std::max(result.conv,
                           max_difference(tracked_pool->ple_convolution_state(0).select(0, track.slots[row]),
                                          reference_pool->ple_convolution_state(0).select(0, reference_slot)));
    result.history_equal =
        result.history_equal &&
        tracked_pool->ple_histories(0)[static_cast<std::size_t>(track.slots[row])] ==
            reference_pool->ple_histories(0)[static_cast<std::size_t>(reference_slot)];
  }
  return result;
}

}  // namespace

int main(int argc, char **argv) {
  try {
    if (argc != 4) {
      std::cerr << "usage: " << argv[0] << " MODEL COMMON_OPS QWEN_KERNEL_MANIFEST\n";
      return 2;
    }
    if (!torch::cuda::is_available()) throw std::runtime_error("CUDA is unavailable through LibTorch");
    at::manual_seed(20261007);
    const at::Device device(at::kCUDA, 0);
    qvac_grid::TorchCheckpoint checkpoint(argv[1]);
    (void)qvac_grid::qwen_package_kernels(device.index(), argv[3]);
    // One row tracked at an unaligned length (checkpoint at 192), and a
    // packed batch: aligned (final state), unaligned, untracked.
    const std::vector<std::pair<std::int64_t, std::int64_t>> single{{200, 200}};
    const std::vector<std::pair<std::int64_t, std::int64_t>> packed{{128, 128}, {150, 150}, {70, -1}};
    bool ok = true;
    for (const bool deterministic : {true, false}) {
      qvac_grid::set_deterministic_inference(deterministic);
      const char *mode = deterministic ? "deterministic" : "default";
      for (const auto *rows : {&single, &packed}) {
        const Result gdn = check_gdn(checkpoint, qvac_grid::QwenModelConfig::from_model_directory(argv[1]).gated_delta_config(), argv[2], device, *rows);
        const PleResult ple = check_ple(checkpoint, device, *rows);
        const char *shape = rows == &single ? "single" : "packed";
        std::cout << mode << '_' << shape << "_gdn_conv_max_abs=" << gdn.conv << '\n'
                  << mode << '_' << shape << "_gdn_ssm_max_abs=" << gdn.ssm << '\n'
                  << mode << '_' << shape << "_gdn_ssm_vs_bf16_max_abs=" << gdn.ssm_bf16 << '\n'
                  << mode << '_' << shape << "_gdn_aligned_final_exact="
                  << (gdn.aligned_final_exact ? "true" : "false") << '\n'
                  << mode << '_' << shape << "_ple_conv_max_abs=" << ple.conv << '\n'
                  << mode << '_' << shape << "_ple_history_equal="
                  << (ple.history_equal ? "true" : "false") << '\n';
        // Deterministic: unaligned rows are the reference rounded to bf16
        // (the Triton chunk states' dtype), the rest exact. Default: the
        // FlashInfer checkpoint vs a CP-kernel reference.
        const bool ssm_ok = deterministic ? gdn.ssm_bf16 == 0.0 : gdn.ssm <= 5.0e-3;
        const double conv_tolerance = deterministic ? 0.0 : 1.0e-2;
        ok = ok && gdn.conv <= conv_tolerance && ssm_ok && gdn.aligned_final_exact &&
             ple.conv <= conv_tolerance && ple.history_equal;
      }
    }
    qvac_grid::set_deterministic_inference(false);
    std::cout << "component=qwen_extend_track\nstatus=" << (ok ? "pass" : "fail") << '\n';
    return ok ? 0 : 3;
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 4;
  }
}
