#include "qvac_grid/kernels/aot_kernel_package.h"
#include "qvac_grid/models/deepseek_v4/deepseek_aot_ops.h"
#include "qvac_grid/model_loader/kernel_manifest.h"
#include "qvac_grid/model_executor/multi_device_cuda_graph.h"

#include <ATen/ATen.h>
#include <c10/cuda/CUDAGuard.h>

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {
void require(bool condition, const char* message) {
  if (!condition) throw std::runtime_error(message);
}

// Independent host interpretation of c_plan.cuh's DecodePlan ABI.
// Exercise discontiguous physical pages, not just identity request mappings.
at::Tensor expected_plan(const at::Tensor& requests, const at::Tensor& lengths,
                         const at::Tensor& mapping, const at::Tensor& full,
                         std::int64_t ratio, std::int64_t ring, bool req_ring) {
  auto expected = at::empty({requests.numel(), 4}, at::kInt);
  const auto* ids = requests.const_data_ptr<std::int64_t>();
  const auto* seq = lengths.const_data_ptr<std::int64_t>();
  const auto* r2t = mapping.const_data_ptr<std::int32_t>();
  const auto* f2s = full.const_data_ptr<std::int64_t>();
  auto* data = expected.data_ptr<std::int32_t>();
  for (std::int64_t row = 0; row < requests.numel(); ++row) {
    const auto location = [&](std::int64_t position) {
      if (ratio == 128 || req_ring) return ids[row] * ring + position % ring;
      const auto swa = f2s[r2t[ids[row] * mapping.size(1) + position]];
      return swa / 256 * ring + swa % ring;
    };
    data[row * 4] = seq[row];
    data[row * 4 + 1] = location(seq[row] - 1);
    data[row * 4 + 2] = location(std::max(seq[row] - 1 - ratio, std::int64_t{0})) / ratio;
    data[row * 4 + 3] = location(seq[row] - 1) / ratio;
  }
  return expected;
}
}  // namespace

int main(int argc, char** argv) {
  try {
    require(argc == 4, "usage: deepseek_compress_decode_metadata_smoke MANIFEST ARTIFACT_DIR DEVICE");
    const int device = std::stoi(argv[3]);
    c10::cuda::CUDAGuard guard(device);
    qvac_grid::AotKernelPackage package(
        qvac_grid::KernelManifest::from_file(argv[1]), argv[2]);
    package.preflight("DeepseekV4ForCausalLM", "sm90", 4);
    qvac_grid::DeepseekAotOps ops(package, device);
    const auto gpu = at::TensorOptions().device(at::kCUDA, device);
    const auto longs = at::TensorOptions().dtype(at::kLong);
    // Four request slots, two pages each. Reverse full-to-SWA page order.
    const auto mapping_cpu = at::arange(2048, at::kInt).view({4, 512});
    const auto slots = at::arange(2048, longs);
    const auto full_cpu = (7 - at::floor_divide(slots, 256)) * 256 + slots.remainder(256);
    const auto mapping = mapping_cpu.to(gpu.device());
    const auto full = full_cpu.to(gpu.device());
    auto requests = at::tensor({0, 1, 2, 3}, longs).to(gpu.device());
    auto lengths = at::tensor({3, 4, 127, 128}, longs).to(gpu.device());
    at::manual_seed(29);

    for (const auto ratio : {4, 128}) {
      for (const bool req_ring : {false, true}) {
        const std::int64_t ring = ratio == 4 ? 16 : 256;
        if (ratio == 128 && req_ring) {
          // plan_compress_decode accepts use_req_ring only for C4.
          bool rejected = false;
          try {
            (void)ops.prepare_compress_decode_paged(
                requests, mapping, lengths, ratio, 256, ring, full, req_ring);
          } catch (const std::invalid_argument&) { rejected = true; }
          require(rejected, "upstream-unsupported C128 request-ring flag was accepted");
          continue;
        }
        // C4 metadata is shared across the attention and indexer head widths.
        const std::vector<std::int64_t> heads = ratio == 4
            ? std::vector<std::int64_t>{512, 128} : std::vector<std::int64_t>{512};
        std::vector<at::Tensor> inputs, apes, states, initial, outputs;
        for (const auto head : heads) {
          const auto element = 2 * head * (ratio == 4 ? 2 : 1);
          inputs.push_back(at::randn({4, element}, gpu.dtype(at::kFloat)));
          apes.push_back(at::zeros({ratio == 4 ? 8 : 128, head}, gpu.dtype(at::kFloat)));
          initial.push_back(at::randn({8 * ring / ratio, ratio, element}, gpu.dtype(at::kFloat)));
          states.push_back(initial.back().clone());
          outputs.emplace_back();
        }
        qvac_grid::DeepseekCompressDecodeMetadata metadata;
        const auto forward = [&]() {
          metadata = ops.prepare_compress_decode_paged(
              requests, mapping, lengths, ratio, 256, ring, full, req_ring);
          for (std::size_t i = 0; i < heads.size(); ++i) {
            auto result = ops.compress_decode_paged(
                inputs[i], apes[i], states[i], metadata, heads[i], ratio);
            require(result.plan.data_ptr() == metadata.plan.data_ptr(),
                    "decode execution replaced shared metadata");
            outputs[i] = result.compressed;
          }
          return metadata.plan;
        };
        forward();  // Load the planner/kernels before capture.
        qvac_grid::MultiDeviceCudaGraph graph({device}, at::cuda::graph_pool_handle());
        graph.capture(forward);
        const auto* plan_address = metadata.plan.data_ptr();
        for (int wave = 0; wave < 5; ++wave) {
          const auto ids_cpu = at::tensor(wave % 2 ? std::vector<std::int64_t>{3, 1, 0, 2}
                                                  : std::vector<std::int64_t>{0, 1, 2, 3}, longs);
          // All four C4 phases; C128 completion, page crossing, and slot rebind.
          const auto seq_cpu = at::tensor(
              std::vector<std::int64_t>{3 + wave, 127 + wave, 255 + wave, 383 + wave}, longs);
          requests.copy_(ids_cpu);
          lengths.copy_(seq_cpu);
          for (std::size_t i = 0; i < heads.size(); ++i) states[i].copy_(initial[i]);
          graph.replay();
          graph.synchronize();
          const auto expected = expected_plan(ids_cpu, seq_cpu, mapping_cpu, full_cpu,
                                              ratio, ring, req_ring);
          require(metadata.plan.data_ptr() == plan_address &&
                      at::equal(metadata.plan.view(at::kInt).cpu(), expected),
                  "captured decode planner retained stale phase, slot, or page data");
          for (std::size_t i = 0; i < heads.size(); ++i) {
            auto expected_state = initial[i].cpu();
            auto flat_state = expected_state.flatten(0, 1);
            const auto input_cpu = inputs[i].cpu();
            const auto* plan = expected.const_data_ptr<std::int32_t>();
            for (int row = 0; row < 4; ++row)
              flat_state.select(0, plan[row * 4 + 1]).copy_(input_cpu.select(0, row));
            require(at::equal(states[i].cpu(), expected_state),
                    "shared decode plan wrote the wrong layer state slot");
            auto eager_state = initial[i].clone();
            auto eager = ops.compress_decode_paged(inputs[i], apes[i], eager_state,
                requests, mapping, lengths, heads[i], ratio, 256, ring, full, req_ring);
            const auto completed = seq_cpu.remainder(ratio).eq(0).nonzero().flatten().to(gpu.device());
            require(at::equal(outputs[i].index_select(0, completed),
                              eager.compressed.index_select(0, completed)),
                    "reused decode plan differs from per-call execution");
          }
        }
        // A wrong-ratio or wrong-batch plan must fail before a kernel launch.
        bool rejected = false;
        try {
          auto wrong = metadata;
          wrong.compress_ratio = ratio == 4 ? 128 : 4;
          (void)ops.compress_decode_paged(inputs[0], apes[0], states[0], wrong, heads[0], ratio);
        } catch (const std::invalid_argument&) { rejected = true; }
        require(rejected, "incompatible compression ratio was accepted");
        rejected = false;
        try {
          auto wrong = metadata;
          wrong.plan = wrong.plan.narrow(0, 0, 3);
          (void)ops.compress_decode_paged(inputs[0], apes[0], states[0], wrong, heads[0], ratio);
        } catch (const std::invalid_argument&) { rejected = true; }
        require(rejected, "incompatible decode batch was accepted");
      }
    }
    std::cout << "decode_metadata_phase_page_slot_replay=pass\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
