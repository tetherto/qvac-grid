#include "qvac_grid/model_executor/model_runner.h"
#include "qvac_grid/distributed/nccl_group.h"
#include "qvac_grid/model_executor/memory_defaults.h"

#include <ATen/Functions.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <cuda_runtime_api.h>

#include <iostream>
#include <memory>
#include <stdexcept>

namespace {
void require(bool value, const char* message) {
  if (!value) throw std::runtime_error(message);
}

class ProfileModel final : public qvac_grid::ExecutableModel {
 public:
  static std::int64_t reserved_bytes() {
    const auto stats = c10::cuda::CUDACachingAllocator::getDeviceStats(0);
    return stats.reserved_bytes[static_cast<std::size_t>(c10::CachingAllocator::StatType::AGGREGATE)].current;
  }
  std::string_view architecture() const noexcept override { return "ProfileTest"; }
  std::int64_t vocab_size() const noexcept override { return 16; }
  void load_weights() override {
    weights = at::empty({8 * 1024 * 1024}, at::TensorOptions().device(at::kCUDA).dtype(at::kByte));
    { auto temporary = at::empty({64 * 1024 * 1024}, weights.options()); }
    load_end_reserved = reserved_bytes();
  }
  qvac_grid::RotaryCacheReservation rotary_cache_reservation() const override {
    require(reserved_bytes() < load_end_reserved,
        "weight-loading temporary segment survived until RoPE reservation");
    return {};
  }
  qvac_grid::ModelRunnerOutput forward(qvac_grid::ForwardBatch&, std::int64_t) override {
    return {};
  }
  at::Tensor weights;
  std::int64_t load_end_reserved = 0;
};
}

int main() {
  try {
    using namespace qvac_grid;
    if (cudaSetDevice(0) != cudaSuccess) throw std::runtime_error("cannot select device");
    ModelRunnerConfig config;
    config.devices = {0};
    config.profile_memory_before_load = true;
    ModelFactory factory;
    std::int64_t baseline = 0;
    factory.make_model = [&](ModelRunner& runner) {
      baseline = runner.pre_model_load_available_bytes();
      require(baseline == available_device_memory_bytes(0),
              "memory baseline was not captured before model construction");
      const auto& group = runner.group();
      require(group->active_ranks().scalar_type() == at::kInt &&
                  group->active_ranks_cpu().scalar_type() == at::kInt &&
                  group->active_ranks().numel() == group->world_size() &&
                  group->active_ranks().is_cuda() && group->active_ranks_cpu().is_cpu() &&
                  at::equal(group->active_ranks().cpu(), group->active_ranks_cpu()) &&
                  group->active_ranks_cpu().eq(1).all().item<bool>(),
              "group membership differs from fixed-topology GroupCoordinator");
      const auto* data = group->active_ranks().data_ptr();
      group->initialize_active_ranks();
      require(data == group->active_ranks().data_ptr(), "group membership was replaced");
      // Forward/copy streams are constructed after this reading.
      (void)c10::cuda::getStreamFromPool(false, 0);
      return std::make_unique<ProfileModel>();
    };
    ModelRunner runner(config, factory);
    runner.initialize();
    require(runner.pre_model_load_available_bytes() == baseline &&
                available_device_memory_bytes(0) < baseline,
            "weight/stream allocations changed the recorded baseline");
    { auto temporary = at::empty({64 * 1024 * 1024},
        at::TensorOptions().device(at::kCUDA).dtype(at::kByte)); }
    const auto before_draft = ProfileModel::reserved_bytes();
    ModelRunnerConfig draft_config;
    draft_config.devices = {0}; draft_config.state_slots = 2;
    draft_config.init_collectives = false; draft_config.group = runner.group();
    ModelRunner draft(std::move(draft_config));
    struct ConstructionObserved {};
    bool observed = false;
    try {
      draft.initialize_draft_model([&](ModelRunner& adopted)
          -> std::unique_ptr<SpeculativeDraftModel> {
        require(adopted.group() == runner.group(), "draft replaced target collectives");
        require(ProfileModel::reserved_bytes() < before_draft,
            "cached target temporary survived until draft construction");
        throw ConstructionObserved{};
      });
    } catch (const ConstructionObserved&) { observed = true; }
    require(observed && runner.pre_model_load_available_bytes() == baseline,
        "draft construction changed the target memory baseline");
    std::cout << "group membership and pre-stream/pre-weight baseline pass\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
