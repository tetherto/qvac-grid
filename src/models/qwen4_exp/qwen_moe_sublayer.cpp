#include "qvac_grid/models/qwen4_exp/qwen_moe_sublayer.h"

#include "qvac_grid/model_executor/debug_tensor_dump.h"
#include "qvac_grid/models/qwen4_exp/qwen_dp_rows.h"

#include <c10/cuda/CUDAGuard.h>

#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>

namespace qvac_grid {
namespace {
void check_cuda(cudaError_t status, const char* operation) {
  if (status != cudaSuccess) {
    throw std::runtime_error(
        std::string(operation) + ": " + cudaGetErrorString(status));
  }
}

c10::cuda::CUDAStream model_alt_stream(int device) {
  // One alternate stream per model process, shared by every decoder layer. A
  // stream per layer would give CUDA graph replay dozens of independent
  // branches instead of one ordered alternate-stream chain.
  static std::mutex mutex;
  static std::map<int, c10::cuda::CUDAStream> streams;
  const std::lock_guard<std::mutex> lock(mutex);
  auto found = streams.find(device);
  if (found == streams.end()) {
    found = streams
                .emplace(device,
                         c10::cuda::getStreamFromPool(false, device))
                .first;
  }
  return found->second;
}
}  // namespace

QwenMoeSublayer::QwenMoeSublayer(
    TorchCheckpoint& checkpoint, std::string layer_prefix,
    const QwenModelConfig& config, std::string common_ops_path,
    std::vector<int> devices, std::shared_ptr<NcclGroup> group,
    std::int64_t hc_count, std::int64_t hidden_size, std::int64_t hc_lowrank,
    double rms_norm_eps, QwenExpertQuantization quantization,
    std::int64_t verify_width, QwenWeightRegistries *weights,
    std::string moe_runner_backend)
    : device_(at::kCUDA, devices.size() == 1 ? devices.front() : 0),
      group_(std::move(group)), hc_count_(hc_count), hidden_size_(hidden_size) {
  // Keep the decoder's vector-shaped boundary while attention migrates;
  // MoE owns exactly one rank, never several devices or expert partitions.
  if (devices.size() != 1 || !group_ ||
      group_->devices() != devices ||
      (!group_->process_rank_mode() && group_->world_size() != 1)) {
    throw std::invalid_argument(
        "Qwen MoE requires one local device and a process-rank TP/EP group; "
        "multi-device EP ownership is unsupported");
  }
  const auto world_size = group_->world_size();
  if (world_size <= 0 || config.num_experts % world_size != 0)
    throw std::invalid_argument("MoE expert count must divide the parallel group");
  dump_prefix_ = layer_prefix + "mlp.";
  if (const auto at = dump_prefix_.find("language_model."); at != std::string::npos)
    dump_prefix_.erase(at, std::string("language_model.").size());
  hyperconnection_ = std::make_unique<QwenHyperConnection>(
      checkpoint, layer_prefix + "mlp_hyper_connection.", device_, true,
      hc_count_, hidden_size_, hc_lowrank, rms_norm_eps, true,
      qwen_weight_registry(weights, device_.index()));
  shared_expert_ = std::make_unique<QwenSharedExpert>(
      checkpoint, layer_prefix + "mlp.", common_ops_path, device_, true,
      group_->rank(), world_size,
      qwen_weight_registry(weights, device_.index()));
  routed_experts_ = std::make_unique<QwenExpertParallelMoe>(
      checkpoint, layer_prefix + "mlp.", config, common_ops_path,
      device_, group_->rank(), world_size, quantization, verify_width,
      weights, std::move(moe_runner_backend));
  alt_stream_ = model_alt_stream(device_.index());
  const c10::cuda::CUDAGuard guard(device_);
  check_cuda(cudaEventCreateWithFlags(&mixed_ready_event_, cudaEventDisableTiming),
             "cudaEventCreate(MoE mixed ready)");
  try {
    check_cuda(cudaEventCreateWithFlags(&routed_done_event_, cudaEventDisableTiming),
               "cudaEventCreate(MoE routed done)");
  } catch (...) {
    cudaEventDestroy(mixed_ready_event_);
    throw;
  }
}

QwenMoeSublayer::~QwenMoeSublayer() {
  const c10::cuda::CUDAGuard guard(device_);
  if (mixed_ready_event_) cudaEventDestroy(mixed_ready_event_);
  if (routed_done_event_) cudaEventDestroy(routed_done_event_);
}

std::pair<at::Tensor, at::Tensor> QwenMoeSublayer::experts(const at::Tensor& operand) {
  const auto main = c10::cuda::getCurrentCUDAStream(device_.index());
  const auto routed_stream = *alt_stream_;
  check_cuda(cudaEventRecord(mixed_ready_event_, main.stream()),
             "cudaEventRecord(MoE mixed ready)");
  check_cuda(cudaStreamWaitEvent(routed_stream.stream(), mixed_ready_event_, 0),
             "cudaStreamWaitEvent(MoE routed fork)");
  // Dual-stream MoE: shared on main, router+routed on alt, then join, gated
  // add and TP reduce on main.
  auto shared = shared_expert_->forward_ungated(operand.clone());
  struct RoutedStreamScope {
    c10::cuda::CUDAStream main, routed;
    cudaEvent_t done;
    bool active = true;
    ~RoutedStreamScope() {
      if (!active) return;
      cudaEventRecord(done, routed.stream());
      cudaStreamWaitEvent(main.stream(), done, 0);
      c10::cuda::setCurrentCUDAStream(main);
    }
  } scope{main, routed_stream, routed_done_event_};
  c10::cuda::setCurrentCUDAStream(routed_stream);
  auto routed = routed_experts_->forward(operand);
  check_cuda(cudaEventRecord(routed_done_event_, routed_stream.stream()),
             "cudaEventRecord(MoE routed done)");
  c10::cuda::setCurrentCUDAStream(main);
  check_cuda(cudaStreamWaitEvent(main.stream(), routed_done_event_, 0),
             "cudaStreamWaitEvent(MoE routed join)");
  scope.active = false;
  debug_tensor_dump(dump_prefix_ + "experts", routed);
  debug_tensor_dump(dump_prefix_ + "shared_expert.down_proj", shared);
  shared_expert_->gate_add_inplace(operand, shared, routed);
  return {std::move(routed), std::move(shared)};
}

QwenMoeSublayerOutput QwenMoeSublayer::forward(const at::Tensor& branches,
                                               const QwenDpRows* dp) {
  if (branches.dim() != 2 || (branches.size(0) <= 0 && !dp) ||
      branches.size(1) != hc_count_ * hidden_size_ ||
      branches.scalar_type() != at::kBFloat16 || branches.device() != device_)
    throw std::invalid_argument("invalid rank-resident MoE branches");
  const c10::cuda::CUDAGuard guard(device_);
  auto mixed = hyperconnection_->mix(branches);
  if (dp) {
    // The FFN boundary under attention DP ("ar" reduction): the compute operand
    // moves over DP; the residual streams stay on this shard's rows.
    auto [routed, shared] = experts(dp->gather(mixed.mixed));
    at::Tensor local = dp->all_reduce_scatter(std::move(routed), branches.size(0));
    auto output = hyperconnection_->combine(local, mixed.residuals);
    return {std::move(output), std::move(mixed.mixed), std::move(local), std::move(shared)};
  }
  auto [routed, shared] = experts(mixed.mixed);
  std::vector<at::Tensor> partials{routed};
  group_->all_reduce_sum(partials);
  auto output = hyperconnection_->combine(partials.front(), mixed.residuals);
  return {std::move(output), std::move(mixed.mixed),
          std::move(partials.front()), std::move(shared)};
}

void QwenMoeSublayer::forward_idle(const QwenDpRows& dp) {
  const c10::cuda::CUDAGuard guard(device_);
  auto [routed, shared] = experts(dp.gather(at::empty(
      {0, hidden_size_}, at::TensorOptions().device(device_).dtype(at::kBFloat16))));
  (void)dp.all_reduce_scatter(std::move(routed), 0);
}

std::vector<at::Tensor> QwenMoeSublayer::forward_ranks(
    const std::vector<at::Tensor>& branch_states, const QwenDpRows* dp) {
  if (branch_states.size() != 1)
    throw std::invalid_argument("Qwen MoE requires one process-local branch tensor");
  return {forward(branch_states.front(), dp).branches};
}

}  // namespace qvac_grid
