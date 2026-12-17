#include "qvac_grid/models/qwen4_exp/qwen_shared_expert.h"

#include <c10/cuda/CUDAStream.h>

#include "qvac_grid/kernels/batch_invariant_ops.h"
#include "qvac_grid/models/qwen4_exp/qwen_package_kernels.h"
#include "qvac_grid/model_executor/runtime_options.h"
#include "qvac_grid/kernels/triton_specialization.h"

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>

namespace qvac_grid {
namespace {

at::Tensor project(const at::Tensor& input, const at::Tensor& weight) {
  return at::matmul(input, weight.transpose(0, 1));
}

std::int64_t next_power_of_two(std::int64_t value) {
  std::int64_t power = 1;
  while (power < value) power <<= 1;
  return power;
}

}  // namespace

QwenSharedExpert::QwenSharedExpert(
    TorchCheckpoint& checkpoint,
    std::string layer_prefix,
    std::string common_ops_path,
    const at::Device& device,
    bool fused_gate_add,
    std::int64_t tensor_parallel_rank,
    std::int64_t tensor_parallel_size, ModelWeights *weights)
    : ops_(std::move(common_ops_path)),
      device_(device) {
  const auto gate_shape = checkpoint.tensor_info(
      layer_prefix + "shared_expert.gate_proj.weight").shape;
  if (gate_shape.size() != 2)
    throw std::runtime_error("invalid shared-expert gate weight dimensions");
  const auto intermediate = gate_shape[0];
  const auto hidden = gate_shape[1];
  LinearOptions options{.bias = false,
                        .params_dtype = checkpoint.view(layer_prefix + "shared_expert.gate_proj.weight").scalar_type(),
                        .prefix = layer_prefix + "shared_expert.gate_up_proj",
                        .device = device,
                        .tp_group = {tensor_parallel_rank, tensor_parallel_size}};
  gate_up_proj_ = std::make_unique<MergedColumnParallelLinear>(
      hidden, std::vector<std::int64_t>{intermediate, intermediate}, options);
  if (weights) weights->add(*gate_up_proj_, options.prefix);
  else load_weights(*gate_up_proj_, checkpoint,
               {{layer_prefix + "shared_expert.gate_proj", std::int64_t{0}},
                {layer_prefix + "shared_expert.up_proj", std::int64_t{1}}});
  options.prefix = layer_prefix + "shared_expert.down_proj";
  down_proj_ = std::make_unique<RowParallelLinear>(
      intermediate, hidden, options, true, false);
  if (weights) weights->add(*down_proj_, options.prefix);
  else load_weights(*down_proj_, checkpoint, {{options.prefix, {}}});
  options.prefix = layer_prefix + "shared_expert_gate";
  options.tp_group = {};
  shared_expert_gate_ = std::make_unique<ReplicatedLinear>(hidden, 1, options);
  if (weights) weights->add(*shared_expert_gate_, options.prefix);
  else load_weights(*shared_expert_gate_, checkpoint, {{options.prefix, {}}});
  fused_gate_add_ = fused_gate_add;
  if (fused_gate_add_ || deterministic_inference()) {
    kernels_ = &qwen_package_kernels(device_.index());
    pdl_supported_ = qwen_is_arch_support_pdl(device_.index());
  }
}

at::Tensor QwenSharedExpert::forward_ungated(
    const at::Tensor& hidden_states) const {
  at::Tensor packed = deterministic_inference()
      ? batch_invariant::linear(hidden_states, gate_up_proj_->param("weight").data, kernels_)
      : gate_up_proj_->forward(hidden_states);
  at::Tensor activated = at::empty(
      {hidden_states.size(0), gate_up_proj_->output_size_per_partition / 2}, hidden_states.options());
  ops_.silu_and_mul(activated, packed);
  return deterministic_inference()
      ? batch_invariant::linear(activated, down_proj_->param("weight").data, kernels_)
      : down_proj_->forward(activated);
}

at::Tensor QwenSharedExpert::forward(const at::Tensor& hidden_states) const {
  return forward_ungated(hidden_states) *
         at::sigmoid(shared_expert_gate_->forward(hidden_states));
}

void QwenSharedExpert::gate_add_inplace(
    const at::Tensor& hidden_states,
    const at::Tensor& shared_output,
    at::Tensor& routed_output) const {
  if (hidden_states.sizes() != routed_output.sizes() ||
      shared_output.sizes() != routed_output.sizes() ||
      hidden_states.device() != device_ || shared_output.device() != device_ ||
      routed_output.device() != device_) {
    throw std::invalid_argument("invalid shared-expert gate/add inputs");
  }
  if (fused_gate_add_) {
    // _fused_gate_sigmoid_mul_add_kernel: BLOCK_SIZE
    // next_power_of_2(hidden_dim), num_warps
    // max(min(next_power_of_2(cdiv(hidden_dim, 256)), 32), 4), capped at 8
    // from 1024 tokens or in batch-invariant mode, DO_ADD, USE_PDL and
    // launch_pdl when is_arch_support_pdl(), GATE_ONLY=False, one program
    // per token.
    const std::int64_t num_tokens = hidden_states.size(0);
    const std::int64_t hidden_dim = hidden_states.size(1);
    std::int64_t num_warps = std::max<std::int64_t>(
        std::min<std::int64_t>(next_power_of_two((hidden_dim + 255) / 256), 32), 4);
    if (num_tokens >= 1024 || deterministic_inference())
      num_warps = std::min<std::int64_t>(num_warps, 8);
    TritonLaunchArgs args;
    args.pointer(hidden_states).pointer(shared_expert_gate_->param("weight").data).pointer(shared_output)
        .pointer(routed_output).constexpr_int(hidden_dim)
        .constexpr_int(next_power_of_two(hidden_dim)).constexpr_bool(true)
        .constexpr_bool(pdl_supported_)  // USE_PDL
        .constexpr_bool(false);          // GATE_ONLY
    const auto stream = c10::cuda::getCurrentCUDAStream(device_.index());
    kernels_->launch_triton(
        "_fused_gate_sigmoid_mul_add_kernel", args,
        "{'num_warps': " + std::to_string(num_warps) +
            (pdl_supported_ ? ", 'launch_pdl': True" : "") +
            ", 'debug': False, 'instrumentation_mode': ''}",
        {static_cast<std::uint32_t>(num_tokens), 1, 1},
        reinterpret_cast<CUstream>(stream.stream()));
    return;
  }
  routed_output.add_(
      shared_output * at::sigmoid(shared_expert_gate_->forward(hidden_states)));
}

at::Tensor QwenSharedExpert::reference(const at::Tensor& hidden_states) const {
  const auto& packed = gate_up_proj_->param("weight").data;
  const auto local = packed.size(0) / 2;
  const at::Tensor gate = project(hidden_states, packed.narrow(0, 0, local));
  const at::Tensor up = project(hidden_states, packed.narrow(0, local, local));
  return project(at::silu(gate) * up, down_proj_->param("weight").data) *
         at::sigmoid(shared_expert_gate_->forward(hidden_states));
}

}  // namespace qvac_grid
