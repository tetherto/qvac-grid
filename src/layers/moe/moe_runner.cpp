#include "qvac_grid/layers/moe/moe_runner.h"
#include <stdexcept>
#include <utility>

namespace qvac_grid {
MoeRunner::MoeRunner(std::string backend, MoeRunnerConfig config,
                     MoeRunnerFunctions functions,
                     std::unique_ptr<MoeRunnerCore> core)
    : backend_(std::move(backend)), config_(std::move(config)),
      functions_(std::move(functions)), core_(std::move(core)) {
  if (backend_ == "triton_kernel" || backend_ == "triton_kernels")
    throw std::invalid_argument("MoeRunner: the triton_kernels runner is not supported; use another --moe-runner-backend");
  if (config_.silu_mul_keep_fp32 && backend_ != "deep_gemm")
    throw std::invalid_argument(
        "MoeRunner: silu_mul_keep_fp32 requires deep_gemm");
  if (!functions_.fused &&
      (!core_ || !functions_.pre_permute || !functions_.post_permute))
    throw std::invalid_argument(
        "MoeRunner: no implementation installed for backend " + backend_);
  if (core_ && core_->runner_backend() != backend_)
    throw std::invalid_argument("MoeRunner: core backend mismatch for " +
                                backend_);
}
StandardCombineInput MoeRunner::run(const StandardDispatchOutput &input,
                                    const MoeQuantInfo &quant) {
  if (functions_.fused)
    return functions_.fused(input, quant, config_);
  auto prepared = functions_.pre_permute(input, quant, config_);
  if (!prepared)
    throw std::runtime_error("MoeRunner: pre_permute returned no input");
  auto output = core_->run(*prepared, quant);
  if (!output)
    throw std::runtime_error("MoeRunner: core returned no output");
  return functions_.post_permute(*output, quant, config_);
}
} // namespace qvac_grid
