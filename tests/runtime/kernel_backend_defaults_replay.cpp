#include "qvac_grid/kernels/kernel_backend_defaults.h"
#include "qvac_grid/layers/moe/method_config.h"
#include <iostream>

int main(int argc, char** argv) {
  using namespace qvac_grid;
  if (argc == 2 && std::string_view(argv[1]) == "--fusion") {
    std::string backend;
    while (std::cin >> backend)
      std::cout << moe_runner_disables_shared_expert_fusion(backend) << '\n';
    return std::cin.eof() ? 0 : 1;
  }
  CudaBackendDomain device;
  std::string fp4, moe, kv, bf16;
  bool deterministic = false;
  while (std::cin >> device.major >> device.minor >> device.cuda_version >> fp4 >> moe >> kv >> bf16 >> deterministic) {
    const auto dsa = resolve_dsa_backend_defaults(kv, device);
    // Shared quantization resolvers; the family override applies to the
    // fixture's DeepSeek-family architecture, then the method's own default.
    const int capability = device.major * 10 + device.minor;
    std::cout << resolve_fp4_gemm_backend(fp4, capability) << ' '
              << resolve_moe_runner_backend("modelopt_fp4", false,
                     resolve_sm100_family_moe_runner_backend("modelopt_fp4", "none", moe,
                                                                capability), capability) << ' '
              << dsa.kv_dtype << ' ' << dsa.prefill << ' ' << dsa.decode << ' ';
    try { std::cout << resolve_bf16_gemm_backend(bf16, device, deterministic); }
    catch (const std::invalid_argument&) { std::cout << "rejected"; }
    std::cout << '\n';
  }
  return std::cin.eof() ? 0 : 1;
}
