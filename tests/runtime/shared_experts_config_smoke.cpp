#include "qvac_grid/layers/moe/shared_experts.h"
#include <iostream>

using namespace qvac_grid;
int main() {
  try {
    int gates = 0, counts = 0;
    const auto allowed = [&]() -> std::optional<std::string> { ++gates; return {}; };
    const auto count = [&] { ++counts; return 2; };
    const auto denied = []() -> std::optional<std::string> { return "unsupported architecture"; };
    auto a = resolve_shared_experts_config(false, allowed, count);
    if (a.fusion_disabled || a.num_fused_shared_experts != 2 || gates != 1 || counts != 1)
      throw std::runtime_error("eligible model did not resolve its shared experts");
    a = resolve_shared_experts_config(true, allowed, count);
    if (!a.fusion_disabled || a.num_fused_shared_experts || gates != 1 || counts != 1)
      throw std::runtime_error("explicit disable called model hooks");
    a = resolve_shared_experts_config(false, denied, count);
    if (!a.fusion_disabled || a.num_fused_shared_experts || counts != 1)
      throw std::runtime_error("ineligible draft inherited target fusion");
    if (resolve_shared_experts_config(false, {}, count).num_fused_shared_experts ||
        resolve_shared_experts_config(false, allowed, {}).num_fused_shared_experts)
      throw std::runtime_error("missing model hook enabled fusion");
    std::cout << "PASS shared expert construction policy\n";
    return 0;
  } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
