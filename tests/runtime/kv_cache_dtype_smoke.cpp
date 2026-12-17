#include "qvac_grid/mem_cache/kv_cache_dtype.h"
#include <iostream>

int main() {
  using T = c10::ScalarType;
  using qvac_grid::resolve_kv_cache_dtype;
  const auto require = [](bool value) { if (!value) throw std::runtime_error("KV dtype mismatch"); };
  require(resolve_kv_cache_dtype("auto", T::BFloat16) == T::BFloat16);
  require(resolve_kv_cache_dtype("auto", T::Half) == T::Half);
  require(resolve_kv_cache_dtype("auto", T::BFloat16, true) == T::Float8_e4m3fn);
  // The target may be quantized while its draft is not. Explicit flags
  // still apply to that draft; replacing auto with BF16 unconditionally fails.
  require(resolve_kv_cache_dtype("fp8_e4m3", T::BFloat16) == T::Float8_e4m3fn);
  require(resolve_kv_cache_dtype("fp8_e5m2", T::BFloat16) == T::Float8_e5m2);
  require(resolve_kv_cache_dtype("bf16", T::Half, true) == T::BFloat16);
  require(resolve_kv_cache_dtype("bfloat16", T::Half) == T::BFloat16);
  bool rejected = false;
  try { (void)resolve_kv_cache_dtype("missing", T::BFloat16); }
  catch (const std::invalid_argument&) { rejected = true; }
  require(rejected);
  std::cout << "PASS dense target/draft KV dtype resolution\n";
}
