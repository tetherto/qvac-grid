// Stand-in for two JIT modules built from the same sources (FlashInfer's
// batch_prefill for bf16 and e4m3 KV): same exported names, different code.
extern "C" __attribute__((noinline)) int qvac_grid_isolation_kind() { return QVAC_GRID_ISOLATION_KIND; }

extern "C" int qvac_grid_isolation_entry() { return qvac_grid_isolation_kind(); }

#include <string>
namespace {
void (*get_cubin)(const char*, const char*) = nullptr;
thread_local std::string cubin;
}
extern "C" void FlashInferSetCubinCallback(void (*callback)(const char*, const char*)) {
  get_cubin = callback;
}
extern "C" void FlashInferSetCurrentCubin(const char* data, int size) { cubin.assign(data, size); }
extern "C" int qvac_grid_isolation_cubin() {
  get_cubin("upstream.cubin", "expected-hash");
  return cubin == std::string(QVAC_GRID_ISOLATION_KIND, 'x') ? QVAC_GRID_ISOLATION_KIND : -1;
}
