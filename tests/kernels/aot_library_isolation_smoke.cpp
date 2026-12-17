// Two package libraries that export the same symbols must each run their own
// code. Loading with RTLD_GLOBAL made the second bind to the first's
// definitions (the MTP draft's bf16-KV FlashInfer module ran the target's
// e4m3 kernels), so modules load RTLD_LOCAL.
#include "qvac_grid/kernels/aot_library.h"

#include <iostream>
#include <thread>
#include <stdexcept>

int main(int argc, char** argv) {
  if (argc != 3) {
    std::cerr << "usage: aot_library_isolation_smoke <module-1.so> <module-2.so>\n";
    return 2;
  }
  qvac_grid::AotLibrary first(argv[1]);
  qvac_grid::AotLibrary second(argv[2]);
  using Entry = int (*)();
  const int a = reinterpret_cast<Entry>(first.symbol("qvac_grid_isolation_entry"))();
  const int b = reinterpret_cast<Entry>(second.symbol("qvac_grid_isolation_entry"))();
  if (a != 1 || b != 2) {
    std::cerr << "aot_library_isolation_smoke: FAIL first module ran kind " << a
              << ", second ran kind " << b << " (want 1 and 2)\n";
    return 1;
  }
  auto resolver = [](int kind) {
    return [kind](const char* name, const char* hash) {
      if (std::string(name) != "upstream.cubin" || std::string(hash) != "expected-hash")
        throw std::runtime_error("cubin callback changed upstream identity");
      return std::string(kind, 'x');
    };
  };
  if (!first.set_cubin_resolver(resolver(1)) || !second.set_cubin_resolver(resolver(2))) return 1;
  auto fa = reinterpret_cast<Entry>(first.symbol("qvac_grid_isolation_cubin"));
  auto fb = reinterpret_cast<Entry>(second.symbol("qvac_grid_isolation_cubin"));
  {
    qvac_grid::AotLibrary alias(argv[1]);
    alias.set_cubin_resolver(resolver(1));
    alias.symbol("qvac_grid_isolation_cubin");
    qvac_grid::AotCallScope scope(reinterpret_cast<void*>(fa));
    if (fa() != 1) throw std::runtime_error("aliased module lost its cubin resolver");
  }
  auto check = [=] {
    for (int i = 0; i < 100; ++i) {
      qvac_grid::AotCallScope outer(reinterpret_cast<void*>(fa));
      if (fa() != 1) throw std::runtime_error("first cubin callback used another module");
      {
        qvac_grid::AotCallScope inner(reinterpret_cast<void*>(fb));
        if (fb() != 2) throw std::runtime_error("second cubin callback used another module");
      }
      if (fa() != 1) throw std::runtime_error("nested cubin callback lost outer scope");
    }
  };
  check();
  std::thread one(check), two(check);
  one.join(); two.join();
  bool rejected = false;
  try { fa(); } catch (const std::runtime_error&) { rejected = true; }
  if (!rejected) throw std::runtime_error("cubin callback outside a module call was accepted");
  std::cout << "aot_library_isolation_smoke: PASS\n";
  return 0;
}
