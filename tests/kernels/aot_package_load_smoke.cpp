// Loads every artifact of one AOT package on the current GPU: preflight and
// SHA-256 verification, dlopen + entrypoint resolution of each TVM-FFI
// library, cuModuleLoad + cuModuleGetFunction of each cubin. Generic over
// packages: MANIFEST ARCHITECTURE TP.
#include "qvac_grid/kernels/aot_kernel_package.h"
#include "qvac_grid/model_loader/kernel_manifest.h"

#include <cuda_runtime.h>

#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <map>
#include <string>

int main(int argc, char** argv) {
  if (argc != 4) {
    std::cerr << "usage: " << argv[0] << " MANIFEST ARCHITECTURE TP\n";
    return 2;
  }
  try {
    const std::filesystem::path manifest_path(argv[1]);
    auto manifest = qvac_grid::KernelManifest::from_file(manifest_path);
    qvac_grid::AotKernelPackage package(manifest, manifest_path.parent_path());
    package.preflight(argv[2], manifest.target(), std::atoll(argv[3]));
    if (cudaSetDevice(0) != cudaSuccess) throw std::runtime_error("no CUDA device");
    std::map<std::string, int> loaded;
    for (const auto& artifact : manifest.artifacts()) {
      if (artifact.abi_kind == "tvm_ffi_safe_call") {
        (void)package.load_tvm_ffi(artifact);
      } else if (artifact.abi_kind == "c10_dispatcher") {
        // Loads the library and checks each entrypoint registered its operator.
        (void)package.load_c10_dispatcher(artifact);
      } else {
        (void)package.load_cuda_driver(artifact, 0);
      }
      ++loaded[artifact.abi_kind];
    }
    for (const auto& file : manifest.data_files())
      std::cout << "data_file=" << file.name << " (" << file.bytes << " bytes)\n";
    for (const auto& [abi, count] : loaded)
      std::cout << "loaded_" << abi << "=" << count << "\n";
    std::cout << "component=aot_package_load\nmanifest=" << manifest.manifest_id()
              << "\nstatus=pass\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "aot_package_load_smoke: FAIL: " << error.what() << '\n';
    return 1;
  }
}
