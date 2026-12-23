#include "qvac_grid/kernels/triton_compile_sidecar.h"
#include "qvac_grid/kernels/kernel_bundle.h"
#include "qvac_grid/models/qwen4_exp/qwen_artifact_package.h"
#include <iostream>
int main(int argc, char** argv) {
  try {
    if (argc == 2 && std::string_view(argv[1]) == "--revision") {
      std::cout << qvac_grid::KernelManifest::runtime_sglang_commit() << '\n';
      return 0;
    }
    if (argc != 4 && argc != 5) return 2;
    if (std::string(argv[3]) == "package-alias") {
      const auto manifest = qvac_grid::KernelManifest::from_file(argv[1]);
      const auto directory = std::filesystem::path(argv[1]).parent_path();
      manifest.verify_all(directory);
      const auto path = qvac_grid::artifact_package_detail::required_artifact(manifest, directory, argv[2]);
      if (std::filesystem::path(path).filename() != argv[2] ||
          qvac_grid::artifact_package_detail::optional_artifact(manifest, directory, argv[2]) != path)
        throw std::runtime_error("installed alias lost its manifest name");
      return 0;
    }
    qvac_grid::TritonCompileOptions options;
    options.bundle.directory = argv[1]; options.package_sha256 = argv[2]; options.arch = 90;
    if (argc == 5) options.bundle.install_root = argv[4];
    // Deliberately no Python, compiler, source or external cache configured.
    qvac_grid::TritonCompileSidecar sidecar(options);
    const auto a = qvac_grid::json::parse("{\"arch\":90,\"device\":7,\"multiprocessors\":132}");
    const auto b = qvac_grid::json::parse("{\"multiprocessors\":132,\"device\":0,\"arch\":90}");
    if (qvac_grid::kernel_bundle_identity(a) != qvac_grid::kernel_bundle_identity(b)) return 4;
    const std::string mode(argv[3]);
    if (mode == "flashinfer") {
      const auto result = sidecar.compile_flashinfer("test.operation", std::string(64, 'a'));
      if (result.abi_kind != "tvm_ffi" || result.symbols.size() != 1) return 3;
    } else if (mode == "flashinfer_cubin") {
      if (sidecar.fetch_flashinfer_cubin("test.cubin", std::string(64, 'a')).empty()) return 3;
    } else if (mode == "deep_gemm") {
      if (sidecar.compile_deep_gemm("{\"shape\":128}").symbol != "test_symbol") return 3;
    } else if (mode == "tilelang") {
      if (sidecar.compile_tilelang("{\"shape\":128}", {0, 132}).symbol != "test_symbol") return 3;
    } else if (mode == "cute") {
      (void)sidecar.compile_cute_dsl("{\"recipe\":\"test\"}", {0, 132});
    } else if (mode == "cute_prepare") {
      sidecar.prepare_cute_dsl({"{\"recipe\":\"test\",\"m\":1}", "{\"recipe\":\"test\",\"m\":2}"}, {0, 132});
    } else {
      const auto result = sidecar.compile("test.kernel", argv[3]);
      if (result.symbol != "test_symbol" || result.threads_per_block != 128 ||
          result.dynamic_shared_bytes != 64 || result.cluster_size != 1 ||
          !result.cached || result.seconds != 0.0) return 3;
      std::cout << result.cubin_path << '\n';
    }
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n'; return 1;
  }
}
