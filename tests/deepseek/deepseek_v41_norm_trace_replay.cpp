#include "qvac_grid/models/deepseek_v4/deepseek_aot_ops.h"
#include "qvac_grid/layers/norm/rms_norm.h"
#include "qvac_grid/model_loader/torch_checkpoint.h"
#include <fstream>
#include <iostream>
using namespace qvac_grid;
int main(int argc, char** argv) {
  if (argc != 4) return 77;
  try {
    AotKernelPackage package(KernelManifest::from_file(argv[2]), argv[3]);
    DeepseekAotOps ops(package, 0);
    TorchCheckpoint fixture(argv[1]);
    std::ifstream cases(std::filesystem::path(argv[1]) / "cases.txt");
    std::string name; double eps; int checked = 0, failed = 0;
    while (cases >> name >> eps) {
      auto x = fixture.view(name + ".qkv").cuda();
      auto w = fixture.view(name + ".weight").cuda();
      auto expected = fixture.view(name + ".expected");
      // Preserve the strided Q view produced by the fused Q/KV projection.
      auto actual = qvac_grid::rms_norm(ops.kernels(), x.narrow(1, 0, w.numel()), w, eps).cpu();
      const bool exact = at::equal(actual.contiguous().view(at::kByte),
                                   expected.contiguous().view(at::kByte));
      std::cout << name << " exact=" << exact << " max_abs="
                << (actual.to(at::kFloat)-expected.to(at::kFloat)).abs().max().item<float>() << '\n';
      ++checked; failed += !exact;
    }
    if (!checked) throw std::runtime_error("empty norm replay fixture");
    std::cout << checked << " checks, " << failed << " nonexact\n";
    return failed ? 1 : 0;
  } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
