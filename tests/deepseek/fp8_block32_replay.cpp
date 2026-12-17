#include "qvac_grid/kernels/aot_kernel_package.h"
#include "qvac_grid/layers/quantization/fp8.h"
#include "qvac_grid/model_loader/kernel_manifest.h"
#include "qvac_grid/kernels/package_kernels.h"
#include <ATen/ATen.h>
#include <c10/cuda/CUDAGuard.h>
#include <filesystem>
#include <fstream>
#include <iostream>

using namespace qvac_grid;
at::Tensor read(const std::filesystem::path& path, at::IntArrayRef shape,
                at::ScalarType dtype, at::Device device) {
  auto t = at::empty(shape, at::TensorOptions().dtype(dtype));
  std::ifstream f(path, std::ios::binary);
  if (!f.read(static_cast<char*>(t.data_ptr()), t.nbytes()))
    throw std::runtime_error("missing or truncated fixture " + path.string());
  return t.to(device);
}
int main(int argc, char** argv) {
  try {
    if (argc != 5 && argc != 6) throw std::runtime_error("usage: replay MANIFEST ARTIFACTS DEVICE FIXTURES [SCALE_FMT]");
    if (!std::filesystem::exists(std::filesystem::path(argv[4]) / "cases.txt")) {
      std::cout << "QVAC_GRID_TEST_SKIPPED: fixtures missing\n"; return 0;
    }
    const int index = std::stoi(argv[3]);
    c10::cuda::CUDAGuard guard(index);
    at::Device device(at::kCUDA, index);
    auto package = std::make_shared<AotKernelPackage>(KernelManifest::from_file(argv[1]), argv[2]);
    PackageKernels kernels(package, index);
    std::filesystem::path dir(argv[4]);
    std::ifstream cases(dir / "cases.txt");
    int m,n,k,block,count=0;
    while (cases >> m >> n >> k >> block) {
      Fp8Config config(true,"dynamic",{},std::array<std::int64_t,2>{block,block},{},
          argc == 6 ? std::optional<std::string>(argv[5]) : std::nullopt);
      LinearOptions options{.bias=false, .params_dtype=at::kBFloat16, .quant_config=&config,
                            .prefix="differential", .device=device, .kernels=&kernels};
      ReplicatedLinear layer(k,n,options);
      const auto prefix = dir / std::to_string(count);
      auto fixture = [&](const char* suffix, at::IntArrayRef shape, at::ScalarType dtype) {
        return read(prefix.string()+suffix,shape,dtype,device);
      };
      layer.param("weight").data.copy_(fixture(".w",{n,k},at::kFloat8_e4m3fn));
      layer.param("weight_scale_inv").data.copy_(fixture(".s",{(n+block-1)/block,k/block},at::kFloat));
      auto original_weight = layer.param("weight").data.clone();
      auto original_scale = layer.param("weight_scale_inv").data.clone();
      layer.process_weights_after_loading();
      if (!at::equal(original_weight.view(at::kByte), layer.param("weight").data.view(at::kByte)) ||
          !at::equal(original_scale, layer.param("weight_scale_inv").data))
        throw std::runtime_error("FP32-scale weights changed during processing");
      auto x=fixture(".x",{m,k},at::kBFloat16);
      auto bias=fixture(".bias",{n},at::kBFloat16);
      auto expected=fixture(".y",{m,n},at::kBFloat16);
      auto result=layer.quant_method().apply(layer,x,bias);
      if (!at::equal(result.view(at::kByte),expected.view(at::kByte)))
        throw std::runtime_error("byte mismatch in case " + std::to_string(count));
      ++count;
    }
    std::ifstream decisions(dir / "decisions.txt");
    int fp32,yes,checked=0;
    while (decisions >> n >> k >> block >> fp32 >> yes) {
      Fp8Config config(true,"dynamic",{},std::array<std::int64_t,2>{block,block},{},
          argc == 6 ? std::optional<std::string>(argv[5]) : std::nullopt);
      LinearOptions options{.bias=false, .params_dtype=fp32?at::kFloat:at::kBFloat16,
                            .quant_config=&config, .prefix="dispatch", .device=device, .kernels=&kernels};
      ReplicatedLinear layer(k,n,options);
      bool accepted=true;
      try { layer.process_weights_after_loading(); }
      catch (const std::invalid_argument& e) {
        accepted=false;
        const std::string message(e.what());
        if (message.find("not ported") == std::string::npos ||
            ((block == 32 || block == 128) &&
             message.find("triton_w8a8_block_fp8_linear") == std::string::npos)) throw;
      }
      if (accepted != bool(yes)) throw std::runtime_error("dispatch mismatch");
      ++checked;
    }
    if (count == 0 || checked == 0) throw std::runtime_error("empty fixtures");
    std::cout << count << " byte-identical outputs; " << checked << " dispatch decisions\n";
  } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
