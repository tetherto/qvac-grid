#include "qvac_grid/models/qwen4_exp/qwen_package_kernels.h"

#include "qvac_grid/kernels/aot_kernel_package.h"
#include "qvac_grid/model_loader/kernel_manifest.h"

#include <cuda_runtime_api.h>

#include <cstdlib>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <system_error>

namespace qvac_grid {
namespace {

std::filesystem::path normalized(const std::filesystem::path& path) {
  std::error_code error;
  std::filesystem::path result = std::filesystem::weakly_canonical(path, error);
  return error ? path.lexically_normal() : result;
}

struct DeviceSlot {
  std::filesystem::path manifest;
  std::shared_ptr<PackageKernels> kernels;
};

std::mutex& slots_mutex() {
  static std::mutex mutex;
  return mutex;
}
std::map<int, DeviceSlot>& device_slots() {
  static std::map<int, DeviceSlot> slots;
  return slots;
}

}  // namespace

std::shared_ptr<const PackageKernels> qwen_package_kernels_owner(int device_index) {
  (void)qwen_package_kernels(device_index);
  std::lock_guard lock(slots_mutex());
  return device_slots().at(device_index).kernels;
}

PackageKernels& qwen_package_kernels(int device_index, const std::filesystem::path& manifest) {
  std::lock_guard lock(slots_mutex());
  auto& slots = device_slots();
  DeviceSlot& slot = slots[device_index];
  if (slot.kernels) {
    if (!manifest.empty() && normalized(manifest) != slot.manifest)
      throw std::runtime_error("the Qwen4Exp kernel package of device " +
                               std::to_string(device_index) + " is " +
                               slot.manifest.string() + ", not " + manifest.string());
    return *slot.kernels;
  }
  std::filesystem::path path = manifest;
  if (path.empty()) {
    const char* exported = std::getenv("QVAC_GRID_KERNEL_MANIFEST");
    if (exported == nullptr || *exported == '\0')
      throw std::runtime_error(
          "the Qwen4Exp kernel package is not installed (QVAC_GRID_KERNEL_MANIFEST)");
    path = exported;
  }
  auto package = std::make_shared<AotKernelPackage>(KernelManifest::from_file(path),
                                                    path.parent_path());
  if (!package->manifest().triton_runtime_compile())
    throw std::runtime_error("Qwen4Exp kernel package " + path.string() +
                             " does not compile its Triton kernels at run time");
  slot.kernels = std::make_shared<PackageKernels>(std::move(package), device_index);
  slot.manifest = normalized(path);
  return *slot.kernels;
}

bool qwen_is_arch_support_pdl(int device_index) {
  int major = 0;
  if (const cudaError_t status =
          cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device_index);
      status != cudaSuccess)
    throw std::runtime_error(std::string("cudaDeviceGetAttribute(compute capability): ") +
                             cudaGetErrorString(status));
  return major >= 9;
}

}  // namespace qvac_grid
