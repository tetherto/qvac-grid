#include "qvac_grid/entrypoints/model_defaults.h"
#include <cuda.h>
#include <limits>
#include <algorithm>

namespace qvac_grid {
namespace {
std::optional<std::filesystem::path> catalog_directory(const ServerArgs& args) {
  if (!args.model_defaults_dir.empty()) return args.model_defaults_dir;
  // Library callers may resolve arguments before selecting a package.
  if (args.artifact_directory.empty()) return std::nullopt;
  // Package roots and individual architecture package directories are accepted.
  auto root = std::filesystem::absolute(args.artifact_directory);
  for (int depth = 0; depth < 4; ++depth, root = root.parent_path()) {
    const auto directory = root / "model_defaults";
    if (std::filesystem::is_directory(directory)) return directory;
  }
  // Older externally supplied packages have no catalog.
  return std::nullopt;
}
void check(CUresult status) {
  if (status != CUDA_SUCCESS) {
    const char* message = nullptr;
    cuGetErrorString(status, &message);
    throw std::runtime_error(std::string("model defaults CUDA metadata query: ") + (message ? message : "unknown error"));
  }
}
// Driver metadata only: no primary context or device allocation.
std::vector<ModelDefaultsGpu> query_devices(std::int64_t first, std::size_t count) {
  std::vector<ModelDefaultsGpu> devices;
  for (std::size_t index = 0; index < count; ++index) {
    CUdevice device;
    check(cuDeviceGet(&device, static_cast<int>(first + static_cast<std::int64_t>(index))));
    ModelDefaultsGpu gpu;
    check(cuDeviceGetAttribute(&gpu.compute_major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, device));
    check(cuDeviceGetAttribute(&gpu.compute_minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, device));
    char name[256]{};
    check(cuDeviceGetName(name, sizeof(name), device));
    gpu.device_name = name;
    std::size_t memory;
    check(cuDeviceTotalMem(&memory, device));
    gpu.memory_bytes = memory;
    devices.push_back(std::move(gpu));
  }
  return devices;
}
} // namespace

void resolve_launch_layout_defaults(ServerArgs& args, const ModelConfig& model) {
  if (args.disable_model_defaults) return;
  const auto directory = catalog_directory(args);
  if (!directory) return;
  const auto entries = load_model_defaults(*directory);
  if (!has_launch_layout_defaults(entries, model)) return;
  // The visible devices from --base-gpu-id on (CUDA_VISIBLE_DEVICES applies);
  // a host without CUDA devices gets no layout defaults.
  const auto initialized = cuInit(0);
  if (initialized == CUDA_ERROR_NO_DEVICE) return;
  check(initialized);
  int count = 0;
  check(cuDeviceGetCount(&count));
  if (args.base_gpu_id < 0 || args.base_gpu_id >= count) return;
  apply_launch_layout_defaults(args, model,
      query_devices(args.base_gpu_id, static_cast<std::size_t>(count - args.base_gpu_id)), entries);
}

void resolve_model_defaults(ServerArgs& args, const ModelConfig& model,
                            const SpeculativeDefaultCheck& speculation_unsupported,
                            const LayoutDefaultCheck& layout_unsupported) {
  if (args.disable_model_defaults) return;
  const auto directory = catalog_directory(args);
  if (!directory) return;
  const auto entries = load_model_defaults(*directory);
  if (!has_model_defaults(entries, model, args.tp_size)) return;
  // Architecture-only profiles need no GPU metadata (also CPU-testable).
  if (std::none_of(entries.begin(), entries.end(), [&](const auto& e) {
        return has_model_defaults({e}, model, args.tp_size) && !e.gpu.object().empty();
      })) {
    apply_model_defaults(args, model, {}, entries, speculation_unsupported, layout_unsupported);
    return;
  }
  if (args.base_gpu_id < 0 || args.tp_size > 128 || args.base_gpu_id > 128 - args.tp_size)
    throw std::invalid_argument("model defaults: invalid TP device range");
  check(cuInit(0));
  apply_model_defaults(args, model, query_devices(args.base_gpu_id, args.tp_size), entries,
                       speculation_unsupported, layout_unsupported);
}
} // namespace qvac_grid
