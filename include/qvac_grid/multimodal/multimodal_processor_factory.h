#pragma once

#include "qvac_grid/multimodal/multimodal_processor.h"
#include <ATen/Device.h>

namespace qvac_grid {
// Placement is the fast processor's resolved device, independent of the
// CPU-owned feature envelope. The model supplies its processor and IO defaults.
struct MultimodalProcessorFactoryConfig {
  // Unset resolves to cuda:ServerArgs.base_gpu_id. Component tests may
  // explicitly select CPU without changing production placement/transport.
  std::optional<at::Device> processing_device;
  std::size_t auto_cpu_workers = 2, auto_io_workers = 4;
  // Redo an image batch on CPU when CUDA preprocessing runs out of memory:
  // the frontend shares its GPU with a rank process. `model` is then also
  // built for the CPU at startup; video batches are never retried.
  bool retry_on_cpu_after_gpu_oom = false;
  std::string fingerprint;
  std::function<std::shared_ptr<const MultimodalProcessorModel>(const at::Device&)> model;
};

MultimodalProcessorOptions resolve_multimodal_processor_options(
    const ServerArgs&, const MultimodalProcessorFactoryConfig&);
at::Device resolve_fast_image_processing_device(
    const ServerArgs&, const MultimodalProcessorFactoryConfig&);
std::unique_ptr<MultimodalProcessor> make_multimodal_processor(
    const ServerArgs&, const MultimodalProcessorFactoryConfig&);
} // namespace qvac_grid
