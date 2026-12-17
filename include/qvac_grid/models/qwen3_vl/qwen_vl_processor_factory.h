#pragma once
#include "qvac_grid/multimodal/multimodal_processor.h"
#include <ATen/Device.h>
namespace qvac_grid {
std::unique_ptr<MultimodalProcessor> make_qwen_vl_processor(const ServerArgs& args);
std::unique_ptr<MultimodalProcessor> make_qwen_vl_processor_on_device(const ServerArgs&, at::Device processing_device);
}
