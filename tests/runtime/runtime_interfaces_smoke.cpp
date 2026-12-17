#include "qvac_grid/model_executor/executable_model.h"
#include "qvac_grid/model_executor/generation_runtime.h"
#include "qvac_grid/models/qwen4_exp/qwen_generation.h"
#include "qvac_grid/model_executor/runtime_options.h"

#include <c10/cuda/CUDACachingAllocator.h>

#include <cstdlib>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>

static_assert(std::is_abstract_v<qvac_grid::GenerationRuntime>);
static_assert(std::is_same_v<qvac_grid::GenerationRequest,
                             qvac_grid::QwenGenerationRequest>);
static_assert(std::is_same_v<qvac_grid::GenerationResult,
                             qvac_grid::QwenGenerationResult>);

static_assert(std::is_abstract_v<qvac_grid::ExecutableModel>);

int main() {
  const char* configured = std::getenv("PYTORCH_CUDA_ALLOC_CONF");
  const std::string saved = configured ? configured : "";
  ::unsetenv("PYTORCH_CUDA_ALLOC_CONF");
  // Weight loading's scope: expandable segments, keeping the other settings.
  c10::CachingAllocator::setAllocatorSettings("max_split_size_mb:512");
  {
    const qvac_grid::ScopedExpandableCudaSegments expandable_segments;
    const std::string allocator_settings =
        c10::CachingAllocator::getAllocatorSettings();
    if (allocator_settings.find("max_split_size_mb:512") ==
            std::string::npos ||
        allocator_settings.find("expandable_segments:True") ==
            std::string::npos)
      return 3;
  }
  if (c10::CachingAllocator::getAllocatorSettings() !=
      "max_split_size_mb:512")
    return 4;
  // The settings string and the allocator's flag: a string without the key
  // does not turn expandable segments off by itself.
  if (c10::CachingAllocator::AcceleratorAllocatorConfig::use_expandable_segments())
    return 21;
  c10::CachingAllocator::setAllocatorSettings("");
  {
    const qvac_grid::ScopedExpandableCudaSegments expandable_segments;
    if (c10::CachingAllocator::getAllocatorSettings() !=
        "expandable_segments:True")
      return 5;
  }
  if (!c10::CachingAllocator::getAllocatorSettings().empty())
    return 6;
  if (c10::CachingAllocator::AcceleratorAllocatorConfig::use_expandable_segments())
    return 22;

  // Serving segments become expandable once startup is complete, keeping
  // the other settings; an expandable_segments choice in
  // PYTORCH_CUDA_ALLOC_CONF is left as the user set it.
  c10::CachingAllocator::setAllocatorSettings("max_split_size_mb:512");
  if (!qvac_grid::enable_serving_expandable_cuda_segments() ||
      c10::CachingAllocator::getAllocatorSettings().find("expandable_segments:True") ==
          std::string::npos ||
      c10::CachingAllocator::getAllocatorSettings().find("max_split_size_mb:512") ==
          std::string::npos)
    return 7;
  if (qvac_grid::enable_serving_expandable_cuda_segments())
    return 8;
  // CUDA graph capture allocates ordinary segments, then serving resumes
  // with expandable ones.
  const std::string serving = c10::CachingAllocator::getAllocatorSettings();
  {
    const qvac_grid::ScopedOrdinaryCudaSegments ordinary_segments;
    std::string ordinary = serving;
    ordinary.replace(ordinary.find("expandable_segments:True"),
                     std::string_view("expandable_segments:True").size(),
                     "expandable_segments:False");
    if (c10::CachingAllocator::getAllocatorSettings() != ordinary)
      return 10;
    if (c10::CachingAllocator::AcceleratorAllocatorConfig::use_expandable_segments())
      return 23;
  }
  if (c10::CachingAllocator::getAllocatorSettings() != serving)
    return 11;
  if (!c10::CachingAllocator::AcceleratorAllocatorConfig::use_expandable_segments())
    return 24;
  c10::CachingAllocator::setAllocatorSettings("");
  {
    const qvac_grid::ScopedOrdinaryCudaSegments ordinary_segments;
    if (!c10::CachingAllocator::getAllocatorSettings().empty())
      return 12;
  }
  ::setenv("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:False", 1);
  if (qvac_grid::enable_serving_expandable_cuda_segments() ||
      !c10::CachingAllocator::getAllocatorSettings().empty())
    return 9;
  {
    const qvac_grid::ScopedExpandableCudaSegments expandable_segments;
    if (!c10::CachingAllocator::getAllocatorSettings().empty())
      return 14;
  }
  c10::CachingAllocator::setAllocatorSettings("expandable_segments:True");
  ::setenv("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True", 1);
  {
    const qvac_grid::ScopedOrdinaryCudaSegments ordinary_segments;
    if (c10::CachingAllocator::getAllocatorSettings() != "expandable_segments:True")
      return 13;
  }
  c10::CachingAllocator::setAllocatorSettings("");
  if (configured) ::setenv("PYTORCH_CUDA_ALLOC_CONF", saved.c_str(), 1);
  else ::unsetenv("PYTORCH_CUDA_ALLOC_CONF");

  return 0;
}
