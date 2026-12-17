#include "qvac_grid/model_executor/runtime_options.h"

#include <c10/cuda/CUDACachingAllocator.h>

#include <atomic>
#include <cstdlib>
#include <exception>
#include <mutex>
#include <string>
#include <string_view>
#include <stdexcept>

namespace qvac_grid {
namespace {
std::atomic<bool> deterministic_inference_enabled{false};
std::atomic<bool> fused_hc_up_mix_enabled{false};
std::atomic<bool> fused_hc_combine_gate_enabled{false};
std::atomic<bool> split_k_qsa_decode_enabled{false};
enum class Bf16Backend { Auto, Torch, CuteDsl };
std::atomic<Bf16Backend> bf16_backend{Bf16Backend::Auto};
}  // namespace

void set_deterministic_inference(bool enabled) noexcept {
  deterministic_inference_enabled.store(enabled, std::memory_order_relaxed);
}

bool deterministic_inference() noexcept {
  return deterministic_inference_enabled.load(std::memory_order_relaxed);
}

void set_fused_hc_up_mix(bool enabled) noexcept {
  fused_hc_up_mix_enabled.store(enabled, std::memory_order_relaxed);
}

bool fused_hc_up_mix() noexcept {
  return fused_hc_up_mix_enabled.load(std::memory_order_relaxed);
}

void set_fused_hc_combine_gate(bool enabled) noexcept {
  fused_hc_combine_gate_enabled.store(enabled, std::memory_order_relaxed);
}

bool fused_hc_combine_gate() noexcept {
  return fused_hc_combine_gate_enabled.load(std::memory_order_relaxed);
}

void set_split_k_qsa_decode(bool enabled) noexcept {
  split_k_qsa_decode_enabled.store(enabled, std::memory_order_relaxed);
}

bool split_k_qsa_decode() noexcept {
  return split_k_qsa_decode_enabled.load(std::memory_order_relaxed);
}

void set_bf16_gemm_backend(std::string_view backend) {
  const auto value = backend.empty() || backend == "auto" ? Bf16Backend::Auto
      : backend == "torch" ? Bf16Backend::Torch : backend == "cutedsl" ? Bf16Backend::CuteDsl
      : throw std::invalid_argument("--bf16-gemm-backend " + std::string(backend) + " has no native implementation");
  bf16_backend.store(value, std::memory_order_relaxed);
}

std::string_view bf16_gemm_backend() noexcept {
  switch (bf16_backend.load(std::memory_order_relaxed)) {
    case Bf16Backend::Torch: return "torch";
    case Bf16Backend::CuteDsl: return "cutedsl";
    default: return "auto";
  }
}

namespace {
std::mutex fp8_backend_mutex;
std::string fp8_backend = "auto";
}  // namespace

void set_fp8_gemm_backend(std::string_view backend) {
  std::lock_guard lock(fp8_backend_mutex);
  fp8_backend = backend.empty() ? "auto" : std::string(backend);
}

std::string fp8_gemm_backend() {
  std::lock_guard lock(fp8_backend_mutex);
  return fp8_backend;
}

namespace {

std::string with_expandable_segments(std::string settings, bool enable = true) {
  constexpr std::string_view key = "expandable_segments";
  const char* value = enable ? "True" : "False";
  const std::size_t key_begin = settings.find(key);
  if (key_begin == std::string::npos) {
    if (!enable)
      return settings;  // ordinary segments are the default
    if (!settings.empty())
      settings.push_back(',');
    settings += "expandable_segments:True";
    return settings;
  }
  const std::size_t colon = settings.find(':', key_begin + key.size());
  if (colon == std::string::npos)
    std::terminate();
  const std::size_t value_end = settings.find(',', colon + 1);
  settings.replace(colon + 1,
                   value_end == std::string::npos
                       ? std::string::npos
                       : value_end - colon - 1,
                   value);
  return settings;
}

// setAllocatorSettings only changes the keys its string names, so restoring
// a string without expandable_segments leaves the flag as the scope set it.
// Set the flag explicitly first, then the settings string itself.
void set_allocator_settings(const std::string& settings, bool expandable) {
  if (c10::CachingAllocator::AcceleratorAllocatorConfig::use_expandable_segments() != expandable)
    c10::CachingAllocator::setAllocatorSettings(
        expandable ? "expandable_segments:True" : "expandable_segments:False");
  c10::CachingAllocator::setAllocatorSettings(settings);
}

bool expandable_segments_enabled() {
  return c10::CachingAllocator::AcceleratorAllocatorConfig::use_expandable_segments();
}

bool environment_names_expandable_segments() {
  const char* configured = std::getenv("PYTORCH_CUDA_ALLOC_CONF");
  return configured &&
         std::string_view(configured).find("expandable_segments") != std::string_view::npos;
}

}  // namespace

bool enable_serving_expandable_cuda_segments() {
  if (c10::cuda::CUDACachingAllocator::get() != nullptr &&
      c10::cuda::CUDACachingAllocator::get()->initialized())
    c10::cuda::CUDACachingAllocator::emptyCache();
  if (environment_names_expandable_segments()) return false;
  const std::string previous = c10::CachingAllocator::getAllocatorSettings();
  const std::string enabled = with_expandable_segments(previous);
  if (enabled == previous && expandable_segments_enabled()) return false;
  set_allocator_settings(enabled, true);
  return true;
}

ScopedOrdinaryCudaSegments::ScopedOrdinaryCudaSegments()
    : previous_settings_(c10::CachingAllocator::getAllocatorSettings()),
      previous_expandable_(expandable_segments_enabled()) {
  if (environment_names_expandable_segments()) return;
  const std::string ordinary = with_expandable_segments(previous_settings_, false);
  changed_ = ordinary != previous_settings_ || previous_expandable_;
  if (changed_)
    set_allocator_settings(ordinary, false);
}

ScopedOrdinaryCudaSegments::~ScopedOrdinaryCudaSegments() noexcept {
  if (!changed_)
    return;
  try {
    set_allocator_settings(previous_settings_, previous_expandable_);
  } catch (...) {
    std::terminate();
  }
}

ScopedExpandableCudaSegments::ScopedExpandableCudaSegments()
    : previous_settings_(c10::CachingAllocator::getAllocatorSettings()),
      previous_expandable_(expandable_segments_enabled()) {
  if (environment_names_expandable_segments()) return;
  const std::string enabled = with_expandable_segments(previous_settings_);
  changed_ = enabled != previous_settings_ || !previous_expandable_;
  if (changed_)
    set_allocator_settings(enabled, true);
}

ScopedExpandableCudaSegments::~ScopedExpandableCudaSegments() noexcept {
  if (!changed_)
    return;
  try {
    set_allocator_settings(previous_settings_, previous_expandable_);
  } catch (...) {
    std::terminate();
  }
}

}  // namespace qvac_grid
