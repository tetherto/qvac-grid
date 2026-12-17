#include "qvac_grid/model_executor/memory_defaults.h"

#include "qvac_grid/utils/json.h"
#include "qvac_grid/model_executor/model_adapter.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <limits>
#include <regex>
#include <sstream>
#include <stdexcept>
#include <string>

namespace qvac_grid {
namespace {

void check(cudaError_t status, const char* what) {
  if (status != cudaSuccess)
    throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(status));
}

bool integrated(int device) {
  cudaDeviceProp properties{};
  check(cudaGetDeviceProperties(&properties, device), "cudaGetDeviceProperties");
  return properties.integrated != 0;
}

// Python round(x, 3).
double round3(double value) { return std::nearbyint(value * 1000.0) / 1000.0; }

}  // namespace

std::optional<VisionTowerShape> checkpoint_vision_tower_shape(
    const std::filesystem::path& model_directory) {
  std::ifstream input(model_directory / "config.json");
  if (!input)
    throw std::runtime_error("cannot read checkpoint config.json from " +
                             model_directory.string());
  std::ostringstream text;
  text << input.rdbuf();
  return checkpoint_vision_tower_shape(json::parse(text.str()));
}

std::optional<VisionTowerShape> checkpoint_vision_tower_shape(
    const json::Value& root) {
  const auto language_only = root.object().find("language_model_only");
  if (language_only != root.object().end() &&
      language_only->second.boolean())
    return std::nullopt;
  const auto found = root.object().find("vision_config");
  if (found == root.object().end() || found->second.is_null()) return std::nullopt;
  VisionTowerShape shape;
  const auto& fields = found->second.object();
  if (const auto layers = fields.find("num_hidden_layers");
      layers != fields.end())
    shape.num_hidden_layers = layers->second.integer();
  if (const auto hidden = fields.find("hidden_size"); hidden != fields.end())
    shape.hidden_size = hidden->second.integer();
  return shape;
}


double device_memory_capacity_mib(int device) {
  // get_nvgpu_memory_capacity: the minimum parseable nvidia-smi memory.total.
  if (FILE* pipe = popen("nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null", "r")) {
    std::string output;
    char buffer[256];
    while (fgets(buffer, sizeof(buffer), pipe)) output += buffer;
    const int status = pclose(pipe);
    std::optional<double> minimum;
    const std::regex number(R"(^\s*(\d+(\.\d+)?)\s*$)");
    std::size_t begin = 0;
    while (status == 0 && begin < output.size()) {
      const std::size_t end = std::min(output.find('\n', begin), output.size());
      std::smatch match;
      const std::string line = output.substr(begin, end - begin);
      if (std::regex_match(line, match, number)) {
        const double value = std::stod(match[1]);
        minimum = minimum ? std::min(*minimum, value) : value;
      }
      begin = end + 1;
    }
    if (minimum) return *minimum;
  }
  // _cuda_mem_fallback: torch.cuda.mem_get_info total.
  int previous = 0;
  check(cudaGetDevice(&previous), "cudaGetDevice");
  check(cudaSetDevice(device), "cudaSetDevice");
  std::size_t free_bytes = 0, total_bytes = 0;
  check(cudaMemGetInfo(&free_bytes, &total_bytes), "cudaMemGetInfo");
  check(cudaSetDevice(previous), "cudaSetDevice");
  return static_cast<double>(total_bytes) / (1 << 20);
}

std::int64_t available_device_memory_bytes(int device) {
  if (integrated(device)) {
    // psutil.virtual_memory().available on Linux is MemAvailable.
    std::ifstream meminfo("/proc/meminfo");
    std::string key;
    std::int64_t kib = 0;
    std::string unit;
    while (meminfo >> key >> kib >> unit)
      if (key == "MemAvailable:") return kib * 1024;
    throw std::runtime_error("MemAvailable not found in /proc/meminfo");
  }
  int previous = 0;
  check(cudaGetDevice(&previous), "cudaGetDevice");
  check(cudaSetDevice(device), "cudaSetDevice");
  std::size_t free_bytes = 0, total_bytes = 0;
  check(cudaMemGetInfo(&free_bytes, &total_bytes), "cudaMemGetInfo");
  check(cudaSetDevice(previous), "cudaSetDevice");
  return static_cast<std::int64_t>(free_bytes);
}

GpuMemoryTier gpu_memory_tier(double gpu_mem_mib, std::int64_t tp_size) {
  const double gib = 1024;
  if (gpu_mem_mib < 20 * gib) return {2048, 8};
  if (gpu_mem_mib < 35 * gib) return {4096, tp_size < 4 ? 48 : 160};
  if (gpu_mem_mib < 60 * gib) return {4096, tp_size < 4 ? 128 : 160};
  if (gpu_mem_mib < 90 * gib) return {8192, tp_size < 4 ? 256 : 512};
  if (gpu_mem_mib < 160 * gib) return {8192, tp_size < 4 ? 256 : 512};
  return {16384, 512};
}

std::int64_t rope_cache_reserve_tokens(
    std::int64_t context_length, std::int64_t steps, std::int64_t drafts) {
  if (context_length <= 0 || steps < 0 || drafts < 0)
    throw std::invalid_argument("RoPE reservation requires positive context and nonnegative speculative counts");
  // Pinned SGLANG_SPEC_EXPANSION_SAFETY_FACTOR=2,
  // SGLANG_ROPE_CACHE_SAFETY_MARGIN=256, SGLANG_ROPE_CACHE_ALIGN=128.
  const __int128 reserve = static_cast<__int128>(context_length) +
      static_cast<__int128>(steps) * drafts * 2 + 256;
  const __int128 aligned = (reserve + 127) / 128 * 128;
  if (aligned > std::numeric_limits<std::int64_t>::max())
    throw std::overflow_error("RoPE reservation exceeds int64 capacity");
  return static_cast<std::int64_t>(aligned);
}

double default_mem_fraction_static(const MemFractionInputs& inputs) {
  // reserved_mem (MiB): metadata + activation slack + parallel slack + graphs.
  double reserved = 512 + static_cast<double>(inputs.activation_tokens) * 1.5 +
                    static_cast<double>(inputs.tp_size * inputs.pp_size) / 8 * 1024;
  reserved += static_cast<double>(inputs.decode_graph_max_bs) * 2;
  if (inputs.attn_dp_size > 1) {
    // DP attention needs more padding for some operations, and much more for
    // large CUDA-graph max bs (reserve_for_graph_mb).
    const auto padded = static_cast<double>(inputs.dp_decode_graph_max_bs) *
                        static_cast<double>(inputs.attn_dp_size);
    reserved += padded * 3;
    if (inputs.dp_decode_graph_max_bs > 300) reserved += padded * 1.5;
  }
  // memory_hook.reserve_for_graph_mb: MLA's FA3 overhead is independent of
  // the number of captured prefill buckets.
  if (inputs.prefill_graph_buckets > 0)
    reserved += inputs.prefill_graph_uses_mla ? 1.5 * 1024 :
        static_cast<double>(inputs.prefill_graph_buckets) * 8;
  if (inputs.gpu_mem_mib > 60 * 1024) reserved = std::max(reserved, 10.0 * 1024);
  double fraction = round3((inputs.gpu_mem_mib - reserved) / inputs.gpu_mem_mib);
  if (inputs.vision) {
    // adjust_mem_fraction_for_vlm.
    const double complexity =
        static_cast<double>(inputs.vision->num_hidden_layers) *
        static_cast<double>(inputs.vision->hidden_size * inputs.vision->hidden_size) /
        (24.0 * 1024 * 1024);
    const double adjustment = std::clamp(1.0 - 0.1 * (complexity - 1.0), 0.8, 1.05);
    fraction *= 0.95 * adjustment;
  }
  return fraction;
}

double default_rest_memory_gib(const KvTokenBudgetInputs& inputs) {
  constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
  double rest = static_cast<double>(inputs.available_bytes) / kGiB -
                static_cast<double>(inputs.pre_model_load_available_bytes) / kGiB *
                    (1.0 - inputs.mem_fraction_static);
  if (inputs.multimodal) rest -= 100.0 / 1024.0;  // SGLANG_VLM_CACHE_SIZE_MB
  rest -= static_cast<double>(inputs.omitted_resident_bytes) / kGiB;
  return rest;
}

double profile_available_memory_gib(const KvTokenBudgetInputs& inputs) {
  const double rest = default_rest_memory_gib(inputs);
  if (rest > 0.) return rest;
  constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
  std::ostringstream message;
  message << "Loaded weights leave no GPU memory for the KV cache under "
          << "--mem-fraction-static=" << inputs.mem_fraction_static
          << ": shortfall=" << std::fixed << std::setprecision(0)
          << std::ceil(std::max(0., -rest * kGiB)) << " bytes (pre_load_free="
          << inputs.pre_model_load_available_bytes << ", post_load_free="
          << inputs.available_bytes << ", multimodal_reserve="
          << (inputs.multimodal ? 100LL * 1024 * 1024 : 0)
          << ", omitted_resident=" << inputs.omitted_resident_bytes
          << "). Increase --mem-fraction-static or reduce resident allocations.";
  throw std::runtime_error(message.str());
}

std::int64_t default_mamba_cache_size(double rest_memory_gib,
                                       std::int64_t state_bytes_per_request,
                                       double mamba_full_memory_ratio,
                                       std::int64_t draft_tokens, std::int64_t mamba_ratio) {
  constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
  const double per_req = static_cast<double>(state_bytes_per_request);
  const double budget_bytes =
      rest_memory_gib * mamba_full_memory_ratio / (1.0 + mamba_full_memory_ratio) * kGiB;
  // Python's float floor division, then int().
  if (draft_tokens > 0) {
    const double d = static_cast<double>(draft_tokens);
    return static_cast<std::int64_t>(
        std::floor((budget_bytes - per_req * (1.0 + d)) /
                   (per_req * (1.0 + d / static_cast<double>(mamba_ratio)))));
  }
  return static_cast<std::int64_t>(std::floor((budget_bytes - per_req) / per_req));
}

std::int64_t default_mamba_ratio(bool radix_cache, bool overlap_schedule) {
  if (!radix_cache) return 1;
  constexpr std::int64_t kMaxRunningRequestsRatio = 3;
  return kMaxRunningRequestsRatio + (overlap_schedule ? 2 : 1);
}

std::int64_t default_kv_token_budget(const KvTokenBudgetInputs& inputs) {
  constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
  double rest = default_rest_memory_gib(inputs);
  rest -= static_cast<double>(inputs.speculative_scratch_bytes) / kGiB;
  // _handle_max_mamba_cache: both state tensors hold max_mamba_cache_size + 1.
  rest -= static_cast<double>((inputs.recurrent_slots + 1) * inputs.recurrent_slot_bytes) / kGiB;
  const auto bytes = static_cast<std::int64_t>(rest * kGiB);
  if (bytes <= 0 || inputs.kv_cell_bytes <= 0) return 0;
  return bytes / inputs.kv_cell_bytes / inputs.page_size * inputs.page_size;
}

}  // namespace qvac_grid
