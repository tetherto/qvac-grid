#include "qvac_grid/mem_cache/mamba_radix_cache_strategy.h"

#include <stdexcept>

namespace qvac_grid {

std::string_view MambaRadixCacheResolution::strategy_name() const noexcept {
  switch (strategy) {
    case MambaCacheStrategy::NoBuffer: return "no_buffer";
    case MambaCacheStrategy::ExtraBuffer: return "extra_buffer";
    case MambaCacheStrategy::ExtraBufferLazy: return "extra_buffer_lazy";
  }
  return "no_buffer";
}

std::string requested_mamba_radix_cache_strategy(std::string_view radix_cache_strategy,
                                                 std::string_view scheduler_strategy) {
  if (radix_cache_strategy == "auto") radix_cache_strategy = {};
  if (scheduler_strategy == "auto") scheduler_strategy = {};
  if (!radix_cache_strategy.empty() && !scheduler_strategy.empty() &&
      radix_cache_strategy != scheduler_strategy)
    throw std::invalid_argument("--mamba-radix-cache-strategy " + std::string(radix_cache_strategy) +
                                " conflicts with --mamba-scheduler-strategy " +
                                std::string(scheduler_strategy));
  const auto value = radix_cache_strategy.empty() ? scheduler_strategy : radix_cache_strategy;
  return value.empty() ? "auto" : std::string(value);
}

MambaRadixCacheResolution resolve_mamba_radix_cache(const MambaRadixCacheRequest& request) {
  const std::string_view strategy = request.strategy.empty() ? "auto" : request.strategy;
  if (strategy != "auto" && strategy != "no_buffer" && strategy != "extra_buffer" &&
      strategy != "extra_buffer_lazy")
    throw std::invalid_argument("--mamba-radix-cache-strategy " + std::string(strategy) +
                                " is not one of auto, no_buffer, extra_buffer, extra_buffer_lazy");
  MambaRadixCacheResolution result;
  result.disable_overlap_schedule = request.disable_overlap_schedule;
  // mamba_extra_buffer_of is false without the radix cache, and resolution
  // and validation are skipped.
  if (request.disable_radix_cache) return result;
  result.uses_mamba_radix_cache = true;
  // supports_mamba_cache_extra_buffer: the architecture and the triton
  // linear-attention backend.
  const bool supports_extra_buffer =
      request.model.supports_extra_buffer &&
      (request.linear_attn_backend.empty() || request.linear_attn_backend == "triton");
  const bool paged = request.model.page_size > 1;
  if (strategy == "auto") {
    if ((!request.disable_overlap_schedule || paged) && supports_extra_buffer) {
      result.strategy = MambaCacheStrategy::ExtraBuffer;
    } else {
      result.strategy = MambaCacheStrategy::NoBuffer;
      result.disable_overlap_schedule = true;
    }
  } else if (strategy == "no_buffer") {
    result.strategy = MambaCacheStrategy::NoBuffer;
  } else {
    result.strategy = strategy == "extra_buffer" ? MambaCacheStrategy::ExtraBuffer
                                                 : MambaCacheStrategy::ExtraBufferLazy;
  }
  if (result.extra_buffer()) {
    // validate_mamba_extra_buffer.
    if (!supports_extra_buffer)
      throw std::invalid_argument(
          "--mamba-radix-cache-strategy " + std::string(result.strategy_name()) +
          " is not supported for this model and --linear-attn-backend; use no_buffer");
    if (result.strategy == MambaCacheStrategy::ExtraBufferLazy)
      throw std::invalid_argument(
          "--mamba-radix-cache-strategy extra_buffer_lazy is not implemented by the native "
          "runtime; use extra_buffer");
  } else {
    // validate_mamba_no_buffer.
    if (paged)
      throw std::invalid_argument("--mamba-radix-cache-strategy no_buffer only supports page size 1, got " +
                                  std::to_string(request.model.page_size));
    if (!result.disable_overlap_schedule)
      throw std::invalid_argument(
          "--mamba-radix-cache-strategy no_buffer does not support overlap scheduling; "
          "pass --disable-overlap-schedule");
  }
  return result;
}

MambaCacheStrategy resolved_mamba_cache_strategy(std::string_view radix_cache_strategy,
                                                 std::string_view scheduler_strategy,
                                                 bool disable_radix_cache) {
  if (disable_radix_cache) return MambaCacheStrategy::NoBuffer;
  const auto strategy =
      requested_mamba_radix_cache_strategy(radix_cache_strategy, scheduler_strategy);
  if (strategy == "no_buffer") return MambaCacheStrategy::NoBuffer;
  if (strategy == "extra_buffer") return MambaCacheStrategy::ExtraBuffer;
  if (strategy == "extra_buffer_lazy")
    throw std::invalid_argument(
        "--mamba-radix-cache-strategy extra_buffer_lazy is not implemented by the native runtime");
  throw std::logic_error("--mamba-radix-cache-strategy " + strategy +
                         " reached the model unresolved (resolve_server_args resolves it)");
}

}  // namespace qvac_grid
