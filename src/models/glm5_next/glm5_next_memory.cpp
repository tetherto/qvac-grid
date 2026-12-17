#include "qvac_grid/models/glm5_next/glm5_next_memory.h"
#include "qvac_grid/managers/scheduler_options.h"
#include "qvac_grid/model_executor/memory_defaults.h"
#include "qvac_grid/layers/attention/dsa_layer_pattern.h"

#include <algorithm>
#include <stdexcept>

namespace qvac_grid {
namespace {
const json::Value* present(const json::Value::Object& c, const char* name) {
  const auto i = c.find(name);
  return i == c.end() || i->second.is_null() ? nullptr : &i->second;
}
}
DsaKvPoolDescriptor glm5_next_dsa_pool_descriptor(const Glm5NextConfig& config,
    std::int64_t page_size, std::int64_t tail_extra_slots, bool is_nextn) {
  DsaKvPoolDescriptor d;
  d.page_size = page_size;
  d.kv_lora_rank = config.integer("kv_lora_rank");
  d.qk_rope_head_dim = config.integer("qk_rope_head_dim");
  const auto& c = config.text_config().object();
  const auto* index_dim = present(c, "index_head_dim");
  if (!index_dim) throw std::invalid_argument("GLM DSA storage requires index_head_dim");
  d.index_head_dim = index_dim->integer();
  if (const auto i = c.find("index_kpool"); i != c.end()) d.index_kpool = i->second.integer();
  if (const auto i = c.find("index_kpool_compress"); i != c.end()) d.index_kpool_compress = i->second.boolean();
  d.tail_extra_slots = tail_extra_slots;
  // _build_hybrid_linear_kv_pool keeps one full-attention draft layer,
  // including its own index storage regardless of the target's share policy.
  d.layer_ids = is_nextn ? std::vector<std::int64_t>{0} : config.full_attention_layer_ids();
  d.skip_topk_layers = dsa_skip_topk_layers(c, d.layer_ids, is_nextn);
  // Validate the shape with temporary capacities, then return an unresolved
  // descriptor. No measured host/model capacity enters the model mapping.
  d.size = page_size; d.max_running_requests = 1;
  d.validate();
  d.size = 0; d.max_running_requests = 0;
  return d;
}
ModelMemoryLayout glm5_next_memory_layout(const Glm5NextConfig& config,
    const Glm5NextRuntimeConfig& resolved, std::int64_t tail_extra_slots) {
  ModelMemoryLayout layout;
  layout.dsa_pool = glm5_next_dsa_pool_descriptor(config, resolved.page_size, tail_extra_slots);
  layout.dsa_pool->dtype = resolved.kv_dtype == "fp8_e4m3" ? at::kFloat8_e4m3fn : at::kBFloat16;
  layout.kv_page_size = resolved.page_size;
  layout.kv_head_dim = layout.dsa_pool->kv_cache_dim();
  layout.kv_dtype = layout.dsa_pool->dtype;
  layout.defer_kv_storage = true;
  layout.replayssm_spec_cache_len = resolved.replayssm_spec_cache_len;
  const auto width = 3 * resolved.local_linear_heads * resolved.linear_head_dim;
  layout.recurrent_layers.assign(resolved.kda_layers.size(),
      RecurrentStateLayerDescriptor{width, resolved.convolution_length, at::kBFloat16,
          resolved.local_linear_heads, resolved.linear_head_dim, resolved.linear_head_dim, at::kFloat});
  return layout;
}
KvCacheConfiguratorOptions glm5_next_cache_options(const Glm5NextConfig& config,
    const Glm5NextRuntimeConfig& resolved, const ModelRuntimeContext& context, double memory) {
  const auto tier = gpu_memory_tier(memory, context.parallel.tp_size);
  // memory_hook sizes mem_fraction_static before handle_data_parallelism
  // splits chunked_prefill_size across attention-DP ranks.
  const auto requested = context.server_args &&
      context.server_args->original_chunked_prefill_size != 0
      ? context.server_args->original_chunked_prefill_size : context.chunked_prefill_size;
  const auto chunk = requested > 0 ? requested : requested < 0 ? 0 : tier.chunked_prefill_size;
  const auto max_prefill = context.max_prefill_tokens > 0 ? context.max_prefill_tokens : 16384;
  KvCacheConfiguratorOptions options;
  options.layout = glm5_next_memory_layout(config, resolved, resolved.speculative_width);
  options.speculative_num_draft_tokens = resolved.speculative_width;
  options.speculative_verify_discard_row = true;
  // NEXTN's draft DSA pool; an external DFLASH draft owns its own paged pool.
  if (resolved.speculative_width && !resolved.external_draft) {
    options.layout.draft_dsa_pool = glm5_next_dsa_pool_descriptor(
        config, resolved.page_size, resolved.speculative_width, true);
    // The draft runner shares server_args.kv_cache_dtype: its DSA pool uses
    // the target's resolved KV dtype (fp8_e4m3 on SM10x), never a BF16 default.
    options.layout.draft_dsa_pool->dtype = options.layout.dsa_pool->dtype;
    options.eagle_draft_layers = options.layout.draft_dsa_pool->layer_ids.size();
  }
  options.context_length = resolved.context_length;
  options.page_size = resolved.page_size;
  options.mem_fraction_static = context.memory_fraction_static;
  options.multimodal = true;
  if (options.mem_fraction_static == 0) {
    const auto& vision = config.vision_config().object();
    const auto integer_or = [&](const char* key, std::int64_t fallback) {
      const auto i = vision.find(key); return i == vision.end() ? fallback : i->second.integer();
    };
    MemFractionInputs fraction;
    fraction.gpu_mem_mib = memory;
    fraction.activation_tokens = std::max<std::int64_t>(chunk > 0 ? chunk : max_prefill, 2048);
    fraction.tp_size = context.parallel.tp_size;
    fraction.pp_size = context.parallel.pp_size;
    const auto graph_args = resolved_rank_server_args(context, memory);
    fraction.decode_graph_max_bs = decode_cuda_graph_reserve_bs(graph_args);
    fraction.attn_dp_size = context.parallel.attn_dp_size;
    fraction.dp_decode_graph_max_bs = graph_args.cuda_graph_max_bs;
    // reserve_for_graph_mb: MLA's fixed reserve applies whenever the prefill
    // phase is enabled, even with no capture sizes.
    fraction.prefill_graph_buckets = prefill_cuda_graph_disabled(graph_args) ? 0 :
        std::max<std::int64_t>(1, prefill_cuda_graph_bs(graph_args, true).size());
    fraction.prefill_graph_uses_mla = true;
    fraction.vision = VisionTowerShape{integer_or("num_hidden_layers", 24), integer_or("hidden_size", 1024)};
    options.mem_fraction_static = default_mem_fraction_static(fraction);
  }
  options.max_total_tokens = context.max_total_tokens;
  options.max_running_requests = context.requested_max_running_requests.value_or(
      resolved.speculative_width ? context.max_running_requests : 0);
  options.max_mamba_cache_size = context.backend.max_mamba_cache_size;
  options.attn_dp_size = context.parallel.attn_dp_size;
  // GLM's default ratio, 0.25, when none was resolved.
  options.mamba_full_memory_ratio = context.backend.mamba_full_memory_ratio > 0
      ? context.backend.mamba_full_memory_ratio : 0.25;
  options.radix_cache = context.enable_radix_cache;
  options.overlap_schedule = !context.schedule.disable_overlap_schedule;
  options.mamba_strategy = resolved.mamba_extra_buffer ? MambaCacheStrategy::ExtraBuffer : MambaCacheStrategy::NoBuffer;
  return options;
}
}  // namespace qvac_grid
