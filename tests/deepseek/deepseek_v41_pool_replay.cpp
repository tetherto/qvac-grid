#include "qvac_grid/models/deepseek_v41/deepseek_v41_pool_layout.h"
#include "qvac_grid/entrypoints/http_json.h"
#include <algorithm>
#include <iostream>
using namespace qvac_grid;
using V = json::Value;
// Shared DSV4PoolConfigurator with V4.1 (ratio 0/1/2) geometry, one JSON case per line.
int main() {
  for (std::string line; std::getline(std::cin,line);) {
    try {
      const auto v=json::parse(line);
      DeepseekV41PoolOptions o;
      for (const auto& n:v.at("ratios").array()) o.compress_ratios.push_back(n.integer());
      for (const auto& n:v.at("sources").array()) o.kv_source_layer_ids.push_back(n.integer());
      o.page_size=v.at("page").integer(); o.index_page_size=v.at("index_page").integer();
      o.head_dim=v.at("head").integer(); o.rope_dim=v.at("rope").integer();
      o.index_head_dim=v.at("index").integer(); o.window=v.at("window").integer();
      o.disaggregation_decode=v.at("decode").boolean();
      o.disaggregation_decode_extra_slots=v.at("extra").integer();
      auto s=deepseek_v41_pool_geometry(o);
      if (v.object().contains("target_layers")) s.end_layer=v.at("target_layers").integer();
      s.context_length=v.at("context").integer();
      s.swa_eviction_interval=v.at("eviction").integer();
      s.attn_dp_size=v.at("dp").integer();
      const auto draft=v.object().contains("draft")?v.at("draft").integer():0;
      if(draft) {
        s.speculative=true;s.speculative_num_steps=s.speculative_eagle_topk=1;
        s.speculative_num_draft_tokens=s.alloc_len_per_decode=draft;
      }
      if (!v.at("requests").is_null()) s.max_running_requests=v.at("requests").integer();
      if (!v.at("chunk").is_null()) s.chunked_prefill_size=v.at("chunk").integer();
      if (!v.at("tails").is_null()) s.swa_prefix_tails=v.at("tails").integer();
      if (!v.at("ratio").is_null()) s.swa_full_tokens_ratio=v.at("ratio").number();
      s.disable_radix_cache=v.at("no_radix").boolean();
      s.disable_overlap_schedule=v.at("no_overlap").boolean();
      const DSV4PoolConfigurator cfg(std::move(s));
      const auto available=v.at("available").integer();
      auto r=cfg.calculate_pool_sizes(available);
      if (!v.at("limit").is_null())
        r=cfg.calculate_pool_sizes_from_max_tokens(std::min(v.at("limit").integer(),r.max_total_num_tokens));
      const auto requests=cfg.resolve_max_running_requests_per_worker(available);
      std::cout << http_json::serialize_json(V(V::Object{
        {"full",V(r.max_total_num_tokens)},{"swa",V(r.swa_max_total_num_tokens)},
        {"requests",V(requests)},{"rows",V(cfg.c2_state_rows(requests))},
        {"cap",V(cfg.swa_cap_tokens().has_value())},{"full_bytes",V(cfg.bytes_per_full_token())},
        {"swa_bytes",V(cfg.bytes_per_swa_token())},
        {"fixed",V(static_cast<double>(cfg.c2_state_fixed_bytes(requests))+cfg.swa_fixed_bytes())},
        {"padding",V(cfg.low_ratio_kv_padding_bytes(r.max_total_num_tokens))}})) << std::endl;
    } catch (const std::exception& e) {
      std::cout << http_json::serialize_json(V(V::Object{{"error",V(std::string(e.what()))}})) << std::endl;
    }
  }
}
