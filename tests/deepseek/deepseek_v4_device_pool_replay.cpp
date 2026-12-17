#include "qvac_grid/models/deepseek_v4/deepseek_v4_kv_pool.h"
#include "qvac_grid/models/deepseek_v41/deepseek_v41_kv_pool.h"
#include "qvac_grid/entrypoints/http_json.h"
#include <ATen/Parallel.h>
#include <iostream>
#include <limits>

using namespace qvac_grid;
using V = json::Value;
using I = std::int64_t;
namespace {
V ints(at::IntArrayRef values) {
  V::Array out;
  for (auto v : values) out.emplace_back(v);
  return V(std::move(out));
}
void check(bool ok, const char* message) {
  if (!ok) throw std::runtime_error(message);
}
// Minimal valid model metadata; physical storage still uses the production
// pool and its existing layout validation, not a descriptor-only fixture.
DeepseekV4ModelConfig config(const V& value) {
  DeepseekV4ModelConfig c;
  c.model_type = "deepseek_v4"; c.architectures = {"DeepseekV4ForCausalLM"};
  c.torch_dtype = "bfloat16"; c.hidden_act = "silu"; c.expert_dtype = "fp4";
  c.quant_method = "fp8"; c.quant_format = "e4m3"; c.quant_scale_format = "ue8m0";
  c.vocab_size = c.hidden_size = c.num_attention_heads = c.hc_mult = 1;
  c.hc_sinkhorn_iters = c.num_experts_per_tok = c.n_group = c.topk_group = 1;
  c.n_routed_experts = c.moe_intermediate_size = 1;
  c.routed_scaling_factor = c.swiglu_limit = 1;
  c.head_dim = 512; c.qk_rope_head_dim = 64; c.index_head_dim = 128;
  c.norm_topk_prob = true; c.weight_block_size = {128, 128};
  c.dspark_target_layer_ids = {0}; c.dspark_block_size = c.dspark_markov_rank = 1;
  c.sliding_window = 128;
  for (const auto& v : value.at("ratios").array()) c.compress_ratios.push_back(v.integer());
  c.num_hidden_layers = c.compress_ratios.size();
  c.num_hash_layers = 1;
  c.compress_ratios.push_back(0);  // Separate draft SWA must not appear.
  return c;
}
std::vector<DevicePoolInfo> low_ratio_infos(const V& v) {
  DeepseekV41PoolOptions o;
  for (const auto& r : v.at("ratios").array()) o.compress_ratios.push_back(r.integer());
  for (const auto& l : v.at("sources").array()) o.kv_source_layer_ids.push_back(l.integer());
  o.page_size = v.at("page").integer();
  o.index_page_size = v.at("index_page").integer();
  o.head_dim = v.at("head").integer();
  o.rope_dim = v.at("rope").integer();
  o.index_head_dim = v.at("index").integer();
  o.speculative_num_draft_tokens = v.at("draft").integer();
  const auto ring = get_compress_state_ring_size(2, o.speculative_num_draft_tokens);
  const auto requests = v.at("requests").integer();
  const auto rows = ((requests + 1) * ring + ring + 2) / 2 * 2;
  DeepseekV41KvPool pool(o, {v.at("full").integer(), v.at("swa").integer(), requests, rows}, at::kCPU);
  const auto bytes = pool.allocated_bytes();
  auto infos = pool.get_device_pool_infos();
  check(bytes == pool.allocated_bytes(), "descriptor changed pool allocation");
  for (const auto& info : infos) {
    info.validate();
    const auto& p = std::get<PagedBufferInfo>(info.buffer_info);
    for (std::size_t n = 0; n < info.layer_ids.size(); ++n) {
      const auto layer = info.layer_ids[n];
      const auto& original = info.pool_name == "swa" ? pool.swa_buffer(layer) :
          info.pool_name.ends_with("_indexer") ? pool.indexer_buffer(layer) :
          pool.compressed_buffer(layer);
      check(p.buffers[n].data_ptr() == original.data_ptr(), "page view copied storage");
      if (info.pool_name != "swa")
        check(pool.source_layer_of(layer) == layer, "reader duplicated owner descriptor");
      p.buffers[n].fill_(37);
    }
  }
  for (I layer = 0; layer < o.compress_ratios.size(); ++layer) {
    if (!o.compress_ratios[layer]) continue;
    check(pool.compressed_buffer(layer).flatten()[0].item<int>() == 37, "reader lost KV alias");
    check(pool.indexer_buffer(layer).flatten()[0].item<int>() == 37, "reader lost index alias");
    if (o.compress_ratios[layer] == 2 && pool.source_layer_of(layer) == layer) {
      const auto& state = pool.pair_state(layer);
      check(state.narrow(1, 0, o.head_dim).count_nonzero().item<I>() == 0 &&
                state.narrow(1, o.head_dim, o.head_dim).eq(-std::numeric_limits<float>::infinity()).all().item<bool>(),
            "descriptor modified request-private pending-pair state");
    }
  }
  return infos;
}
}
int main(int argc, char** argv) {
  at::set_num_threads(1);
  const bool low_ratio = argc == 2 && std::string(argv[1]) == "--low-ratio";
  for (std::string line; std::getline(std::cin, line);) try {
    const auto v = json::parse(line);
    std::vector<DevicePoolInfo> infos;
    if (low_ratio) infos = low_ratio_infos(v);
    else {
      const DeepseekV4PoolSizes sizes{256, v.at("swa").integer(),
          v.at("c4").integer(), v.at("c128").integer(),
          v.at("rows").integer(), 128};
      DeepseekV4KvPool pool(config(v), sizes, v.at("draft").integer(), at::kCPU);
      const auto bytes = pool.allocated_bytes();
      infos = pool.get_device_pool_infos();
      check(bytes == pool.allocated_bytes(), "descriptor changed pool allocation");
      for (const auto& info : infos) {
        info.validate();
        if (const auto* p = std::get_if<PagedBufferInfo>(&info.buffer_info)) {
          for (std::size_t n = 0; n < info.layer_ids.size(); ++n) {
            const auto layer = info.layer_ids[n];
            const auto& original = info.pool_name == "swa" ? pool.swa_buffer(layer) :
                info.pool_name == "deepseek_v4_c4_indexer" ? pool.indexer_buffer(layer) :
                pool.compressed_buffer(layer);
            check(p->buffers[n].data_ptr() == original.data_ptr(), "page view copied storage");
            p->buffers[n].fill_(37);
          }
        } else {
          const auto& checkpoint = std::get<CheckpointBufferInfo>(info.buffer_info);
          for (std::size_t n = 0; n < info.layer_ids.size(); ++n) {
            const auto& original = info.pool_name == "deepseek_v4_c4_state" ?
                pool.attention_state_buffer(info.layer_ids[n]) : pool.indexer_state_buffer(info.layer_ids[n]);
            const auto& state = checkpoint.states[n];
            check(state.pages.data_ptr() == original.data_ptr(), "state view copied storage");
            check(state.pages.size(0) == original.size(0) / state.ring_size, "incomplete ring exposed");
            const auto usable = state.pages.size(0) * state.ring_size;
            const auto tail = original.narrow(0, usable, original.size(0) - usable).clone();
            state.pages.fill_(37);
            check(at::equal(tail, original.narrow(0, usable, original.size(0) - usable)),
                  "checkpoint write changed incomplete ring");
          }
        }
      }
      for (I layer = 0; layer < pool.layout().target_layers.size(); ++layer)
        if (pool.layout().target_layers[layer].compression_ratio == 128)
          check(pool.attention_state_buffer(layer)[0][0].item<float>() == 0,
                "checkpoint modified request-private state");
      check(pool.dspark_swa_buffer(0).count_nonzero().item<I>() == 0, "target descriptor included draft");
    }
    V::Array out;
    for (const auto& info : infos) {
      V::Object entry{{"name", V(info.pool_name)}, {"anchor", V(info.indices_from_pool)},
                      {"layers", ints(info.layer_ids)}};
      V::Array views;
      const auto describe = [&](const at::Tensor& t) {
        check(t.flatten()[0].item<int>() == 37, "descriptor did not retain storage");
        return V(V::Object{{"shape", ints(t.sizes())}, {"stride", ints(t.strides())}});
      };
      if (const auto* p = std::get_if<PagedBufferInfo>(&info.buffer_info)) {
        entry.emplace("bytes", V(p->page_bytes)); entry.emplace("slots", V(p->page_slots));
        entry.emplace("layout", V(p->layout));
        for (const auto& t : p->buffers) views.push_back(describe(t));
      } else {
        for (const auto& s : std::get<CheckpointBufferInfo>(info.buffer_info).states) {
          check(s.dtype == at::kFloat, "checkpoint lost native dtype");
          auto item = describe(s.pages).object();
          item.emplace("ring", V(s.ring_size)); views.emplace_back(std::move(item));
        }
      }
      entry.emplace("views", V(std::move(views))); out.emplace_back(std::move(entry));
    }
    std::cout << http_json::serialize_json(V(std::move(out))) << std::endl;
  } catch (const std::exception& e) {
    std::cout << http_json::serialize_json(V(V::Object{{"error", V(std::string(e.what()))}})) << std::endl;
  }
}
