#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>

#include "qvac_grid/mem_cache/kv_cache_configurator.h"

namespace {

constexpr std::int64_t kGiB = std::int64_t{1} << 30;

void require(bool condition, const char* message) {
  if (!condition) throw std::runtime_error(message);
}

struct Case {
  const char* name;
  qvac_grid::KvCacheConfiguratorOptions options;
  qvac_grid::KvCacheMemoryProfile profile;
};

qvac_grid::AttentionKvLayerDescriptor attention(std::int64_t heads,
                                                std::int64_t dim,
                                                at::ScalarType dtype,
                                                std::int64_t qsa_heads = 0,
                                                std::int64_t qsa_dim = 0,
                                                std::int64_t qsa_ratio = 0) {
  return {heads, dim, dim, dtype, qsa_heads, qsa_dim, qsa_ratio};
}

qvac_grid::RecurrentStateLayerDescriptor recurrent(
    std::int64_t width, std::int64_t length, at::ScalarType conv_dtype,
    std::int64_t heads, std::int64_t value_dim, std::int64_t key_dim,
    at::ScalarType state_dtype) {
  return {width, length, conv_dtype, heads, value_dim, key_dim, state_dtype};
}

std::vector<Case> cases() {
  std::vector<Case> result;
  for (const std::int64_t tp : {1, 2}) {
    // Exact probe bytes measured with SGLang on an H100 (Qwen3.8-27B), not
    // rounded GB log values.
    qvac_grid::KvCacheConfiguratorOptions options;
    options.layout.attention_layers.assign(16, attention(4 / tp, 256, at::kBFloat16));
    options.layout.recurrent_layers.assign(
        48, recurrent(10240 / tp, 3, at::kBFloat16, 48 / tp, 128, 128, at::kFloat));
    options.context_length = 16384;
    options.page_size = 1;
    options.mem_fraction_static = tp == 1 ? 0.7731040625 : 0.77125453125;
    options.multimodal = true;
    options.max_running_requests = 8;
    result.push_back({tp == 1 ? "qwen35_tp1_h100" : "qwen35_tp2_h100",
                      std::move(options),
                      tp == 1 ? qvac_grid::KvCacheMemoryProfile{84365803520LL, 29456007168LL}
                              : qvac_grid::KvCacheMemoryProfile{83308838912LL, 55800496128LL}});
  }
  {
    qvac_grid::KvCacheConfiguratorOptions options;
    options.layout.attention_layers.assign(4, attention(2, 128, at::kBFloat16));
    options.layout.recurrent_layers.assign(
        3, recurrent(64, 3, at::kBFloat16, 4, 8, 16, at::kFloat));
    options.context_length = 32768;
    options.page_size = 64;
    options.mem_fraction_static = 0.8;
    options.max_total_tokens = 1'000'003;
    options.max_running_requests = 16;
    result.push_back({"plain", std::move(options), {80 * kGiB, 60 * kGiB}});
  }
  {
    qvac_grid::KvCacheConfiguratorOptions options;
    options.layout.attention_layers.assign(
        8, attention(1, 128, at::kBFloat16, 1, 128, 4));
    options.layout.recurrent_layers.assign(
        2, recurrent(32, 3, at::kBFloat16, 2, 16, 16, at::kFloat));
    options.context_length = 16384;
    options.page_size = 16;
    options.mem_fraction_static = 0.8;
    options.max_total_tokens = 123'457;
    options.max_running_requests = 12;
    options.eagle_draft_layers = 1;
    options.speculative_num_draft_tokens = 4;
    result.push_back({"qsa_eagle", std::move(options), {10 * kGiB, 8 * kGiB}});
  }
  {
    qvac_grid::KvCacheConfiguratorOptions options;
    options.layout.attention_layers.assign(
        6, attention(4, 64, at::kFloat8_e4m3fn));
    options.layout.recurrent_layers.assign(
        5, recurrent(48, 2, at::kBFloat16, 2, 8, 8, at::kFloat));
    options.context_length = 8192;
    options.page_size = 1;
    options.mem_fraction_static = 0.75;
    options.max_running_requests = 10;
    options.radix_cache = false;
    options.eagle_draft_layers = 2;
    options.speculative_num_draft_tokens = 3;
    result.push_back(
        {"no_radix_requests", std::move(options), {12 * kGiB, 9 * kGiB}});
  }
  {
    qvac_grid::KvCacheConfiguratorOptions options;
    options.layout.attention_layers.assign(
        6, attention(4, 64, at::kFloat8_e4m3fn));
    options.layout.recurrent_layers.assign(
        5, recurrent(48, 2, at::kBFloat16, 2, 8, 8, at::kFloat));
    options.context_length = 8192;
    options.page_size = 1;
    options.mem_fraction_static = 0.75;
    options.max_running_requests = 10;
    options.max_mamba_cache_size = 40;
    options.eagle_draft_layers = 2;
    options.speculative_num_draft_tokens = 3;
    result.push_back(
        {"explicit_mamba", std::move(options), {12 * kGiB, 9 * kGiB}});
  }
  {
    // Exact profile bytes measured with SGLang on the RTX 5090 host
    // (nvidia/Qwen3.8-27B-NVFP4 TP2, FP8 KV, NEXTN 3/1/4 without a draft
    // path, --mem-fraction-static 0.85 --max-running-requests 32
    // --disable-radix-cache). The MTP layer is not priced in the cell.
    // Upstream holds 62,862 tokens (KV budget 1,029,937,561 bytes); QVAC Grid
    // reserves no speculative padding row (4 x 76,972,032 bytes more).
    qvac_grid::KvCacheConfiguratorOptions options;
    options.layout.attention_layers.assign(16, attention(2, 256, at::kFloat8_e4m3fn));
    options.layout.recurrent_layers.assign(
        48, recurrent(5120, 3, at::kBFloat16, 24, 128, 128, at::kFloat));
    options.context_length = 262144;
    options.page_size = 1;
    options.mem_fraction_static = 0.85;
    options.multimodal = true;
    options.max_running_requests = 32;
    options.radix_cache = false;
    options.speculative_num_draft_tokens = 4;
    result.push_back({"qwen35_nextn_fp8_tp2_rtx5090", std::move(options),
                      {32735625216LL, 18745524224LL}});
  }
  return result;
}

void emit(const Case& test, const qvac_grid::KvCacheConfiguration& value) {
  std::cout << "{\"case\":\"" << test.name << "\""
            << ",\"kv_cell_bytes\":" << value.kv_cell_bytes
            << ",\"recurrent_slot_bytes\":" << value.recurrent_slot_bytes
            << ",\"mamba_ratio\":" << value.mamba_ratio
            << ",\"max_mamba_cache_size\":" << value.max_mamba_cache_size
            << ",\"speculative_scratch_bytes\":"
            << value.speculative_scratch_bytes
            << ",\"available_pool_bytes\":" << value.available_pool_bytes
            << ",\"profiled_token_capacity\":" << value.profiled_token_capacity
            << ",\"max_total_tokens\":" << value.max_total_tokens
            << ",\"max_running_requests\":" << value.max_running_requests
            << "}\n";
}

}  // namespace

int main(int argc, char** argv) {
  try {
    const bool emit_results =
        argc == 2 && std::string_view(argv[1]) == "--emit";
    if (argc > 1 && !emit_results) return 2;
    auto tests = cases();
    for (const auto& test : tests) {
      const auto value =
          qvac_grid::KVCacheConfigurator(test.options).configure(test.profile);
      require(value.kv_cell_bytes > 0 && value.recurrent_slot_bytes > 0,
              "descriptor byte sizes were not resolved");
      require(value.max_total_tokens > 0 && value.max_running_requests > 0 &&
                  value.max_mamba_cache_size > 0,
              "pool capacities were not resolved");
      if (std::string_view(test.name) == "qwen35_tp1_h100")
        require(value.kv_cell_bytes == 65536 &&
                    value.recurrent_slot_bytes == 153944064 &&
                    value.max_total_tokens == 82956 &&
                    value.max_mamba_cache_size == 30 &&
                    value.max_running_requests == 6,
                "measured Qwen3.5 pool capacities differ");
      if (std::string_view(test.name) == "qwen35_tp2_h100")
        require(value.kv_cell_bytes == 32768 &&
                    value.recurrent_slot_bytes == 76972032 &&
                    value.max_total_tokens == 589612 &&
                    value.max_mamba_cache_size == 224 &&
                    value.max_running_requests == 8,
                "measured TP2 Qwen3.5 pool capacities differ");
      if (std::string_view(test.name) == "qwen35_nextn_fp8_tp2_rtx5090")
        require(value.kv_cell_bytes == 16384 &&
                    value.speculative_scratch_bytes == 76972032LL * 32 * 4 &&
                    value.available_pool_bytes == 1029937561 + 76972032LL * 4 &&
                    value.max_total_tokens == 81654 &&
                    value.max_mamba_cache_size == 32 &&
                    value.max_running_requests == 32,
                "measured Qwen3.5 NEXTN FP8 pool capacities differ");
      if (emit_results) emit(test, value);
    }
    // resolve_max_num_reqs: server-wide request and state-slot limits are
    // split per attention-DP worker (floor division, requests at least 1);
    // automatic sizing is per rank already.
    const auto sized = [](const Case& test, std::int64_t dp) {
      auto options = test.options;
      options.attn_dp_size = dp;
      return qvac_grid::KVCacheConfigurator(options).configure(test.profile);
    };
    const auto& plain = tests.at(2);
    const auto& no_radix = tests.at(4);
    const auto& explicit_mamba = tests.at(5);
    {
      const auto single = sized(explicit_mamba, 1), dp4 = sized(explicit_mamba, 4);
      require(single.max_mamba_cache_size == 40 && single.max_running_requests == 8 &&
                  dp4.max_mamba_cache_size == 10 && dp4.max_running_requests == 2 &&
                  dp4.speculative_scratch_bytes == dp4.recurrent_slot_bytes * 2 * 3,
              "explicit DP state slots/requests must be per worker");
      const auto no_radix4 = sized(no_radix, 4);
      require(no_radix4.max_mamba_cache_size == 2 && no_radix4.max_running_requests == 2,
              "no-radix DP state slots follow per-worker requests");
      const auto plain1 = sized(plain, 1), plain2 = sized(plain, 2);
      require(plain2.max_mamba_cache_size == plain1.max_mamba_cache_size &&
                  plain2.max_total_tokens == plain1.max_total_tokens &&
                  plain2.max_running_requests ==
                      std::min<std::size_t>({8, static_cast<std::size_t>(plain2.max_total_tokens / 2),
                          static_cast<std::size_t>(plain2.max_mamba_cache_size / plain2.mamba_ratio)}),
              "automatic DP sizing is per rank; only explicit requests split");
      bool rejected = false;
      auto too_small = explicit_mamba;
      too_small.options.max_mamba_cache_size = 3;
      try { (void)sized(too_small, 4); } catch (const std::runtime_error&) { rejected = true; }
      require(rejected, "fewer state slots than DP workers must reject");
      rejected = false;
      try { (void)sized(plain, 0); } catch (const std::invalid_argument&) { rejected = true; }
      require(rejected, "nonpositive attention DP size must reject");
      // Verify rows round up to the attention-TP request alignment.
      auto aligned = explicit_mamba;
      aligned.options.speculative_verify_row_alignment = 4;
      require(sized(aligned, 4).speculative_scratch_bytes == dp4.recurrent_slot_bytes * 4 * 3,
              "speculative verify rows round up to their alignment");
      aligned.options.speculative_verify_discard_row = true;
      require(sized(aligned, 4).speculative_scratch_bytes == dp4.recurrent_slot_bytes * 5 * 3,
              "a dedicated discard row follows the aligned live rows");
    }
    {
      // The lossless GDN tuple verify charges each verify row its real
      // scratch: deduplicated convolution windows plus FP32 (u, k, g) per step.
      qvac_grid::ModelMemoryLayout tuple_layout;
      tuple_layout.recurrent_layers.assign(
          2, recurrent(64, 3, at::kBFloat16, 4, 8, 16, at::kFloat));
      tuple_layout.recurrent_layers.push_back(
          recurrent(10, 6, at::kBFloat16, 0, 0, 0, at::kBFloat16));
      require(qvac_grid::KVCacheConfigurator::compute_verify_tuple_bytes_per_request(
                  tuple_layout, 4) ==
                  2 * (64 * (4 + 3 - 1) * 2 + 4 * (8 + 16 + 1) * 4 * 4) + 10 * (4 + 6 - 1) * 2,
              "verify tuple bytes must mirror the pool's allocation");
      // Fixed slots (no radix cache, a request limit): the freed snapshot
      // scratch becomes KV cache, the slots stay.
      const auto& fixed = tests.at(6);
      const auto snapshot = sized(fixed, 1);
      auto tuple_case = fixed;
      tuple_case.options.layout.speculative_verify_tuples = true;
      const auto tuples = sized(tuple_case, 1);
      const std::int64_t row = qvac_grid::KVCacheConfigurator::compute_verify_tuple_bytes_per_request(
          tuple_case.options.layout, 4);
      require(row == 48 * (5120 * (4 + 2) * 2 + 24 * (128 + 128 + 1) * 4 * 4) &&
                  tuples.speculative_scratch_bytes == row * 32 &&
                  tuples.max_mamba_cache_size == snapshot.max_mamba_cache_size &&
                  tuples.max_running_requests == snapshot.max_running_requests &&
                  std::abs(tuples.available_pool_bytes - (snapshot.available_pool_bytes +
                      snapshot.speculative_scratch_bytes - row * 32)) <= 1,
              "fixed-slot tuple sizing must return the freed scratch to the KV cache");
      // Automatic slots (radix cache): the joint solve is unchanged, the freed
      // scratch buys slots while they cap the running requests, and the KV
      // cache does not shrink.
      const auto& automatic = tests.at(3);
      const auto auto_snapshot = sized(automatic, 1);
      auto auto_case = automatic;
      auto_case.options.layout.speculative_verify_tuples = true;
      const auto auto_tuples = sized(auto_case, 1);
      require(auto_tuples.max_mamba_cache_size == auto_snapshot.max_mamba_cache_size &&
                  auto_tuples.max_running_requests == auto_snapshot.max_running_requests &&
                  auto_tuples.available_pool_bytes > auto_snapshot.available_pool_bytes,
              "automatic tuple sizing with uncapped requests must grow only the KV cache");
      // A state budget that caps the running requests below the limit.
      auto capped_case = automatic;
      capped_case.options.mamba_full_memory_ratio = 0.00005;
      const auto capped_snapshot = sized(capped_case, 1);
      capped_case.options.layout.speculative_verify_tuples = true;
      const auto capped_tuples = sized(capped_case, 1);
      require(capped_snapshot.max_running_requests < 12 &&
                  capped_tuples.max_mamba_cache_size > capped_snapshot.max_mamba_cache_size &&
                  capped_tuples.max_running_requests > capped_snapshot.max_running_requests &&
                  capped_tuples.max_running_requests <= 12 &&
                  capped_tuples.available_pool_bytes >= capped_snapshot.available_pool_bytes,
              "the freed scratch must buy slots while they cap the requests, without "
              "shrinking the KV cache");
      auto replay_case = fixed;
      replay_case.options.layout.speculative_verify_tuples = true;
      replay_case.options.layout.gated_delta_layers = 48;
      replay_case.options.layout.gated_delta_key_heads = 16;
      replay_case.options.layout.gated_delta_value_heads = 24;
      replay_case.options.layout.gated_delta_value_dim = 128;
      replay_case.options.layout.gated_delta_key_dim = 128;
      replay_case.options.layout.replayssm_spec_cache_len = 16;
      bool exclusive = false;
      try { (void)sized(replay_case, 1); } catch (const std::invalid_argument&) { exclusive = true; }
      require(exclusive, "the tuple verify and the ReplaySSM ring must be exclusive");
    }
    require(
        qvac_grid::KVCacheConfigurator::calculate_mamba_ratio(
            true, false, qvac_grid::MambaCacheStrategy::NoBuffer) == 3 &&
        qvac_grid::KVCacheConfigurator::calculate_mamba_ratio(
            true, true, qvac_grid::MambaCacheStrategy::ExtraBuffer) == 5 &&
            qvac_grid::KVCacheConfigurator::calculate_mamba_ratio(
                true, false, qvac_grid::MambaCacheStrategy::ExtraBuffer) == 4 &&
            qvac_grid::KVCacheConfigurator::calculate_mamba_ratio(
                true, true, qvac_grid::MambaCacheStrategy::ExtraBufferLazy) ==
                4 &&
            qvac_grid::KVCacheConfigurator::calculate_mamba_ratio(
                false, true, qvac_grid::MambaCacheStrategy::ExtraBuffer) == 1,
        "strategy-aware mamba ratios differ from upstream");
    qvac_grid::ModelMemoryLayout mixed_draft;
    mixed_draft.attention_layers.assign(2,
                                        attention(4, 64, at::kFloat8_e4m3fn));
    mixed_draft.draft_attention_layers.assign(1,
                                              attention(4, 64, at::kBFloat16));
    require(qvac_grid::KVCacheConfigurator::compute_cell_size(mixed_draft, 1) ==
                2048,
            "mixed-dtype draft KV must be charged from its descriptor");
    // Target index-share masking applies only to target layers; the draft
    // owns all its index keys.
    qvac_grid::ModelMemoryLayout dsa_draft;
    qvac_grid::DsaKvPoolDescriptor d;
    d.page_size=256; d.size=256; d.max_running_requests=1;
    d.kv_lora_rank=512; d.qk_rope_head_dim=64;
    d.index_head_dim=128; d.index_kpool=4; d.index_kpool_compress=true;
    d.layer_ids={3,7}; d.skip_topk_layers={false,true};
    dsa_draft.dsa_pool=d;
    require(qvac_grid::KVCacheConfigurator::compute_cell_size(dsa_draft)==2337,
            "DSA target share mask pricing");
    d.layer_ids={0}; d.skip_topk_layers={false};
    dsa_draft.draft_dsa_pool=d;
    require(qvac_grid::KVCacheConfigurator::compute_cell_size(dsa_draft,1)==3522,
            "DSA draft latent and unshared index pricing");
    // DFLASH on a DSA target: the external draft's paged KV bytes are added
    // per target row (with an explicit draft cell size); no EAGLE layer count
    // is involved.
    qvac_grid::ModelMemoryLayout dflash_dsa;
    d.layer_ids={3,7}; d.skip_topk_layers={false,true};
    dflash_dsa.dsa_pool=d;
    dflash_dsa.draft_attention_layers.assign(5, attention(2, 128, at::kBFloat16));
    require(qvac_grid::KVCacheConfigurator::compute_cell_size(dflash_dsa)==2337+5120,
            "DFLASH draft KV on a DSA target must add the draft cell size");
    d.layer_ids={0}; d.skip_topk_layers={false};
    bool mismatch=false;
    try {qvac_grid::KVCacheConfigurator::compute_cell_size(dsa_draft,2);}
    catch(const std::invalid_argument&) {mismatch=true;}
    require(mismatch,"DSA draft layer mismatch must reject");
    if (!emit_results) {
      std::cout << "cases=" << tests.size() << "\n"
                << "qsa_eagle_cell=true\n"
                << "mixed_dtype_draft_cell=true\n"
                << "strategy_ratios=true\n"
                << "attention_dp_split=true\n"
                << "status=pass\n";
    }
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
