// --enable-linear-replayssm-spec on the CPU: the recurrent-state pool's GDN
// ring, the configurator's ring charge and joint solve, and the attention
// argument guards.
#include "qvac_grid/mem_cache/kv_cache_configurator.h"
#include "qvac_grid/mem_cache/mamba_state_pool.h"
#include "qvac_grid/entrypoints/server_args.h"

#include <cmath>
#include <functional>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {
void require(bool condition, const std::string& message) {
  if (!condition) throw std::runtime_error(message);
}
// The exception's message must contain `expected`.
template <class E>
void require_throws(const std::function<void()>& call, const std::string& expected) {
  try {
    call();
  } catch (const E& error) {
    if (std::string(error.what()).find(expected) == std::string::npos)
      throw std::runtime_error("wrong message: " + std::string(error.what()) +
                               " (expected " + expected + ")");
    return;
  }
  throw std::runtime_error("expected rejection: " + expected);
}

qvac_grid::ServerArgs spec_args() {
  qvac_grid::ServerArgs args;
  args.speculative_algorithm = "EAGLE";
  args.speculative_eagle_topk = 1;
  args.enable_linear_replayssm_spec = true;
  return args;
}

qvac_grid::ModelMemoryLayout gdn_layout(at::ScalarType conv) {
  qvac_grid::ModelMemoryLayout layout;
  layout.gated_delta_layers = 3;
  layout.gated_delta_conv_width = 8;
  layout.gated_delta_conv_length = 3;
  layout.gated_delta_value_heads = 4;
  layout.gated_delta_value_dim = 16;
  layout.gated_delta_key_dim = 16;
  layout.gated_delta_key_heads = 2;
  layout.gated_delta_conv_dtype = conv;
  layout.gated_delta_state_dtype = at::kFloat;
  layout.recurrent_layers.assign(3, qvac_grid::RecurrentStateLayerDescriptor{
      8, 3, conv, 4, 16, 16, at::kFloat});
  layout.attention_layers.assign(1, qvac_grid::AttentionKvLayerDescriptor{2, 16, 16, at::kBFloat16});
  layout.kv_page_size = 1;
  layout.kv_head_dim = 16;
  return layout;
}
}  // namespace

int main() {
  try {
    using qvac_grid::MambaStatePool;
    const at::Device cpu(at::kCPU);
    // Pool: the ring replaces the per-step SSM states; conv windows stay.
    {
      MambaStatePool pool(4, cpu);
      pool.reserve_gdn_layers(3, 8, 3, 4, 16, 16, at::kBFloat16, at::kFloat);
      for (int layer = 0; layer < 3; ++layer)
        (void)pool.register_gdn_layer(8, 3, 4, 16, 16, at::kBFloat16, at::kFloat);
      require_throws<std::logic_error>([&] { pool.reserve_replayssm_spec(6, 16, 2, 4); },
          "reserve the GDN layers and speculative state before the ReplaySSM ring");
      pool.reserve_speculative(6, 4, 1, /*intermediate_temporal=*/false);
      require_throws<std::logic_error>([&] { (void)pool.gdn_intermediate_temporal(0); },
          "per-step recurrent snapshots are not allocated");
      require(pool.gdn_intermediate_convolution_windows(1).size(1) == 4,
              "conv windows must stay allocated");
      require_throws<std::invalid_argument>([&] { pool.reserve_replayssm_spec(6, 24, 2, 4); },
          "must be a power of two, got 24");
      require_throws<std::invalid_argument>([&] { pool.reserve_replayssm_spec(6, 8, 2, 4); },
          "spec-verify ring too small: --linear-replayssm-cache-len 8 < 16 (at least 16 and the "
          "draft tokens, 4)");
      require_throws<std::invalid_argument>([&] { pool.reserve_replayssm_spec(6, 16, 2, 32); },
          "--linear-replayssm-cache-len 16 < 32");
      require(!pool.replayssm_spec_reserved(), "a rejected ring must not be reserved");
      pool.reserve_replayssm_spec(6, 16, 2, 4);
      const auto ring = pool.replayssm_spec_ring();
      require(ring.d.sizes() == at::IntArrayRef({3, 6, 4, 16, 16}) &&
              ring.k.sizes() == at::IntArrayRef({3, 6, 2, 16, 16}) &&
              ring.g.sizes() == at::IntArrayRef({3, 6, 4, 16}) &&
              ring.d.scalar_type() == at::kBFloat16 && ring.g.scalar_type() == at::kFloat &&
              ring.d_low.sizes() == ring.d.sizes() && ring.k_low.sizes() == ring.k.sizes() &&
              ring.write_pos.sizes() == at::IntArrayRef({6}) &&
              ring.write_pos.scalar_type() == at::kInt &&
              ring.cache_base.scalar_type() == at::kInt &&
              ring.is_flush.scalar_type() == at::kChar && ring.cache_len() == 16,
              "ring shapes and dtypes follow MambaPool");
      const auto layer = pool.replayssm_spec_ring(2);
      require(layer.d.sizes() == at::IntArrayRef({6, 4, 16, 16}) &&
              layer.d.data_ptr() == ring.d.select(0, 2).data_ptr() &&
              layer.write_pos.data_ptr() == ring.write_pos.data_ptr(),
              "layer views alias the packed ring; cursors are shared");
      ring.write_pos.fill_(7);
      ring.cache_base.fill_(3);
      ring.is_flush.fill_(1);
      pool.reset_replayssm_spec_row(5);
      require(ring.write_pos[5].item<int>() == 0 && ring.cache_base[5].item<int>() == 0 &&
              ring.is_flush[5].item<int>() == 0 && ring.write_pos[4].item<int>() == 7,
              "a new request row restarts only its own cursors");
      require_throws<std::logic_error>([&] { pool.reserve_replayssm_spec(6, 16, 2, 4); },
                                       "already reserved");
    }
    // FP32 GDN activations keep no low parts. KDA keeps per-key gates and beta.
    {
      MambaStatePool pool(2, cpu);
      pool.reserve_gdn_layers(1, 8, 3, 4, 16, 16, at::kFloat, at::kFloat);
      (void)pool.register_gdn_layer(8, 3, 4, 16, 16, at::kFloat, at::kFloat);
      pool.reserve_speculative(3, 16, 1, false);
      pool.reserve_replayssm_spec(3, 16, 4, 16);
      require(!pool.replayssm_spec_ring().d_low.defined(), "fp32 rings have no low parts");
      MambaStatePool kda(2, cpu);
      kda.reserve_kda_layers(1, {8, 3, 4, 16, 16});
      kda.reserve_speculative(3, 4, 1, false);
      kda.reserve_replayssm_spec(3, 16, 4, 4);
      const auto& records = kda.kda_spec_ring();
      require(records.gate.sizes() == at::IntArrayRef({1,3,4,16,16}) &&
          records.beta.sizes() == at::IntArrayRef({1,3,4,16}) &&
          records.gate.scalar_type() == at::kFloat && records.raw_v.scalar_type() == at::kBFloat16 &&
          !kda.packed_gdn_intermediate_temporal().defined(), "KDA positional raw records");
      qvac_grid::ModelMemoryLayout layout;
      layout.recurrent_layers = {{8,3,at::kBFloat16,4,16,16,at::kFloat}};
      layout.replayssm_spec_cache_len = 16;
      require(qvac_grid::KVCacheConfigurator::compute_replayssm_ring_bytes_per_request(layout) ==
          (records.raw_v.nbytes()+records.raw_k.nbytes()+records.gate.nbytes()+records.beta.nbytes())/3,
          "KDA ring charge matches its backing tensors");
      require_throws<std::logic_error>([&] { kda.reserve_replayssm_spec(3, 16, 4, 4); },
                                       "already reserved");
    }
    // Configurator: ring bytes and pool construction.
    {
      const auto layout = gdn_layout(at::kBFloat16);
      require(qvac_grid::KVCacheConfigurator::compute_replayssm_ring_bytes_per_request(layout) == 0,
              "no ring without a cache length");
      auto replay = layout;
      replay.replayssm_spec_cache_len = 16;
      // per layer: d 4*16*16*2 + k 2*16*16*2 + g 4*16*4 + low parts (d + k).
      const std::int64_t per_layer = 2 * (4 * 16 * 16 * 2 + 2 * 16 * 16 * 2) + 4 * 16 * 4;
      require(qvac_grid::KVCacheConfigurator::compute_replayssm_ring_bytes_per_request(replay) ==
                  3 * per_layer,
              "replayssm_ring_bytes_per_req");
      auto fp32 = gdn_layout(at::kFloat);
      fp32.replayssm_spec_cache_len = 16;
      require(qvac_grid::KVCacheConfigurator::compute_replayssm_ring_bytes_per_request(fp32) ==
                  3 * (4 * 16 * 16 * 4 + 2 * 16 * 16 * 4 + 4 * 16 * 4),
              "fp32 rings carry no low parts");

      qvac_grid::KvCacheConfiguratorOptions options;
      options.context_length = 1024;
      options.mem_fraction_static = 0.5;
      options.max_running_requests = 8;
      options.radix_cache = true;
      options.mamba_strategy = qvac_grid::MambaCacheStrategy::NoBuffer;
      options.speculative_num_draft_tokens = 4;
      const qvac_grid::KvCacheMemoryProfile profile{1LL << 32, 1LL << 32};
      options.layout = layout;
      const auto snapshots = qvac_grid::KVCacheConfigurator(options).configure(profile);
      options.layout = replay;
      const auto ring = qvac_grid::KVCacheConfigurator(options).configure(profile);
      require(snapshots.speculative_scratch_bytes > 0 && ring.speculative_scratch_bytes == 0 &&
                  ring.replayssm_ring_bytes == 3 * per_layer * (8 + 1),
              "the ring replaces the per-step scratch; fixed bytes for max_running + 1 rows");
      // memory_budget: (budget - fixed - per_slot) // per_slot, no draft factor.
      const double rest = 0.5 * (1LL << 32) / (1024.0 * 1024.0 * 1024.0);
      const double budget = rest * 0.9 / 1.9 * 1024.0 * 1024.0 * 1024.0;
      const double slot = static_cast<double>(ring.recurrent_slot_bytes);
      require(ring.max_mamba_cache_size ==
                  static_cast<std::int64_t>(std::floor(
                      (budget - static_cast<double>(ring.replayssm_ring_bytes) - slot) / slot)) &&
              ring.max_mamba_cache_size > snapshots.max_mamba_cache_size,
              "persistent slots are solved like non-speculative serving");

      qvac_grid::MemoryPoolBuildConfig build;
      build.max_running_requests = 5;
      build.context_length = 64;
      build.max_total_tokens = 256;
      build.recurrent_slots = 4;
      build.layout = replay;
      build.layout.speculative_verify_steps = 4;
      build.layout.speculative_verify_rows = 6;
      const auto pools = qvac_grid::KVCacheConfigurator::configure(build);
      require(pools.recurrent && pools.recurrent->replayssm_spec_reserved() &&
                  pools.recurrent->replayssm_spec_ring().write_pos.size(0) == 6 &&
                  pools.recurrent->speculative_reserved() &&
                  !pools.recurrent->packed_gdn_intermediate_temporal().defined(),
              "pool construction reserves the request ring instead of per-step states");
      // One verify row per request, but the ring is indexed by request row:
      // the highest row (the pool's first allocation) must still reset.
      build.layout.speculative_verify_rows = build.max_running_requests;
      const auto request_ring = qvac_grid::KVCacheConfigurator::configure(build);
      require(request_ring.recurrent->replayssm_spec_ring().write_pos.size(0) ==
                  build.max_running_requests + 1,
              "the ReplaySSM ring has a row per request row");
      request_ring.recurrent->reset_replayssm_spec_row(build.max_running_requests);
    }
    // Attention argument guards: their order and wording.
    {
      auto args = spec_args();
      qvac_grid::handle_linear_replayssm(args, true);
      require(args.mamba_ssm_dtype == "float32", "the spec ring sets --mamba-ssm-dtype float32");
      args = spec_args();
      args.mamba_ssm_dtype = "bfloat16";
      qvac_grid::handle_linear_replayssm(args, true);
      require(args.mamba_ssm_dtype == "bfloat16", "an explicit dtype only warns");
      args = spec_args();
      args.speculative_eagle_topk = 4;
      require_throws<std::invalid_argument>([&] { qvac_grid::handle_linear_replayssm(args, true); },
          "--enable-linear-replayssm-spec requires a linear draft chain (--speculative-eagle-topk "
          "in {None, 1}); the chunked verify kernel uses a strictly-lower causal mask and is "
          "invalid for EAGLE tree verify. Got --speculative-eagle-topk=4.");
      args = spec_args();
      args.linear_attn_backend = "helion";
      require_throws<std::invalid_argument>([&] { qvac_grid::handle_linear_replayssm(args, true); },
          "--enable-linear-replayssm-spec requires the triton or flashinfer linear-attn decode "
          "backend, got --linear-attn-decode-backend='helion'.");
      args = spec_args();
      args.linear_attn_decode_backend = "flashinfer";
      qvac_grid::handle_linear_replayssm(args, true);
      args = spec_args();
      args.enable_linear_replayssm = true;
      args.disable_radix_cache = true;
      require_throws<std::invalid_argument>([&] { qvac_grid::handle_linear_replayssm(args, true); },
          "--enable-linear-replayssm-spec and --enable-linear-replayssm are mutually exclusive: "
          "they share the ring storage but drive it with incompatible cursor protocols "
          "(per-decode-forward vs per-verify-commit advance).");
      args = spec_args();
      args.enable_linear_replayssm = true;
      args.mamba_radix_cache_strategy = "extra_buffer";
      require_throws<std::invalid_argument>([&] { qvac_grid::handle_linear_replayssm(args, true); },
          "--enable-linear-replayssm requires --mamba-radix-cache-strategy no_buffer (the "
          "default); the extra_buffer ping-pong donation path is not yet supported (follow-up). "
          "Got --mamba-radix-cache-strategy='extra_buffer'.");
      qvac_grid::ServerArgs decode;
      decode.enable_linear_replayssm = true;
      decode.linear_attn_decode_backend = "flashinfer";
      require_throws<std::invalid_argument>([&] { qvac_grid::handle_linear_replayssm(decode, true); },
          "--enable-linear-replayssm requires Triton, or Helion for KDA, as the linear-attn "
          "decode backend; got --linear-attn-decode-backend='flashinfer'.");
      decode.linear_attn_decode_backend.clear();
      decode.linear_replayssm_cache_len = 0;
      require_throws<std::invalid_argument>([&] { qvac_grid::handle_linear_replayssm(decode, true); },
          "--linear-replayssm-cache-len must be >= 1, got 0.");
      decode.linear_replayssm_cache_len = 16;
      require_throws<std::invalid_argument>([&] { qvac_grid::handle_linear_replayssm(decode, true); },
          "has no native implementation");
      args = spec_args();
      require_throws<std::invalid_argument>([&] { qvac_grid::handle_linear_replayssm(args, false); },
          "not supported by this model's native runtime");
      args = spec_args();
      args.speculative_algorithm = "NGRAM";
      args.speculative_eagle_topk = 0;
      require_throws<std::invalid_argument>([&] { qvac_grid::handle_linear_replayssm(args, true); },
          "serves NEXTN/EAGLE and DFLASH linear chains");
      args = spec_args();
      args.speculative_algorithm = "DFLASH";
      qvac_grid::handle_linear_replayssm(args, true);
      qvac_grid::ServerArgs off;
      qvac_grid::handle_linear_replayssm(off, false);
      require(off.mamba_ssm_dtype.empty(), "flag off leaves the arguments unchanged");
      // A model-defaults catalog value serves linear-chain NEXTN/DFLASH
      // launches and is withdrawn elsewhere instead of rejecting them.
      const auto catalog = [](qvac_grid::ServerArgs value) {
        value.applied_model_defaults = qvac_grid::json::parse(
            R"({"--enable-linear-replayssm-spec":{"entry":"e","file":"f.json","value":true}})");
        value.speculative_num_draft_tokens = 4;
        return value;
      };
      args = catalog(spec_args());
      qvac_grid::handle_linear_replayssm(args, true);
      require(args.enable_linear_replayssm_spec && args.mamba_ssm_dtype == "float32",
              "a catalog default serves NEXTN");
      args = catalog(spec_args());
      args.speculative_algorithm = "DFLASH";
      args.speculative_num_draft_tokens = 16;
      qvac_grid::handle_linear_replayssm(args, true);
      require(args.enable_linear_replayssm_spec &&
                  args.applied_model_defaults.object().contains("--enable-linear-replayssm-spec"),
              "a catalog default serves DFLASH");
      for (int withdrawn = 0; withdrawn < 7; ++withdrawn) {
        args = catalog(spec_args());
        bool supported = true;
        if (withdrawn == 0) args.speculative_algorithm.clear();
        if (withdrawn == 1) { args.speculative_algorithm = "NGRAM"; args.speculative_eagle_topk = 0; }
        if (withdrawn == 2) args.speculative_eagle_topk = 4;
        if (withdrawn == 3) args.linear_attn_backend = "helion";
        if (withdrawn == 4) supported = false;
        if (withdrawn == 5) { args.speculative_algorithm = "DFLASH"; args.speculative_num_draft_tokens = 17; }
        if (withdrawn == 6) args.speculative_algorithm = "dspark";
        qvac_grid::handle_linear_replayssm(args, supported);
        require(!args.enable_linear_replayssm_spec && args.mamba_ssm_dtype.empty() &&
                    args.applied_model_defaults.object().empty(),
                "a catalog default is withdrawn where the ring does not serve the launch (case " +
                    std::to_string(withdrawn) + ")");
      }
      // Rank transport carries the three fields.
      args = spec_args();
      args.linear_replayssm_cache_len = 32;
      const auto wire = qvac_grid::deserialize_server_args(qvac_grid::serialize_server_args(args));
      require(wire.enable_linear_replayssm_spec && wire.linear_replayssm_cache_len == 32 &&
                  !wire.enable_linear_replayssm,
              "the ReplaySSM fields reach every rank");
      const auto resolved = qvac_grid::resolved_server_args(args);
      require(resolved.at("enable_linear_replayssm_spec").boolean() &&
                  resolved.at("linear_replayssm_cache_len").integer() == 32,
              "/server_info publishes the ReplaySSM fields");
    }
    std::cout << "replayssm_spec_smoke=pass\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
