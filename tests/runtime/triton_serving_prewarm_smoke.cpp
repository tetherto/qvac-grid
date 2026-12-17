// Startup Triton prewarm coverage: keys of varied served launches, built with
// the launch's own argument builder from real (CPU) tensors and offsets, must
// all be in the key set the server compiles at load.
#include "qvac_grid/kernels/dflash_ops.h"
#include "qvac_grid/layers/attention/dsa_kpool_plan.h"
#include "qvac_grid/kernels/fused_kv_materialize.h"
#include "qvac_grid/layers/attention/gdn_attention_metadata.h"
#include "qvac_grid/kernels/kv_cache_prefix.h"
#include "qvac_grid/models/deepseek_v4/deepseek_aot_ops.h"
#include "qvac_grid/models/deepseek_v4/deepseek_v4_cache_layout.h"
#include "qvac_grid/kernels/triton_specialization.h"

#include <algorithm>
#include <bit>
#include <iostream>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using namespace qvac_grid;
namespace {
constexpr const char* kOptions = "{'debug': False, 'instrumentation_mode': ''}";
constexpr const char* kCombineOptions =
    "{'num_warps': 2, 'debug': False, 'instrumentation_mode': ''}";
std::set<std::string> as_set(const std::vector<std::string>& keys) { return {keys.begin(), keys.end()}; }
void require(const std::set<std::string>& warmed, const std::string& key, const char* what) {
  if (!warmed.contains(key))
    throw std::runtime_error(std::string(what) + " would compile after startup: " + key);
}
using KernelKeys = std::vector<std::pair<std::string, std::string>>;
std::set<std::string> keys_of(const KernelKeys& keys, const std::string& kernel) {
  std::set<std::string> out;
  for (const auto& [name, key] : keys)
    if (name == kernel) out.insert(key);
  return out;
}
// A worker buffer grown on demand (max(n, 2 * capacity)), viewed [0, n).
struct Growing {
  std::int64_t capacity = 0;
  std::int64_t grow(std::int64_t n) {
    if (capacity < n) capacity = std::max(n, 2 * capacity);
    return capacity;
  }
};

std::size_t check_count_classes() {
  // Every count up to max shares its (integer class, bit length) and
  // (integer class, next power of two) with one warmed batch size.
  const auto cls = [](std::int64_t n) { return n == 1 ? 0 : n % 16 == 0 ? 1 : 2; };
  std::size_t checked = 0;
  for (std::int64_t max = 1; max <= 5000; max += max < 80 ? 1 : 37) {
    const auto values = triton_count_class_values(max);
    if (values.size() > 32) throw std::runtime_error("too many warmup batch sizes");
    std::set<std::pair<int, std::int64_t>> length, ceiling;
    for (const auto v : values) {
      const auto u = static_cast<std::uint64_t>(v);
      length.emplace(cls(v), std::bit_width(u));
      ceiling.emplace(cls(v), static_cast<std::int64_t>(std::bit_ceil(u)));
    }
    for (std::int64_t n = 1; n <= max; ++n, ++checked) {
      const auto u = static_cast<std::uint64_t>(n);
      if (!length.contains({cls(n), std::bit_width(u)}) ||
          !ceiling.contains({cls(n), static_cast<std::int64_t>(std::bit_ceil(u))}))
        throw std::runtime_error("batch size " + std::to_string(n) + " of " +
                                 std::to_string(max) + " has no warmed class");
    }
  }
  return checked;
}

std::size_t check_dflash_round() {
  // DFLASH verify round (block 7, up to 24 requests): block preparation,
  // accept/bonus, the prefix-valid context store and the recurrent-state
  // commit over the worker's grown buffers; norm/RoPE over prompt chunks and
  // verified blocks.
  constexpr std::int64_t block = 7, max_bs = 24;
  constexpr const char* module = "sglang.kernels.ops.speculative.dflash.";
  constexpr const char* one_warp = "{'num_warps': 1, 'debug': False, 'instrumentation_mode': ''}";
  std::size_t checked = 0;
  const auto table = at::empty({max_bs + 1, 8208}, at::kInt);
  const auto step = dflash_step_warmup_keys(table, max_bs, block, 154820);
  const auto prepare = keys_of(step, std::string(module) + "_prepare_dflash_draft_block_contig_kernel");
  const auto accept = keys_of(step, std::string(module) + "_dflash_accept_bonus_contig_kernel");
  Growing rows, lens;
  for (std::int64_t bs = 1; bs <= max_bs; ++bs) {
    const auto cap = rows.grow(bs), lcap = lens.grow(bs);
    const auto block_rows = at::empty({cap, block}, at::kLong).slice(0, 0, bs);
    const auto i64 = at::empty({lcap}, at::kLong).slice(0, 0, bs);
    const auto i32 = at::empty({lcap}, at::kInt).slice(0, 0, bs);
    require(prepare, prepare_dflash_draft_block_args(i64, i64, i64, table, block_rows,
        block_rows, block_rows, 154820).key(one_warp), "DFLASH block preparation");
    require(accept, dflash_accept_bonus_args(block_rows, at::empty({bs, block}, at::kLong), i32,
        i32, i64, block_rows, i64, i64).key(one_warp), "DFLASH accept/bonus");
    checked += 2;
  }
  // Fused norm/RoPE over the growing workspace, rows of 16-multiple and
  // other element and byte counts.
  for (const std::int64_t dim : {128, 72, 36}) {
    constexpr std::int64_t layers = 2, rotary = 32;
    const auto norm = at::empty({layers, dim}, at::kBFloat16);
    const auto eps = at::empty({layers}, at::kFloat);
    const auto cos_sin = at::empty({8192, rotary}, at::kFloat);
    const auto warmed = as_set(fused_norm_rope_stacked_warmup_keys(at::kBFloat16, layers, 1, dim,
        rotary, norm, eps, cos_sin, 8192));
    Growing workspace;
    for (std::int64_t seed = 0; seed < 200; ++seed) {
      const auto tokens = seed % 3 ? 1 + (seed * 37) % 300 : block * (1 + seed % max_bs);
      const auto cap = workspace.grow(tokens);
      const auto kv = at::empty({cap, layers * 2 * dim}, at::kBFloat16).slice(0, 0, tokens)
                          .view({tokens, layers, 2 * dim});
      const auto out = at::empty({layers, cap, 1, dim}, at::kBFloat16).slice(1, 0, tokens);
      require(warmed, fused_norm_rope_stacked_args(kv, norm, eps, cos_sin,
          at::empty({tokens}, at::kLong), 1, dim, rotary, out, out)
          .key("{'num_warps': 4, 'debug': False, 'instrumentation_mode': ''}"), "DFLASH norm/RoPE");
      ++checked;
      // The verified block's prefix-valid store of each layer's K/V rows.
      if (seed % 3) continue;
      const auto cache = at::empty({64, 1, dim}, at::kBFloat16);
      const auto stores = as_set(set_kv_buffer_prefix_valid_warmup_keys(cache, cache, max_bs, block));
      const auto bs = tokens / block;
      const auto loc = at::empty({max_bs, block}, at::kLong).slice(0, 0, bs);
      const auto commit = at::empty({max_bs}, at::kInt).slice(0, 0, bs);
      for (std::int64_t layer = 0; layer < layers; ++layer) {
        const auto k = out[layer].contiguous();
        require(stores, set_kv_buffer_prefix_valid_args(k, k, cache, cache, loc, commit, dim)
            .key("{'num_warps': 4, 'num_stages': 2, 'debug': False, 'instrumentation_mode': ''}"),
            "DFLASH prefix-valid store");
        ++checked;
      }
    }
  }
  // Recurrent-state commit: int32 working slots, int64 steps and optional
  // int64 checkpoint slots.
  CommitVerifyStateTensors pool{at::empty({3, 33, 2, 4, 4}, at::kFloat),
      at::empty({3, max_bs, block, 2, 4, 4}, at::kFloat), at::empty({3, 33, 8, 3}, at::kBFloat16),
      at::empty({3, max_bs, block, 8, 3}, at::kBFloat16), at::empty({6}, at::kLong)};
  const auto commits = commit_verify_states_warmup_keys(pool, max_bs);
  const auto scatter = keys_of(commits, "_fused_mamba_state_scatter_with_mask_kernel");
  const auto conv = keys_of(commits, "_fused_conv_window_scatter_multi_kernel");
  const auto options = std::string("{'debug': False, 'instrumentation_mode': ''}");
  for (std::int64_t n = 1; n <= max_bs; ++n) {
    const auto slots = at::empty({max_bs}, at::kInt).slice(0, 0, n);
    const auto last = at::empty({n}, at::kLong);
    const auto track = at::empty({n}, at::kLong);
    const auto idx = slots.to(at::kInt).contiguous(), steps = last.to(at::kInt).contiguous();
    require(scatter, commit_state_scatter_args(pool.intermediate_temporal, pool.temporal, idx,
        steps, at::arange(n, steps.options())).key(options), "verify state scatter");
    require(conv, commit_conv_scatter_args(pool.convolution_metadata, slots, last, slots, last, n,
        pool.intermediate_convolution, pool.convolution).key(options), "verify conv scatter");
    require(conv, commit_conv_scatter_args(pool.convolution_metadata, slots, last, track, track, n,
        pool.intermediate_convolution, pool.convolution).key(options), "tracked conv scatter");
    checked += 3;
  }
  return checked;
}
}  // namespace

int main() {
  try {
    std::size_t checked = 0;
    // DSA KPool tail scatter: make_kpool_extend_plan's packed uploads.
    const auto tail_k = at::empty({5, 4, 128}, at::kBFloat16), tail_score = at::empty_like(tail_k);
    for (const auto capacity : {1, 2, 3, 4, 9}) {
      const auto warmed = as_set(kpool_tail_updates_warmup_keys(tail_k, tail_score, capacity, 4, 128));
      if (capacity >= 4 && warmed.size() != 6)
        throw std::runtime_error("missing KPool tail alignment classes");
      for (int rows = 1; rows <= capacity; ++rows) {
        for (int seed = 0; seed < 64; ++seed) {
          std::vector<std::int64_t> lengths, slots;
          std::vector<std::int32_t> queries;
          for (int row = 0; row < rows; ++row) {
            const auto length = 1 + (seed * 67 + row * 131) % 4097;
            lengths.push_back(length); slots.push_back(row + 1);
            queries.push_back(std::min<std::int64_t>(length, 1 + (seed * 11 + row * 5) % 33));
          }
          const auto plan = make_kpool_cpu_plan(lengths, queries, slots, 4, 64);
          const auto n = static_cast<std::int64_t>(plan.pool_req.size());
          const auto nt = static_cast<std::int64_t>(plan.tail_req.size());
          if (!nt) continue;
          const auto nr = static_cast<std::int64_t>(plan.ragged_q_len.size());
          auto packed64 = at::empty({4 * n + 2 * nt}, at::kLong);
          auto packed32 = at::empty({2 * n + 2 * nt + 4 * nr}, at::kInt);
          const auto key = at::empty({8, 128}, at::kBFloat16);
          require(warmed, kpool_tail_updates_args(key, key, tail_k, tail_score,
              packed64.narrow(0, 4 * n, nt), packed32.narrow(0, 2 * n, nt),
              packed64.narrow(0, 4 * n + nt, nt), packed32.narrow(0, 2 * n + nt, nt), 4, 128)
              .key(kOptions), "KPool tail scatter");
          ++checked;
        }
      }
    }
    // DeepSeek V4 paged-cache dequant: any token count, location views at
    // any int32 offset.
    const std::vector<std::int64_t> pages{2, 64, 256};
    const auto dequant = as_set(dequantize_k_cache_paged_warmup_keys(pages));
    if (dequant.size() != 18) throw std::runtime_error("missing dequant classes");
    for (const auto page : pages) {
      const auto bytes = at::empty({3 * 149760}, at::kByte);
      for (std::int64_t tokens = 1; tokens <= 70; ++tokens) {
        for (std::int64_t offset = 0; offset < 4; ++offset) {
          const auto locations = at::empty({tokens + offset}, at::kInt).narrow(0, offset, tokens);
          const auto page_bytes =
              DeepseekV4CacheLayout::packaged_defaults().kv_page_bytes_padded(page);
          require(dequant, dequantize_k_cache_paged_args(
              at::empty({tokens, 1, 512}, at::kBFloat16), bytes, locations, page_bytes, page)
              .key(kOptions), "DeepSeek paged dequant");
          ++checked;
        }
      }
    }
    // DeepSeek V4 sparse-prefill combine: C4's fixed index top-k and C128's
    // [tokens, T] positions for every T of a 16K context, one request row.
    const auto c4 = as_set(combine_topk_swa_warmup_keys(4, 128, 512, 512, 1));
    const auto c128 = as_set(combine_topk_swa_warmup_keys(128, 128, 1, 128, 1));
    if (c4.size() != 1 || c128.size() != 3) throw std::runtime_error("unexpected combine classes");
    const auto i32 = [](std::int64_t size) { return at::empty({size}, at::kInt); };
    for (std::int64_t top_k = 1; top_k <= 512; ++top_k) {
      if (top_k > 128 && top_k != 512) continue;
      for (const std::int64_t tokens : {1, 7, 64}) {
        const auto selection = at::empty({tokens, top_k}, at::kInt);
        const auto width = ((top_k + 128 + 127) / 128) * 128;
        const auto args = combine_topk_swa_args(at::empty({tokens, width}, at::kInt), i32(tokens),
            selection, i32(2), i32(tokens), i32(1), i32(1), i32(1), i32(1), 1, top_k,
            top_k == 512 ? 4 : 128, 128);
        require(top_k == 512 ? c4 : c128, args.key(kCombineOptions), "DeepSeek combine");
        ++checked;
      }
    }
    // Multi-request EXTEND: one launch for the C4 rows, and one for the
    // window-only rows, of up to max_running_requests (64 here) requests.
    const auto c4_batch = as_set(combine_topk_swa_warmup_keys(4, 128, 512, 512, 64));
    const auto window_only = as_set(combine_topk_swa_warmup_keys(1, 128, 0, 0, 64));
    if (c4_batch.size() != 7 || window_only.size() != 7)
      throw std::runtime_error("unexpected batched combine classes");
    for (std::int64_t requests = 1; requests <= 64; ++requests) {
      for (const std::int64_t top_k : {0, 512}) {
        const std::int64_t tokens = 3 * requests;
        const auto selection = at::empty({tokens, std::max<std::int64_t>(top_k, 1)}, at::kInt);
        const auto width = ((top_k + 128 + 127) / 128) * 128;
        const auto args = combine_topk_swa_args(
            at::empty({tokens, width}, at::kInt), i32(tokens), selection, i32(requests + 1),
            i32(tokens), i32(requests), i32(requests), i32(requests), i32(requests), requests,
            top_k, top_k == 0 ? 1 : 4, 128);
        require(top_k == 0 ? window_only : c4_batch, args.key(kCombineOptions),
                "DeepSeek batched combine");
        ++checked;
      }
    }
    checked += check_dflash_round();
    checked += check_count_classes();
    std::cout << "PASS " << checked << " served launches covered by the startup prewarm\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
