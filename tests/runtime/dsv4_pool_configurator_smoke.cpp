#include "qvac_grid/model_executor/pool_configurator.h"
#include <cmath>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>

namespace {
// Packaged V4 geometry: 448 NoPE + 64 RoPE, 128-wide indexer, page 256.
qvac_grid::DSV4PoolConfigurator::Options v4_options(
    std::int64_t layers, std::int64_t c4, std::int64_t c128, std::int64_t window) {
  qvac_grid::DSV4PoolConfigurator::Options options;
  options.compress_ratios.assign(layers, 0);
  for (std::int64_t i = 0; i < c4; ++i) options.compress_ratios[i] = 4;
  for (std::int64_t i = c4; i < c4 + c128; ++i) options.compress_ratios[i] = 128;
  options.qk_nope_head_dim = 448; options.qk_rope_head_dim = 64;
  options.index_head_dim = 128; options.sliding_window = window;
  return options;
}
}  // namespace

int main(int argc, char**) {
  using namespace qvac_grid;
  try {
    if (argc == 1) {
      auto options = v4_options(12, 8, 4, 128);
      options.context_length = 8192; options.max_running_requests = 8;
      options.chunked_prefill_size = 1024;
      const DSV4PoolConfigurator sizing(options);
      auto pool = sizing.calculate_pool_sizes(std::int64_t{1} << 30);
      pool.max_running_requests = sizing.resolve_max_num_reqs(pool.max_total_num_tokens);
      pool = sizing.finalize_with_max_running_requests(pool);
      if (pool.max_total_num_tokens % 256 || pool.swa_max_total_num_tokens % 256 ||
          pool.max_running_requests != 8 || pool.max_total_num_tokens <= 0 ||
          !sizing.swa_cap_tokens() || pool.swa_max_total_num_tokens != *sizing.swa_cap_tokens() ||
          pool.c128_state_pool_size != 9 * 128 ||
          pool.c4_state_pool_size != pool.swa_max_total_num_tokens / 256 * 8)
        throw std::runtime_error("invalid DSV4 profiled pool");
      // An explicit cap keeps cap-mode SWA; ratio mode scales SWA with it.
      const auto capped = sizing.calculate_pool_sizes_from_max_tokens(65536 + 100);
      if (capped.max_total_num_tokens != 65536 ||
          capped.swa_max_total_num_tokens != pool.swa_max_total_num_tokens)
        throw std::runtime_error("cap-mode SWA changed with the token cap");
      options.swa_full_tokens_ratio = 0.1;
      const auto ratio = DSV4PoolConfigurator(options).calculate_pool_sizes_from_max_tokens(262144);
      if (ratio.swa_max_total_num_tokens != 26112)
        throw std::runtime_error("ratio-mode SWA differs from int(full * 0.1) page floor");
      // compute_swa_request_cap counts one prefill chunk without overlap.
      options.swa_full_tokens_ratio.reset();
      auto serial = options;
      serial.disable_overlap_schedule = true;
      if (*DSV4PoolConfigurator(options).swa_cap_tokens() -
              *DSV4PoolConfigurator(serial).swa_cap_tokens() != 1024)
        throw std::runtime_error("no-overlap SWA cap does not drop one chunk");
      int rejected = 0;
      try { (void)sizing.calculate_pool_sizes(1); }
      catch (const std::runtime_error& error) {
        const std::string message = error.what();
        if (message.find("SWA pool cap") != std::string::npos &&
            message.find("shortfall=") != std::string::npos &&
            message.find("fixed pools and one full KV page") != std::string::npos) ++rejected;
      }
      options.swa_full_tokens_ratio = 1.5;
      try { DSV4PoolConfigurator bad(options); } catch (const std::invalid_argument&) { ++rejected; }
      options.swa_full_tokens_ratio.reset();
      options.page_size = 192;
      try { DSV4PoolConfigurator bad(options); } catch (const std::invalid_argument&) { ++rejected; }
      if (rejected != 3) throw std::logic_error("invalid DSV4 sizing accepted");
      // Checkpoint tails and other pipeline stages must not consume this
      // stage's SWA or compressed storage. Source IDs become stage-local.
      auto staged = v4_options(6, 0, 0, 128);
      staged.compress_ratios = {4, 0, 2, 1, 0, 128};
      staged.kv_source_layer_ids = {2, 3};
      staged.start_layer = 1; staged.end_layer = 5;
      staged.context_length = 8192;
      auto local = staged;
      local.compress_ratios = {0, 2, 1, 0};
      local.kv_source_layer_ids = {1, 2};
      local.start_layer = 0; local.end_layer.reset();
      const DSV4PoolConfigurator stage(staged), direct(local);
      if (stage.stage_compress_ratios() != local.compress_ratios ||
          stage.stage_kv_source_layer_ids() != local.kv_source_layer_ids ||
          stage.bytes_per_full_token() != direct.bytes_per_full_token() ||
          stage.bytes_per_swa_token() != direct.bytes_per_swa_token() ||
          stage.calculate_pool_sizes(std::int64_t{1} << 30).max_total_num_tokens !=
              direct.calculate_pool_sizes(std::int64_t{1} << 30).max_total_num_tokens)
        throw std::runtime_error("checkpoint layer range was not applied to pool geometry");
      rejected = 0;
      for (const auto range : {std::pair{-1, 4}, std::pair{2, 2}, std::pair{0, 7}}) {
        staged.start_layer = range.first; staged.end_layer = range.second;
        try { DSV4PoolConfigurator bad(staged); }
        catch (const std::invalid_argument&) { ++rejected; }
      }
      if (rejected != 3) throw std::runtime_error("invalid pool layer range accepted");
      // FP4 low-ratio index keys: 68 instead of 132 bytes per slot (ratio 1 and 2).
      auto fp4 = local;
      fp4.fp4_index = true;
      const DSV4PoolConfigurator fp8_index(local), fp4_index(fp4);
      const double saved = (132.0 - 68.0) / 1 + (132.0 - 68.0) / 2;
      if (low_ratio_fp4_index_bytes_per_token(128) != 68 ||
          std::abs(fp8_index.bytes_per_full_token() - fp4_index.bytes_per_full_token() - saved) > 1e-9 ||
          fp4_index.calculate_pool_sizes(std::int64_t{1} << 30).max_total_num_tokens <=
              fp8_index.calculate_pool_sizes(std::int64_t{1} << 30).max_total_num_tokens)
        throw std::runtime_error("FP4 index keys not priced at 68 bytes");
      std::cout << "DSV4 pool sizing pass\n";
      return 0;
    }
    std::string line;
    while (std::getline(std::cin, line)) {
      std::int64_t layers, c4, c128, window, requests, context, chunk, budget;
      bool radix, spec;
      std::istringstream input(line);
      input >> layers >> c4 >> c128 >> window >> requests >> context >> chunk >> radix >> spec >>
          budget;
      if (!input) throw std::runtime_error("invalid DSV4 probe input");
      auto options = v4_options(layers, c4, c128, window);
      options.context_length = context; options.max_running_requests = requests;
      options.chunked_prefill_size = chunk; options.disable_radix_cache = !radix;
      options.speculative = spec;
      if (spec) {
        options.speculative_num_steps = options.speculative_eagle_topk = 1;
        options.speculative_num_draft_tokens = options.alloc_len_per_decode = 6;
      }
      double ratio;
      if (input >> ratio) options.swa_full_tokens_ratio = ratio;
      const DSV4PoolConfigurator sizing(std::move(options));
      try {
        const auto pool = sizing.calculate_pool_sizes(budget);
        std::cout << std::setprecision(17) << sizing.bytes_per_full_token() << ' '
            << sizing.bytes_per_swa_token() << ' ' << sizing.swa_cap_tokens().value_or(-1)
            << ' ' << pool.max_total_num_tokens << ' ' << pool.swa_max_total_num_tokens
            << ' ' << sizing.resolve_max_num_reqs(pool.max_total_num_tokens) << '\n';
      } catch (const std::exception&) { std::cout << "error\n"; }
    }
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n'; return 1;
  }
}
