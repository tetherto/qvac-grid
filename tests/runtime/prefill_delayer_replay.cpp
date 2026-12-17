// Replays PrefillDelayer negotiations from stdin, one case per line:
//   max_delay_passes low_watermark queue_min_ratio max_delay_ms prefill_max_requests
//   num_dp_ranks attn_dp_enabled skip_first  has_previous delayed_count elapsed_ms
//   local_prefillable token_usage running_batch max_prefill_bs max_running_requests
//   waiting_queue_len  rows  (six columns per gathered row)
// A negative low_watermark, queue_min_ratio or prefill_max_requests is unset.
#include "qvac_grid/scheduler/prefill_delayer.h"

#include <iostream>
#include <sstream>
#include <string>

int main() {
  using qvac_grid::PrefillDelayer;
  std::string line;
  while (std::getline(std::cin, line)) {
    if (line.empty()) continue;
    std::istringstream in(line);
    qvac_grid::PrefillDelayerConfig config;
    double watermark, ratio, elapsed_ms, token_usage;
    std::int64_t prefill_max_requests, delayed_count, running, max_prefill_bs, max_running, waiting;
    int skip_first, has_previous, local_prefillable, rows;
    in >> config.max_delay_passes >> watermark >> ratio >> config.max_delay_ms >>
        prefill_max_requests >> config.num_dp_ranks >> config.attn_dp_enabled >> skip_first >>
        has_previous >> delayed_count >> elapsed_ms >> local_prefillable >> token_usage >>
        running >> max_prefill_bs >> max_running >> waiting >> rows;
    if (!in || rows <= 0) return 1;
    if (watermark >= 0) config.token_usage_low_watermark = watermark;
    if (ratio >= 0) config.queue_min_ratio = ratio;
    if (prefill_max_requests >= 0) config.prefill_max_requests = prefill_max_requests;
    std::vector<PrefillDelayer::Row> gathered(static_cast<std::size_t>(rows));
    // Six reference columns; the wall-clock wait cap stays unset.
    for (auto& row : gathered)
      for (std::size_t column = 0; column < 6; ++column) in >> row[column];
    if (!in) return 1;
    PrefillDelayer::Row sent{};
    bool priming = !skip_first;
    PrefillDelayer delayer(config, [&](const PrefillDelayer::Row& local) {
      // A slot trigger on one full rank spends the skip-first allowance.
      if (priming) return std::vector<PrefillDelayer::Row>{{1, 0, 1, 1, 0, 0, 0}};
      sent = local;
      return gathered;
    });
    const auto now = PrefillDelayer::Clock::now();
    if (priming) {
      (void)delayer.negotiate_should_allow_prefill_pure({}, true, 1.0, 1, 1, 1, 0, now);
      priming = false;
    }
    std::optional<PrefillDelayer::State> previous;
    if (has_previous)
      previous = PrefillDelayer::State{delayed_count,
          now - std::chrono::duration_cast<PrefillDelayer::Clock::duration>(
                    std::chrono::duration<double, std::milli>(elapsed_ms))};
    const auto out = delayer.negotiate_should_allow_prefill_pure(
        previous, local_prefillable, token_usage, running, max_prefill_bs, max_running, waiting, now);
    std::cout << out.allow << ' ' << static_cast<int>(out.reason) << ' '
              << static_cast<int>(out.input_estimation) << ' '
              << (out.next_state ? out.next_state->delayed_count : -1) << ' '
              << out.num_prefillable << ' ' << out.num_token_watermark_force_allow << ' '
              << out.wait_forward_passes;
    if (sent[6] != 0) return 1;
    for (std::size_t column = 0; column < 6; ++column) std::cout << ' ' << sent[column];
    std::cout << '\n';
  }
  return std::cin.eof() ? 0 : 1;
}
