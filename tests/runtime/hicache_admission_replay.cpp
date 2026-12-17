// PrefillAdder host admission transcript. The load hook is an explicit
// outcome, not a copy emulator; real cache/DMA tests cover those lifetimes.
#include "qvac_grid/scheduler/scheduler.h"
#include <iostream>
#include <stdexcept>
using namespace qvac_grid;
int main() {
  std::int64_t page, window, capacity, swa_capacity, chunk, length, prefix,
      host, side, result, deduction;
  while (std::cin >> page >> window >> capacity >> swa_capacity >> chunk >> length
                  >> prefix >> host >> side >> result >> deduction) {
    PrefillConfig config;
    config.page_size = page;
    if (chunk) config.chunked_prefill_size = chunk;
    if (window) { config.sliding_window_size = window; config.swa_pool_tokens = swa_capacity; }
    ResourceObservation resources{.available_kv_tokens=capacity,
        .available_swa_tokens=window ? swa_capacity : -1,
        .available_request_slots=32, .available_prefill_workspace_tokens=16384};
    auto req = std::make_shared<Req>("hit", std::vector<SchedulerTokenId>(length, 1), 8);
    req->num_matched_prefix_tokens = prefix;
    req->host_hit_length = host;
    if (side) req->window_host_hit_lengths["window"] = side;
    int loads = 0, locks = 0;
    AdmissionHooks hooks;
    hooks.observe_resources = [&] { return resources; };
    hooks.lock_prefix = [&](Req&) {
      ++locks;
      return [&] { --locks; };
    };
    hooks.init_load_back = [&](Req&) -> std::optional<std::int64_t> {
      if (locks != 1) throw std::runtime_error("load submitted outside device pin");
      ++loads;
      resources.available_kv_tokens -= deduction;
      if (result == -1) return {};
      return result;
    };
    hooks.admit = [&](Req&) {
      if (locks != 1) throw std::runtime_error("commit outside device pin");
    };
    PrefillAdder adder(config, resources, {}, &hooks);
    bool error = false;
    try { (void)adder.add_one_req(req); }
    catch (const std::runtime_error&) { error = true; }
    if (locks) throw std::runtime_error("temporary pin leaked");
    const bool admitted = !adder.can_run_list().empty();
    std::cout << error << ' ' << loads << ' ' << admitted << ' '
              << (admitted ? req->extend_range->begin : -1) << ' '
              << (admitted ? req->extend_range->end : -1) << ' '
              << (admitted ? adder.reservations().front().future_tokens : -1) << ' '
              << req->host_loaded_length << ' ' << req->kv.cache_protected_len << '\n';
  }
  return std::cin.eof() ? 0 : 1;
}
