// ModelRunner hosting a model that keeps its own cache (ModelMemoryLayout
// page size 0): the runner allocates no pools, keeps each request slot's KV
// locations and recurrent slot from the request allocator, passes the
// request-state events to the model, and sends recurrent-slot copies and
// clears to the model's own pool. No GPU: the runner builds no collectives.
#include "qvac_grid/model_executor/executable_model.h"
#include "qvac_grid/model_executor/model_runner.h"
#include "qvac_grid/model_executor/model_runner_output.h"
#include <ATen/Parallel.h>

#include <cstdint>
#include <iostream>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

class CountingBackend final : public qvac_grid::AttentionBackend {
 public:
  explicit CountingBackend(int& calls) : calls_(calls) {}
  void init_forward_metadata(qvac_grid::ForwardBatch&) override { ++calls_; }
 private:
  int& calls_;
};

class OwnCacheModel final : public qvac_grid::ExecutableModel {
 public:
  std::string_view architecture() const noexcept override { return "OwnCache"; }
  void load_weights() override { load_threads = at::get_num_threads(); }
  std::unique_ptr<qvac_grid::AttentionBackend> make_attention_backend() override {
    return std::make_unique<CountingBackend>(metadata_calls);
  }
  qvac_grid::ModelRunnerOutput forward(qvac_grid::ForwardBatch&, std::int64_t) override {
    ++forwards;
    return {};
  }
  std::int64_t vocab_size() const noexcept override { return 16; }
  void prepare_sequence(std::int64_t slot, std::int64_t prefix, std::int64_t recurrent) override {
    events.push_back("prepare " + std::to_string(slot) + " " + std::to_string(prefix) + " " +
                     std::to_string(recurrent));
  }
  void begin_external_sequence(std::int64_t slot, std::int64_t prefix) override {
    events.push_back("begin " + std::to_string(slot) + " " + std::to_string(prefix));
  }
  void assign_kv_locations(std::int64_t slot, std::int64_t start,
                           std::span<const std::int32_t> locations) override {
    events.push_back("assign " + std::to_string(slot) + " " + std::to_string(start) + " " +
                     std::to_string(locations.size()));
  }
  void end_sequence(std::int64_t slot) override { events.push_back("end " + std::to_string(slot)); }
  void copy_recurrent_slot(std::int64_t source, std::int64_t target) override {
    events.push_back("copy " + std::to_string(source) + " " + std::to_string(target));
  }
  void clear_recurrent_slot(std::int64_t slot) override {
    events.push_back("clear " + std::to_string(slot));
  }
  void reset_state() override { events.push_back("reset"); }

  std::vector<std::string> events;
  int forwards = 0;
  int load_threads = 0;
  int metadata_calls = 0;
};

void require(bool condition, const std::string& what) {
  if (!condition) throw std::runtime_error(what);
}

template <typename Exception, typename Fn>
void require_throws(Fn&& fn, const std::string& what) {
  try {
    fn();
  } catch (const Exception&) {
    return;
  }
  throw std::runtime_error("expected an exception: " + what);
}

bool same(std::span<const std::int32_t> actual, const std::vector<std::int32_t>& expected) {
  return std::vector<std::int32_t>(actual.begin(), actual.end()) == expected;
}

}  // namespace

int main() {
  try {
    qvac_grid::ModelRunnerConfig config;
    config.devices = {0};
    config.state_slots = 4;
    config.init_collectives = false;
    OwnCacheModel* model = nullptr;
    qvac_grid::ModelFactory factory;
    factory.make_model = [&](qvac_grid::ModelRunner&) {
      auto made = std::make_unique<OwnCacheModel>();
      model = made.get();
      return made;
    };
    qvac_grid::ModelRunner runner(config);
    require(runner.architecture().empty(), "model was created before initialize_model");
    require_throws<std::logic_error>([&] { runner.initialize(); }, "weights before model");
    runner.initialize_model(factory);
    require_throws<std::logic_error>([&] { runner.initialize_model(factory); },
                                    "duplicate model initialization");
    require_throws<std::logic_error>([&] { runner.alloc_memory_pool(); }, "pools before weights");
    require_throws<std::logic_error>([&] { runner.init_attention_backends(); }, "backends before pools");
    require_throws<std::logic_error>([&] { runner.init_cuda_graphs(); }, "graphs before backends");
    // A non-CPU runner sets the limit before model loading and retains it
    // for host work during serving. No CUDA initialization needed.
    at::set_num_threads(2);
    runner.initialize();
    require_throws<std::logic_error>([&] { runner.initialize(); }, "duplicate initialize");
    runner.alloc_memory_pool();
    require_throws<std::logic_error>([&] { runner.alloc_memory_pool(); }, "duplicate pools");
    runner.init_attention_backends();
    require_throws<std::logic_error>([&] { runner.init_attention_backends(); }, "duplicate backends");
    runner.init_cuda_graphs();
    require_throws<std::logic_error>([&] { runner.init_cuda_graphs(); }, "duplicate graphs");
    require(runner.stage() == qvac_grid::ModelRunner::Stage::kCudaGraphs, "startup incomplete");
    // Empty graph configuration and eager planning need no CUDA context.
    qvac_grid::ForwardBatch eager;
    eager.forward_mode = qvac_grid::ForwardMode::DECODE;
    (void)runner.forward(eager);
    require(eager.forward_metadata_ready && model->metadata_calls == 1, "runner did not plan eager metadata");
    (void)runner.forward(eager);
    require(model->metadata_calls == 1, "runner replanned prepared metadata");
    eager.forward_mode = qvac_grid::ForwardMode::IDLE;
    eager.forward_metadata_ready = false;
    (void)runner.forward(eager);
    require(model->metadata_calls == 1, "idle batch planned metadata");
    runner.release_cuda_graphs();
    require(runner.stage() == qvac_grid::ModelRunner::Stage::kAttentionBackends, "release did not permit recapture");
    runner.init_cuda_graphs();
    require(model->load_threads == 1 && at::get_num_threads() == 1,
            "non-CPU runner did not retain upstream's intra-op thread limit");
    require(runner.kv_pools().empty() && runner.state_pools().empty(), "pools were allocated");
    require(runner.kv_page_size() == 0 && runner.kv_page_table_entries() == 0, "page counters");
    require(!runner.has_active_sequences(), "a fresh runner has a sequence");

    // Runner pools are refused, with a message naming the reason.
    require_throws<std::logic_error>([&] { (void)runner.begin_kv_sequence(1, 4); },
                                     "begin_kv_sequence");
    require_throws<std::logic_error>([&] { runner.ensure_kv_capacity(1, 4); },
                                     "ensure_kv_capacity");

    // A request's sequence: start on recurrent slot 7 with 3 cached tokens,
    // place KV, extend it, follow a moved prefix, truncate.
    runner.begin_external_sequence(2, 7, 3);
    require(runner.kv_sequence_active(2) && runner.recurrent_state_active(2), "slot 2 inactive");
    require(runner.recurrent_state_slot(2) == 7, "recurrent slot");
    require(runner.request_token_locations(2).empty(), "new sequence has locations");
    runner.assign_kv_locations(2, 0, std::vector<std::int32_t>{10, 11, 12, 13});
    runner.assign_kv_locations(2, 4, std::vector<std::int32_t>{20, 21});
    runner.assign_kv_locations(2, 1, std::vector<std::int32_t>{30, 31});
    require(same(runner.request_token_locations(2), {10, 30, 31, 13, 20, 21}), "locations");
    require(runner.kv_sequence_length(2) == 6 && runner.kv_page_table_entries() == 6, "lengths");
    require_throws<std::invalid_argument>(
        [&] { runner.assign_kv_locations(2, 8, std::vector<std::int32_t>{1}); }, "gap");
    runner.truncate_kv_sequence(2, 4);
    require(same(runner.request_token_locations(2), {10, 30, 31, 13}), "truncate");
    require_throws<std::invalid_argument>([&] { runner.truncate_kv_sequence(2, 5); },
                                          "truncate past the end");
    require_throws<std::logic_error>([&] { runner.begin_external_sequence(2, 8, 0); },
                                     "slot started twice");
    require_throws<std::logic_error>(
        [&] { runner.assign_kv_locations(3, 0, std::vector<std::int32_t>{1}); },
        "placement for an inactive slot");

    // Recurrent-slot copies and clears go to the model's pool.
    runner.copy_recurrent_slot(7, 9);
    runner.clear_recurrent_slot(9);

    // Ending the sequence clears the slot and reports its recurrent slot.
    runner.end_kv_sequence(2);
    require(!runner.kv_sequence_active(2) && runner.kv_state_slot_cleared(2) &&
                runner.mamba_state_slot_cleared(2) && runner.request_token_locations(2).empty() &&
                runner.kv_page_table_entries() == 0,
            "slot 2 not cleared");
    require_throws<std::logic_error>([&] { (void)runner.recurrent_state_slot(2); },
                                     "recurrent slot of an inactive slot");

    runner.begin_external_sequence(1, 5, 0);
    runner.assign_kv_locations(1, 0, std::vector<std::int32_t>{40});
    runner.reset_state();
    require(!runner.has_active_sequences(), "reset kept a sequence");

    const std::vector<std::string> expected = {
        "prepare 2 3 7", "begin 2 3",   "assign 2 0 4", "assign 2 4 2", "assign 2 1 2",
        "copy 7 9",      "clear 9",     "end 2",        "prepare 2 0 7", "prepare 1 0 5",
        "begin 1 0",     "assign 1 0 1", "reset"};
    if (model->events != expected) {
      for (const auto& event : model->events) std::cerr << "event: " << event << '\n';
      throw std::runtime_error("unexpected model events");
    }
    std::cout << "model_runner_own_cache_smoke: ok\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "model_runner_own_cache_smoke: " << error.what() << '\n';
    return 1;
  }
}
