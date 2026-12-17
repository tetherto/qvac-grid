#include "qvac_grid/speculative/spec_info.h"
#include "qvac_grid/speculative/eagle_worker.h"
#include "qvac_grid/entrypoints/server_args.h"
#include "hicache_test_controller.h"
#include "qvac_grid/models/qwen4_exp/qwen_executable_model.h"

#include <cstdlib>
#include <iostream>
#include <stdexcept>

using namespace qvac_grid;
namespace {
void require(bool value) {
  if (!value) throw std::logic_error("speculative worker selection/transport changed");
}
// A construction sentinel: the CPU test never executes a model or sampler.
class Target final : public TpModelWorker {
 public:
  const Info& info() const noexcept override { return info_; }
  ModelRunnerOutput forward(ForwardBatch&) override { throw std::logic_error("unused forward"); }
  std::unique_ptr<Sampler::Pending> launch_sample(at::Tensor&, const SamplingBatchInfo&) override { return {}; }
  std::vector<SampledToken> collect_sample(Sampler::Pending&) override { return {}; }
  void begin_external_sequence(std::int64_t, std::int64_t, std::int64_t) override {}
  void assign_kv_locations(std::int64_t, std::int64_t, std::span<const std::int32_t>) override {}
  void end_kv_sequence(std::int64_t) override {}
  std::int64_t kv_sequence_length(std::int64_t) const override { return 0; }
  std::int64_t kv_page_table_entries() const override { return 0; }
  void copy_recurrent_slot(std::int64_t, std::int64_t) override {}
  void clear_recurrent_slot(std::int64_t) override {}
  std::optional<DecodeStep> launch_decode_step(std::span<const std::int64_t>, std::span<const std::int64_t>, std::span<const std::int64_t>, std::span<const std::int64_t>, const SamplingBatchInfo*) override { return {}; }
  void sample_decode_step(DecodeStep&, const SamplingBatchInfo&) override {}
  std::vector<SampledToken> collect_decode_step(DecodeStep&) override { return {}; }
  std::int64_t max_decode_step_batch() const override { return 0; }
  std::optional<SpeculativeStep> launch_speculative_step(std::span<const std::int64_t>, std::size_t, std::span<const std::int64_t>, std::int64_t) override { return {}; }
  std::vector<SpeculativeModelOutput> collect_speculative_step(const SpeculativeStep&, std::span<const SpeculativeDecodeRequest>) override { return {}; }
  std::int64_t max_speculative_step_batch() const override { return 0; }
  std::vector<SpeculativeModelOutput> speculative_decode_greedy_batch(std::span<const SpeculativeDecodeRequest>, std::size_t, std::span<const std::int64_t>, std::int64_t) override { return {}; }
  void extend_speculative_sequence(std::int64_t, std::int64_t, const at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&, bool) override {}
  void end_speculative_sequence(std::int64_t) override {}
  DecodeGraphState decode_cuda_graph_state() const override { return {}; }
  std::size_t decode_cuda_graph_node_count(const DecodeGraphKey&) const override { return 0; }
  void invalidate_decode_cuda_graphs() override {}
  bool flashinfer_allreduce_enabled() const override { return false; }
  std::uint64_t flashinfer_allreduce_calls() const override { return 0; }
  void shutdown_collectives() override {}
  // The cache is built from the target worker's pools.
  HiCacheDevicePools get_hicache_device_pools() const override { ++descriptor_reads; return {}; }
  static inline int descriptor_reads = 0;
 private:
  Info info_;
};
std::unique_ptr<TpModelWorker> target() { return std::make_unique<Target>(); }
class Draft final : public EagleDraftWorker {
 public:
  explicit Draft(bool& attached) : attached_(attached) {}
  void attach(EagleWorker&) override { attached_ = true; }
  void end_sequence(std::int64_t) override {}
  const PackageKernels& kernels() const override { throw std::logic_error("unused"); }
  Sampler& sampler() override { throw std::logic_error("unused"); }
 private:
  bool& attached_;
};
template<class F> void rejects(F f) {
  bool rejected = false;
  try { f(); } catch (const std::invalid_argument&) { rejected = true; }
  require(rejected);
}
}
int main() {
  try {
    // The worker selects the shared counter; selection itself never blocks
    // the host or consumes a layer event. Disabled/unregistered is a no-op.
    Target worker;
    std::vector<std::shared_ptr<hicache_test::Event>> events;
    LayerDoneCounter counter(2, [&] {
      auto event = std::make_shared<hicache_test::Event>();
      events.push_back(event); return event;
    });
    worker.set_hicache_consumer(1);
    require(counter.consumer_index() == -1);
    worker.register_hicache_layer_transfer_counter(&counter);
    for (int index : {0, 2, 1, -1, 0, -1}) {
      worker.set_hicache_consumer(index);
      require(counter.consumer_index() == index);
      for (const auto& event : events) require(event->queries == 0 && event->waits == 0);
    }
    worker.register_hicache_layer_transfer_counter(nullptr);
    worker.set_hicache_consumer(2);
    require(counter.consumer_index() == -1);
    ServerArgs args;
    for (const auto* name : {"", "none", "NONE"}) {
      args.speculative_algorithm = name;
      auto original = target(); auto* identity = original.get();
      require(create_worker(args, std::move(original)).get() == identity);
    }
    for (const auto* name : {"EAGLE", "NEXTN", "eagle"}) {
      args.speculative_algorithm = name;
      args.speculative_num_steps = 3; args.speculative_eagle_topk = 4;
      args.speculative_num_draft_tokens = 8;
      const auto copy = deserialize_server_args(serialize_server_args(args));
      require(copy.speculative_algorithm == name && copy.speculative_num_steps == 3 &&
          copy.speculative_eagle_topk == 4 && copy.speculative_num_draft_tokens == 8);
      bool attached = false;
      auto worker = create_worker(copy, target(), std::make_unique<Draft>(attached));
      require(dynamic_cast<EagleWorker*>(worker.get()) && attached);
      const int reads = Target::descriptor_reads;
      (void)worker->get_hicache_device_pools();
      require(Target::descriptor_reads == reads + 1);
      rejects([&] { (void)create_worker(copy, target()); });
    }
    args.speculative_algorithm = "DSPARK";
    bool called = false;
    auto original = target(); auto* identity = original.get();
    require(create_worker(args, std::move(original), {},
        [&](std::unique_ptr<TpModelWorker> worker) { called = true; return worker; }).get() == identity);
    require(called);
    rejects([&] { (void)create_worker(args, target()); });
    for (const auto* name : {"EAGLE3", "DFLASH", "invalid"}) {
      args.speculative_algorithm = name;
      rejects([&] { (void)create_worker(args, target()); });
    }
    args.speculative_algorithm = "NGRAM";
    // NGRAM selects the target runner, without constructing a model draft.
    // This CPU sentinel intentionally provides no runner or CUDA resources.
    bool requested_runner = false;
    try { (void)create_worker(args, target()); }
    catch (const std::logic_error& error) {
      requested_runner = std::string(error.what()) == "worker has no shared ModelRunner";
    }
    require(requested_runner);
    bool ngram_attached = false;
    rejects([&] { (void)create_worker(args, target(), std::make_unique<Draft>(ngram_attached)); });
    require(!ngram_attached);
    rejects([&] { (void)create_worker(args, {}); });
    args.speculative_algorithm = "none";
    bool attached = false;
    rejects([&] { (void)create_worker(args, target(), std::make_unique<Draft>(attached)); });
    // Root-inclusive widths survive independently of any inherited old transport.
    ::setenv("QVAC_GRID_SPECULATIVE_NUM_DRAFT_TOKENS", "invalid-stale-value", 1);
    QwenModelConfig config;
    for (std::int64_t width : {1, 2, 3, 4, 8}) {
      const auto layout = QwenExecutableModel::memory_layout(config, 2, 0, width);
      require(layout.speculative_verify_steps == (width > 1 ? width : 0));
    }
    ::unsetenv("QVAC_GRID_SPECULATIVE_NUM_DRAFT_TOKENS");
    std::cout << "worker factory, rank transport and explicit widths pass\n";
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n'; return 1;
  }
}
