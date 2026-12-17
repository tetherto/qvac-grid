#include "qvac_grid/speculative/eagle_worker.h"
#include <iostream>
#include <stdexcept>
using namespace qvac_grid;
namespace {
void require(bool ok) { if (!ok) throw std::runtime_error("EAGLE ownership/order failure"); }
struct Target final : TpModelWorker {
  explicit Target(std::vector<std::string>& e) : events(e) {}
  ~Target() override { events.push_back("target-destroy"); }
  std::vector<std::string>& events;
  Info info_;
  const Info& info() const noexcept override { return info_; }
  void set_device_timer(std::shared_ptr<DeviceTimer> t) override { throw std::logic_error("unexpected target call"); }
  ModelRunnerOutput forward(ForwardBatch& b) override { events.push_back("forward"); return {}; }
  std::unique_ptr<Sampler::Pending> launch_sample(at::Tensor& l, const SamplingBatchInfo& s) override { throw std::logic_error("unexpected target call"); }
  std::vector<SampledToken> collect_sample(Sampler::Pending& p) override { throw std::logic_error("unexpected target call"); }
  void begin_external_sequence(std::int64_t s, std::int64_t r, std::int64_t p) override { throw std::logic_error("unexpected target call"); }
  void assign_kv_locations(std::int64_t s, std::int64_t p, std::span<const std::int32_t> l) override { throw std::logic_error("unexpected target call"); }
  void assign_kv_locations_batch(std::span<const KvLocationWrite> w) override { events.push_back("batch-write"); }
  void end_kv_sequence(std::int64_t s) override { events.push_back("target-end"); }
  std::int64_t kv_sequence_length(std::int64_t s) const override { throw std::logic_error("unexpected target call"); }
  std::int64_t kv_page_table_entries() const override { throw std::logic_error("unexpected target call"); }
  void copy_recurrent_slot(std::int64_t s, std::int64_t t) override { throw std::logic_error("unexpected target call"); }
  void clear_recurrent_slot(std::int64_t s) override { throw std::logic_error("unexpected target call"); }
  void sync_kv_mapping(const SwaMappingUpdate&, std::span<const std::int64_t>) override {
    throw std::logic_error("unexpected target call");
  }
  std::optional<DecodeStep> launch_decode_step(std::span<const std::int64_t> s, std::span<const std::int64_t> p,
      std::span<const std::int64_t> t, std::span<const std::int64_t> k, const SamplingBatchInfo* a) override { throw std::logic_error("unexpected target call"); }
  void sample_decode_step(DecodeStep& s, const SamplingBatchInfo& a) override { throw std::logic_error("unexpected target call"); }
  std::vector<SampledToken> collect_decode_step(DecodeStep& s) override { throw std::logic_error("unexpected target call"); }
  std::int64_t max_decode_step_batch() const override { return 7; }
  std::optional<SpeculativeStep> launch_speculative_step(std::span<const std::int64_t> s, std::size_t n,
      std::span<const std::int64_t> t, std::int64_t i) override { throw std::logic_error("unexpected target call"); }
  std::optional<SpeculativeStep> launch_speculative_step(std::span<const std::int64_t>, std::size_t,
      std::span<const std::int64_t>, std::int64_t, const SamplingBatchInfo*,
      const std::function<void()>& barrier) override {
    events.push_back("sampled-step");
    barrier();
    return std::nullopt;
  }
  std::vector<SpeculativeModelOutput> peek_speculative_step(const SpeculativeStep&,
      std::span<const SpeculativeDecodeRequest>) override { events.push_back("peek"); return {}; }
  std::vector<SpeculativeModelOutput> collect_speculative_step(const SpeculativeStep& s,
      std::span<const SpeculativeDecodeRequest> r) override { throw std::logic_error("unexpected target call"); }
  std::int64_t max_speculative_step_batch() const override { throw std::logic_error("unexpected target call"); }
  std::vector<SpeculativeModelOutput> speculative_decode_greedy_batch(std::span<const SpeculativeDecodeRequest> r,
      std::size_t n, std::span<const std::int64_t> t, std::int64_t i) override { throw std::logic_error("unexpected target call"); }
  void extend_speculative_sequence(std::int64_t s, std::int64_t b, const at::Tensor& t,
      const at::Tensor& p, const at::Tensor& h, const at::Tensor& tail, bool seed) override { throw std::logic_error("unexpected target call"); }
  void extend_speculative_batch(std::span<const SpeculativePrefillRequest> r) override { throw std::logic_error("unexpected target call"); }
  void end_speculative_sequence(std::int64_t s) override { throw std::logic_error("unexpected target call"); }
  void truncate_kv_sequence(std::int64_t s, std::int64_t l) override { events.push_back("truncate"); }
  DecodeGraphState decode_cuda_graph_state() const override { throw std::logic_error("unexpected target call"); }
  std::size_t decode_cuda_graph_node_count(const DecodeGraphKey& k) const override { throw std::logic_error("unexpected target call"); }
  void invalidate_decode_cuda_graphs() override { throw std::logic_error("unexpected target call"); }
  bool flashinfer_allreduce_enabled() const override { throw std::logic_error("unexpected target call"); }
  std::uint64_t flashinfer_allreduce_calls() const override { throw std::logic_error("unexpected target call"); }
  void shutdown_collectives() override {
    require(!events.empty() && events.back() == "draft-destroy");
    events.push_back("collectives");
  }
};
struct Draft final : EagleDraftWorker {
  explicit Draft(std::vector<std::string>& e) : events(e) {}
  ~Draft() override { events.push_back("draft-destroy"); }
  std::vector<std::string>& events;
  void end_sequence(std::int64_t) override { events.push_back("draft-end"); }
  const PackageKernels& kernels() const override { throw std::logic_error("unexpected kernels"); }
  Sampler& sampler() override { throw std::logic_error("unexpected sampler"); }
};
}
int main() {
  try {
    std::vector<std::string> events;
    {
      auto target = std::make_unique<Target>(events);
      const auto* identity = &target->info();
      EagleWorker worker(std::move(target), std::make_unique<Draft>(events));
      require(&worker.info() == identity && worker.max_decode_step_batch() == 7);
      ForwardBatch batch;
      worker.forward(batch);
      worker.assign_kv_locations_batch({});
      worker.truncate_kv_sequence(1, 2);
      worker.end_kv_sequence(1);
      require(events == std::vector<std::string>{"forward","batch-write","truncate","draft-end","target-end"});
      worker.launch_speculative_step({}, 1, {}, 0, nullptr, [&] { events.push_back("barrier"); });
      worker.peek_speculative_step({}, {});
      require(std::vector<std::string>(events.end()-3, events.end()) ==
              std::vector<std::string>{"sampled-step", "barrier", "peek"});
      worker.shutdown_collectives();
    }
    require(events[events.size()-3] == "draft-destroy" &&
            events[events.size()-2] == "collectives" && events.back() == "target-destroy");
    events.clear();
    {
      EagleWorker worker(std::make_unique<Target>(events), std::make_unique<Draft>(events));
    }
    require(events == std::vector<std::string>{"draft-destroy","target-destroy"});
    bool rejected = false;
    try { EagleWorker invalid(nullptr, nullptr); }
    catch (const std::invalid_argument&) { rejected = true; }
    require(rejected);
    return 0;
  } catch (const std::exception& error) { std::cerr << error.what() << '\n'; return 1; }
}
