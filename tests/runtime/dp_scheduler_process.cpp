#include "qvac_grid/managers/scheduler_launcher.h"
#include "qvac_grid/managers/scheduler_process.h"
#include "qvac_grid/distributed/cpu_group.h"
#include "qvac_grid/distributed/flashinfer_allreduce.h"

#include <cuda_runtime_api.h>
#include <nccl.h>
#include <sys/resource.h>
#include <unistd.h>

#include <algorithm>
#include <condition_variable>
#include <cstdlib>
#include <future>
#include <iostream>
#include <map>
#include <mutex>
#include <numeric>
#include <span>
#include <thread>
#include <variant>

// Test-only CPU execution. All production launch/IPC/receiver/supervisor code
// is linked unchanged; no model or device collective is claimed by this test.
// A slow rank-0 device initialization (fixture variable, milliseconds) must
// not fail followers that reach the step-signal rendezvous first.
extern "C" cudaError_t __wrap_cudaSetDevice(int device) {
  if (const char* delay = std::getenv("QVAC_GRID_TEST_RANK_ZERO_DELAY_MS"); delay && device == 0)
    std::this_thread::sleep_for(std::chrono::milliseconds(std::atoll(delay)));
  return cudaSuccess;
}
extern "C" ncclResult_t __wrap_ncclGetUniqueId(ncclUniqueId* id) {
  *id = {};
  return ncclSuccess;
}
namespace q = qvac_grid;
namespace ipc = q::scheduler_ipc;
using namespace std::chrono_literals;
void require(bool ok, const char* what) { if (!ok) throw std::runtime_error(what); }

class Execution final : public q::RankExecution {
public:
  Execution(const q::SchedulerProcessArguments& args,
            std::shared_ptr<q::FlashinferAllreduceRendezvous> rendezvous)
      : topology_(args.world_size, args.attn_dp_size), rank_(args.rank),
        hicache_(args.server_args.enable_hierarchical_cache),
        rendezvous_(std::move(rendezvous)) {
    q::FlashinferAllreduceIpcHandles handles;
    handles.rank = rank_; handles.world_size = args.world_size;
    handles.max_tokens = 1; handles.hidden_size = 16;
    handles.allocation_sizes = {static_cast<std::uint64_t>(args.world_size * 32),
        static_cast<std::uint64_t>(args.world_size * 1024),
        static_cast<std::uint64_t>(args.world_size * 96)};
    handles.error = "CPU transport fixture";
    auto all = rendezvous_->exchange_handles(handles);
    require(all.size() == static_cast<std::size_t>(args.world_size), "bootstrap crossed shard boundary");
    for (int rank = 0; rank < args.world_size; ++rank)
      require(all[rank].rank == rank, "bootstrap rank ordering");
    rendezvous_->commit_mapping(true, "");
    // A rank failing after the collective bootstrap (as a CUDA graph capture
    // failure does) must fail the parent's startup, not hang it.
    if (rank_ == 0 && std::getenv("QVAC_GRID_TEST_RANK_ZERO_STARTUP_FAULT"))
      throw std::runtime_error("fixture startup failure");
  }
  void set_grammar_sync(std::function<void(std::vector<std::uint8_t>&)> sync) override {
    grammar_ = std::move(sync);
  }
  void set_dp_attention(const q::ParallelTopology&, q::MLPSyncBatchInfo::Exchange exchange) override {
    exchange_ = std::move(exchange);
  }
  // Under DP attention the cache and its storage groups span one shard; host
  // sizing spans the world.
  void set_custom_cpu_groups(std::shared_ptr<q::CustomCpuGroupFactory> groups) override {
    custom_groups_ = std::move(groups);
  }
  void set_cpu_group(std::shared_ptr<q::CpuGroup> cache, std::shared_ptr<q::CpuGroup> world) override {
    const auto attn_tp = static_cast<int>(topology_.attn_tp_size());
    const auto shard_first = static_cast<std::int64_t>(rank_ - topology_.attn_tp_rank(rank_));
    require(cache->world_size() == attn_tp && cache->rank() == topology_.attn_tp_rank(rank_),
            "cache CPU group is not the attention-TP group");
    require(world->world_size() == topology_.tp_size() && world->rank() == rank_,
            "world CPU group is not the launch group");
    if (!hicache_) return;
    std::int64_t shard_min = rank_;
    cache->all_reduce_min(std::span<std::int64_t>(&shard_min, 1));
    require(shard_min == shard_first, "cache CPU group crossed a shard");
    double world_min = rank_ + 1.0;
    world->all_reduce_min(std::span<double>(&world_min, 1));
    require(world_min == 1.0, "world CPU group did not reach every rank");
    // The controller's prefetch-hit and completion groups.
    require(static_cast<bool>(custom_groups_) == (attn_tp > 1), "storage group reservation");
    if (!custom_groups_) return;
    std::vector<std::shared_ptr<q::CustomCpuGroup>> groups{custom_groups_->create(),
                                                           custom_groups_->create()};
    for (auto& group : groups) {
      require(group->world_size() == attn_tp, "storage group size");
      std::int64_t value = rank_;
      group->all_reduce_min(std::span<std::int64_t>(&value, 1));
      require(value == shard_first, "storage group crossed a shard");
    }
  }
  q::HiCacheStorageReqOutput handle_hicache_storage(const q::HiCacheStorageReqInput& req) override {
    require(hicache_, "storage control without HiCache");
    const auto shard = topology_.attn_dp_rank(rank_);
    const auto* attach = std::get_if<q::AttachHiCacheStorageReqInput>(&req.request);
    const bool fail = attach && attach->hicache_storage_backend == "fail-last" &&
                      shard == topology_.attn_dp_size() - 1;
    return {req.request_id, !fail, "dp" + std::to_string(shard)};
  }
  bool submit(const ipc::TokenizedGenerateReqInput& req) override {
    if (req.request_id == "crash" && topology_.attn_tp_rank(rank_) == 0) ::_exit(27);
    if (req.routed_dp_rank)
      require(*req.routed_dp_rank == topology_.attn_dp_rank(rank_), "request reached wrong shard");
    return requests_.emplace(req.request_id, req.sampling.max_new_tokens).second;
  }
  StepResult abort(const ipc::AbortReq& req) override {
    StepResult result;
    ipc::BatchTokenIDOutput output;
    for (auto it = requests_.begin(); it != requests_.end();) {
      if (req.abort_all || it->first == req.request_id) {
        append(output, it->first, true);
        it = requests_.erase(it);
      } else ++it;
    }
    if (!output.request_ids.empty()) result.output = std::move(output);
    return result;
  }
  StepResult execute_epoch(const ipc::SchedulerStep& step, PlanReady plan_ready) override {
    // Different shards intentionally have different grammar vectors. A
    // full-TP grammar exchange would reject or mix these independent queues.
    std::vector<std::uint8_t> grammar(requests_.size(), 1);
    if (grammar_) grammar_(grammar);
    q::MLPSyncBatchRow local;
    local.num_tokens = requests_.size();
    local.local_forward_mode = requests_.empty() ? q::ForwardMode::IDLE : q::ForwardMode::DECODE;
    local.is_shutting_down = std::any_of(step.inputs.begin(), step.inputs.end(), [](const auto& in) {
      return std::holds_alternative<ipc::Shutdown>(in);
    });
    auto sync = q::MLPSyncBatchInfo::synchronize(topology_, local, exchange_);
    StepResult result;
    result.epoch = step.epoch;
    result.should_exit = sync.any_shutting_down;
    if (result.should_exit) return result;
    if (plan_ready) plan_ready(step.epoch, std::to_string(requests_.size()));
    ipc::BatchTokenIDOutput output;
    for (auto it = requests_.begin(); it != requests_.end();) {
      if (--it->second == 0) {
        append(output, it->first, false);
        it = requests_.erase(it);
      } else ++it;
    }
    if (!output.request_ids.empty()) result.output = std::move(output);
    // Keep the fixture bounded and make timeout/deferred flush observable.
    std::this_thread::sleep_for(1ms);
    return result;
  }
  std::size_t active_request_count() const noexcept override { return requests_.size(); }
  std::vector<ipc::AbortReq> poll_timeout_aborts() const override {
    std::vector<ipc::AbortReq> result;
    for (const auto& [id, remaining] : requests_)
      if (id.starts_with("timeout")) result.push_back({id, false, "fixture timeout"});
    return result;
  }
  bool flush_cache() override {
    if (!requests_.empty()) return false;
    ++flush_count_;
    return true;
  }
  ipc::PoolCapacities pool_capacities() const noexcept override { return {64, 1, 1024, 0}; }
  q::LoadSnapshot get_loads() const override {
    q::LoadSnapshot result;
    result.timestamp = std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
    result.dp_rank = topology_.attn_dp_rank(rank_);
    result.num_running_reqs = requests_.size();
    result.num_total_tokens = requests_.size();
    return result;
  }
  void shutdown_collectives() override {
    rendezvous_->barrier(q::FlashinferAllreduceIpcPhase::Quiesced);
    rendezvous_->barrier(q::FlashinferAllreduceIpcPhase::Closed);
  }
private:
  void append(ipc::BatchTokenIDOutput& output, const std::string& id, bool abort) {
    output.request_ids.push_back(id);
    output.output_token_ids.push_back({static_cast<std::uint32_t>(topology_.attn_dp_rank(rank_)), flush_count_});
    output.output_logprobs.emplace_back();
    output.finish_reasons.push_back(ipc::FinishReason{abort ? ipc::FinishReasonKind::Abort : ipc::FinishReasonKind::Length});
    output.metrics.emplace_back();
  }
  q::ParallelTopology topology_;
  int rank_;
  bool hicache_;
  std::shared_ptr<q::CustomCpuGroupFactory> custom_groups_;
  std::uint32_t flush_count_ = 0;
  std::shared_ptr<q::FlashinferAllreduceRendezvous> rendezvous_;
  q::MLPSyncBatchInfo::Exchange exchange_;
  std::function<void(std::vector<std::uint8_t>&)> grammar_;
  std::map<std::string, unsigned> requests_;
};

int main(int argc, char** argv) {
  try {
    if (argc > 1 && std::string_view(argv[1]) == "--architecture") {
      auto args = q::parse_scheduler_process_arguments(argc - 2, argv + 2);
      return q::run_scheduler_process(args, [&](auto rendezvous) {
        return std::make_unique<Execution>(args, std::move(rendezvous));
      });
    }
    // FAULT: 0 none, 1 an attention leader dies while serving, 2 rank 0 fails
    // during startup (the group constructor must throw within the bound), 3
    // the frontend waits once its ranks are up (the caller SIGKILLs it).
    // HICACHE (optional): 1 reserves the cache's storage groups per shard.
    require(argc == 5 || argc == 6, "usage: fixture TP DP LOCAL_CONTROL FAULT [HICACHE]");
    const int tp = std::stoi(argv[1]), dp = std::stoi(argv[2]);
    const bool local = std::stoi(argv[3]);
    const int fault = std::stoi(argv[4]);
    rlimit no_core{0, 0}; ::setrlimit(RLIMIT_CORE, &no_core);
    ::setenv("QVAC_GRID_RANK_WORKER", argv[0], 1);
    if (fault == 2) ::setenv("QVAC_GRID_TEST_RANK_ZERO_STARTUP_FAULT", "1", 1);
    std::vector<int> devices(tp); std::iota(devices.begin(), devices.end(), 0);
    q::SchedulerProcessGroup::Options options;
    options.architecture = "fixture";
    options.parallel_config = q::ParallelConfig::local_tensor_parallel(devices);
    options.parallel_config.attn_dp_size = dp;
    options.enable_dp_attention_local_control_broadcast = local;
    options.consensus_timeout = 3s; options.startup_timeout = 30s;
    const bool hicache = argc == 6 && std::string_view(argv[5]) == "1";
    options.server_args.enable_hierarchical_cache = hicache;
    options.schedule.watchdog_timeout = 0;
    std::mutex mutex;
    std::condition_variable cv;
    std::map<std::string, std::vector<std::uint32_t>> outputs;
    std::string failure;
    q::SchedulerProcessGroup group(options, {
      [&](auto output) {
        std::lock_guard lock(mutex);
        for (std::size_t i = 0; i < output.request_ids.size(); ++i) {
          if (dp > 1 ? output.dp_rank != output.output_token_ids[i].at(0) : output.dp_rank.has_value())
            failure = "output metadata disagrees with executing shard";
          if (!outputs.emplace(output.request_ids[i], output.output_token_ids[i]).second)
            failure = "duplicate output from attention followers";
        }
        cv.notify_all();
      },
      [&](const auto& error) { std::lock_guard lock(mutex); failure = error; cv.notify_all(); },
      [&] { cv.notify_all(); }
    });
    std::cout << "PIDS";
    for (auto pid : group.process_ids()) std::cout << ' ' << pid;
    std::cout << std::endl;
    auto request = [&](std::string id, int shard, unsigned steps = 2) {
      ipc::TokenizedGenerateReqInput row;
      row.request_id = std::move(id); row.prompt_token_ids = {1, 2, 3};
      row.sampling.max_new_tokens = steps;
      if (dp > 1 && shard >= 0) row.routed_dp_rank = shard;
      return row;
    };
    auto wait = [&](const std::string& id, int shard) {
      std::unique_lock lock(mutex);
      require(cv.wait_for(lock, 10s, [&] { return outputs.contains(id) || !failure.empty(); }), "output timeout");
      if (!failure.empty()) throw std::runtime_error(failure);
      require(outputs.at(id).at(0) == static_cast<unsigned>(shard), "incorrect output shard");
    };
    require(fault != 2, "startup fault did not fail the group constructor");
    if (fault == 3) {
      std::this_thread::sleep_for(60s);
      throw std::runtime_error("the frontend was not killed");
    }
    if (fault == 1) {
      group.send(request("crash", dp - 1));
      std::this_thread::sleep_for(10s);
      throw std::runtime_error("supervisor did not fail on worker death");
    }
    group.send(request("unequal", dp - 1, 20));
    wait("unequal", dp - 1);
    ipc::BatchTokenizedGenerateReqInput batch;
    for (int i = 0; i < dp * 2; ++i) batch.batch.push_back(request("batch-" + std::to_string(i), i % dp, i + 1));
    group.send(batch);
    for (int i = 0; i < dp * 2; ++i) wait("batch-" + std::to_string(i), i % dp);
    group.send(request("HEALTH_CHECK-fixture", -1)); wait("HEALTH_CHECK-fixture", 0);
    group.send(request("round-robin", -1)); wait("round-robin", 0);
    // Timeout aborts must stay on the receiving shard, including nonzero leaders.
    group.send(request("timeout-local", dp - 1, 200)); wait("timeout-local", dp - 1);
    group.send(request("aborted", dp - 1, 5000));
    // Each shard's leader publishes its own load: one snapshot per DP rank,
    // in rank order, and only the busy shard reports the running request.
    for (const auto deadline = std::chrono::steady_clock::now() + 5s;;) {
      const auto loads = group.get_loads();
      require(loads.size() == static_cast<std::size_t>(dp), "one load snapshot per DP rank");
      std::int64_t running = 0;
      for (int shard = 0; shard < dp; ++shard) {
        require(loads[shard].dp_rank == shard, "load snapshots out of DP rank order");
        running += loads[shard].num_running_reqs;
      }
      if (running == 1 && loads.back().num_running_reqs == 1) break;
      require(std::chrono::steady_clock::now() < deadline, "the busy shard's load was not published");
      std::this_thread::sleep_for(10ms);
    }
    require(!group.flush_cache(0).success, "busy shard flush incorrectly succeeded");
    group.send(ipc::AbortReq{"aborted"}); wait("aborted", dp - 1);
    group.send(request("deferred", dp - 1, 30));
    require(group.flush_cache(5).success, "deferred flush did not wait for each shard");
    wait("deferred", dp - 1);
    group.send(request("flush-timeout", dp - 1, 5000));
    require(!group.flush_cache(.01).success, "deferred flush timeout was ignored");
    group.send(ipc::AbortReq{"flush-timeout"}); wait("flush-timeout", dp - 1);
    require(group.flush_cache(0).success, "idle flush failed");
    if (hicache) {
      // One reply per DP rank; attach/detach merge them (all must succeed,
      // messages joined), clear returns the first.
      const auto merged = group.hicache_storage({"", q::AttachHiCacheStorageReqInput{"file"}});
      require(merged.success, "attach merge failed");
      for (int shard = 0; shard < dp; ++shard)
        require(merged.message.find("dp" + std::to_string(shard)) != std::string::npos,
                "attach reply missing a shard");
      require(static_cast<int>(std::count(merged.message.begin(), merged.message.end(), '|')) == dp - 1,
              "attach replies are not joined once per shard");
      require(!group.hicache_storage({"", q::AttachHiCacheStorageReqInput{"fail-last"}}).success,
              "a failing shard did not fail the merged attach");
      require(group.hicache_storage({"", q::DetachHiCacheStorageReqInput{}}).success, "detach merge");
      const auto cleared = group.hicache_storage({"", q::ClearHiCacheReqInput{}});
      require(cleared.success && cleared.message.starts_with("dp") &&
              cleared.message.find('|') == std::string::npos, "clear returns one shard reply");
    }
    group.shutdown();
    { std::lock_guard lock(mutex); require(failure.empty(), failure.c_str()); }
    std::cout << "PASS TP" << tp << " DP" << dp << " local-control=" << local
              << " hicache=" << hicache << std::endl;
    return 0;
  } catch (const std::exception& e) { std::cerr << e.what() << std::endl; return 1; }
}
