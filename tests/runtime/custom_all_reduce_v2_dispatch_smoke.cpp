// The shared custom all-reduce selection (dispatch_custom_allreduce) on a
// process-rank TP group of any world size, one rank per process, with the
// package's CustomAllReduceV2 kernels and table.
//
//   custom_all_reduce_v2_dispatch_smoke WORLD MANIFEST ARTIFACT_DIR [FIXTURE]
//
// Every rank checks that --disable-custom-all-reduce builds none, that a
// full-NVLink group gets CustomAllReduceV2 (its workspace in the group's
// symmetric memory, multicast where the devices have it), and then, through
// NcclGroup::all_reduce_sum's dispatch order:
//  * eager reductions of exactly representable bf16 inputs at 1-4096 rows
//    of 4096 and a narrower [3, 1000], against the exact sum, the custom
//    all-reduce taking every size its workspace covers and NCCL the rest;
//  * int64 token ids on NCCL;
//  * reductions captured in CUDA graphs inside graph_capture() and replayed
//    with new inputs.
// With FIXTURE (tools/upstream_reference/custom_all_reduce_v2_fixture.py),
// every rank instead replays SGLang's recorded inputs: should_custom_ar,
// the picked algorithm (eager and captured) and every output must match,
// bit for bit where the reference reproduces itself. A group without full
// NVLink or peer access reports itself skipped.

#include "qvac_grid/kernels/aot_kernel_package.h"
#include "qvac_grid/distributed/collective_topology.h"
#include "qvac_grid/distributed/custom_all_reduce_dispatch.h"
#include "qvac_grid/distributed/custom_all_reduce_v2.h"
#include "qvac_grid/model_loader/kernel_manifest.h"
#include "qvac_grid/distributed/nccl_group.h"
#include "qvac_grid/model_executor/model_runner.h"
#include "qvac_grid/mem_cache/kv_cache_configurator.h"
#include "qvac_grid/kernels/package_kernels.h"
#include "qvac_grid/model_loader/safetensors.h"
#include "qvac_grid/distributed/symm_workspace.h"
#include "qvac_grid/distributed/symmetric_memory.h"

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAGraph.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime_api.h>
#include <nccl.h>
#include <signal.h>
#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>

#include <chrono>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

extern char** environ;

namespace {

using qvac_grid::CustomAllReduceV2;
using qvac_grid::NcclGroup;

constexpr std::int64_t kHidden = 4096;

int failures = 0;

void check(bool condition, const std::string& what) {
  if (!condition) {
    ++failures;
    std::cerr << "FAIL: " << what << '\n';
  }
}

bool same_bits(const at::Tensor& a, const at::Tensor& b) {
  return a.sizes() == b.sizes() && a.scalar_type() == b.scalar_type() &&
         at::equal(a.cpu().contiguous().view(at::kShort), b.cpu().contiguous().view(at::kShort));
}

void synchronize(int device) {
  if (cudaSetDevice(device) != cudaSuccess || cudaDeviceSynchronize() != cudaSuccess)
    throw std::runtime_error("cudaDeviceSynchronize");
}

// One rank's input: multiples of 1/8 in [-6/8, 6/8], so every partial sum
// is exact in bfloat16; any rank can rebuild any rank's input.
at::Tensor exact_input(std::int64_t rank, at::IntArrayRef shape, std::int64_t salt) {
  std::int64_t count = 1;
  for (const auto dim : shape) count *= dim;
  const at::Tensor index = at::arange(count, at::TensorOptions().dtype(at::kLong));
  return ((index * 31 + rank * 17 + salt * 7) % 13 - 6).to(at::kFloat).div(8).view(shape);
}

at::Tensor exact_sum(std::int64_t world, at::IntArrayRef shape, std::int64_t salt) {
  at::Tensor sum = at::zeros(shape, at::TensorOptions().dtype(at::kFloat));
  for (std::int64_t rank = 0; rank < world; ++rank) sum += exact_input(rank, shape, salt);
  return sum.to(at::kBFloat16);
}

// custom_all_reduce_v2_pick as [algo, use_graph, use_multicast] (the
// fixture's encoding), -1 when NCCL takes the size.
std::vector<std::int64_t> pick(const CustomAllReduceV2& custom, std::int64_t nbytes,
                               bool graph) {
  const auto choice = qvac_grid::custom_all_reduce_v2_pick(custom.layout().config, nbytes, graph);
  if (!choice) return {-1, 0, 0};
  return {static_cast<std::int64_t>(choice->algo), choice->use_graph ? 1 : 0,
          choice->use_multicast ? 1 : 0};
}

std::string text(const std::vector<std::int64_t>& values) {
  std::string result = "[";
  for (std::size_t index = 0; index < values.size(); ++index)
    result += (index ? "," : "") + std::to_string(values[index]);
  return result + "]";
}

at::Tensor load(const qvac_grid::SafetensorsFile& file, const std::string& name) {
  const auto& info = file.tensor(name);
  const at::ScalarType type = info.dtype == "BF16" ? at::kBFloat16
                              : info.dtype == "I64" ? at::kLong
                                                    : at::kFloat;
  at::Tensor host = at::empty(info.shape, at::TensorOptions().dtype(type));
  const auto bytes = file.data(name);
  if (bytes.size() != static_cast<std::size_t>(host.nbytes()))
    throw std::runtime_error("fixture size mismatch for " + name);
  std::memcpy(host.data_ptr(), bytes.data(), bytes.size());
  return host;
}

std::vector<std::int64_t> values_of(const at::Tensor& tensor) {
  const at::Tensor host = tensor.cpu().to(at::kLong).contiguous();
  return {host.data_ptr<std::int64_t>(), host.data_ptr<std::int64_t>() + host.numel()};
}

// One reduction through the group: the reduced tensor and whether the
// custom all-reduce took it.
std::pair<at::Tensor, bool> reduce(NcclGroup& group, const at::Tensor& input) {
  std::vector<at::Tensor> values{input};
  const auto before = group.custom_all_reduce_calls();
  group.all_reduce_sum(values);
  synchronize(group.devices().front());
  return {values.front(), group.custom_all_reduce_calls() != before};
}

// Captures one reduction of `static_input` inside graph_capture() (eager
// warm-up first, as the graph runners do) and returns the graph and its
// output.
std::pair<std::unique_ptr<at::cuda::CUDAGraph>, at::Tensor> capture(NcclGroup& group,
                                                                    at::Tensor& static_input) {
  const int device = group.devices().front();
  auto graph = std::make_unique<at::cuda::CUDAGraph>();
  at::Tensor output;
  auto collectives = group.graph_capture();
  {
    const c10::cuda::CUDAStreamGuard stream_guard(c10::cuda::getStreamFromPool(false, device));
    std::vector<at::Tensor> warm{static_input.clone()};
    group.all_reduce_sum(warm);
    synchronize(device);
    graph->capture_begin();
    std::vector<at::Tensor> work{static_input};
    group.all_reduce_sum(work);
    output = work.front();
    graph->capture_end();
  }
  collectives.finish();
  return {std::move(graph), output};
}

void smoke_checks(NcclGroup& group, int rank, int world) {
  const int device = group.devices().front();
  const auto options = at::TensorOptions().device(at::kCUDA, device).dtype(at::kBFloat16);
  const auto& custom = *group.custom_all_reduce();
  const std::int64_t max_size = custom.layout().max_size;
  std::vector<std::vector<std::int64_t>> shapes;
  for (const std::int64_t rows : {1, 7, 64, 112, 113, 512, 1024, 2048, 4096})
    shapes.push_back({rows, kHidden});
  shapes.push_back({3, 1000});
  for (std::size_t index = 0; index < shapes.size(); ++index) {
    const auto& shape = shapes[index];
    const at::Tensor x = exact_input(rank, shape, static_cast<std::int64_t>(index)).to(options);
    const std::int64_t nbytes = x.numel() * 2;
    if (rank == 0) std::cerr << "collective eager " << text(shape) << '\n';
    const auto [out, took] = reduce(group, x);
    const std::string what = "eager " + text(shape);
    check(took == (nbytes <= max_size), what + " dispatch (custom all-reduce up to " +
                                            std::to_string(max_size) + " bytes)");
    check(same_bits(out, exact_sum(world, shape, static_cast<std::int64_t>(index))),
          what + " sum");
  }
  {
    const at::Tensor tokens =
        at::arange(16, at::TensorOptions().device(at::kCUDA, device).dtype(at::kLong)) + rank;
    const auto [out, took] = reduce(group, tokens);
    check(!took, "int64 token ids stay on NCCL");
    check(at::equal(out.cpu(), at::arange(16, at::kLong) * world + world * (world - 1) / 2),
          "int64 sum");
  }
  for (const std::int64_t rows : {1, 8, 40, 128, 1024}) {
    if (rank == 0) std::cerr << "collective graph rows=" << rows << '\n';
    at::Tensor static_input = exact_input(rank, {rows, kHidden}, 100).to(options);
    auto [graph, output] = capture(group, static_input);
    for (int replay = 0; replay < 3; ++replay) {
      static_input.copy_(exact_input(rank, {rows, kHidden}, 200 + replay).to(options));
      synchronize(device);
      group.barrier();
      graph->replay();
      synchronize(device);
      check(same_bits(output, exact_sum(world, {rows, kHidden}, 200 + replay)),
            "graph rows " + std::to_string(rows) + " replay " + std::to_string(replay));
    }
  }
  if (rank == 0)
    std::cout << "custom all-reduce dispatch: world=" << world << " max_size=" << max_size
              << " calls=" << group.custom_all_reduce_calls() << '\n';
}

void fixture_checks(NcclGroup& group, int rank, const std::string& path) {
  const int device = group.devices().front();
  const qvac_grid::SafetensorsFile fixture(path);
  const std::string prefix = "rank" + std::to_string(rank) + ".";
  const auto& custom = *group.custom_all_reduce();
  check(load(fixture, prefix + "admitted").item<std::int64_t>() == 1,
        "upstream admits CustomAllReduceV2 (can_use_custom_all_reduce_v2)");
  check(load(fixture, prefix + "multicast").item<std::int64_t>() ==
            (custom.layout().config.num_mc_blocks ? 1 : 0),
        "multicast matches upstream");
  int eager = 0, graphs = 0;
  for (; fixture.tensors().contains(prefix + "e" + std::to_string(eager) + ".input"); ++eager) {
    const std::string name = prefix + "e" + std::to_string(eager);
    const at::Tensor x = load(fixture, name + ".input").to(at::Device(at::kCUDA, device));
    const bool upstream_custom = load(fixture, name + ".custom").item<std::int64_t>() != 0;
    const auto [out, took] = reduce(group, x);
    check(took == upstream_custom, name + " should_custom_ar " + std::to_string(took) +
                                       " vs upstream " + std::to_string(upstream_custom));
    if (!upstream_custom) continue;
    const auto expected_pick = values_of(load(fixture, name + ".pick"));
    const auto native_pick = pick(custom, x.numel() * x.element_size(), false);
    check(native_pick == expected_pick,
          name + " pick " + text(native_pick) + " vs upstream " + text(expected_pick));
    const at::Tensor expected = load(fixture, name + ".output");
    if (load(fixture, name + ".deterministic").item<std::int64_t>() != 0) {
      check(same_bits(out, expected), name + " output bit for bit");
    } else {
      const double error = (out.cpu().to(at::kFloat) - expected.to(at::kFloat)).abs().max().item<double>();
      check(error <= expected.to(at::kFloat).abs().max().item<double>() * 1e-2,
            name + " output (upstream nondeterministic)");
    }
  }
  for (; fixture.tensors().contains(prefix + "g" + std::to_string(graphs) + ".pick"); ++graphs) {
    const std::string name = prefix + "g" + std::to_string(graphs);
    at::Tensor static_input =
        load(fixture, name + ".input0").to(at::Device(at::kCUDA, device));
    const auto expected_pick = values_of(load(fixture, name + ".pick"));
    const auto native_pick =
        pick(custom, static_input.numel() * static_input.element_size(), true);
    check(native_pick == expected_pick,
          name + " graph pick " + text(native_pick) + " vs upstream " + text(expected_pick));
    auto [graph, output] = capture(group, static_input);
    for (int replay = 0;
         fixture.tensors().contains(name + ".input" + std::to_string(replay)); ++replay) {
      static_input.copy_(load(fixture, name + ".input" + std::to_string(replay)));
      synchronize(device);
      group.barrier();
      graph->replay();
      synchronize(device);
      check(same_bits(output, load(fixture, name + ".output" + std::to_string(replay))),
            name + " graph replay " + std::to_string(replay) + " bit for bit");
    }
  }
  if (rank == 0)
    std::cout << "upstream fixture: " << eager << " eager and " << graphs
              << " captured reductions per rank\n";
}

std::string encode(const ncclUniqueId& id);

// Exercise workspace ownership independently of vocab-gather specialization
// coverage (the currently served vocabulary-gather package is TP8-only).
void workspace_checks(NcclGroup& group, int rank) {
  if (!group.custom_all_reduce()->uses_shared_workspace()) return;
  auto registry = group.symmetric_workspaces();
  auto retained = registry->request({"retained", 1, 0, 0});
  auto fit = registry->request({"late_fit", 1, 0, 0});
  check(retained.workspace == fit.workspace, "late fitting requests share storage");
  auto grown = registry->request({"late_growth",
      retained.workspace->capacity().push_slot_bytes + 1024, 0, 0});
  check(grown.workspace != retained.workspace, "late growth preserves existing storage");
  auto pending = registry->request({"pending", 1, 0, 0});
  check(pending.workspace == grown.workspace && !grown.workspace->finalized(),
        "pending requests share unfinalized storage");
  registry->finalize();
  auto isolated = std::make_shared<qvac_grid::SymmetricMemoryGroup>(group);
  check(isolated->name() != group.symmetric_memory()->name(), "group identity is unique");
  const auto exchange = [&](const auto& bytes) { return group.all_gather_bytes(bytes); };
  qvac_grid::SymmetricWorkspaceRegistry other(isolated, exchange);
  auto separate = other.request({"isolated", 1, 0, 0});
  check(separate.workspace != retained.workspace, "workspace stays within its group");
  other.finalize();
  other.close();
  other.close();
  qvac_grid::SymmetricWorkspaceRegistry mismatch(isolated, exchange);
  (void)mismatch.request({"rank_" + std::to_string(rank), 1, 0, 0});
  bool rejected = false;
  try { mismatch.finalize(); } catch (const std::runtime_error& error) {
    rejected = std::string(error.what()).find("requests differ across ranks") != std::string::npos;
  }
  check(rejected, "rank request disagreement rejects before allocation");
  mismatch.close();
  group.barrier();
  group.shutdown();
  group.shutdown();
  rejected = false;
  try { (void)retained.workspace->capacity(); } catch (const std::logic_error&) {
    rejected = true;
  }
  check(rejected, "retained lease cannot use storage after group shutdown");
  if (rank == 0) std::cout << "workspace identity/growth/agreement/shutdown passed\n";
}

int run_child(int world, const std::string& manifest, const std::string& artifacts,
              const std::string& fixture) {
  const int rank = std::stoi(std::getenv("QVAC_GRID_TP_RANK"));
  const c10::cuda::CUDAGuard guard(rank);
  auto package = std::make_shared<qvac_grid::AotKernelPackage>(
      qvac_grid::KernelManifest::from_file(manifest), artifacts);
  const qvac_grid::PackageKernels kernels(package, rank);
  qvac_grid::ModelRunnerConfig config;
  config.devices = {rank};
  config.profile_memory_before_load = true;
  config.collective_package = package.get();
  config.sampling_kernels = &kernels;
  config.disable_custom_all_reduce = true;
  auto runner = std::make_unique<qvac_grid::ModelRunner>(config);
  const auto devices = qvac_grid::collective_group_devices(*runner->group());
  check(static_cast<int>(devices.size()) == world && devices[rank] == rank,
        "collective_group_devices gathers every rank's device");
  check(!runner->group()->custom_all_reduce_enabled(), "--disable-custom-all-reduce builds none");
  if (!qvac_grid::is_full_nvlink(devices) || !qvac_grid::cuda_peer_access_available(devices)) {
    if (rank == 0)
      std::cout << "QVAC_GRID_TEST_SKIPPED: no full NVLink between the " << world
                << " GPUs (upstream builds no CustomAllReduceV2)\n";
    runner->group()->shutdown();
    return failures == 0 ? 0 : 1;
  }
  // Each communicator needs a fresh bootstrap ID. Exchange it while the
  // disabled-custom group is still alive, before testing the enabled group.
  ncclUniqueId next_id{};
  if (rank == 0 && ncclGetUniqueId(&next_id) != ncclSuccess)
    throw std::runtime_error("ncclGetUniqueId");
  const auto* id_bytes = reinterpret_cast<const std::uint8_t*>(&next_id);
  const auto ids = runner->group()->all_gather_bytes(
      {id_bytes, id_bytes + sizeof(next_id)});
  std::memcpy(&next_id, ids.front().data(), sizeof(next_id));
  const std::string next_encoded = encode(next_id);
  if (setenv("QVAC_GRID_NCCL_UNIQUE_ID", next_encoded.c_str(), 1) != 0)
    throw std::runtime_error("setenv NCCL bootstrap ID");
  runner->group()->shutdown();
  runner.reset();
  config.disable_custom_all_reduce = false;
  runner = std::make_unique<qvac_grid::ModelRunner>(config);
  NcclGroup& group = *runner->group();
  check(group.custom_all_reduce_enabled(), "a full-NVLink group gets CustomAllReduceV2");
  const auto available = qvac_grid::KVCacheConfigurator::minimum_available_bytes(config.devices, runner->group());
  check(runner->pre_model_load_available_bytes() == available,
        "memory baseline includes communicator warmup and custom workspace: baseline=" +
        std::to_string(runner->pre_model_load_available_bytes()) + " current=" + std::to_string(available));
  if (group.custom_all_reduce_enabled()) {
    if (fixture.empty())
      smoke_checks(group, rank, world);
    else
      fixture_checks(group, rank, fixture);
  }
  synchronize(rank);
  group.barrier();
  if (group.custom_all_reduce_enabled()) workspace_checks(group, rank);
  group.shutdown();
  return failures == 0 ? 0 : 1;
}

std::string encode(const ncclUniqueId& id) {
  static const char* digits = "0123456789abcdef";
  std::string result;
  const auto* bytes = reinterpret_cast<const unsigned char*>(&id);
  for (std::size_t index = 0; index < sizeof(id); ++index) {
    result += digits[bytes[index] >> 4];
    result += digits[bytes[index] & 15];
  }
  return result;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc < 4 || argc > 5)
      throw std::invalid_argument(
          "usage: custom_all_reduce_v2_dispatch_smoke WORLD MANIFEST ARTIFACT_DIR [FIXTURE]");
    const int world = std::stoi(argv[1]);
    const std::string fixture = argc == 5 ? argv[4] : "";
    if (std::getenv("QVAC_GRID_TP_RANK")) return run_child(world, argv[2], argv[3], fixture);
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices < world) {
      std::cout << "QVAC_GRID_TEST_SKIPPED: needs " << world << " GPUs\n";
      return 0;
    }
    if (!std::filesystem::is_regular_file(argv[2])) {
      std::cout << "QVAC_GRID_TEST_SKIPPED: missing " << argv[2] << '\n';
      return 0;
    }
    ncclUniqueId id;
    if (ncclGetUniqueId(&id) != ncclSuccess) throw std::runtime_error("ncclGetUniqueId");
    const std::string encoded = encode(id);
    std::vector<pid_t> children;
    for (int rank = 0; rank < world; ++rank) {
      std::vector<std::string> env_strings;
      for (char** entry = environ; *entry; ++entry) env_strings.emplace_back(*entry);
      env_strings.push_back("QVAC_GRID_TP_RANK=" + std::to_string(rank));
      env_strings.push_back("QVAC_GRID_TP_WORLD_SIZE=" + std::to_string(world));
      env_strings.push_back("QVAC_GRID_NCCL_UNIQUE_ID=" + encoded);
      std::vector<char*> envp;
      for (auto& entry : env_strings) envp.push_back(entry.data());
      envp.push_back(nullptr);
      std::vector<char*> child_argv(argv, argv + argc);
      child_argv.push_back(nullptr);
      pid_t pid = -1;
      if (posix_spawn(&pid, "/proc/self/exe", nullptr, nullptr, child_argv.data(),
                      envp.data()) != 0)
        throw std::runtime_error("posix_spawn failed");
      children.push_back(pid);
    }
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::minutes(10);
    int result = 0;
    std::size_t remaining = children.size();
    while (remaining > 0) {
      for (pid_t& pid : children) {
        if (pid < 0) continue;
        int status = 0;
        const pid_t done = waitpid(pid, &status, WNOHANG);
        if (done == 0) continue;
        if (done < 0 || !WIFEXITED(status) || WEXITSTATUS(status) != 0) {
          std::cerr << "rank process " << pid << " failed\n";
          result = 1;
          for (pid_t other : children)
            if (other > 0 && other != pid) kill(other, SIGKILL);
        }
        pid = -1;
        --remaining;
      }
      if (result != 0) break;
      if (std::chrono::steady_clock::now() > deadline) {
        for (pid_t pid : children)
          if (pid > 0) kill(pid, SIGKILL);
        throw std::runtime_error("rank processes timed out");
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
    for (pid_t pid : children)
      if (pid > 0) waitpid(pid, nullptr, 0);
    std::cout << (result == 0 ? "custom_all_reduce_v2_dispatch_smoke: passed"
                              : "custom_all_reduce_v2_dispatch_smoke: FAILED")
              << " (world " << world << ")\n";
    return result;
  } catch (const std::exception& error) {
    std::cerr << "custom_all_reduce_v2_dispatch_smoke: " << error.what() << '\n';
    return 1;
  }
}
