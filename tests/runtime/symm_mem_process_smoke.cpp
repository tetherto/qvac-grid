// The symmetric-memory collectives on process-rank TP groups:
// MultimemAllGatherer (the multimem.st logits all-gather) and
// TorchSymmMemCommunicator (--enable-torch-symm-mem), one rank per process.
//
//   symm_mem_process_smoke WORLD MANIFEST ARTIFACT_DIR [FIXTURE]
//
// Every rank checks, eagerly and inside captured CUDA graphs:
//  * the gatherer's multimem path against the group's NCCL all-gather, bit
//    for bit, at 1..max_tokens rows, a narrower shard (strided view), the
//    NCCL fallback above max_tokens, and a capture before the buffer exists
//    (NCCL is kept and the buffer is built on the next eager call);
//  * the torch symmetric-memory all-reduce against an fp32 sum of the
//    gathered inputs, and graph replay against eager, bit for bit.
// With FIXTURE (tools/upstream_reference/symm_mem_fixture.py), every rank
// also replays SGLang's recorded inputs and must reproduce its outputs
// bit for bit where the fixture marks them deterministic.

#include "qvac_grid/kernels/aot_kernel_package.h"
#include "qvac_grid/model_loader/kernel_manifest.h"
#include "qvac_grid/distributed/multimem_all_gather.h"
#include "qvac_grid/distributed/nccl_group.h"
#include "qvac_grid/kernels/package_kernels.h"
#include "qvac_grid/model_loader/safetensors.h"
#include "qvac_grid/models/deepseek_v4/deepseek_aot_ops.h"
#include "qvac_grid/layers/logits_processor.h"
#include "qvac_grid/layers/vocab_parallel_embedding.h"

#include <ATen/ATen.h>
#include <ATen/CPUGeneratorImpl.h>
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
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

extern char** environ;

namespace {

using qvac_grid::MultimemAllGatherer;
using qvac_grid::NcclGroup;

int failures = 0;

void check(bool condition, const std::string& what) {
  if (!condition) {
    ++failures;
    std::cerr << "FAIL: " << what << '\n';
  }
}

bool same_bits(const at::Tensor& a, const at::Tensor& b) {
  return a.sizes() == b.sizes() &&
         at::equal(a.contiguous().view(at::kShort), b.contiguous().view(at::kShort));
}

at::Tensor input(std::int64_t rows, std::int64_t cols, std::int64_t rank, std::int64_t seed,
                 int device) {
  auto generator = at::detail::createCPUGenerator(static_cast<std::uint64_t>(seed * 1000 + rank));
  return at::randn({rows, cols}, generator, at::TensorOptions().dtype(at::kFloat))
      .to(at::kBFloat16)
      .to(at::Device(at::kCUDA, device));
}

void barrier_device(NcclGroup& group) {
  // A cross-rank sync between consecutive skip_entry_sync gathers, as the
  // decode step's all-reduces provide.
  std::vector<at::Tensor> token{at::zeros({1}, at::TensorOptions()
                                                    .device(at::kCUDA, group.devices().front())
                                                    .dtype(at::kFloat))};
  group.all_reduce_sum(token);
}

at::Tensor load(const qvac_grid::SafetensorsFile& file, const std::string& name, int device) {
  const auto& info = file.tensor(name);
  at::ScalarType type = info.dtype == "BF16" ? at::kBFloat16 : at::kFloat;
  at::Tensor host = at::empty(info.shape, at::TensorOptions().dtype(type));
  const auto bytes = file.data(name);
  if (bytes.size() != static_cast<std::size_t>(host.nbytes()))
    throw std::runtime_error("fixture size mismatch for " + name);
  std::memcpy(host.data_ptr(), bytes.data(), bytes.size());
  return host.to(at::Device(at::kCUDA, device));
}

void gather_checks(const std::shared_ptr<NcclGroup>& group, const qvac_grid::PackageKernels& kernels,
                   int rank, int world) {
  const int device = group->devices().front();
  constexpr std::int64_t kLocal = 32320;  // DeepSeek V4's TP4 vocab shard
  constexpr std::int64_t kMaxTokens = 128;
  // A capture before the first eager call keeps NCCL and builds nothing.
  {
    MultimemAllGatherer gatherer(group, kernels, kMaxTokens, true, false);
    at::Tensor x = input(4, kLocal, rank, 1, device);
    at::Tensor expected = group->all_gather(x).clone();
    at::cuda::CUDAGraph graph;
    at::Tensor out;
    {
      c10::cuda::CUDAStreamGuard stream_guard(c10::cuda::getStreamFromPool(false, device));
      graph.capture_begin();
      out = gatherer(x);
      graph.capture_end();
    }
    graph.replay();
    c10::cuda::getCurrentCUDAStream(device).synchronize();
    check(!gatherer.built() && !gatherer.disabled() && gatherer.nccl_calls() == 1,
          "capture before build must keep NCCL and leave the gatherer unbuilt");
    check(same_bits(out, expected), "pre-build captured gather");
    (void)gatherer(x);
    check(gatherer.built(), "first eager call builds the gatherer");
  }
  MultimemAllGatherer gatherer(group, kernels, kMaxTokens, true, false);
  for (const std::int64_t rows : {1, 2, 3, 8, 17, 64, 128}) {
    at::Tensor x = input(rows, kLocal, rank, rows, device);
    const auto before = gatherer.multimem_calls();
    at::Tensor out = gatherer(x).clone();
    at::Tensor expected = group->all_gather(x);
    check(gatherer.multimem_calls() == before + 1,
          "rows=" + std::to_string(rows) + " takes the multimem path");
    check(same_bits(out, expected), "multimem gather rows=" + std::to_string(rows));
  }
  {
    // A narrower shard than the buffer: the [T, tp_hidden] view is strided.
    at::Tensor x = input(5, 1024, rank, 99, device);
    at::Tensor out = gatherer(x);
    check(same_bits(out, group->all_gather(x)), "narrow-shard multimem gather");
    // Above max_tokens: NCCL.
    at::Tensor big = input(kMaxTokens + 1, kLocal, rank, 7, device);
    const auto nccl_before = gatherer.nccl_calls();
    check(same_bits(gatherer(big), group->all_gather(big)), "fallback gather");
    check(gatherer.nccl_calls() == nccl_before + 1, "rows above max_tokens use NCCL");
  }
  {
    // Graph capture after the build (the decode graphs): replay with new
    // contents, with the entry barrier skipped as LogitsProcessor does.
    MultimemAllGatherer logits(group, kernels, kMaxTokens, true, true);
    at::Tensor x = input(8, kLocal, rank, 3, device);
    (void)logits(x);
    barrier_device(*group);
    at::cuda::CUDAGraph graph;
    at::Tensor out;
    {
      c10::cuda::CUDAStreamGuard stream_guard(c10::cuda::getStreamFromPool(false, device));
      graph.capture_begin();
      out = logits(x);
      graph.capture_end();
    }
    for (std::int64_t step = 0; step < 4; ++step) {
      x.copy_(input(8, kLocal, rank, 10 + step, device));
      barrier_device(*group);
      graph.replay();
      at::Tensor got = out.clone();
      barrier_device(*group);
      check(same_bits(got, group->all_gather(x)),
            "captured multimem gather replay " + std::to_string(step));
    }
  }
  if (rank == 0)
    std::cout << "multimem all-gather: world=" << world << " multimem calls "
              << gatherer.multimem_calls() << ", nccl calls " << gatherer.nccl_calls() << '\n';
}

// Exercise the logits boundary with the production gather/copy callbacks. Two
// projections share the symmetric buffer, so the first result must survive
// the second gather. NCCL supplies an independent full-vocabulary reference.
void logits_boundary_checks(const std::shared_ptr<NcclGroup>& group,
                            const qvac_grid::PackageKernels& kernels,
                            const qvac_grid::AotKernelPackage& package,
                            int rank, int world) {
  constexpr std::int64_t local_vocab = 32320, hidden_size = 4096;
  qvac_grid::ParallelLMHead head(local_vocab * world, hidden_size,
      {.device = at::Device(at::kCUDA, rank), .tp_group = {rank, world},
       .kernels = &kernels});
  head.param("weight").data.copy_(input(local_vocab, hidden_size, rank, 101, rank));
  qvac_grid::DeepseekAotOps ops(package, rank);
  qvac_grid::LogitsProcessor processor({.vocab_size = local_vocab * world});
  MultimemAllGatherer gatherer(group, kernels, 128, true, true);
  auto project = [&](const at::Tensor& hidden) {
    return processor._get_logits(hidden,
        {[&](const at::Tensor& x) { return head.logits(x); }},
        [&](const std::vector<at::Tensor>& shards) {
          return gatherer(shards.front().contiguous());
        }, [&](const at::Tensor& x) {
          return ops.cast_to_float32_logits(x.contiguous());
        });
  };
  int checked = 0;
  for (const int rows : {1, 2, 4, 8, 12, 5, 10, 20, 40, 60}) {
    auto first = input(rows, hidden_size, 0, rows, rank);
    auto second = input(rows, hidden_size, 0, rows + 1, rank);
    at::Tensor first_out, second_out;
    auto forward = [&] {
      barrier_device(*group);
      first_out = project(first);
      barrier_device(*group);
      second_out = project(second);
    };
    auto verify = [&] {
      for (const auto& pair : {std::make_pair(first, first_out),
                               std::make_pair(second, second_out)}) {
        barrier_device(*group);
        auto local = at::matmul(pair.first, head.param("weight").data.t());
        auto expected = ops.cast_to_float32_logits(group->all_gather(local).contiguous());
        check(same_bits(pair.second, expected),
              "shared logits boundary rows=" + std::to_string(rows));
        ++checked;
      }
    };
    forward();
    verify();
    at::cuda::CUDAGraph graph;
    c10::cuda::getCurrentCUDAStream(rank).synchronize();
    {
      c10::cuda::CUDAStreamGuard stream_guard(c10::cuda::getStreamFromPool(false, rank));
      graph.capture_begin();
      forward();
      graph.capture_end();
    }
    for (int replay = 0; replay < 3; ++replay) {
      first.copy_(input(rows, hidden_size, 0, 200 + replay, rank));
      second.copy_(input(rows, hidden_size, 0, 300 + replay, rank));
      graph.replay();
      verify();
    }
  }
  check(gatherer.built() && gatherer.multimem_calls() > 0,
        "shared logits boundary uses multimem");
  std::cout << "shared logits boundary: rank=" << rank << " world=" << world
            << " checks=" << checked << " failures=" << failures << '\n';
}

at::Tensor reduce_reference(NcclGroup& group, const at::Tensor& x, int world) {
  at::Tensor flat = x.reshape({1, -1}).contiguous();
  at::Tensor gathered = group.all_gather(flat).view({world, -1});
  return gathered.to(at::kFloat).sum(0).view(x.sizes());
}

void reduce_checks(const std::shared_ptr<NcclGroup>& group, int rank, int world) {
  const int device = group->devices().front();
  group->enable_torch_symm_mem();
  check(group->torch_symm_mem_enabled(), "torch symmetric memory enabled on this topology");
  if (!group->torch_symm_mem_enabled()) return;
  for (const std::int64_t rows : {1, 7, 128, 2048, 8192}) {
    at::Tensor x = input(rows, 4096, rank, 50 + rows, device);
    at::Tensor reference = reduce_reference(*group, x, world);
    std::vector<at::Tensor> values{x.clone()};
    const auto before = group->torch_symm_mem_calls();
    group->all_reduce_sum(values);
    check(group->torch_symm_mem_calls() == before + 1,
          "rows=" + std::to_string(rows) + " takes the symmetric-memory all-reduce");
    const double error = (values.front().to(at::kFloat) - reference).abs().max().item<double>();
    const double scale = reference.abs().max().item<double>();
    check(error <= scale * 1e-2, "symm-mem all-reduce rows=" + std::to_string(rows) +
                                     " error " + std::to_string(error));
  }
  // fp32 is not the buffer's dtype: NCCL.
  {
    std::vector<at::Tensor> values{input(4, 64, rank, 1, device).to(at::kFloat)};
    const auto before = group->torch_symm_mem_calls();
    group->all_reduce_sum(values);
    check(group->torch_symm_mem_calls() == before, "fp32 all-reduce stays on NCCL");
  }
  // Graph replay equals eager.
  at::Tensor x = input(16, 4096, rank, 5, device);
  std::vector<at::Tensor> eager{x.clone()};
  group->all_reduce_sum(eager);
  at::Tensor staged = x.clone();
  at::cuda::CUDAGraph graph;
  std::vector<at::Tensor> captured;
  {
    c10::cuda::CUDAStreamGuard stream_guard(c10::cuda::getStreamFromPool(false, device));
    captured = {staged};
    graph.capture_begin();
    group->all_reduce_sum(captured);
    graph.capture_end();
  }
  for (int step = 0; step < 3; ++step) {
    staged.copy_(x);
    graph.replay();
    c10::cuda::getCurrentCUDAStream(device).synchronize();
    check(same_bits(captured.front(), eager.front()),
          "captured symm-mem all-reduce replay " + std::to_string(step));
  }
  if (rank == 0)
    std::cout << "torch symm-mem all-reduce: world=" << world << " calls "
              << group->torch_symm_mem_calls() << '\n';
}

void fixture_checks(const std::shared_ptr<NcclGroup>& group,
                    const qvac_grid::PackageKernels& kernels, int rank,
                    const std::string& path) {
  const int device = group->devices().front();
  const qvac_grid::SafetensorsFile fixture(path);
  const std::string prefix = "rank" + std::to_string(rank) + ".";
  int gathers = 0, reduces = 0;
  MultimemAllGatherer gatherer(group, kernels, 128, true, false);
  for (; fixture.tensors().contains(prefix + "ag" + std::to_string(gathers) + ".input");
       ++gathers) {
    const std::string name = prefix + "ag" + std::to_string(gathers);
    at::Tensor x = load(fixture, name + ".input", device);
    at::Tensor expected = load(fixture, name + ".output", device);
    check(same_bits(gatherer(x), expected), "upstream all-gather case " + name);
  }
  check(gatherer.multimem_calls() == static_cast<std::uint64_t>(gathers),
        "every fixture gather takes the multimem path");
  for (; fixture.tensors().contains(prefix + "ar" + std::to_string(reduces) + ".input");
       ++reduces) {
    const std::string name = prefix + "ar" + std::to_string(reduces);
    std::vector<at::Tensor> values{load(fixture, name + ".input", device)};
    at::Tensor expected = load(fixture, name + ".output", device);
    const bool deterministic =
        load(fixture, name + ".deterministic", device).cpu().item<float>() != 0.0f;
    group->all_reduce_sum(values);
    if (deterministic)
      check(same_bits(values.front(), expected), "upstream all-reduce case " + name);
    else
      check((values.front().to(at::kFloat) - expected.to(at::kFloat)).abs().max().item<double>() <=
                expected.to(at::kFloat).abs().max().item<double>() * 1e-2,
            "upstream all-reduce case " + name + " (upstream nondeterministic)");
  }
  if (rank == 0)
    std::cout << "upstream fixture: " << gathers << " all-gathers, " << reduces
              << " all-reduces per rank\n";
}

int run_child(int world, const std::string& manifest, const std::string& artifacts,
              const std::string& fixture) {
  const int rank = std::stoi(std::getenv("QVAC_GRID_TP_RANK"));
  c10::cuda::CUDAGuard guard(rank);
  auto group = std::make_shared<NcclGroup>(std::vector<int>{rank});
  auto package = std::make_shared<qvac_grid::AotKernelPackage>(
      qvac_grid::KernelManifest::from_file(manifest), artifacts);
  qvac_grid::PackageKernels kernels(package, rank);
  gather_checks(group, kernels, rank, world);
  logits_boundary_checks(group, kernels, *package, rank, world);
  if (!fixture.empty()) group->enable_torch_symm_mem();
  if (!fixture.empty()) fixture_checks(group, kernels, rank, fixture);
  else reduce_checks(group, rank, world);
  c10::cuda::getCurrentCUDAStream(rank).synchronize();
  group->barrier();
  group->shutdown();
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
          "usage: symm_mem_process_smoke WORLD MANIFEST ARTIFACT_DIR [FIXTURE]");
    const int world = std::stoi(argv[1]);
    const std::string fixture = argc == 5 ? argv[4] : "";
    if (std::getenv("QVAC_GRID_TP_RANK"))
      return run_child(world, argv[2], argv[3], fixture);
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices < world) {
      std::cout << "QVAC_GRID_TEST_SKIPPED: needs " << world << " GPUs\n";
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
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::minutes(15);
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
    std::cout << (result == 0 ? "symm_mem_process_smoke: passed" : "symm_mem_process_smoke: FAILED")
              << " (world " << world << ")\n";
    return result;
  } catch (const std::exception& error) {
    std::cerr << "symm_mem_process_smoke: " << error.what() << '\n';
    return 1;
  }
}
