#include "qvac_grid/distributed/reduce_scatter_rows.h"
#include "qvac_grid/model_executor/two_batch_overlap.h"
#include "qvac_grid/model_loader/safetensors.h"
#include <ATen/cuda/CUDAGraph.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime_api.h>
#include <nccl.h>
#include <spawn.h>
#include <signal.h>
#include <sys/wait.h>
#include <unistd.h>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <map>
#include <thread>

extern char** environ;
namespace {
at::Tensor load(const qvac_grid::SafetensorsFile& file, const std::string& name) {
  static const std::map<std::string, at::ScalarType> dtypes{
      {"U8", at::kByte}, {"I32", at::kInt}, {"I64", at::kLong}, {"F32", at::kFloat},
      {"F64", at::kDouble}, {"BF16", at::kBFloat16}};
  const qvac_grid::TensorInfo& info = file.tensor(name);
  const auto dtype = dtypes.find(info.dtype);
  if (dtype == dtypes.end()) throw std::runtime_error("unexpected fixture dtype " + info.dtype);
  at::Tensor host = at::empty(info.shape, at::TensorOptions().dtype(dtype->second));
  const auto bytes = file.data(name);
  if (bytes.size() != static_cast<std::size_t>(host.nbytes()))
    throw std::runtime_error("fixture size mismatch for " + name);
  std::memcpy(host.data_ptr(), bytes.data(), bytes.size());
  return host;
}

using namespace qvac_grid;
int run_child(const std::filesystem::path& directory, bool two_batch) {
  const int rank = std::stoi(std::getenv("QVAC_GRID_TP_RANK"));
  c10::cuda::CUDAGuard guard(rank);
  const c10::cuda::CUDAStreamGuard stream(c10::cuda::getStreamFromPool(false,rank));
  NcclGroup group({rank});
  SafetensorsFile fixture(directory / ("part" + std::to_string(rank) + ".safetensors"));
  const at::Device device(at::kCUDA,rank);
  auto input = load(fixture,"partial").to(device);
  auto expected = load(fixture,"returned").to(device);
  if (two_batch) {
    const auto captured_rows = expected.size(0);
    const auto world = group.world_size();
    const char* configured = std::getenv("QVAC_GRID_TEST_TBO_PREFILL_ROWS");
    const auto rows = configured ? std::stoll(configured) : captured_rows;
    TORCH_CHECK(rows >= 2, "two-batch test needs at least two rows per rank");
    if (rows != captured_rows) {
      // Preserve each rank's captured partials and run the actual collective
      // payload size. NCCL can choose different reduction orders by size.
      input = input.view({world, captured_rows, -1})
          .repeat({1, (rows + captured_rows - 1) / captured_rows, 1})
          .narrow(1, 0, rows).contiguous().view({world * rows, -1});
      expected = at::empty({rows, input.size(1)}, input.options());
      group.reduce_scatter_tensor(expected, input);
    }
    std::vector<std::int64_t> counts(world, rows), first(world, rows / 2);
    TwoBatchOverlap overlap(group, counts, first, rank);
    // Gather rank-owned rows, then replay each expert owner's actual partials.
    auto child_order = [&](const at::Tensor& parent) {
      auto ranked = parent.view({world, rows, -1});
      const auto split = rows / 2;
      return at::cat({ranked.narrow(1, 0, split).flatten(0, 1),
                      ranked.narrow(1, split, rows - split).flatten(0, 1)});
    };
    auto local = expected.clone();
    auto gathered = at::empty_like(input);
    group.all_gather_into_tensor(gathered, local);
    at::Tensor observed, observed_routes;
    auto route = [](const at::Tensor& x) { return x.narrow(1, 0, 1).contiguous(); };
    auto shared = [](const at::Tensor& x) { return at::zeros_like(x); };
    auto result = overlap.forward(local, route, shared, [&](const at::Tensor& x, const at::Tensor& routes) {
      observed = x.clone();
      observed_routes = routes.clone();
      return child_order(input);
    });
    auto expected_inputs = child_order(gathered);
    TORCH_CHECK(at::equal(observed_routes, route(expected_inputs)), "incorrect gathered routing rows");
    TORCH_CHECK(at::equal(observed.view(at::kShort), expected_inputs.view(at::kShort)),
                "gather row order differs on rank ", rank);
    const auto differences = result.view(at::kShort).ne(expected.view(at::kShort)).sum().item<int64_t>();
    std::cout << "rank " << rank << " differing return words " << differences
              << "/" << expected.numel() << std::endl;
    group.shutdown();
    return differences != 0;
  }
  auto work = at::empty_like(input);
  at::Tensor result;
  auto apply = [&] {
    work.copy_(input);
    result = reduce_scatter_owned_rows(group, work);
  };
  auto check = [&] {
    TORCH_CHECK(result.is_alias_of(work), "expected receive slot in the send buffer");
    TORCH_CHECK(at::equal(result.view(at::kShort), expected.view(at::kShort)),
                "pinned BF16 return differs on rank ",rank);
  };
  apply();
  check();
  at::cuda::CUDAGraph graph;
  {
    auto capture = group.graph_capture();
    graph.capture_begin();
    apply();
    graph.capture_end();
    capture.finish();
  }
  for (int repeat=0; repeat<3; ++repeat) {
    if (repeat) {
      input.neg_();
      group.reduce_scatter_tensor(expected, input);
    }
    graph.replay();
    check();
  }
  graph.reset();
  group.shutdown();
  return 0;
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
    if (argc != 3 && argc != 4) throw std::invalid_argument("usage: return_slot_test WORLD FIXTURE_DIR");
    const int world = std::stoi(argv[1]);
    if (world < 2) throw std::invalid_argument("needs at least two ranks");
    for (int rank = 0; rank < world; ++rank) {
      if (!std::filesystem::is_regular_file(std::filesystem::path(argv[2]) /
            ("part" + std::to_string(rank) + ".safetensors"))) {
        std::cout << "QVAC_GRID_TEST_SKIPPED: captured MoE partials missing\n";
        return 77;
      }
    }
    if (std::getenv("QVAC_GRID_TP_RANK")) return run_child(argv[2], argc == 4);
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices < world) {
      std::cout << "QVAC_GRID_TEST_SKIPPED: needs " << world << " GPUs\n";
      return 77;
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
      if (posix_spawn(&pid, "/proc/self/exe", nullptr, nullptr, child_argv.data(), envp.data()) != 0)
        throw std::runtime_error("posix_spawn failed");
      children.push_back(pid);
    }
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::minutes(15);
    int result = 0;
    bool skipped = false;
    std::size_t remaining = children.size();
    while (remaining > 0) {
      for (pid_t& pid : children) {
        if (pid < 0) continue;
        int status = 0;
        const pid_t done = waitpid(pid, &status, WNOHANG);
        if (done == 0) continue;
        if (done > 0 && WIFEXITED(status) && WEXITSTATUS(status) == 77) {
          skipped = true;
        } else if (done < 0 || !WIFEXITED(status) || WEXITSTATUS(status) != 0) {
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
    if (result == 0 && skipped) return 77;
    std::cout << (result == 0 ? "return_slot_test: passed" : "return_slot_test: FAILED")
              << " (world " << world << ")\n";
    return result;
  } catch (const std::exception& error) {
    std::cerr << "return_slot_test: " << error.what() << '\n';
    return 1;
  }
}
