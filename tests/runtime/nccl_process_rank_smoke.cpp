#include <ATen/ATen.h>
#include <cuda_runtime_api.h>
#include <nccl.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fcntl.h>
#include <iostream>
#include <limits>
#include <memory>
#include <poll.h>
#include <signal.h>
#include <spawn.h>
#include <stdexcept>
#include <string>
#include <string_view>
#include <sys/wait.h>
#include <system_error>
#include <unistd.h>
#include <vector>
#include <variant>

#include "qvac_grid/kernels/aot_kernel_package.h"
#include "qvac_grid/distributed/custom_all_reduce_v2.h"
#include "qvac_grid/distributed/nccl_group.h"
#include "qvac_grid/distributed/flashinfer_allreduce.h"
#include "qvac_grid/model_executor/multi_device_cuda_graph.h"
#include "qvac_grid/kernels/package_kernels.h"
#include "qvac_grid/model_executor/runtime_options.h"
#include "qvac_grid/scheduler/scheduler_ipc.h"
#if defined(QVAC_GRID_TEST_LINEAR_COLLECTIVES)
#include "linear_collectives_checks.h"
#endif

#include <ATen/cuda/CUDAGraph.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#if defined(QVAC_GRID_TEST_SPEC_TP_SYNC)
#include "spec_tp_sync_checks.h"
#endif

extern char **environ;

namespace {

using Clock = std::chrono::steady_clock;
using namespace std::chrono_literals;
namespace ipc = qvac_grid::scheduler_ipc;

constexpr int kWorldSize = 2;
constexpr auto kBootstrapTimeout = 15s;
constexpr auto kOperationTimeout = 45s;
constexpr std::size_t kEncodedUniqueIdSize = sizeof(ncclUniqueId) * 2;

class UniqueFd {
public:
  UniqueFd() = default;
  explicit UniqueFd(int fd) : fd_(fd) {}
  ~UniqueFd() {
    if (fd_ >= 0)
      (void)::close(fd_);
  }

  UniqueFd(const UniqueFd &) = delete;
  UniqueFd &operator=(const UniqueFd &) = delete;

  int get() const { return fd_; }
  int release() {
    const int result = fd_;
    fd_ = -1;
    return result;
  }

private:
  int fd_ = -1;
};

struct Child {
  pid_t pid = -1;
  bool active = true;
};

class ChildSupervisor {
public:
  ~ChildSupervisor() { cleanup(); }

  void add(pid_t pid) {
    if (process_group_ < 0)
      process_group_ = pid;
    children_.push_back({pid, true});
  }

  pid_t process_group() const { return process_group_; }

  void wait_for_success(std::chrono::milliseconds timeout) {
    const auto deadline = Clock::now() + timeout;
    while (true) {
      bool any_active = false;
      for (Child &child : children_) {
        if (!child.active)
          continue;
        any_active = true;
        int status = 0;
        const pid_t result = ::waitpid(child.pid, &status, WNOHANG);
        if (result < 0 && errno == EINTR)
          continue;
        if (result < 0) {
          throw std::system_error(errno, std::generic_category(), "waitpid");
        }
        if (result == 0)
          continue;
        child.active = false;
        if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) {
          std::string message = "rank child " + std::to_string(child.pid);
          if (WIFSIGNALED(status)) {
            message += " died from signal " + std::to_string(WTERMSIG(status));
          } else {
            message +=
                " exited with status " + std::to_string(WEXITSTATUS(status));
          }
          throw std::runtime_error(message);
        }
      }
      if (!any_active)
        return;
      if (Clock::now() >= deadline) {
        throw std::runtime_error("process-rank NCCL operation timed out");
      }
      (void)::poll(nullptr, 0, 20);
    }
  }

private:
  void cleanup() noexcept {
    bool any_active = false;
    for (const Child &child : children_)
      any_active |= child.active;
    if (!any_active)
      return;

    if (process_group_ > 0)
      (void)::kill(-process_group_, SIGKILL);
    for (const Child &child : children_) {
      if (child.active)
        (void)::kill(child.pid, SIGKILL);
    }
    for (Child &child : children_) {
      if (!child.active)
        continue;
      int status = 0;
      while (::waitpid(child.pid, &status, 0) < 0 && errno == EINTR) {
      }
      child.active = false;
    }
  }

  pid_t process_group_ = -1;
  std::vector<Child> children_;
};

void check_cuda(cudaError_t status, const char *operation) {
  if (status != cudaSuccess) {
    throw std::runtime_error(std::string(operation) + ": " +
                             cudaGetErrorString(status));
  }
}

void check_nccl(ncclResult_t status, const char *operation) {
  if (status != ncclSuccess) {
    throw std::runtime_error(std::string(operation) + ": " +
                             ncclGetErrorString(status));
  }
}

int parse_nonnegative_integer(const char *name) {
  const char *value = std::getenv(name);
  if (value == nullptr || *value == '\0') {
    throw std::runtime_error(std::string("missing environment variable: ") +
                             name);
  }
  char *end = nullptr;
  errno = 0;
  const long parsed = std::strtol(value, &end, 10);
  if (errno != 0 || end == value || *end != '\0' || parsed < 0 ||
      parsed > std::numeric_limits<int>::max()) {
    throw std::runtime_error(std::string("invalid environment variable: ") +
                             name);
  }
  return static_cast<int>(parsed);
}

std::string encode_unique_id(const ncclUniqueId &id) {
  constexpr char digits[] = "0123456789abcdef";
  const auto *bytes = reinterpret_cast<const unsigned char *>(&id);
  std::string encoded(kEncodedUniqueIdSize, '0');
  for (std::size_t index = 0; index < sizeof(ncclUniqueId); ++index) {
    encoded[index * 2] = digits[bytes[index] >> 4];
    encoded[index * 2 + 1] = digits[bytes[index] & 0x0f];
  }
  return encoded;
}

void set_nonblocking_close_on_exec(int fd) {
  const int descriptor_flags = ::fcntl(fd, F_GETFD);
  if (descriptor_flags < 0 ||
      ::fcntl(fd, F_SETFD, descriptor_flags | FD_CLOEXEC) < 0) {
    throw std::system_error(errno, std::generic_category(),
                            "fcntl(FD_CLOEXEC)");
  }
  const int status_flags = ::fcntl(fd, F_GETFL);
  if (status_flags < 0 || ::fcntl(fd, F_SETFL, status_flags | O_NONBLOCK) < 0) {
    throw std::system_error(errno, std::generic_category(),
                            "fcntl(O_NONBLOCK)");
  }
}

int bounded_poll(int fd, short events, Clock::time_point deadline,
                 const char *operation) {
  while (true) {
    const auto now = Clock::now();
    if (now >= deadline)
      throw std::runtime_error(std::string(operation) + " timed out");
    const auto remaining =
        std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now);
    pollfd descriptor{fd, events, 0};
    const int result = ::poll(&descriptor, 1,
                              std::max(1, static_cast<int>(remaining.count())));
    if (result < 0 && errno == EINTR)
      continue;
    if (result < 0) {
      throw std::system_error(errno, std::generic_category(), operation);
    }
    if (result == 0)
      continue;
    if ((descriptor.revents & POLLNVAL) != 0) {
      throw std::runtime_error(std::string(operation) + " invalid descriptor");
    }
    return descriptor.revents;
  }
}

void write_unique_id(int fd, std::string_view encoded) {
  const auto deadline = Clock::now() + kBootstrapTimeout;
  std::size_t offset = 0;
  while (offset != encoded.size()) {
    const int events =
        bounded_poll(fd, POLLOUT, deadline, "rank-zero bootstrap write");
    if ((events & (POLLERR | POLLHUP)) != 0) {
      throw std::runtime_error("rank-zero bootstrap pipe closed");
    }
    const ssize_t written =
        ::write(fd, encoded.data() + offset, encoded.size() - offset);
    if (written > 0) {
      offset += static_cast<std::size_t>(written);
    } else if (written < 0 &&
               (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK)) {
      continue;
    } else {
      throw std::system_error(written < 0 ? errno : EIO,
                              std::generic_category(),
                              "rank-zero bootstrap write");
    }
  }
}

std::string read_unique_id(int fd) {
  const auto deadline = Clock::now() + kBootstrapTimeout;
  std::string encoded(kEncodedUniqueIdSize, '\0');
  std::size_t offset = 0;
  while (offset != encoded.size()) {
    const int events =
        bounded_poll(fd, POLLIN, deadline, "parent bootstrap read");
    const ssize_t received =
        ::read(fd, encoded.data() + offset, encoded.size() - offset);
    if (received > 0) {
      offset += static_cast<std::size_t>(received);
      continue;
    }
    if (received == 0 || (events & (POLLERR | POLLHUP)) != 0) {
      throw std::runtime_error(
          "rank zero exited before relaying a complete NCCL unique ID");
    }
    if (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK)
      continue;
    throw std::system_error(errno, std::generic_category(),
                            "parent bootstrap read");
  }
  if (encoded.find_first_not_of("0123456789abcdef") != std::string::npos) {
    throw std::runtime_error("rank zero relayed an invalid NCCL unique ID");
  }
  return encoded;
}

void set_environment(const char *name, const std::string &value) {
  if (::setenv(name, value.c_str(), 1) != 0) {
    throw std::system_error(errno, std::generic_category(),
                            std::string("setenv(") + name + ")");
  }
}

std::string required_environment(const char *name) {
  const char *value = std::getenv(name);
  if (value == nullptr || *value == '\0')
    throw std::runtime_error(std::string("missing environment variable: ") +
                             name);
  return value;
}

void send_bounded(ipc::Socket &socket, const ipc::Message &message) {
  const auto deadline = Clock::now() + kBootstrapTimeout;
  while (!socket.try_send(message)) {
    if (Clock::now() >= deadline)
      throw std::runtime_error("all-reduce IPC send timed out");
    (void)::poll(nullptr, 0, 1);
  }
}

ipc::Message receive_bounded(ipc::Socket &socket) {
  if (!socket.poll(
          std::chrono::duration_cast<std::chrono::milliseconds>(
              kBootstrapTimeout))) {
    throw std::runtime_error("all-reduce IPC receive timed out");
  }
  return socket.receive();
}

ipc::AllreduceIpcHandles to_wire(
    const qvac_grid::FlashinferAllreduceIpcHandles &value) {
  ipc::AllreduceIpcHandles result;
  result.rank = value.rank;
  result.world_size = value.world_size;
  result.max_tokens = value.max_tokens;
  result.hidden_size = value.hidden_size;
  result.allocation_sizes.assign(value.allocation_sizes.begin(),
                                 value.allocation_sizes.end());
  if (value.available)
    result.handles.assign(value.handles.begin(), value.handles.end());
  result.available = value.available;
  result.error = value.error;
  return result;
}

qvac_grid::FlashinferAllreduceIpcHandles from_wire(
    const ipc::AllreduceIpcHandles &value) {
  qvac_grid::FlashinferAllreduceIpcHandles result;
  result.rank = value.rank;
  result.world_size = value.world_size;
  result.max_tokens = value.max_tokens;
  result.hidden_size = value.hidden_size;
  std::copy(value.allocation_sizes.begin(), value.allocation_sizes.end(),
            result.allocation_sizes.begin());
  if (value.available)
    std::copy(value.handles.begin(), value.handles.end(),
              result.handles.begin());
  result.available = value.available;
  result.error = value.error;
  return result;
}

std::shared_ptr<qvac_grid::FlashinferAllreduceRendezvous>
make_rendezvous(int rank, ipc::Socket &control, ipc::Socket &acknowledgement) {
  auto result = std::make_shared<qvac_grid::FlashinferAllreduceRendezvous>();
  result->exchange_handles =
      [rank, &control, &acknowledgement](
          const qvac_grid::FlashinferAllreduceIpcHandles &local) {
        ipc::Message peer;
        if (rank == 0) {
          peer = receive_bounded(acknowledgement);
          send_bounded(control, to_wire(local));
        } else {
          send_bounded(acknowledgement, to_wire(local));
          peer = receive_bounded(control);
        }
        if (!std::holds_alternative<ipc::AllreduceIpcHandles>(peer))
          throw std::runtime_error("expected all-reduce IPC handles");
        std::vector<qvac_grid::FlashinferAllreduceIpcHandles> ranks(kWorldSize);
        ranks[static_cast<std::size_t>(rank)] = local;
        const auto decoded =
            from_wire(std::get<ipc::AllreduceIpcHandles>(peer));
        ranks[static_cast<std::size_t>(decoded.rank)] = decoded;
        return ranks;
      };
  result->commit_mapping =
      [rank, &control, &acknowledgement](bool success,
                                        std::string_view error) {
        ipc::AllreduceIpcStatus local{
            rank, kWorldSize, ipc::AllreduceIpcPhase::Mapped, success,
            success ? std::string() : std::string(error)};
        if (rank == 0) {
          ipc::Message message = receive_bounded(acknowledgement);
          if (!std::holds_alternative<ipc::AllreduceIpcStatus>(message))
            throw std::runtime_error("expected mapped IPC status");
          const auto &peer = std::get<ipc::AllreduceIpcStatus>(message);
          const bool committed = success && peer.success && peer.rank == 1;
          ipc::AllreduceIpcStatus commit{
              0, kWorldSize, ipc::AllreduceIpcPhase::Mapped, committed,
              committed ? std::string()
                        : (!local.error.empty() ? local.error : peer.error)};
          if (!committed && commit.error.empty())
            commit.error = "mapping consensus failed";
          send_bounded(control, commit);
          if (!committed)
            throw std::runtime_error(commit.error);
        } else {
          send_bounded(acknowledgement, local);
          ipc::Message message = receive_bounded(control);
          if (!std::holds_alternative<ipc::AllreduceIpcStatus>(message) ||
              !std::get<ipc::AllreduceIpcStatus>(message).success) {
            throw std::runtime_error("mapping was not committed");
          }
        }
      };
  result->barrier =
      [rank, &control, &acknowledgement](
          qvac_grid::FlashinferAllreduceIpcPhase phase) {
        const auto wire_phase =
            phase == qvac_grid::FlashinferAllreduceIpcPhase::Quiesced
                ? ipc::AllreduceIpcPhase::Quiesced
                : ipc::AllreduceIpcPhase::Closed;
        ipc::AllreduceIpcStatus local{rank, kWorldSize, wire_phase, true, ""};
        if (rank == 0) {
          ipc::Message message = receive_bounded(acknowledgement);
          if (!std::holds_alternative<ipc::AllreduceIpcStatus>(message) ||
              std::get<ipc::AllreduceIpcStatus>(message).phase != wire_phase)
            throw std::runtime_error("shutdown barrier mismatch");
          send_bounded(control, local);
        } else {
          send_bounded(acknowledgement, local);
          ipc::Message message = receive_bounded(control);
          if (!std::holds_alternative<ipc::AllreduceIpcStatus>(message) ||
              std::get<ipc::AllreduceIpcStatus>(message).phase != wire_phase)
            throw std::runtime_error("shutdown barrier mismatch");
        }
      };
  return result;
}

// The process-rank CustomAllReduceV2 (QVAC_GRID_CUSTOM_ALL_REDUCE_V2_MANIFEST,
// the Qwen3.5 package): eager reductions, a captured reduction whose inputs
// are registered across the processes, and NcclGroup's dispatch, each
// against the exact bfloat16 sum.
int run_custom_all_reduce_child(int rank, int device, const std::string& manifest_path) {
  const std::filesystem::path manifest(manifest_path);
  if (!std::filesystem::is_regular_file(manifest)) {
    std::cout << "QVAC_GRID_TEST_SKIPPED: missing " << manifest_path << std::endl;
    return 0;
  }
  auto package = std::make_shared<const qvac_grid::AotKernelPackage>(
      qvac_grid::KernelManifest::from_file(manifest), manifest.parent_path());
  const qvac_grid::PackageKernels kernels(package, device);
  const std::string module = "custom_all_reduce_bf16_t_2_true";
  bool has_table = false;
  for (const auto& file : package->manifest().data_files())
    has_table |= file.name == "custom_all_reduce_v2";
  // Both ranks read the same package, so they skip together.
  if (!has_table || !kernels.has_module("communicator") || !kernels.has_module(module)) {
    std::cout << "QVAC_GRID_TEST_SKIPPED: package has no CustomAllReduceV2" << std::endl;
    return 0;
  }
  qvac_grid::NcclGroup group({device});
  int sm_count = 0;
  check_cuda(cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, device),
             "cudaDeviceGetAttribute");
  const auto table = qvac_grid::custom_all_reduce_v2_configs(
      kernels.data("custom_all_reduce_v2"), sm_count);
  qvac_grid::NcclGroup* group_pointer = &group;
  group.set_custom_all_reduce(std::make_unique<qvac_grid::CustomAllReduceV2>(
      qvac_grid::CustomAllReduceV2ProcessRank{
          device, rank, kWorldSize,
          [group_pointer](const std::vector<std::uint8_t>& bytes) {
            return group_pointer->all_gather_bytes(bytes);
          },
          group.symmetric_memory(), group.symmetric_workspaces()},
      table.at(kWorldSize),
      qvac_grid::CustomAllReduceV2Kernels{
          reinterpret_cast<void*>(kernels.tvm_function("communicator", "register_communicator")),
          reinterpret_cast<void*>(kernels.tvm_function(module, "all_reduce"))}));
  const at::TensorOptions options =
      at::TensorOptions().device(at::Device(at::kCUDA, device)).dtype(at::kBFloat16);
  // One rank's input: small multiples of 1/8, so the sum is exact in
  // bfloat16; every rank can rebuild every rank's input.
  const auto input_of = [&](int input_rank, std::int64_t rows, std::int64_t hidden,
                            int salt) {
    const at::Tensor index = at::arange(rows * hidden, at::TensorOptions().dtype(at::kLong));
    return ((index * 31 + input_rank * 17 + salt * 7) % 13 - 6).to(at::kFloat).div(8)
        .view({rows, hidden});
  };
  const auto expected_sum = [&](std::int64_t rows, std::int64_t hidden, int salt) {
    at::Tensor sum = at::zeros({rows, hidden}, at::TensorOptions().dtype(at::kFloat));
    for (int input_rank = 0; input_rank < kWorldSize; ++input_rank)
      sum += input_of(input_rank, rows, hidden, salt);
    return sum.to(at::kBFloat16);
  };
  const auto expect = [](bool condition, const std::string& what) {
    if (!condition) throw std::runtime_error("custom all-reduce check failed: " + what);
  };
  constexpr std::int64_t kHidden = 5120;
  // Eager.
  for (const std::int64_t rows : {std::int64_t{1}, std::int64_t{16}, std::int64_t{1600}}) {
    std::vector<at::Tensor> tensors{input_of(rank, rows, kHidden, 1).to(options)};
    const auto before = group.custom_all_reduce_calls();
    group.all_reduce_sum(tensors);
    check_cuda(cudaDeviceSynchronize(), "cudaDeviceSynchronize(eager)");
    expect(group.custom_all_reduce_calls() - before == 1, "eager dispatch rows " + std::to_string(rows));
    expect(at::equal(tensors.front().cpu(), expected_sum(rows, kHidden, 1)),
           "eager sum rows " + std::to_string(rows));
  }
  // Above 16 MiB NCCL takes the reduction.
  {
    std::vector<at::Tensor> tensors{input_of(rank, 2048, kHidden, 2).to(options)};
    const auto before = group.custom_all_reduce_calls();
    group.all_reduce_sum(tensors);
    check_cuda(cudaDeviceSynchronize(), "cudaDeviceSynchronize(nccl)");
    expect(group.custom_all_reduce_calls() == before, "NCCL dispatch above 16 MiB");
    expect(at::equal(tensors.front().cpu(), expected_sum(2048, kHidden, 2)), "NCCL sum");
  }
  // CUDA graph: the captured input is registered with every rank's address
  // of it (cudaIpc handles exchanged over the group).
  for (const std::int64_t rows : {std::int64_t{8}, std::int64_t{1000}}) {
    at::Tensor input = input_of(rank, rows, kHidden, 3).to(options);
    at::Tensor output;
    at::cuda::CUDAGraph graph;
    {
      auto capture = group.graph_capture();
      const auto stream = c10::cuda::getStreamFromPool(false, device);
      const c10::cuda::CUDAStreamGuard stream_guard(stream);
      // Warm up outside the capture, as graph runners do.
      {
        std::vector<at::Tensor> warm{input.clone()};
        group.all_reduce_sum(warm);
      }
      check_cuda(cudaDeviceSynchronize(), "cudaDeviceSynchronize(warmup)");
      graph.capture_begin();
      std::vector<at::Tensor> work{input.clone()};
      group.all_reduce_sum(work);
      output = work.front();
      graph.capture_end();
      capture.finish();
    }
    for (int iteration = 0; iteration < 4; ++iteration) {
      input.copy_(input_of(rank, rows, kHidden, 10 + iteration).to(options));
      check_cuda(cudaDeviceSynchronize(), "cudaDeviceSynchronize(input)");
      graph.replay();
      check_cuda(cudaDeviceSynchronize(), "cudaDeviceSynchronize(replay)");
      expect(at::equal(output.cpu(), expected_sum(rows, kHidden, 10 + iteration)),
             "graph replay rows " + std::to_string(rows) + " iteration " +
                 std::to_string(iteration));
    }
  }
  // Once startup completes, the server makes serving allocator segments
  // expandable and runs every step on the forward stream graphs replay on.
  // An eager collective on that stream, then a graph captured afterwards
  // (MultiDeviceCudaGraph holds ordinary segments while capturing, and must
  // still export its captured input through cudaIpc handles), stay exact.
  (void)qvac_grid::enable_serving_expandable_cuda_segments();
  qvac_grid::activate_serving_forward_stream(device);
  const auto forward_stream = qvac_grid::serving_forward_stream(device);
  expect(c10::cuda::getCurrentCUDAStream(device) == forward_stream,
         "serving activates the forward stream");
  {
    constexpr std::int64_t rows = 8;
    at::Tensor input = input_of(rank, rows, kHidden, 4).to(options);
    std::vector<at::Tensor> eager{input.clone()};
    group.all_reduce_sum(eager);
    expect(at::equal(eager.front().cpu(), expected_sum(rows, kHidden, 4)),
           "eager all-reduce on the forward stream");
    qvac_grid::MultiDeviceCudaGraph graph({device});
    auto capture = group.graph_capture();
    graph.capture([&] {
      std::vector<at::Tensor> work{input.clone()};
      group.all_reduce_sum(work);
      return work.front();
    }, true);
    capture.finish();
    for (int iteration = 0; iteration < 4; ++iteration) {
      input.copy_(input_of(rank, rows, kHidden, 20 + iteration).to(options));
      check_cuda(cudaDeviceSynchronize(), "cudaDeviceSynchronize(serving input)");
      graph.replay();
      graph.synchronize();
      expect(at::equal(graph.output().cpu(), expected_sum(rows, kHidden, 20 + iteration)),
             "graph captured after serving starts, iteration " + std::to_string(iteration));
    }
    expect(c10::cuda::getCurrentCUDAStream(device) == forward_stream,
           "graph replay keeps the forward stream current");
  }
  group.shutdown();
  return 0;
}

int run_rank_child() {
  const int rank = parse_nonnegative_integer("QVAC_GRID_TP_RANK");
  const char* offset_value = std::getenv("QVAC_GRID_NCCL_SMOKE_DEVICE_OFFSET");
  const int device_offset =
      offset_value == nullptr ? 0 : std::stoi(offset_value);
  const int device = rank + device_offset;
  if (rank >= kWorldSize ||
      device_offset < 0 ||
      parse_nonnegative_integer("QVAC_GRID_TP_WORLD_SIZE") != kWorldSize) {
    throw std::runtime_error("unexpected process-rank topology");
  }

  if (rank == 0) {
    const int bootstrap_fd =
        parse_nonnegative_integer("QVAC_GRID_NCCL_SMOKE_BOOTSTRAP_FD");
    ncclUniqueId unique_id{};
    check_nccl(ncclGetUniqueId(&unique_id), "ncclGetUniqueId(rank zero)");
    const std::string encoded = encode_unique_id(unique_id);
    write_unique_id(bootstrap_fd, encoded);
    (void)::close(bootstrap_fd);
    set_environment("QVAC_GRID_NCCL_UNIQUE_ID", encoded);
  }

  check_cuda(cudaSetDevice(device), "cudaSetDevice(rank child)");
  if (rank == 1 &&
      std::getenv("QVAC_GRID_NCCL_SMOKE_RANK1_EXIT_BEFORE_GROUP") != nullptr) {
    return 86;
  }
  if (const char *manifest = std::getenv("QVAC_GRID_CUSTOM_ALL_REDUCE_V2_MANIFEST"))
    return run_custom_all_reduce_child(rank, device, manifest);
  const char *module_value = std::getenv("QVAC_GRID_FLASHINFER_TRTLLM_COMM");
  const std::string module =
      module_value == nullptr ? std::string() : std::string(module_value);
  std::unique_ptr<ipc::Context> context;
  std::unique_ptr<ipc::Socket> control;
  std::unique_ptr<ipc::Socket> acknowledgement;
  std::shared_ptr<qvac_grid::FlashinferAllreduceRendezvous> rendezvous;
  if (!module.empty()) {
    context = std::make_unique<ipc::Context>();
    control = std::make_unique<ipc::Socket>(
        *context,
        rank == 0 ? ipc::SocketType::Push : ipc::SocketType::Pull);
    acknowledgement = std::make_unique<ipc::Socket>(
        *context,
        rank == 0 ? ipc::SocketType::Pull : ipc::SocketType::Push);
    const std::string control_endpoint =
        "ipc://" + required_environment("QVAC_GRID_AR_CONTROL_PATH");
    const std::string acknowledgement_endpoint =
        "ipc://" + required_environment("QVAC_GRID_AR_ACK_PATH");
    if (rank == 0) {
      control->bind(control_endpoint);
      acknowledgement->bind(acknowledgement_endpoint);
    } else {
      control->connect(control_endpoint);
      acknowledgement->connect(acknowledgement_endpoint);
    }
    rendezvous = make_rendezvous(rank, *control, *acknowledgement);
  }
  auto group_owner = std::make_shared<qvac_grid::NcclGroup>(
      std::vector<int>{device}, module, std::move(rendezvous), 128, 2560);
  auto& group = *group_owner;
#if defined(QVAC_GRID_TEST_SPEC_TP_SYNC)
  spec_tp_sync_checks(group_owner);
#endif
#if defined(QVAC_GRID_TEST_LINEAR_COLLECTIVES)
  linear_collectives_checks(group_owner);
#endif
  if (rank == 1 &&
      std::getenv("QVAC_GRID_NCCL_SMOKE_RANK1_EXIT_AFTER_MAPPING") != nullptr) {
    std::_Exit(87);
  }
  std::vector<at::Tensor> tensors{
      at::full(module.empty() ? at::IntArrayRef{1}
                              : at::IntArrayRef{1, 2560},
               static_cast<double>(rank + 1),
               at::TensorOptions()
                   .device(at::Device(at::kCUDA, device))
                   .dtype(module.empty() ? at::kFloat : at::kBFloat16))};
  group.all_reduce_sum(tensors);
  check_cuda(cudaDeviceSynchronize(), "cudaDeviceSynchronize(all-reduce)");

  const bool exact = at::all(tensors.front() == 3).item<bool>();
  if (!exact) {
    throw std::runtime_error("all-reduce did not return exact sums");
  }
  if (!module.empty() &&
      (!group.flashinfer_allreduce_enabled() ||
       group.flashinfer_allreduce_calls() != 1)) {
    throw std::runtime_error("process-rank custom all-reduce was not used");
  }
  for (const std::int64_t source : {0, 1}) {
    at::Tensor accepted = at::full({3, 5}, rank + 100,
        at::TensorOptions().device(at::Device(at::kCUDA, device)).dtype(at::kInt));
    group.broadcast(accepted, source);
    if (!accepted.eq(source + 100).all().item<bool>())
      throw std::runtime_error("broadcast did not preserve the source's acceptance");
  }
  if (module.empty()) {
    const auto options = at::TensorOptions()
                             .device(at::Device(at::kCUDA, device))
                             .dtype(at::kBFloat16);
    at::Tensor input = at::full({1, 2560}, rank + 1.0, options);
    at::Tensor output;
    at::cuda::CUDAGraph graph;
    const auto stream = c10::cuda::getStreamFromPool(false, device);
    {
      const c10::cuda::CUDAStreamGuard stream_guard(stream);
      std::vector<at::Tensor> warm{input.clone()};
      group.all_reduce_sum(warm);
      check_cuda(cudaStreamSynchronize(stream.stream()),
                 "cudaStreamSynchronize(graph warmup)");
      graph.capture_begin();
      std::vector<at::Tensor> work{input.clone()};
      group.all_reduce_sum(work);
      output = work.front();
      graph.capture_end();
      for (int iteration = 0; iteration < 4; ++iteration) {
        input.fill_(rank + iteration + 1.0);
        graph.replay();
        check_cuda(cudaStreamSynchronize(stream.stream()),
                   "cudaStreamSynchronize(graph replay)");
        const double expected = 2.0 * iteration + 3.0;
        if (!at::all(output == expected).item<bool>()) {
          throw std::runtime_error(
              "captured process-rank NCCL all-reduce was not exact");
        }
      }
    }
    // GroupCoordinator all_gatherv / reduce_scatterv / all_to_all_single with
    // unequal per-rank rows (Engram DP exchanges): row i of rank r holds
    // r * 100 + i.
    const auto ints = at::TensorOptions().device(at::Device(at::kCUDA, device)).dtype(at::kLong);
    const auto rows_of = [&](std::int64_t count, std::int64_t base) {
      return (at::arange(count, ints) + base).unsqueeze(1).repeat({1, 4}).contiguous();
    };
    const std::vector<std::int64_t> sizes{1, 3};
    at::Tensor gathered = at::empty({4, 4}, ints);
    group.all_gatherv(gathered, rows_of(sizes[rank], rank * 100), sizes);
    if (!gathered.equal(at::cat({rows_of(1, 0), rows_of(3, 100)})))
      throw std::runtime_error("all_gatherv did not concatenate every rank's rows");
    const auto floats = ints.dtype(at::kFloat);
    at::Tensor summand = ((at::arange(4, floats) + 1) * (rank + 1)).unsqueeze(1).repeat({1, 3}).contiguous();
    at::Tensor scattered = at::empty({sizes[rank], 3}, floats);
    group.reduce_scatterv(scattered, summand, sizes);
    const auto expected_sum = ((at::arange(4, floats) + 1) * 3).narrow(0, rank == 0 ? 0 : 1, sizes[rank]);
    if (!scattered.equal(expected_sum.unsqueeze(1).repeat({1, 3})))
      throw std::runtime_error("reduce_scatterv did not return this rank's summed rows");
    const std::vector<std::vector<std::int64_t>> sends{{1, 2}, {3, 1}};
    const std::vector<std::int64_t> receives = rank == 0 ? std::vector<std::int64_t>{1, 3}
                                                         : std::vector<std::int64_t>{2, 1};
    at::Tensor exchanged = at::empty({receives[0] + receives[1], 4}, ints);
    group.all_to_all_single(exchanged, rows_of(sends[rank][0] + sends[rank][1], rank * 100),
                            receives, sends[rank]);
    const auto expected_exchange = rank == 0 ? at::cat({rows_of(1, 0), rows_of(3, 100)})
                                             : at::cat({rows_of(2, 1), rows_of(1, 103)});
    if (!exchanged.equal(expected_exchange))
      throw std::runtime_error("all_to_all_single did not route rows by their splits");
  }
  group.shutdown();
  return 0;
}

bool is_replaced_environment(std::string_view entry) {
  constexpr std::string_view names[] = {
      "QVAC_GRID_TP_RANK",
      "QVAC_GRID_TP_WORLD_SIZE",           "QVAC_GRID_NCCL_UNIQUE_ID",
      "QVAC_GRID_NCCL_SMOKE_BOOTSTRAP_FD",
  };
  for (const std::string_view name : names) {
    if (entry.size() > name.size() && entry[name.size()] == '=' &&
        entry.substr(0, name.size()) == name) {
      return true;
    }
  }
  return false;
}

std::vector<std::string>
child_environment(int rank, const std::string &unique_id, int bootstrap_fd) {
  std::vector<std::string> result;
  for (char **entry = environ; entry != nullptr && *entry != nullptr; ++entry) {
    if (!is_replaced_environment(*entry))
      result.emplace_back(*entry);
  }
  result.emplace_back("QVAC_GRID_TP_RANK=" + std::to_string(rank));
  result.emplace_back("QVAC_GRID_TP_WORLD_SIZE=" + std::to_string(kWorldSize));
  if (!unique_id.empty())
    result.emplace_back("QVAC_GRID_NCCL_UNIQUE_ID=" + unique_id);
  if (bootstrap_fd >= 0) {
    result.emplace_back("QVAC_GRID_NCCL_SMOKE_BOOTSTRAP_FD=" +
                        std::to_string(bootstrap_fd));
  }
  return result;
}

std::string self_executable() {
  std::vector<char> path(4096);
  const ssize_t length =
      ::readlink("/proc/self/exe", path.data(), path.size() - 1);
  if (length < 0) {
    throw std::system_error(errno, std::generic_category(),
                            "readlink(/proc/self/exe)");
  }
  if (static_cast<std::size_t>(length) == path.size() - 1) {
    throw std::runtime_error("smoke executable path is too long");
  }
  return std::string(path.data(), static_cast<std::size_t>(length));
}

pid_t spawn_rank(const std::string &executable, int rank,
                 const std::string &unique_id, int bootstrap_read_fd,
                 int bootstrap_write_fd, int bootstrap_child_fd,
                 pid_t process_group) {
  std::vector<std::string> environment =
      child_environment(rank, unique_id, bootstrap_child_fd);
  std::vector<char *> environment_pointers;
  environment_pointers.reserve(environment.size() + 1);
  for (std::string &entry : environment)
    environment_pointers.push_back(entry.data());
  environment_pointers.push_back(nullptr);

  std::vector<std::string> arguments{executable, "--rank-child"};
  std::vector<char *> argument_pointers;
  for (std::string &argument : arguments)
    argument_pointers.push_back(argument.data());
  argument_pointers.push_back(nullptr);

  posix_spawn_file_actions_t actions;
  posix_spawn_file_actions_t *actions_pointer = nullptr;
  if (rank == 0) {
    int status = ::posix_spawn_file_actions_init(&actions);
    if (status != 0) {
      throw std::system_error(status, std::generic_category(),
                              "posix_spawn_file_actions_init");
    }
    if (status == 0)
      status = ::posix_spawn_file_actions_addclose(&actions, bootstrap_read_fd);
    if (status == 0)
      status = ::posix_spawn_file_actions_adddup2(&actions, bootstrap_write_fd,
                                                  bootstrap_child_fd);
    if (status == 0)
      status =
          ::posix_spawn_file_actions_addclose(&actions, bootstrap_write_fd);
    if (status != 0) {
      (void)::posix_spawn_file_actions_destroy(&actions);
      throw std::system_error(status, std::generic_category(),
                              "rank-zero posix_spawn file actions");
    }
    actions_pointer = &actions;
  }

  posix_spawnattr_t attributes;
  int status = ::posix_spawnattr_init(&attributes);
  if (status != 0) {
    if (rank == 0)
      (void)::posix_spawn_file_actions_destroy(&actions);
    throw std::system_error(status, std::generic_category(),
                            "posix_spawnattr_init");
  }
  if (status == 0) {
    status = ::posix_spawnattr_setflags(&attributes, POSIX_SPAWN_SETPGROUP);
  }
  if (status == 0) {
    status = ::posix_spawnattr_setpgroup(&attributes, process_group);
  }

  pid_t child = -1;
  if (status == 0) {
    status =
        ::posix_spawn(&child, executable.c_str(), actions_pointer, &attributes,
                      argument_pointers.data(), environment_pointers.data());
  }
  if (rank == 0)
    (void)::posix_spawn_file_actions_destroy(&actions);
  (void)::posix_spawnattr_destroy(&attributes);
  if (status != 0) {
    throw std::system_error(status, std::generic_category(),
                            "posix_spawn(rank child)");
  }
  return child;
}

int run_parent() {
#if !defined(__linux__)
  throw std::runtime_error("process-rank NCCL smoke requires Linux");
#else
  const std::string executable = self_executable();
  ipc::IpcEndpoint allreduce_control =
      ipc::IpcEndpoint::unique("qvac-grid-ar-control-smoke");
  ipc::IpcEndpoint allreduce_ack =
      ipc::IpcEndpoint::unique("qvac-grid-ar-ack-smoke");
  set_environment("QVAC_GRID_AR_CONTROL_PATH",
                  allreduce_control.path().string());
  set_environment("QVAC_GRID_AR_ACK_PATH", allreduce_ack.path().string());
  int descriptors[2]{-1, -1};
  if (::pipe(descriptors) != 0) {
    throw std::system_error(errno, std::generic_category(), "pipe");
  }
  UniqueFd bootstrap_read(descriptors[0]);
  UniqueFd bootstrap_write(descriptors[1]);
  set_nonblocking_close_on_exec(bootstrap_read.get());
  set_nonblocking_close_on_exec(bootstrap_write.get());

  int bootstrap_child_fd = 198;
  while (bootstrap_child_fd == bootstrap_read.get() ||
         bootstrap_child_fd == bootstrap_write.get()) {
    ++bootstrap_child_fd;
  }

  ChildSupervisor children;
  const pid_t rank_zero =
      spawn_rank(executable, 0, "", bootstrap_read.get(), bootstrap_write.get(),
                 bootstrap_child_fd, 0);
  children.add(rank_zero);
  (void)::close(bootstrap_write.release());

  const std::string unique_id = read_unique_id(bootstrap_read.get());
  (void)::close(bootstrap_read.release());

  const pid_t rank_one = spawn_rank(executable, 1, unique_id, -1, -1, -1,
                                    children.process_group());
  children.add(rank_one);
  children.wait_for_success(
      std::chrono::duration_cast<std::chrono::milliseconds>(
          std::getenv("QVAC_GRID_FLASHINFER_TRTLLM_COMM") ? 1800s : kOperationTimeout));
  const char* offset_value = std::getenv("QVAC_GRID_NCCL_SMOKE_DEVICE_OFFSET");
  const int device_offset =
      offset_value == nullptr ? 0 : std::stoi(offset_value);

  std::cout << "component=nccl_process_rank_smoke\n"
            << "world_size=2\n"
            << "devices=" << device_offset << "," << device_offset + 1 << "\n"
            << "parent_cuda_clean=true\n"
            << "rank_zero_unique_id_owner=true\n"
            << "all_reduce_expected_sum=3\n"
            << "all_reduce_exact=true\n"
            << "nccl_graph_exact="
            << (std::getenv("QVAC_GRID_FLASHINFER_TRTLLM_COMM") == nullptr &&
                        std::getenv("QVAC_GRID_CUSTOM_ALL_REDUCE_V2_MANIFEST") ==
                            nullptr
                    ? "true"
                    : "skipped")
            << "\n"
            << "flashinfer_process_rank="
            << (std::getenv("QVAC_GRID_FLASHINFER_TRTLLM_COMM") != nullptr
                    ? "true"
                    : "false")
            << "\n"
            << "custom_all_reduce_v2_process_rank="
            << (std::getenv("QVAC_GRID_CUSTOM_ALL_REDUCE_V2_MANIFEST") != nullptr
                    ? "true"
                    : "false")
            << "\n";
  return 0;
#endif
}

} // namespace

int main(int argc, char **argv) {
  try {
    if (argc == 2 && std::string_view(argv[1]) == "--rank-child") {
      return run_rank_child();
    }
    if (argc != 1)
      throw std::runtime_error("unexpected command-line arguments");
    return run_parent();
  } catch (const std::exception &error) {
    std::cerr << "qvac_grid_nccl_process_rank_smoke: " << error.what() << '\n';
    return 1;
  }
}
