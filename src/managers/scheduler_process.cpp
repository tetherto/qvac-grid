#include "qvac_grid/constrained/grammar_sync.h"
#include "qvac_grid/distributed/cpu_group.h"
#include "qvac_grid/managers/scheduler_process.h"
#include "qvac_grid/managers/scheduler_launcher.h"
#include "worker_exit_status.h"
#include "qvac_grid/managers/scheduler_components/dp_attn.h"

#include "qvac_grid/distributed/flashinfer_allreduce.h"
#include "qvac_grid/distributed/rank_consensus_checker.h"
#include "qvac_grid/model_executor/runtime_options.h"
#include "qvac_grid/layers/moe/method_config.h"
#include "qvac_grid/multimodal/multimodal_shared_memory.h"

#include <ATen/ops/from_blob.h>
#include <ATen/Parallel.h>
#include <cuda_runtime_api.h>
#include <fcntl.h>
#include <nccl.h>
#include <poll.h>
#include <semaphore.h>
#include <signal.h>
#include <spawn.h>
#include <sys/mman.h>
#include <sys/prctl.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <charconv>
#include <condition_variable>
#include <cstring>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <limits>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <syncstream>
#include <system_error>
#include <thread>
#include <type_traits>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>

extern char **environ;

namespace qvac_grid {
namespace {

using namespace std::chrono_literals;
namespace ipc = scheduler_ipc;

template<class T,class F> void visit_multimodal(T& value,const F& visit) {
  if constexpr(std::is_same_v<std::remove_cv_t<T>,ipc::TokenizedGenerateReqInput>) {
    if(value.mm_inputs) visit(*value.mm_inputs);
  } else if constexpr(std::is_same_v<std::remove_cv_t<T>,ipc::BatchTokenizedGenerateReqInput>) {
    for(auto& row:value.batch) visit_multimodal(row,visit);
  }
}

template<class T> void trace_ingress(const char* phase,const T& message) {
  if (std::getenv("QVAC_GRID_SCHEDULER_TRACE")==nullptr) return;
  if constexpr(std::is_same_v<T,ipc::TokenizedGenerateReqInput>) {
    std::osyncstream(std::cerr) << "scheduler_ingress phase=" << phase
        << " rid=" << message.request_id << " time_ns="
        << std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count() << '\n';
  } else if constexpr(std::is_same_v<T,ipc::BatchTokenizedGenerateReqInput>) {
    for (const auto& row:message.batch) trace_ingress(phase,row);
  }
}

constexpr auto kWorkerPoll = 50ms;
constexpr auto kShutdownTimeout = 3s;

// ZeroMQ remains the scheduler's framed payload transport. Empty continuation
// steps, however, carry only an epoch. Sending them through an asynchronous
// ZeroMQ I/O thread every decode round can stagger TP ranks before their next
// collective. This process-shared semaphore queue publishes every empty epoch
// directly; a step with inputs is still sent and decoded through ZeroMQ. The
// queue is bounded so a fast publisher cannot overwrite an unread epoch.
class SchedulerStepSignal final {
public:
  struct Notification {
    std::uint64_t epoch = 0;
    bool has_payload = false;
  };

  static std::unique_ptr<SchedulerStepSignal>
  create(const std::filesystem::path &path, std::size_t followers) {
    std::filesystem::path building = path;
    building += ".building";
    const int descriptor =
        ::open(building.c_str(), O_RDWR | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
    if (descriptor < 0)
      throw std::system_error(errno, std::generic_category(),
                              "create scheduler step signal");
    const std::size_t bytes = mapping_size(followers);
    std::size_t ready_initialized = 0;
    std::size_t capacity_initialized = 0;
    void *mapping = MAP_FAILED;
    try {
      if (::ftruncate(descriptor, static_cast<off_t>(bytes)) != 0)
        throw std::system_error(errno, std::generic_category(),
                                "size scheduler step signal");
      mapping = ::mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_SHARED,
                       descriptor, 0);
      if (mapping == MAP_FAILED)
        throw std::system_error(errno, std::generic_category(),
                                "map scheduler step signal");
      std::memset(mapping, 0, bytes);
      auto *header = static_cast<Header *>(mapping);
      header->magic = kMagic;
      header->followers = followers;
      Slot *slots = slots_of(mapping);
      for (std::size_t index = 0; index < followers; ++index) {
        if (::sem_init(&slots[index].ready, 1, 0) != 0)
          throw std::system_error(errno, std::generic_category(),
                                  "initialize scheduler step semaphore");
        ++ready_initialized;
        if (::sem_init(&slots[index].capacity, 1, 0) != 0)
          throw std::system_error(
              errno, std::generic_category(),
              "initialize scheduler step capacity semaphore");
        ++capacity_initialized;
      }
      if (::rename(building.c_str(), path.c_str()) != 0)
        throw std::system_error(errno, std::generic_category(),
                                "publish scheduler step signal");
      return std::unique_ptr<SchedulerStepSignal>(new SchedulerStepSignal(
          descriptor, mapping, bytes, slots, followers, 0, path));
    } catch (...) {
      if (mapping != MAP_FAILED) {
        Slot *slots = slots_of(mapping);
        while (capacity_initialized != 0)
          (void)::sem_destroy(&slots[--capacity_initialized].capacity);
        while (ready_initialized != 0)
          (void)::sem_destroy(&slots[--ready_initialized].ready);
        (void)::munmap(mapping, bytes);
      }
      (void)::close(descriptor);
      (void)::unlink(building.c_str());
      throw;
    }
  }

  static std::unique_ptr<SchedulerStepSignal>
  connect(const std::filesystem::path &path, int rank, int world_size,
          std::chrono::milliseconds timeout) {
    if (rank <= 0 || rank >= world_size)
      throw std::invalid_argument("scheduler step signal rank is invalid");
    const auto deadline = std::chrono::steady_clock::now() + timeout;
    int descriptor = -1;
    do {
      descriptor = ::open(path.c_str(), O_RDWR | O_CLOEXEC);
      if (descriptor >= 0)
        break;
      if (errno != ENOENT)
        throw std::system_error(errno, std::generic_category(),
                                "open scheduler step signal");
      std::this_thread::sleep_for(1ms);
    } while (std::chrono::steady_clock::now() < deadline);
    if (descriptor < 0)
      throw std::runtime_error("scheduler step signal connection timed out");

    const std::size_t followers = static_cast<std::size_t>(world_size - 1);
    const std::size_t bytes = mapping_size(followers);
    struct stat state {};
    if (::fstat(descriptor, &state) != 0) {
      const int error = errno;
      (void)::close(descriptor);
      throw std::system_error(error, std::generic_category(),
                              "inspect scheduler step signal");
    }
    if (state.st_size != static_cast<off_t>(bytes)) {
      (void)::close(descriptor);
      throw std::runtime_error("scheduler step signal size is invalid");
    }
    void *mapping = ::mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_SHARED,
                           descriptor, 0);
    if (mapping == MAP_FAILED) {
      const int error = errno;
      (void)::close(descriptor);
      throw std::system_error(error, std::generic_category(),
                              "map scheduler step signal");
    }
    const auto *header = static_cast<const Header *>(mapping);
    if (header->magic != kMagic || header->followers != followers) {
      (void)::munmap(mapping, bytes);
      (void)::close(descriptor);
      throw std::runtime_error("scheduler step signal header is invalid");
    }
    return std::unique_ptr<SchedulerStepSignal>(new SchedulerStepSignal(
        descriptor, mapping, bytes, slots_of(mapping), followers,
        static_cast<std::size_t>(rank - 1), {}));
  }

  ~SchedulerStepSignal() {
    (void)::munmap(mapping_, bytes_);
    (void)::close(descriptor_);
    if (!owned_path_.empty())
      (void)::unlink(owned_path_.c_str());
  }

  SchedulerStepSignal(const SchedulerStepSignal &) = delete;
  SchedulerStepSignal &operator=(const SchedulerStepSignal &) = delete;

  void publish(std::uint64_t epoch, bool has_payload) {
    for (std::size_t index = 0; index < followers_; ++index) {
      // A follower returns one credit only after consuming a complete ring.
      // The common path therefore touches just the ready semaphore, while a
      // publisher that laps a follower still blocks before overwriting data.
      if (write_indices_[index] != 0 &&
          write_indices_[index] % kQueueDepth == 0) {
        wait_semaphore(slots_[index].capacity,
                       "wait for scheduler step signal capacity");
      }
      Notification &notification =
          slots_[index].notifications[write_indices_[index] % kQueueDepth];
      notification = {epoch, has_payload};
      ++write_indices_[index];
      std::atomic_thread_fence(std::memory_order_release);
      if (::sem_post(&slots_[index].ready) != 0)
        throw std::system_error(errno, std::generic_category(),
                                "publish scheduler step signal");
    }
  }

  [[nodiscard]] Notification wait(std::function<bool()> poll_pending = {}) {
    bool acquired = false;
    // Pending corpus loads are polled even while no batch is running. Only an
    // active loader needs a timed wait; ordinary serving keeps sem_wait.
    while (poll_pending && poll_pending()) {
      timespec deadline{};
      if (::clock_gettime(CLOCK_REALTIME, &deadline) != 0)
        throw std::system_error(errno, std::generic_category(), "scheduler control clock");
      deadline.tv_nsec += 1000000;
      if (deadline.tv_nsec >= 1000000000) { ++deadline.tv_sec; deadline.tv_nsec -= 1000000000; }
      if (::sem_timedwait(&slots_[slot_].ready, &deadline) == 0) { acquired = true; break; }
      if (errno != EINTR && errno != ETIMEDOUT)
        throw std::system_error(errno, std::generic_category(), "wait for scheduler control");
    }
    if (!acquired) wait_semaphore(slots_[slot_].ready, "wait for scheduler step signal");
    std::atomic_thread_fence(std::memory_order_acquire);
    const Notification notification =
        slots_[slot_].notifications[read_index_ % kQueueDepth];
    ++read_index_;
    if (read_index_ % kQueueDepth == 0) {
      if (::sem_post(&slots_[slot_].capacity) != 0)
        throw std::system_error(errno, std::generic_category(),
                                "release scheduler step signal capacity");
    }
    return notification;
  }

private:
  struct alignas(64) Header {
    std::uint64_t magic = 0;
    std::uint64_t followers = 0;
  };
  static constexpr std::size_t kQueueDepth = 256;
  struct alignas(64) Slot {
    sem_t ready;
    sem_t capacity;
    Notification notifications[kQueueDepth];
  };

  static constexpr std::uint64_t kMagic = 0x5156414353544550ULL;
  static void wait_semaphore(sem_t &semaphore, const char *operation) {
    while (::sem_wait(&semaphore) != 0) {
      if (errno != EINTR)
        throw std::system_error(errno, std::generic_category(), operation);
    }
  }
  static std::size_t mapping_size(std::size_t followers) {
    return sizeof(Header) + followers * sizeof(Slot);
  }
  static Slot *slots_of(void *mapping) {
    return reinterpret_cast<Slot *>(static_cast<std::byte *>(mapping) +
                                    sizeof(Header));
  }

  SchedulerStepSignal(int descriptor, void *mapping, std::size_t bytes,
                      Slot *slots, std::size_t followers, std::size_t slot,
                      std::filesystem::path owned_path)
      : descriptor_(descriptor), mapping_(mapping), bytes_(bytes),
        slots_(slots), followers_(followers), slot_(slot),
        owned_path_(std::move(owned_path)), write_indices_(followers, 0) {}

  int descriptor_ = -1;
  void *mapping_ = MAP_FAILED;
  std::size_t bytes_ = 0;
  Slot *slots_ = nullptr;
  std::size_t followers_ = 0;
  std::size_t slot_ = 0;
  std::filesystem::path owned_path_;
  std::vector<std::uint64_t> write_indices_;
  std::uint64_t read_index_ = 0;
};

// Host channels have the same lifetime as their scheduler. The parent TP
// channels bootstrap device collectives and carry MLP-sync; attention channels
// carry one shard's work and grammar decisions. DP1 aliases the TP channels.
struct SchedulerChannels {
  std::unique_ptr<ipc::Socket> gather, send_to_leader, from_leader;
  std::vector<ipc::Socket> followers;
  std::unique_ptr<SchedulerStepSignal> signal;

  // A follower waits for its leader's step signal up to the startup bound:
  // the leader may still be initializing its device, so this is a startup
  // bound, not a serving timeout.
  SchedulerChannels(ipc::Context& context, const SchedulerProcessEndpoints& endpoints,
                    int rank, int world_size, std::chrono::milliseconds startup_timeout) {
    auto path = endpoints.acknowledgement.path();
    path += ".steps";
    if (rank == 0) {
      gather = std::make_unique<ipc::Socket>(context, ipc::SocketType::Pull);
      gather->bind(endpoints.acknowledgement.endpoint());
      followers.reserve(endpoints.follower_controls.size());
      for (const auto& endpoint : endpoints.follower_controls) {
        followers.emplace_back(context, ipc::SocketType::Push);
        followers.back().bind(endpoint.endpoint());
      }
      if (world_size > 1) signal = SchedulerStepSignal::create(path, world_size - 1);
    } else {
      from_leader = std::make_unique<ipc::Socket>(context, ipc::SocketType::Pull);
      from_leader->connect(endpoints.follower_controls.at(rank - 1).endpoint());
      send_to_leader = std::make_unique<ipc::Socket>(context, ipc::SocketType::Push);
      send_to_leader->connect(endpoints.acknowledgement.endpoint());
      signal = SchedulerStepSignal::connect(path, rank, world_size, startup_timeout);
    }
  }
  std::vector<ipc::Socket*> replies(int rank) {
    std::vector<ipc::Socket*> result;
    if (rank == 0) for (auto& socket : followers) result.push_back(&socket);
    else result.push_back(from_leader.get());
    return result;
  }
  ipc::Socket* gather_socket(int rank) {
    return rank == 0 ? gather.get() : send_to_leader.get();
  }
};

// Derived paths use the supervisor's existing IPC namespace, and are removed
// by that supervisor even if a worker exits before orderly teardown.
SchedulerProcessEndpoints attention_endpoints(const SchedulerProcessEndpoints& tp,
                                              const ParallelTopology& topology,
                                              int dp_rank) {
  const auto suffix = ".dp" + std::to_string(dp_rank);
  std::vector<std::filesystem::path> controls, replies, groups, group_replies;
  for (int rank = 1; rank < topology.attn_tp_size(); ++rank) {
    controls.emplace_back(tp.follower_controls.at(rank - 1).path().string() + suffix);
    replies.emplace_back(tp.consensus_replies.at(rank - 1).path().string() + suffix);
  }
  // Custom groups over the cache group (the attention-TP group under DP): each
  // shard's HiCache background groups get their own sets. A one-rank shard
  // needs none.
  if (topology.attn_tp_size() > 1) {
    const std::size_t followers = tp.follower_controls.size();
    for (std::size_t group = 0; group < tp.custom_groups.size(); ++group) {
      groups.emplace_back(tp.custom_groups[group].path().string() + suffix);
      for (int rank = 1; rank < topology.attn_tp_size(); ++rank)
        group_replies.emplace_back(tp.custom_group_replies.at(
            group * followers + static_cast<std::size_t>(rank - 1)).path().string() + suffix);
    }
  }
  return SchedulerProcessEndpoints(tp.ingress.path().string() + suffix,
      tp.output.path(), tp.status.path(), tp.acknowledgement.path().string() + suffix,
      std::move(controls), tp.consensus.path().string() + suffix, std::move(replies),
      std::move(groups), std::move(group_replies));
}

// The scheduler watchdog: its counter is the forward count, bumped when a
// batch starts, and it is active while a batch runs. A batch running longer
// than watchdog_timeout seconds is logged and, five seconds later, the rank
// sends SIGQUIT to the server, whose handler takes the process tree down.
class SchedulerWatchdog final {
public:
  explicit SchedulerWatchdog(double timeout_seconds) {
    if (timeout_seconds <= 0.0)
      return;
    thread_ = std::thread([this, timeout_seconds] {
      const auto timeout = std::chrono::duration_cast<std::chrono::steady_clock::duration>(
          std::chrono::duration<double>(timeout_seconds));
      std::uint64_t last_counter = 0;
      auto last_time = std::chrono::steady_clock::now();
      std::unique_lock<std::mutex> lock(mutex_);
      while (!stop_) {
        const auto now = std::chrono::steady_clock::now();
        if (active_.load(std::memory_order_acquire)) {
          const std::uint64_t counter = counter_.load(std::memory_order_acquire);
          if (counter == last_counter) {
            if (now > last_time + timeout)
              break;
          } else {
            last_counter = counter;
            last_time = now;
          }
        }
        wake_.wait_for(lock, timeout / 2, [this] { return stop_; });
      }
      if (stop_)
        return;
      lock.unlock();
      std::cerr << "Scheduler watchdog timeout (watchdog_timeout=" << timeout_seconds
                << ", soft=False)" << std::endl;
      std::this_thread::sleep_for(5s);
      (void)::kill(::getppid(), SIGQUIT);
    });
  }
  ~SchedulerWatchdog() {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      stop_ = true;
    }
    wake_.notify_all();
    if (thread_.joinable())
      thread_.join();
  }
  SchedulerWatchdog(const SchedulerWatchdog &) = delete;
  SchedulerWatchdog &operator=(const SchedulerWatchdog &) = delete;

  // A batch starts (forward_ct += 1) / has finished.
  void begin() noexcept {
    counter_.fetch_add(1, std::memory_order_acq_rel);
    active_.store(true, std::memory_order_release);
  }
  void end() noexcept { active_.store(false, std::memory_order_release); }

private:
  std::atomic<std::uint64_t> counter_{0};
  std::atomic<bool> active_{false};
  std::mutex mutex_;
  std::condition_variable wake_;
  bool stop_ = false;
  std::thread thread_;
};

// The process groups of this process's live scheduler-process groups, for
// kill_scheduler_processes.
std::mutex &live_process_groups_mutex() {
  static std::mutex mutex;
  return mutex;
}
std::vector<pid_t> &live_process_groups() {
  static std::vector<pid_t> groups;
  return groups;
}
void register_process_group(pid_t group) {
  std::lock_guard<std::mutex> lock(live_process_groups_mutex());
  auto &groups = live_process_groups();
  if (std::find(groups.begin(), groups.end(), group) == groups.end())
    groups.push_back(group);
}
void unregister_process_group(pid_t group) noexcept {
  try {
    std::lock_guard<std::mutex> lock(live_process_groups_mutex());
    auto &groups = live_process_groups();
    groups.erase(std::remove(groups.begin(), groups.end(), group), groups.end());
  } catch (...) {
  }
}

struct WorkerSlot {
  pid_t process_id = -1;
  int rank = -1;
  int device = -1;
};

bool process_maps_python_runtime() {
  std::ifstream maps("/proc/self/maps");
  std::string line;
  while (std::getline(maps, line)) {
    if (line.find("libpython") != std::string::npos)
      return true;
  }
  return false;
}

void check_nccl(ncclResult_t status, const char *operation) {
  if (status != ncclSuccess) {
    throw std::runtime_error(std::string(operation) + ": " +
                             ncclGetErrorString(status));
  }
}

constexpr std::size_t kEncodedNcclUniqueIdSize = sizeof(ncclUniqueId) * 2;

bool valid_nccl_unique_id(std::string_view encoded) {
  if (encoded.size() != kEncodedNcclUniqueIdSize)
    return false;
  return std::all_of(encoded.begin(), encoded.end(), [](unsigned char value) {
    return (value >= '0' && value <= '9') || (value >= 'a' && value <= 'f') ||
           (value >= 'A' && value <= 'F');
  });
}

std::string encode_unique_id(const ncclUniqueId &id) {
  constexpr char digits[] = "0123456789abcdef";
  const auto *bytes = reinterpret_cast<const unsigned char *>(&id);
  std::string result(kEncodedNcclUniqueIdSize, '0');
  for (std::size_t index = 0; index < sizeof(ncclUniqueId); ++index) {
    result[index * 2] = digits[bytes[index] >> 4];
    result[index * 2 + 1] = digits[bytes[index] & 0x0f];
  }
  return result;
}

void write_rank_zero_bootstrap_id(int fd, std::string_view encoded,
                                  std::chrono::milliseconds timeout) {
  const auto deadline = std::chrono::steady_clock::now() + timeout;
  std::size_t offset = 0;
  while (offset != encoded.size()) {
    const auto now = std::chrono::steady_clock::now();
    if (now >= deadline) {
      throw std::runtime_error("rank-zero NCCL bootstrap write timed out");
    }
    const auto remaining =
        std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now);
    pollfd descriptor{fd, POLLOUT, 0};
    const int ready =
        ::poll(&descriptor, 1,
               static_cast<int>(std::min(remaining, kWorkerPoll).count()));
    if (ready < 0 && errno == EINTR)
      continue;
    if (ready < 0) {
      throw std::system_error(errno, std::generic_category(),
                              "rank-zero NCCL bootstrap poll");
    }
    if (ready == 0)
      continue;
    if ((descriptor.revents & (POLLERR | POLLHUP | POLLNVAL)) != 0) {
      throw std::runtime_error("rank-zero NCCL bootstrap pipe closed");
    }
    const ssize_t written =
        ::write(fd, encoded.data() + offset, encoded.size() - offset);
    if (written > 0) {
      offset += static_cast<std::size_t>(written);
    } else if (written < 0 && (errno == EINTR || errno == EAGAIN)) {
      continue;
    } else {
      throw std::system_error(errno, std::generic_category(),
                              "rank-zero NCCL bootstrap write");
    }
  }
}

std::string receive_rank_zero_bootstrap_id(int fd, pid_t rank_zero_process,
                                           std::chrono::milliseconds timeout) {
  std::string encoded(kEncodedNcclUniqueIdSize, '\0');
  std::size_t offset = 0;
  const auto deadline = std::chrono::steady_clock::now() + timeout;
  while (offset != encoded.size()) {
    int status = 0;
    const pid_t exited = ::waitpid(rank_zero_process, &status, WNOHANG);
    if (exited == rank_zero_process) {
      std::string message = "rank zero exited during NCCL bootstrap";
      if (WIFSIGNALED(status)) {
        message += " by signal " + std::to_string(WTERMSIG(status));
      } else if (WIFEXITED(status)) {
        message += " with status " + std::to_string(WEXITSTATUS(status));
      }
      throw std::runtime_error(message);
    }
    if (exited < 0 && errno != EINTR) {
      throw std::system_error(errno, std::generic_category(),
                              "waitpid(rank-zero bootstrap)");
    }

    const auto now = std::chrono::steady_clock::now();
    if (now >= deadline) {
      throw std::runtime_error("rank-zero NCCL bootstrap timed out");
    }
    const auto remaining =
        std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now);
    pollfd descriptor{fd, POLLIN, 0};
    const int ready =
        ::poll(&descriptor, 1,
               static_cast<int>(std::min(remaining, kWorkerPoll).count()));
    if (ready < 0 && errno == EINTR)
      continue;
    if (ready < 0) {
      throw std::system_error(errno, std::generic_category(),
                              "parent NCCL bootstrap poll");
    }
    if (ready == 0)
      continue;
    const ssize_t received =
        ::read(fd, encoded.data() + offset, encoded.size() - offset);
    if (received > 0) {
      offset += static_cast<std::size_t>(received);
    } else if (received == 0) {
      throw std::runtime_error(
          "rank-zero NCCL bootstrap closed before sending an ID");
    } else if (errno == EINTR || errno == EAGAIN) {
      continue;
    } else {
      throw std::system_error(errno, std::generic_category(),
                              "parent NCCL bootstrap read");
    }
  }
  if (!valid_nccl_unique_id(encoded)) {
    throw std::runtime_error("rank zero returned an invalid NCCL unique ID");
  }
  return encoded;
}

struct BootstrapPipe {
  int read_fd = -1;
  int write_fd = -1;
};

BootstrapPipe create_bootstrap_pipe() {
  int descriptors[2]{-1, -1};
  if (::pipe(descriptors) != 0) {
    throw std::system_error(errno, std::generic_category(),
                            "rank-zero NCCL bootstrap pipe");
  }
  try {
    for (const int descriptor : descriptors) {
      const int fd_flags = ::fcntl(descriptor, F_GETFD);
      if (fd_flags < 0 ||
          ::fcntl(descriptor, F_SETFD, fd_flags | FD_CLOEXEC) != 0) {
        throw std::system_error(errno, std::generic_category(),
                                "fcntl(FD_CLOEXEC)");
      }
      const int status_flags = ::fcntl(descriptor, F_GETFL);
      if (status_flags < 0 ||
          ::fcntl(descriptor, F_SETFL, status_flags | O_NONBLOCK) != 0) {
        throw std::system_error(errno, std::generic_category(),
                                "fcntl(O_NONBLOCK)");
      }
    }
  } catch (...) {
    (void)::close(descriptors[0]);
    (void)::close(descriptors[1]);
    throw;
  }
  return {descriptors[0], descriptors[1]};
}

std::filesystem::path rank_worker_executable() {
  if (const char *override_path = std::getenv("QVAC_GRID_RANK_WORKER");
      override_path != nullptr && *override_path != '\0') {
    return std::filesystem::path(override_path);
  }
#if defined(__linux__)
  std::vector<char> executable_path(256);
  for (;;) {
    const ssize_t length = ::readlink("/proc/self/exe", executable_path.data(),
                                      executable_path.size());
    if (length < 0) {
      throw std::system_error(errno, std::generic_category(),
                              "readlink(/proc/self/exe)");
    }
    if (static_cast<std::size_t>(length) < executable_path.size()) {
      return std::filesystem::path(
                 std::string(executable_path.data(),
                             static_cast<std::size_t>(length)))
                 .parent_path() /
             "qvac_grid_rank_worker";
    }
    executable_path.resize(executable_path.size() * 2);
  }
#else
  throw std::runtime_error("QVAC_GRID_RANK_WORKER is required outside Linux");
#endif
}

void append_argument(std::vector<std::string> &arguments, std::string_view name,
                     std::string value) {
  if (value.find('\0') != std::string::npos) {
    throw std::invalid_argument(std::string(name) +
                                " contains an embedded NUL byte");
  }
  arguments.emplace_back(name);
  arguments.push_back(std::move(value));
}

template <typename Integer>
Integer parse_integer_argument(std::string_view name, std::string_view text) {
  Integer result{};
  const auto [end, error] =
      std::from_chars(text.data(), text.data() + text.size(), result);
  if (error != std::errc() || end != text.data() + text.size()) {
    throw std::invalid_argument(std::string(name) +
                                " must be a base-10 integer");
  }
  return result;
}

void set_worker_environment(const SchedulerProcessArguments &arguments) {
  const std::string rank = std::to_string(arguments.rank);
  auto set = [](const char *name, const std::string &value) {
    if (::setenv(name, value.c_str(), 1) != 0) {
      throw std::system_error(errno, std::generic_category(),
                              std::string("setenv(") + name + ")");
    }
  };
  auto unset = [](const char *name) {
    if (::unsetenv(name) != 0) {
      throw std::system_error(errno, std::generic_category(),
                              std::string("unsetenv(") + name + ")");
    }
  };
  if (arguments.local_ranks != 1)
    throw std::invalid_argument("rank workers require exactly one CUDA device per process");
  unset("QVAC_GRID_LOCAL_RANKS");
  set("QVAC_GRID_TP_RANK", rank);
  set("QVAC_GRID_TP_WORLD_SIZE", std::to_string(arguments.world_size));
  set("QVAC_GRID_NCCL_UNIQUE_ID", arguments.nccl_unique_id);
  if (arguments.deterministic_inference && arguments.world_size > 1) {
    // Deterministic inference for TP > 1 on CUDA: tree all-reduce with a
    // pinned channel count, so a token's reduction order does not follow the
    // batch's message size. FlashInfer all-reduce fusion and custom all-reduce
    // are off: the coordinator passes no communication module.
    set("NCCL_ALGO", "allreduce:tree");
    const char *channels = std::getenv("SGLANG_DETERMINISTIC_NCCL_NCHANNELS");
    const std::string count =
        channels != nullptr && *channels != '\0' ? channels : "8";
    set("NCCL_MIN_NCHANNELS", count);
    set("NCCL_MAX_NCHANNELS", count);
  }
}

bool send_encoded_until(ipc::Socket &socket, std::span<const std::byte> bytes,
                        std::chrono::steady_clock::time_point deadline) {
  do {
    if (socket.try_send_encoded(bytes))
      return true;
    std::this_thread::sleep_for(1ms);
  } while (std::chrono::steady_clock::now() < deadline);
  return false;
}

bool send_bounded(ipc::Socket &socket, const ipc::Message &message,
                  std::chrono::milliseconds timeout) {
  const auto deadline = std::chrono::steady_clock::now() + timeout;
  const auto bytes = ipc::encode(message);
  return send_encoded_until(socket, bytes, deadline);
}

ipc::Message receive_bounded(ipc::Socket &socket,
                             std::chrono::milliseconds timeout,
                             std::string_view operation) {
  if (!socket.poll(timeout)) {
    throw std::runtime_error(std::string(operation) + " timed out");
  }
  return socket.receive();
}

ipc::AllreduceIpcHandles to_wire(const FlashinferAllreduceIpcHandles &value) {
  ipc::AllreduceIpcHandles result;
  result.rank = value.rank;
  result.world_size = value.world_size;
  result.max_tokens = value.max_tokens;
  result.hidden_size = value.hidden_size;
  result.allocation_sizes.assign(value.allocation_sizes.begin(),
                                 value.allocation_sizes.end());
  if (value.available) {
    result.handles.assign(value.handles.begin(), value.handles.end());
  }
  result.available = value.available;
  result.error = value.error;
  return result;
}

FlashinferAllreduceIpcHandles from_wire(const ipc::AllreduceIpcHandles &value) {
  FlashinferAllreduceIpcHandles result;
  result.rank = value.rank;
  result.world_size = value.world_size;
  result.max_tokens = value.max_tokens;
  result.hidden_size = value.hidden_size;
  std::copy(value.allocation_sizes.begin(), value.allocation_sizes.end(),
            result.allocation_sizes.begin());
  if (value.available) {
    std::copy(value.handles.begin(), value.handles.end(),
              result.handles.begin());
  }
  result.available = value.available;
  result.error = value.error;
  return result;
}

void send_fatal(ipc::Socket *socket, int rank, std::uint64_t epoch,
                const std::string &message) noexcept {
  if (socket == nullptr)
    return;
  try {
    (void)send_bounded(
        *socket,
        ipc::WorkerError{std::nullopt,
                         "rank " + std::to_string(rank) + ": " + message, true,
                         epoch, ""},
        100ms);
  } catch (...) {
  }
}

// The scheduler loop of one rank, after its process is set up.
int scheduler_main(const SchedulerProcessEndpoints &endpoints, int rank,
                   int device, int world_size,
                   std::chrono::milliseconds consensus_timeout,
                   std::chrono::milliseconds startup_timeout,
                   double watchdog_timeout, int attn_dp_size, bool local_control_broadcast,
                   const RankExecutionFactory &make_execution) {
  std::unique_ptr<ipc::Context> context;
  std::unique_ptr<ipc::Socket> status;
  std::unique_ptr<ipc::Socket> output;
  std::unique_ptr<ipc::Socket> ingress;
  const ParallelTopology topology(world_size, attn_dp_size);
  const bool dp_enabled = attn_dp_size > 1;
  const int attn_rank = topology.attn_tp_rank(rank);
  const int dp_rank = topology.attn_dp_rank(rank);
  const bool leader = attn_rank == 0;
  std::unique_ptr<SchedulerProcessEndpoints> shard_endpoints;
  std::unique_ptr<SchedulerChannels> tp_channels, shard_channels;
  // Stops the consensus checker's thread before its sockets' context goes,
  // after a failure has been reported.
  struct CheckerShutdown {
    ~CheckerShutdown() { rank_consensus_checker::shutdown(); }
  } checker_shutdown;
  std::uint64_t epoch = 0;
  try {
    context = std::make_unique<ipc::Context>();
    status = std::make_unique<ipc::Socket>(*context, ipc::SocketType::Push);
    status->connect(endpoints.status.endpoint());

    const cudaError_t set_device = cudaSetDevice(device);
    if (set_device != cudaSuccess) {
      throw std::runtime_error(std::string("cudaSetDevice(worker): ") +
                               cudaGetErrorString(set_device));
    }

    tp_channels = std::make_unique<SchedulerChannels>(
        *context, endpoints, rank, world_size, startup_timeout);
    if (dp_enabled) {
      shard_endpoints = std::make_unique<SchedulerProcessEndpoints>(
          attention_endpoints(endpoints, topology, dp_rank));
      shard_channels = std::make_unique<SchedulerChannels>(
          *context, *shard_endpoints, attn_rank, topology.attn_tp_size(), startup_timeout);
    }
    auto& local = dp_enabled ? *shard_channels : *tp_channels;
    const auto& local_endpoints = dp_enabled ? *shard_endpoints : endpoints;
    if (leader) {
      ingress = std::make_unique<ipc::Socket>(*context, ipc::SocketType::Pull);
      output = std::make_unique<ipc::Socket>(*context, ipc::SocketType::Push);
      ingress->connect(local_endpoints.ingress.endpoint());
      output->connect(endpoints.output.endpoint());
    }
    // Full-TP rendezvous callbacks retain these channels, not the shard view.
    auto& acknowledgements = tp_channels->gather;
    auto& acknowledgement = tp_channels->send_to_leader;
    auto& follower_controls = tp_channels->followers;
    auto& control = tp_channels->from_leader;

    auto rendezvous = std::make_shared<FlashinferAllreduceRendezvous>();
    rendezvous->exchange_handles =
        [&, rank, world_size](const FlashinferAllreduceIpcHandles &local) {
          std::vector<FlashinferAllreduceIpcHandles> ranks(
              static_cast<std::size_t>(world_size));
          if (rank == 0) {
            ranks.front() = local;
            std::vector<bool> observed(static_cast<std::size_t>(world_size),
                                       false);
            observed.front() = true;
            for (int follower = 1; follower < world_size; ++follower) {
              ipc::Message message = receive_bounded(
                  *acknowledgements, consensus_timeout,
                  "FlashInfer IPC handle gather");
              if (!std::holds_alternative<ipc::AllreduceIpcHandles>(message)) {
                throw std::runtime_error(
                    "FlashInfer bootstrap received a non-handle message");
              }
              const auto &wire = std::get<ipc::AllreduceIpcHandles>(message);
              if (wire.rank <= 0 || wire.rank >= world_size ||
                  observed[static_cast<std::size_t>(wire.rank)]) {
                throw std::runtime_error(
                    "FlashInfer bootstrap received a duplicate/invalid rank");
              }
              observed[static_cast<std::size_t>(wire.rank)] = true;
              ranks[static_cast<std::size_t>(wire.rank)] = from_wire(wire);
            }
            for (ipc::Socket &follower_socket : follower_controls) {
              for (const auto &handles : ranks) {
                if (!send_bounded(follower_socket, to_wire(handles),
                                  consensus_timeout)) {
                  throw std::runtime_error(
                      "FlashInfer IPC handle broadcast timed out");
                }
              }
            }
          } else {
            if (!send_bounded(*acknowledgement, to_wire(local),
                              consensus_timeout)) {
              throw std::runtime_error("FlashInfer IPC handle send timed out");
            }
            for (int peer_rank = 0; peer_rank < world_size; ++peer_rank) {
              ipc::Message message = receive_bounded(
                  *control, consensus_timeout,
                  "FlashInfer IPC handle broadcast");
              if (!std::holds_alternative<ipc::AllreduceIpcHandles>(message)) {
                throw std::runtime_error(
                    "FlashInfer bootstrap received a non-handle message");
              }
              const auto &wire = std::get<ipc::AllreduceIpcHandles>(message);
              if (wire.rank != peer_rank)
                throw std::runtime_error(
                    "FlashInfer handle broadcast rank order mismatch");
              ranks[static_cast<std::size_t>(peer_rank)] = from_wire(wire);
            }
          }
          return ranks;
        };
    rendezvous->commit_mapping = [&, rank, world_size](
                                      bool success, std::string_view error) {
      ipc::AllreduceIpcStatus local{
          rank, world_size, ipc::AllreduceIpcPhase::Mapped, success,
          success ? std::string() : std::string(error)};
      if (rank == 0) {
        bool committed = success;
        std::string combined_error = local.error;
        std::vector<bool> observed(static_cast<std::size_t>(world_size), false);
        observed.front() = true;
        for (int follower = 1; follower < world_size; ++follower) {
          ipc::Message message = receive_bounded(
              *acknowledgements, consensus_timeout,
              "FlashInfer mapped barrier");
          if (!std::holds_alternative<ipc::AllreduceIpcStatus>(message)) {
            throw std::runtime_error(
                "FlashInfer mapped barrier received an invalid message");
          }
          const auto &peer = std::get<ipc::AllreduceIpcStatus>(message);
          const bool valid =
              peer.rank > 0 && peer.rank < world_size &&
              peer.world_size == world_size &&
              !observed[static_cast<std::size_t>(peer.rank)] &&
              peer.phase == ipc::AllreduceIpcPhase::Mapped;
          if (valid)
            observed[static_cast<std::size_t>(peer.rank)] = true;
          committed = committed && valid && peer.success;
          if (combined_error.empty() && !peer.error.empty())
            combined_error = peer.error;
        }
        ipc::AllreduceIpcStatus commit{
            0, world_size, ipc::AllreduceIpcPhase::Mapped, committed,
            combined_error.empty() && !committed
                ? "FlashInfer mapping consensus failed"
                : combined_error};
        for (ipc::Socket &follower_socket : follower_controls) {
          if (!send_bounded(follower_socket, commit, consensus_timeout)) {
            throw std::runtime_error(
                "FlashInfer mapping commit broadcast timed out");
          }
        }
        if (!committed)
          throw std::runtime_error(commit.error);
      } else {
        if (!send_bounded(*acknowledgement, local, consensus_timeout)) {
          throw std::runtime_error("FlashInfer mapped status send timed out");
        }
        ipc::Message message = receive_bounded(*control, consensus_timeout,
                                               "FlashInfer mapping commit");
        if (!std::holds_alternative<ipc::AllreduceIpcStatus>(message)) {
          throw std::runtime_error(
              "FlashInfer mapping commit received an invalid message");
        }
        const auto &commit = std::get<ipc::AllreduceIpcStatus>(message);
        if (commit.rank != 0 || commit.world_size != world_size ||
            commit.phase != ipc::AllreduceIpcPhase::Mapped || !commit.success) {
          throw std::runtime_error(commit.error.empty()
                                       ? "FlashInfer mapping was not committed"
                                       : commit.error);
        }
      }
    };
    rendezvous->barrier = [&, rank, world_size](
                              FlashinferAllreduceIpcPhase phase) {
      const ipc::AllreduceIpcPhase wire_phase =
          phase == FlashinferAllreduceIpcPhase::Quiesced
              ? ipc::AllreduceIpcPhase::Quiesced
              : ipc::AllreduceIpcPhase::Closed;
      const ipc::AllreduceIpcStatus local{rank, world_size, wire_phase, true,
                                          ""};
      if (rank == 0) {
        std::vector<bool> observed(static_cast<std::size_t>(world_size), false);
        observed.front() = true;
        for (int follower = 1; follower < world_size; ++follower) {
          ipc::Message message = receive_bounded(
              *acknowledgements, consensus_timeout,
              "FlashInfer shutdown barrier");
          if (!std::holds_alternative<ipc::AllreduceIpcStatus>(message)) {
            throw std::runtime_error(
                "FlashInfer shutdown barrier received an invalid message");
          }
          const auto &peer = std::get<ipc::AllreduceIpcStatus>(message);
          if (peer.rank <= 0 || peer.rank >= world_size ||
              peer.world_size != world_size ||
              observed[static_cast<std::size_t>(peer.rank)] ||
              peer.phase != wire_phase || !peer.success) {
            throw std::runtime_error(
                "FlashInfer shutdown barrier status mismatch");
          }
          observed[static_cast<std::size_t>(peer.rank)] = true;
        }
        for (ipc::Socket &follower_socket : follower_controls) {
          if (!send_bounded(follower_socket, local, consensus_timeout)) {
            throw std::runtime_error(
                "FlashInfer shutdown barrier broadcast timed out");
          }
        }
      } else {
        if (!send_bounded(*acknowledgement, local, consensus_timeout)) {
          throw std::runtime_error(
              "FlashInfer shutdown barrier send timed out");
        }
        ipc::Message message = receive_bounded(*control, consensus_timeout,
                                               "FlashInfer shutdown barrier");
        if (!std::holds_alternative<ipc::AllreduceIpcStatus>(message)) {
          throw std::runtime_error(
              "FlashInfer shutdown barrier received an invalid message");
        }
        const auto &peer = std::get<ipc::AllreduceIpcStatus>(message);
        if (peer.rank != 0 || peer.world_size != world_size ||
            peer.phase != wire_phase || !peer.success) {
          throw std::runtime_error(
              "FlashInfer shutdown barrier status mismatch");
        }
      }
    };

    const std::unique_ptr<RankExecution> execution =
        make_execution(std::move(rendezvous));
    if (!execution)
      throw std::runtime_error("the model built no rank execution");
    // The HiCache background groups span the same attention-TP ranks as the
    // CPU group (attention_endpoints derives each shard's sets).
    if (!local_endpoints.custom_groups.empty()) {
      const std::size_t followers = local_endpoints.follower_controls.size();
      std::vector<CpuGroupEndpoints> reserved;
      for (std::size_t group = 0; group < local_endpoints.custom_groups.size(); ++group) {
        CpuGroupEndpoints set;
        set.rank = attn_rank;
        set.world_size = static_cast<int>(topology.attn_tp_size());
        set.context = context.get();
        set.gather_endpoint = local_endpoints.custom_groups[group].endpoint();
        for (std::size_t peer = 0; peer < followers; ++peer)
          set.reply_endpoints.push_back(
              local_endpoints.custom_group_replies.at(group * followers + peer).endpoint());
        set.timeout = consensus_timeout;
        reserved.push_back(std::move(set));
      }
      execution->set_custom_cpu_groups(
          std::make_shared<CustomCpuGroupFactory>(std::move(reserved)));
    }
    // The cache group is the attention-TP CPU group under DP attention and the
    // full TP group otherwise. HiCache auto-sizing reduces over the world CPU
    // group; it runs once, before any step, so it may borrow the TP sockets the
    // MLP sync uses later.
    auto cache_group = std::make_shared<CpuGroup>(attn_rank,
        static_cast<int>(topology.attn_tp_size()), local.gather_socket(attn_rank),
        local.replies(attn_rank), consensus_timeout);
    auto world_group = dp_enabled
        ? std::make_shared<CpuGroup>(rank, world_size, tp_channels->gather_socket(rank),
                                     tp_channels->replies(rank), consensus_timeout)
        : cache_group;
    execution->set_cpu_group(std::move(cache_group), std::move(world_group));
    execution->set_grammar_sync(make_grammar_sync(attn_rank, topology.attn_tp_size(),
        local.gather_socket(attn_rank), local.replies(attn_rank), consensus_timeout));
    execution->set_ingress_activity(
        IngressActivity::open(endpoints.ingress.path().string() + ".intake"));
    if (dp_enabled) {
      // The CPU-group timeout (120 min, not a startup bound): under overlap a
      // shard waits here while a peer is still launching or completing a long
      // forward.
      constexpr std::chrono::milliseconds kCpuGroupTimeout = std::chrono::minutes(120);
      execution->set_dp_attention(topology, make_mlp_sync_cpu_exchange(rank, world_size,
          tp_channels->gather_socket(rank), tp_channels->replies(rank), kCpuGroupTimeout));
    }
    // The rank consensus checker, after the model is built: off unless
    // SGLANG_ENABLE_RANK_CONSENSUS_CHECKER is set.
    {
      rank_consensus_checker::SyncGroup group;
      group.rank = attn_rank;
      group.world_size = static_cast<int>(topology.attn_tp_size());
      group.context = context.get();
      group.gather_endpoint = local_endpoints.consensus.endpoint();
      for (const ipc::IpcEndpoint &endpoint : local_endpoints.consensus_replies)
        group.reply_endpoints.push_back(endpoint.endpoint());
      group.timeout = consensus_timeout;
      rank_consensus_checker::configure(std::move(group));
    }
    const RankExecution::PlanReady plan_ready =
        rank_consensus_checker::enabled()
            ? RankExecution::PlanReady(
                  [](std::uint64_t plan_epoch, std::string_view plan_digest) {
                    rank_consensus_checker::assert_same(
                        "plan epoch=" + std::to_string(plan_epoch) +
                        " digest=" + std::string(plan_digest));
                  })
            : RankExecution::PlanReady();

    struct PendingFlush {
      std::string request_id;
      std::chrono::steady_clock::time_point deadline;
    };
    std::optional<PendingFlush> pending_flush;

    // The executing shard is stamped on normal and aborted rows.
    auto send_result = [&](RankExecution::StepResult& result) {
      if (!leader || !result.output) return;
      result.output->result_digest = result.result_digest;
      if (dp_enabled) result.output->dp_rank = dp_rank;
      output->send(*result.output);
    };

    // Every rank applies the step's inputs in order. False at a shutdown.
    auto apply_inputs = [&](const ipc::SchedulerStep &step) {
      for (const ipc::SchedulerInput &input : step.inputs) {
        if (const auto* corpus = std::get_if<ipc::ExternalCorpusReqInput>(&input)) {
          auto reply = execution->handle_external_corpus(*corpus);
          if (rank == 0 && reply) output->send(*reply);
          continue;
        }
        if (const auto* storage = std::get_if<ipc::HiCacheStorageReqInput>(&input)) {
          // Each shard owns its cache; its leader answers, and the engine
          // merges the replies.
          auto reply = execution->handle_hicache_storage(*storage);
          if (leader) output->send(std::move(reply));
          continue;
        }
        if (const auto *flush = std::get_if<ipc::FlushCacheReqInput>(&input)) {
          const bool success = execution->flush_cache();
          if (leader)
            output->send(ipc::FlushCacheReqOutput{flush->request_id, success, ""});
          continue;
        }
        if (const auto *request =
                std::get_if<ipc::TokenizedGenerateReqInput>(&input)) {
          if (!execution->submit(*request)) {
            throw std::runtime_error("rank " + std::to_string(rank) +
                                     " rejected a duplicate scheduler request");
          }
        } else if (const auto *batch =
                       std::get_if<ipc::BatchTokenizedGenerateReqInput>(
                           &input)) {
          for (const auto &row : batch->batch) {
            if (!execution->submit(row)) {
              throw std::runtime_error("rank " + std::to_string(rank) +
                                       " rejected a duplicate batch request");
            }
          }
        } else if (const auto *abort = std::get_if<ipc::AbortReq>(&input)) {
          RankExecution::StepResult aborted = execution->abort(*abort);
          if (rank_consensus_checker::enabled()) {
            rank_consensus_checker::assert_same(
                "abort epoch=" + std::to_string(aborted.epoch) +
                " digest=" + aborted.result_digest);
          }
          send_result(aborted);
        } else {
          return false;
        }
      }
      return true;
    };

    // Runs the step's epoch when requests or cache transfers remain; every rank reaches the
    // same answer from the same inputs.
    SchedulerWatchdog watchdog(watchdog_timeout);
    auto run_epoch = [&](const ipc::SchedulerStep &step) {
      if (!dp_enabled && execution->is_fully_idle())
        return false;
      epoch = step.epoch;
      watchdog.begin();
      RankExecution::StepResult result =
          execution->execute_epoch(step, plan_ready);
      watchdog.end();
      if (rank_consensus_checker::enabled()) {
        rank_consensus_checker::assert_same(
            "result epoch=" + std::to_string(step.epoch) +
            " digest=" + result.result_digest);
      }
      send_result(result);
      return result.should_exit;
    };

    std::unique_ptr<ShmLoadSnapshotWriter> load_writer;
    auto last_load_publish = std::chrono::steady_clock::time_point{};
    if (leader) {
      load_writer = std::make_unique<ShmLoadSnapshotWriter>(local_endpoints.ingress.path().string() + ".loads");
      auto load = execution->get_loads();
      load.dp_rank = dp_rank;
      load_writer->write(load);
    }
    const auto publish_load = [&] {
      if (!load_writer) return;
      const auto now = std::chrono::steady_clock::now();
      if ((!dp_enabled && execution->active_request_count() == 0) ||
          now - last_load_publish >= (dp_enabled ? 20ms : 100ms)) {
        auto load = execution->get_loads();
        load.dp_rank = dp_rank;
        load_writer->write(load);
        last_load_publish = now;
      }
    };

    const ipc::PoolCapacities capacities = execution->pool_capacities();
    const ipc::RankResolvedArgs resolved = execution->resolved_args();
    status->send(ipc::Ready{"scheduler-rank-" + std::to_string(rank),
                            static_cast<std::int64_t>(::getpid()), rank,
                            device, process_maps_python_runtime(), 0, "",
                            execution->supports_input_logprobs(),
                            capacities.request_pool_capacity,
                            capacities.kv_page_size,
                            capacities.kv_page_count,
                            capacities.recurrent_state_capacity,
                            resolved.mem_fraction_static,
                            resolved.chunked_prefill_size,
                            resolved.attention_backend,
                            resolved.moe_runner_backend,
                            resolved.kv_cache_dtype});

    // Work (including local timeout aborts) is shard scoped; external controls
    // are full-TP unless local broadcast is enabled. Pending corpus loads are
    // polled every iteration; only rank 0 replies.
    const auto poll_corpus = [&] {
      if (!execution->has_pending_corpus_load()) return false;
      for (auto& reply : execution->check_pending_corpus_load())
        if (rank == 0) output->send(reply);
      return execution->has_pending_corpus_load();
    };
    const auto broadcast = [&](SchedulerChannels& channels, int group_rank,
                               ipc::SchedulerStep step) {
      if (group_rank == 0) {
        const bool payload = !step.inputs.empty();
        if (payload && !channels.followers.empty()) {
          const auto bytes = ipc::encode(step);
          for (auto& socket : channels.followers)
            if (!send_encoded_until(socket, bytes,
                    std::chrono::steady_clock::now() + consensus_timeout))
              throw std::runtime_error("timed out broadcasting a scheduler step");
        }
        if (channels.signal) channels.signal->publish(step.epoch, payload);
        return step;
      }
      const auto notification = execution->has_pending_corpus_load()
          ? channels.signal->wait(poll_corpus) : channels.signal->wait();
      if (!notification.has_payload) return ipc::SchedulerStep{notification.epoch, {}};
      auto message = receive_bounded(*channels.from_leader, consensus_timeout,
                                    "scheduler step payload");
      auto* received = std::get_if<ipc::SchedulerStep>(&message);
      if (!received || received->epoch != notification.epoch)
        throw std::runtime_error("follower control received an invalid scheduler step");
      return std::move(*received);
    };

    execution->start_scheduler_time_accounting();
    for (;;) {
      ipc::SchedulerStep step{epoch + 1, {}}, controls{epoch + 1, {}};
      if (leader) {
        const bool pending_corpus = poll_corpus();
        // The shard leader decides the timeouts, and its aborts ride the same
        // broadcast as the requests it pulled.
        const bool was_idle = execution->is_fully_idle();
        auto timeouts = was_idle ? std::vector<ipc::AbortReq>{}
                                 : execution->poll_timeout_aborts();
        // check_pending: an idle scheduler runs the held flush now.
        if (pending_flush && was_idle) {
          step.inputs.emplace_back(ipc::FlushCacheReqInput{pending_flush->request_id, 0.0});
          pending_flush.reset();
        }
        bool stop = false, busy = !was_idle;
        auto pull = [&](ipc::Message message) {
          if (auto* request = std::get_if<ipc::TokenizedGenerateReqInput>(&message)) {
            trace_ingress("rank_received",*request);
            busy = true;
            step.inputs.emplace_back(std::move(*request));
          } else if (auto* batch = std::get_if<ipc::BatchTokenizedGenerateReqInput>(&message)) {
            trace_ingress("rank_received",*batch);
            busy = true;
            step.inputs.emplace_back(std::move(*batch));
          } else if (auto* flush = std::get_if<ipc::FlushCacheReqInput>(&message)) {
            if (dp_enabled) {
              controls.inputs.emplace_back(std::move(*flush));
            } else if (pending_flush) {
              output->send(ipc::FlushCacheReqOutput{flush->request_id, false,
                  "Another flush_cache is already in progress."});
            } else if (flush->timeout_s <= 0.0 || !busy) {
              step.inputs.emplace_back(std::move(*flush));
            } else {
              pending_flush = PendingFlush{flush->request_id,
                  std::chrono::steady_clock::now() +
                  std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                      std::chrono::duration<double>(flush->timeout_s))};
            }
          } else if (auto* corpus = std::get_if<ipc::ExternalCorpusReqInput>(&message)) {
            // Corpus requests are controls.
            (dp_enabled ? controls : step).inputs.emplace_back(std::move(*corpus));
          } else if (auto* storage = std::get_if<ipc::HiCacheStorageReqInput>(&message)) {
            // HiCache storage attach/detach/clear are controls too.
            (dp_enabled ? controls : step).inputs.emplace_back(std::move(*storage));
          } else if (auto* abort = std::get_if<ipc::AbortReq>(&message)) {
            (dp_enabled ? controls : step).inputs.emplace_back(std::move(*abort));
          } else if (auto* shutdown = std::get_if<ipc::Shutdown>(&message)) {
            (dp_enabled ? controls : step).inputs.emplace_back(std::move(*shutdown));
            stop = true;
          } else {
            throw std::runtime_error("scheduler ingress received invalid message kind");
          }
        };
        if (was_idle) execution->record_scheduler_idle();
        if (!dp_enabled && was_idle && step.inputs.empty() && pending_corpus)
          (void)ingress->poll(1ms);
        // DP idle ranks must reach MLP-sync even without local requests.
        auto first = !dp_enabled && was_idle && step.inputs.empty() && !pending_corpus
            ? std::optional<ipc::Message>(ingress->receive()) : ingress->try_receive();
        execution->record_scheduler_active();
        if (first) pull(std::move(*first));
        while (!stop) {
          auto next = ingress->try_receive();
          if (!next) break;
          pull(std::move(*next));
        }
        if (!stop) for (auto& abort : timeouts) step.inputs.emplace_back(std::move(abort));
        if (pending_flush && std::chrono::steady_clock::now() >= pending_flush->deadline) {
          output->send(ipc::FlushCacheReqOutput{pending_flush->request_id, false,
              "Timed out waiting for idle state."});
          pending_flush.reset();
        }
        if (!dp_enabled && step.inputs.empty() && execution->is_fully_idle())
          continue;
      } else if (execution->active_request_count() == 0) {
        execution->record_scheduler_idle();
      }
      step = broadcast(local, attn_rank, std::move(step));
      if (!leader) execution->record_scheduler_active();
      if (dp_enabled) {
        controls = local_control_broadcast
            ? broadcast(local, attn_rank, std::move(controls))
            : broadcast(*tp_channels, rank, std::move(controls));
        // Deferred-flush decisions are made once per shard. Only a
        // flush control needs this extra local decision broadcast; ordinary
        // work and empty iterations do not add another exchange.
        if (std::any_of(controls.inputs.begin(), controls.inputs.end(), [](const auto& input) {
              return std::holds_alternative<ipc::FlushCacheReqInput>(input);
            })) {
          if (leader) {
            const bool busy = !execution->is_fully_idle() ||
                std::any_of(step.inputs.begin(), step.inputs.end(), [](const auto& input) {
                  return std::holds_alternative<ipc::TokenizedGenerateReqInput>(input) ||
                         std::holds_alternative<ipc::BatchTokenizedGenerateReqInput>(input);
                });
            std::erase_if(controls.inputs, [&](const auto& input) {
              const auto* flush = std::get_if<ipc::FlushCacheReqInput>(&input);
              if (!flush) return false;
              if (pending_flush) {
                output->send(ipc::FlushCacheReqOutput{flush->request_id, false,
                    "Another flush_cache is already in progress."});
                return true;
              }
              if (flush->timeout_s <= 0.0 || !busy) return false;
              pending_flush = PendingFlush{flush->request_id,
                  std::chrono::steady_clock::now() +
                  std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                      std::chrono::duration<double>(flush->timeout_s))};
              return true;
            });
          }
          controls = broadcast(local, attn_rank, std::move(controls));
        }
        step.inputs.insert(step.inputs.end(),
            std::make_move_iterator(controls.inputs.begin()),
            std::make_move_iterator(controls.inputs.end()));
      }
      epoch = step.epoch;
      const bool keep_running = apply_inputs(step);
      if (!keep_running && !dp_enabled) break;
      // In DP a local Shutdown still participates in this iteration's MLP
      // vote. The same global decision stops every rank before any forward.
      if (run_epoch(step)) break;
      publish_load();
    }
    execution->shutdown_collectives();
    // DP leaders share an output socket: the supervisor owns final shutdown,
    // so one shard must not stop the dispatcher while peers still send output.
    if (leader && !dp_enabled)
      (void)send_bounded(*output, ipc::Shutdown{"rank zero stopped"}, 100ms);
    return 0;
  } catch (const std::exception &error) {
    std::cerr << "qvac_grid_rank_worker rank " << rank << " epoch " << epoch
              << ": " << error.what() << '\n';
    send_fatal(status.get(), rank, epoch, error.what());
    if (leader)
      send_fatal(output.get(), rank, epoch, error.what());
    return 1;
  } catch (...) {
    std::cerr << "qvac_grid_rank_worker rank " << rank << " epoch " << epoch
              << ": non-standard worker exception\n";
    send_fatal(status.get(), rank, epoch, "non-standard worker exception");
    if (leader) {
      send_fatal(output.get(), rank, epoch, "non-standard worker exception");
    }
    return 1;
  }
}

// Ranks other than 0 when every rank has its own process.
std::size_t follower_count(const ParallelConfig &parallel_config) {
  if (parallel_config.local_devices.empty() ||
      parallel_config.same_device_tp2_compatibility)
    return 0;
  return parallel_config.local_devices.size() - 1;
}

// Groups ranks create for background threads: HiCache storage attaches two,
// its prefetch hit and completion groups.
std::size_t custom_cpu_group_count(const SchedulerProcessGroup::Options &options) {
  if (follower_count(options.parallel_config) == 0) return 0;
  return options.server_args.enable_hierarchical_cache ? 2 : 0;
}

} // namespace

SchedulerProcessEndpoints::SchedulerProcessEndpoints(std::size_t follower_count,
                                                     std::size_t custom_group_count)
    : ingress(ipc::IpcEndpoint::unique("qvac-grid-scheduler-ingress")),
      output(ipc::IpcEndpoint::unique("qvac-grid-scheduler-output")),
      status(ipc::IpcEndpoint::unique("qvac-grid-scheduler-status")),
      acknowledgement(ipc::IpcEndpoint::unique("qvac-grid-scheduler-ack")),
      consensus(ipc::IpcEndpoint::unique("qvac-grid-scheduler-consensus")) {
  follower_controls.reserve(follower_count);
  consensus_replies.reserve(follower_count);
  for (std::size_t rank = 1; rank <= follower_count; ++rank) {
    follower_controls.push_back(ipc::IpcEndpoint::unique(
        "qvac-grid-scheduler-control-" + std::to_string(rank)));
    consensus_replies.push_back(ipc::IpcEndpoint::unique(
        "qvac-grid-scheduler-consensus-" + std::to_string(rank)));
  }
  custom_groups.reserve(custom_group_count);
  custom_group_replies.reserve(custom_group_count * follower_count);
  for (std::size_t group = 0; group < custom_group_count; ++group) {
    const std::string prefix = "qvac-grid-scheduler-group-" + std::to_string(group);
    custom_groups.push_back(ipc::IpcEndpoint::unique(prefix));
    for (std::size_t rank = 1; rank <= follower_count; ++rank)
      custom_group_replies.push_back(
          ipc::IpcEndpoint::unique(prefix + "-" + std::to_string(rank)));
  }
}

SchedulerProcessEndpoints::SchedulerProcessEndpoints(
    std::filesystem::path ingress_path, std::filesystem::path output_path,
    std::filesystem::path status_path,
    std::filesystem::path acknowledgement_path,
    std::vector<std::filesystem::path> follower_paths,
    std::filesystem::path consensus_path,
    std::vector<std::filesystem::path> consensus_reply_paths,
    std::vector<std::filesystem::path> custom_group_paths,
    std::vector<std::filesystem::path> custom_group_reply_paths)
    : ingress(std::move(ingress_path), false),
      output(std::move(output_path), false),
      status(std::move(status_path), false),
      acknowledgement(std::move(acknowledgement_path), false),
      consensus(std::move(consensus_path), false) {
  follower_controls.reserve(follower_paths.size());
  for (std::filesystem::path &path : follower_paths) {
    follower_controls.emplace_back(std::move(path), false);
  }
  consensus_replies.reserve(consensus_reply_paths.size());
  for (std::filesystem::path &path : consensus_reply_paths) {
    consensus_replies.emplace_back(std::move(path), false);
  }
  for (std::filesystem::path &path : custom_group_paths)
    custom_groups.emplace_back(std::move(path), false);
  for (std::filesystem::path &path : custom_group_reply_paths)
    custom_group_replies.emplace_back(std::move(path), false);
}

SchedulerProcessArguments
parse_scheduler_process_arguments(int argc, char *argv[]) {
  SchedulerProcessArguments result;
  std::unordered_set<std::string> seen;
  for (int index = 1; index < argc; ++index) {
    const std::string_view option(argv[index]);
    const std::function<std::string_view()> value = [&]() -> std::string_view {
      if (index + 1 >= argc) {
        throw std::invalid_argument(std::string(option) + " requires a value");
      }
      return argv[++index];
    };
    auto unique_value = [&]() -> std::string_view {
      if (!seen.emplace(option).second) {
        throw std::invalid_argument(std::string(option) +
                                    " may only be specified once");
      }
      return value();
    };

    if (option == "--ingress-path") {
      result.ingress_path = unique_value();
    } else if (option == "--output-path") {
      result.output_path = unique_value();
    } else if (option == "--status-path") {
      result.status_path = unique_value();
    } else if (option == "--acknowledgement-path") {
      result.acknowledgement_path = unique_value();
    } else if (option == "--follower-control-path") {
      result.follower_control_paths.emplace_back(value());
    } else if (option == "--consensus-path") {
      result.consensus_path = unique_value();
    } else if (option == "--consensus-reply-path") {
      result.consensus_reply_paths.emplace_back(value());
    } else if (option == "--custom-group-path") {
      result.custom_group_paths.emplace_back(value());
    } else if (option == "--custom-group-reply-path") {
      result.custom_group_reply_paths.emplace_back(value());
    } else if (option == "--rank") {
      result.rank = parse_integer_argument<int>(option, unique_value());
    } else if (option == "--world-size") {
      result.world_size = parse_integer_argument<int>(option, unique_value());
    } else if (option == "--attn-dp-size") {
      result.attn_dp_size = parse_integer_argument<int>(option, unique_value());
    } else if (option == "--enable-dp-attention-local-control-broadcast") {
      result.enable_dp_attention_local_control_broadcast = true;
    } else if (option == "--device") {
      result.device = parse_integer_argument<int>(option, unique_value());
    } else if (option == "--parent-pid") {
      result.parent_pid = parse_integer_argument<pid_t>(option, unique_value());
    } else if (option == "--local-ranks") {
      result.local_ranks = parse_integer_argument<int>(option, unique_value());
    } else if (option == "--consensus-timeout-ms") {
      result.consensus_timeout = std::chrono::milliseconds(
          parse_integer_argument<std::int64_t>(option, unique_value()));
    } else if (option == "--startup-timeout-ms") {
      result.startup_timeout = std::chrono::milliseconds(
          parse_integer_argument<std::int64_t>(option, unique_value()));
    } else if (option == "--nccl-unique-id") {
      result.nccl_unique_id = unique_value();
    } else if (option == "--bootstrap-fd") {
      result.bootstrap_fd = parse_integer_argument<int>(option, unique_value());
    } else if (option == "--server-args") {
      result.server_args = deserialize_server_args(unique_value());
      result.schedule = schedule_arguments(result.server_args);
      result.deterministic_inference = result.server_args.enable_deterministic_inference;
      if (!result.server_args.random_seed)
        throw std::invalid_argument("rank ServerArgs requires a resolved random_seed");
      result.random_seed = *result.server_args.random_seed;
      result.sampling_backend = resolve_sampling_backend(result.server_args.sampling_backend,
                                                        result.deterministic_inference);
    } else {
      throw std::invalid_argument("unknown rank-worker option: " + std::string(option));
    }
  }

  for (const std::string_view required :
       {"--ingress-path", "--output-path", "--status-path",
        "--acknowledgement-path", "--consensus-path", "--rank",
        "--world-size", "--device", "--parent-pid", "--consensus-timeout-ms",
        "--startup-timeout-ms", "--server-args"}) {
    if (!seen.contains(std::string(required))) {
      throw std::invalid_argument("missing rank-worker option: " +
                                  std::string(required));
    }
  }
  if (result.local_ranks != 1 || result.world_size <= 0 ||
             result.rank < 0 || result.rank >= result.world_size ||
             result.device < 0 || result.parent_pid <= 0 ||
             result.follower_control_paths.size() !=
                 static_cast<std::size_t>(result.world_size - 1) ||
             result.consensus_reply_paths.size() !=
                 result.follower_control_paths.size() ||
             result.custom_group_reply_paths.size() !=
                 result.custom_group_paths.size() *
                     result.follower_control_paths.size()) {
    throw std::invalid_argument(
        "rank-worker topology must contain world_size ranks and one CUDA "
        "device per process");
  }
  (void)ParallelTopology(result.world_size, result.attn_dp_size);
  const auto any_empty = [](const std::vector<std::filesystem::path> &paths) {
    return std::any_of(paths.begin(), paths.end(),
                       [](const auto &path) { return path.empty(); });
  };
  if (result.ingress_path.empty() || result.output_path.empty() ||
      result.status_path.empty() || result.acknowledgement_path.empty() ||
      result.consensus_path.empty() ||
      any_empty(result.follower_control_paths) ||
      any_empty(result.consensus_reply_paths) ||
      any_empty(result.custom_group_paths) ||
      any_empty(result.custom_group_reply_paths)) {
    throw std::invalid_argument("rank-worker paths must be non-empty");
  }
  if (result.consensus_timeout.count() <= 0) {
    throw std::invalid_argument("--consensus-timeout-ms must be positive");
  }
  if (result.startup_timeout.count() <= 0) {
    throw std::invalid_argument("--startup-timeout-ms must be positive");
  }
  const bool has_unique_id = seen.contains("--nccl-unique-id");
  const bool has_bootstrap_fd = seen.contains("--bootstrap-fd");
  if (result.rank == 0) {
    if (!has_bootstrap_fd || has_unique_id || result.bootstrap_fd < 0) {
      throw std::invalid_argument(
          "rank zero requires only a valid bootstrap file descriptor");
    }
  } else if (!has_unique_id || has_bootstrap_fd ||
             !valid_nccl_unique_id(result.nccl_unique_id)) {
    throw std::invalid_argument(
        "rank one requires only a valid NCCL unique ID");
  }
  return result;
}

int run_scheduler_process(SchedulerProcessArguments arguments,
                          const RankExecutionFactory &make_execution) noexcept {
  try {
    // A rank dies with the process that spawned it, so a server killed
    // without its shutdown path (SIGKILL, a crash) leaves no rank holding
    // GPU memory. A server that is already gone before the death signal is
    // armed is caught by the parent-pid check.
    if (::prctl(PR_SET_PDEATHSIG, SIGKILL) != 0)
      throw std::system_error(errno, std::generic_category(), "prctl(PR_SET_PDEATHSIG)");
    if (::getppid() != arguments.parent_pid) {
      std::cerr << "qvac_grid_rank_worker: parent process " << arguments.parent_pid
                << " exited before the rank started\n";
      return 2;
    }
    if (arguments.rank == 0) {
      const int bootstrap_fd = arguments.bootstrap_fd;
      try {
        ncclUniqueId unique_id{};
        check_nccl(ncclGetUniqueId(&unique_id), "ncclGetUniqueId(rank zero)");
        arguments.nccl_unique_id = encode_unique_id(unique_id);
        write_rank_zero_bootstrap_id(bootstrap_fd, arguments.nccl_unique_id,
                                     arguments.consensus_timeout);
      } catch (...) {
        (void)::close(bootstrap_fd);
        throw;
      }
      (void)::close(bootstrap_fd);
      arguments.bootstrap_fd = -1;
    }
    set_worker_environment(arguments);
    set_deterministic_inference(arguments.deterministic_inference);
    set_bf16_gemm_backend(arguments.server_args.bf16_gemm_backend);
    set_fused_hc_up_mix(arguments.server_args.enable_fused_hc_up_mix);
    set_fused_hc_combine_gate(arguments.server_args.enable_fused_hc_combine_gate);
    set_split_k_qsa_decode(arguments.server_args.enable_split_k_qsa_decode);
    set_fp8_gemm_backend(arguments.server_args.fp8_gemm_backend);
    initialize_quantization_backends(arguments.server_args.moe_runner_backend,
                                     arguments.server_args.fp4_gemm_backend,
                                     arguments.server_args.speculative_moe_runner_backend);
    const SchedulerProcessEndpoints endpoints(
        std::move(arguments.ingress_path), std::move(arguments.output_path),
        std::move(arguments.status_path),
        std::move(arguments.acknowledgement_path),
        std::move(arguments.follower_control_paths),
        std::move(arguments.consensus_path),
        std::move(arguments.consensus_reply_paths),
        std::move(arguments.custom_group_paths),
        std::move(arguments.custom_group_reply_paths));
    return scheduler_main(endpoints, arguments.rank, arguments.device,
                          arguments.world_size, arguments.consensus_timeout,
                          arguments.startup_timeout,
                          arguments.schedule.watchdog_timeout, arguments.attn_dp_size,
                          arguments.enable_dp_attention_local_control_broadcast, make_execution);
  } catch (const std::exception &error) {
    std::cerr << "qvac_grid_rank_worker: " << error.what() << '\n';
    return 2;
  } catch (...) {
    std::cerr << "qvac_grid_rank_worker: non-standard exception\n";
    return 2;
  }
}

class SchedulerProcessGroup::Impl final {
public:
  Impl(Options options, Callbacks callbacks)
      : options_(std::move(options)), callbacks_(std::move(callbacks)),
        topology_(options_.parallel_config.tp_size, options_.parallel_config.attn_dp_size,
                  options_.parallel_config.ep_size),
        endpoints_(follower_count(options_.parallel_config),
                   custom_cpu_group_count(options_)),
        load_snapshot_path_(endpoints_.ingress.path().string() + ".loads"),
        ingress_activity_(IngressActivity::create(endpoints_.ingress.path().string() + ".intake")) {
    const ParallelConfig &parallel_config = options_.parallel_config;
    parallel_config.validate_coordinator();
    if (topology_.attn_dp_size() > 1) {
      for (int dp = 0; dp < topology_.attn_dp_size(); ++dp) {
        auto endpoints = attention_endpoints(endpoints_, topology_, dp);
        for (const auto* endpoint : {&endpoints.ingress, &endpoints.acknowledgement,
                                    &endpoints.consensus})
          shard_cleanup_.emplace_back(endpoint->path());
        shard_cleanup_.emplace_back(endpoints.ingress.path().string() + ".loads");
        shard_cleanup_.emplace_back(endpoints.acknowledgement.path().string() + ".steps");
        for (const auto& endpoint : endpoints.follower_controls)
          shard_cleanup_.emplace_back(endpoint.path());
        for (const auto& endpoint : endpoints.consensus_replies)
          shard_cleanup_.emplace_back(endpoint.path());
        for (const auto& endpoint : endpoints.custom_groups)
          shard_cleanup_.emplace_back(endpoint.path());
        for (const auto& endpoint : endpoints.custom_group_replies)
          shard_cleanup_.emplace_back(endpoint.path());
        shard_endpoints_.push_back(std::move(endpoints));
      }
      controller_ = std::make_unique<DataParallelController>(topology_, options_.load_balance_method,
          options_.enable_dp_attention_local_control_broadcast, [this] { return get_loads(); });
    }
    const std::vector<int> &devices = parallel_config.local_devices;
    if (parallel_config.same_device_tp2_compatibility)
      throw std::invalid_argument("tensor parallelism requires one worker process per CUDA device");
    const std::size_t worker_count = devices.size();

    const std::filesystem::path worker_executable = rank_worker_executable();
    if (::access(worker_executable.c_str(), X_OK) != 0) {
      throw std::system_error(errno, std::generic_category(),
                              "rank worker is not executable: " +
                                  worker_executable.string());
    }
    workers_.reserve(devices.size());
    pid_t process_group = -1;
    BootstrapPipe bootstrap_pipe;
    std::string encoded_id;
    try {
      bootstrap_pipe = create_bootstrap_pipe();
      for (std::size_t rank = 0; rank < worker_count; ++rank) {
        std::vector<std::string> arguments{worker_executable.string()};
        append_argument(arguments, "--architecture", options_.architecture);
        append_argument(arguments, "--ingress-path",
                        endpoints_.ingress.path().string());
        append_argument(arguments, "--output-path",
                        endpoints_.output.path().string());
        append_argument(arguments, "--status-path",
                        endpoints_.status.path().string());
        append_argument(arguments, "--acknowledgement-path",
                        endpoints_.acknowledgement.path().string());
        for (const ipc::IpcEndpoint &endpoint : endpoints_.follower_controls) {
          append_argument(arguments, "--follower-control-path",
                          endpoint.path().string());
        }
        append_argument(arguments, "--consensus-path",
                        endpoints_.consensus.path().string());
        for (const ipc::IpcEndpoint &endpoint : endpoints_.consensus_replies) {
          append_argument(arguments, "--consensus-reply-path",
                          endpoint.path().string());
        }
        for (const ipc::IpcEndpoint &endpoint : endpoints_.custom_groups)
          append_argument(arguments, "--custom-group-path", endpoint.path().string());
        for (const ipc::IpcEndpoint &endpoint : endpoints_.custom_group_replies)
          append_argument(arguments, "--custom-group-reply-path", endpoint.path().string());
        if (topology_.attn_dp_size() > 1) {
          append_argument(arguments, "--attn-dp-size", std::to_string(topology_.attn_dp_size()));
          if (options_.enable_dp_attention_local_control_broadcast)
            arguments.push_back("--enable-dp-attention-local-control-broadcast");
        }
        append_argument(arguments, "--rank", std::to_string(rank));
        append_argument(arguments, "--world-size",
                        std::to_string(parallel_config.tp_size));
        append_argument(arguments, "--device", std::to_string(devices[rank]));
        append_argument(arguments, "--parent-pid", std::to_string(::getpid()));
        append_argument(
            arguments, "--consensus-timeout-ms",
            std::to_string(options_.consensus_timeout.count()));
        append_argument(arguments, "--startup-timeout-ms",
                        std::to_string(options_.startup_timeout.count()));
        ServerArgs server_args = options_.server_args;
        apply_schedule_arguments(server_args, options_.schedule);
        server_args.enable_deterministic_inference = options_.deterministic_inference;
        server_args.random_seed = options_.random_seed;
        server_args.sampling_backend = options_.sampling_backend == SamplingBackend::kPyTorch
            ? "pytorch" : "flashinfer";
        server_args.tp_size = parallel_config.tp_size;
        append_argument(arguments, "--server-args", serialize_server_args(server_args));
        int bootstrap_worker_fd = -1;
        if (rank == 0) {
          bootstrap_worker_fd = 198;
          while (bootstrap_worker_fd == bootstrap_pipe.read_fd ||
                 bootstrap_worker_fd == bootstrap_pipe.write_fd) {
            ++bootstrap_worker_fd;
          }
          append_argument(arguments, "--bootstrap-fd",
                          std::to_string(bootstrap_worker_fd));
        } else {
          append_argument(arguments, "--nccl-unique-id", encoded_id);
        }

        std::vector<char *> argument_pointers;
        argument_pointers.reserve(arguments.size() + 1);
        for (std::string &argument : arguments)
          argument_pointers.push_back(argument.data());
        argument_pointers.push_back(nullptr);

        posix_spawn_file_actions_t file_actions;
        bool file_actions_initialized = false;
        int spawn_status = 0;
        if (rank == 0) {
          spawn_status = ::posix_spawn_file_actions_init(&file_actions);
          if (spawn_status == 0) {
            file_actions_initialized = true;
            spawn_status = ::posix_spawn_file_actions_adddup2(
                &file_actions, bootstrap_pipe.write_fd, bootstrap_worker_fd);
          }
          if (spawn_status == 0) {
            spawn_status = ::posix_spawn_file_actions_addclose(
                &file_actions, bootstrap_pipe.read_fd);
          }
          if (spawn_status == 0) {
            spawn_status = ::posix_spawn_file_actions_addclose(
                &file_actions, bootstrap_pipe.write_fd);
          }
          if (spawn_status != 0) {
            if (file_actions_initialized)
              (void)::posix_spawn_file_actions_destroy(&file_actions);
            throw std::system_error(spawn_status, std::generic_category(),
                                    "rank-zero posix_spawn file actions");
          }
        }

        sigset_t signal_mask;
        if (::sigemptyset(&signal_mask) != 0) {
          if (file_actions_initialized)
            (void)::posix_spawn_file_actions_destroy(&file_actions);
          throw std::system_error(errno, std::generic_category(),
                                  "sigemptyset");
        }
        posix_spawnattr_t attributes;
        spawn_status = ::posix_spawnattr_init(&attributes);
        if (spawn_status != 0) {
          if (file_actions_initialized)
            (void)::posix_spawn_file_actions_destroy(&file_actions);
          throw std::system_error(spawn_status, std::generic_category(),
                                  "posix_spawnattr_init");
        }
        spawn_status = ::posix_spawnattr_setflags(
            &attributes, POSIX_SPAWN_SETPGROUP | POSIX_SPAWN_SETSIGMASK);
        if (spawn_status == 0) {
          spawn_status = ::posix_spawnattr_setpgroup(
              &attributes, process_group > 0 ? process_group : 0);
        }
        if (spawn_status == 0) {
          spawn_status =
              ::posix_spawnattr_setsigmask(&attributes, &signal_mask);
        }
        pid_t child = -1;
        if (spawn_status == 0) {
          spawn_status =
              ::posix_spawn(&child, worker_executable.c_str(),
                            file_actions_initialized ? &file_actions : nullptr,
                            &attributes, argument_pointers.data(), environ);
        }
        (void)::posix_spawnattr_destroy(&attributes);
        if (file_actions_initialized)
          (void)::posix_spawn_file_actions_destroy(&file_actions);
        if (spawn_status != 0) {
          throw std::system_error(spawn_status, std::generic_category(),
                                  "posix_spawn(" + worker_executable.string() +
                                      ")");
        }

        if (process_group < 0)
          process_group = child;
        process_group_ = process_group;
        register_process_group(process_group);
        workers_.push_back({child, static_cast<int>(rank), devices[rank]});
        if (rank == 0) {
          (void)::close(bootstrap_pipe.write_fd);
          bootstrap_pipe.write_fd = -1;
          encoded_id = receive_rank_zero_bootstrap_id(
              bootstrap_pipe.read_fd, child, options_.startup_timeout);
          (void)::close(bootstrap_pipe.read_fd);
          bootstrap_pipe.read_fd = -1;
        }
      }

      // Rank zero owns NCCL bootstrap and remains alive while the other
      // ranks join with the returned ID. Parent CUDA/ZeroMQ state is created
      // only after every fresh worker image has been spawned.
      parent_context_ = std::make_unique<ipc::Context>();
      ingress_ = std::make_unique<ipc::Socket>(*parent_context_,
                                               ipc::SocketType::Push);
      status_ = std::make_unique<ipc::Socket>(*parent_context_,
                                              ipc::SocketType::Pull);
      if (!controller_) ingress_->bind(endpoints_.ingress.endpoint());
      else for (const auto& endpoints : shard_endpoints_) {
        shard_ingress_.emplace_back(*parent_context_, ipc::SocketType::Push);
        shard_ingress_.back().bind(endpoints.ingress.endpoint());
      }
      status_->bind(endpoints_.status.endpoint());
      start_output_dispatcher();

      {
        std::unique_lock<std::mutex> lock(dispatcher_start_mutex_);
        if (!dispatcher_start_cv_.wait_for(
                lock, 10s, [this] { return dispatcher_started_; })) {
          throw std::runtime_error("parent output dispatcher failed to start");
        }
        if (!dispatcher_start_error_.empty()) {
          throw std::runtime_error(dispatcher_start_error_);
        }
      }
      wait_for_startup();
      supervisor_ = std::thread([this] { supervise_workers(); });
    } catch (...) {
      if (bootstrap_pipe.read_fd >= 0)
        (void)::close(bootstrap_pipe.read_fd);
      if (bootstrap_pipe.write_fd >= 0)
        (void)::close(bootstrap_pipe.write_fd);
      shutting_down_.store(true);
      terminate_process_group(SIGKILL);
      reap_workers_bounded(2s);
      unregister_process_group(process_group_);
      dispatcher_stop_.store(true);
      callbacks_.stop();
      if (dispatcher_.joinable())
        dispatcher_.join();
      throw;
    }
  }

  ~Impl() { shutdown(); }
  std::shared_ptr<IngressActivity> ingress_activity() const { return ingress_activity_; }
  // Each attention shard's leader publishes its own snapshot.
  std::vector<LoadSnapshot> get_loads() const {
    std::vector<LoadSnapshot> loads;
    if (shard_endpoints_.empty()) {
      loads.push_back(read_load_snapshot(endpoints_.ingress.path().string() + ".loads"));
      return loads;
    }
    for (const auto& endpoint : shard_endpoints_)
      loads.push_back(read_load_snapshot(endpoint.ingress.path().string() + ".loads"));
    return loads;
  }

  void send(const ipc::Message &message) {
    std::visit([](const auto& value) { trace_ingress("submit_begin",value); },message);
    std::lock_guard<std::mutex> lock(ingress_mutex_);
    if (!ingress_) throw std::runtime_error("the scheduler processes are shut down");
    // Validate a routed batch before dispatching any row. DP1 retains its
    // single validation at the existing socket boundary.
    if (controller_) ipc::validate(message);
    const auto transmit = [&](ipc::Socket& socket, const ipc::Message& value,
                              std::uint32_t readers) {
      bool has_images = false;
      std::visit([&](const auto& row) {
        visit_multimodal(row, [&](const auto&) { has_images = true; });
      }, value);
      if (!has_images) { socket.send(value); return; }
      // Export once for all readers. The shard leader broadcasts the handles
      // it received; it never repacks/copies the full CPU feature for followers.
      auto transported = value;
      std::visit([](const auto& row) { trace_ingress("export_begin", row); }, value);
      std::visit([&](auto& row) {
        visit_multimodal(row, [&](auto& output) { shared_features_.share(output, readers); });
      }, transported);
      std::visit([](const auto& row) { trace_ingress("export_end", row); }, value);
      socket.send(transported);
    };
    const auto submitted = [&] {
      std::visit([](const auto& value) { trace_ingress("submit_end", value); }, message);
    };
    if (!controller_) {
      transmit(*ingress_, message, static_cast<std::uint32_t>(workers_.size()));
      submitted();
      return;
    }
    const auto routing = [](const ipc::TokenizedGenerateReqInput& row) {
      return DataParallelController::RequestRouting{row.routed_dp_rank, row.bootstrap_room,
          static_cast<std::int64_t>(row.prompt_token_ids.size()),
          row.request_id.starts_with("HEALTH_CHECK")};
    };
    const auto send_request = [&](std::size_t slot, const ipc::TokenizedGenerateReqInput& row) {
      transmit(shard_ingress_.at(slot), row, topology_.attn_tp_size());
    };
    if (const auto* row = std::get_if<ipc::TokenizedGenerateReqInput>(&message)) {
      send_request(controller_->dispatch(routing(*row)), *row);
    } else if (const auto* batch = std::get_if<ipc::BatchTokenizedGenerateReqInput>(&message)) {
      std::vector<DataParallelController::RequestRouting> routes;
      for (const auto& row : batch->batch) routes.push_back(routing(row));
      std::size_t index = 0;
      controller_->dispatch_batch_generate(routes, [&](auto slot, const auto&) {
        send_request(slot, batch->batch.at(index++));
      });
    } else {
      for (const auto slot : controller_->control_workers()) shard_ingress_.at(slot).send(message);
    }
    submitted();
  }

  bool shutting_down() const noexcept { return shutting_down_.load(); }

  std::size_t size() const noexcept { return workers_.size(); }
  bool supports_input_logprobs() const noexcept { return supports_input_logprobs_; }
  ipc::PoolCapacities pool_capacities() const noexcept {
    return pool_capacities_;
  }
  ipc::RankResolvedArgs resolved_args() const { return resolved_args_; }

  // The request goes to rank 0, which answers once the ranks flushed (or could
  // not).
  ipc::FlushCacheReqOutput flush_cache(double timeout_s) {
    const std::string request_id =
        "flush-" + std::to_string(::getpid()) + "-" + std::to_string(next_flush_id_++);
    {
      std::lock_guard<std::mutex> lock(flush_mutex_);
      flush_replies_.emplace(request_id, std::nullopt);
      flush_counts_.emplace(request_id, 0);
    }
    try {
      send(ipc::FlushCacheReqInput{request_id, timeout_s});
    } catch (...) {
      std::lock_guard<std::mutex> lock(flush_mutex_);
      flush_replies_.erase(request_id);
      flush_counts_.erase(request_id);
      throw;
    }
    std::unique_lock<std::mutex> lock(flush_mutex_);
    flush_cv_.wait(lock, [&] {
      return flush_counts_.at(request_id) == static_cast<std::size_t>(topology_.attn_dp_size()) || dispatcher_stop_.load();
    });
    std::optional<ipc::FlushCacheReqOutput> reply = std::move(flush_replies_.at(request_id));
    flush_replies_.erase(request_id);
    const bool all_replied = flush_counts_.at(request_id) == static_cast<std::size_t>(topology_.attn_dp_size());
    flush_counts_.erase(request_id);
    if (!reply || !all_replied)
      return {request_id, false, "the scheduler processes stopped"};
    return std::move(*reply);
  }

  ExternalCorpusReqOutput external_corpus(ExternalCorpusReqInput req) {
    const auto id = "corpus-" + std::to_string(::getpid()) + "-" + std::to_string(next_flush_id_++);
    std::visit([&](auto& value) { value.request_id = id; }, req.request);
    {
      std::lock_guard lock(flush_mutex_);
      corpus_replies_.emplace(id, std::nullopt);
    }
    try { send(req); }
    catch (...) {
      std::lock_guard lock(flush_mutex_); corpus_replies_.erase(id); throw;
    }
    std::unique_lock lock(flush_mutex_);
    flush_cv_.wait(lock, [&] { return corpus_replies_.at(id).has_value() || dispatcher_stop_.load(); });
    auto reply = std::move(corpus_replies_.at(id));
    corpus_replies_.erase(id);
    return reply ? std::move(*reply) : external_corpus_error(req, "the scheduler processes stopped");
  }

  HiCacheStorageReqOutput hicache_storage(HiCacheStorageReqInput req) {
    const auto id = "hicache-storage-" + std::to_string(::getpid()) + "-" + std::to_string(next_flush_id_++);
    req.request_id = id;
    {
      std::lock_guard lock(flush_mutex_);
      hicache_storage_replies_.emplace(id, std::vector<HiCacheStorageReqOutput>{});
    }
    try { send(req); }
    catch (...) {
      std::lock_guard lock(flush_mutex_); hicache_storage_replies_.erase(id); throw;
    }
    const auto shards = static_cast<std::size_t>(topology_.attn_dp_size());
    std::unique_lock lock(flush_mutex_);
    flush_cv_.wait(lock, [&] {
      return hicache_storage_replies_.at(id).size() == shards || dispatcher_stop_.load();
    });
    auto replies = std::move(hicache_storage_replies_.at(id));
    hicache_storage_replies_.erase(id);
    if (replies.size() != shards) return {id, false, "the scheduler processes stopped"};
    // Clear returns the first reply; attach and detach merge them.
    if (std::holds_alternative<ClearHiCacheReqInput>(req.request) || shards == 1)
      return std::move(replies.front());
    HiCacheStorageReqOutput merged{id, true, ""};
    for (std::size_t i = 0; i < replies.size(); ++i) {
      merged.success = merged.success && replies[i].success;
      merged.message += (i ? " | " : "") + replies[i].message;
    }
    return merged;
  }
  std::vector<std::int64_t> process_ids() const {
    std::lock_guard<std::mutex> lock(worker_mutex_);
    std::vector<std::int64_t> result;
    result.reserve(workers_.size());
    for (const WorkerSlot &worker : workers_) {
      result.push_back(worker.process_id);
    }
    return result;
  }

  void shutdown() noexcept {
    if (shutting_down_.exchange(true))
      return;
    try {
      std::lock_guard<std::mutex> lock(ingress_mutex_);
      if (ingress_) {
        if (!controller_) (void)send_bounded(*ingress_, ipc::Shutdown{"parent shutdown"}, 100ms);
        else for (const auto slot : controller_->control_workers())
          (void)send_bounded(shard_ingress_.at(slot), ipc::Shutdown{"parent shutdown"}, 100ms);
      }
    } catch (...) {
    }
    if (!reap_workers_bounded(kShutdownTimeout)) {
      terminate_process_group(SIGTERM);
      if (!reap_workers_bounded(500ms)) {
        terminate_process_group(SIGKILL);
        (void)reap_workers_bounded(1s);
      }
    }
    dispatcher_stop_.store(true);
    callbacks_.stop();
    if (supervisor_.joinable())
      supervisor_.join();
    if (dispatcher_.joinable())
      dispatcher_.join();
    unregister_process_group(process_group_);
    std::lock_guard<std::mutex> lock(ingress_mutex_);
    status_.reset();
    ingress_.reset();
    shard_ingress_.clear();
    parent_context_.reset();
  }

private:
  void start_output_dispatcher() {
    dispatcher_ = std::thread([this] {
      try {
        ipc::Socket output(*parent_context_, ipc::SocketType::Pull);
        output.bind(endpoints_.output.endpoint());
        {
          std::lock_guard<std::mutex> lock(dispatcher_start_mutex_);
          dispatcher_started_ = true;
        }
        dispatcher_start_cv_.notify_all();
        while (!dispatcher_stop_.load()) {
          if (!output.poll(kWorkerPoll)) {
            if (shutting_down_.load() && all_workers_reaped())
              break;
            continue;
          }
          ipc::Message message = output.receive();
          if (std::holds_alternative<ipc::BatchTokenIDOutput>(message)) {
            callbacks_.output(
                std::get<ipc::BatchTokenIDOutput>(std::move(message)));
          } else if (auto *flush = std::get_if<ipc::FlushCacheReqOutput>(&message)) {
            {
              std::lock_guard<std::mutex> lock(flush_mutex_);
              const auto waiter = flush_replies_.find(flush->request_id);
              if (waiter == flush_replies_.end())
                throw std::runtime_error("flush_cache reply for an unknown request");
              if (!waiter->second) waiter->second = *flush;
              else {
                waiter->second->success &= flush->success;
                if (!flush->success && waiter->second->message.empty())
                  waiter->second->message = flush->message;
              }
              if (++flush_counts_.at(flush->request_id) > static_cast<std::size_t>(topology_.attn_dp_size()))
                throw std::runtime_error("duplicate shard flush response");
            }
            flush_cv_.notify_all();
          } else if (auto* corpus = std::get_if<ExternalCorpusReqOutput>(&message)) {
            {
              std::lock_guard lock(flush_mutex_);
              const auto waiter = corpus_replies_.find(external_corpus_request_id(*corpus));
              if (waiter == corpus_replies_.end()) throw std::runtime_error("external corpus reply for an unknown request");
              waiter->second = std::move(*corpus);
            }
            flush_cv_.notify_all();
          } else if (auto* storage = std::get_if<HiCacheStorageReqOutput>(&message)) {
            {
              std::lock_guard lock(flush_mutex_);
              const auto waiter = hicache_storage_replies_.find(storage->request_id);
              if (waiter == hicache_storage_replies_.end())
                throw std::runtime_error("HiCache storage reply for an unknown request");
              if (waiter->second.size() >= static_cast<std::size_t>(topology_.attn_dp_size()))
                throw std::runtime_error("duplicate shard HiCache storage response");
              waiter->second.push_back(std::move(*storage));
            }
            flush_cv_.notify_all();
          } else if (std::holds_alternative<ipc::WorkerError>(message)) {
            const ipc::WorkerError &error = std::get<ipc::WorkerError>(message);
            callbacks_.fail(error.message);
            if (error.fatal)
              terminate_process_group(SIGTERM);
          } else if (std::holds_alternative<ipc::Shutdown>(message)) {
            break;
          } else {
            throw std::runtime_error(
                "parent output received invalid message kind");
          }
        }
      } catch (const std::exception &error) {
        {
          std::lock_guard<std::mutex> lock(dispatcher_start_mutex_);
          if (!dispatcher_started_) {
            dispatcher_start_error_ =
                std::string("output dispatcher: ") + error.what();
            dispatcher_started_ = true;
          }
        }
        dispatcher_start_cv_.notify_all();
        callbacks_.fail(std::string("output dispatcher: ") + error.what());
        terminate_process_group(SIGTERM);
      }
      {
        std::lock_guard<std::mutex> lock(flush_mutex_);
        dispatcher_stop_.store(true);
      }
      flush_cv_.notify_all();
      callbacks_.stop();
    });
  }

  // Every rank reports ready, and a rank that exits first fails the startup.
  void wait_for_startup() {
    std::vector<bool> ready(workers_.size(), false);
    std::size_t ready_count = 0;
    const auto deadline =
        std::chrono::steady_clock::now() + options_.startup_timeout;
    while (ready_count != workers_.size()) {
      const auto now = std::chrono::steady_clock::now();
      if (now >= deadline) {
        throw std::runtime_error("worker startup timed out");
      }
      for (const WorkerSlot &worker : workers_) {
        int status = 0;
        const pid_t exited = ::waitpid(worker.process_id, &status, WNOHANG);
        if (exited == worker.process_id) {
          std::string detail = "worker rank " + std::to_string(worker.rank);
          if (WIFSIGNALED(status)) {
            detail +=
                " terminated by signal " + std::to_string(WTERMSIG(status));
          } else if (WIFEXITED(status)) {
            detail +=
                " exited with status " + std::to_string(WEXITSTATUS(status));
          } else {
            detail += " exited during startup";
          }
          throw std::runtime_error(detail);
        }
      }
      const auto remaining =
          std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now);
      if (!status_->poll(std::min(kWorkerPoll, remaining))) {
        continue;
      }
      ipc::Message message = status_->receive();
      if (std::holds_alternative<ipc::WorkerError>(message)) {
        throw std::runtime_error(std::get<ipc::WorkerError>(message).message);
      }
      if (!std::holds_alternative<ipc::Ready>(message)) {
        throw std::runtime_error(
            "worker status received invalid startup message");
      }
      const ipc::Ready &value = std::get<ipc::Ready>(message);
      if (value.rank < 0 ||
          static_cast<std::size_t>(value.rank) >= workers_.size()) {
        throw std::runtime_error("worker readiness rank is invalid");
      }
      const WorkerSlot &worker =
          workers_.at(static_cast<std::size_t>(value.rank));
      if (ready[static_cast<std::size_t>(value.rank)] ||
          value.process_id != worker.process_id ||
          value.device != worker.device || value.python_runtime_mapped) {
        throw std::runtime_error("invalid process-rank startup response");
      }
      if (ready_count == 0)
        supports_input_logprobs_ = value.supports_input_logprobs;
      else if (value.supports_input_logprobs != supports_input_logprobs_)
        throw std::runtime_error("ranks disagree on input logprob support");
      const ipc::PoolCapacities capacities{
          value.request_pool_capacity, value.kv_page_size,
          value.kv_page_count, value.recurrent_state_capacity};
      if (capacities.request_pool_capacity == 0 ||
          capacities.kv_page_size <= 0 || capacities.kv_page_count <= 0 ||
          capacities.recurrent_state_capacity < 0) {
        throw std::runtime_error("worker reported invalid pool capacities");
      }
      if (ready_count == 0)
        pool_capacities_ = capacities;
      else if (capacities != pool_capacities_)
        throw std::runtime_error("ranks disagree on resolved pool capacities");
      if (value.rank == 0)
        resolved_args_ = {value.mem_fraction_static, value.chunked_prefill_size,
                          value.attention_backend, value.moe_runner_backend,
                          value.kv_cache_dtype};
      ready[static_cast<std::size_t>(value.rank)] = true;
      ++ready_count;
    }
  }

  // A rank that reports a fatal error or exits before shutdown fails every
  // request and stops the whole group.
  void supervise_workers() {
    while (true) {
      try {
        if (status_ && status_->poll(kWorkerPoll)) {
          ipc::Message message = status_->receive();
          if (std::holds_alternative<ipc::WorkerError>(message)) {
            const ipc::WorkerError &error = std::get<ipc::WorkerError>(message);
            callbacks_.fail(error.message);
            if (error.fatal) {
              terminate_process_group(SIGTERM);
              raise_fatal();
            }
          }
        }
      } catch (const std::exception &error) {
        callbacks_.fail(std::string("worker supervisor: ") + error.what());
        terminate_process_group(SIGTERM);
        raise_fatal();
      }

      bool unexpected = false;
      std::string failure;
      {
        std::lock_guard<std::mutex> lock(worker_mutex_);
        for (WorkerSlot &worker : workers_) {
          if (worker.process_id <= 0)
            continue;
          int status = 0;
          const pid_t result = ::waitpid(worker.process_id, &status, WNOHANG);
          if (result == worker.process_id) {
            const std::string detail = worker_exit_status(worker.rank, status);
            std::cerr << detail << std::endl;
            if (!shutting_down_.load() &&
                (!WIFEXITED(status) || WEXITSTATUS(status) != 0)) {
              unexpected = true;
              failure = detail + " unexpectedly";
            } else if (!shutting_down_.load()) {
              unexpected = true;
              failure = detail + " before shutdown";
            }
            worker.process_id = -1;
          }
        }
      }
      if (unexpected) {
        callbacks_.fail(failure);
        terminate_process_group(SIGTERM);
        raise_fatal();
      }
      if (shutting_down_.load() && all_workers_reaped())
        break;
    }
  }

  bool all_workers_reaped() const {
    std::lock_guard<std::mutex> lock(worker_mutex_);
    return std::all_of(
        workers_.begin(), workers_.end(),
        [](const WorkerSlot &worker) { return worker.process_id <= 0; });
  }

  void terminate_process_group(int signal) noexcept {
    const pid_t group = process_group_;
    if (group > 0)
      (void)::kill(-group, signal);
  }

  // SubprocessWatchdog (and a scheduler's own SIGQUIT to its parent): a rank
  // that crashed or failed fatally takes the server down. The requests in
  // flight have failed by now; the embedding process's SIGQUIT handler ends
  // it (the server's kills the scheduler processes and exits non-zero).
  void raise_fatal() noexcept {
    if (!fatal_raised_.exchange(true))
      (void)::kill(::getpid(), SIGQUIT);
  }

  bool reap_workers_bounded(std::chrono::milliseconds timeout) noexcept {
    const auto deadline = std::chrono::steady_clock::now() + timeout;
    while (std::chrono::steady_clock::now() < deadline) {
      {
        std::lock_guard<std::mutex> lock(worker_mutex_);
        for (WorkerSlot &worker : workers_) {
          if (worker.process_id <= 0)
            continue;
          int status = 0;
          const pid_t result = ::waitpid(worker.process_id, &status, WNOHANG);
          if (result == worker.process_id || (result < 0 && errno == ECHILD)) {
            if (result == worker.process_id)
              std::cerr << worker_exit_status(worker.rank, status) << std::endl;
            worker.process_id = -1;
          }
        }
      }
      if (all_workers_reaped())
        return true;
      std::this_thread::sleep_for(10ms);
    }
    return all_workers_reaped();
  }

  Options options_;
  Callbacks callbacks_;
  ParallelTopology topology_;
  SchedulerProcessEndpoints endpoints_;
  std::vector<ipc::IpcEndpoint> shard_cleanup_;
  std::vector<SchedulerProcessEndpoints> shard_endpoints_;
  std::unique_ptr<DataParallelController> controller_;
  ipc::IpcEndpoint load_snapshot_path_;
  std::shared_ptr<IngressActivity> ingress_activity_;
  std::vector<WorkerSlot> workers_;
  // flush_cache callers waiting for rank 0's reply, by request ID.
  std::mutex flush_mutex_;
  std::condition_variable flush_cv_;
  std::unordered_map<std::string, std::optional<ipc::FlushCacheReqOutput>> flush_replies_;
  std::unordered_map<std::string, std::size_t> flush_counts_;
  std::unordered_map<std::string, std::optional<ExternalCorpusReqOutput>> corpus_replies_;
  std::unordered_map<std::string, std::vector<HiCacheStorageReqOutput>> hicache_storage_replies_;
  std::atomic<std::uint64_t> next_flush_id_{0};
  // Every rank's Ready reported it.
  bool supports_input_logprobs_ = false;
  ipc::PoolCapacities pool_capacities_;
  ipc::RankResolvedArgs resolved_args_;
  pid_t process_group_ = -1;
  std::atomic<bool> fatal_raised_{false};

  // Every socket is declared after the context: zmq_ctx_term blocks until
  // all of its sockets are closed, so a failed startup (whose unwinding
  // destroys members in reverse order) must close the sockets first.
  std::unique_ptr<ipc::Context> parent_context_;
  std::unique_ptr<ipc::Socket> ingress_;
  std::vector<ipc::Socket> shard_ingress_;
  std::unique_ptr<ipc::Socket> status_;
  std::thread dispatcher_;
  std::thread supervisor_;

  mutable std::mutex worker_mutex_;
  std::mutex ingress_mutex_;
  MultimodalSharedMemory shared_features_{
      [](void* destination,const void* source,std::size_t size) {
    // A byte copy of the feature into shared memory.
    // Use ATen's CPU copy scheduling rather than serializing large features.
    const auto bytes=static_cast<std::int64_t>(size);
    const bool trace=std::getenv("QVAC_GRID_SCHEDULER_TRACE")!=nullptr;
    const auto started=trace?std::chrono::steady_clock::now():std::chrono::steady_clock::time_point{};
    if(trace)
      std::osyncstream(std::cerr) << "mm_copy threads=" << at::get_num_threads()
          << " bytes=" << size << '\n';
    auto input=at::from_blob(const_cast<void*>(source),{bytes},at::kByte);
    at::from_blob(destination,{bytes},at::kByte).copy_(input);
    if(trace)
      std::osyncstream(std::cerr) << "mm_copy elapsed_ns="
          << std::chrono::duration_cast<std::chrono::nanoseconds>(
              std::chrono::steady_clock::now()-started).count() << '\n';
  }};

  std::mutex dispatcher_start_mutex_;
  std::condition_variable dispatcher_start_cv_;
  bool dispatcher_started_ = false;
  std::string dispatcher_start_error_;
  std::atomic<bool> shutting_down_{false};
  std::atomic<bool> dispatcher_stop_{false};
};

SchedulerProcessGroup::SchedulerProcessGroup(Options options,
                                             Callbacks callbacks)
    : impl_(std::make_unique<Impl>(std::move(options), std::move(callbacks))) {}

SchedulerProcessGroup::~SchedulerProcessGroup() = default;

void SchedulerProcessGroup::send(const scheduler_ipc::Message &message) {
  impl_->send(message);
}

bool SchedulerProcessGroup::shutting_down() const noexcept {
  return impl_->shutting_down();
}

void SchedulerProcessGroup::shutdown() noexcept { impl_->shutdown(); }

std::vector<LoadSnapshot> SchedulerProcessGroup::get_loads() const { return impl_->get_loads(); }
std::shared_ptr<IngressActivity> SchedulerProcessGroup::ingress_activity() const {
  return impl_->ingress_activity();
}

std::size_t SchedulerProcessGroup::size() const noexcept {
  return impl_->size();
}

std::vector<std::int64_t> SchedulerProcessGroup::process_ids() const {
  return impl_->process_ids();
}

bool SchedulerProcessGroup::supports_input_logprobs() const noexcept {
  return impl_->supports_input_logprobs();
}

scheduler_ipc::PoolCapacities
SchedulerProcessGroup::pool_capacities() const noexcept {
  return impl_->pool_capacities();
}

scheduler_ipc::RankResolvedArgs SchedulerProcessGroup::resolved_args() const {
  return impl_->resolved_args();
}

scheduler_ipc::FlushCacheReqOutput SchedulerProcessGroup::flush_cache(double timeout_s) {
  return impl_->flush_cache(timeout_s);
}
ExternalCorpusReqOutput SchedulerProcessGroup::external_corpus(ExternalCorpusReqInput req) {
  return impl_->external_corpus(std::move(req));
}
HiCacheStorageReqOutput SchedulerProcessGroup::hicache_storage(HiCacheStorageReqInput req) {
  return impl_->hicache_storage(std::move(req));
}

void kill_scheduler_processes(std::chrono::milliseconds wait) noexcept {
  try {
    std::vector<pid_t> groups;
    {
      std::lock_guard<std::mutex> lock(live_process_groups_mutex());
      groups = live_process_groups();
    }
    for (const pid_t group : groups) {
      if (group > 0)
        (void)::kill(-group, SIGKILL);
    }
    // Reap them, so their GPU memory is free once this process exits (a
    // killed rank can take seconds to tear its CUDA context down).
    const auto deadline = std::chrono::steady_clock::now() + wait;
    for (const pid_t group : groups) {
      while (group > 0) {
        const pid_t reaped = ::waitpid(-group, nullptr, WNOHANG);
        if (reaped < 0 && errno != EINTR)
          break;  // ECHILD: none of the group's processes is left
        if (reaped == 0) {
          if (std::chrono::steady_clock::now() >= deadline)
            break;
          std::this_thread::sleep_for(10ms);
        }
      }
    }
  } catch (...) {
  }
}

} // namespace qvac_grid
