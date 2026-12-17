#include "qvac_grid/managers/scheduler_components/dp_attn.h"
#include "mlp_sync_rows.h"

#include <sys/wait.h>
#include <unistd.h>
#include <iostream>
#include <thread>

namespace {
namespace ipc = qvac_grid::scheduler_ipc;
using qvac_grid::MLPSyncBatchInfo;
using qvac_grid::MLPSyncBatchRow;
using qvac_grid::ParallelTopology;
using namespace std::chrono_literals;

void require(bool ok, const char* message) {
  if (!ok) throw std::runtime_error(message);
}
template<class F> void rejects(F operation, std::string_view error) {
  try { operation(); }
  catch (const std::exception& e) {
    require(std::string_view(e.what()).find(error) != std::string_view::npos,
            "unexpected rejection reason");
    return;
  }
  throw std::runtime_error("invalid MLP synchronization accepted");
}

void run_rank(int rank, int world, const std::string& gather_endpoint,
              const std::vector<std::string>& reply_endpoints, bool dump) {
  ipc::Context context;
  ipc::Socket gather(context, rank == 0 ? ipc::SocketType::Pull : ipc::SocketType::Push);
  std::vector<ipc::Socket> sockets;
  if (rank == 0) {
    gather.bind(gather_endpoint);
    for (const auto& endpoint : reply_endpoints) {
      sockets.emplace_back(context, ipc::SocketType::Push);
      sockets.back().bind(endpoint);
    }
  } else {
    gather.connect(gather_endpoint);
    sockets.emplace_back(context, ipc::SocketType::Pull);
    sockets.back().connect(reply_endpoints.at(rank - 1));
  }
  std::vector<ipc::Socket*> replies;
  for (auto& socket : sockets) replies.push_back(&socket);
  auto exchange = qvac_grid::make_mlp_sync_cpu_exchange(rank, world, &gather, replies, 5s);
  for (int dp = 1; dp <= world; ++dp) {
    if (world % dp) continue;
    const ParallelTopology topology(world, dp);
    for (int round = 0; round < 16; ++round) {
      if (rank == round % world) std::this_thread::sleep_for(1ms);
      const auto info = MLPSyncBatchInfo::synchronize(topology, mlp_sync_test::row(rank, round), exchange);
      mlp_sync_test::check(info, topology, rank, round);
      if (rank == 0 && dump)
        std::cout << world << ' ' << dp << ' ' << round << ' ' << mlp_sync_test::fields(info) << '\n';
    }
  }
  // ZeroMQ shutdown is deliberately non-lingering. Retain the root's sockets
  // until all followers have consumed its final broadcast.
  if (rank == 0) {
    for (int i = 1; i < world; ++i)
      require(gather.poll(5s) && gather.receive_bytes().has_value(), "final receipt missing");
  } else {
    const std::vector<std::byte> receipt{std::byte{1}};
    require(gather.send_bytes(receipt), "final receipt failed");
    std::this_thread::sleep_for(20ms);
  }
}

void process_case(int world, bool dump) {
  auto gather = ipc::IpcEndpoint::unique("qvac-grid-mlp-sync");
  std::vector<ipc::IpcEndpoint> endpoints;
  std::vector<std::string> reply_endpoints;
  for (int r = 1; r < world; ++r) {
    endpoints.push_back(ipc::IpcEndpoint::unique("qvac-grid-mlp-sync-reply"));
    reply_endpoints.push_back(endpoints.back().endpoint());
  }
  std::vector<pid_t> children;
  for (int rank = 0; rank < world; ++rank) {
    const auto child = ::fork();
    require(child >= 0, "fork failed");
    if (child == 0) {
      try {
        run_rank(rank, world, gather.endpoint(), reply_endpoints, dump);
        std::cout.flush();
        std::_Exit(0);
      } catch (const std::exception& e) {
        std::cerr << "MLP-sync rank " << rank << ": " << e.what() << '\n';
        std::_Exit(1);
      }
    }
    children.push_back(child);
  }
  bool passed = true;
  for (const auto child : children) {
    int status = 0;
    passed &= ::waitpid(child, &status, 0) == child && WIFEXITED(status) && WEXITSTATUS(status) == 0;
  }
  require(passed, "MLP-sync child failed");
}

// Corrupt transport frames are injected independently of production encoding.
std::vector<std::byte> frame(std::uint64_t rank, std::uint64_t round = 1) {
  std::vector<std::byte> bytes;
  const auto word = [&](std::uint64_t value) {
    for (int b = 0; b < 8; ++b) bytes.push_back(std::byte((value >> (8 * b)) & 255));
  };
  for (auto v : {std::uint64_t{0x31594e53504c4d}, round, rank, std::uint64_t{1}}) word(v);
  for (int i = 0; i < 13; ++i) word(0);
  return bytes;
}
void bad_frame_case(std::vector<std::vector<std::byte>> frames, std::string_view error) {
  // All sockets stay on this thread. The peer queues corrupt frames before
  // the root enters its exchange; no test-only production hooks are needed.
  const auto gather_path = ipc::IpcEndpoint::unique("qvac-grid-mlp-sync-bad");
  const auto reply1 = ipc::IpcEndpoint::unique("qvac-grid-mlp-sync-bad-r1");
  const auto reply2 = ipc::IpcEndpoint::unique("qvac-grid-mlp-sync-bad-r2");
  ipc::Context context;
  ipc::Socket gather(context, ipc::SocketType::Pull), peer(context, ipc::SocketType::Push);
  ipc::Socket first(context, ipc::SocketType::Push), second(context, ipc::SocketType::Push);
  gather.bind(gather_path.endpoint()); peer.connect(gather_path.endpoint());
  first.bind(reply1.endpoint()); second.bind(reply2.endpoint());
  for (const auto& bytes : frames) require(peer.send_bytes(bytes), "fault injection send failed");
  auto exchange = qvac_grid::make_mlp_sync_cpu_exchange(0, 3, &gather, {&first, &second}, 150ms);
  const auto begin = std::chrono::steady_clock::now();
  rejects([&] { (void)exchange(MLPSyncBatchRow{}.to_wire()); }, error);
  require(std::chrono::steady_clock::now() - begin < 2s, "missing peer did not time out");
}
void bad_root_case(int world, std::string_view error) {
  const auto gather_path = ipc::IpcEndpoint::unique("qvac-grid-mlp-sync-root");
  const auto reply_path = ipc::IpcEndpoint::unique("qvac-grid-mlp-sync-root-reply");
  ipc::Context context;
  ipc::Socket root_gather(context, ipc::SocketType::Pull), gather(context, ipc::SocketType::Push);
  ipc::Socket root_reply(context, ipc::SocketType::Push), reply(context, ipc::SocketType::Pull);
  root_gather.bind(gather_path.endpoint()); gather.connect(gather_path.endpoint());
  root_reply.bind(reply_path.endpoint()); reply.connect(reply_path.endpoint());
  auto invalid = frame(1);  // A reply must come from rank 0.
  if (world > 2) {
    invalid[24] = std::byte(world);
    invalid.resize((4 + world * 13) * 8);
  }
  require(root_reply.send_bytes(invalid), "root fault injection failed");
  auto exchange = qvac_grid::make_mlp_sync_cpu_exchange(1, world, &gather, {&reply}, 1s);
  rejects([&] { (void)exchange(MLPSyncBatchRow{}.to_wire()); }, error);
}
void validation() {
  auto local = mlp_sync_test::row(3, 7);
  const auto unexpected = [](const MLPSyncBatchRow::Wire&) -> std::vector<MLPSyncBatchRow::Wire> {
    throw std::runtime_error("DP1 contacted its peers");
  };
  const auto info = MLPSyncBatchInfo::synchronize(ParallelTopology(8), local, unexpected);
  require(info.tp0_info == std::vector{local.to_wire()}, "DP1 did not keep its own row");
  auto identity = qvac_grid::make_mlp_sync_cpu_exchange(0, 1, nullptr, {}, 0ms);
  require(identity(local.to_wire()) == std::vector{local.to_wire()}, "TP1 exchange changed row");
  rejects([&] { (void)MLPSyncBatchInfo::synchronize(ParallelTopology(2, 2), local, {}); }, "requires");
  rejects([&] { (void)MLPSyncBatchInfo::synchronize(ParallelTopology(2, 2), local, identity); }, "one row");
  rejects([&] { (void)qvac_grid::make_mlp_sync_cpu_exchange(1, 1, nullptr, {}, 1s); }, "rank");
  rejects([&] { (void)qvac_grid::make_mlp_sync_cpu_exchange(0, 2, nullptr, {}, 1s); }, "sockets");
  rejects([&] { (void)qvac_grid::make_mlp_sync_device_exchange(nullptr); }, "TP group");
  bad_frame_case({frame(1, 2)}, "round/length");
  bad_frame_case({frame(3)}, "invalid rank");
  bad_frame_case({frame(0)}, "invalid rank");
  bad_frame_case({frame(1), frame(1)}, "duplicate");
  auto truncated = frame(1); truncated.pop_back();
  bad_frame_case({truncated}, "round/length");
  auto bad_magic = frame(1); bad_magic[0] = std::byte{0};
  bad_frame_case({bad_magic}, "frame/round");
  bad_frame_case({}, "timed out");
  bad_frame_case({frame(1)}, "timed out");
  bad_frame_case({frame(1), frame(2)}, "send timed out");
  bad_root_case(2, "peer rank mismatch");
  bad_root_case(3, "broadcast root mismatch");
}
}  // namespace

int main(int argc, char** argv) {
  try {
    const bool dump = argc == 2 && std::string_view(argv[1]) == "--dump";
    // Fork before this parent creates any ZeroMQ or CUDA state.
    for (const int world : {2, 3, 4, 8}) process_case(world, dump);
    if (!dump) {
      validation();
      std::cout << "PASS: MLP-sync CPU TP2/3/4/8, all DP divisors, idle/unequal/control, malformed/missing peers\n";
    }
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
