#include "qvac_grid/managers/scheduler_components/dp_attn.h"
#include "qvac_grid/distributed/nccl_group.h"

#include <algorithm>
#include <bit>
#include <cstring>
#include <limits>
#include <thread>

namespace qvac_grid {
namespace {
using Wire = MLPSyncBatchRow::Wire;
using Frame = std::vector<std::byte>;
using Clock = std::chrono::steady_clock;
constexpr std::uint64_t magic = 0x31594e53504c4d;  // MLPSNY1, versioned local IPC.
constexpr std::size_t header_words = 4;  // magic, round, source rank, row count.

void put(Frame& frame, std::uint64_t value) {
  for (int byte = 0; byte < 8; ++byte)
    frame.push_back(std::byte((value >> (byte * 8)) & 255));
}
std::uint64_t get(const Frame& frame, std::size_t word) {
  std::uint64_t value = 0;
  for (int byte = 0; byte < 8; ++byte)
    value |= std::uint64_t(std::to_integer<unsigned char>(frame.at(word * 8 + byte)))
             << (byte * 8);
  return value;
}
Frame encode(std::uint64_t round, int rank, std::span<const Wire> rows) {
  Frame frame;
  frame.reserve((header_words + rows.size() * Wire{}.size()) * 8);
  put(frame, magic); put(frame, round); put(frame, rank); put(frame, rows.size());
  for (const auto& row : rows)
    for (auto value : row) put(frame, std::bit_cast<std::uint64_t>(value));
  return frame;
}
void send(scheduler_ipc::Socket& socket, const Frame& frame, Clock::time_point deadline) {
  while (!socket.send_bytes(frame, true)) {
    if (Clock::now() >= deadline)
      throw std::runtime_error("MLP-sync CPU send timed out");
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
}
Frame receive(scheduler_ipc::Socket& socket, std::uint64_t round,
              std::size_t rows, Clock::time_point deadline) {
  const auto remaining = deadline - Clock::now();
  if (remaining <= Clock::duration::zero() ||
      !socket.poll(std::chrono::ceil<std::chrono::milliseconds>(remaining)))
    throw std::runtime_error("MLP-sync CPU receive timed out");
  auto frame = socket.receive_bytes();
  if (!frame || frame->size() != (header_words + rows * Wire{}.size()) * 8 ||
      get(*frame, 0) != magic || get(*frame, 1) != round || get(*frame, 3) != rows)
    throw std::runtime_error("MLP-sync CPU frame/round/length mismatch");
  return std::move(*frame);
}
void decode_rows(const Frame& frame, std::span<Wire> rows) {
  std::size_t word = header_words;
  for (auto& row : rows)
    for (auto& value : row) value = std::bit_cast<std::int64_t>(get(frame, word++));
}
}  // namespace

MLPSyncBatchInfo::Exchange make_mlp_sync_cpu_exchange(
    int rank, int world_size, scheduler_ipc::Socket* gather,
    std::vector<scheduler_ipc::Socket*> replies, std::chrono::milliseconds timeout) {
  if (world_size <= 0 || rank < 0 || rank >= world_size)
    throw std::invalid_argument("MLP-sync CPU rank must belong to the TP group");
  if (world_size == 1)
    return [](const Wire& row) { return std::vector<Wire>{row}; };
  if (timeout <= std::chrono::milliseconds::zero() || !gather ||
      replies.size() != static_cast<std::size_t>(rank == 0 ? world_size - 1 : 1) ||
      std::any_of(replies.begin(), replies.end(), [](auto* socket) { return !socket; }))
    throw std::invalid_argument("MLP-sync CPU requires TP group sockets and a positive timeout");
  return [rank, world_size, gather, replies = std::move(replies), timeout,
          round = std::uint64_t{0}](const Wire& local) mutable {
    if (round == std::numeric_limits<std::uint64_t>::max())
      throw std::overflow_error("MLP-sync CPU round exhausted");
    ++round;
    const auto deadline = Clock::now() + timeout;
    std::vector<Wire> rows(world_size);
    rows[rank] = local;
    const std::array<Wire, 1> local_rows{local};
    if (world_size == 2) {
      // At two CPU ranks this is an all_gather: both send before receiving.
      auto& send_socket = rank == 0 ? *replies.front() : *gather;
      auto& recv_socket = rank == 0 ? *gather : *replies.front();
      send(send_socket, encode(round, rank, local_rows), deadline);
      const auto frame = receive(recv_socket, round, 1, deadline);
      if (get(frame, 2) != static_cast<std::uint64_t>(1 - rank))
        throw std::runtime_error("MLP-sync CPU peer rank mismatch");
      decode_rows(frame, std::span<Wire>(&rows[1 - rank], 1));
    } else if (rank == 0) {
      std::vector<bool> seen(world_size, false);
      seen[0] = true;
      for (int count = 1; count < world_size; ++count) {
        const auto frame = receive(*gather, round, 1, deadline);
        const auto peer = get(frame, 2);
        if (peer >= rows.size() || seen[peer])
          throw std::runtime_error("MLP-sync CPU duplicate/invalid rank");
        seen[peer] = true;
        decode_rows(frame, std::span<Wire>(&rows[peer], 1));
      }
      const auto frame = encode(round, 0, rows);
      for (auto* reply : replies) send(*reply, frame, deadline);
    } else {
      send(*gather, encode(round, rank, local_rows), deadline);
      const auto frame = receive(*replies.front(), round, rows.size(), deadline);
      if (get(frame, 2) != 0)
        throw std::runtime_error("MLP-sync CPU broadcast root mismatch");
      decode_rows(frame, rows);
    }
    return rows;
  };
}

MLPSyncBatchInfo::Exchange make_mlp_sync_device_exchange(std::shared_ptr<NcclGroup> tp_group) {
  if (!tp_group || tp_group->world_size() <= 0 || tp_group->devices().size() != 1)
    throw std::invalid_argument("MLP-sync device exchange requires a per-process TP group");
  return [group = std::move(tp_group)](const Wire& local) {
    // Own the CPU source through the synchronous upload. No alias to the
    // caller's row survives this function. The wire dtype is int64.
    auto host = at::empty({static_cast<std::int64_t>(local.size())}, at::kLong);
    std::memcpy(host.data_ptr<std::int64_t>(), local.data(), sizeof(Wire));
    const auto device = at::Device(at::kCUDA, group->devices().front());
    const auto gathered = group->all_gather(host.to(device)).cpu().contiguous();
    std::vector<Wire> rows(group->world_size());
    std::memcpy(rows.data(), gathered.data_ptr<std::int64_t>(), rows.size() * sizeof(Wire));
    return rows;
  };
}
bool local_prefill_cuda_graph_vote(
    const ScheduleBatch* batch, std::int64_t num_tokens, const PrefillCudaGraphVote& vote) {
  if (!batch || is_idle(batch->forward_mode)) return true;
  if (!vote.can_replay_locally) return false;
  PrefillReplayQuery query{.batch_size = static_cast<std::int64_t>(batch->batch_size()),
                           .num_tokens = num_tokens};
  const auto mode = batch->forward_mode;
  if (mode == ForwardMode::EXTEND || mode == ForwardMode::MIXED) {
    // Native multimodal merges become ForwardBatch input embeddings.
    query.input_embeds = batch->input_embeds ||
        std::any_of(batch->reqs.begin(), batch->reqs.end(),
                    [](const auto& req) { return req && req->mm_inputs; });
    query.replace_embeds = static_cast<bool>(batch->replace_embeds);
    query.is_mixed = mode == ForwardMode::MIXED;
    query.packed_prefill = batch->num_prefill_reqs == batch->batch_size();
  } else if (is_decode(mode) && vote.breakable && !vote.speculative &&
             !batch->return_logprob && !batch->has_grammar && !vote.uses_ssm_state) {
    // Conversion replays breakable graphs over the one-token-extend view.
    query.num_tokens = query.batch_size;
  } else {
    return false;
  }
  return vote.can_replay_locally(query);
}

SchedulerDPAttnAdapter::SchedulerDPAttnAdapter(
    ParallelTopology topology, MLPSyncBatchInfo::Exchange exchange,
    bool require_mlp_tp_gather, bool disable_cuda_graph, PrefillCudaGraphVote prefill_vote)
    : topology_(std::move(topology)), exchange_(std::move(exchange)),
      require_mlp_tp_gather_(require_mlp_tp_gather), disable_cuda_graph_(disable_cuda_graph),
      prefill_vote_(std::move(prefill_vote)) {
  if (topology_.attn_dp_size() > 1 && !exchange_)
    throw std::invalid_argument("attention DP requires an MLP-sync exchange");
}

MLPSyncBatchRow SchedulerDPAttnAdapter::local_row(
    const ScheduleBatch* batch, bool shutting_down, bool disable_cuda_graph,
    const PrefillCudaGraphVote& prefill_vote) {
  MLPSyncBatchRow row;
  // Decode CUDA-graph vote: MIN-reduced before runner admission.
  row.can_run_decode_cuda_graph = !disable_cuda_graph &&
      (!batch || is_decode(batch->forward_mode) || is_idle(batch->forward_mode) ||
       is_prebuilt(batch->forward_mode));
  row.local_can_run_tbo = false;
  row.is_shutting_down = shutting_down;
  row.local_forward_mode = batch ? batch->forward_mode : ForwardMode::IDLE;
  row.can_run_prefill_cuda_graph = true;  // idle shards vote permissively
  if (!batch || is_idle(batch->forward_mode)) return row;
  if (batch->forward_mode != ForwardMode::DECODE &&
      batch->forward_mode != ForwardMode::EXTEND &&
      batch->forward_mode != ForwardMode::MIXED)
    throw std::invalid_argument("DP normal scheduler requires ordinary prepared batches");
  row.is_extend_in_batch = is_extend(batch->forward_mode);
  row.is_health_check = !batch->reqs.empty() &&
      std::all_of(batch->reqs.begin(), batch->reqs.end(), [](const auto& req) {
        return req && req->rid.starts_with("HEALTH_CHECK");
      });
  if (is_decode(batch->forward_mode)) {
    row.num_tokens = row.num_tokens_for_logprob = batch->batch_size();
    for (auto length : batch->seq_lens) row.attention_pairs += length;
  } else {
    if (batch->prefix_lens.size() != batch->batch_size() ||
        batch->extend_lens.size() != batch->batch_size() ||
        (batch->extend_logprob_start_lens &&
         batch->extend_logprob_start_lens->size() != batch->batch_size()))
      throw std::invalid_argument("DP scheduler received incomplete extend metadata");
    for (std::size_t i = 0; i < batch->batch_size(); ++i) {
      const auto length = batch->extend_lens[i];
      row.num_tokens += length;
      const auto start = batch->extend_logprob_start_lens
          ? (*batch->extend_logprob_start_lens)[i] : length;
      row.num_tokens_for_logprob += std::max<std::int64_t>(length - start, 1);
      row.attention_pairs += length * batch->prefix_lens[i] + length * (length + 1) / 2;
    }
  }
  row.can_run_prefill_cuda_graph =
      local_prefill_cuda_graph_vote(batch, row.num_tokens, prefill_vote);
  return row;
}

MLPSyncBatchInfo SchedulerDPAttnAdapter::prepare_mlp_sync_batch(
    std::optional<ScheduleBatch>& batch, bool shutting_down) {
  const auto local = local_row(batch ? &*batch : nullptr, shutting_down, disable_cuda_graph_,
                               prefill_vote_);
  auto info = MLPSyncBatchInfo::synchronize(topology_, local, exchange_);
  apply(info, local, batch);
  return info;
}

MLPSyncBatchRow SchedulerDPAttnAdapter::row(const ScheduleBatch* batch,
    bool shutting_down, bool can_run_draft_cuda_graph) const {
  auto local = local_row(batch, shutting_down, disable_cuda_graph_, prefill_vote_);
  // Draft CUDA-graph vote: idle shards vote permissively.
  local.can_run_draft_cuda_graph = !batch || is_idle(batch->forward_mode) || can_run_draft_cuda_graph;
  return local;
}

MLPSyncBatchInfo SchedulerDPAttnAdapter::synchronize(const MLPSyncBatchRow& local) {
  return MLPSyncBatchInfo::synchronize(topology_, local, exchange_);
}

void SchedulerDPAttnAdapter::apply(const MLPSyncBatchInfo& info, const MLPSyncBatchRow& local,
                                   std::optional<ScheduleBatch>& batch) const {
  // A peer's shutdown ends this iteration for every shard, before forward.
  if (info.any_shutting_down) return;
  if (!batch && info.need_idle_batch()) batch.emplace();
  if (batch) {
    batch->global_num_tokens = require_mlp_tp_gather_
        ? info.global_num_tokens : std::vector<std::int64_t>{local.num_tokens};
    batch->global_num_tokens_for_logprob = require_mlp_tp_gather_
        ? info.global_num_tokens_for_logprob
        : std::vector<std::int64_t>{local.num_tokens_for_logprob};
    batch->is_extend_in_batch = info.is_extend_in_batch;
    batch->can_run_decode_cuda_graph = info.can_run_decode_cuda_graph;
    batch->can_run_dp_prefill_cuda_graph = info.can_run_prefill_cuda_graph;
    batch->dp_prefill_cuda_graph_max_prefix_len = info.prefill_cuda_graph_max_prefix_len;
    // Without two-batch overlap there is no global forward mode.
    batch->global_forward_mode.reset();
  }
}

void SchedulerDPAttnAdapter::maybe_convert_decode_to_extend(
    std::optional<ScheduleBatch>& batch, bool spec_prefill_coordination) {
  // Runs after the global vote and before ForwardBatch creation. Eager decode
  // and idle-peer steps retain their original modes.
  if (spec_prefill_coordination || !batch || !is_decode(batch->forward_mode) ||
      !batch->is_extend_in_batch || !batch->can_run_dp_prefill_cuda_graph)
    return;
  if (batch->global_num_tokens && batch->global_num_tokens->size() > 1 &&
      std::find(batch->global_num_tokens->begin(), batch->global_num_tokens->end(), 0) !=
          batch->global_num_tokens->end())
    return;
  batch->convert_decode_to_extend();
}

}  // namespace qvac_grid
