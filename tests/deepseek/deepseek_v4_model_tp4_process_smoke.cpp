#include "qvac_grid/kernels/package_kernels.h"
#include "qvac_grid/kernels/aot_kernel_package.h"
#include "qvac_grid/distributed/custom_all_reduce_dispatch.h"
#include "qvac_grid/kernels/deep_gemm_aot.h"
#include "qvac_grid/models/deepseek_v4/deepseek_aot_ops.h"
#include "qvac_grid/models/deepseek_v4/deepseek_v4_model.h"
#include "qvac_grid/models/deepseek_v4/deepseek_v4_dspark.h"
#include "qvac_grid/models/deepseek_v4/deepseek_v4_attention.h"
#include "qvac_grid/models/deepseek_v4/deepseek_v4_cuda_graph.h"
#include "qvac_grid/models/deepseek_v4/deepseek_v4_model_config.h"
#include "qvac_grid/models/deepseek_v4/deepseek_v4_request_cache.h"
#include "deepseek_test_kv_allocator.h"
#include "qvac_grid/models/deepseek_v4/deepseek_v4_weights.h"
#include "qvac_grid/kernels/flash_mla_aot.h"
#include "qvac_grid/distributed/flashinfer_allreduce.h"
#include "qvac_grid/model_loader/kernel_manifest.h"
#include "qvac_grid/distributed/nccl_group.h"
#include "qvac_grid/scheduler/scheduler_ipc.h"

#include <ATen/ATen.h>
#include <ATen/Parallel.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime_api.h>
#if __has_include(<cuda_profiler_api.h>)
#include <cuda_profiler_api.h>
#else
extern "C" cudaError_t cudaProfilerStart(void);
extern "C" cudaError_t cudaProfilerStop(void);
#endif
#include <nccl.h>

#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <csignal>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <filesystem>
#include <memory>
#include <optional>
#include <set>
#include <spawn.h>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <unistd.h>
#include <vector>
#include <sys/wait.h>

extern char** environ;

namespace {
constexpr int kRanks = 4;
namespace ipc = qvac_grid::scheduler_ipc;
using namespace std::chrono_literals;

void check_cuda(cudaError_t status, const char* operation) {
  if (status != cudaSuccess)
    throw std::runtime_error(std::string(operation) + ": " +
                             cudaGetErrorString(status));
}

void check_nccl(ncclResult_t status, const char* operation) {
  if (status != ncclSuccess)
    throw std::runtime_error(std::string(operation) + ": " +
                             ncclGetErrorString(status));
}

std::string encode_unique_id(const ncclUniqueId& id) {
  static constexpr char digits[] = "0123456789abcdef";
  const auto* bytes = reinterpret_cast<const unsigned char*>(&id);
  std::string result(sizeof(id) * 2, '0');
  for (std::size_t index = 0; index < sizeof(id); ++index) {
    result[index * 2] = digits[bytes[index] >> 4];
    result[index * 2 + 1] = digits[bytes[index] & 15];
  }
  return result;
}

void write_all(int fd, std::string_view value) {
  while (!value.empty()) {
    const ssize_t written = ::write(fd, value.data(), value.size());
    if (written < 0) {
      if (errno == EINTR) continue;
      throw std::system_error(errno, std::generic_category(), "write");
    }
    value.remove_prefix(static_cast<std::size_t>(written));
  }
}

std::string read_exact(int fd, std::size_t bytes) {
  std::string result(bytes, '\0');
  std::size_t offset = 0;
  while (offset != bytes) {
    const ssize_t count = ::read(fd, result.data() + offset, bytes - offset);
    if (count < 0) {
      if (errno == EINTR) continue;
      throw std::system_error(errno, std::generic_category(), "read");
    }
    if (count == 0) throw std::runtime_error("rank zero closed bootstrap pipe");
    offset += static_cast<std::size_t>(count);
  }
  return result;
}

std::string required_environment(const char* name) {
  const char* value = std::getenv(name);
  if (value == nullptr || *value == '\0')
    throw std::runtime_error(std::string("missing ") + name);
  return value;
}

bool send_bounded(ipc::Socket& socket, const ipc::Message& message) {
  const auto deadline = std::chrono::steady_clock::now() + 30s;
  do {
    if (socket.try_send(message)) return true;
    std::this_thread::sleep_for(1ms);
  } while (std::chrono::steady_clock::now() < deadline);
  return false;
}

ipc::Message receive_bounded(ipc::Socket& socket,
                             std::string_view operation) {
  if (!socket.poll(30s))
    throw std::runtime_error(std::string(operation) + " timed out");
  return socket.receive();
}

ipc::AllreduceIpcHandles to_wire(
    const qvac_grid::FlashinferAllreduceIpcHandles& value) {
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
    const ipc::AllreduceIpcHandles& value) {
  qvac_grid::FlashinferAllreduceIpcHandles result;
  result.rank = value.rank;
  result.world_size = value.world_size;
  result.max_tokens = value.max_tokens;
  result.hidden_size = value.hidden_size;
  if (value.allocation_sizes.size() != result.allocation_sizes.size() ||
      (value.available && value.handles.size() != result.handles.size())) {
    throw std::runtime_error("invalid all-reduce IPC handle payload");
  }
  std::copy(value.allocation_sizes.begin(), value.allocation_sizes.end(),
            result.allocation_sizes.begin());
  if (value.available)
    std::copy(value.handles.begin(), value.handles.end(),
              result.handles.begin());
  result.available = value.available;
  result.error = value.error;
  return result;
}

struct AllreduceRendezvousState {
  ipc::Context context;
  std::vector<ipc::Socket> controls;
  std::unique_ptr<ipc::Socket> acknowledgement;
};

std::pair<std::shared_ptr<qvac_grid::FlashinferAllreduceRendezvous>,
          std::unique_ptr<AllreduceRendezvousState>>
make_allreduce_rendezvous(int rank) {
  auto state = std::make_unique<AllreduceRendezvousState>();
  const std::string prefix = required_environment("QVAC_GRID_DEEPSEEK_AR_PREFIX");
  const std::string acknowledgement_endpoint =
      "ipc://" + prefix + "-ack";
  state->acknowledgement = std::make_unique<ipc::Socket>(
      state->context,
      rank == 0 ? ipc::SocketType::Pull : ipc::SocketType::Push);
  if (rank == 0) {
    state->acknowledgement->bind(acknowledgement_endpoint);
    state->controls.reserve(kRanks - 1);
    for (int follower = 1; follower < kRanks; ++follower) {
      state->controls.emplace_back(state->context, ipc::SocketType::Push);
      state->controls.back().bind(
          "ipc://" + prefix + "-control-" + std::to_string(follower));
    }
  } else {
    state->acknowledgement->connect(acknowledgement_endpoint);
    state->controls.emplace_back(state->context, ipc::SocketType::Pull);
    state->controls.front().connect(
        "ipc://" + prefix + "-control-" + std::to_string(rank));
  }
  auto rendezvous = std::make_shared<qvac_grid::FlashinferAllreduceRendezvous>();
  AllreduceRendezvousState* raw = state.get();
  rendezvous->exchange_handles =
      [rank, raw](const qvac_grid::FlashinferAllreduceIpcHandles& local) {
        std::vector<qvac_grid::FlashinferAllreduceIpcHandles> ranks(kRanks);
        if (rank == 0) {
          ranks.front() = local;
          std::vector<bool> seen(kRanks, false);
          seen.front() = true;
          for (int follower = 1; follower < kRanks; ++follower) {
            ipc::Message message = receive_bounded(
                *raw->acknowledgement, "all-reduce handle gather");
            if (!std::holds_alternative<ipc::AllreduceIpcHandles>(message))
              throw std::runtime_error("expected all-reduce IPC handles");
            auto decoded =
                from_wire(std::get<ipc::AllreduceIpcHandles>(message));
            if (decoded.rank <= 0 || decoded.rank >= kRanks ||
                seen[static_cast<std::size_t>(decoded.rank)])
              throw std::runtime_error("duplicate all-reduce IPC rank");
            seen[static_cast<std::size_t>(decoded.rank)] = true;
            ranks[static_cast<std::size_t>(decoded.rank)] = std::move(decoded);
          }
          for (ipc::Socket& control : raw->controls)
            for (const auto& handles : ranks)
              if (!send_bounded(control, to_wire(handles)))
                throw std::runtime_error(
                    "all-reduce handle broadcast timed out");
        } else {
          if (!send_bounded(*raw->acknowledgement, to_wire(local)))
            throw std::runtime_error("all-reduce handle send timed out");
          for (int peer = 0; peer < kRanks; ++peer) {
            ipc::Message message = receive_bounded(
                raw->controls.front(), "all-reduce handle broadcast");
            if (!std::holds_alternative<ipc::AllreduceIpcHandles>(message))
              throw std::runtime_error("expected all-reduce IPC handles");
            auto decoded =
                from_wire(std::get<ipc::AllreduceIpcHandles>(message));
            if (decoded.rank != peer)
              throw std::runtime_error("all-reduce handle rank mismatch");
            ranks[static_cast<std::size_t>(peer)] = std::move(decoded);
          }
        }
        return ranks;
      };
  rendezvous->commit_mapping =
      [rank, raw](bool success, std::string_view error) {
        ipc::AllreduceIpcStatus local{
            rank, kRanks, ipc::AllreduceIpcPhase::Mapped, success,
            success ? std::string() : std::string(error)};
        if (rank == 0) {
          bool committed = success;
          std::string combined_error = local.error;
          std::vector<bool> seen(kRanks, false);
          seen.front() = true;
          for (int follower = 1; follower < kRanks; ++follower) {
            ipc::Message message = receive_bounded(
                *raw->acknowledgement, "all-reduce mapped barrier");
            if (!std::holds_alternative<ipc::AllreduceIpcStatus>(message))
              throw std::runtime_error("expected mapped IPC status");
            const auto& peer = std::get<ipc::AllreduceIpcStatus>(message);
            const bool valid = peer.rank > 0 && peer.rank < kRanks &&
                !seen[static_cast<std::size_t>(peer.rank)] &&
                peer.phase == ipc::AllreduceIpcPhase::Mapped;
            if (valid) seen[static_cast<std::size_t>(peer.rank)] = true;
            committed = committed && valid && peer.success;
            if (combined_error.empty() && !peer.error.empty())
              combined_error = peer.error;
          }
          ipc::AllreduceIpcStatus result{
              0, kRanks, ipc::AllreduceIpcPhase::Mapped, committed,
              committed ? std::string() : combined_error};
          for (ipc::Socket& control : raw->controls)
            if (!send_bounded(control, result))
              throw std::runtime_error("mapped status broadcast timed out");
          if (!committed)
            throw std::runtime_error(
                combined_error.empty() ? "all-reduce mapping failed"
                                       : combined_error);
        } else {
          if (!send_bounded(*raw->acknowledgement, local))
            throw std::runtime_error("mapped status send timed out");
          ipc::Message message = receive_bounded(
              raw->controls.front(), "all-reduce mapped commit");
          if (!std::holds_alternative<ipc::AllreduceIpcStatus>(message) ||
              !std::get<ipc::AllreduceIpcStatus>(message).success)
            throw std::runtime_error("all-reduce mapping was not committed");
        }
      };
  rendezvous->barrier =
      [rank, raw](qvac_grid::FlashinferAllreduceIpcPhase phase) {
        const auto wire_phase =
            phase == qvac_grid::FlashinferAllreduceIpcPhase::Quiesced
                ? ipc::AllreduceIpcPhase::Quiesced
                : ipc::AllreduceIpcPhase::Closed;
        ipc::AllreduceIpcStatus local{
            rank, kRanks, wire_phase, true, std::string()};
        if (rank == 0) {
          std::vector<bool> seen(kRanks, false);
          seen.front() = true;
          for (int follower = 1; follower < kRanks; ++follower) {
            ipc::Message message = receive_bounded(
                *raw->acknowledgement, "all-reduce shutdown barrier");
            if (!std::holds_alternative<ipc::AllreduceIpcStatus>(message))
              throw std::runtime_error("expected shutdown IPC status");
            const auto& peer = std::get<ipc::AllreduceIpcStatus>(message);
            if (peer.rank <= 0 || peer.rank >= kRanks ||
                seen[static_cast<std::size_t>(peer.rank)] ||
                peer.phase != wire_phase)
              throw std::runtime_error("all-reduce shutdown barrier mismatch");
            seen[static_cast<std::size_t>(peer.rank)] = true;
          }
          for (ipc::Socket& control : raw->controls)
            if (!send_bounded(control, local))
              throw std::runtime_error("shutdown barrier broadcast timed out");
        } else {
          if (!send_bounded(*raw->acknowledgement, local))
            throw std::runtime_error("shutdown barrier send timed out");
          ipc::Message message = receive_bounded(
              raw->controls.front(), "all-reduce shutdown release");
          if (!std::holds_alternative<ipc::AllreduceIpcStatus>(message) ||
              std::get<ipc::AllreduceIpcStatus>(message).phase != wire_phase)
            throw std::runtime_error("all-reduce shutdown release mismatch");
        }
      };
  return {std::move(rendezvous), std::move(state)};
}

std::uint64_t tensor_hash(const at::Tensor& value) {
  at::Tensor bytes = value.cpu().contiguous().view(at::kByte).flatten();
  const auto* data = bytes.const_data_ptr<std::uint8_t>();
  std::uint64_t result = 14695981039346656037ULL;
  for (std::int64_t index = 0; index < bytes.numel(); ++index) {
    result ^= data[index];
    result *= 1099511628211ULL;
  }
  return result;
}

void extend_hash(std::uint64_t& result, const at::Tensor& value) {
  at::Tensor bytes = value.cpu().contiguous().view(at::kByte).flatten();
  const auto* data = bytes.const_data_ptr<std::uint8_t>();
  for (std::int64_t index = 0; index < bytes.numel(); ++index) {
    result ^= data[index];
    result *= 1099511628211ULL;
  }
}

void extend_hash(std::uint64_t& result, std::int64_t value) {
  const auto* data = reinterpret_cast<const std::uint8_t*>(&value);
  for (std::size_t index = 0; index < sizeof(value); ++index) {
    result ^= data[index];
    result *= 1099511628211ULL;
  }
}

int required_integer(const char* name) {
  const char* value = std::getenv(name);
  if (!value) throw std::runtime_error(std::string("missing ") + name);
  return std::stoi(value);
}

int run_rank(const char* model_path, const char* manifest_path,
             const char* artifact_path, std::int64_t layers,
             std::int64_t tokens, std::int64_t warmups,
             std::int64_t measurements, std::int64_t generated_tokens) {
  const int rank = required_integer("QVAC_GRID_TP_RANK");
  at::set_num_threads(1);
  at::set_num_interop_threads(1);
  if (rank == 0) {
    ncclUniqueId id{};
    check_nccl(ncclGetUniqueId(&id), "ncclGetUniqueId");
    const std::string encoded = encode_unique_id(id);
    const int fd = required_integer("QVAC_GRID_DEEPSEEK_BOOTSTRAP_FD");
    write_all(fd, encoded);
    (void)::close(fd);
    if (::setenv("QVAC_GRID_NCCL_UNIQUE_ID", encoded.c_str(), 1) != 0)
      throw std::system_error(errno, std::generic_category(), "setenv");
  }
  check_cuda(cudaSetDevice(rank), "cudaSetDevice");
  c10::cuda::CUDAGuard guard(rank);
  const auto config =
      qvac_grid::DeepseekV4ModelConfig::from_model_directory(model_path);
  const bool dspark_enabled = std::getenv("QVAC_GRID_DEEPSEEK_DSPARK") != nullptr;
  const bool sampled_dspark_fixture =
      std::getenv("QVAC_GRID_DEEPSEEK_SAMPLED_FIXTURE") != nullptr;
  if (sampled_dspark_fixture && !dspark_enabled)
    throw std::runtime_error(
        "sampled DSpark fixture requires QVAC_GRID_DEEPSEEK_DSPARK");
  if (sampled_dspark_fixture) at::manual_seed(20260929);
  qvac_grid::DeepseekV4Weights weights(
      model_path, config, rank, kRanks, at::Device(at::kCUDA, rank));
  weights.load_target(layers);
  if (dspark_enabled) weights.load_dspark();
  qvac_grid::AotKernelPackage package(
      qvac_grid::KernelManifest::from_file(manifest_path), artifact_path);
  package.preflight(dspark_enabled ? "DeepseekV4ForCausalLMDSpark"
                                  : "DeepseekV4ForCausalLM",
                    "sm90", kRanks);
  qvac_grid::DeepseekAotOps ops(package, rank);
  // DeepGEMM kernels are compiled by the PackageKernels sidecar.
  qvac_grid::PackageKernels deep_gemm_kernels(
      std::shared_ptr<const qvac_grid::AotKernelPackage>(&package, [](const auto*) {}), rank);
  qvac_grid::DeepGemmAot& deep_gemm = deep_gemm_kernels.deep_gemm();
  qvac_grid::FlashMlaAot flash_mla(package, rank);
  auto [allreduce_rendezvous, allreduce_rendezvous_state] =
      make_allreduce_rendezvous(rank);
  qvac_grid::NcclGroup group(
      {rank}, qvac_grid::compile_flashinfer_module(package, rank, "trtllm_comm").path,
      std::move(allreduce_rendezvous), 128, config.hidden_size);
  // The serving worker's custom all-reduce (dispatch_custom_allreduce): the
  // reductions the FlashInfer workspace does not cover take it.
  qvac_grid::dispatch_custom_allreduce(group, package, deep_gemm_kernels,
                                       qvac_grid::collective_group_devices(group), false,
                                       "DeepSeek V4 TP4 smoke");
  qvac_grid::DeepseekV4ForCausalLM model(
      weights, config, ops, deep_gemm, flash_mla, rank, kRanks, layers,
      dspark_enabled);
  std::unique_ptr<qvac_grid::DeepseekV4ForCausalLMDSpark> draft;
  const std::int64_t verify_window = config.dspark_block_size + 1;
  if (dspark_enabled) {
    draft = std::make_unique<qvac_grid::DeepseekV4ForCausalLMDSpark>(
        weights, config, ops, deep_gemm, flash_mla, rank, kRanks,
        /*random_seed=*/20260929);
    draft->reserve_cache(tokens + generated_tokens + verify_window);
  }
  const std::int64_t max_total_tokens = tokens + generated_tokens;
  // Match the serving runtime's fixed physical pool rather than changing the
  // cache allocation (and therefore captured graph addresses) with each
  // benchmark output length. The production pool is memory-fraction sized;
  // 64 pages is the smallest stable test specialization for the 10K/1K gate.
  const std::int64_t cache_pages = std::max<std::int64_t>(
      64, (max_total_tokens + 255) / 256 + 1);
  qvac_grid::DeepseekV4TokenToKvPool cache(
      config, dspark_enabled ? 2 : 1, config.max_position_embeddings,
      cache_pages, dspark_enabled ? verify_window : 0,
      at::Device(at::kCUDA, rank), cache_pages);
  qvac_grid::test::DeepseekTestKvAllocator allocator(cache);
  auto request_value = cache.allocate_request();
  if (!request_value)
    throw std::runtime_error("cannot allocate DeepSeek benchmark request");
  qvac_grid::DeepseekV4RequestAllocation request = *request_value;
  const auto options = at::TensorOptions().device(at::Device(at::kCUDA, rank));
  at::Tensor ids = sampled_dspark_fixture
      ? (at::arange(tokens, options.dtype(at::kLong)) * 7919)
                .remainder(config.vocab_size - 1) + 1
      : tokens == 5
          ? at::tensor(
                {9419, 1, 7, 1024, 129279}, options.dtype(at::kLong))
          : at::full({tokens}, 9419, options.dtype(at::kLong));
  at::Tensor positions = at::arange(tokens, options.dtype(at::kLong));
  if (warmups < 0 || measurements <= 0)
    throw std::invalid_argument("invalid warmup/measurement counts");
  const auto all_reduce = [&](at::Tensor& tensor) {
    std::vector<at::Tensor> one{tensor};
    group.all_reduce_sum(one);
    tensor = std::move(one.front());
  };
  const auto all_gather = [&](const at::Tensor& local) {
    return group.all_gather(local);
  };
  const bool dspark_graph_enabled = dspark_enabled &&
      !sampled_dspark_fixture &&
      std::getenv("QVAC_GRID_DEEPSEEK_DISABLE_CUDA_GRAPH") == nullptr;
  std::unique_ptr<qvac_grid::DeepseekV4CudaGraphRunner> dspark_graph;
  if (dspark_graph_enabled) {
    dspark_graph = std::make_unique<qvac_grid::DeepseekV4CudaGraphRunner>(
        model, draft.get(), ops, config, cache, request, all_reduce, all_gather,
        rank);
    dspark_graph->set_capture_enabled(true);
  }
  const auto run_prefill = [&]() {
    if (cache.sequence_length(request) != 0) cache.truncate(request, 0);
    auto output = model.forward_prefill(
        ids, positions, all_reduce, cache, request);
    if (dspark_enabled) {
      if (!output.dspark_target_hidden.defined())
        throw std::runtime_error("target did not capture DSpark hidden states");
      draft->inject_target_hidden(output.dspark_target_hidden, positions);
    }
    const at::Tensor hidden = tokens == 5 && generated_tokens == 0
        ? output.hidden_states
        : output.hidden_states.narrow(0, tokens - 1, 1);
    return model.logits(hidden, all_gather);
  };
  std::int64_t dspark_rounds = 0;
  std::int64_t dspark_accepted = 0;
  std::int64_t dspark_fallbacks = 0;
  std::string dspark_first_failure;
  std::uint64_t dspark_proposal_hash = 14695981039346656037ULL;
  std::uint64_t dspark_commit_hash = 14695981039346656037ULL;
  const at::Tensor sampled_temperatures = sampled_dspark_fixture
      ? at::full({1}, 0.8, options.dtype(at::kFloat))
      : at::Tensor{};
  const at::Tensor sampled_greedy_mask = sampled_dspark_fixture
      ? at::zeros({1}, options.dtype(at::kBool))
      : at::Tensor{};
  const auto pinned_i32 = at::TensorOptions()
      .device(at::kCPU).dtype(at::kInt).pinned_memory(true);
  const auto pinned_i64 = at::TensorOptions()
      .device(at::kCPU).dtype(at::kLong).pinned_memory(true);
  at::Tensor host_correct_len = at::empty({1}, pinned_i32);
  at::Tensor host_commit_lens = at::empty({1}, pinned_i32);
  at::Tensor host_bonus = at::empty({1}, pinned_i64);
  at::Tensor host_out_tokens = at::empty({verify_window}, pinned_i64);
  const auto run_dspark_decode = [&](at::Tensor first_logits) {
    std::vector<std::int64_t> generated;
    generated.reserve(generated_tokens);
    at::Tensor next = first_logits.argmax(-1).to(at::kLong);
    if (generated_tokens > 0)
      generated.push_back(next.item<std::int64_t>());
    std::int64_t logical_prefix = tokens;
    const std::int64_t reserved_length = std::min<std::int64_t>(
        config.max_position_embeddings,
        tokens + generated_tokens + verify_window);
    if (!cache.reserve(request, reserved_length, false))
      throw std::runtime_error("target decode cache reservation failed");
    while (static_cast<std::int64_t>(generated.size()) < generated_tokens) {
      const std::int64_t prefix = logical_prefix;
      if (cache.reserved_length(request) < prefix + verify_window &&
          !cache.reserve(request, prefix + verify_window, false)) {
        throw std::runtime_error("target verify cache reservation failed");
      }
      bool target_verify_started = false;
      try {
        qvac_grid::DSV4AttnMetadata metadata;
        if (!dspark_graph) {
          metadata = qvac_grid::make_dsv4_attn_metadata(
              config, cache, request, prefix, verify_window, verify_window);
          qvac_grid::refresh_dsv4_attn_metadata(ops, config, cache, metadata);
        }
        qvac_grid::DSparkProposal proposal;
        if (sampled_dspark_fixture) {
          proposal = draft->propose_sampled_block(
              next, metadata, cache, {request}, sampled_temperatures,
              sampled_greedy_mask, all_reduce, all_gather);
          proposal.draft_tokens = proposal.draft_tokens.flatten();
          proposal.corrected_logits =
              proposal.corrected_logits.flatten(0, 1);
          extend_hash(dspark_proposal_hash, proposal.draft_tokens);
          extend_hash(dspark_proposal_hash, proposal.corrected_logits);
        } else {
          proposal = dspark_graph
              ? dspark_graph->execute_draft(next, prefix)
              : draft->propose_greedy_block(
                    next, prefix, metadata, all_reduce, all_gather);
        }
        at::Tensor verify_ids = at::cat(
            {next.view({1}), proposal.draft_tokens.to(at::kLong)}, 0);
        target_verify_started = true;
        at::Tensor target_logits;
        at::Tensor target_hidden;
        qvac_grid::DeepseekDsparkVerifyAotOutput verify_output;
        if (dspark_graph) {
          qvac_grid::DeepseekV4TargetGraphOutput output =
              dspark_graph->execute_target_verify(verify_ids, prefix);
          target_logits = std::move(output.logits);
          target_hidden = std::move(output.dspark_target_hidden);
          verify_output = std::move(output.verify);
        } else {
          auto output = model.forward_target_verify(
              verify_ids, metadata, all_reduce, cache, request);
          target_logits = model.logits(output.hidden_states, all_gather);
          target_hidden = std::move(output.dspark_target_hidden);
        }
        qvac_grid::DSparkAcceptResult accepted;
        at::Tensor sampled_commit_lens;
        std::vector<std::int64_t> graph_output_tokens;
        if (dspark_graph) {
          // Acceptance outputs stay in persistent device buffers with one
          // scheduler-visible completion per round, copied through stable
          // pinned host buffers: no per-round tensor construction,
          // dtype-conversion kernel, or pageable allocation.
          host_correct_len.copy_(verify_output.correct_len, true);
          host_commit_lens.copy_(verify_output.commit_lens, true);
          host_bonus.copy_(verify_output.bonus, true);
          host_out_tokens.copy_(verify_output.out_tokens.flatten(), true);
          check_cuda(
              cudaStreamSynchronize(
                  c10::cuda::getCurrentCUDAStream(rank).stream()),
              "cudaStreamSynchronize(DSpark accept)");
          accepted.accepted_draft_tokens =
              host_correct_len.const_data_ptr<std::int32_t>()[0];
          accepted.commit_length =
              host_commit_lens.const_data_ptr<std::int32_t>()[0];
          accepted.bonus_token = host_bonus.const_data_ptr<std::int64_t>()[0];
          const auto* values =
              host_out_tokens.const_data_ptr<std::int64_t>();
          graph_output_tokens.assign(
              values, values + accepted.commit_length);
        } else {
          if (sampled_dspark_fixture) {
            std::vector<double> values(
                static_cast<std::size_t>(verify_window));
            for (std::size_t index = 0; index < values.size(); ++index) {
              const std::uint64_t mixed =
                  (static_cast<std::uint64_t>(dspark_rounds + 1) *
                   (index + 3) * 6364136223846793005ULL) +
                  1442695040888963407ULL;
              values[index] =
                  (static_cast<double>(mixed >> 11) + 0.5) /
                  static_cast<double>(std::uint64_t{1} << 53);
            }
            const std::int64_t vocab = target_logits.size(1);
            at::Tensor target_probs =
                at::softmax(target_logits.to(at::kFloat) / 0.8, -1)
                    .view({1, verify_window, vocab});
            at::Tensor draft_probs = ops.dspark_softmax_temp(
                proposal.corrected_logits.contiguous(),
                sampled_temperatures, verify_window - 1)
                    .view({1, verify_window - 1, vocab});
            at::Tensor uniforms =
                at::tensor(
                    values, at::TensorOptions().dtype(at::kFloat))
                    .to(at::Device(at::kCUDA, rank))
                    .contiguous();
            const auto sync_accept = [&](at::Tensor& tensor) {
              if (rank != 0) tensor.zero_();
              all_reduce(tensor);
            };
            qvac_grid::DeepseekDsparkVerifyAotOutput verified =
                ops.dspark_verify_sampled_probs(
                    verify_ids.view({1, verify_window}), target_probs,
                    draft_probs, metadata.prefix_lens,
                    uniforms.narrow(0, 0, verify_window - 1).view(
                        {1, verify_window - 1}),
                    uniforms.narrow(0, verify_window - 1, 1),
                    sync_accept);
            sampled_commit_lens = verified.commit_lens;
            accepted.accepted_draft_tokens =
                verified.correct_len.cpu().item<std::int32_t>();
            accepted.commit_length =
                verified.commit_lens.cpu().item<std::int32_t>();
            accepted.bonus_token =
                verified.bonus.cpu().item<std::int64_t>();
            accepted.output_tokens =
                verified.out_tokens.flatten()
                    .narrow(0, 0, accepted.commit_length)
                    .contiguous();
          } else {
            accepted = qvac_grid::dspark_accept_greedy(
                proposal.draft_tokens, target_logits);
          }
        }
        ++dspark_rounds;
        dspark_accepted += accepted.accepted_draft_tokens;
        const std::int64_t commit = accepted.commit_length;
        logical_prefix = prefix + commit;
        if (dspark_graph) {
          draft->set_cache_length(logical_prefix);
        } else {
          cache.truncate(request, logical_prefix);
          if (sampled_dspark_fixture) {
            draft->inject_target_hidden_graph(
                target_hidden, metadata, sampled_commit_lens, cache,
                {request});
          } else {
            draft->inject_target_hidden(
                target_hidden.narrow(0, 0, commit).contiguous(),
                at::arange(prefix, prefix + commit,
                           options.dtype(at::kLong)));
          }
        }
        if (sampled_dspark_fixture) {
          if (cache.sequence_length(request) != logical_prefix)
            throw std::runtime_error(
                "sampled DSpark committed target length mismatch");
          extend_hash(dspark_commit_hash, accepted.accepted_draft_tokens);
          extend_hash(dspark_commit_hash, accepted.commit_length);
          extend_hash(dspark_commit_hash, accepted.bonus_token);
          extend_hash(dspark_commit_hash, logical_prefix);
          extend_hash(dspark_commit_hash, accepted.output_tokens);
        }
        const std::int64_t remaining =
            generated_tokens - static_cast<std::int64_t>(generated.size());
        if (dspark_graph) {
          const std::int64_t publish = std::min<std::int64_t>(
              remaining, graph_output_tokens.size());
          generated.insert(
              generated.end(), graph_output_tokens.begin(),
              graph_output_tokens.begin() + publish);
        } else {
          const std::int64_t publish = std::min(
              remaining, accepted.output_tokens.numel());
          at::Tensor cpu = accepted.output_tokens.narrow(0, 0, publish).cpu();
          const auto* values = cpu.const_data_ptr<std::int64_t>();
          generated.insert(generated.end(), values, values + publish);
        }
        next = at::full({1}, accepted.bonus_token,
                        options.dtype(at::kLong));
      } catch (const std::exception& error) {
        if (target_verify_started) throw;
        ++dspark_fallbacks;
        if (dspark_first_failure.empty()) dspark_first_failure = error.what();
        if (cache.sequence_length(request) != prefix)
          cache.truncate(request, prefix);
        draft->truncate_cache(prefix);
        at::Tensor position = at::full(
            {1}, prefix, options.dtype(at::kLong));
        auto output = model.forward_decode(
            next, position, all_reduce, cache, request);
        draft->inject_target_hidden(output.dspark_target_hidden, position);
        next = model.logits(output.hidden_states, all_gather)
                   .argmax(-1).to(at::kLong);
        generated.push_back(next.item<std::int64_t>());
        logical_prefix = prefix + 1;
      }
    }
    if (dspark_graph && !generated.empty()) {
      static bool checked_live_miss = false;
      if (!checked_live_miss) {
        checked_live_miss = true;
        dspark_graph->set_capture_enabled(false);
        const auto before = dspark_graph->state().capture_count;
        const std::int64_t window = config.dspark_block_size + 1;
        bool attempted = false;
        try {
          if (cache.reserved_length(request) < logical_prefix + window)
            (void)cache.reserve(request, logical_prefix + window, false);
          if (cache.reserved_length(request) >= logical_prefix + window) {
            auto metadata = qvac_grid::make_dsv4_attn_metadata(
                config, cache, request, logical_prefix, window, window);
            metadata.c4_phase = -1;
            attempted = true;
            (void)dspark_graph->execute_draft(
                next, logical_prefix, metadata);
          }
        } catch (const std::exception&) {
        }
        if (!attempted)
          throw std::runtime_error("live graph miss was not attempted");
        if (dspark_graph->state().capture_count != before)
          throw std::runtime_error(
              "live graph miss captured a user request");
        const auto miss_state = dspark_graph->state();
        if (miss_state.draft.eager_fallback_count != 1 ||
            miss_state.draft.last_fallback_reason !=
                "uncaptured_key") {
          throw std::runtime_error(
              "live graph miss fallback telemetry is incorrect");
        }
        dspark_graph->set_capture_enabled(true);
      }
    }
    return generated;
  };
  const auto run_decode = [&](at::Tensor first_logits) {
    std::vector<std::int64_t> generated;
    generated.reserve(generated_tokens);
    at::Tensor next = first_logits.argmax(-1).to(at::kLong);
    if (generated_tokens > 0)
      generated.push_back(next.item<std::int64_t>());
    for (std::int64_t step = 1; step < generated_tokens; ++step) {
      at::Tensor decode_position = at::full(
          {1}, tokens + step - 1, options.dtype(at::kLong));
      auto output = model.forward_decode(
          next, decode_position, all_reduce, cache, request);
      next = model.logits(output.hidden_states, all_gather)
                 .argmax(-1).to(at::kLong);
      generated.push_back(next.item<std::int64_t>());
    }
    return generated;
  };
  for (std::int64_t index = 0; index < warmups; ++index) {
    at::Tensor logits = run_prefill();
    if (generated_tokens > 0)
      (void)(dspark_enabled ? run_dspark_decode(std::move(logits))
                            : run_decode(std::move(logits)));
    check_cuda(cudaDeviceSynchronize(), "cudaDeviceSynchronize(warmup)");
    if (rank == 0 && generated_tokens == 0)
      std::cout << "warmup=" << index
                << " logits_fnv1a=" << tensor_hash(logits) << "\n";
  }
  const bool profile_prefill = std::getenv("QVAC_GRID_PROFILE_PREFILL") != nullptr;
  const bool profile_decode = std::getenv("QVAC_GRID_PROFILE_DECODE") != nullptr;
  if (profile_prefill && profile_decode)
    throw std::invalid_argument(
        "QVAC_GRID_PROFILE_PREFILL and QVAC_GRID_PROFILE_DECODE are mutually exclusive");
  if (profile_prefill) check_cuda(cudaProfilerStart(), "cudaProfilerStart");
  for (std::int64_t index = 0; index < measurements; ++index) {
    check_cuda(cudaDeviceSynchronize(),
               "cudaDeviceSynchronize(before model)");
    const auto begin = std::chrono::steady_clock::now();
    at::Tensor logits = run_prefill();
    check_cuda(cudaDeviceSynchronize(), "cudaDeviceSynchronize(model)");
    const double prefill_seconds = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - begin).count();
    std::vector<std::int64_t> generated;
    double decode_seconds = 0.0;
    if (generated_tokens > 0) {
      dspark_rounds = 0;
      dspark_accepted = 0;
      dspark_fallbacks = 0;
      dspark_first_failure.clear();
      if (profile_decode && index == 0)
        check_cuda(cudaProfilerStart(), "cudaProfilerStart(decode)");
      const auto decode_begin = std::chrono::steady_clock::now();
      generated = dspark_enabled ? run_dspark_decode(logits)
                                 : run_decode(logits);
      check_cuda(cudaDeviceSynchronize(), "cudaDeviceSynchronize(decode)");
      decode_seconds = std::chrono::duration<double>(
          std::chrono::steady_clock::now() - decode_begin).count();
      if (profile_decode && index == 0)
        check_cuda(cudaProfilerStop(), "cudaProfilerStop(decode)");
      if (generated.size() != static_cast<std::size_t>(generated_tokens))
        throw std::runtime_error("decode returned the wrong token count");
      if (dspark_enabled && dspark_fallbacks != 0)
        throw std::runtime_error(
            "DSpark decode unexpectedly fell back: " + dspark_first_failure);
      if (sampled_dspark_fixture) {
        const std::set<std::int64_t> unique(
            generated.begin(), generated.end());
        const std::int64_t proposed =
            dspark_rounds * config.dspark_block_size;
        if (dspark_rounds == 0 || dspark_accepted <= 0 ||
            dspark_accepted >= proposed || unique.size() < 8 ||
            dspark_proposal_hash == 14695981039346656037ULL ||
            dspark_commit_hash == 14695981039346656037ULL) {
          throw std::runtime_error(
              "sampled DSpark fixture did not exercise proposal rejection, "
              "commit, and output diversity");
        }
      }
      if (dspark_graph) {
        const qvac_grid::DeepseekV4GraphState state = dspark_graph->state();
        if (state.captured_draft_graphs == 0 ||
            state.captured_target_graphs == 0 || state.replay_count == 0) {
          throw std::runtime_error(
              "DSpark graph baseline did not capture and replay both stages");
        }
        if (state.draft.capture_count == 0 ||
            state.draft.replay_count == 0 ||
            state.target_verify.capture_count == 0 ||
            state.target_verify.replay_count == 0 ||
            state.draft.last_key < 0 ||
            state.target_verify.last_key < 0 ||
            state.draft.eager_fallback_count != 1 ||
            state.draft.last_fallback_reason != "uncaptured_key" ||
            state.target_verify.eager_fallback_count != 0) {
          throw std::runtime_error(
              "DSpark graph stage telemetry reported incomplete replay: "
              "draft(capture=" + std::to_string(state.draft.capture_count) +
              ",replay=" + std::to_string(state.draft.replay_count) +
              ",fallback=" +
              std::to_string(state.draft.eager_fallback_count) +
              ",key=" + std::to_string(state.draft.last_key) +
              ") target(capture=" +
              std::to_string(state.target_verify.capture_count) +
              ",replay=" +
              std::to_string(state.target_verify.replay_count) +
              ",fallback=" +
              std::to_string(state.target_verify.eager_fallback_count) +
              ",key=" + std::to_string(state.target_verify.last_key) + ")");
        }
      }
      if (!sampled_dspark_fixture && layers == 43 && tokens == 257 &&
          generated_tokens == 16) {
        const at::Tensor generated_fixture =
            at::tensor(generated, at::TensorOptions().dtype(at::kLong));
        if (tensor_hash(logits) != 962039145719857703ULL ||
            tensor_hash(generated_fixture) != 14350971153091287525ULL)
          throw std::runtime_error(
              "DeepSeek TP4 full-model numerical fixture mismatch");
      }
    }
    if (rank == 0) {
      std::cout << "component=deepseek_v4_model_tp4_process\n"
                << "dspark=" << (dspark_enabled ? 1 : 0) << "\n"
                << "layers=" << layers << "\n"
                << "tokens=" << tokens << "\n"
                << "measurement=" << index << "\n"
                << "prefill_seconds=" << prefill_seconds << "\n"
                << "prefill_tokens_per_second="
                << tokens / prefill_seconds << "\n"
                << "logits_sum=" << logits.sum().item<float>() << "\n"
                << "logits_fnv1a=" << tensor_hash(logits) << "\n"
                << "greedy=" << logits.argmax(-1) << "\n";
      if (generated_tokens > 0) {
        const at::Tensor generated_tensor = at::tensor(
            generated, at::TensorOptions().dtype(at::kLong));
        std::cout << "generated_tokens=" << generated_tokens << "\n"
                  << "decode_seconds=" << decode_seconds << "\n"
                  << "decode_tokens_per_second="
                  << generated_tokens / decode_seconds << "\n"
                  << "generated_fnv1a=" << tensor_hash(generated_tensor)
                  << "\n"
                  << "dspark_rounds=" << dspark_rounds << "\n"
                  << "dspark_accepted_draft_tokens=" << dspark_accepted << "\n"
                  << "dspark_fallbacks=" << dspark_fallbacks << "\n"
                  << "dspark_first_failure=" << dspark_first_failure << "\n"
                  << "dspark_cuda_graph=" << (dspark_graph ? 1 : 0) << "\n";
        if (sampled_dspark_fixture) {
          std::cout << "sampled_dspark_proposal_fnv1a="
                    << dspark_proposal_hash << "\n"
                    << "sampled_dspark_commit_fnv1a="
                    << dspark_commit_hash << "\n";
        }
        if (dspark_graph) {
          const qvac_grid::DeepseekV4GraphState graph_state = dspark_graph->state();
          std::cout << "dspark_graph_draft_captures="
                    << graph_state.captured_draft_graphs << "\n"
                    << "dspark_graph_target_captures="
                    << graph_state.captured_target_graphs << "\n"
                    << "dspark_graph_replays=" << graph_state.replay_count << "\n"
                    << "dspark_graph_eager_fallbacks="
                    << graph_state.eager_fallback_count << "\n";
        }
        std::cout
                  << "generated_ids=" << generated_tensor << "\n";
      }
    }
  }
  if (profile_prefill) check_cuda(cudaProfilerStop(), "cudaProfilerStop");
  dspark_graph.reset();
  allocator.release(request);
  group.shutdown();
  return 0;
}

bool replaced_environment(std::string_view entry) {
  constexpr std::string_view names[] = {
      "QVAC_GRID_TP_RANK", "QVAC_GRID_TP_WORLD_SIZE",
      "QVAC_GRID_NCCL_UNIQUE_ID", "QVAC_GRID_DEEPSEEK_BOOTSTRAP_FD",
      "QVAC_GRID_DEEPSEEK_AR_PREFIX"};
  for (const auto name : names)
    if (entry.size() > name.size() && entry[name.size()] == '=' &&
        entry.substr(0, name.size()) == name)
      return true;
  return false;
}

std::vector<std::string> rank_environment(int rank,
                                          std::string_view unique_id,
                                          int bootstrap_fd) {
  std::vector<std::string> result;
  for (char** item = environ; item && *item; ++item)
    if (!replaced_environment(*item)) result.emplace_back(*item);
  result.emplace_back("QVAC_GRID_TP_RANK=" + std::to_string(rank));
  result.emplace_back("QVAC_GRID_TP_WORLD_SIZE=" + std::to_string(kRanks));
  const std::filesystem::path temp_root = std::filesystem::temp_directory_path();
  result.emplace_back(
      "QVAC_GRID_DEEPSEEK_AR_PREFIX=" +
      (temp_root / "qvac-grid-dsv4-ar-").string() +
      std::to_string(static_cast<long long>(getpid())));
  if (!unique_id.empty())
    result.emplace_back("QVAC_GRID_NCCL_UNIQUE_ID=" + std::string(unique_id));
  if (bootstrap_fd >= 0)
    result.emplace_back("QVAC_GRID_DEEPSEEK_BOOTSTRAP_FD=" +
                        std::to_string(bootstrap_fd));
  return result;
}

pid_t spawn_rank(const std::string& executable, int rank,
                 std::string_view unique_id, int read_fd, int write_fd,
                 int child_fd, pid_t process_group,
                 const std::vector<std::string>& forwarded) {
  std::vector<std::string> arguments{executable, "--rank-child"};
  arguments.insert(arguments.end(), forwarded.begin(), forwarded.end());
  std::vector<char*> argument_pointers;
  for (auto& value : arguments) argument_pointers.push_back(value.data());
  argument_pointers.push_back(nullptr);
  std::vector<std::string> environment =
      rank_environment(rank, unique_id, rank == 0 ? child_fd : -1);
  std::vector<char*> environment_pointers;
  for (auto& value : environment) environment_pointers.push_back(value.data());
  environment_pointers.push_back(nullptr);

  posix_spawn_file_actions_t actions;
  posix_spawn_file_actions_t* action_pointer = nullptr;
  if (rank == 0) {
    int status = posix_spawn_file_actions_init(&actions);
    if (status == 0) status = posix_spawn_file_actions_addclose(&actions, read_fd);
    if (status == 0)
      status = posix_spawn_file_actions_adddup2(&actions, write_fd, child_fd);
    if (status == 0) status = posix_spawn_file_actions_addclose(&actions, write_fd);
    if (status != 0)
      throw std::system_error(status, std::generic_category(),
                              "posix_spawn_file_actions");
    action_pointer = &actions;
  }
  posix_spawnattr_t attributes;
  int status = posix_spawnattr_init(&attributes);
  if (status == 0)
    status = posix_spawnattr_setflags(&attributes, POSIX_SPAWN_SETPGROUP);
  if (status == 0)
    status = posix_spawnattr_setpgroup(&attributes, process_group);
  pid_t child = -1;
  if (status == 0)
    status = posix_spawn(&child, executable.c_str(), action_pointer,
                         &attributes, argument_pointers.data(),
                         environment_pointers.data());
  posix_spawnattr_destroy(&attributes);
  if (rank == 0) posix_spawn_file_actions_destroy(&actions);
  if (status != 0)
    throw std::system_error(status, std::generic_category(), "posix_spawn");
  return child;
}

std::string self_executable() {
  std::vector<char> path(4096);
  const ssize_t count = readlink("/proc/self/exe", path.data(), path.size() - 1);
  if (count <= 0 || static_cast<std::size_t>(count) == path.size() - 1)
    throw std::runtime_error("cannot resolve process executable");
  return std::string(path.data(), static_cast<std::size_t>(count));
}

int run_parent(const std::vector<std::string>& forwarded) {
  int pipe_fds[2]{-1, -1};
  if (pipe(pipe_fds) != 0)
    throw std::system_error(errno, std::generic_category(), "pipe");
  int child_fd = 198;
  while (child_fd == pipe_fds[0] || child_fd == pipe_fds[1]) ++child_fd;
  const std::string executable = self_executable();
  std::vector<pid_t> children;
  try {
    const pid_t rank_zero = spawn_rank(
        executable, 0, {}, pipe_fds[0], pipe_fds[1], child_fd, 0, forwarded);
    children.push_back(rank_zero);
    close(pipe_fds[1]);
    pipe_fds[1] = -1;
    const std::string unique_id =
        read_exact(pipe_fds[0], sizeof(ncclUniqueId) * 2);
    close(pipe_fds[0]);
    pipe_fds[0] = -1;
    for (int rank = 1; rank < kRanks; ++rank)
      children.push_back(spawn_rank(executable, rank, unique_id, -1, -1, -1,
                                    rank_zero, forwarded));
    bool failed = false;
    for (const pid_t child : children) {
      int status = 0;
      while (waitpid(child, &status, 0) < 0) {
        if (errno == EINTR) continue;
        throw std::system_error(errno, std::generic_category(), "waitpid");
      }
      if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) failed = true;
    }
    if (failed) throw std::runtime_error("one or more TP4 ranks failed");
    return 0;
  } catch (...) {
    if (!children.empty()) kill(-children.front(), SIGTERM);
    for (const pid_t child : children) {
      int status = 0;
      (void)waitpid(child, &status, 0);
    }
    if (pipe_fds[0] >= 0) close(pipe_fds[0]);
    if (pipe_fds[1] >= 0) close(pipe_fds[1]);
    throw;
  }
}
}  // namespace

int main(int argc, char** argv) {
  try {
    if ((argc == 9 || argc == 10) &&
        std::string_view(argv[1]) == "--rank-child")
      return run_rank(argv[2], argv[3], argv[4], std::stoll(argv[5]),
                      std::stoll(argv[6]), std::stoll(argv[7]),
                      std::stoll(argv[8]),
                      argc == 10 ? std::stoll(argv[9]) : 0);
    if (argc != 8 && argc != 9)
      throw std::runtime_error(
          "usage: deepseek_v4_model_tp4_process_smoke MODEL MANIFEST ARTIFACT_DIR LAYERS TOKENS WARMUPS MEASUREMENTS [GENERATED_TOKENS]");
    if (!std::getenv("CUDA_DISABLE_PTX_JIT") ||
        std::string(std::getenv("CUDA_DISABLE_PTX_JIT")) != "1")
      throw std::runtime_error("CUDA_DISABLE_PTX_JIT=1 is required");
    std::vector<std::string> forwarded{
        argv[1], argv[2], argv[3], argv[4], argv[5], argv[6], argv[7]};
    if (argc == 9) forwarded.emplace_back(argv[8]);
    return run_parent(forwarded);
  } catch (const std::exception& error) {
    std::cerr << "deepseek_v4_model_tp4_process_smoke: FAIL: "
              << error.what() << '\n';
    return 1;
  }
}
