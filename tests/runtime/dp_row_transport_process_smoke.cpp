// DpRowTransport against the collectives it replaces, one process per rank:
// - all_gather: bytes equal to the NCCL all-gather;
// - reduce_scatter: bytes equal to this rank's slot of all_reduce_sum (the
//   custom all-reduce's 2shot_pull, multicast or not), and taken exactly
//   when all_reduce_sum would run that 2shot_pull;
// - ring_reduce_scatter: bytes equal to the NCCL reduce-scatter, for partials
//   of mixed magnitude, out of place, into this rank's slot of the input and
//   from partials written into the staging memory;
// eagerly and replayed from CUDA graphs with changed inputs. A transport made
// with reduce_scatter_any_size must take every return within its planes, and
// one from partials written into stage() must equal the unstaged one. With
// a package that ships them (sm103 glm5_next): the four-column gather
// (dp_column_gather, DpPackedRowGather) byte for byte against NCCL
// all-gathers, and the sparse prefill return (flags, staged flags, by expert
// ids) bit for bit against the rank-order fp32 sum of NCCL-gathered partials
// (check_column_gather, check_sparse_return). The
// layer boundary's attention-DP gather and return (dp_gather_input,
// dp_reduce_scatter_return, the packed prefill's all_gatherv and
// reduce_scatterv) must place and sum every shard's rows, and with a package
// that carries trtllm_mnnvl_comm the fused all-reduce + residual + RMSNorm
// must equal its separate steps within BF16 rounding. It also prints
// per-call times (eager and graph replay) against the replaced collectives.
#include "qvac_grid/distributed/dp_row_transport.h"
#include "qvac_grid/distributed/dp_packed_rows.h"
#include "qvac_grid/kernels/package_kernels.h"
#include "qvac_grid/distributed/nccl_group.h"
#include "qvac_grid/distributed/flashinfer_allreduce.h"
#include "qvac_grid/layers/layer_boundary/ops.h"
#include "qvac_grid/model_executor/forward_batch.h"
#include "qvac_grid/distributed/custom_all_reduce_dispatch.h"
#include "qvac_grid/distributed/custom_all_reduce_v2.h"
#include <ATen/CPUGeneratorImpl.h>
#include <ATen/cuda/CUDAGraph.h>
#include <ATen/cuda/CUDAEvent.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime_api.h>
#include <nccl.h>
#include <spawn.h>
#include <signal.h>
#include <sys/wait.h>
#include <unistd.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <numeric>
#include <thread>
#include <vector>
#include <algorithm>
extern char** environ;
namespace {
using namespace qvac_grid;
bool same(const at::Tensor& a, const at::Tensor& b) {
  return a.sizes() == b.sizes() &&
         at::equal(a.contiguous().cpu().view(at::kShort), b.contiguous().cpu().view(at::kShort));
}
// Microseconds per call of `op`, eagerly and replayed from a graph of
// `reps` calls (one rank's view; every rank runs the same sequence).
template <typename F>
std::pair<double, double> time_op(NcclGroup& group, int rank, F op, bool graph_ok) {
  constexpr int reps = 20;
  auto stream = c10::cuda::getCurrentCUDAStream(rank);
  for (int i = 0; i < 3; ++i) op();
  stream.synchronize();
  group.barrier();
  at::cuda::CUDAEvent start(cudaEventDefault), stop(cudaEventDefault);
  start.record(stream);
  for (int i = 0; i < reps; ++i) op();
  stop.record(stream);
  stop.synchronize();
  const double eager = start.elapsed_time(stop) * 1000.0 / reps;
  double replay = -1;
  if (graph_ok) {
    group.barrier();
    at::cuda::CUDAGraph graph;
    auto capture = group.graph_capture();
    {
      c10::cuda::CUDAStreamGuard guard(c10::cuda::getStreamFromPool(false, rank));
      graph.capture_begin();
      for (int i = 0; i < reps; ++i) op();
      graph.capture_end();
    }
    capture.finish();
    graph.replay();
    c10::cuda::getCurrentCUDAStream(rank).synchronize();
    group.barrier();
    auto s = c10::cuda::getCurrentCUDAStream(rank);
    start.record(s);
    for (int i = 0; i < 5; ++i) graph.replay();
    stop.record(s);
    stop.synchronize();
    replay = start.elapsed_time(stop) * 1000.0 / (5 * reps);
  }
  group.barrier();
  return {eager, replay};
}
// Every rank's `x` in rank order, through NCCL.
at::Tensor gathered(NcclGroup& group, const at::Tensor& x) {
  std::vector<std::int64_t> sizes = x.sizes().vec();
  sizes.front() *= group.world_size();
  auto out = at::empty(sizes, x.options());
  group.all_gather_into_tensor(out, x.contiguous());
  return out;
}
// The FP32 sum of every rank's partial.
at::Tensor summed(NcclGroup& group, const at::Tensor& partial) {
  return gathered(group, partial)
      .view({group.world_size(), partial.size(0), partial.size(1)})
      .to(at::kFloat).sum(0);
}
void require_close(const at::Tensor& got, const at::Tensor& want, double tolerance, const std::string& what) {
  const auto wide = got.to(at::kFloat);
  const double error = ((wide - want).abs().mean() / want.abs().mean()).item<double>();
  const double worst = ((wide - want).abs().max() / want.abs().max()).item<double>();
  if (!(error <= tolerance && worst <= 4 * tolerance))
    throw std::runtime_error(what + ": mean error " + std::to_string(error) + ", max " + std::to_string(worst));
}
int check_boundary(NcclGroup& group, const PackageKernels& kernels, DpRowTransport& transport,
                   std::int64_t width, std::int64_t capacity) {
  using namespace layer_boundary;
  const auto world = group.world_size(), rank = group.rank();
  const int device = group.devices().front();
  const auto shard = NcclGroup::create_process_group(device, 0, 1, ncclUniqueId{});
  DpAttentionConfig config;
  config.topology = ParallelTopology(world, world, world);
  config.tp_rank = rank;
  config.hidden_size = width;
  const auto options = at::TensorOptions().device(at::kCUDA, device).dtype(at::kBFloat16);
  at::manual_seed(77 + rank);
  int checks = 0;
  const auto run = [&](std::vector<std::int64_t> rows, DpPaddingMode mode) {
    const auto local = rows.at(rank);
    const auto total = std::accumulate(rows.begin(), rows.end(), std::int64_t{0});
    const auto first = std::accumulate(rows.begin(), rows.begin() + rank, std::int64_t{0});
    const auto longest = *std::max_element(rows.begin(), rows.end());
    ForwardBatch batch;
    batch.is_extend_in_batch = mode == DpPaddingMode::SUM_LEN;
    batch.dp_padding_mode = mode;
    batch.global_num_tokens_cpu = batch.original_global_num_tokens_cpu = batch.global_num_tokens_padded_cpu = rows;
    batch.global_num_tokens_gpu = at::tensor(rows, at::kLong).to(options.device());
    batch.global_dp_buffer_len = total;
    const RowContext context{config, group, *shard, &kernels, local, &transport};
    const std::string what = (mode == DpPaddingMode::MAX_LEN ? "MAX_LEN " : "SUM_LEN ") + std::to_string(total);
    const auto x = at::randn({local, width}, options);
    const auto slots = gathered(group, at::constant_pad_nd(x, {0, 0, 0, longest - local})).view({world, longest, width});
    std::vector<at::Tensor> expected;
    for (std::int64_t r = 0; r < world; ++r) expected.push_back(slots[r].narrow(0, 0, rows[r]));
    if (!same(dp_gather_input(x.clone(), batch, context, false), at::cat(expected)))
      throw std::runtime_error(what + ": boundary gather differs");
    const auto partial = at::randn({total, width}, options);
    const auto want = summed(group, partial).narrow(0, first, local);
    const auto got = mode == DpPaddingMode::MAX_LEN
        ? dp_reduce_scatter_return(partial.clone(), batch, context)
        : to_dp_local(DpReturn::REDUCE_SCATTERV, partial.clone(), batch, context);
    require_close(got, want, 0.01, what + ": boundary return");
    checks += 2;
  };
  // Equal slots on the transport, and past its buffer on NCCL.
  for (const std::int64_t rows : {std::int64_t{1}, std::int64_t{4}, std::int64_t{32}, capacity, capacity + 128})
    run(std::vector<std::int64_t>(world, rows), DpPaddingMode::MAX_LEN);
  // Packed prefills: equal and unequal shards.
  run(std::vector<std::int64_t>(world, 2048), DpPaddingMode::SUM_LEN);
  std::vector<std::int64_t> uneven;
  for (std::int64_t r = 0; r < world; ++r) uneven.push_back(r % 3 == 0 ? 2048 : 64 + 37 * r);
  run(uneven, DpPaddingMode::SUM_LEN);
  return checks;
}
// The worker rendezvous over the test's own group.
std::shared_ptr<FlashinferAllreduceRendezvous> group_rendezvous(NcclGroup& group) {
  auto rendezvous = std::make_shared<FlashinferAllreduceRendezvous>();
  const at::Device device(at::kCUDA, group.devices().front());
  rendezvous->exchange_handles = [&group, device](const FlashinferAllreduceIpcHandles& local) {
    const auto bytes = static_cast<std::int64_t>(local.handles[0].size());
    auto record = at::empty({3 * bytes + 1}, at::kByte);
    for (int i = 0; i < 3; ++i)
      std::memcpy(record.data_ptr<std::uint8_t>() + i * bytes, local.handles[i].data(), bytes);
    record.data_ptr<std::uint8_t>()[3 * bytes] = local.available;
    const auto all = gathered(group, record.to(device)).cpu();
    std::vector<FlashinferAllreduceIpcHandles> ranks(group.world_size(), local);
    for (std::int64_t rank = 0; rank < group.world_size(); ++rank) {
      const auto* row = all.data_ptr<std::uint8_t>() + rank * (3 * bytes + 1);
      ranks[rank].rank = rank;
      ranks[rank].available = row[3 * bytes] != 0;
      for (int i = 0; i < 3; ++i)
        std::memcpy(ranks[rank].handles[i].data(), row + i * bytes, bytes);
    }
    return ranks;
  };
  rendezvous->commit_mapping = [&group, device](bool success, std::string_view error) {
    const auto all = gathered(group, at::full({1}, success ? 1 : 0, at::TensorOptions().device(device).dtype(at::kInt)));
    if (!all.all().item<bool>())
      throw std::runtime_error("a rank failed to map the MNNVL workspace: " + std::string(error));
  };
  rendezvous->barrier = [&group](FlashinferAllreduceIpcPhase) { group.barrier(); };
  return rendezvous;
}
int check_mnnvl_fusion(NcclGroup& group, const PackageKernels& kernels, std::int64_t width) {
  const int device = group.devices().front();
  if (!kernels.has_module("trtllm_mnnvl_comm") || !FlashinferMnnvlAllreduce::multicast_supported(device)) return 0;
  constexpr std::int64_t max_tokens = 2048;
  // One rank that cannot prepare must fail the setup on every rank.
  const auto module = kernels.flashinfer_module("trtllm_mnnvl_comm").path;
  bool refused = false;
  try {
    FlashinferMnnvlAllreduce broken(group.rank() == 1 ? "/nonexistent/module.so" : module, device, group.rank(),
                                    group.world_size(), max_tokens, width, group_rendezvous(group));
  } catch (const std::exception&) {
    refused = true;
  }
  if (!refused) throw std::runtime_error("MNNVL setup passed with one rank unprepared");
  FlashinferMnnvlAllreduce fusion(module, device, group.rank(),
                                  group.world_size(), max_tokens, width, group_rendezvous(group));
  const auto options = at::TensorOptions().device(at::kCUDA, device).dtype(at::kBFloat16);
  // Residual and norm weight are replicated over the ranks.
  auto generator = at::make_generator<at::CPUGeneratorImpl>(11);
  const auto cpu = at::TensorOptions().dtype(at::kFloat);
  const auto gamma = at::rand({width}, generator, cpu).add(0.5).to(options);
  at::manual_seed(99 + group.rank());
  int checks = 0;
  // Both strategies (one-shot for the small sizes), each Lamport buffer twice.
  for (const std::int64_t tokens : {1, 2, 5, 64, 511, 2048, 3, 1024}) {
    const auto x = at::randn({tokens, width}, options);
    const auto residual = at::randn({tokens, width}, generator, cpu).mul(3).to(options);
    if (!fusion.can_run(x)) throw std::runtime_error("MNNVL fusion declined rows within its workspace");
    const auto [norm, sum] = fusion.residual_rmsnorm(x, residual, gamma, 1e-5);
    const auto want = summed(group, x) + residual.to(at::kFloat);
    require_close(sum, want, 0.01, "MNNVL residual " + std::to_string(tokens));
    require_close(norm, want * at::rsqrt(want.pow(2).mean(-1, true) + 1e-5) * gamma.to(at::kFloat), 0.01,
                  "MNNVL RMSNorm " + std::to_string(tokens));
    checks += 2;
  }
  if (fusion.can_run(at::empty({max_tokens + 1, width}, options)))
    throw std::runtime_error("MNNVL fusion accepted rows beyond its workspace");
  c10::cuda::getCurrentCUDAStream(device).synchronize();
  group.barrier();
  return checks;
}
// The package's BF16 module of `family` for `world` ranks (any world when 0,
// any dtype for untyped families); empty when it ships none.
std::string module_of(const PackageKernels& kernels, const std::string& family, std::int64_t world) {
  for (const auto& record : kernels.package()->manifest().artifacts()) {
    const auto value = [&](const char* key) {
      const auto i = record.selectors.find(key);
      return i == record.selectors.end() ? std::string() : i->second;
    };
    if (value("operation_family") != family) continue;
    if (!value("dtype").empty() && value("dtype") != "bfloat16") continue;
    if (world && value("world_size") != std::to_string(world)) continue;
    return record.operation;
  }
  return {};
}
bool same_bytes(const at::Tensor& a, const at::Tensor& b) {
  const auto x = a.contiguous().view(at::kByte).cpu(), y = b.contiguous().view(at::kByte).cpu();
  return x.sizes() == y.sizes() && at::equal(x, y);
}
// The four-column gather of quantized MoE rows (values, scales, expert ids,
// expert weights; top-8) through DpPackedRowGather and through the row
// transport's column overload, against NCCL all-gathers of each column
// (rank-major), byte for byte: the NVFP4 layout, the FP8 one, and the FP8 one
// with its scales by group ([k, rows] to [k, world * rows], NCCL's [world, k,
// rows] transposed). Slots within the capacity taken, beyond it declined;
// eagerly and replayed from a graph with changed inputs.
int check_column_gather(const std::shared_ptr<NcclGroup>& group, const PackageKernels& kernels,
                        DpRowTransport& transport, std::int64_t width, std::int64_t capacity) {
  using Columns = DpPackedRowGather::Columns;
  const auto world = group->world_size(), rank = group->rank();
  const int device = group->devices().front();
  constexpr std::int64_t topk = 8;
  if (width % 512) throw std::runtime_error("column gather check needs a width of 512-element FP8 scale rows");
  void* kernel = reinterpret_cast<void*>(kernels.tvm_function(module_of(kernels, "dp_column_gather", 0), "column_gather"));
  struct Layout {
    const char* name;
    std::int64_t values, scales;  // elements per row
    at::ScalarType value_type, scale_type;
    std::int64_t by_group;
  };
  const std::vector<Layout> layouts{
      {"NVFP4", width / 2, width / 16, at::kByte, at::kFloat8_e4m3fn, -1},
      {"FP8", width, width / 128, at::kFloat8_e4m3fn, at::kFloat, -1},
      {"FP8 scales by group", width, width / 128, at::kFloat8_e4m3fn, at::kFloat, 1},
  };
  // Random bytes of [a, b] elements of `type`.
  const auto column = [&](std::int64_t a, std::int64_t b, at::ScalarType type, int seed) {
    auto generator = at::make_generator<at::CPUGeneratorImpl>(3000 * seed + rank);
    const auto size = static_cast<std::int64_t>(c10::elementSize(type));
    return at::randint(0, 256, {a, b * size}, generator, at::TensorOptions().dtype(at::kByte))
        .to(at::Device(at::kCUDA, device)).view(type);
  };
  const auto columns = [&](const Layout& layout, std::int64_t rows, int seed) -> Columns {
    return {column(rows, layout.values, layout.value_type, seed),
            layout.by_group == 1 ? column(layout.scales, rows, layout.scale_type, seed + 1)
                                 : column(rows, layout.scales, layout.scale_type, seed + 1),
            column(rows, topk, at::kInt, seed + 2), column(rows, topk, at::kFloat, seed + 3)};
  };
  const auto expect = [&](const Columns& got, const Columns& local, std::int64_t by_group, const std::string& what) {
    for (std::size_t i = 0; i < local.size(); ++i) {
      auto want = gathered(*group, local[i].contiguous().view(at::kByte));
      if (static_cast<std::int64_t>(i) == by_group)
        want = want.view({world, local[i].size(0), -1}).permute({1, 0, 2}).reshape({local[i].size(0), -1});
      if (!same_bytes(got[i], want)) throw std::runtime_error(what + ": column " + std::to_string(i) + " differs");
    }
  };
  int checks = 0;
  for (const auto& layout : layouts) {
    const auto row_bytes = layout.values * static_cast<std::int64_t>(c10::elementSize(layout.value_type)) +
        layout.scales * static_cast<std::int64_t>(c10::elementSize(layout.scale_type)) + topk * 8;
    auto packed = DpPackedRowGather::make(group, kernels, row_bytes, capacity);
    if (!packed) throw std::runtime_error("package has dp_column_gather but DpPackedRowGather was not made");
    for (const std::int64_t rows : {std::int64_t{1}, std::int64_t{2}, std::int64_t{3}, std::int64_t{4},
                                    std::int64_t{8}, std::int64_t{17}, std::int64_t{64}, capacity}) {
      if (layout.by_group >= 0 && !DpPackedRowGather::groups_fit(rows, 4)) continue;
      const auto what = std::string(layout.name) + " rows " + std::to_string(rows);
      if (!packed->fits(rows)) throw std::runtime_error(what + ": declined within capacity");
      const auto local = columns(layout, rows, static_cast<int>(rows));
      {
        auto got = (*packed)(local, layout.by_group);
        Columns saved{got[0].clone(), got[1].clone(), got[2].clone(), got[3].clone()};
        expect(saved, local, layout.by_group, what + " packed eager");
      }
      auto got = transport.all_gather(kernel, local, layout.by_group);
      if (!got) throw std::runtime_error(what + ": transport declined within capacity");
      Columns saved{(*got)[0].clone(), (*got)[1].clone(), (*got)[2].clone(), (*got)[3].clone()};
      expect(saved, local, layout.by_group, what + " transport eager");
      checks += 2;
      if (rows != 4 && rows != 17 && rows != capacity) continue;
      // Captured together, replayed with changed inputs.
      auto ginput = columns(layout, rows, 100), tinput = columns(layout, rows, 200);
      Columns gout, tout;
      at::cuda::CUDAGraph graph;
      {
        auto capture = group->graph_capture();
        {
          c10::cuda::CUDAStreamGuard stream(c10::cuda::getStreamFromPool(false, device));
          graph.capture_begin();
          gout = (*packed)(ginput, layout.by_group);
          auto t = transport.all_gather(kernel, tinput, layout.by_group);
          if (!t) throw std::runtime_error(what + ": captured transport gather declined");
          tout = *t;
          graph.capture_end();
        }
        capture.finish();
      }
      for (int iteration = 5; iteration < 8; ++iteration) {
        const auto next = columns(layout, rows, 10 * iteration), tnext = columns(layout, rows, 10 * iteration + 5);
        for (std::size_t i = 0; i < next.size(); ++i) {
          ginput[i].copy_(next[i]);
          tinput[i].copy_(tnext[i]);
        }
        graph.replay();
        c10::cuda::getCurrentCUDAStream(device).synchronize();
        Columns gsaved{gout[0].clone(), gout[1].clone(), gout[2].clone(), gout[3].clone()};
        Columns tsaved{tout[0].clone(), tout[1].clone(), tout[2].clone(), tout[3].clone()};
        expect(gsaved, ginput, layout.by_group, what + " packed graph");
        expect(tsaved, tinput, layout.by_group, what + " transport graph");
        checks += 2;
        group->barrier();
      }
    }
    // Beyond the capacity: declined, before any exchange.
    const auto over = columns(layout, capacity + 4, 1);
    if (packed->fits(capacity + 4) || packed->fits(0)) throw std::runtime_error("packed gather fits beyond its capacity");
    bool refused = false;
    try {
      (void)(*packed)(over, layout.by_group);
    } catch (const std::invalid_argument&) {
      refused = true;
    }
    if (!refused) throw std::runtime_error("packed gather took rows beyond its capacity");
    if (transport.all_gather(kernel, over, layout.by_group))
      throw std::runtime_error("transport column gather took rows beyond its capacity");
    c10::cuda::getCurrentCUDAStream(device).synchronize();
    group->barrier();
  }
  return checks;
}
// This rank's slot of every rank's `partial` ([world * rows, width]) summed in
// rank order in fp32 and rounded once (the 2shot_pull's and the sparse
// kernels' order), from an NCCL all-gather of the partials.
at::Tensor ordered_sum(NcclGroup& group, const at::Tensor& partial, std::int64_t rows) {
  const auto world = group.world_size();
  const auto all = gathered(group, partial).view({world, world, rows, partial.size(1)});
  auto sum = all[0][group.rank()].to(at::kFloat);
  for (std::int64_t r = 1; r < world; ++r) sum = sum + all[r][group.rank()].to(at::kFloat);
  return sum.to(partial.scalar_type());
}
// The expert-parallel MoE return (prefill sizes, past the all-reduce's plane)
// on the sparse reduce-scatter, bit for bit against ordered_sum: the sparse
// kernels add every rank in rank order in fp32 with a skipped row as +0, the
// value its bytes hold. Rows no rank contributes to, rows every rank does,
// rows only the owner does, uneven mixes, rows with only their last element
// set; partials of mixed magnitude, so the order shows in the last bits.
// - flags: reduce_scatter of any-size partials, and the kernel on partials
//   written straight into the pull plane;
// - by ids: partials in sparse_stage memory with the owners' expert ids
//   (top-8, 4 experts per rank, some ids -1); a rank's row with none of the
//   row's experts is not read, so it is filled with nonzero values here and
//   must not show in the sum;
// eagerly and replayed from a graph with changed partials, ids and patterns.
int check_sparse_return(const std::shared_ptr<NcclGroup>& group, const PackageKernels& kernels,
                        DpRowTransport& transport, std::int64_t width, std::int64_t first) {
  const auto world = group->world_size(), rank = group->rank();
  const int device = group->devices().front();
  auto* comm = group->custom_all_reduce();
  const auto options = at::TensorOptions().device(at::kCUDA, device).dtype(at::kBFloat16);
  constexpr std::int64_t topk = 8, experts_per_rank = 4;
  const auto sparse_module = module_of(kernels, "dp_sparse_reduce_scatter", world);
  void* sparse = reinterpret_cast<void*>(kernels.tvm_function(sparse_module, "sparse_reduce_scatter"));
  void* stage_fn = reinterpret_cast<void*>(kernels.tvm_function(module_of(kernels, "dp_reduce_scatter", world), "stage"));
  const auto mixed = [&](std::int64_t rows, int seed) {
    auto generator = at::make_generator<at::CPUGeneratorImpl>(5000 * seed + rank);
    const auto cpu = at::TensorOptions().dtype(at::kFloat);
    return (at::randn({rows, width}, generator, cpu) *
            at::exp2(at::randint(-6, 7, {rows, width}, generator, cpu))).to(options);
  };
  const auto last_only = (at::arange(width, at::TensorOptions().device(at::kCUDA, device)) == width - 1).view({1, width});
  // Whether rank `r` contributes to global row `j` of the flags case.
  const auto contributes = [&](std::int64_t j, std::int64_t r, std::int64_t owner, int seed) {
    switch ((j + seed) % 4) {
      case 0: return false;
      case 1: return true;
      case 2: return r == owner;
      default: return ((static_cast<std::uint64_t>(j) * 2654435761u + static_cast<std::uint64_t>(r) * 40503u +
                        static_cast<std::uint64_t>(seed)) >> 7 & 1) != 0;
    }
  };
  // `x` with only the rows `keep` marks; rows j % 8 == 3 (seed-shifted) keep
  // only their last element.
  const auto masked = [&](const at::Tensor& x, const std::vector<std::uint8_t>& keep, int seed) {
    std::vector<std::uint8_t> tail(keep.size());
    for (std::size_t j = 0; j < keep.size(); ++j) tail[j] = (j + seed) % 8 == 3;
    const auto rows = static_cast<std::int64_t>(keep.size());
    const auto k = at::from_blob(const_cast<std::uint8_t*>(keep.data()), {rows, 1}, at::kByte).to(x.device()).to(at::kBool);
    const auto t = at::from_blob(tail.data(), {rows, 1}, at::kByte).to(x.device()).to(at::kBool);
    return at::where(k & (~t | last_only), x, at::zeros_like(x));
  };
  const auto flags_partial = [&](std::int64_t rows, int seed) {
    std::vector<std::uint8_t> keep(world * rows);
    for (std::int64_t j = 0; j < world * rows; ++j) keep[j] = contributes(j, rank, j / rows, seed);
    return masked(mixed(world * rows, seed), keep, seed);
  };
  // Every row's expert ids, the same on every rank: on the owner only, on
  // every rank, random, random with -1 padding.
  const auto expert_ids = [&](std::int64_t rows, int seed) {
    auto generator = at::make_generator<at::CPUGeneratorImpl>(7000 + seed);
    auto ids = at::randint(0, world * experts_per_rank, {world * rows, topk}, generator,
                           at::TensorOptions().dtype(at::kInt));
    auto* p = ids.data_ptr<std::int32_t>();
    for (std::int64_t j = 0; j < world * rows; ++j) {
      const auto owner = j / rows;
      for (std::int64_t k = 0; k < topk; ++k) {
        auto& id = p[j * topk + k];
        switch ((j + seed) % 4) {
          case 0: id = static_cast<std::int32_t>(owner * experts_per_rank + k % experts_per_rank); break;
          case 1: id = static_cast<std::int32_t>((owner + k) % world * experts_per_rank + k % experts_per_rank); break;
          case 3: if (k % 2) id = -1; break;
          default: break;
        }
      }
    }
    return ids;
  };
  // This rank's partial for `ids` (rows it holds none of the experts of, but
  // for its own rows, filled anyway) and the same with those rows zero.
  const auto ids_partial = [&](const at::Tensor& ids, std::int64_t rows, int seed) {
    std::vector<std::uint8_t> keep(world * rows);
    const auto* p = ids.data_ptr<std::int32_t>();
    for (std::int64_t j = 0; j < world * rows; ++j) {
      bool held = j / rows == rank;
      for (std::int64_t k = 0; k < topk; ++k)
        held |= p[j * topk + k] >= 0 && p[j * topk + k] / experts_per_rank == rank;
      keep[j] = held;
    }
    const auto x = mixed(world * rows, seed);
    std::vector<std::uint8_t> all(keep.size(), 1);
    // Garbage in the unread rows: everything but the tail-only rows' prefix.
    return std::pair{masked(x, all, seed), masked(x, keep, seed)};
  };
  const auto own_ids = [&](const at::Tensor& ids, std::int64_t rows) {
    return ids.narrow(0, rank * rows, rows).contiguous().to(at::Device(at::kCUDA, device));
  };
  int checks = 0;
  const auto check = [&](const at::Tensor& got, const at::Tensor& want, const std::string& what) {
    if (!same(got, want)) throw std::runtime_error("byte mismatch: " + what);
    ++checks;
  };
  for (const std::int64_t rows : {first, first + 37, 2 * first + 37}) {
    const auto what = " rows/rank " + std::to_string(rows);
    const auto nbytes = world * rows * width * 2;
    // Eager, flags.
    const auto partial = flags_partial(rows, 1);
    if (group->custom_two_shot_pull_multicast(partial))
      throw std::runtime_error("the all-reduce picks 2shot_pull past its plane" + what);
    const auto want = ordered_sum(*group, partial, rows);
    auto out = at::empty({rows, width}, options);
    if (!transport.reduce_scatter(out, partial)) throw std::runtime_error("sparse return declined" + what);
    check(out, want, "eager sparse reduce_scatter" + what);
    if (transport.stage(rows).defined()) throw std::runtime_error("decode stage offered past the plane" + what);
    // Eager, flags, partials written into the pull plane.
    auto plane = at::for_blob(comm->ring_stage(stage_fn, at::Device(at::kCUDA, device), nbytes), {world * rows, width})
        .options(at::TensorOptions().dtype(at::kBFloat16)).target_device(at::Device(at::kCUDA, device)).make_tensor();
    group->barrier();
    plane.copy_(partial);
    auto staged_out = at::empty({rows, width}, options);
    comm->reduce_scatter_sparse(sparse, plane, staged_out);
    check(staged_out, want, "eager staged sparse reduce_scatter" + what);
    // Eager, by ids.
    const auto ids = expert_ids(rows, 2);
    const auto [sent, kept] = ids_partial(ids, rows, 2);
    const auto mine = own_ids(ids, rows);
    auto stage = transport.sparse_stage(rows, mine, experts_per_rank);
    if (!stage.defined()) throw std::runtime_error("sparse stage declined" + what);
    group->barrier();
    stage.copy_(sent);
    auto by_ids = at::empty({rows, width}, options);
    if (!transport.reduce_scatter(by_ids, stage)) throw std::runtime_error("by-ids return declined" + what);
    check(by_ids, ordered_sum(*group, kept, rows), "eager by-ids sparse reduce_scatter" + what);
    group->barrier();
    // Captured together, replayed with changed partials and patterns.
    auto gpartial = flags_partial(rows, 1), gsent = sent.clone();
    auto gids = mine.clone();
    auto gflags = at::empty({rows, width}, options), gby_ids = at::empty({rows, width}, options);
    at::cuda::CUDAGraph graph;
    {
      auto capture = group->graph_capture();
      {
        c10::cuda::CUDAStreamGuard guard(c10::cuda::getStreamFromPool(false, device));
        graph.capture_begin();
        if (!transport.reduce_scatter(gflags, gpartial)) throw std::runtime_error("captured sparse return declined");
        auto gstage = transport.sparse_stage(rows, gids, experts_per_rank);
        if (!gstage.defined()) throw std::runtime_error("captured sparse stage declined");
        gstage.copy_(gsent);
        if (!transport.reduce_scatter(gby_ids, gstage)) throw std::runtime_error("captured by-ids return declined");
        graph.capture_end();
      }
      capture.finish();
    }
    for (int iteration = 5; iteration < 8; ++iteration) {
      gpartial.copy_(flags_partial(rows, iteration));
      const auto next = expert_ids(rows, iteration);
      const auto [nsent, nkept] = ids_partial(next, rows, iteration);
      gids.copy_(own_ids(next, rows));
      gsent.copy_(nsent);
      graph.replay();
      c10::cuda::getCurrentCUDAStream(device).synchronize();
      check(gflags, ordered_sum(*group, gpartial, rows), "graph sparse reduce_scatter" + what);
      check(gby_ids, ordered_sum(*group, nkept, rows), "graph by-ids sparse reduce_scatter" + what);
      group->barrier();
    }
  }
  // Decode sizes stay on the plane's 2shot_pull.
  if (transport.sparse_stage(1, own_ids(expert_ids(1, 0), 1), experts_per_rank).defined())
    throw std::runtime_error("sparse stage offered for a decode-sized return");
  c10::cuda::getCurrentCUDAStream(device).synchronize();
  group->barrier();
  return checks;
}
// Decode-sized returns from partials written into stage(): the same bytes as
// the same reduce_scatter of a tensor elsewhere (the same kernel and order,
// without the staging copy), eagerly and replayed from a graph.
int check_staged_return(NcclGroup& group, DpRowTransport& transport, std::int64_t width, std::int64_t capacity,
                        const std::vector<std::int64_t>& rows_list) {
  const auto world = group.world_size(), rank = group.rank();
  const int device = group.devices().front();
  auto* comm = group.custom_all_reduce();
  const auto options = at::TensorOptions().device(at::kCUDA, device).dtype(at::kBFloat16);
  const auto random = [&](std::int64_t rows, int seed) {
    auto generator = at::make_generator<at::CPUGeneratorImpl>(9000 * seed + rank);
    const auto cpu = at::TensorOptions().dtype(at::kFloat);
    return (at::randn({rows, width}, generator, cpu) *
            at::exp2(at::randint(-6, 7, {rows, width}, generator, cpu))).to(options);
  };
  int checks = 0;
  for (const auto rows : rows_list) {
    const auto nbytes = world * rows * width * 2;
    if (rows > capacity || nbytes > kCustomAllReduceV2DefaultMaxSize || nbytes > comm->max_pull_size()) continue;
    const auto what = " rows/rank " + std::to_string(rows);
    const auto partial = random(world * rows, 1);
    auto plain = at::empty({rows, width}, options), staged = at::empty({rows, width}, options);
    if (!transport.reduce_scatter(plain, partial)) throw std::runtime_error("return declined" + what);
    auto stage = transport.stage(rows);
    if (!stage.defined() || stage.size(0) != world * rows || stage.size(1) != width)
      throw std::runtime_error("decode stage missing" + what);
    group.barrier();
    stage.copy_(partial);
    if (!transport.reduce_scatter(staged, stage)) throw std::runtime_error("staged return declined" + what);
    if (!same(staged, plain)) throw std::runtime_error("byte mismatch: eager staged reduce_scatter" + what);
    ++checks;
    group.barrier();
    auto gpartial = random(world * rows, 2), gcopy = gpartial.clone();
    auto gplain = at::empty({rows, width}, options), gstaged = at::empty({rows, width}, options);
    at::cuda::CUDAGraph graph;
    {
      auto capture = group.graph_capture();
      {
        c10::cuda::CUDAStreamGuard guard(c10::cuda::getStreamFromPool(false, device));
        graph.capture_begin();
        if (!transport.reduce_scatter(gplain, gpartial)) throw std::runtime_error("captured return declined");
        auto gstage = transport.stage(rows);
        gstage.copy_(gcopy);
        if (!transport.reduce_scatter(gstaged, gstage)) throw std::runtime_error("captured staged return declined");
        graph.capture_end();
      }
      capture.finish();
    }
    for (int iteration = 5; iteration < 8; ++iteration) {
      gpartial.copy_(random(world * rows, iteration));
      gcopy.copy_(gpartial);
      graph.replay();
      c10::cuda::getCurrentCUDAStream(device).synchronize();
      if (!same(gstaged, gplain)) throw std::runtime_error("byte mismatch: graph staged reduce_scatter" + what);
      require_close(gplain, summed(group, gpartial).narrow(0, rank * rows, rows), 0.01, "graph reduce_scatter" + what);
      ++checks;
      group.barrier();
    }
  }
  c10::cuda::getCurrentCUDAStream(device).synchronize();
  group.barrier();
  return checks;
}
int run_child(int world, const std::string& manifest, const std::string& artifacts,
              const std::string& width_arg) {
  const auto width = std::stoll(width_arg);
  const int rank = std::stoi(std::getenv("QVAC_GRID_TP_RANK"));
  c10::cuda::CUDAGuard guard(rank);
  auto group = std::make_shared<NcclGroup>(std::vector<int>{rank});
  auto package = std::make_shared<AotKernelPackage>(KernelManifest::from_file(manifest), artifacts);
  PackageKernels kernels(package, rank);
  dispatch_custom_allreduce(*group, *package, kernels, collective_group_devices(*group), false,
                            "DP row transport component");
  auto* comm = group->custom_all_reduce();
  if (!comm || !comm->has_multicast()) {
    if (rank == 0) std::cout << "QVAC_GRID_TEST_SKIPPED: no multicast custom all-reduce\n";
    group->barrier();
    group->shutdown();
    return 77;
  }
  constexpr std::int64_t capacity = 384;
  // With the sparse return (glm5_next), the pull plane grows to a whole
  // prefill step's return before its first use, as the GLM executable model
  // grows it: the largest checked slot and its flag bytes.
  const bool sparse = !module_of(kernels, "dp_sparse_reduce_scatter", world).empty();
  const std::int64_t sparse_first = kCustomAllReduceV2DefaultMaxSize / (world * width * 2) + 1;
  if (sparse && !comm->reserve_pull_bytes((2 * sparse_first + 37) * (world * width * 2 + 8)))
    throw std::runtime_error("the pull plane did not grow for the sparse return");
  auto transport = DpRowTransport::make(group, kernels, width, at::kBFloat16, capacity);
  if (!transport) throw std::runtime_error("package lacks the DP row transport kernels");
  const auto options = at::TensorOptions().device(at::kCUDA, rank).dtype(at::kBFloat16);
  auto random = [&](std::int64_t rows, int seed) {
    auto generator = at::make_generator<at::CPUGeneratorImpl>(1000 * seed + rank);
    return at::randn({rows, width}, generator, at::TensorOptions().dtype(at::kFloat)).to(options);
  };
  // Rank-major NCCL all-gather (all_gather_into_tensor), the replaced gather.
  auto nccl_gather = [&](const at::Tensor& x) {
    auto out = at::empty({world * x.size(0), width}, options);
    group->all_gather_into_tensor(out, x);
    return out;
  };
  // Partials whose sum depends on the order of the adds.
  auto mixed = [&](std::int64_t rows, int seed) {
    auto generator = at::make_generator<at::CPUGeneratorImpl>(2000 * seed + rank);
    const auto cpu = at::TensorOptions().dtype(at::kFloat);
    return (at::randn({rows, width}, generator, cpu) *
            at::exp2(at::randint(-6, 7, {rows, width}, generator, cpu))).to(options);
  };
  const bool ring = transport->ring_order_verified();
  if (rank == 0) std::cout << "ring order " << (ring ? "verified" : "not taken") << '\n';
  int ring_taken = 0;
  int checks = 0, rs_taken = 0, rs_declined = 0;
  auto check = [&](const at::Tensor& a, const at::Tensor& b, const char* what) {
    if (!same(a, b)) throw std::runtime_error(std::string("byte mismatch: ") + what);
    ++checks;
  };
  const std::vector<std::int64_t> rows_list{1, 2, 3, 5, 6, 8, 12, 16, 24, 32, 40, 48, 64, 96, 128, 192, 256, 384, 385, 1024};
  for (const auto rows : rows_list) {
    // Eager gather.
    auto x = random(rows, 1);
    if (auto got = transport->all_gather(x)) {
      if (rows > capacity) throw std::runtime_error("gather exceeded its buffer");
      auto saved = got->clone();
      check(saved, nccl_gather(x), "eager all_gather");
    } else if (rows <= capacity) {
      throw std::runtime_error("gather declined rows within its buffer");
    }
    // Eager reduce-scatter against the all-reduce's slot.
    auto partial = random(world * rows, 2);
    std::vector<at::Tensor> reduced{partial.clone()};
    const auto choice = group->custom_two_shot_pull_multicast(partial);
    group->all_reduce_sum(reduced);
    auto slot = reduced.front().narrow(0, rank * rows, rows).clone();
    auto local = at::empty({rows, width}, options);
    const bool taken = transport->reduce_scatter(local, partial);
    if (taken != choice.has_value()) throw std::runtime_error("reduce-scatter taken against the all-reduce's choice");
    if (taken) {
      check(local, slot, "eager reduce_scatter");
      ++rs_taken;
    } else {
      ++rs_declined;
    }
    // Eager ring reduce-scatter against NCCL's, out of place and in place.
    // The ring path carries slots up to the transport's rows and the pull plane.
    const bool ring_fits = ring && rows <= capacity && world * rows * width * 2 <= comm->max_pull_size();
    if (ring && !ring_fits) {
      auto ring_in = mixed(world * rows, 5);
      auto ring_out = at::empty({rows, width}, options);
      if (transport->ring_reduce_scatter(ring_out, ring_in))
        throw std::runtime_error("ring reduce-scatter taken beyond its checked slot");
      if (transport->ring_stage(rows).defined())
        throw std::runtime_error("ring stage offered beyond its checked slot");
    }
    if (ring_fits) {
      auto ring_in = mixed(world * rows, 5);
      auto expected = at::empty({rows, width}, options);
      group->reduce_scatter_tensor(expected, ring_in);
      auto ring_out = at::empty({rows, width}, options);
      if (!transport->ring_reduce_scatter(ring_out, ring_in))
        throw std::runtime_error("ring reduce-scatter declined rows within its checked slot");
      check(ring_out, expected, "eager ring_reduce_scatter");
      auto owned = ring_in.clone();
      auto owned_slot = owned.narrow(0, rank * rows, rows);
      if (!transport->ring_reduce_scatter(owned_slot, owned))
        throw std::runtime_error("in-place ring reduce-scatter declined");
      check(owned_slot, expected, "eager in-place ring_reduce_scatter");
      // Partials written straight into the staging memory skip the copy.
      auto stage = transport->ring_stage(rows);
      if (!stage.defined() || stage.size(0) != world * rows || stage.size(1) != width)
        throw std::runtime_error("ring stage missing for rows within its checked slot");
      stage.copy_(ring_in);
      auto staged_out = at::empty({rows, width}, options);
      if (!transport->ring_reduce_scatter(staged_out, stage))
        throw std::runtime_error("staged ring reduce-scatter declined");
      check(staged_out, expected, "eager staged ring_reduce_scatter");
      ++ring_taken;
    }
    group->barrier();
    // Graph replay with changed inputs: gather, reduce-scatter and the
    // reference all-reduce captured together.
    auto gx = random(rows, 3), gpartial = random(world * rows, 4);
    auto gref = gpartial.clone();
    at::Tensor glocal = at::empty({rows, width}, options), gathered, greduced;
    const bool gring = ring_fits;
    auto gring_in = mixed(world * rows, 6), gring_ref = gring_in.clone();
    auto gring_slot = gring_in.narrow(0, rank * rows, rows);
    auto gring_expected = at::empty({rows, width}, options), gstaged = at::empty({rows, width}, options);
    bool gtaken = false;
    std::optional<bool> gchoice;
    at::cuda::CUDAGraph graph;
    {
      auto capture = group->graph_capture();
      {
        c10::cuda::CUDAStreamGuard stream(c10::cuda::getStreamFromPool(false, rank));
        graph.capture_begin();
        if (auto g = transport->all_gather(gx)) gathered = *g;
        gchoice = group->custom_two_shot_pull_multicast(gpartial);
        gtaken = transport->reduce_scatter(glocal, gpartial);
        std::vector<at::Tensor> values{gref};
        group->all_reduce_sum(values);
        greduced = values.front();
        if (gring) {
          group->reduce_scatter_tensor(gring_expected, gring_ref);
          if (!transport->ring_reduce_scatter(gring_slot, gring_in))
            throw std::runtime_error("captured ring reduce-scatter declined");
          auto stage = transport->ring_stage(rows);
          stage.copy_(gring_ref);
          if (!transport->ring_reduce_scatter(gstaged, stage))
            throw std::runtime_error("captured staged ring reduce-scatter declined");
        }
        graph.capture_end();
      }
      capture.finish();
    }
    if (gtaken != gchoice.has_value()) throw std::runtime_error("captured reduce-scatter against the all-reduce's choice");
    for (int iteration = 5; iteration < 8; ++iteration) {
      gx.copy_(random(rows, iteration));
      gpartial.copy_(random(world * rows, 10 + iteration));
      gref.copy_(gpartial);
      gring_in.copy_(mixed(world * rows, 20 + iteration));
      gring_ref.copy_(gring_in);
      graph.replay();
      c10::cuda::getCurrentCUDAStream(rank).synchronize();
      if (gathered.defined()) {
        auto saved = gathered.clone();
        check(saved, nccl_gather(gx), "graph all_gather");
      }
      if (gtaken) check(glocal, greduced.narrow(0, rank * rows, rows), "graph reduce_scatter");
      if (gring) check(gring_slot, gring_expected, "graph in-place ring_reduce_scatter");
      if (gring) check(gstaged, gring_expected, "graph staged ring_reduce_scatter");
      group->barrier();
    }
    // Times against the replaced collectives (rank 0 prints).
    if (rows <= capacity) {
      auto ag_out = at::empty({world * rows, width}, options);
      auto t_nccl = time_op(*group, rank, [&] { group->all_gather_into_tensor(ag_out, x); }, true);
      auto t_nvl = time_op(*group, rank, [&] { (void)transport->all_gather(x); }, true);
      auto ar_in = partial.clone();
      auto t_ar = time_op(*group, rank, [&] {
        std::vector<at::Tensor> v{ar_in};
        group->all_reduce_sum(v);
        local.copy_(v.front().narrow(0, rank * rows, rows));
      }, true);
      auto t_rs = time_op(*group, rank, [&] {
        if (!transport->reduce_scatter(local, partial)) {
          std::vector<at::Tensor> v{ar_in};
          group->all_reduce_sum(v);
          local.copy_(v.front().narrow(0, rank * rows, rows));
        }
      }, true);
      if (ring_fits) {
        auto ring_in = mixed(world * rows, 7);
        auto ring_out = at::empty({rows, width}, options);
        auto t_nrs = time_op(*group, rank, [&] { group->reduce_scatter_tensor(ring_out, ring_in); }, true);
        auto t_ring = time_op(*group, rank, [&] { (void)transport->ring_reduce_scatter(ring_out, ring_in); }, true);
        if (rank == 0)
          std::printf("rows/rank=%5lld return nccl reduce-scatter %7.1f/%7.1f ring %7.1f/%7.1f us (eager/graph)\n",
                      static_cast<long long>(rows), t_nrs.first, t_nrs.second, t_ring.first, t_ring.second);
      }
      if (rank == 0)
        std::printf("rows/rank=%5lld gather nccl %7.1f/%7.1f nvlink %7.1f/%7.1f us | return ar+slot %7.1f/%7.1f rs %7.1f/%7.1f us (eager/graph) rs=%s\n",
                    static_cast<long long>(rows), t_nccl.first, t_nccl.second, t_nvl.first,
                    t_nvl.second, t_ar.first, t_ar.second, t_rs.first, t_rs.second,
                    choice ? (*choice ? "multicast" : "two-shot") : "declined");
    }
  }
  // The opt-in transport takes the sizes the all-reduce would push, too.
  auto any_size = DpRowTransport::make(group, kernels, width, at::kBFloat16, capacity,
                                       /*reduce_scatter_any_size=*/true);
  if (!any_size) throw std::runtime_error("the any-size transport was not made");
  int any_taken = 0;
  for (const auto rows : rows_list) {
    if (rows > capacity || world * rows * width * 2 > comm->max_pull_size()) continue;
    const auto partial = random(world * rows, 30);
    auto local = at::empty({rows, width}, options);
    if (!any_size->reduce_scatter(local, partial))
      throw std::runtime_error("any-size reduce-scatter declined " + std::to_string(rows) + " rows");
    require_close(local, summed(*group, partial).narrow(0, rank * rows, rows), 0.01, "any-size reduce_scatter");
    ++any_taken;
  }
  const int staged = check_staged_return(*group, *any_size, width, capacity, rows_list);
  int columns = 0, sparse_checks = 0;
  if (!module_of(kernels, "dp_column_gather", 0).empty())
    columns = check_column_gather(group, kernels, *transport, width, capacity);
  if (sparse) sparse_checks = check_sparse_return(group, kernels, *any_size, width, sparse_first);
  if (rank == 0)
    std::cout << "staged reduce_scatter=" << staged << " column gather=" << columns
              << " sparse reduce_scatter=" << sparse_checks << " passed"
              << (columns && sparse_checks ? "" : " (package lacks the column gather or the sparse return)") << '\n';
  const int boundary = check_boundary(*group, kernels, *any_size, width, capacity);
  const int fusion = check_mnnvl_fusion(*group, kernels, width);
  if (rank == 0)
    std::cout << "any-size reduce_scatter=" << any_taken << " boundary=" << boundary
              << " mnnvl fusion=" << fusion << " passed\n";
  c10::cuda::getCurrentCUDAStream(rank).synchronize();
  group->barrier();
  any_size.reset();
  // The reduce-scatter runs exactly when the all-reduce would pick its
  // 2shot_pull (checked per call above). Some world sizes never pick it for
  // these sizes (world 2 always runs one-shot): only the gather is covered.
  if (rs_taken == 0 && rank == 0)
    std::cout << "note: the all-reduce never chose 2shot_pull at world " << world
              << "; reduce-scatter not exercised\n";
  c10::cuda::getCurrentCUDAStream(rank).synchronize();
  group->barrier();
  transport.reset();
  group->shutdown();
  std::cout << "rank=" << rank << " exact=" << checks << " reduce_scatter taken=" << rs_taken
            << " declined=" << rs_declined << " ring=" << ring_taken
            << " gather/reduce-scatter eager/graph passed\n";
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
    if (argc != 5)
      throw std::invalid_argument("usage: dp_row_transport_process_smoke WORLD MANIFEST ARTIFACT_DIR WIDTH");
    const int world = std::stoi(argv[1]);
    if (std::getenv("QVAC_GRID_TP_RANK")) return run_child(world, argv[2], argv[3], argv[4]);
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
    std::cout << (result == 0 ? "dp_row_transport_process_smoke: passed" : "dp_row_transport_process_smoke: FAILED")
              << " (world " << world << ")\n";
    return result;
  } catch (const std::exception& error) {
    std::cerr << "dp_row_transport_process_smoke: " << error.what() << '\n';
    return 1;
  }
}
