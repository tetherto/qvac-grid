#include "qvac_grid/distributed/dp_row_transport.h"
#include "qvac_grid/distributed/custom_all_reduce_v2.h"
#include "qvac_grid/distributed/nccl_group.h"
#include "qvac_grid/kernels/package_kernels.h"
#include "qvac_grid/distributed/symmetric_memory.h"
#include <torch/csrc/distributed/c10d/symm_mem/SymmetricMemory.hpp>
#include <ATen/CPUGeneratorImpl.h>
#include <algorithm>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
namespace qvac_grid {
namespace {
// The custom all-reduce's default plane: returns above it are prefill steps.
constexpr std::int64_t kSparseMinBytes = kCustomAllReduceV2DefaultMaxSize;
class NVLinkDpRowTransport final : public DpRowTransport {
 public:
  NVLinkDpRowTransport(std::shared_ptr<NcclGroup> group, void* gather, void* reduce_scatter, void* stage,
                       void* ring, void* ring_stage, void* sparse, void* sparse_by_ids, std::int64_t width,
                       at::ScalarType dtype, std::int64_t max_rows, bool any_size)
      : group_(std::move(group)), comm_(group_->custom_all_reduce()), gather_(gather),
        reduce_scatter_(reduce_scatter), stage_(stage), ring_(ring), ring_stage_(ring_stage), sparse_(sparse), sparse_by_ids_(sparse_by_ids), width_(width), dtype_(dtype),
        any_size_(any_size) {
    symmetric_ = group_->symmetric_memory();
    allocation_ = symmetric_->empty({group_->world_size() * max_rows, width}, dtype);
    multicast_ = reinterpret_cast<std::int64_t>(allocation_.handle->get_multicast_ptr());
    if (!multicast_) throw std::runtime_error("DP row transport: symmetric buffer has no multicast alias");
    if (ring_) verify_ring_order(max_rows);
  }
  std::optional<at::Tensor> all_gather(const at::Tensor& local) override {
    validate(local);
    const auto rows = group_->world_size() * local.size(0);
    if (rows > allocation_.tensor.size(0)) return std::nullopt;
    auto output = allocation_.tensor.narrow(0, 0, rows);
    if (rows == 0) return output;
    comm_->all_gather_pull(gather_, local, output, multicast_);
    ++gathers_;
    return output;
  }
  std::optional<std::array<at::Tensor, 4>> all_gather(void* kernel,
                                                      const std::array<at::Tensor, 4>& columns,
                                                      std::int64_t by_group) override {
    const auto world = group_->world_size(), rows = world * columns[by_group == 0 ? 1 : 0].size(0);
    if (rows > allocation_.tensor.size(0)) return std::nullopt;
    const auto bytes = allocation_.tensor.view(at::kByte).flatten();
    std::array<at::Tensor, 4> all;
    std::int64_t at_byte = 0;
    for (std::size_t i = 0; i < all.size(); ++i) {
      const auto size = world * columns[i].numel() * static_cast<std::int64_t>(columns[i].element_size());
      const auto part = bytes.narrow(0, at_byte, size).view(columns[i].scalar_type());
      all[i] = static_cast<std::int64_t>(i) == by_group ? part.view({columns[i].size(0), rows})
                                                        : part.view({rows, columns[i].size(1)});
      at_byte += size;
    }
    if (rows) comm_->all_gather_columns(kernel, columns, multicast_, bytes.size(0), by_group);
    ++gathers_;
    return all;
  }
  bool reduce_scatter(at::Tensor& local, const at::Tensor& global) override {
    validate(local);
    validate(global);
    if (global.size(0) != group_->world_size() * local.size(0))
      throw std::invalid_argument("DP row reduce-scatter needs world-size equal row slots");
    if (local.size(0) == 0) return false;
    const auto multicast = group_->custom_two_shot_pull_multicast(global);
    if (!multicast) {
      const auto nbytes = global.numel() * static_cast<std::int64_t>(global.element_size());
      if (!any_size_ || !comm_->has_multicast()) return false;
      // A whole prefill step: only rows with a local expert move. Without the
      // kernel NCCL's reduce-scatter is the faster one at these sizes.
      if (nbytes > kSparseMinBytes) {
        if (const auto by_ids = std::exchange(contributors_, {});
            by_ids.ids.defined() && by_ids.stage == global.data_ptr() && by_ids.ids.size(0) == local.size(0)) {
          comm_->reduce_scatter_sparse_by_ids(sparse_by_ids_, global, local, by_ids.ids, by_ids.experts_per_rank);
          ++reduce_scatters_;
          return true;
        }
        if (!sparse_ || nbytes + local.size(0) * 8 > comm_->max_pull_size()) return false;
        comm_->reduce_scatter_sparse(sparse_, global, local);
        ++reduce_scatters_;
        return true;
      }
      if (nbytes > comm_->max_pull_size()) return false;
      comm_->reduce_scatter_two_shot(reduce_scatter_, global, local, true, false);
      ++reduce_scatters_;
      return true;
    }
    comm_->reduce_scatter_two_shot(reduce_scatter_, global, local, *multicast);
    ++reduce_scatters_;
    return true;
  }
  at::Tensor stage(std::int64_t rows) override {
    const auto global = group_->world_size() * rows;
    const auto nbytes = global * width_ * static_cast<std::int64_t>(c10::elementSize(dtype_));
    if (!stage_ || !any_size_ || rows < 1 || !comm_->has_multicast() || nbytes > kSparseMinBytes ||
        nbytes > comm_->max_pull_size()) return {};
    const auto device = at::Device(at::kCUDA, static_cast<at::DeviceIndex>(group_->devices().front()));
    return at::for_blob(comm_->ring_stage(stage_, device, nbytes), {global, width_})
        .options(at::TensorOptions().dtype(dtype_)).target_device(device).make_tensor();
  }
  at::Tensor sparse_stage(std::int64_t rows, const at::Tensor& ids, std::int64_t experts_per_rank) override {
    contributors_ = {};
    const auto global = group_->world_size() * rows;
    const auto nbytes = global * width_ * static_cast<std::int64_t>(c10::elementSize(dtype_));
    if (!stage_ || !sparse_by_ids_ || !any_size_ || rows < 1 || experts_per_rank < 1 || !comm_->has_multicast() ||
        nbytes <= kSparseMinBytes || nbytes > comm_->max_pull_size() || ids.scalar_type() != at::kInt ||
        ids.dim() != 2 || ids.size(0) != rows) return {};
    const auto device = at::Device(at::kCUDA, static_cast<at::DeviceIndex>(group_->devices().front()));
    void* stage = comm_->ring_stage(stage_, device, nbytes);
    contributors_ = {ids.contiguous(), experts_per_rank, stage};
    return at::for_blob(stage, {global, width_}).options(at::TensorOptions().dtype(dtype_))
        .target_device(device).make_tensor();
  }
  bool ring_reduce_scatter(at::Tensor& local, const at::Tensor& global) override {
    if (local.size(0) > ring_rows_) return false;
    validate(local);
    validate(global);
    if (global.size(0) != group_->world_size() * local.size(0))
      throw std::invalid_argument("DP row reduce-scatter needs world-size equal row slots");
    if (local.size(0) == 0) return false;
    comm_->reduce_scatter_ring(ring_, global, local);
    ++ring_reduce_scatters_;
    return true;
  }
  at::Tensor ring_stage(std::int64_t rows) override {
    if (!ring_stage_ || rows < 1 || rows > ring_rows_) return {};
    const auto device = at::Device(at::kCUDA, static_cast<at::DeviceIndex>(group_->devices().front()));
    const auto global = group_->world_size() * rows;
    void* stage = comm_->ring_stage(ring_stage_, device,
                                    global * width_ * static_cast<std::int64_t>(c10::elementSize(dtype_)));
    return at::for_blob(stage, {global, width_}).options(at::TensorOptions().dtype(dtype_))
        .target_device(device).make_tensor();
  }
  bool accepts(const at::Tensor& x) const noexcept override {
    return x.defined() && x.is_cuda() && x.get_device() == group_->devices().front() &&
        x.scalar_type() == dtype_ && x.dim() == 2 && x.size(1) == width_ && x.is_contiguous();
  }
  std::uint64_t gathers() const noexcept override { return gathers_; }
  std::uint64_t reduce_scatters() const noexcept override { return reduce_scatters_; }
  std::uint64_t ring_reduce_scatters() const noexcept override { return ring_reduce_scatters_; }
  bool ring_order_verified() const noexcept override { return ring_rows_ > 0; }

 private:
  // Collective. NCCL chooses its ring from the machine's links, and a sum of
  // rounded adds depends on their order: the ring path is taken only when
  // this group's NCCL reduce-scatter returns the ring kernel's bytes on
  // every rank, for partials of mixed magnitude at one row per slot and at
  // the largest slot the path will carry (which uses every NCCL channel).
  void verify_ring_order(std::int64_t max_rows) {
    const auto world = group_->world_size();
    const auto row_bytes = world * width_ * static_cast<std::int64_t>(c10::elementSize(dtype_));
    const auto most = std::min({max_rows, allocation_.tensor.size(0) / world,
                                comm_->max_pull_size() / row_bytes});
    if (most < 1) return;
    const auto device = allocation_.tensor.device();
    auto generator = at::make_generator<at::CPUGeneratorImpl>(7919 + group_->rank());
    const auto options = at::TensorOptions().dtype(at::kFloat);
    const auto base = (at::randn({world, 1, width_}, generator, options) *
                       at::exp2(at::randint(-6, 7, {world, 1, width_}, generator, options)))
                          .to(device, dtype_);
    auto mismatches = at::zeros({1}, at::TensorOptions().dtype(at::kLong).device(device));
    for (const auto rows : {std::int64_t{1}, most}) {
      auto partials = allocation_.tensor.narrow(0, 0, world * rows);
      auto slot = partials.narrow(0, group_->rank() * rows, rows);
      partials.view({world, rows, width_}).copy_(base);
      auto expected = at::empty_like(slot);
      group_->reduce_scatter_tensor(expected, partials);
      comm_->reduce_scatter_ring(ring_, partials, slot);
      mismatches += slot.view(at::kShort).ne(expected.view(at::kShort)).sum();
    }
    group_->inplace_all_reduce(mismatches);
    if (mismatches.item<std::int64_t>() == 0) ring_rows_ = most;
  }
  void validate(const at::Tensor& x) const {
    if (!accepts(x))
      throw std::invalid_argument("invalid DP row transport tensor device/dtype/shape/strides");
  }
  std::shared_ptr<NcclGroup> group_;
  CustomAllReduceV2* comm_;
  void* gather_;
  void* reduce_scatter_;
  void* stage_;
  void* ring_;
  void* ring_stage_;
  void* sparse_;
  void* sparse_by_ids_;
  struct Contributors {
    at::Tensor ids;
    std::int64_t experts_per_rank = 0;
    const void* stage = nullptr;
  } contributors_;  // Of the staged return that comes next.
  std::int64_t ring_rows_ = 0;  // Largest verified slot; 0: ring path not taken.
  std::int64_t width_;
  at::ScalarType dtype_;
  std::shared_ptr<SymmetricMemoryGroup> symmetric_;
  SymmetricMemoryGroup::Allocation allocation_;
  std::int64_t multicast_ = 0;
  bool any_size_ = false;
  std::uint64_t gathers_ = 0, reduce_scatters_ = 0, ring_reduce_scatters_ = 0;
};
}  // namespace

bool DpRowTransport::packaged(const PackageKernels& kernels, int world_size) {
  bool gather = false, reduce_scatter = false;
  for (const auto& record : kernels.package()->manifest().artifacts()) {
    const auto match = [&](const char* key, const std::string& value) {
      const auto i = record.selectors.find(key);
      return i != record.selectors.end() && i->second == value;
    };
    if (!match("dtype", "bfloat16")) continue;
    gather |= match("operation_family", "nvlink_all_gather_pull") && match("num_unroll", "4");
    reduce_scatter |= match("operation_family", "dp_reduce_scatter") &&
        match("world_size", std::to_string(world_size));
  }
  return gather && reduce_scatter;
}

std::shared_ptr<DpRowTransport> DpRowTransport::make(std::shared_ptr<NcclGroup> group,
    const PackageKernels& kernels, std::int64_t width, at::ScalarType dtype, std::int64_t max_rows,
    bool reduce_scatter_any_size) {
  if (!group || group->world_size() < 2 || !group->process_rank_mode() || width <= 0 ||
      max_rows <= 0 || dtype != at::kBFloat16 || width * c10::elementSize(dtype) % 16)
    return nullptr;
  auto* comm = group->custom_all_reduce();
  // Decided from facts every rank shares (package, world size, plane
  // capability), so the collective allocation below runs on all or none.
  if (!comm || !comm->has_multicast() || !comm->has_pull_plane()) return nullptr;
  void* gather = nullptr;
  void* reduce_scatter = nullptr;
  void* stage = nullptr;
  void* ring = nullptr;
  void* ring_stage = nullptr;
  void* sparse = nullptr;
  void* sparse_by_ids = nullptr;
  for (const auto& record : kernels.package()->manifest().artifacts()) {
    auto match = [&](const char* key, const std::string& value) {
      const auto i = record.selectors.find(key);
      return i != record.selectors.end() && i->second == value;
    };
    if (!match("dtype", "bfloat16")) continue;
    if (match("operation_family", "nvlink_all_gather_pull") && match("num_unroll", "4")) {
      if (gather) throw std::runtime_error("ambiguous NVLink pull all-gather specialization");
      gather = reinterpret_cast<void*>(kernels.tvm_function(record.operation, "all_gather"));
    }
    if (match("operation_family", "dp_reduce_scatter") &&
        match("world_size", std::to_string(group->world_size()))) {
      if (reduce_scatter) throw std::runtime_error("ambiguous DP reduce-scatter specialization");
      reduce_scatter = reinterpret_cast<void*>(kernels.tvm_function(record.operation, "reduce_scatter"));
      stage = reinterpret_cast<void*>(kernels.tvm_function(record.operation, "stage"));
    }
    if (match("operation_family", "dp_sparse_reduce_scatter") &&
        match("world_size", std::to_string(group->world_size()))) {
      if (sparse) throw std::runtime_error("ambiguous DP sparse reduce-scatter specialization");
      sparse = reinterpret_cast<void*>(kernels.tvm_function(record.operation, "sparse_reduce_scatter"));
      sparse_by_ids = reinterpret_cast<void*>(kernels.tvm_function(record.operation, "sparse_reduce_scatter_by_ids"));
    }
    if (match("operation_family", "dp_ring_reduce_scatter") &&
        match("world_size", std::to_string(group->world_size()))) {
      if (ring) throw std::runtime_error("ambiguous DP ring reduce-scatter specialization");
      ring = reinterpret_cast<void*>(kernels.tvm_function(record.operation, "ring_reduce_scatter"));
      ring_stage = reinterpret_cast<void*>(kernels.tvm_function(record.operation, "ring_stage"));
    }
  }
  if (!gather || !reduce_scatter) return nullptr;
  auto transport = std::make_shared<NVLinkDpRowTransport>(std::move(group), gather, reduce_scatter, stage,
                                                          ring, ring_stage, sparse, sparse_by_ids, width, dtype, max_rows,
                                                          reduce_scatter_any_size);
  return transport;
}
}  // namespace qvac_grid
