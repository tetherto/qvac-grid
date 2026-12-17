#include "qvac_grid/kernels/package_kernels.h"
#include "qvac_grid/distributed/nccl_group.h"
#include "qvac_grid/distributed/flashinfer_allreduce.h"
#include "qvac_grid/distributed/symmetric_memory.h"
#include "qvac_grid/distributed/symm_workspace.h"
#include "qvac_grid/distributed/torch_symm_mem.h"

#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime_api.h>

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

namespace qvac_grid {
namespace {

void check_nccl(ncclResult_t result, const char* operation) {
  if (result != ncclSuccess) {
    throw std::runtime_error(
        std::string(operation) + ": " + ncclGetErrorString(result));
  }
}

void check_cuda(cudaError_t result, const char* operation) {
  if (result != cudaSuccess) {
    throw std::runtime_error(
        std::string(operation) + ": " + cudaGetErrorString(result));
  }
}

ncclDataType_t nccl_type(at::ScalarType type) {
  switch (type) {
    case at::kFloat:
      return ncclFloat32;
    case at::kHalf:
      return ncclFloat16;
    case at::kBFloat16:
      return ncclBfloat16;
    case at::kInt:
      return ncclInt32;
    case at::kLong:
      return ncclInt64;
    case at::kByte:
      return ncclUint8;
    default:
      throw std::invalid_argument("tensor dtype is unsupported by NCCL group");
  }
}

void validate_collective_buffers(const at::Tensor& output, const at::Tensor& input,
                                 int device, std::int64_t output_factor,
                                 std::int64_t input_factor) {
  if (!input.defined() || !output.defined() || !input.is_cuda() || !output.is_cuda() ||
      input.device().index() != device || output.device() != input.device() ||
      !input.is_contiguous() || !output.is_contiguous() ||
      input.scalar_type() != output.scalar_type() ||
      output.numel() * output_factor != input.numel() * input_factor)
    throw std::invalid_argument("invalid output/input buffers for NCCL collective");
}

int parse_integer_environment(const char* name) {
  const char* value = std::getenv(name);
  if (value == nullptr || *value == '\0') {
    throw std::runtime_error(std::string("missing process-rank setting: ") +
                             name);
  }
  const long parsed = std::stol(value);
  if (parsed < 0 || parsed > std::numeric_limits<int>::max()) {
    throw std::runtime_error(std::string("invalid process-rank setting: ") +
                             name);
  }
  return static_cast<int>(parsed);
}

ncclUniqueId parse_unique_id() {
  const char* encoded = std::getenv("QVAC_GRID_NCCL_UNIQUE_ID");
  if (encoded == nullptr || std::strlen(encoded) != sizeof(ncclUniqueId) * 2) {
    throw std::runtime_error("invalid QVAC_GRID_NCCL_UNIQUE_ID");
  }
  ncclUniqueId result{};
  auto* bytes = reinterpret_cast<unsigned char*>(&result);
  auto nibble = [](char value) -> unsigned char {
    if (value >= '0' && value <= '9') return value - '0';
    if (value >= 'a' && value <= 'f') return value - 'a' + 10;
    if (value >= 'A' && value <= 'F') return value - 'A' + 10;
    throw std::runtime_error("invalid hexadecimal NCCL unique ID");
  };
  for (std::size_t index = 0; index < sizeof(ncclUniqueId); ++index) {
    bytes[index] = static_cast<unsigned char>(
        (nibble(encoded[index * 2]) << 4) | nibble(encoded[index * 2 + 1]));
  }
  return result;
}

}  // namespace

NcclGroup::NcclGroup(
    std::vector<int> devices,
    std::string flashinfer_module,
    std::shared_ptr<FlashinferAllreduceRendezvous> rendezvous,
    std::int64_t flashinfer_max_tokens,
    std::int64_t flashinfer_hidden_size,
    bool disable_custom_all_reduce)
    : devices_(std::move(devices)) {
  if (devices_.size() != 1 || devices_.front() < 0)
    throw std::invalid_argument("a TP group must own exactly one CUDA device per process");
  if (std::getenv("QVAC_GRID_TP_WORLD_SIZE")) {
    rank_ = parse_integer_environment("QVAC_GRID_TP_RANK");
    world_size_ = parse_integer_environment("QVAC_GRID_TP_WORLD_SIZE");
  } else {
    world_size_ = 1;
  }
  if (world_size_ < 1 || rank_ >= world_size_)
    throw std::invalid_argument("invalid process-rank NCCL topology");
  single_rank_mode_ = world_size_ == 1;
  if (single_rank_mode_) {
    flashinfer_module.clear();
  } else {
    communicators_.resize(1);
    check_cuda(cudaSetDevice(devices_.front()), "cudaSetDevice(NCCL rank)");
    const ncclUniqueId unique_id = parse_unique_id();
    check_nccl(ncclCommInitRank(&communicators_.front(), world_size_, unique_id, rank_),
               "ncclCommInitRank");
  }
#if defined(QVAC_GRID_ENABLE_FLASHINFER_GDN_AOT)
  if (disable_custom_all_reduce) flashinfer_module.clear();
  if (flashinfer_module == "runtime:trtllm_comm") {
    const char* manifest_path = std::getenv("QVAC_GRID_KERNEL_MANIFEST");
    if (!manifest_path || !*manifest_path)
      throw std::runtime_error("FlashInfer runtime collective requires QVAC_GRID_KERNEL_MANIFEST");
    const std::filesystem::path path(manifest_path);
    AotKernelPackage package(KernelManifest::from_file(path), path.parent_path());
    flashinfer_module = compile_flashinfer_module(package, devices_.front(), "trtllm_comm").path;
  }
  if (!flashinfer_module.empty()) {
    if (rendezvous == nullptr) {
      throw std::runtime_error(
          "process-rank FlashInfer all-reduce requires worker rendezvous");
    }
    flashinfer_allreduce_ = std::make_unique<FlashinferAllreduce>(
        std::move(flashinfer_module), devices_, flashinfer_max_tokens,
        flashinfer_hidden_size, rank_, world_size_, std::move(rendezvous));
  }
#else
  if (!disable_custom_all_reduce && !flashinfer_module.empty()) {
    throw std::runtime_error(
        "FlashInfer all-reduce requires the TVM-FFI-enabled native build");
  }
#endif
}

NcclGroup::NcclGroup(int device, std::int64_t rank, std::int64_t world_size,
                     const ncclUniqueId& unique_id, Connect connect)
    : devices_{device}, rank_(rank), world_size_(world_size),
      single_rank_mode_(world_size == 1) {
  if (device < 0 || world_size < 1 || world_size > std::numeric_limits<int>::max() ||
      rank < 0 || rank >= world_size)
    throw std::invalid_argument("invalid explicit NCCL process-group topology");
  if (single_rank_mode_) return;
  communicators_.resize(1, nullptr);
  if (connect == Connect::kFirstUse) {
    pending_unique_id_ = unique_id;
    return;
  }
  connect_subgroup(unique_id);
}

void NcclGroup::connect_subgroup(const ncclUniqueId& unique_id) {
  const c10::cuda::CUDAGuard guard(devices_.front());
  ncclComm_t handle = nullptr;
  const auto status = ncclCommInitRank(&handle,
      static_cast<int>(world_size_), unique_id, static_cast<int>(rank_));
  if (status != ncclSuccess) {
    if (handle) ncclCommAbort(handle);
    check_nccl(status, "ncclCommInitRank(subgroup)");
  }
  communicators_.front() = handle;
}

ncclComm_t NcclGroup::communicator() {
  if (pending_unique_id_) {
    if (shutdown_complete_) throw std::logic_error("NCCL group is shut down");
    cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
    check_cuda(cudaStreamIsCapturing(
                   c10::cuda::getCurrentCUDAStream(devices_.front()).stream(), &capture),
               "cudaStreamIsCapturing(NCCL connect)");
    if (capture != cudaStreamCaptureStatusNone)
      throw std::logic_error("a first-use NCCL group must connect (warmup_nccl) before CUDA-graph capture");
    connect_subgroup(*pending_unique_id_);
    pending_unique_id_.reset();
    // Connected: later exchanges use this group's own communicator.
    bytes_parent_.reset();
    bytes_parent_ranks_.clear();
  }
  return communicators_.front();
}

std::shared_ptr<NcclGroup> NcclGroup::create_process_group(
    int device, std::int64_t rank, std::int64_t world_size,
    const ncclUniqueId& unique_id, Connect connect) {
  return std::shared_ptr<NcclGroup>(new NcclGroup(device, rank, world_size, unique_id, connect));
}

NcclGroup::~NcclGroup() {
  const bool unwinding = std::uncaught_exceptions() != 0;
  // Never let communicator destruction precede CUDA-IPC mapping cleanup.
  flashinfer_allreduce_.reset();
  custom_all_reduce_.reset();
  torch_symm_mem_.reset();
  symmetric_workspaces_.reset();
  symmetric_memory_.reset();
  for (ncclComm_t handle : communicators_) {
    if (handle == nullptr) continue;
    // A capture failure can leave queued NCCL work that ncclCommDestroy waits
    // on forever. During exception unwinding, abort instead so the original
    // validation/capture error reaches the caller.
    if (unwinding)
      ncclCommAbort(handle);
    else
      ncclCommDestroy(handle);
  }
}

void NcclGroup::initialize_active_ranks() {
  if (active_ranks_.defined()) return;
  const c10::cuda::CUDAGuard guard(devices_.front());
  active_ranks_ = at::ones({world_size_},
      at::TensorOptions().device(at::kCUDA, devices_.front()).dtype(at::kInt));
  active_ranks_cpu_ = at::ones({world_size_}, at::TensorOptions().dtype(at::kInt));
}

void NcclGroup::warmup_nccl() {
  if (single_rank_mode_ || nccl_warmed_up_) return;
  const c10::cuda::CUDAGuard guard(devices_.front());
  const auto stream = c10::cuda::getStreamFromPool(false, devices_.front());
  const c10::cuda::CUDAStreamGuard stream_guard(stream);
  const auto data = at::zeros({1},
      at::TensorOptions().device(at::kCUDA, devices_.front()).dtype(at::kFloat));
  const auto comm = communicator();
  check_nccl(ncclAllReduce(data.data_ptr(), data.data_ptr(), 1, ncclFloat32,
                          ncclSum, comm, stream.stream()),
             "ncclAllReduce(warmup)");
  stream.synchronize();
  nccl_warmed_up_ = true;
}

void NcclGroup::shutdown() {
  if (shutdown_complete_) return;
  if (flashinfer_allreduce_) {
    flashinfer_allreduce_->shutdown();
    flashinfer_allreduce_.reset();
  }
  if (custom_all_reduce_) custom_all_reduce_->close();
  custom_all_reduce_.reset();
  torch_symm_mem_.reset();
  if (symmetric_workspaces_) symmetric_workspaces_->close();
  symmetric_workspaces_.reset();
  symmetric_memory_.reset();
  bytes_parent_.reset();
  bytes_parent_ranks_.clear();
  pending_unique_id_.reset();
  for (ncclComm_t& handle : communicators_) {
    if (handle == nullptr) continue;
    check_nccl(ncclCommDestroy(handle), "ncclCommDestroy");
    handle = nullptr;
  }
  shutdown_complete_ = true;
}

std::optional<bool> NcclGroup::custom_two_shot_pull_multicast(const at::Tensor& tensor) const {
  if (single_rank_mode_ || !custom_all_reduce_ || devices_.size() != 1 || !tensor.is_cuda() ||
      !tensor.is_contiguous() || tensor.device().index() != devices_.front())
    return std::nullopt;
  const std::vector<at::Tensor> tensors{tensor};
  const std::int64_t nbytes = tensor.numel() * tensor.element_size();
  const bool custom_first = nbytes >= custom_first_min_bytes_ && nbytes <= custom_first_max_bytes_;
  if (!custom_first) {
#if defined(QVAC_GRID_ENABLE_FLASHINFER_GDN_AOT)
    if (flashinfer_allreduce_ && flashinfer_allreduce_->can_run(tensors)) return std::nullopt;
#endif
  }
  if (!custom_all_reduce_->should_custom_ar(tensors)) return std::nullopt;
  return custom_all_reduce_->two_shot_pull_multicast(nbytes);
}

void NcclGroup::all_reduce_sum(std::vector<at::Tensor>& tensors) {
  if (tensors.size() != devices_.size()) {
    throw std::invalid_argument("one NCCL tensor is required per device");
  }
  // A one-rank group returns the input before inspecting its storage. No device
  // collective is needed, including for attention-TP1 and CPU-side boundary
  // contract evaluation.
  if (single_rank_mode_) return;
  const auto sizes = tensors.front().sizes();
  const at::ScalarType type = tensors.front().scalar_type();
  for (std::size_t rank = 0; rank < tensors.size(); ++rank) {
    const at::Tensor& tensor = tensors[rank];
    if (!tensor.is_cuda() || !tensor.is_contiguous() || tensor.sizes() != sizes ||
        tensor.scalar_type() != type || tensor.device().index() != devices_[rank]) {
      throw std::invalid_argument("invalid tensor in NCCL all-reduce group");
    }
  }
  // A package table may put the custom all-reduce first for a size range
  // where it is faster than FlashInfer's.
  const std::int64_t nbytes = tensors.front().numel() * tensors.front().element_size();
  const bool custom_first =
      nbytes >= custom_first_min_bytes_ && nbytes <= custom_first_max_bytes_;
  if (custom_first && custom_all_reduce_ && custom_all_reduce_->should_custom_ar(tensors)) {
    tensors = custom_all_reduce_->all_reduce(tensors);
    return;
  }
#if defined(QVAC_GRID_ENABLE_FLASHINFER_GDN_AOT)
  if (flashinfer_allreduce_ && flashinfer_allreduce_->can_run(tensors)) {
    tensors = flashinfer_allreduce_->all_reduce(tensors);
    return;
  }
#endif
  if (!custom_first && custom_all_reduce_ && custom_all_reduce_->should_custom_ar(tensors)) {
    tensors = custom_all_reduce_->all_reduce(tensors);
    return;
  }
  if (torch_symm_mem_ && tensors.size() == 1 &&
      torch_symm_mem_->should_torch_symm_mem_allreduce(tensors.front())) {
    tensors.front() = *torch_symm_mem_->all_reduce(tensors.front());
    return;
  }
  const auto comm = communicator();
  check_nccl(ncclGroupStart(), "ncclGroupStart");
  ncclResult_t first_error = ncclSuccess;
  for (std::size_t rank = 0; rank < tensors.size(); ++rank) {
    const at::Tensor& tensor = tensors[rank];
    check_cuda(cudaSetDevice(devices_[rank]), "cudaSetDevice(NCCL)");
    const auto stream = c10::cuda::getCurrentCUDAStream(devices_[rank]);
    const ncclResult_t result = ncclAllReduce(
        tensor.data_ptr(), tensor.data_ptr(), tensor.numel(), nccl_type(type),
        ncclSum, comm, stream.stream());
    if (result != ncclSuccess) {
      first_error = result;
      break;
    }
  }
  const ncclResult_t end_result = ncclGroupEnd();
  check_nccl(first_error, "ncclAllReduce");
  check_nccl(end_result, "ncclGroupEnd");
}

std::int64_t NcclGroup::size_invariant_all_reduce_bytes() const noexcept {
  if (single_rank_mode_) return std::numeric_limits<std::int64_t>::max();
  // The clipped layout is what should_custom_ar applies. Conservative: sizes
  // only FlashInfer's all-reduce takes (also rank-order fp32) do not count.
  return custom_all_reduce_
             ? custom_all_reduce_v2_size_invariant_bytes(custom_all_reduce_->layout().config)
             : 0;
}

bool NcclGroup::all_reduce_residual_rmsnorm(std::vector<at::Tensor>& hidden,
                                            std::vector<at::Tensor>& residual,
                                            const std::vector<at::Tensor>& gamma, double eps) {
  if (hidden.size() != devices_.size() || residual.size() != devices_.size() ||
      gamma.size() != devices_.size())
    throw std::invalid_argument("one hidden, residual and weight tensor is required per device");
  if (single_rank_mode_) return false;
#if defined(QVAC_GRID_ENABLE_FLASHINFER_GDN_AOT)
  if (!flashinfer_allreduce_ || !flashinfer_allreduce_->can_run(hidden)) return false;
  auto [norm_out, residual_out] =
      flashinfer_allreduce_->all_reduce_residual_rmsnorm(hidden, residual, gamma, eps);
  hidden = std::move(norm_out);
  residual = std::move(residual_out);
  return true;
#else
  (void)eps;
  return false;
#endif
}

void NcclGroup::all_reduce_min(std::vector<at::Tensor>& tensors) {
  if (tensors.size() != devices_.size()) {
    throw std::invalid_argument("one NCCL tensor is required per device");
  }
  const auto sizes = tensors.front().sizes();
  const at::ScalarType type = tensors.front().scalar_type();
  for (std::size_t rank = 0; rank < tensors.size(); ++rank) {
    const at::Tensor& tensor = tensors[rank];
    if (!tensor.is_cuda() || !tensor.is_contiguous() || tensor.sizes() != sizes ||
        tensor.scalar_type() != type || tensor.device().index() != devices_[rank]) {
      throw std::invalid_argument("invalid tensor in NCCL all-reduce group");
    }
  }
  if (single_rank_mode_) return;

  const auto comm = communicator();
  check_nccl(ncclGroupStart(), "ncclGroupStart");
  ncclResult_t first_error = ncclSuccess;
  for (std::size_t rank = 0; rank < tensors.size(); ++rank) {
    const at::Tensor& tensor = tensors[rank];
    check_cuda(cudaSetDevice(devices_[rank]), "cudaSetDevice(NCCL)");
    const auto stream = c10::cuda::getCurrentCUDAStream(devices_[rank]);
    const ncclResult_t result = ncclAllReduce(
        tensor.data_ptr(), tensor.data_ptr(), tensor.numel(), nccl_type(type),
        ncclMin, comm, stream.stream());
    if (result != ncclSuccess) {
      first_error = result;
      break;
    }
  }
  const ncclResult_t end_result = ncclGroupEnd();
  check_nccl(first_error, "ncclAllReduce");
  check_nccl(end_result, "ncclGroupEnd");
}

void NcclGroup::broadcast(at::Tensor &tensor, std::int64_t source) {
  if (source < 0 || source >= world_size_ || !tensor.is_cuda() ||
      !tensor.is_contiguous() || tensor.device().index() != devices_.front())
    throw std::invalid_argument("invalid NCCL broadcast tensor or source");
  if (single_rank_mode_) return;
  const c10::cuda::CUDAGuard guard(tensor.device());
  check_nccl(ncclBroadcast(tensor.data_ptr(), tensor.data_ptr(), tensor.numel(),
                          nccl_type(tensor.scalar_type()), static_cast<int>(source),
                          communicator(),
                          c10::cuda::getCurrentCUDAStream(devices_.front()).stream()),
             "ncclBroadcast");
}

at::Tensor NcclGroup::all_gather(const std::vector<at::Tensor>& tensors) {
  if (tensors.size() != 1)
    throw std::invalid_argument("one all-gather tensor is required per rank process");
  return all_gather(tensors.front());
}

void NcclGroup::all_gather_into_tensor(at::Tensor& output, const at::Tensor& input) {
  if (shutdown_complete_) throw std::logic_error("NCCL group is shut down");
  validate_collective_buffers(output, input, devices_.front(), 1, world_size_);
  const c10::cuda::CUDAGuard guard(input.device());
  if (single_rank_mode_) { output.copy_(input); return; }
  check_nccl(ncclAllGather(input.data_ptr(), output.data_ptr(), input.numel(),
      nccl_type(input.scalar_type()), communicator(),
      c10::cuda::getCurrentCUDAStream(devices_.front()).stream()), "ncclAllGather(into_tensor)");
}

void NcclGroup::all_gather_into_tensors(std::vector<at::Tensor>& output,
                                      const at::Tensor& input) {
  if (shutdown_complete_) throw std::logic_error("NCCL group is shut down");
  if (output.size() != static_cast<std::size_t>(world_size_) || !input.is_cuda() ||
      input.device().index() != devices_.front() || !input.is_contiguous())
    throw std::invalid_argument("all_gather_into_tensors requires one destination per rank and contiguous CUDA input");
  bool same_shape = true;
  for (const auto& tensor : output) {
    if (tensor.device() != input.device() || tensor.scalar_type() != input.scalar_type())
      throw std::invalid_argument("all_gather_into_tensors destinations differ in device or dtype");
    same_shape &= tensor.sizes() == input.sizes();
  }
  if (output[rank_].sizes() != input.sizes())
    throw std::invalid_argument("all_gather_into_tensors local destination differs from input shape");
  const c10::cuda::CUDAGuard guard(input.device());
  if (single_rank_mode_) { output.front().copy_(input); return; }
  if (same_shape) {
    auto gathered = at::empty({world_size_, input.numel()}, input.options());
    all_gather_into_tensor(gathered, input);
    for (std::int64_t rank = 0; rank < world_size_; ++rank)
      output[rank].copy_(gathered[rank].view(input.sizes()));
    return;
  }
  // c10d's unequal-size list all-gather uses one broadcast per source.
  // Contiguous staging also preserves the list API's strided destinations.
  std::vector<at::Tensor> buffers;
  buffers.reserve(output.size());
  for (std::int64_t rank = 0; rank < world_size_; ++rank)
    buffers.push_back(rank == rank_ ? input : at::empty(output[rank].sizes(), input.options()));
  const auto stream = c10::cuda::getCurrentCUDAStream(devices_.front()).stream();
  const auto datatype = nccl_type(input.scalar_type());
  const auto comm = communicator();
  check_nccl(ncclGroupStart(), "ncclGroupStart(all_gather_list)");
  ncclResult_t result = ncclSuccess;
  for (std::int64_t rank = 0; rank < world_size_; ++rank) {
    auto& buffer = buffers[rank];
    result = ncclBroadcast(buffer.data_ptr(), buffer.data_ptr(), buffer.numel(),
        datatype, static_cast<int>(rank), comm, stream);
    if (result != ncclSuccess) break;
  }
  const auto end_result = ncclGroupEnd();
  check_nccl(result, "ncclBroadcast(all_gather_list)");
  check_nccl(end_result, "ncclGroupEnd(all_gather_list)");
  for (std::int64_t rank = 0; rank < world_size_; ++rank) output[rank].copy_(buffers[rank]);
}

void NcclGroup::reduce_scatter_tensor(at::Tensor& output, const at::Tensor& input) {
  if (shutdown_complete_) throw std::logic_error("NCCL group is shut down");
  validate_collective_buffers(output, input, devices_.front(), world_size_, 1);
  const c10::cuda::CUDAGuard guard(input.device());
  if (single_rank_mode_) { output.copy_(input); return; }
  check_nccl(ncclReduceScatter(input.data_ptr(), output.data_ptr(), output.numel(),
      nccl_type(input.scalar_type()), ncclSum, communicator(),
      c10::cuda::getCurrentCUDAStream(devices_.front()).stream()), "ncclReduceScatter");
}

namespace {
std::int64_t row_elements(const at::Tensor& tensor) {
  std::int64_t elements = 1;
  for (const auto size : tensor.sizes().slice(1)) elements *= size;
  return elements;
}
std::int64_t total_rows(std::span<const std::int64_t> sizes) {
  std::int64_t total = 0;
  for (const auto size : sizes) {
    if (size < 0) throw std::invalid_argument("NCCL v-collective sizes must be nonnegative");
    total += size;
  }
  return total;
}
void validate_rows(const at::Tensor& output, const at::Tensor& input, int device) {
  if (!input.defined() || !output.defined() || !input.is_cuda() || input.dim() < 1 ||
      output.dim() != input.dim() || input.device().index() != device ||
      output.device() != input.device() || !input.is_contiguous() || !output.is_contiguous() ||
      input.scalar_type() != output.scalar_type() ||
      input.sizes().slice(1) != output.sizes().slice(1))
    throw std::invalid_argument("invalid output/input rows for an NCCL v-collective");
}
bool equal_sizes(std::span<const std::int64_t> sizes) {
  return std::all_of(sizes.begin(), sizes.end(), [&](auto size) { return size == sizes.front(); });
}
}  // namespace

void NcclGroup::all_gatherv(at::Tensor& output, const at::Tensor& input,
                            std::span<const std::int64_t> sizes) {
  if (shutdown_complete_) throw std::logic_error("NCCL group is shut down");
  validate_rows(output, input, devices_.front());
  if (static_cast<std::int64_t>(sizes.size()) != world_size_ || input.size(0) != sizes[rank_] ||
      output.size(0) != total_rows(sizes))
    throw std::invalid_argument("all_gatherv sizes do not match its buffers");
  const c10::cuda::CUDAGuard guard(input.device());
  if (single_rank_mode_) { output.copy_(input); return; }
  if (equal_sizes(sizes)) { all_gather_into_tensor(output, input); return; }
  const auto stream = c10::cuda::getCurrentCUDAStream(devices_.front()).stream();
  const auto datatype = nccl_type(input.scalar_type());
  const auto row = row_elements(input);
  const auto comm = communicator();
  check_nccl(ncclGroupStart(), "ncclGroupStart(all_gatherv)");
  ncclResult_t result = ncclSuccess;
  std::int64_t offset = 0;
  for (std::int64_t root = 0; root < world_size_ && result == ncclSuccess; ++root) {
    auto destination = output.narrow(0, offset, sizes[root]);
    result = ncclBroadcast(root == rank_ ? input.data_ptr() : destination.data_ptr(),
        destination.data_ptr(), sizes[root] * row, datatype, static_cast<int>(root),
        comm, stream);
    offset += sizes[root];
  }
  const auto end_result = ncclGroupEnd();
  check_nccl(result, "ncclBroadcast(all_gatherv)");
  check_nccl(end_result, "ncclGroupEnd(all_gatherv)");
}

void NcclGroup::reduce_scatterv(at::Tensor& output, const at::Tensor& input,
                                std::span<const std::int64_t> sizes) {
  if (shutdown_complete_) throw std::logic_error("NCCL group is shut down");
  validate_rows(output, input, devices_.front());
  if (static_cast<std::int64_t>(sizes.size()) != world_size_ || output.size(0) != sizes[rank_] ||
      input.size(0) != total_rows(sizes))
    throw std::invalid_argument("reduce_scatterv sizes do not match its buffers");
  const c10::cuda::CUDAGuard guard(input.device());
  if (single_rank_mode_) { output.copy_(input); return; }
  // Explicit sizes use one reduction per root, including equal sizes.
  const auto stream = c10::cuda::getCurrentCUDAStream(devices_.front()).stream();
  const auto datatype = nccl_type(input.scalar_type());
  const auto row = row_elements(input);
  const auto comm = communicator();
  check_nccl(ncclGroupStart(), "ncclGroupStart(reduce_scatterv)");
  ncclResult_t result = ncclSuccess;
  std::int64_t offset = 0;
  for (std::int64_t root = 0; root < world_size_ && result == ncclSuccess; ++root) {
    result = ncclReduce(input.narrow(0, offset, sizes[root]).data_ptr(), output.data_ptr(),
        sizes[root] * row, datatype, ncclSum, static_cast<int>(root), comm, stream);
    offset += sizes[root];
  }
  const auto end_result = ncclGroupEnd();
  check_nccl(result, "ncclReduce(reduce_scatterv)");
  check_nccl(end_result, "ncclGroupEnd(reduce_scatterv)");
}

void NcclGroup::all_to_all_single(at::Tensor& output, const at::Tensor& input,
                                  std::span<const std::int64_t> output_splits,
                                  std::span<const std::int64_t> input_splits) {
  if (shutdown_complete_) throw std::logic_error("NCCL group is shut down");
  validate_rows(output, input, devices_.front());
  if (static_cast<std::int64_t>(output_splits.size()) != world_size_ ||
      static_cast<std::int64_t>(input_splits.size()) != world_size_ ||
      output.size(0) != total_rows(output_splits) || input.size(0) != total_rows(input_splits))
    throw std::invalid_argument("all_to_all_single splits do not match its buffers");
  const c10::cuda::CUDAGuard guard(input.device());
  if (single_rank_mode_) { output.copy_(input); return; }
  const auto stream = c10::cuda::getCurrentCUDAStream(devices_.front()).stream();
  const auto datatype = nccl_type(input.scalar_type());
  const auto row = row_elements(input);
  const auto comm = communicator();
  check_nccl(ncclGroupStart(), "ncclGroupStart(all_to_all_single)");
  ncclResult_t result = ncclSuccess;
  std::int64_t send_offset = 0, receive_offset = 0;
  for (std::int64_t peer = 0; peer < world_size_ && result == ncclSuccess; ++peer) {
    result = ncclSend(input.narrow(0, send_offset, input_splits[peer]).data_ptr(),
        input_splits[peer] * row, datatype, static_cast<int>(peer), comm, stream);
    if (result == ncclSuccess)
      result = ncclRecv(output.narrow(0, receive_offset, output_splits[peer]).data_ptr(),
          output_splits[peer] * row, datatype, static_cast<int>(peer), comm, stream);
    send_offset += input_splits[peer];
    receive_offset += output_splits[peer];
  }
  const auto end_result = ncclGroupEnd();
  check_nccl(result, "ncclSend/ncclRecv(all_to_all_single)");
  check_nccl(end_result, "ncclGroupEnd(all_to_all_single)");
}

void NcclGroup::inplace_all_reduce(at::Tensor& tensor) {
  if (shutdown_complete_) throw std::logic_error("NCCL group is shut down");
  validate_collective_buffers(tensor, tensor, devices_.front(), 1, 1);
  const c10::cuda::CUDAGuard guard(tensor.device());
  if (single_rank_mode_) return;
  check_nccl(ncclAllReduce(tensor.data_ptr(), tensor.data_ptr(), tensor.numel(),
      nccl_type(tensor.scalar_type()), ncclSum, communicator(),
      c10::cuda::getCurrentCUDAStream(devices_.front()).stream()), "ncclAllReduce(in_place)");
}

at::Tensor NcclGroup::all_gather(const at::Tensor& tensor) {
  if (tensor.dim() < 1 || tensor.size(-1) == 0)
    throw std::invalid_argument("all_gather requires a nonempty last dimension");
  if (single_rank_mode_) {
    if (!tensor.is_cuda() || tensor.device().index() != devices_.front())
      throw std::invalid_argument("all_gather tensor is not on the rank device");
    return tensor.dim() == 1 ? tensor : tensor.contiguous();
  }
  if (!tensor.is_cuda() ||
      !tensor.is_contiguous() || tensor.device().index() != devices_.front()) {
    throw std::invalid_argument(
        "all_gather requires one contiguous process-rank CUDA tensor");
  }
  at::Tensor output = at::empty({world_size_ * tensor.numel()},
                                tensor.options());
  const auto stream = c10::cuda::getCurrentCUDAStream(devices_.front());
  check_nccl(ncclAllGather(tensor.data_ptr(), output.data_ptr(), tensor.numel(),
                          nccl_type(tensor.scalar_type()),
                          communicator(), stream.stream()),
             "ncclAllGather");
  auto shape = tensor.sizes().vec();
  if (tensor.dim() == 1) return output;
  const auto columns = tensor.size(-1);
  const auto rows = tensor.numel() / columns;
  shape.back() *= world_size_;
  return output.view({world_size_, rows, columns})
      .transpose(0, 1).contiguous().view(shape);
}

const std::vector<int>& NcclGroup::devices() const { return devices_; }

bool NcclGroup::flashinfer_allreduce_enabled() const {
  return flashinfer_allreduce_ != nullptr;
}

void NcclGroup::set_flashinfer_allreduce(
    std::string module, std::shared_ptr<FlashinferAllreduceRendezvous> rendezvous,
    std::int64_t max_tokens, std::int64_t hidden_size) {
  if (single_rank_mode_) return;
  if (rendezvous == nullptr)
    throw std::runtime_error("process-rank FlashInfer all-reduce requires worker rendezvous");
#if defined(QVAC_GRID_ENABLE_FLASHINFER_GDN_AOT)
  flashinfer_allreduce_ = std::make_unique<FlashinferAllreduce>(
      std::move(module), devices_, max_tokens, hidden_size, rank_, world_size_,
      std::move(rendezvous));
#else
  (void)module;
  (void)max_tokens;
  (void)hidden_size;
  throw std::runtime_error("FlashInfer all-reduce requires the TVM-FFI-enabled native build");
#endif
}

void NcclGroup::set_custom_all_reduce_first_bytes(std::int64_t min_bytes,
                                                  std::int64_t max_bytes) {
  if (min_bytes < 1 || max_bytes < min_bytes)
    throw std::invalid_argument("custom all-reduce first range needs 1 <= min <= max bytes");
  custom_first_min_bytes_ = min_bytes;
  custom_first_max_bytes_ = max_bytes;
}

void NcclGroup::set_flashinfer_allreduce_oneshot_max_comm_mib(double limit) {
#if defined(QVAC_GRID_ENABLE_FLASHINFER_GDN_AOT)
  if (flashinfer_allreduce_) {
    flashinfer_allreduce_->set_oneshot_max_comm_mib(limit);
    return;
  }
#else
  (void)limit;
#endif
  throw std::logic_error("this group has no FlashInfer all-reduce to tune");
}

void NcclGroup::set_custom_all_reduce(std::unique_ptr<CustomAllReduceV2> custom_all_reduce) {
  if (custom_all_reduce && (single_rank_mode_))
    throw std::invalid_argument("CustomAllReduceV2 requires distinct rank devices");
  custom_all_reduce_ = std::move(custom_all_reduce);
}

void NcclGroup::barrier() {
  if (single_rank_mode_) return;
  std::vector<at::Tensor> tokens;
  tokens.reserve(devices_.size());
  for (const int device : devices_)
    tokens.push_back(at::zeros({1}, at::TensorOptions()
                                        .device(at::kCUDA, device)
                                        .dtype(at::kInt)));
  all_reduce_min(tokens);
  for (const int device : devices_)
    c10::cuda::getCurrentCUDAStream(device).synchronize();
}

void NcclGroup::gather_bytes_through_parent(std::shared_ptr<NcclGroup> parent,
                                            std::vector<std::int64_t> parent_ranks) {
  if (!parent || parent.get() == this || !process_rank_mode() || !parent->process_rank_mode() ||
      parent->devices() != devices_ ||
      parent_ranks.size() != static_cast<std::size_t>(world_size_) ||
      parent_ranks.at(static_cast<std::size_t>(rank_)) != parent->rank())
    throw std::invalid_argument("a subgroup gathers through a parent that holds this rank");
  for (const auto rank : parent_ranks)
    if (rank < 0 || rank >= parent->world_size())
      throw std::invalid_argument("subgroup member outside its parent group");
  // A connected group exchanges on its own communicator.
  if (!pending_unique_id_) return;
  bytes_parent_ = std::move(parent);
  bytes_parent_ranks_ = std::move(parent_ranks);
}

std::vector<std::vector<std::uint8_t>> NcclGroup::all_gather_bytes(
    const std::vector<std::uint8_t>& bytes) {
  if (bytes_parent_) {
    const auto all = bytes_parent_->all_gather_bytes(bytes);
    std::vector<std::vector<std::uint8_t>> result;
    result.reserve(bytes_parent_ranks_.size());
    for (const auto rank : bytes_parent_ranks_)
      result.push_back(all.at(static_cast<std::size_t>(rank)));
    return result;
  }
  const at::Device device(at::kCUDA, devices_.front());
  const auto count = static_cast<std::int64_t>(bytes.size());
  at::Tensor local = at::empty({std::max<std::int64_t>(count, 1)},
                               at::TensorOptions().dtype(at::kByte));
  if (count > 0) std::memcpy(local.data_ptr(), bytes.data(), bytes.size());
  const at::Tensor gathered = all_gather(local.to(device)).cpu();
  std::vector<std::vector<std::uint8_t>> result(static_cast<std::size_t>(world_size_));
  const auto* data = gathered.data_ptr<std::uint8_t>();
  const std::int64_t stride = local.numel();
  for (std::int64_t rank = 0; rank < world_size_; ++rank)
    result[static_cast<std::size_t>(rank)].assign(data + rank * stride,
                                                  data + rank * stride + count);
  return result;
}

std::shared_ptr<SymmetricMemoryGroup> NcclGroup::symmetric_memory() {
  if (shutdown_complete_) throw std::logic_error("NCCL group is shut down");
  if (!symmetric_memory_) symmetric_memory_ = std::make_shared<SymmetricMemoryGroup>(*this);
  return symmetric_memory_;
}

std::shared_ptr<SymmetricWorkspaceRegistry> NcclGroup::symmetric_workspaces() {
  if (shutdown_complete_) throw std::logic_error("NCCL group is shut down");
  if (!symmetric_workspaces_)
    symmetric_workspaces_ = std::make_shared<SymmetricWorkspaceRegistry>(
        symmetric_memory(), [this](const std::vector<std::uint8_t>& bytes) {
          return all_gather_bytes(bytes);
        });
  return symmetric_workspaces_;
}

void NcclGroup::enable_torch_symm_mem() {
  if (single_rank_mode_) return;  // use_torch_symm_mem_all_reduce and world_size > 1
  torch_symm_mem_ =
      std::make_unique<TorchSymmMemCommunicator>(symmetric_memory(), devices_.front());
}

bool NcclGroup::torch_symm_mem_enabled() const noexcept {
  return torch_symm_mem_ != nullptr && !torch_symm_mem_->disabled();
}

std::uint64_t NcclGroup::torch_symm_mem_calls() const {
  return torch_symm_mem_ ? torch_symm_mem_->call_count() : 0;
}

std::uint64_t NcclGroup::custom_all_reduce_calls() const {
  return custom_all_reduce_ ? custom_all_reduce_->call_count() : 0;
}

void NcclGroup::finalize_symmetric_workspaces() {
  if (symmetric_workspaces_) symmetric_workspaces_->finalize();
}

CustomAllReduceV2::Capture NcclGroup::graph_capture() {
  finalize_symmetric_workspaces();
  return custom_all_reduce_ ? custom_all_reduce_->capture() : CustomAllReduceV2::Capture(nullptr);
}

ParallelGraphCapture::ParallelGraphCapture(std::initializer_list<NcclGroup*> groups) {
  std::vector<NcclGroup*> seen;
  captures_.reserve(groups.size());
  for (auto* group : groups) {
    if (!group || std::find(seen.begin(), seen.end(), group) != seen.end()) continue;
    seen.push_back(group);
    captures_.push_back(group->graph_capture());
  }
}

void ParallelGraphCapture::finish() {
  // Exit innermost first: the subgroups, then TP.
  for (auto capture = captures_.rbegin(); capture != captures_.rend(); ++capture)
    capture->finish();
}

std::uint64_t NcclGroup::flashinfer_allreduce_calls() const {
#if defined(QVAC_GRID_ENABLE_FLASHINFER_GDN_AOT)
  return flashinfer_allreduce_ ? flashinfer_allreduce_->call_count() : 0;
#else
  return 0;
#endif
}

}  // namespace qvac_grid
