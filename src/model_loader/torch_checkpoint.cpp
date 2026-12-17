#include "qvac_grid/model_loader/torch_checkpoint.h"

#include <c10/core/ScalarType.h>

#include <algorithm>
#include <cstddef>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace qvac_grid {
namespace {

at::ScalarType scalar_type(std::string_view dtype) {
  if (dtype == "BF16") {
    return at::kBFloat16;
  }
  if (dtype == "F16") {
    return at::kHalf;
  }
  if (dtype == "F32") {
    return at::kFloat;
  }
  if (dtype == "F64") {
    return at::kDouble;
  }
  if (dtype == "F8_E4M3") {
    return at::kFloat8_e4m3fn;
  }
  if (dtype == "F8_E5M2") {
    return at::kFloat8_e5m2;
  }
  if (dtype == "F8_E8M0") {
    return at::kFloat8_e8m0fnu;
  }
  if (dtype == "I8") {
    return at::kChar;
  }
  if (dtype == "U8") {
    return at::kByte;
  }
  if (dtype == "I16") {
    return at::kShort;
  }
  if (dtype == "I32") {
    return at::kInt;
  }
  if (dtype == "I64") {
    return at::kLong;
  }
  if (dtype == "BOOL") {
    return at::kBool;
  }
  throw std::runtime_error(
      "safetensors dtype is not supported by the LibTorch adapter: " +
      std::string(dtype));
}

at::Tensor mapped_view(const CheckpointTensor& source) {
  return at::from_blob(
      const_cast<std::byte*>(source.data.data()),
      source.info.shape,
      at::TensorOptions()
          .device(at::kCPU)
          .dtype(scalar_type(source.info.dtype)));
}

at::Tensor own_or_transfer(
    const at::Tensor& view,
    const at::Device& device) {
  if (device.is_cpu()) {
    return view.clone();
  }
  return view.contiguous().to(device);
}

}  // namespace

TorchCheckpoint::TorchCheckpoint(const std::filesystem::path& model_directory)
    : model_directory_(model_directory), checkpoint_(model_directory) {}

at::Tensor TorchCheckpoint::load(
    std::string_view name,
    const at::Device& device) {
  const CheckpointTensor source = checkpoint_.tensor(name);
  // Always return owning storage. GPU copies are synchronous with pageable mmap
  // input; CPU loads clone away from the read-only mapping.
  return own_or_transfer(mapped_view(source), device);
}

at::Tensor TorchCheckpoint::view(std::string_view name) {
  return mapped_view(checkpoint_.tensor(name));
}

TensorInfo TorchCheckpoint::tensor_info(std::string_view name) {
  return checkpoint_.tensor(name).info;
}

at::Tensor TorchCheckpoint::load_narrow(
    std::string_view name,
    std::int64_t dimension,
    std::int64_t start,
    std::int64_t length,
    const at::Device& device) {
  const CheckpointTensor source = checkpoint_.tensor(name);
  if (dimension < 0) {
    dimension += static_cast<std::int64_t>(source.info.shape.size());
  }
  if (dimension < 0 ||
      dimension >= static_cast<std::int64_t>(source.info.shape.size()) ||
      start < 0 || length <= 0 ||
      start > source.info.shape[dimension] - length) {
    throw std::out_of_range(
        "invalid checkpoint narrow for " + std::string(name));
  }
  return own_or_transfer(
      mapped_view(source).narrow(dimension, start, length), device);
}

at::Tensor TorchCheckpoint::load_narrows(
    std::string_view name,
    std::int64_t dimension,
    const std::vector<TensorNarrow>& ranges,
    const at::Device& device) {
  if (ranges.empty()) {
    throw std::invalid_argument(
        "checkpoint narrow gather requires at least one range");
  }
  const CheckpointTensor source = checkpoint_.tensor(name);
  if (dimension < 0) {
    dimension += static_cast<std::int64_t>(source.info.shape.size());
  }
  if (dimension < 0 ||
      dimension >= static_cast<std::int64_t>(source.info.shape.size())) {
    throw std::out_of_range(
        "invalid checkpoint gather dimension for " + std::string(name));
  }
  const at::Tensor view = mapped_view(source);
  std::vector<std::int64_t> output_shape = source.info.shape;
  output_shape[dimension] = 0;
  for (const TensorNarrow& range : ranges) {
    if (range.start < 0 || range.length <= 0 ||
        range.start > source.info.shape[dimension] - range.length) {
      throw std::out_of_range(
          "invalid checkpoint gather range for " + std::string(name));
    }
    output_shape[dimension] += range.length;
  }
  at::Tensor output = at::empty(
      output_shape,
      at::TensorOptions()
          .device(device)
          .dtype(scalar_type(source.info.dtype)));
  std::int64_t destination = 0;
  for (const TensorNarrow& range : ranges) {
    output.narrow(dimension, destination, range.length)
        .copy_(view.narrow(dimension, range.start, range.length));
    destination += range.length;
  }
  return output;
}

at::Tensor TorchCheckpoint::load_stack(
    const std::vector<std::string>& names,
    const at::Device& device,
    std::optional<at::ScalarType> output_type) {
  if (names.empty()) {
    throw std::invalid_argument(
        "checkpoint stack requires at least one tensor");
  }
  const CheckpointTensor first = checkpoint_.tensor(names.front());
  std::vector<std::int64_t> output_shape;
  output_shape.reserve(first.info.shape.size() + 1);
  output_shape.push_back(static_cast<std::int64_t>(names.size()));
  output_shape.insert(
      output_shape.end(), first.info.shape.begin(), first.info.shape.end());
  const at::ScalarType type =
      output_type.value_or(scalar_type(first.info.dtype));
  at::Tensor output = at::empty(
      output_shape,
      at::TensorOptions()
          .device(device)
          .dtype(type));
  output.select(0, 0).copy_(mapped_view(first));
  for (std::size_t index = 1; index < names.size(); ++index) {
    const CheckpointTensor source = checkpoint_.tensor(names[index]);
    if (source.info.shape != first.info.shape ||
        source.info.dtype != first.info.dtype) {
      throw std::invalid_argument(
          "incompatible tensor in checkpoint stack: " + names[index]);
    }
    output.select(0, static_cast<std::int64_t>(index))
        .copy_(mapped_view(source));
  }
  return output;
}

at::Tensor TorchCheckpoint::load_row(
    std::string_view name,
    std::int64_t row,
    const at::Device& device) {
  const CheckpointTensor source = checkpoint_.tensor(name);
  if (source.info.shape.size() < 2 || row < 0 ||
      row >= source.info.shape.front()) {
    throw std::out_of_range("invalid safetensors row for " + std::string(name));
  }
  std::vector<std::int64_t> row_shape(
      source.info.shape.begin() + 1, source.info.shape.end());
  std::int64_t row_elements = 1;
  for (const std::int64_t extent : row_shape) row_elements *= extent;
  const std::uint64_t elements = source.info.element_count();
  if (elements == 0 || source.data.size() % elements != 0) {
    throw std::runtime_error("invalid safetensors storage for " + std::string(name));
  }
  const std::size_t element_bytes = source.data.size() / elements;
  const std::size_t row_bytes = row_elements * element_bytes;
  const std::size_t offset = static_cast<std::size_t>(row) * row_bytes;
  at::Tensor view = at::from_blob(
      const_cast<std::byte*>(source.data.data() + offset),
      row_shape,
      at::TensorOptions().device(at::kCPU).dtype(scalar_type(source.info.dtype)));
  return device.is_cpu() ? view.clone() : view.to(device);
}

at::Tensor TorchCheckpoint::load_rows(
    const std::vector<std::string>& names,
    const std::vector<std::int64_t>& rows,
    const at::Device& device) {
  if (names.empty() || names.size() != rows.size()) {
    throw std::invalid_argument("checkpoint row gather requires matching inputs");
  }
  const CheckpointTensor first = checkpoint_.tensor(names.front());
  if (first.info.shape.size() < 2) {
    throw std::invalid_argument("checkpoint row gather requires matrix tensors");
  }
  std::vector<std::int64_t> row_shape(
      first.info.shape.begin() + 1, first.info.shape.end());
  std::int64_t row_elements = 1;
  for (const std::int64_t extent : row_shape) row_elements *= extent;
  if (row_elements <= 0 || first.info.element_count() == 0 ||
      first.data.size() % first.info.element_count() != 0) {
    throw std::runtime_error("invalid first tensor in checkpoint row gather");
  }
  const std::size_t element_bytes =
      first.data.size() / first.info.element_count();
  const std::size_t row_bytes =
      static_cast<std::size_t>(row_elements) * element_bytes;
  std::vector<std::int64_t> output_shape;
  output_shape.reserve(row_shape.size() + 1);
  output_shape.push_back(static_cast<std::int64_t>(rows.size()));
  output_shape.insert(output_shape.end(), row_shape.begin(), row_shape.end());
  at::Tensor host = at::empty(
      output_shape,
      at::TensorOptions()
          .device(at::kCPU)
          .dtype(scalar_type(first.info.dtype))
          .pinned_memory(device.is_cuda()));
  std::byte* destination = static_cast<std::byte*>(host.data_ptr());
  for (std::size_t index = 0; index < rows.size(); ++index) {
    const CheckpointTensor source = checkpoint_.tensor(names[index]);
    if (source.info.dtype != first.info.dtype ||
        source.info.shape.size() != first.info.shape.size() ||
        !std::equal(
            source.info.shape.begin() + 1,
            source.info.shape.end(),
            row_shape.begin(),
            row_shape.end()) ||
        rows[index] < 0 || rows[index] >= source.info.shape.front() ||
        source.info.element_count() == 0 ||
        source.data.size() / source.info.element_count() != element_bytes) {
      throw std::invalid_argument("incompatible tensor in checkpoint row gather");
    }
    const std::size_t source_offset =
        static_cast<std::size_t>(rows[index]) * row_bytes;
    std::memcpy(
        destination + index * row_bytes,
        source.data.data() + source_offset,
        row_bytes);
  }
  return device.is_cpu() ? host : host.to(device, true, true);
}

at::Tensor TorchCheckpoint::allocate_pinned_concatenated_rows(
    const std::vector<std::string> &names, std::string cache_key,
    std::int64_t row_start, std::int64_t row_count) {
  if (names.empty() || cache_key.empty() || row_start < 0 || row_count < -1)
    throw std::invalid_argument("invalid pinned checkpoint storage request");
  cache_key +=
      ":" + std::to_string(row_start) + ":" + std::to_string(row_count);
  if (const auto found = pinned_tables_.find(cache_key);
      found != pinned_tables_.end())
    return found->second;
  const auto first = tensor_info(names.front());
  if (first.shape.size() != 2 || first.shape[1] <= 0)
    throw std::invalid_argument("pinned checkpoint storage requires matrices");
  std::int64_t rows = 0;
  for (const auto &name : names) {
    const auto info = tensor_info(name);
    if (info.dtype != first.dtype || info.shape.size() != 2 ||
        info.shape[0] <= 0 || info.shape[1] != first.shape[1])
      throw std::invalid_argument("incompatible pinned checkpoint storage: " +
                                  name);
    rows += info.shape[0];
  }
  if (row_count == -1)
    row_count = rows - row_start;
  if (row_start >= rows || row_count <= 0 || row_count > rows - row_start)
    throw std::invalid_argument("pinned checkpoint row range is out of bounds");
  auto table = at::empty({row_count, first.shape[1]},
                         at::TensorOptions()
                             .device(at::kCPU)
                             .dtype(scalar_type(first.dtype))
                             .pinned_memory(true));
  return pinned_tables_.emplace(std::move(cache_key), std::move(table))
      .first->second;
}

at::Tensor TorchCheckpoint::load_pinned_concatenated_rows(
    const std::vector<std::string>& names, std::string cache_key,
    std::int64_t row_start, std::int64_t row_count) {
  if (names.empty() || cache_key.empty() || row_start < 0 || row_count < -1) {
    throw std::invalid_argument(
        "pinned checkpoint table requires names, a cache key and a valid row range");
  }
  const auto storage_key = cache_key;
  const auto requested_row_count = row_count;
  cache_key += ":" + std::to_string(row_start) + ":" + std::to_string(row_count);
  if (const auto found = pinned_tables_.find(cache_key);
      found != pinned_tables_.end() &&
      loaded_pinned_tables_.contains(cache_key)) {
    return found->second;
  }
  const CheckpointTensor first = checkpoint_.tensor(names.front());
  if (first.info.shape.size() != 2 || first.info.element_count() == 0 ||
      first.data.size() % first.info.element_count() != 0) {
    throw std::invalid_argument(
        "pinned checkpoint table requires row-sharded matrices");
  }
  const std::int64_t columns = first.info.shape[1];
  const std::size_t element_bytes =
      first.data.size() / first.info.element_count();
  std::int64_t total_rows = 0;
  std::vector<CheckpointTensor> sources;
  sources.reserve(names.size());
  for (const std::string& name : names) {
    CheckpointTensor source = checkpoint_.tensor(name);
    if (source.info.dtype != first.info.dtype || source.info.shape.size() != 2 ||
        source.info.shape[1] != columns || source.info.element_count() == 0 ||
        source.data.size() / source.info.element_count() != element_bytes) {
      throw std::invalid_argument(
          "incompatible tensor in pinned checkpoint table: " + name);
    }
    total_rows += source.info.shape[0];
    sources.push_back(source);
  }
  if (row_count == -1) row_count = total_rows - row_start;
  if (row_start >= total_rows || row_count <= 0 ||
      row_count > total_rows - row_start) {
    throw std::invalid_argument("pinned checkpoint row range is out of bounds");
  }
  at::Tensor table = allocate_pinned_concatenated_rows(
      names, storage_key, row_start, requested_row_count);
  std::byte* destination = static_cast<std::byte*>(table.data_ptr());
  const std::size_t row_bytes = static_cast<std::size_t>(columns) * element_bytes;
  std::int64_t source_start = 0;
  for (const CheckpointTensor& source : sources) {
    const auto source_end = source_start + source.info.shape[0];
    const auto begin = std::max(source_start, row_start);
    const auto end = std::min(source_end, row_start + row_count);
    if (begin < end) {
      std::memcpy(destination + (begin - row_start) * row_bytes,
                  source.data.data() + (begin - source_start) * row_bytes,
                  (end - begin) * row_bytes);
    }
    source_start = source_end;
  }
  loaded_pinned_tables_.insert(cache_key);
  auto [inserted, unused] =
      pinned_tables_.emplace(std::move(cache_key), std::move(table));
  (void)unused;
  return inserted->second;
}

std::size_t TorchCheckpoint::mapped_shard_count() const {
  return checkpoint_.mapped_shard_count();
}

}  // namespace qvac_grid
