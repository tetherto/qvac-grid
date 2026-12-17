#include "qvac_grid/model_loader/safetensors.h"

#include "qvac_grid/utils/json.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cerrno>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <utility>

namespace qvac_grid {
namespace {

std::uint64_t read_u64_le(const std::byte* bytes) {
  std::uint64_t result = 0;
  for (unsigned int index = 0; index < 8; ++index) {
    result |= static_cast<std::uint64_t>(
                  std::to_integer<unsigned char>(bytes[index]))
              << (8U * index);
  }
  return result;
}

std::uint64_t as_u64(const json::Value& value, std::string_view label) {
  const std::int64_t integer = value.integer();
  if (integer < 0) {
    throw std::runtime_error(std::string(label) + " must be non-negative");
  }
  return static_cast<std::uint64_t>(integer);
}

std::uint64_t dtype_size(std::string_view dtype) {
  if (dtype == "BOOL" || dtype == "U8" || dtype == "I8" ||
      dtype == "F8_E4M3" || dtype == "F8_E5M2" || dtype == "F8_E8M0") {
    return 1;
  }
  if (dtype == "U16" || dtype == "I16" || dtype == "F16" ||
      dtype == "BF16") {
    return 2;
  }
  if (dtype == "U32" || dtype == "I32" || dtype == "F32") {
    return 4;
  }
  if (dtype == "U64" || dtype == "I64" || dtype == "F64") {
    return 8;
  }
  throw std::runtime_error("Unsupported safetensors dtype: " +
                           std::string(dtype));
}

}  // namespace

std::uint64_t TensorInfo::element_count() const {
  std::uint64_t count = 1;
  for (const std::int64_t dimension : shape) {
    if (dimension < 0 ||
        (dimension != 0 &&
         count > std::numeric_limits<std::uint64_t>::max() /
                     static_cast<std::uint64_t>(dimension))) {
      throw std::runtime_error("Invalid or overflowing tensor shape");
    }
    count *= static_cast<std::uint64_t>(dimension);
  }
  return count;
}

SafetensorsFile::SafetensorsFile(const std::filesystem::path& path) : path_(path) {
  const int descriptor = open(path.c_str(), O_RDONLY | O_CLOEXEC);
  if (descriptor < 0) {
    throw std::runtime_error("Could not open " + path.string() + ": " +
                             std::strerror(errno));
  }

  struct stat status {};
  if (fstat(descriptor, &status) != 0) {
    const int saved_errno = errno;
    close(descriptor);
    throw std::runtime_error("Could not stat " + path.string() + ": " +
                             std::strerror(saved_errno));
  }
  if (status.st_size < 10) {
    close(descriptor);
    throw std::runtime_error("Safetensors file is too small: " + path.string());
  }
  mapping_size_ = static_cast<std::size_t>(status.st_size);
  mapping_ = mmap(nullptr, mapping_size_, PROT_READ, MAP_PRIVATE, descriptor, 0);
  const int saved_errno = errno;
  close(descriptor);
  if (mapping_ == MAP_FAILED) {
    mapping_ = nullptr;
    throw std::runtime_error("Could not mmap " + path.string() + ": " +
                             std::strerror(saved_errno));
  }

  try {
    const auto* bytes = static_cast<const std::byte*>(mapping_);
    const std::uint64_t header_size = read_u64_le(bytes);
    if (header_size < 2 ||
        header_size > static_cast<std::uint64_t>(mapping_size_ - 8)) {
      throw std::runtime_error("Invalid safetensors header size");
    }
    data_offset_ = 8 + static_cast<std::size_t>(header_size);
    const std::string_view header(
        reinterpret_cast<const char*>(bytes + 8),
        static_cast<std::size_t>(header_size));
    const json::Value root = json::parse(header);
    const std::uint64_t data_size = mapping_size_ - data_offset_;

    for (const auto& [name, value] : root.object()) {
      if (name == "__metadata__") {
        continue;
      }
      TensorInfo info;
      info.dtype = value.at("dtype").string();
      for (const json::Value& dimension : value.at("shape").array()) {
        info.shape.push_back(dimension.integer());
      }
      const auto& offsets = value.at("data_offsets").array();
      if (offsets.size() != 2) {
        throw std::runtime_error("Invalid data_offsets for tensor " + name);
      }
      info.begin = as_u64(offsets[0], "tensor start offset");
      info.end = as_u64(offsets[1], "tensor end offset");
      if (info.end < info.begin || info.end > data_size) {
        throw std::runtime_error("Tensor data range is outside the shard: " + name);
      }
      const std::uint64_t elements = info.element_count();
      const std::uint64_t element_size = dtype_size(info.dtype);
      if (elements > std::numeric_limits<std::uint64_t>::max() / element_size) {
        throw std::runtime_error("Tensor byte size overflows: " + name);
      }
      const std::uint64_t expected_size = elements * element_size;
      if (expected_size != info.size_bytes()) {
        throw std::runtime_error("Tensor byte size does not match shape and dtype: " +
                                 name);
      }
      tensors_.emplace(name, std::move(info));
    }
  } catch (...) {
    release();
    throw;
  }
}

SafetensorsFile::~SafetensorsFile() { release(); }

SafetensorsFile::SafetensorsFile(SafetensorsFile&& other) noexcept
    : path_(std::move(other.path_)),
      mapping_(std::exchange(other.mapping_, nullptr)),
      mapping_size_(std::exchange(other.mapping_size_, 0)),
      data_offset_(std::exchange(other.data_offset_, 0)),
      tensors_(std::move(other.tensors_)) {}

SafetensorsFile& SafetensorsFile::operator=(SafetensorsFile&& other) noexcept {
  if (this != &other) {
    release();
    path_ = std::move(other.path_);
    mapping_ = std::exchange(other.mapping_, nullptr);
    mapping_size_ = std::exchange(other.mapping_size_, 0);
    data_offset_ = std::exchange(other.data_offset_, 0);
    tensors_ = std::move(other.tensors_);
  }
  return *this;
}

const TensorInfo& SafetensorsFile::tensor(std::string_view name) const {
  const auto iterator = tensors_.find(name);
  if (iterator == tensors_.end()) {
    throw std::runtime_error("Tensor not found in " + path_.string() + ": " +
                             std::string(name));
  }
  return iterator->second;
}

std::span<const std::byte> SafetensorsFile::data(std::string_view name) const {
  const TensorInfo& info = tensor(name);
  const auto* bytes = static_cast<const std::byte*>(mapping_);
  return {bytes + data_offset_ + info.begin,
          static_cast<std::size_t>(info.size_bytes())};
}

void SafetensorsFile::release() noexcept {
  if (mapping_ != nullptr) {
    munmap(mapping_, mapping_size_);
    mapping_ = nullptr;
    mapping_size_ = 0;
    data_offset_ = 0;
  }
}

}  // namespace qvac_grid
