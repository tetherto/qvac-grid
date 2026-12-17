#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <map>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace qvac_grid {

struct TensorInfo {
  std::string dtype;
  std::vector<std::int64_t> shape;
  std::uint64_t begin = 0;
  std::uint64_t end = 0;

  [[nodiscard]] std::uint64_t size_bytes() const { return end - begin; }
  [[nodiscard]] std::uint64_t element_count() const;
};

class SafetensorsFile {
 public:
  explicit SafetensorsFile(const std::filesystem::path& path);
  ~SafetensorsFile();

  SafetensorsFile(const SafetensorsFile&) = delete;
  SafetensorsFile& operator=(const SafetensorsFile&) = delete;
  SafetensorsFile(SafetensorsFile&& other) noexcept;
  SafetensorsFile& operator=(SafetensorsFile&& other) noexcept;

  [[nodiscard]] const TensorInfo& tensor(std::string_view name) const;
  [[nodiscard]] std::span<const std::byte> data(std::string_view name) const;
  [[nodiscard]] const std::map<std::string, TensorInfo, std::less<>>& tensors()
      const {
    return tensors_;
  }

 private:
  void release() noexcept;

  std::filesystem::path path_;
  void* mapping_ = nullptr;
  std::size_t mapping_size_ = 0;
  std::size_t data_offset_ = 0;
  std::map<std::string, TensorInfo, std::less<>> tensors_;
};

}  // namespace qvac_grid
