#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>
#include <string_view>

namespace qvac_grid {

// Explicit backends allow CPU tests to cover every available implementation.
// Auto selects once per process; unsupported explicit backends throw.
enum class Sha256Backend { Auto, Portable, ShaNi, Armv8 };
[[nodiscard]] bool sha256_backend_available(Sha256Backend backend) noexcept;

class Sha256 final {
 public:
  explicit Sha256(Sha256Backend backend = Sha256Backend::Auto);
  void update(const unsigned char* data, std::size_t size);
  void update(std::string_view bytes) {
    update(reinterpret_cast<const unsigned char*>(bytes.data()), bytes.size());
  }
  // Finishing a snapshot leaves the stream available for further updates.
  [[nodiscard]] std::string finish() const;
  [[nodiscard]] std::array<unsigned char, 32> digest() const;
 private:
  using Compress = void (*)(std::uint32_t*, const unsigned char*, std::size_t);
  Compress compress_;
  std::array<std::uint32_t, 8> state_{
      0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
      0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
  std::array<unsigned char, 64> pending_{};
  std::uint64_t bytes_ = 0;
  std::size_t pending_size_ = 0;
};

// Lowercase hex digests; files are streamed with bounded memory.
[[nodiscard]] std::string sha256_file(const std::filesystem::path& path);
[[nodiscard]] std::string sha256_hex(std::string_view bytes);

}  // namespace qvac_grid
