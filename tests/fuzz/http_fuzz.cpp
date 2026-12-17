#include "qvac_grid/entrypoints/http_request.h"
#include <cstdlib>

extern "C" int LLVMFuzzerTestOneInput(const std::uint8_t* data, std::size_t size) {
  if (size == 0) return 0;
  // Control byte selects read fragmentation; the remaining bytes are raw HTTP.
  const std::size_t width = 1 + data[0];
  const std::string_view input(reinterpret_cast<const char*>(data + 1), size - 1);
  try {
    std::size_t offset = 0;
    const auto request = qvac_grid::http::parse_request(
      [&](char* dst, std::size_t capacity) -> ssize_t {
        const auto count = std::min({width, capacity, input.size() - offset});
        std::memcpy(dst, input.data() + offset, count); offset += count;
        return static_cast<ssize_t>(count);
      }, 4096);
    if (request.body.size() > 4096) std::abort();
    // A second call exercises the production buffered-input entry point.
    (void)qvac_grid::http::parse_buffered_request(input, false, 4096);
  } catch (const std::invalid_argument&) {
  } catch (const std::runtime_error&) {
  }
  (void)qvac_grid::http::buffered_request_size(input);
  return 0;
}
