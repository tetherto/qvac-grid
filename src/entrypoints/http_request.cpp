#include "qvac_grid/entrypoints/http_request.h"

#include <sys/socket.h>

namespace qvac_grid::http {

std::uint32_t parse_unsigned(std::string_view text, std::string_view label,
                             std::uint32_t maximum) {
  std::uint32_t value = 0;
  const auto [end, error] =
      std::from_chars(text.data(), text.data() + text.size(), value);
  if (error != std::errc{} || end != text.data() + text.size() ||
      value > maximum)
    throw std::invalid_argument(std::string(label) + " is invalid");
  return value;
}

std::string lower_ascii(std::string_view input) {
  std::string result(input);
  for (char &value : result)
    if (value >= 'A' && value <= 'Z')
      value += 'a' - 'A';
  return result;
}
Request receive_request(int socket, std::size_t maximum_body_bytes) {
  return parse_request(
      [socket](char *buffer, std::size_t size) { return ::recv(socket, buffer, size, 0); },
      maximum_body_bytes);
}

// The request in `buffered`, once complete; nullopt while more bytes are
// needed. `closed` (the peer finished sending, or stopped for the read
// timeout) makes an incomplete request fail as receive_request's would.
std::optional<Request> parse_buffered_request(std::string_view buffered, bool closed,
                                              std::size_t maximum_body_bytes) {
  std::size_t offset = 0;
  try {
    return parse_request(
        [&](char *buffer, std::size_t size) -> ssize_t {
          if (offset == buffered.size()) {
            if (closed)
              return 0;
            throw NeedMoreRequestData{};
          }
          const std::size_t count = std::min(size, buffered.size() - offset);
          std::memcpy(buffer, buffered.data() + offset, count);
          offset += count;
          return static_cast<ssize_t>(count);
        },
        maximum_body_bytes);
  } catch (const NeedMoreRequestData &) {
    return std::nullopt;
  }
}

// The full size of a buffered Content-Length request once its header is in;
// nullopt before that or for a chunked body (parse_buffered_request decides).
std::optional<std::size_t> buffered_request_size(std::string_view buffered) {
  const std::size_t header_end = buffered.find("\r\n\r\n");
  if (header_end == std::string_view::npos)
    return std::nullopt;
  const std::string header = lower_ascii(buffered.substr(0, header_end));
  if (header.find("\r\ntransfer-encoding:") != std::string::npos)
    return std::nullopt;
  const std::size_t field = header.find("\r\ncontent-length:");
  if (field == std::string::npos)
    return header_end + 4;
  std::size_t cursor = field + std::string_view("\r\ncontent-length:").size();
  while (cursor < header.size() && (header[cursor] == ' ' || header[cursor] == '\t'))
    ++cursor;
  std::size_t length = 0;
  const auto [end, error] =
      std::from_chars(header.data() + cursor, header.data() + header.size(), length);
  if (error != std::errc{} || length > std::numeric_limits<std::size_t>::max() - header_end - 4)
    return std::nullopt;
  return header_end + 4 + length;
}

} // namespace qvac_grid::http
