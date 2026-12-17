#pragma once

// HTTP framing shared by the serving process, CPU tests and fuzzers.
// No inference runtime, CUDA, sockets or model is needed to parse input bytes.
#include <algorithm>
#include <cerrno>
#include <charconv>
#include <cstdint>
#include <cstring>
#include <limits>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <sys/types.h>
#include <unordered_map>

namespace qvac_grid::http {
struct Request {
  // `query`: the request target after '?', without it.
  std::string method, path, query, body;
  std::unordered_map<std::string, std::string> headers;
};
std::uint32_t parse_unsigned(std::string_view text, std::string_view label,
                             std::uint32_t maximum);
std::string lower_ascii(std::string_view input);
Request receive_request(int socket, std::size_t maximum_body_bytes);
std::optional<Request> parse_buffered_request(std::string_view buffered, bool closed,
                                             std::size_t maximum_body_bytes);
std::optional<std::size_t> buffered_request_size(std::string_view buffered);

// The bytes of one request so far ran out before it was complete.
struct NeedMoreRequestData {};

// Parses one HTTP request from `read` (recv's contract: bytes read, 0 at end
// of stream, negative with errno on failure).
template <class Read>
Request parse_request(Read &&read, std::size_t maximum_body_bytes) {
  constexpr std::size_t kMaxHeader = 64 * 1024;
  std::string data;
  std::size_t header_end;
  char chunk[8192];
  while ((header_end = data.find("\r\n\r\n")) == std::string::npos) {
    const ssize_t count = read(chunk, sizeof(chunk));
    if (count < 0 && errno == EINTR)
      continue;
    if (count <= 0)
      throw std::runtime_error("Incomplete HTTP header");
    data.append(chunk, static_cast<std::size_t>(count));
    if (data.size() > kMaxHeader)
      throw std::runtime_error("HTTP header is too large");
  }
  const std::string_view header(data.data(), header_end);
  const std::size_t line_end = header.find("\r\n");
  std::istringstream line{std::string(header.substr(0, line_end))};
  Request request;
  std::string version;
  if (!(line >> request.method >> request.path >> version) ||
      version.rfind("HTTP/", 0) != 0)
    throw std::runtime_error("Malformed HTTP request line");
  if (const std::size_t query = request.path.find('?');
      query != std::string::npos) {
    request.query = request.path.substr(query + 1);
    request.path.resize(query);
  }
  std::size_t content_length = 0;
  std::size_t begin =
      line_end == std::string::npos ? header.size() : line_end + 2;
  while (begin < header.size()) {
    const std::size_t end = header.find("\r\n", begin);
    const auto current = header.substr(
        begin, (end == std::string::npos ? header.size() : end) - begin);
    const std::size_t colon = current.find(':');
    if (colon != std::string::npos &&
        lower_ascii(current.substr(0, colon)) == "content-length") {
      auto value = current.substr(colon + 1);
      while (!value.empty() && value.front() == ' ')
        value.remove_prefix(1);
      content_length = parse_unsigned(
          value, "Content-Length",
          static_cast<std::uint32_t>(std::min<std::size_t>(
              maximum_body_bytes,
              std::numeric_limits<std::uint32_t>::max())));
    }
    if (colon != std::string::npos) {
      std::string name = lower_ascii(current.substr(0, colon));
      auto value = current.substr(colon + 1);
      while (!value.empty() && (value.front() == ' ' || value.front() == '\t'))
        value.remove_prefix(1);
      request.headers[std::move(name)] = std::string(value);
    }
    if (end == std::string::npos)
      break;
    begin = end + 2;
  }
  const std::size_t body_begin = header_end + 4;
  const auto transfer = request.headers.find("transfer-encoding");
  const bool chunked =
      transfer != request.headers.end() &&
      lower_ascii(transfer->second).find("chunked") != std::string::npos;
  if (chunked && content_length != 0)
    throw std::runtime_error(
        "HTTP request cannot combine Content-Length and chunked encoding");
  if (chunked) {
    std::size_t cursor = body_begin;
    auto receive_more = [&] {
      const ssize_t count = read(chunk, sizeof(chunk));
      if (count < 0 && errno == EINTR)
        return;
      if (count <= 0)
        throw std::runtime_error("Incomplete chunked HTTP body");
      data.append(chunk, static_cast<std::size_t>(count));
    };
    for (;;) {
      std::size_t line = data.find("\r\n", cursor);
      while (line == std::string::npos) {
        receive_more();
        line = data.find("\r\n", cursor);
      }
      std::string_view size_text(data.data() + cursor, line - cursor);
      if (const auto semicolon = size_text.find(';');
          semicolon != std::string_view::npos)
        size_text = size_text.substr(0, semicolon);
      std::size_t chunk_size = 0;
      const auto [end, error] = std::from_chars(
          size_text.data(), size_text.data() + size_text.size(), chunk_size, 16);
      if (error != std::errc{} || end != size_text.data() + size_text.size())
        throw std::runtime_error("Malformed HTTP chunk size");
      cursor = line + 2;
      if (chunk_size == 0)
        break;
      if (chunk_size > maximum_body_bytes ||
          cursor > std::numeric_limits<std::size_t>::max() - chunk_size - 2)
        throw std::runtime_error("HTTP body is too large");
      while (data.size() < cursor + chunk_size + 2)
        receive_more();
      if (data.compare(cursor + chunk_size, 2, "\r\n") != 0)
        throw std::runtime_error("Malformed HTTP chunk terminator");
      if (request.body.size() + chunk_size > maximum_body_bytes)
        throw std::runtime_error("HTTP body is too large");
      request.body.append(data.data() + cursor, chunk_size);
      cursor += chunk_size + 2;
    }
    return request;
  }
  while (data.size() - body_begin < content_length) {
    const ssize_t count = read(chunk, sizeof(chunk));
    if (count < 0 && errno == EINTR)
      continue;
    if (count <= 0)
      throw std::runtime_error("Incomplete HTTP body");
    data.append(chunk, static_cast<std::size_t>(count));
    if (data.size() - body_begin > maximum_body_bytes)
      throw std::runtime_error("HTTP body is too large");
  }
  request.body.assign(data.data() + body_begin, content_length);
  return request;
}

} // namespace qvac_grid::http
