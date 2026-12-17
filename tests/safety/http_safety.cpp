#include "qvac_grid/entrypoints/http_request.h"
#include <iostream>
#include <vector>

using namespace qvac_grid::http;
namespace {
void require(bool ok, const char* why) { if (!ok) throw std::logic_error(why); }
Request fragmented(std::string_view input, std::size_t width, bool interrupt = false) {
  std::size_t at = 0;
  return parse_request([&](char* dst, std::size_t capacity) -> ssize_t {
    if (interrupt) { interrupt = false; errno = EINTR; return -1; }
    const auto count = std::min({width, capacity, input.size() - at});
    std::memcpy(dst, input.data() + at, count); at += count;
    return static_cast<ssize_t>(count);
  }, 1024);
}
}
int main() {
  try {
    const std::vector<std::string> requests = {
      "POST /generate?x=1 HTTP/1.1\r\nContent-Length: 2\r\nX-Test: abc\r\n\r\n{}",
      "POST /generate?x=1 HTTP/1.1\r\nTransfer-Encoding: chunked\r\nX-Test: abc\r\n\r\n1;ext=a\r\n{\r\n1\r\n}\r\n0\r\n\r\n"};
    for (const auto& wire : requests) {
      for (std::size_t width = 1; width <= wire.size(); ++width) {
        const auto request = fragmented(wire, width, true);
        require(request.method == "POST" && request.path == "/generate" &&
          request.query == "x=1" && request.body == "{}" &&
          request.headers.at("x-test") == "abc", "fragmented parse changed request");
      }
      require(!parse_buffered_request(wire.substr(0, wire.find("\r\n\r\n") + 3), false, 1024),
        "incomplete header must wait for more input");
      require(parse_buffered_request(wire, true, 1024)->body == "{}", "buffered body mismatch");
    }
    require(buffered_request_size(requests[0]) == requests[0].size(), "content length hint");
    require(!buffered_request_size(requests[1]), "chunked hint must stay unknown");
    for (const auto& wire : std::vector<std::string>{
      "broken\r\n\r\n", "GET / HTTP/1.1\r\nContent-Length: -1\r\n\r\n",
      "POST / HTTP/1.1\r\nContent-Length: 9999999999999\r\n\r\n",
      "POST / HTTP/1.1\r\nContent-Length: 2\r\n\r\n{",
      "POST / HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\nx\r\n",
      "POST / HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n2\r\n{}xx",
      "POST / HTTP/1.1\r\nContent-Length: 2\r\nTransfer-Encoding: chunked\r\n\r\n",
      std::string(65537, 'x')}) {
      bool rejected = false;
      try { (void)fragmented(wire, 1); }
      catch (const std::runtime_error&) { rejected = true; }
      catch (const std::invalid_argument&) { rejected = true; }
      require(rejected, "malformed framing was not rejected");
    }
    std::cout << "HTTP fixed/chunked framing, fragmentation, EINTR, EOF and limits pass\n";
  } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
