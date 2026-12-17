// Exercise the production HTTP framing against a slow reader and a partial
// transport failure; no model or GPU is needed.
#define main qvac_grid_http_server_main
#include "../../src/entrypoints/http_server.cpp"
#undef main
using namespace qvac_grid::http;

namespace {
void check(bool ok, const char* message) {
  if (!ok) throw std::runtime_error(message);
}
void small_buffer(int fd) {
  int bytes = 1024;
  check(::setsockopt(fd, SOL_SOCKET, SO_SNDBUF, &bytes, sizeof(bytes)) == 0,
        "set send buffer");
}
}

int main() {
  int sockets[2];
  check(::socketpair(AF_UNIX, SOCK_STREAM, 0, sockets) == 0, "socketpair");
  small_buffer(sockets[0]);
  const timeval timeout{0, 20000};
  check(::setsockopt(sockets[0], SOL_SOCKET, SO_SNDTIMEO,
                    &timeout, sizeof(timeout)) == 0, "set send timeout");
  const std::string json = "{\"text\":\"" + std::string(256 * 1024, 'x') + "\"}";
  std::exception_ptr error;
  std::thread writer([&] {
    try {
      write_sse(sockets[0], json);
      finish_sse(sockets[0]);
    } catch (...) { error = std::current_exception(); }
    ::shutdown(sockets[0], SHUT_WR);
  });
  // The payload cannot fit in the small buffer; let SO_SNDTIMEO expire
  // before draining it, as a client doing JSON parsing/compression can do.
  std::this_thread::sleep_for(std::chrono::milliseconds(150));
  std::string received;
  char buffer[4096];
  for (;;) {
    const auto n = ::recv(sockets[1], buffer, sizeof(buffer), 0);
    if (n < 0 && errno == EINTR) continue;
    if (n <= 0) break;
    received.append(buffer, n);
  }
  writer.join();
  ::close(sockets[0]); ::close(sockets[1]);
  if (error) std::rethrow_exception(error);
  const std::string body = "data: " + json + "\n\n";
  std::ostringstream size;
  size << std::hex << body.size();
  check(received == size.str() + "\r\n" + body +
                       "\r\ne\r\ndata: [DONE]\n\n\r\n0\r\n\r\n",
        "backpressure corrupted or truncated the chunked SSE stream");

  check(::socketpair(AF_UNIX, SOCK_STREAM, 0, sockets) == 0, "socketpair");
  small_buffer(sockets[0]);
  check(::fcntl(sockets[0], F_SETFL, O_NONBLOCK) == 0, "nonblocking writer");
  sse_started = true; sse_finished = false; response_write_failed = false;
  shutdown_requested = 1;
  bool failed = false;
  try { write_sse(sockets[0], json); }
  catch (const std::runtime_error&) { failed = true; }
  shutdown_requested = 0;
  check(failed && response_write_failed, "partial write failure was not recorded");
  // Make the transport writable again. An error trailer must still not be
  // appended inside the preceding incomplete HTTP chunk.
  check(::fcntl(sockets[1], F_SETFL, O_NONBLOCK) == 0, "nonblocking reader");
  while (::recv(sockets[1], buffer, sizeof(buffer), 0) > 0) {}
  write_failure_response(sockets[0], {500, "Internal Server Error", "{}"}, "{}");
  pollfd reader{sockets[1], POLLIN, 0};
  check(::poll(&reader, 1, 50) == 0, "error trailer followed a partial write");
  ::close(sockets[0]); ::close(sockets[1]);
  response_write_failed = false; sse_started = false; sse_finished = false;
  std::cout << "HTTP backpressure framing passed\n";
}
