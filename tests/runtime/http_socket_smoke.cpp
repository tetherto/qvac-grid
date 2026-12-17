#include "qvac_grid/entrypoints/http_socket.h"

#include <iostream>
#include <stdexcept>
#include <unistd.h>

int main() {
  const int socket = ::socket(AF_INET, SOCK_STREAM, 0);
  if (socket < 0) {
    std::cerr << "TCP socket creation failed\n";
    return 1;
  }
  try {
    qvac_grid::configure_http_tcp_socket(socket);
    qvac_grid::configure_http_tcp_socket(socket);  // Idempotent.
    int enabled = 0;
    socklen_t size = sizeof(enabled);
    if (::getsockopt(socket, IPPROTO_TCP, TCP_NODELAY, &enabled, &size) != 0 ||
        enabled == 0)
      throw std::runtime_error("HTTP socket still coalesces token writes");
    enabled = 0;
    size = sizeof(enabled);
    if (::getsockopt(socket, SOL_SOCKET, SO_KEEPALIVE, &enabled, &size) != 0 ||
        enabled == 0)
      throw std::runtime_error("HTTP socket would never drop a vanished peer");
#ifdef TCP_KEEPIDLE
    int idle = 0;
    size = sizeof(idle);
    if (::getsockopt(socket, IPPROTO_TCP, TCP_KEEPIDLE, &idle, &size) != 0 || idle != 60)
      throw std::runtime_error("HTTP keepalive idle time is not 60 s");
#endif
    bool rejected = false;
    try {
      qvac_grid::configure_http_tcp_socket(-1);
    } catch (const std::system_error&) {
      rejected = true;
    }
    if (!rejected) throw std::runtime_error("socket configuration failure was hidden");
    ::close(socket);
    std::cout << "http_tcp_nodelay=pass keepalive=pass failure_reporting=pass\n";
    return 0;
  } catch (const std::exception& error) {
    ::close(socket);
    std::cerr << error.what() << '\n';
    return 1;
  }
}
