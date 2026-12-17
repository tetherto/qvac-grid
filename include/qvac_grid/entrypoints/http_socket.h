#pragma once

#include <cerrno>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <system_error>

namespace qvac_grid {

// Match asyncio/uvloop's TCP transport: SSE token delivery must not wait for
// Nagle coalescing plus the peer's delayed ACK timer.
inline void configure_http_tcp_socket(int socket) {
  const int enabled = 1;
  if (::setsockopt(socket, IPPROTO_TCP, TCP_NODELAY, &enabled, sizeof(enabled)) != 0)
    throw std::system_error(errno, std::generic_category(), "HTTP TCP_NODELAY");
  // A request may wait any time for its bytes; keepalive drops a peer that
  // vanished without closing (about two minutes: 60 s idle, 6 probes 10 s apart).
  if (::setsockopt(socket, SOL_SOCKET, SO_KEEPALIVE, &enabled, sizeof(enabled)) != 0)
    throw std::system_error(errno, std::generic_category(), "HTTP SO_KEEPALIVE");
#ifdef TCP_KEEPIDLE
  const int idle_seconds = 60, interval_seconds = 10, probes = 6;
  (void)::setsockopt(socket, IPPROTO_TCP, TCP_KEEPIDLE, &idle_seconds, sizeof(idle_seconds));
  (void)::setsockopt(socket, IPPROTO_TCP, TCP_KEEPINTVL, &interval_seconds, sizeof(interval_seconds));
  (void)::setsockopt(socket, IPPROTO_TCP, TCP_KEEPCNT, &probes, sizeof(probes));
#endif
}

}  // namespace qvac_grid
