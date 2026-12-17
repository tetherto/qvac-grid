#pragma once

#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <fcntl.h>
#include <filesystem>
#include <memory>
#include <new>
#include <optional>
#include <sys/mman.h>
#include <sys/stat.h>
#include <system_error>
#include <unistd.h>
#include <utility>

namespace qvac_grid {

// How many requests the HTTP server has accepted but not yet handed to the
// scheduler, and when it last handed one over. A page shared by the server and
// the scheduler processes of its host; a scheduler uses it to tell a lone
// request from the first of a burst.
class IngressActivity {
public:
  using Clock = std::chrono::steady_clock;

  // One accepted request: counted until it is released or destroyed.
  class Pending {
  public:
    Pending() = default;
    explicit Pending(std::shared_ptr<IngressActivity> activity) : activity_(std::move(activity)) {
      if (activity_) activity_->page_->pending.fetch_add(1, std::memory_order_acq_rel);
    }
    Pending(Pending&& other) noexcept : activity_(std::move(other.activity_)) {}
    Pending& operator=(Pending&& other) noexcept {
      if (this != &other) {
        release();
        activity_ = std::move(other.activity_);
      }
      return *this;
    }
    ~Pending() { release(); }
    void release() noexcept {
      if (!activity_) return;
      // The time first: a reader that sees the lower count sees it too.
      activity_->page_->last_release_ns.store(
          Clock::now().time_since_epoch() / std::chrono::nanoseconds(1), std::memory_order_release);
      activity_->page_->pending.fetch_sub(1, std::memory_order_acq_rel);
      activity_.reset();
    }

  private:
    std::shared_ptr<IngressActivity> activity_;
  };

  [[nodiscard]] static std::shared_ptr<IngressActivity> create(const std::filesystem::path& path) {
    return map(path, O_RDWR | O_CREAT | O_EXCL | O_CLOEXEC);
  }
  // Null when the page does not exist: a scheduler on another host.
  [[nodiscard]] static std::shared_ptr<IngressActivity> open(const std::filesystem::path& path) {
    return map(path, O_RDWR | O_CLOEXEC);
  }
  ~IngressActivity() {
    (void)::munmap(page_, sizeof(Page));
    if (!owned_path_.empty()) (void)::unlink(owned_path_.c_str());
  }
  IngressActivity(const IngressActivity&) = delete;
  IngressActivity& operator=(const IngressActivity&) = delete;

  // Since when no request has been on its way: `now` while one still is.
  [[nodiscard]] Clock::time_point quiet_since(Clock::time_point now) const {
    if (page_->pending.load(std::memory_order_acquire) > 0) return now;
    return Clock::time_point(std::chrono::duration_cast<Clock::duration>(
        std::chrono::nanoseconds(page_->last_release_ns.load(std::memory_order_acquire))));
  }

private:
  struct Page {
    std::atomic<std::int64_t> pending{0};
    std::atomic<std::int64_t> last_release_ns{0};
  };
  static_assert(std::atomic<std::int64_t>::is_always_lock_free);

  IngressActivity(Page* page, std::filesystem::path owned_path)
      : page_(page), owned_path_(std::move(owned_path)) {}

  static std::shared_ptr<IngressActivity> map(const std::filesystem::path& path, int flags) {
    const bool creating = (flags & O_CREAT) != 0;
    const int descriptor = ::open(path.c_str(), flags, 0600);
    if (descriptor < 0) {
      if (!creating && errno == ENOENT) return nullptr;
      throw std::system_error(errno, std::generic_category(), "open ingress activity");
    }
    const auto fail = [&](const char* what) {
      const int error = errno;
      (void)::close(descriptor);
      if (creating) (void)::unlink(path.c_str());
      throw std::system_error(error, std::generic_category(), what);
    };
    // A new file reads as zeros, the page's initial state.
    if (creating && ::ftruncate(descriptor, sizeof(Page)) != 0) fail("size ingress activity");
    void* mapping = ::mmap(nullptr, sizeof(Page), PROT_READ | PROT_WRITE, MAP_SHARED, descriptor, 0);
    if (mapping == MAP_FAILED) fail("map ingress activity");
    (void)::close(descriptor);
    Page* page = creating ? ::new (mapping) Page : static_cast<Page*>(mapping);
    return std::shared_ptr<IngressActivity>(
        new IngressActivity(page, creating ? path : std::filesystem::path{}));
  }

  Page* page_;
  std::filesystem::path owned_path_;
};

}  // namespace qvac_grid
