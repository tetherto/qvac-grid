#pragma once

#include <deque>
#include <cctype>
#include <functional>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>

namespace qvac_grid {
// Boolean environment gate, off by default: device timing is an opt-in
// diagnostic.
inline bool metrics_device_timer_enabled(const char* value) {
  if (!value) return false;
  std::string text(value);
  for (auto& c : text) c = std::tolower(static_cast<unsigned char>(c));
  if (text == "true" || text == "1" || text == "yes" || text == "y") return true;
  if (text != "false" && text != "0" && text != "no" && text != "n")
    std::cerr << "Invalid value for SGLANG_ENABLE_METRICS_DEVICE_TIMER: \"" << text
              << "\" is not a valid boolean value, using default \"False\"\n";
  return false;
}
// Device events, not host time or a synchronizing stopwatch. The interval
// factory also permits CPU replay of event readiness.
class TimingInterval {
public:
  virtual ~TimingInterval() = default;
  virtual void end() = 0;
  [[nodiscard]] virtual bool is_complete() = 0;
  [[nodiscard]] virtual bool is_active() = 0;
  [[nodiscard]] virtual double elapsed_seconds() const = 0;
};

class DeviceTimer {
public:
  using Factory = std::function<std::unique_ptr<TimingInterval>()>;
  using Reporter = std::function<void(const std::string&, double)>;
  DeviceTimer(Factory factory, Reporter reporter)
      : factory_(std::move(factory)), reporter_(std::move(reporter)) {}

  template<class Function>
  std::invoke_result_t<Function> wrap(std::string category, Function&& function) {
    if (in_wrap_) throw std::logic_error("DeviceTimer.wrap is not re-entrant");
    intervals_.push_back({factory_(), std::move(category)});
    in_wrap_ = true;
    // End an interval even when the forward throws. Do not catch a failure
    // from end/report and end twice.
    const auto invoke = [&]() -> std::invoke_result_t<Function> {
      try { return std::forward<Function>(function)(); }
      catch (...) { end(); throw; }
    };
    if constexpr (std::is_void_v<std::invoke_result_t<Function>>) {
      invoke();
      end();
    } else {
      auto result = invoke();
      end();
      return result;
    }
  }
  void report() {
    while (!intervals_.empty() && intervals_.front().interval->is_complete()) {
      auto ready = std::move(intervals_.front());
      intervals_.pop_front();
      reporter_(ready.category, ready.interval->elapsed_seconds());
    }
  }
  [[nodiscard]] bool is_active() {
    for (auto& entry : intervals_)
      if (entry.interval->is_active()) return true;
    return false;
  }
private:
  struct Entry { std::unique_ptr<TimingInterval> interval; std::string category; };
  void end() {
    in_wrap_ = false;
    intervals_.back().interval->end();
    report();
  }
  Factory factory_;
  Reporter reporter_;
  std::deque<Entry> intervals_;
  bool in_wrap_ = false;
};

template<class Function>
std::invoke_result_t<Function> device_timer_ctx(DeviceTimer* timer,
    std::string category, Function&& function) {
  if (timer) return timer->wrap(std::move(category), std::forward<Function>(function));
  return std::forward<Function>(function)();
}
} // namespace qvac_grid
