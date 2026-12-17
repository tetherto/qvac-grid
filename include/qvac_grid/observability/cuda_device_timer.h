#pragma once

#include "qvac_grid/observability/device_timer.h"
#include <ATen/cuda/CUDAEvent.h>
#include <c10/cuda/CUDAStream.h>

namespace qvac_grid {
class CudaTimingInterval final : public TimingInterval {
public:
  explicit CudaTimingInterval(int device)
      : stream_(c10::cuda::getCurrentCUDAStream(device)),
        start_event_(cudaEventDefault), end_event_(cudaEventDefault) {
    start_event_.record(stream_);
  }
  void end() override { end_event_.record(stream_); ended_ = true; }
  bool is_complete() override {
    if (!completed_ && ended_) completed_ = end_event_.query();
    return completed_;
  }
  bool is_active() override {
    if (is_complete()) return false;
    if (!started_) started_ = start_event_.query();
    return started_;
  }
  double elapsed_seconds() const override { return start_event_.elapsed_time(end_event_) / 1000.; }
private:
  c10::cuda::CUDAStream stream_;
  at::cuda::CUDAEvent start_event_, end_event_;
  bool ended_ = false, started_ = false, completed_ = false;
};
} // namespace qvac_grid
