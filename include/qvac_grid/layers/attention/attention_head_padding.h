#pragma once

#include <ATen/ATen.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAGraphsC10Utils.h>
#include <stdexcept>

namespace qvac_grid {
// Forward metadata owns one zeroed buffer; layers overwrite only real heads.
// Captured storage cannot grow.
class AttentionHeadPadding {
 public:
  AttentionHeadPadding() = default;
  AttentionHeadPadding(AttentionHeadPadding&&) = default;
  AttentionHeadPadding& operator=(AttentionHeadPadding&&) = default;
  AttentionHeadPadding(const AttentionHeadPadding&) = delete;
  AttentionHeadPadding& operator=(const AttentionHeadPadding&) = delete;
  // Let a fused projection/rotary kernel write the real heads directly.
  // Padding is initialized once, outside capture.
  at::Tensor output(const at::Tensor& q, std::int64_t kernel_heads) {
    return output_rows(q,kernel_heads,q.size(0),0);
  }
  // output() for rows [start, start + q rows) of a parent batch of
  // parent_rows rows (two-batch children): the buffer is sized for the parent
  // and shared by the children, also when no head padding is needed.
  at::Tensor output_rows(const at::Tensor& q, std::int64_t kernel_heads,
                         std::int64_t parent_rows, std::int64_t start) {
    if(q.dim()!=3 || kernel_heads<q.size(1) || start<0 || start+q.size(0)>parent_rows)
      throw std::invalid_argument("invalid attention query head padding");
    if(kernel_heads==q.size(1) && start==0 && parent_rows==q.size(0))return q;
    c10::cuda::OptionalCUDAGuard device_guard;
    if(q.is_cuda())device_guard.set_device(q.device());
    const bool capturing=q.is_cuda() &&
        c10::cuda::currentStreamCaptureStatusMayInitCtx()!=c10::cuda::CaptureStatus::None;
    const bool resize=!buffer_.defined() || buffer_.size(0)<parent_rows ||
        buffer_.size(1)!=kernel_heads || buffer_.size(2)!=q.size(2) ||
        query_heads_!=q.size(1) ||
        buffer_.device()!=q.device() || buffer_.scalar_type()!=q.scalar_type();
    if(resize) {
      if(captured_ || capturing)
        throw std::runtime_error("attention query padding must be warmed before capture");
      buffer_=kernel_heads==q.size(1) ? at::empty({parent_rows,kernel_heads,q.size(2)},q.options())
                                      : at::zeros({parent_rows,kernel_heads,q.size(2)},q.options());
      query_heads_=q.size(1);
    }
    captured_|=capturing;
    return buffer_.narrow(0,start,q.size(0));
  }
  // The real heads of rows [0, rows) written through output_rows.
  at::Tensor rows(std::int64_t rows) const {
    if(!buffer_.defined() || buffer_.size(0)<rows)
      throw std::logic_error("attention query rows were not written");
    return buffer_.narrow(0,0,rows).narrow(1,0,query_heads_);
  }
  at::Tensor query(const at::Tensor& q, std::int64_t kernel_heads) {
    auto result=output(q,kernel_heads);
    auto real=result.narrow(1,0,q.size(1));
    if(real.data_ptr()!=q.data_ptr() || real.strides()!=q.strides())real.copy_(q);
    return result;
  }
  // Attention sinks are model parameters, padded once before graph warmup.
  static at::Tensor sink(const at::Tensor& value,std::int64_t kernel_heads) {
    if(value.dim()!=1 || kernel_heads<value.numel())
      throw std::invalid_argument("invalid attention sink head padding");
    return value.numel()==kernel_heads?value:
        at::constant_pad_nd(value,{0,kernel_heads-value.numel()},0);
  }
 private:
  at::Tensor buffer_;
  std::int64_t query_heads_{};
  bool captured_{};
};
}  // namespace qvac_grid
