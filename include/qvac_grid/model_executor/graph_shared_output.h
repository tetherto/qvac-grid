#pragma once

#include <ATen/ATen.h>

#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>

namespace qvac_grid {

// graph_shared_output.py GraphSharedOutput: a persistent (max_rows, vocab)
// FP32 logits buffer shared by the graph runners of a device. Each captured
// shape writes its logits into the leading rows (LogitsMetadata
// next_token_logits_buffer) instead of keeping its own output.
class GraphSharedOutput {
 public:
  GraphSharedOutput(at::Device device, std::int64_t max_rows)
      : device_(device), max_rows_(max_rows) {}

  // GraphSharedOutput.create_for_model_runner: the process shares one
  // instance per device while it holds enough rows; a runner needing more
  // replaces it.
  static std::shared_ptr<GraphSharedOutput> for_device(at::Device device,
                                                       std::int64_t max_rows) {
    if (max_rows <= 0) return nullptr;
    static std::mutex mutex;
    static std::map<std::string, std::shared_ptr<GraphSharedOutput>> shared;
    std::lock_guard lock(mutex);
    auto& entry = shared[device.str()];
    if (!entry || entry->max_rows_ < max_rows)
      entry = std::make_shared<GraphSharedOutput>(device, max_rows);
    return entry;
  }

  [[nodiscard]] std::int64_t max_rows() const noexcept { return max_rows_; }

  // get_logits_buffer: the leading `rows` of the vocabulary's buffer.
  [[nodiscard]] at::Tensor get_logits_buffer(std::int64_t vocab_size, std::int64_t rows) {
    if (rows > max_rows_)
      throw std::invalid_argument("shared logits buffer holds " + std::to_string(max_rows_) +
                                  " rows but caller needs " + std::to_string(rows) +
                                  " (vocab_size=" + std::to_string(vocab_size) + ")");
    auto& buffer = logits_buffers_[vocab_size];
    if (!buffer.defined())
      buffer = at::zeros({max_rows_, vocab_size},
                         at::TensorOptions().dtype(at::kFloat).device(device_));
    return buffer.narrow(0, 0, rows);
  }

 private:
  at::Device device_;
  std::int64_t max_rows_;
  std::map<std::int64_t, at::Tensor> logits_buffers_;
};

}  // namespace qvac_grid
