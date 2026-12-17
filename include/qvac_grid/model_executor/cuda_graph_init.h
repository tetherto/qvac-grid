#pragma once

#include "qvac_grid/model_executor/cuda_graph_runner.h"
#include "qvac_grid/model_executor/prefill_cuda_graph_runner.h"

#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <vector>

namespace qvac_grid {
class SpeculativeGraphInput;

// The inputs of CUDA graph capture: the resolved prefill token buckets and
// decode batch sizes and the model's graph inputs.
// ModelRunner::init_cuda_graphs builds, captures and owns the graph runners; a
// model supplies only stable inputs and forwards.
struct CudaGraphInit {
  struct Prefill {
    std::vector<std::int64_t> token_buckets;
    // The model's size-class boundaries (merge_prefill_size_class_boundaries):
    // captured as extra buckets so no live token count pads into another
    // kernel configuration.
    std::vector<std::int64_t> size_class_boundaries;
    // Bytes per token row of each tensor-parallel all-reduce the captured
    // forward runs over the bucket's rows (hidden size x element size).
    // ModelRunner limits padded replays to the size-invariant all-reduce
    // range (prefill_padded_replay_limit); empty leaves padding unlimited.
    std::vector<std::int64_t> all_reduce_row_bytes;
    std::int64_t max_capture_tokens = 0;
    bool supports_input_embeds = false;
    // The attention backend's prefill_cuda_graph_max_batch_size: requests one
    // replay of captured attention metadata can carry; unset is unbounded.
    std::optional<std::int64_t> max_batch_size;
    // Breakable prefill (configure_breakable): the graph pool and the runner
    // group's barrier run before each segment capture.
    bool breakable = false;
    c10::MempoolId_t breakable_pool{0, 0};
    std::function<void()> capture_barrier;
    PrefillCudaGraphModel* model = nullptr;
    // A model whose forward replays the breakable segments keeps a
    // non-owning view of the runner, bound before capture; optional.
    std::function<void(PrefillCudaGraphRunner&)> on_built;
  };
  struct Decode {
    ForwardMode forward_mode = ForwardMode::DECODE;
    std::int64_t token_width = 1;
    std::vector<std::int64_t> batch_sizes;
    bool supports_idle_verify = false;
    // One bucket's stable inputs and forward (CudaGraphBucket's model).
    std::function<std::unique_ptr<CudaGraphModel>(const DecodeGraphKey&)> make_model;
    // The global graph pool the model's speculative graphs share; a fresh
    // graph_pool_handle when unset.
    std::optional<c10::MempoolId_t> pool;
    // Around the whole capture (such as the runner's graph_capture); optional.
    std::function<void(const std::function<void()>&)> capture_scope;
    // A model that replays its buckets through local overlap steps keeps a
    // non-owning view of the runner, bound before capture; optional.
    std::function<void(CudaGraphRunner&)> on_built;
    // Captures one bucket; CudaGraphRunner::capture when unset.
    std::function<void(CudaGraphRunner&, std::int64_t batch_size)> capture_bucket;
    // Called after each bucket is captured (logging); optional.
    std::function<void(std::int64_t batch_size)> on_captured;
  };
  struct Verify {
    std::vector<std::int64_t> batch_sizes;
    std::int64_t token_width = 0;
    std::function<std::unique_ptr<SpeculativeGraphInput>(std::int64_t)> make_input;
  };
  std::optional<Prefill> prefill;
  std::optional<Decode> decode;
  std::optional<Verify> verify;
};

}  // namespace qvac_grid
