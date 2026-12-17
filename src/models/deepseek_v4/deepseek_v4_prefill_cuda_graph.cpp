#include "qvac_grid/models/deepseek_v4/deepseek_v4_executable_model.h"
#include "qvac_grid/model_executor/breakable_cuda_graph.h"
#include "qvac_grid/model_executor/forward_context.h"
#include "qvac_grid/distributed/nccl_group.h"
#include "qvac_grid/model_executor/prefill_cuda_graph_runner.h"

#include <stdexcept>
#include <utility>

namespace qvac_grid {

// Prefill graph capture for DeepseekV4ForCausalLM under the breakable backend:
// the shared runner calls back per bucket.
class DeepseekV4ExecutableModel::PrefillCapture final : public PrefillCudaGraphModel {
 public:
  explicit PrefillCapture(DeepseekV4ExecutableModel& model) : model_(model) {}
  void capture_prefill_shape(std::int64_t padded, std::int64_t live) override {
    model_.capture_prefill_shape(padded, live);
  }
  void finish_prefill_capture() override {}

 private:
  DeepseekV4ExecutableModel& model_;
};

namespace {
// Bucket rows: live rows first, padding rows zero (token 0 at position 0).
at::Tensor pad_rows(const at::Tensor& tensor, std::int64_t rows) {
  if (tensor.size(0) > rows)
    throw std::invalid_argument("DeepSeek prefill graph rows exceed the bucket");
  if (tensor.size(0) == rows) return tensor.contiguous();
  auto shape = tensor.sizes().vec();
  shape[0] = rows;
  auto out = at::zeros(shape, tensor.options());
  out.narrow(0, 0, tensor.size(0)).copy_(tensor);
  return out;
}
}  // namespace

void DeepseekV4ExecutableModel::release_cuda_graphs() {
  // The runner owns the breakable segments (ModelRunner::release_cuda_graphs).
  prefill_graph_runner_ = nullptr;
  prefill_live_ = {};
}

CudaGraphInit::Prefill DeepseekV4ExecutableModel::prefill_graph_init(
    ModelRunner& runner, const std::vector<std::int64_t>& buckets,
    std::int64_t max_capture_tokens) {
  if (prefill_runner_ || buckets.empty() || !model_ || !cache_ || dp_)
    throw std::invalid_argument(
        "DeepSeek V4 breakable prefill graphs require buckets, a bound pool and no attention DP");
  prefill_runner_ = &runner;
  prefill_capture_ = std::make_shared<PrefillCapture>(*this);
  CudaGraphInit::Prefill init;
  init.token_buckets = buckets;
  // The mHC prenorm split count and fused-boundary path follow the token
  // count: buckets at each class boundary keep padded rows exact.
  init.size_class_boundaries = model_->prefill_size_class_boundaries(buckets.back());
  // The attention (wo_b) and MoE all-reduces both reduce bf16 hidden rows.
  init.all_reduce_row_bytes = {model_->hidden_size() *
                               static_cast<std::int64_t>(c10::elementSize(at::kBFloat16))};
  init.max_capture_tokens = max_capture_tokens;
  init.breakable = true;
  init.capture_barrier = [&runner] { if (auto group = runner.group()) group->barrier(); };
  init.model = prefill_capture_.get();
  init.on_built = [this](PrefillCudaGraphRunner& graphs) { prefill_graph_runner_ = &graphs; };
  return init;
}

void DeepseekV4ExecutableModel::capture_prefill_shape(std::int64_t padded, std::int64_t live) {
  // One request on the permanent graph sink (row zero, every location zero),
  // as the decode buckets capture; its written length is reset around each
  // shape so every bucket captures a fresh prompt.
  auto sink = cache_->allocate_padding_request();
  if (!sink) throw std::runtime_error("DeepSeek prefill graph capture has no padding row");
  const std::vector<DeepseekV4RequestAllocation> requests{*sink};
  cache_->truncate(*sink, 0);
  const auto device = prefill_runner_->device();
  const auto ids = at::ones({live}, at::TensorOptions().device(device).dtype(at::kLong));
  const auto positions = at::arange(live, at::TensorOptions().device(device).dtype(at::kLong));
  requests_ = &requests;
  row_lengths_ = nullptr;
  num_prefill_reqs_ = 1;
  try {
    const ForwardContextScope context(ForwardContext{*prefill_runner_->attention_backend()});
    (void)run_prefill_graph(ids, positions, padded);
  } catch (...) {
    requests_ = nullptr;
    cache_->truncate(*sink, 0);
    throw;
  }
  requests_ = nullptr;
  cache_->truncate(*sink, 0);
}

DeepseekV4ModelOutput DeepseekV4ExecutableModel::run_prefill_graph(
    const at::Tensor& input_ids, const at::Tensor& positions, std::int64_t padded) {
  if (!prefill_graph_runner_ || padded <= 0 || dp_ || !requests_ || requests_->empty())
    throw std::logic_error("DeepSeek prefill graph requires a captured attention-TP extend");
  const auto tokens = input_ids.size(0);
  // Host planning before the replay (the attention backend's prefill
  // metadata). The breaks read these rows.
  prefill_live_ = {};
  prefill_live_.cache = cache_;
  prefill_live_.positions = positions;
  prefill_live_.tokens = tokens;
  if (row_lengths_ == nullptr) {
    if (requests_->size() != 1)
      throw std::invalid_argument("DeepSeek extend without row lengths is one request");
    prefill_live_.request = requests_->front();
    prefill_live_.metadata = model_->plan_prefill(input_ids, positions, *cache_, requests_->front());
  } else {
    prefill_live_.rows = model_->plan_mixed(input_ids, positions, *cache_, *requests_,
                                            *row_lengths_, num_prefill_reqs_);
  }
  const bool dspark = draft_ != nullptr;
  BreakableCudaGraph::Tensors result;
  try {
    result = prefill_graph_runner_->run_breakable(
        {pad_rows(input_ids, padded), pad_rows(positions, padded)},
        [this, dspark](const BreakableCudaGraph::Tensors& in) {
          auto output = model_->forward_prefill_graph(in.at(0), in.at(1), all_reduce_, prefill_live_);
          BreakableCudaGraph::Tensors out{std::move(output.hidden_states)};
          if (dspark) {
            if (!output.dspark_target_hidden.defined())
              throw std::logic_error("DeepSeek prefill graph lost the DSpark target hidden states");
            out.push_back(std::move(output.dspark_target_hidden));
          }
          return out;
        },
        [this](const std::function<void()>& capture) {
          auto collectives = prefill_runner_->graph_capture();
          capture();
          collectives.finish();
        });
  } catch (...) {
    prefill_live_ = {};
    throw;
  }
  prefill_live_ = {};
  // The forward returns the hidden states (as the eager forward's fresh
  // tensor) past the next replay; the DSpark rows are injected right away.
  DeepseekV4ModelOutput output;
  output.hidden_states = result.at(0).narrow(0, 0, tokens).clone();
  if (dspark) output.dspark_target_hidden = result.at(1).narrow(0, 0, tokens);
  return output;
}

}  // namespace qvac_grid
