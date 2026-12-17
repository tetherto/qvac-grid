#include "qvac_grid/models/deepseek_v4/deepseek_v4_decoder_layer.h"
#include "qvac_grid/model_executor/debug_tensor_dump.h"
#include "qvac_grid/models/deepseek_v4/deepseek_v4_stream_pool.h"
#include "qvac_grid/model_executor/multi_device_cuda_graph.h"

#include <c10/cuda/CUDAGuard.h>

#include <stdexcept>
#include <string>
#include <utility>

namespace qvac_grid {

DeepseekV4DecoderLayer::DeepseekV4DecoderLayer(
    DeepseekV4Weights& weights,
    const DeepseekV4ModelConfig& config,
    DeepseekAotOps& ops,
    DeepGemmAot& deep_gemm,
    FlashMlaAot& flash_mla,
    std::int64_t layer_id,
    std::int64_t tensor_parallel_rank,
    std::int64_t tensor_parallel_size,
    at::Tensor shared_freqs)
    : dump_prefix_("model.layers." + std::to_string(layer_id)),
      config_(&config),
      attention_hc_(weights, config, ops, deep_gemm, layer_id, "attn"),
      ffn_hc_(weights, config, ops, deep_gemm, layer_id, "ffn"),
      attention_(weights, config, ops, deep_gemm, flash_mla, layer_id,
                 tensor_parallel_rank, tensor_parallel_size,
                 std::move(shared_freqs)),
      moe_(weights, config, ops, deep_gemm, layer_id,
           tensor_parallel_size) {
  const std::string prefix =
      "model.layers." + std::to_string(layer_id);
  input_norm_ = weights.tensor(prefix + ".input_layernorm.weight")
                    .to(at::kBFloat16)
                    .contiguous();
  post_attention_norm_ =
      weights.tensor(prefix + ".post_attention_layernorm.weight")
          .to(at::kBFloat16)
          .contiguous();
  if (input_norm_.numel() != config.hidden_size ||
      post_attention_norm_.numel() != config.hidden_size) {
    throw std::runtime_error("invalid DeepSeek decoder norm ABI");
  }
  device_index_ = input_norm_.get_device();
  check_deepseek_cuda(cudaSetDevice(device_index_),
                      "cudaSetDevice(DeepSeek MoE streams)");
  check_deepseek_cuda(
      cudaEventCreateWithFlags(&moe_input_ready_, cudaEventDisableTiming),
      "cudaEventCreate(DeepSeek MoE input)");
  check_deepseek_cuda(
      cudaEventCreateWithFlags(&shared_expert_done_, cudaEventDisableTiming),
      "cudaEventCreate(DeepSeek shared expert)");
}

DeepseekV4HyperPreOutput DeepseekV4DecoderLayer::attention_read(
    const at::Tensor& residual) const {
  debug_tensor_dump(dump_prefix_ + ".hc_attn.input_residual", residual);
  if (!boundary_mhc_fusions_) {
    return attention_hc_.pre_then_norm(residual, input_norm_);
  }
  return attention_hc_.pre(residual, input_norm_);
}

DeepseekV4HyperBoundaryOutput DeepseekV4DecoderLayer::prepare_ffn(
    const at::Tensor& attention_output,
    const at::Tensor& residual,
    const DeepseekV4HyperPreOutput& attention_pre) const {
  if (!boundary_mhc_fusions_) {
    // The standalone hc_post, then the FFN read without fusions:
    // hc_pre(norm=None) and post_attention_layernorm.
    at::Tensor after_attention = attention_hc_.hc_post(
        attention_output, residual, attention_pre.post, attention_pre.combine);
    DeepseekV4HyperPreOutput ffn_pre =
        ffn_hc_.pre_then_norm(after_attention, post_attention_norm_);
    return {
        .residual = std::move(after_attention),
        .pre = std::move(ffn_pre),
    };
  }
  if (residual.size(0) <= 32) {
    return ffn_hc_.fused_post_pre(
        attention_output, residual, attention_pre.post,
        attention_pre.combine, post_attention_norm_);
  }
  at::Tensor after_attention = attention_hc_.post(
      attention_output, residual, attention_pre.post, attention_pre.combine);
  DeepseekV4HyperPreOutput ffn_pre =
      ffn_hc_.pre(after_attention, post_attention_norm_);
  return {
      .residual = std::move(after_attention),
      .pre = std::move(ffn_pre),
  };
}

DeepseekV4DecoderLayer::DeepseekV4DecoderLayer(
    DeepseekV4Weights& weights,
    const DeepseekV4ModelConfig& config,
    DeepseekAotOps& ops,
    DeepGemmAot& deep_gemm,
    FlashMlaAot& flash_mla,
    std::string parameter_prefix,
    std::int64_t cache_layer_id,
    std::int64_t tensor_parallel_rank,
    std::int64_t tensor_parallel_size,
    bool boundary_mhc_fusions,
    at::Tensor shared_freqs)
    : dump_prefix_(parameter_prefix),
      config_(&config),
      boundary_mhc_fusions_(boundary_mhc_fusions),
      attention_hc_(weights, config, ops, deep_gemm,
                    parameter_prefix + ".hc_attn"),
      ffn_hc_(weights, config, ops, deep_gemm,
              parameter_prefix + ".hc_ffn"),
      attention_(weights, config, ops, deep_gemm, flash_mla,
                 parameter_prefix + ".self_attn", cache_layer_id,
                 tensor_parallel_rank, tensor_parallel_size, true,
                 std::move(shared_freqs)),
      moe_(weights, config, ops, deep_gemm,
           parameter_prefix + ".mlp", false, tensor_parallel_size) {
  input_norm_ = weights.tensor(parameter_prefix + ".input_layernorm.weight")
                    .to(at::kBFloat16).contiguous();
  post_attention_norm_ =
      weights.tensor(parameter_prefix + ".post_attention_layernorm.weight")
          .to(at::kBFloat16).contiguous();
  if (input_norm_.numel() != config.hidden_size ||
      post_attention_norm_.numel() != config.hidden_size) {
    throw std::runtime_error("invalid DSpark decoder norm ABI");
  }
  device_index_ = input_norm_.get_device();
  check_deepseek_cuda(cudaSetDevice(device_index_),
                      "cudaSetDevice(DSpark MoE streams)");
  check_deepseek_cuda(
      cudaEventCreateWithFlags(&moe_input_ready_, cudaEventDisableTiming),
      "cudaEventCreate(DSpark MoE input)");
  check_deepseek_cuda(
      cudaEventCreateWithFlags(&shared_expert_done_, cudaEventDisableTiming),
      "cudaEventCreate(DSpark shared expert)");
}

DeepseekV4DecoderLayer::~DeepseekV4DecoderLayer() {
  if (device_index_ >= 0) cudaSetDevice(device_index_);
  if (moe_input_ready_ != nullptr) cudaEventDestroy(moe_input_ready_);
  if (shared_expert_done_ != nullptr) cudaEventDestroy(shared_expert_done_);
}

at::Tensor DeepseekV4DecoderLayer::forward_moe(
    const at::Tensor& hidden_states,
    const at::Tensor& input_ids,
    const at::Tensor& padding_rows) const {
  const auto main_stream =
      c10::cuda::getCurrentCUDAStream(device_index_);
  const bool overlap = hidden_states.size(0) > 0 && get_is_capture_mode();
  if (!overlap) {
    DeepseekV4RoutingOutput routing = moe_.route(hidden_states, input_ids);
    debug_tensor_dump(dump_prefix_ + ".mlp.gate", routing.logits);
    debug_tensor_dump(dump_prefix_ + ".mlp.topk.weights", routing.weights);
    debug_tensor_dump(dump_prefix_ + ".mlp.topk.ids", routing.ids);
    moe_.exclude_rows(routing, padding_rows);
    at::Tensor routed = moe_.routed_experts(hidden_states, routing);
    at::Tensor shared = moe_.shared_expert(hidden_states);
    debug_tensor_dump(dump_prefix_ + ".mlp.experts", routed);
    debug_tensor_dump(dump_prefix_ + ".mlp.shared_experts", shared);
    return routed + shared;
  }

  const auto shared_stream = deepseek_v4_alt_stream(device_index_, 0);
  check_deepseek_cuda(
      cudaEventRecord(moe_input_ready_, main_stream.stream()),
      "cudaEventRecord(DeepSeek MoE fork)");
  check_deepseek_cuda(
      cudaStreamWaitEvent(shared_stream.stream(), moe_input_ready_, 0),
      "cudaStreamWaitEvent(DeepSeek MoE fork)");
  DeepseekV4RoutingOutput routing = moe_.route(hidden_states, input_ids);
  moe_.exclude_rows(routing, padding_rows);
  at::Tensor routed = moe_.routed_experts(hidden_states, routing);
  at::Tensor shared;
  {
    c10::cuda::CUDAStreamGuard guard(shared_stream);
    shared = moe_.shared_expert(hidden_states);
    check_deepseek_cuda(
        cudaEventRecord(shared_expert_done_, shared_stream.stream()),
        "cudaEventRecord(DeepSeek shared expert done)");
  }
  check_deepseek_cuda(
      cudaStreamWaitEvent(main_stream.stream(), shared_expert_done_, 0),
      "cudaStreamWaitEvent(DeepSeek MoE join)");
  return std::move(routed) + std::move(shared);
}

at::Tensor DeepseekV4DecoderLayer::forward_prefill(
    const at::Tensor& initial_residual,
    const at::Tensor& input_ids,
    const at::Tensor& positions,
    const AllReduce& all_reduce,
    DeepseekV4DeferredMhcState* deferred) const {
  at::Tensor residual = initial_residual;
  if (!all_reduce || residual.dim() != 3 ||
      residual.size(1) != config_->hc_mult ||
      residual.size(2) != config_->hidden_size ||
      input_ids.dim() != 1 || positions.dim() != 1 ||
      input_ids.size(0) != residual.size(0) ||
      positions.size(0) != residual.size(0)) {
    throw std::invalid_argument("invalid DeepSeek decoder prefill inputs");
  }

  DeepseekV4HyperPreOutput attention_pre;
  if (deferred && deferred->hidden_states.defined()) {
    auto boundary = attention_hc_.fused_post_pre(
        deferred->hidden_states, deferred->residual, deferred->post,
        deferred->combine, input_norm_);
    residual = std::move(boundary.residual);
    attention_pre = std::move(boundary.pre);
  } else {
    attention_pre = attention_read(residual);
  }
  debug_tensor_dump(dump_prefix_ + ".input_layernorm", attention_pre.layer_input);
  at::Tensor attention_output =
      attention_.forward_prefill(attention_pre.layer_input, positions);
  debug_tensor_dump(dump_prefix_ + ".self_attn.local", attention_output);
  all_reduce.finish_attention(attention_output);
  debug_tensor_dump(dump_prefix_ + ".self_attn", attention_output);
  DeepseekV4HyperBoundaryOutput ffn_boundary =
      prepare_ffn(attention_output, residual, attention_pre);
  at::Tensor& after_attention = ffn_boundary.residual;
  DeepseekV4HyperPreOutput& ffn_pre = ffn_boundary.pre;
  debug_tensor_dump(dump_prefix_ + ".post_attention_layernorm", ffn_pre.layer_input);
  debug_tensor_dump(dump_prefix_ + ".hc_attn.residual", ffn_boundary.residual);
  debug_tensor_dump(dump_prefix_ + ".hc_ffn.post", ffn_pre.post);
  debug_tensor_dump(dump_prefix_ + ".hc_ffn.combine", ffn_pre.combine);
  const DeepseekV4MoeTransport moe = all_reduce.bind_moe(ffn_pre.layer_input, input_ids);
  at::Tensor ffn_output = forward_moe(moe.input, moe.input_ids, moe.padding_rows);
  debug_tensor_dump(dump_prefix_ + ".mlp.local", ffn_output);
  ffn_output = moe.return_output(std::move(ffn_output));
  debug_tensor_dump(dump_prefix_ + ".mlp", ffn_output);
  if (deferred) {
    *deferred = {std::move(ffn_output), std::move(ffn_boundary.residual),
                 std::move(ffn_pre.post), std::move(ffn_pre.combine)};
    return deferred->residual;
  }
  return ffn_hc_.post(
      ffn_output, after_attention, ffn_pre.post, ffn_pre.combine);
}

at::Tensor DeepseekV4DecoderLayer::forward_decode(
    const at::Tensor& initial_residual,
    const at::Tensor& input_ids,
    const at::Tensor& positions,
    const AllReduce& all_reduce,
    DeepseekV4DeferredMhcState* deferred) const {
  at::Tensor residual = initial_residual;
  if (!all_reduce || residual.dim() != 3 || residual.size(0) != 1 ||
      residual.size(1) != config_->hc_mult ||
      residual.size(2) != config_->hidden_size || input_ids.numel() != 1 ||
      positions.numel() != 1) {
    throw std::invalid_argument("invalid DeepSeek decoder decode inputs");
  }
  DeepseekV4HyperPreOutput attention_pre;
  if (deferred && deferred->hidden_states.defined()) {
    auto boundary = attention_hc_.fused_post_pre(
        deferred->hidden_states, deferred->residual, deferred->post,
        deferred->combine, input_norm_);
    residual = std::move(boundary.residual);
    attention_pre = std::move(boundary.pre);
  } else {
    attention_pre = attention_read(residual);
  }
  debug_tensor_dump(dump_prefix_ + ".input_layernorm", attention_pre.layer_input);
  at::Tensor attention_output =
      attention_.forward_decode(attention_pre.layer_input, positions);
  debug_tensor_dump(dump_prefix_ + ".self_attn.local", attention_output);
  all_reduce.finish_attention(attention_output);
  debug_tensor_dump(dump_prefix_ + ".self_attn", attention_output);
  DeepseekV4HyperBoundaryOutput ffn_boundary =
      prepare_ffn(attention_output, residual, attention_pre);
  at::Tensor& after_attention = ffn_boundary.residual;
  DeepseekV4HyperPreOutput& ffn_pre = ffn_boundary.pre;
  debug_tensor_dump(dump_prefix_ + ".post_attention_layernorm", ffn_pre.layer_input);
  debug_tensor_dump(dump_prefix_ + ".hc_attn.residual", ffn_boundary.residual);
  debug_tensor_dump(dump_prefix_ + ".hc_ffn.post", ffn_pre.post);
  debug_tensor_dump(dump_prefix_ + ".hc_ffn.combine", ffn_pre.combine);
  const DeepseekV4MoeTransport moe = all_reduce.bind_moe(ffn_pre.layer_input, input_ids);
  at::Tensor ffn_output = forward_moe(moe.input, moe.input_ids, moe.padding_rows);
  debug_tensor_dump(dump_prefix_ + ".mlp.local", ffn_output);
  ffn_output = moe.return_output(std::move(ffn_output));
  debug_tensor_dump(dump_prefix_ + ".mlp", ffn_output);
  if (deferred) {
    *deferred = {std::move(ffn_output), std::move(ffn_boundary.residual),
                 std::move(ffn_pre.post), std::move(ffn_pre.combine)};
    return deferred->residual;
  }
  return ffn_hc_.post(
      ffn_output, after_attention, ffn_pre.post, ffn_pre.combine);
}

at::Tensor DeepseekV4DecoderLayer::forward_mixed(
    const at::Tensor& initial_residual, const at::Tensor& input_ids,
    const at::Tensor& positions, const AllReduce& all_reduce,
    DeepseekV4TokenToKvPool& cache,
    const std::vector<DeepseekV4MixedRow>& rows,
    DeepseekV4DeferredMhcState* deferred) const {
  if (rows.empty()) throw std::invalid_argument("invalid DeepSeek mixed forward inputs");
  return forward_extend(initial_residual, input_ids, positions, all_reduce, deferred,
      [&](const at::Tensor& input) {
        return attention_.forward_mixed(input, positions, cache, rows);
      });
}

at::Tensor DeepseekV4DecoderLayer::forward_prefill_graph(
    const at::Tensor& initial_residual, const at::Tensor& input_ids,
    const at::Tensor& positions, const AllReduce& all_reduce,
    const DeepseekV4PrefillGraphLive& live,
    DeepseekV4DeferredMhcState* deferred) const {
  return forward_extend(initial_residual, input_ids, positions, all_reduce, deferred,
      [&](const at::Tensor& input) {
        return attention_.forward_prefill_graph(input, positions, live);
      });
}

at::Tensor DeepseekV4DecoderLayer::forward_extend(
    const at::Tensor& initial_residual, const at::Tensor& input_ids,
    const at::Tensor& positions, const AllReduce& all_reduce,
    DeepseekV4DeferredMhcState* deferred,
    const std::function<at::Tensor(const at::Tensor&)>& attention) const {
  at::Tensor residual = initial_residual;
  if (!all_reduce || residual.dim() != 3 ||
      residual.size(1) != config_->hc_mult ||
      residual.size(2) != config_->hidden_size ||
      input_ids.dim() != 1 || positions.dim() != 1 ||
      input_ids.size(0) != residual.size(0) ||
      positions.size(0) != residual.size(0)) {
    throw std::invalid_argument("invalid DeepSeek decoder extend inputs");
  }
  DeepseekV4HyperPreOutput attention_pre;
  if (deferred && deferred->hidden_states.defined()) {
    auto boundary = attention_hc_.fused_post_pre(
        deferred->hidden_states, deferred->residual, deferred->post,
        deferred->combine, input_norm_);
    residual = std::move(boundary.residual);
    attention_pre = std::move(boundary.pre);
  } else {
    attention_pre = attention_read(residual);
  }
  debug_tensor_dump(dump_prefix_ + ".input_layernorm", attention_pre.layer_input);
  at::Tensor attention_output = attention(attention_pre.layer_input);
  debug_tensor_dump(dump_prefix_ + ".self_attn.local", attention_output);
  all_reduce.finish_attention(attention_output);
  debug_tensor_dump(dump_prefix_ + ".self_attn", attention_output);
  DeepseekV4HyperBoundaryOutput ffn_boundary =
      prepare_ffn(attention_output, residual, attention_pre);
  DeepseekV4HyperPreOutput& ffn_pre = ffn_boundary.pre;
  debug_tensor_dump(dump_prefix_ + ".post_attention_layernorm", ffn_pre.layer_input);
  debug_tensor_dump(dump_prefix_ + ".hc_attn.residual", ffn_boundary.residual);
  debug_tensor_dump(dump_prefix_ + ".hc_ffn.post", ffn_pre.post);
  debug_tensor_dump(dump_prefix_ + ".hc_ffn.combine", ffn_pre.combine);
  const DeepseekV4MoeTransport moe = all_reduce.bind_moe(ffn_pre.layer_input, input_ids);
  at::Tensor ffn_output = forward_moe(moe.input, moe.input_ids, moe.padding_rows);
  debug_tensor_dump(dump_prefix_ + ".mlp.local", ffn_output);
  ffn_output = moe.return_output(std::move(ffn_output));
  debug_tensor_dump(dump_prefix_ + ".mlp", ffn_output);
  if (deferred) {
    *deferred = {std::move(ffn_output), std::move(ffn_boundary.residual),
                 std::move(ffn_pre.post), std::move(ffn_pre.combine)};
    return deferred->residual;
  }
  return ffn_hc_.post(ffn_output, ffn_boundary.residual,
                      ffn_pre.post, ffn_pre.combine);
}

at::Tensor DeepseekV4DecoderLayer::forward_verify(
    const at::Tensor& residual, const at::Tensor& input_ids,
    const DSV4AttnMetadata& metadata, const AllReduce& all_reduce,
    DeepseekV4TokenToKvPool& cache,
    const DeepseekV4RequestAllocation& request) const {
  if (!all_reduce || residual.dim() != 3 ||
      residual.size(0) != metadata.graph_bucket ||
      residual.size(1) != config_->hc_mult ||
      residual.size(2) != config_->hidden_size ||
      input_ids.numel() != metadata.graph_bucket) {
    throw std::invalid_argument("invalid DeepSeek target-verify inputs");
  }
  DeepseekV4HyperPreOutput attention_pre =
      attention_read(residual);
  debug_tensor_dump(dump_prefix_ + ".input_layernorm", attention_pre.layer_input);
  at::Tensor attention_output = attention_.forward_verify(
      attention_pre.layer_input, metadata, cache, request);
  debug_tensor_dump(dump_prefix_ + ".self_attn.local", attention_output);
  all_reduce.finish_attention(attention_output);
  debug_tensor_dump(dump_prefix_ + ".self_attn", attention_output);
  DeepseekV4HyperBoundaryOutput ffn_boundary =
      prepare_ffn(attention_output, residual, attention_pre);
  at::Tensor& after_attention = ffn_boundary.residual;
  DeepseekV4HyperPreOutput& ffn_pre = ffn_boundary.pre;
  debug_tensor_dump(dump_prefix_ + ".post_attention_layernorm", ffn_pre.layer_input);
  debug_tensor_dump(dump_prefix_ + ".hc_attn.residual", ffn_boundary.residual);
  debug_tensor_dump(dump_prefix_ + ".hc_ffn.post", ffn_pre.post);
  debug_tensor_dump(dump_prefix_ + ".hc_ffn.combine", ffn_pre.combine);
  const DeepseekV4MoeTransport moe = all_reduce.bind_moe(ffn_pre.layer_input, input_ids);
  at::Tensor ffn_output = forward_moe(moe.input, moe.input_ids, moe.padding_rows);
  debug_tensor_dump(dump_prefix_ + ".mlp.local", ffn_output);
  ffn_output = moe.return_output(std::move(ffn_output));
  debug_tensor_dump(dump_prefix_ + ".mlp", ffn_output);
  return ffn_hc_.post(
      ffn_output, after_attention, ffn_pre.post, ffn_pre.combine);
}

DeepseekV4DeferredMhcState
DeepseekV4DecoderLayer::forward_verify_deferred(
    const at::Tensor& residual, const DeepseekV4DeferredMhcState* previous,
    const at::Tensor& input_ids, const DSV4AttnMetadata& metadata,
    const AllReduce& all_reduce, DeepseekV4TokenToKvPool& cache,
    const DeepseekV4RequestAllocation& request) const {
  return forward_verify_deferred(
      residual, previous, input_ids, metadata, all_reduce, cache,
      std::vector<DeepseekV4RequestAllocation>{request});
}

DeepseekV4DeferredMhcState
DeepseekV4DecoderLayer::forward_verify_deferred(
    const at::Tensor& residual, const DeepseekV4DeferredMhcState* previous,
    const at::Tensor& input_ids, const DSV4AttnMetadata& metadata,
    const AllReduce& all_reduce, DeepseekV4TokenToKvPool& cache,
    const std::vector<DeepseekV4RequestAllocation>& requests) const {
  if (!all_reduce || residual.dim() != 3 ||
      residual.size(0) != metadata.graph_bucket ||
      residual.size(1) != config_->hc_mult ||
      residual.size(2) != config_->hidden_size ||
      input_ids.numel() != metadata.graph_bucket) {
    throw std::invalid_argument("invalid deferred DeepSeek target-verify inputs");
  }

  DeepseekV4HyperBoundaryOutput attention_boundary;
  if (previous != nullptr) {
    attention_boundary = attention_hc_.fused_post_pre(
        previous->hidden_states, previous->residual, previous->post,
        previous->combine, input_norm_);
  } else {
    attention_boundary.residual = residual;
    attention_boundary.pre = attention_read(residual);
  }
  at::Tensor attention_output = attention_.forward_verify(
      attention_boundary.pre.layer_input, metadata, cache, requests);
  debug_tensor_dump(dump_prefix_ + ".self_attn.local", attention_output);
  all_reduce.finish_attention(attention_output);
  debug_tensor_dump(dump_prefix_ + ".self_attn", attention_output);
  DeepseekV4HyperBoundaryOutput ffn_boundary = prepare_ffn(
      attention_output, attention_boundary.residual, attention_boundary.pre);
  const DeepseekV4MoeTransport moe = all_reduce.bind_moe(ffn_boundary.pre.layer_input, input_ids);
  at::Tensor ffn_output = forward_moe(moe.input, moe.input_ids, moe.padding_rows);
  debug_tensor_dump(dump_prefix_ + ".mlp.local", ffn_output);
  ffn_output = moe.return_output(std::move(ffn_output));
  debug_tensor_dump(dump_prefix_ + ".mlp", ffn_output);
  return {
      .hidden_states = std::move(ffn_output),
      .residual = std::move(ffn_boundary.residual),
      .post = std::move(ffn_boundary.pre.post),
      .combine = std::move(ffn_boundary.pre.combine),
  };
}

at::Tensor DeepseekV4DecoderLayer::complete_deferred_mhc(
    const DeepseekV4DeferredMhcState& state) const {
  // FinalRead / DSpark capture: the standalone mhc_post.
  return ffn_hc_.hc_post(state.hidden_states, state.residual,
                         state.post, state.combine);
}

at::Tensor DeepseekV4DecoderLayer::forward_dspark_block(
    const at::Tensor& residual, const at::Tensor& input_ids,
    const DSV4AttnMetadata& metadata, const AllReduce& all_reduce) const {
  if (!all_reduce || residual.dim() != 3 ||
      residual.size(0) != metadata.graph_bucket ||
      residual.size(1) != config_->hc_mult ||
      residual.size(2) != config_->hidden_size ||
      input_ids.numel() != metadata.graph_bucket) {
    throw std::invalid_argument("invalid DSpark block inputs");
  }
  DeepseekV4HyperPreOutput attention_pre =
      attention_read(residual);
  debug_tensor_dump(dump_prefix_ + ".input_layernorm", attention_pre.layer_input);
  at::Tensor attention_output = attention_.forward_dspark_block(
      attention_pre.layer_input, metadata);
  debug_tensor_dump(dump_prefix_ + ".self_attn.local", attention_output);
  all_reduce.finish_attention(attention_output);
  debug_tensor_dump(dump_prefix_ + ".self_attn", attention_output);
  DeepseekV4HyperBoundaryOutput ffn_boundary =
      prepare_ffn(attention_output, residual, attention_pre);
  at::Tensor& after_attention = ffn_boundary.residual;
  DeepseekV4HyperPreOutput& ffn_pre = ffn_boundary.pre;
  debug_tensor_dump(dump_prefix_ + ".post_attention_layernorm", ffn_pre.layer_input);
  debug_tensor_dump(dump_prefix_ + ".hc_attn.residual", ffn_boundary.residual);
  debug_tensor_dump(dump_prefix_ + ".hc_ffn.post", ffn_pre.post);
  debug_tensor_dump(dump_prefix_ + ".hc_ffn.combine", ffn_pre.combine);
  const DeepseekV4MoeTransport moe = all_reduce.bind_moe(ffn_pre.layer_input, input_ids);
  at::Tensor ffn_output = forward_moe(moe.input, moe.input_ids, moe.padding_rows);
  debug_tensor_dump(dump_prefix_ + ".mlp.local", ffn_output);
  ffn_output = moe.return_output(std::move(ffn_output));
  debug_tensor_dump(dump_prefix_ + ".mlp", ffn_output);
  // Without boundary fusions (the DSpark draft) the layer's exit is the
  // standalone hc_post.
  return boundary_mhc_fusions_
      ? ffn_hc_.post(
      ffn_output, after_attention, ffn_pre.post, ffn_pre.combine)
      : ffn_hc_.hc_post(
      ffn_output, after_attention, ffn_pre.post, ffn_pre.combine);
}

at::Tensor DeepseekV4DecoderLayer::forward_dspark_block(
    const at::Tensor& residual, const at::Tensor& input_ids,
    const DSV4AttnMetadata& metadata, const AllReduce& all_reduce,
    DeepseekV4TokenToKvPool& cache,
    const std::vector<DeepseekV4RequestAllocation>& requests) const {
  if (!all_reduce || residual.dim() != 3 ||
      residual.size(0) != metadata.graph_bucket ||
      residual.size(1) != config_->hc_mult ||
      residual.size(2) != config_->hidden_size ||
      input_ids.numel() != metadata.graph_bucket) {
    throw std::invalid_argument("invalid pooled DSpark block inputs");
  }
  DeepseekV4HyperPreOutput attention_pre =
      attention_read(residual);
  debug_tensor_dump(dump_prefix_ + ".input_layernorm", attention_pre.layer_input);
  at::Tensor attention_output = attention_.forward_dspark_block(
      attention_pre.layer_input, metadata, cache, requests);
  debug_tensor_dump(dump_prefix_ + ".self_attn.local", attention_output);
  all_reduce.finish_attention(attention_output);
  debug_tensor_dump(dump_prefix_ + ".self_attn", attention_output);
  DeepseekV4HyperBoundaryOutput ffn_boundary =
      prepare_ffn(attention_output, residual, attention_pre);
  DeepseekV4HyperPreOutput& ffn_pre = ffn_boundary.pre;
  debug_tensor_dump(dump_prefix_ + ".post_attention_layernorm", ffn_pre.layer_input);
  debug_tensor_dump(dump_prefix_ + ".hc_attn.residual", ffn_boundary.residual);
  debug_tensor_dump(dump_prefix_ + ".hc_ffn.post", ffn_pre.post);
  debug_tensor_dump(dump_prefix_ + ".hc_ffn.combine", ffn_pre.combine);
  const DeepseekV4MoeTransport moe = all_reduce.bind_moe(ffn_pre.layer_input, input_ids);
  at::Tensor ffn_output = forward_moe(moe.input, moe.input_ids, moe.padding_rows);
  debug_tensor_dump(dump_prefix_ + ".mlp.local", ffn_output);
  ffn_output = moe.return_output(std::move(ffn_output));
  debug_tensor_dump(dump_prefix_ + ".mlp", ffn_output);
  // Without boundary fusions (the DSpark draft) the layer's exit is the
  // standalone hc_post.
  return boundary_mhc_fusions_
      ? ffn_hc_.post(
      ffn_output, ffn_boundary.residual, ffn_pre.post, ffn_pre.combine)
      : ffn_hc_.hc_post(
      ffn_output, ffn_boundary.residual, ffn_pre.post, ffn_pre.combine);
}

at::Tensor DeepseekV4DecoderLayer::forward_prefill(
    const at::Tensor& initial_residual,
    const at::Tensor& input_ids,
    const at::Tensor& positions,
    const AllReduce& all_reduce,
    DeepseekV4TokenToKvPool& cache,
    const DeepseekV4RequestAllocation& request,
    const DSV4PrefillMetadata& metadata,
    DeepseekV4DeferredMhcState* deferred) const {
  return forward_extend(initial_residual, input_ids, positions, all_reduce, deferred,
      [&](const at::Tensor& input) {
        return attention_.forward_prefill(input, positions, cache, request, metadata);
      });
}

at::Tensor DeepseekV4DecoderLayer::forward_decode(
    const at::Tensor& initial_residual,
    const at::Tensor& input_ids,
    const at::Tensor& positions,
    const AllReduce& all_reduce,
    DeepseekV4TokenToKvPool& cache,
    const DeepseekV4RequestAllocation& request,
    DeepseekV4DeferredMhcState* deferred) const {
  at::Tensor residual = initial_residual;
  if (!all_reduce || residual.dim() != 3 || residual.size(0) != 1 ||
      residual.size(1) != config_->hc_mult ||
      residual.size(2) != config_->hidden_size || input_ids.numel() != 1 ||
      positions.numel() != 1) {
    throw std::invalid_argument("invalid DeepSeek pooled decode inputs");
  }
  DeepseekV4HyperPreOutput attention_pre;
  if (deferred && deferred->hidden_states.defined()) {
    auto boundary = attention_hc_.fused_post_pre(
        deferred->hidden_states, deferred->residual, deferred->post,
        deferred->combine, input_norm_);
    residual = std::move(boundary.residual);
    attention_pre = std::move(boundary.pre);
  } else {
    attention_pre = attention_read(residual);
  }
  debug_tensor_dump(dump_prefix_ + ".input_layernorm", attention_pre.layer_input);
  at::Tensor attention_output = attention_.forward_decode(
      attention_pre.layer_input, positions, cache, request);
  debug_tensor_dump(dump_prefix_ + ".self_attn.local", attention_output);
  all_reduce.finish_attention(attention_output);
  debug_tensor_dump(dump_prefix_ + ".self_attn", attention_output);
  DeepseekV4HyperBoundaryOutput ffn_boundary =
      prepare_ffn(attention_output, residual, attention_pre);
  at::Tensor& after_attention = ffn_boundary.residual;
  DeepseekV4HyperPreOutput& ffn_pre = ffn_boundary.pre;
  debug_tensor_dump(dump_prefix_ + ".post_attention_layernorm", ffn_pre.layer_input);
  debug_tensor_dump(dump_prefix_ + ".hc_attn.residual", ffn_boundary.residual);
  debug_tensor_dump(dump_prefix_ + ".hc_ffn.post", ffn_pre.post);
  debug_tensor_dump(dump_prefix_ + ".hc_ffn.combine", ffn_pre.combine);
  const DeepseekV4MoeTransport moe = all_reduce.bind_moe(ffn_pre.layer_input, input_ids);
  at::Tensor ffn_output = forward_moe(moe.input, moe.input_ids, moe.padding_rows);
  debug_tensor_dump(dump_prefix_ + ".mlp.local", ffn_output);
  ffn_output = moe.return_output(std::move(ffn_output));
  debug_tensor_dump(dump_prefix_ + ".mlp", ffn_output);
  if (deferred) {
    *deferred = {std::move(ffn_output), std::move(ffn_boundary.residual),
                 std::move(ffn_pre.post), std::move(ffn_pre.combine)};
    return deferred->residual;
  }
  return ffn_hc_.post(
      ffn_output, after_attention, ffn_pre.post, ffn_pre.combine);
}

void DeepseekV4DecoderLayer::forward_idle(const AllReduce& call) const {
  const auto options = input_norm_.options();
  const DeepseekV4MoeTransport moe = call.bind_moe(
      at::empty({0, config_->hidden_size}, options), at::empty({0}, options.dtype(at::kLong)));
  (void)moe.return_output(forward_moe(moe.input, moe.input_ids, moe.padding_rows));
}

void DeepseekV4DecoderLayer::reserve_single_request_cache(
    std::int64_t max_total_tokens) const {
  attention_.reserve_single_request_cache(max_total_tokens);
}

std::size_t DeepseekV4DecoderLayer::prewarm_mhc_kernels(
    std::int64_t max_num_tokens) const {
  const std::size_t buckets = attention_hc_.prewarm_pre(max_num_tokens, input_norm_);
  attention_hc_.prewarm_post();
  return buckets;
}

std::vector<std::int64_t> DeepseekV4DecoderLayer::prefill_size_class_boundaries(
    std::int64_t max_num_tokens) const {
  // attention_hc_ and ffn_hc_ share the width and SM count.
  return attention_hc_.size_class_boundaries(max_num_tokens);
}

void DeepseekV4DecoderLayer::inject_target_hidden(
    const at::Tensor& input, const at::Tensor& positions) const {
  attention_.inject_target_hidden(input, positions);
}

void DeepseekV4DecoderLayer::inject_target_hidden(
    const at::Tensor& input, const at::Tensor& positions,
    DeepseekV4TokenToKvPool& cache,
    const DeepseekV4RequestAllocation& request) const {
  attention_.inject_target_hidden(input, positions, cache, request);
}

void DeepseekV4DecoderLayer::inject_target_hidden_graph(
    const at::Tensor& input, const at::Tensor& positions,
    const at::Tensor& commit_lens) const {
  attention_.inject_target_hidden_graph(input, positions, commit_lens);
}

void DeepseekV4DecoderLayer::inject_target_hidden_graph(
    const at::Tensor& input, const DSV4AttnMetadata& metadata,
    const at::Tensor& commit_lens, DeepseekV4TokenToKvPool& cache,
    const std::vector<DeepseekV4RequestAllocation>& requests) const {
  attention_.inject_target_hidden_graph(
      input, metadata, commit_lens, cache, requests);
}

void DeepseekV4DecoderLayer::inject_target_kv_graph(
    const at::Tensor& kv, const DSV4AttnMetadata& metadata,
    const at::Tensor& commit_lens, DeepseekV4TokenToKvPool& cache,
    const std::vector<DeepseekV4RequestAllocation>& requests) const {
  attention_.inject_target_kv_graph(
      kv, metadata, commit_lens, cache, requests);
}

void DeepseekV4DecoderLayer::truncate_single_request_cache(
    std::int64_t sequence_length) const {
  attention_.truncate_single_request_cache(sequence_length);
}

void DeepseekV4DecoderLayer::set_single_request_cache_length(
    std::int64_t sequence_length) const {
  attention_.set_single_request_cache_length(sequence_length);
}

}  // namespace qvac_grid
