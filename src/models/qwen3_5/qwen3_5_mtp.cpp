#include "qvac_grid/models/qwen3_5/qwen3_5_weight_loader.h"
#include "qvac_grid/models/qwen3_5/qwen3_5_mtp.h"
#include "qvac_grid/model_executor/forward_context.h"
#include "qvac_grid/observability/memory_trace.h"

#include <stdexcept>
#include <string>
#include <vector>

namespace qvac_grid {

void Qwen3_5Mtp::load_weights(TorchCheckpoint& weights) {
  qwen3_5_load_checkpoint(weight_parameters_, weights, true);
  // GemmaRMSNorm supplies 1 + weight to LayerCommunicator's fused norm.
  // Prepare before capture; the target configures the shared group later.
  if (group_ && group_->world_size() > 1)
    decoder().post_attention_norm->prepare_gemma_weight();
}

Qwen3_5Mtp::Qwen3_5Mtp(const std::filesystem::path& model_directory,
                       const Qwen3_5Model& target, const PackageKernels& kernels,
                       const AutotuneTable& tuning, const at::Device& device,
                       std::shared_ptr<NcclGroup> group)
    : target_(target), config_(target.config()), local_config_(target.local_config()),
      device_(device), group_(std::move(group)) {
  if (config_.mtp_num_hidden_layers != 1)
    throw std::runtime_error("Qwen3.5 MTP: mtp_num_hidden_layers " +
                             std::to_string(config_.mtp_num_hidden_layers) +
                             " is not supported (the checkpoint's draft has one layer)");
  TorchCheckpoint checkpoint(model_directory);
  auto& weights = weight_parameters_;
  weights.name_mapper = [](std::string name) { return qwen3_5_parameter_name(std::move(name), true); };
  const double eps = config_.rms_norm_eps;
  // No quantization for the BF16 mtp.* weights.
  const QuantizationConfig* unquantized = nullptr;
  add_input_fusion(device,
                   std::make_unique<Qwen3_5MTPInputFusion>(
                       weights, config_.hidden_size, eps, kernels, device));
  // mtp_config: num_hidden_layers 1, full_attention_interval 1.
  const std::string layer = "mtp.layers.0";
  set_decoder(std::make_unique<Qwen3_5AttentionDecoderLayer<>>(
      weights, unquantized, layer, config_, target.rope(), kernels, tuning, device,
      group_ ? group_->rank() : 0, group_ ? group_->world_size() : 1));
  add_output_layer(std::make_unique<Qwen3_5ModelOutput>(weights, "mtp",
      config_.hidden_size, eps, kernels, device));
  load_weights(checkpoint);
  memory_trace_phase(device.index(), "draft_weights");
  memory_trace_census(device.index(), "draft", weight_parameters_);
  set_embed_and_head(
      [&target](const at::Tensor& ids) { return target.embed_input_ids(ids); },
      [this](const at::Tensor& hidden, const at::Tensor& rows) {
        return compute_logits(hidden, rows, at::Tensor());
      });
}

at::Tensor Qwen3_5Mtp::compute_logits(const at::Tensor& hidden, const at::Tensor& rows,
                                      const at::Tensor& logits_buffer) const {
  return target_.compute_logits(hidden, rows.defined() ? rows : at::arange(
      hidden.size(0), hidden.options().dtype(at::kLong)), true, logits_buffer);
}

at::Tensor Qwen3_5Mtp::forward_hidden(const at::Tensor& input_ids,
                                      const at::Tensor& hidden_states,
                                      const FullAttentionBatch& attention,
                                      PagedAttentionKvPool& kv,
                                      const at::Tensor& input_embeds) const {
  std::optional<ForwardContextScope> attention_scope;
  if (attention.backend) attention_scope.emplace(ForwardContext{*attention.backend});
  // Qwen3_5ForCausalLMMTP.forward.
  return forward(
      input_ids, hidden_states,
      [&](auto& layer, HiddenStates inputs) {
        at::Tensor hidden = std::move(inputs.front());
        // Qwen3_5ForCausalLM.forward with input_embeds = hidden: one layer.
        at::Tensor residual;
        layer.prepare(hidden, residual, false);
        const at::Tensor key = kv.key_cache(0).view(
            {kv.page_count() + 1, kv.page_size(), local_config_.num_key_value_heads,
             config_.head_dim});
        const at::Tensor value = kv.value_cache(0).view_as(key);
        hidden = layer.self_attn->forward(hidden, attention, key, value);
        const auto reduce = [&] {
          if (group_) {
            std::vector<at::Tensor> values{hidden};
            group_->all_reduce_sum(values);
            hidden = values.front();
          }
        };
        // The draft uses the target's FlashInfer fusion too. A separate BF16
        // sum/add/norm rounds differently.
        bool fused = false;
        if (group_ && group_->flashinfer_allreduce_enabled()) {
          std::vector<at::Tensor> reduced{hidden}, residuals{residual};
          fused = group_->all_reduce_residual_rmsnorm(reduced, residuals,
              {layer.post_attention_norm->gemma_weight()},
              layer.post_attention_norm->eps());
          if (fused) {
            hidden = reduced.front();
            residual = residuals.front();
          }
        }
        if (fused) layer.mlp_forward(hidden, false);
        else {
          reduce();
          layer.finish(hidden, residual, false);
        }
        reduce();  // Last decoder's MLP before the final norm.
        return forward_output(hidden, residual).hidden;
      }, input_embeds);
}

}  // namespace qvac_grid
