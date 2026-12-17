#pragma once

#include "qvac_grid/layers/attention/gated_full_attention.h"
#include "qvac_grid/layers/norm/gemma_rms_norm.h"
#include "qvac_grid/models/qwen3_5/qwen3_5_model.h"
#include "qvac_grid/models/qwen3_5/qwen3_5_mtp_model.h"

#include <ATen/ATen.h>

#include <filesystem>
#include <memory>

namespace qvac_grid {

// Qwen3_5ForCausalLMMTP, the EAGLE/NEXTN draft carried by the checkpoint
// under mtp.*:
//   h = fc(cat[pre_fc_norm_embedding(embed(ids)), pre_fc_norm_hidden(target_hidden)])
//   one Qwen3.5 decoder layer (gated full attention + dense MLP, residual
//   handling of LayerCommunicator), mtp.norm,
// sharing the target's embedding and lm_head (set_embed_and_head). Serialized
// ModelOpt Qwen3.5 checkpoints keep mtp.* in BF16, so every linear is
// unquantized. Draft KV is BF16 with auto; an explicit --kv-cache-dtype also
// applies to the draft.
class Qwen3_5Mtp final : public Qwen3_5ForCausalLMMTP<Qwen3_5AttentionDecoderLayer<>> {
 public:
  Qwen3_5Mtp(const std::filesystem::path& model_directory, const Qwen3_5Model& target,
             const PackageKernels& kernels, const AutotuneTable& tuning,
             const at::Device& device, std::shared_ptr<NcclGroup> group = nullptr);

  // Final-norm hidden states [T, H] (bf16) for input ids [T] and the target
  // (or previous draft step) hidden states [T, H] feeding them.
  [[nodiscard]] at::Tensor forward_hidden(const at::Tensor& input_ids,
                                          const at::Tensor& hidden_states,
                                          const FullAttentionBatch& attention,
                                          PagedAttentionKvPool& kv,
                                          const at::Tensor& input_embeds = {}) const;

  using Qwen3_5ForCausalLMMTP<Qwen3_5AttentionDecoderLayer<>>::compute_logits;
  // The shared lm_head (set_embed_and_head) writing its FP32 logits into
  // `logits_buffer` (GraphSharedOutput rows) when the shapes match.
  [[nodiscard]] at::Tensor compute_logits(const at::Tensor& hidden, const at::Tensor& rows,
                                          const at::Tensor& logits_buffer) const;

 private:
  void load_weights(TorchCheckpoint& weights);
  const Qwen3_5Model& target_;
  ModelWeights weight_parameters_;
  const Qwen3_5TextConfig& config_;
  Qwen3_5TextConfig local_config_;
  at::Device device_;
  std::shared_ptr<NcclGroup> group_;
};

}  // namespace qvac_grid
