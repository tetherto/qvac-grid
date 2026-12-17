#pragma once

#include "qvac_grid/models/qwen4_exp/qwen_mtp_input_fusion.h"
#include "qvac_grid/models/qwen4_exp/qwen_model_output.h"

#include <functional>
#include <stdexcept>
#include <utility>
#include <vector>

namespace qvac_grid {

// Model-side input, forward and output contract of Qwen3_5ForCausalLMMTP.
// The serving adapters supply their target embedding and batch metadata;
// pool metadata, graph ownership and speculative-worker state stay outside it.
// Qwen4Exp specializes input fusion and final HC mixing.
template <class DecoderLayer>
class Qwen3_5ForCausalLMMTP {
public:
  using HiddenStates = std::vector<at::Tensor>;
  virtual ~Qwen3_5ForCausalLMMTP() = default;

  // Target-owned embedding/head bindings, mirroring set_embed_and_head.
  // The adapters retain their existing LogitsProcessor/gather implementations.
  using Embedding = std::function<at::Tensor(const at::Tensor&)>;
  using Head = std::function<at::Tensor(const at::Tensor&, const at::Tensor&)>;

  template <class ModelForward>
  [[nodiscard]] auto forward(const at::Tensor& input_ids,
                             const at::Tensor& hidden,
                             ModelForward&& model_forward,
                             const at::Tensor& input_embeds = {}) const {
    if (!embedding_)
      throw std::logic_error("MTP target embedding is not initialized");
    return forward_model(input_embeds.defined() ? input_embeds : embedding_(input_ids), hidden,
                         std::forward<ModelForward>(model_forward));
  }

  [[nodiscard]] at::Tensor compute_logits(const at::Tensor& hidden,
                                         const at::Tensor& rows = {}) const {
    if (!head_)
      throw std::logic_error("MTP target LM head is not initialized");
    return head_(hidden, rows);
  }

  template <class ModelForward>
  [[nodiscard]] auto forward_model(const at::Tensor &embedding,
                                   const at::Tensor &hidden,
                                   ModelForward &&model_forward) const {
    return std::forward<ModelForward>(model_forward)(
        decoder(), prepare_inputs(embedding, hidden));
  }

  [[nodiscard]] QwenModelOutput forward_output(
      at::Tensor hidden, at::Tensor residual = {},
      const at::Tensor &select_index = {}) const {
    if (outputs_.empty())
      throw std::logic_error("MTP output layer is not initialized");
    auto result = outputs_.front()->forward(std::move(hidden), std::move(residual));
    if (select_index.defined()) {
      result.logits_hidden = result.logits_hidden.index_select(0, select_index);
      result.hidden = result.hidden.index_select(0, select_index);
    }
    return result;
  }

protected:
  // Bind non-owning target operations: the target must outlive its draft.
  // Rebinding is supported: shared weights may be replaced after loading.
  void set_embed_and_head(Embedding embedding, Head head) {
    if (!embedding || !head)
      throw std::invalid_argument("MTP requires target embedding and LM head");
    embedding_ = std::move(embedding);
    head_ = std::move(head);
  }

  void set_decoder(std::unique_ptr<DecoderLayer> layer) {
    if (!layer)
      throw std::invalid_argument("MTP requires a decoder layer");
    if (layer_)
      throw std::logic_error("MTP decoder is already initialized");
    layer_ = std::move(layer);
  }

  [[nodiscard]] DecoderLayer &decoder() const {
    if (!layer_)
      throw std::logic_error("MTP decoder is not initialized");
    return *layer_;
  }

  void add_output_layer(std::unique_ptr<Qwen3_5ModelOutput> output) {
    if (!output)
      throw std::invalid_argument("MTP requires an output layer");
    outputs_.push_back(std::move(output));
  }

  void add_input_fusion(const at::Device &device,
                        std::unique_ptr<Qwen3_5MTPInputFusion> fusion) {
    if (!fusion)
      throw std::invalid_argument("MTP requires an input fusion");
    inputs_.push_back({device, std::move(fusion)});
  }

private:
  Embedding embedding_;
  Head head_;
  struct RankInput {
    at::Device device;
    std::unique_ptr<Qwen3_5MTPInputFusion> fusion;
  };
  std::unique_ptr<DecoderLayer> layer_;
  std::vector<RankInput> inputs_;
  std::vector<std::unique_ptr<Qwen3_5ModelOutput>> outputs_;

  [[nodiscard]] HiddenStates prepare_inputs(const at::Tensor &embedding,
                                            const at::Tensor &hidden) const {
    if (inputs_.empty())
      throw std::logic_error("MTP input fusion is not initialized");
    HiddenStates result;
    result.reserve(inputs_.size());
    for (const auto &input : inputs_) {
      // Keep copies ordered before projection, including the multi-device
      // harness. A production rank registers only its local device.
      const auto rank_embedding = embedding.to(input.device);
      const auto rank_hidden = hidden.to(input.device);
      result.push_back(input.fusion->forward(rank_embedding, rank_hidden));
    }
    return result;
  }
};

} // namespace qvac_grid
