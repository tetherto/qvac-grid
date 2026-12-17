#include "qvac_grid/speculative/ngram_generation.h"

#include "qvac_grid/speculative/eagle_utils.h"
#include "qvac_grid/model_executor/constrained_decoding.h"
#include "qvac_grid/speculative/speculative_aot_ops.h"
#include "qvac_grid/speculative/target_runtime.h"
#include "qvac_grid/model_executor/model_runner.h"

#include <algorithm>

namespace qvac_grid {
std::size_t NGRAMWorker::add_external_corpus(const std::string& id, const std::vector<NgramTokens>& chunks) {
  std::size_t index = 0;
  return corpus().load_external_corpus_named(id, [&]() -> std::optional<NgramTokens> {
    if (index == chunks.size()) return std::nullopt;
    return chunks[index++];
  });
}
void NGRAMWorker::commit_corpus_load(const std::string& id, std::size_t count) {
  corpus().commit_external_corpus_load(id, count);
}
void NGRAMWorker::remove_external_corpus(const std::string& id) { corpus().remove_external_corpus(id); }
std::map<std::string, std::int64_t> NGRAMWorker::list_external_corpora() { return corpus().list_external_corpora(); }

struct NGRAMWorker::Impl {
  NgramDraftState draft;
  const PackageKernels& kernels;
  at::Device device;
  std::int64_t width;
  at::Tensor req_to_token;
  Sampler* sampler;
  NgramTargetHooks target;
  NgramVerifyBuffers verify_buffers;
  SpeculativeAotOps ops;
  EagleSampleBuffers sample_buffers;

  Impl(NgramCorpusOptions options, const PackageKernels& kernels,
      const at::Device& device, std::int64_t capacity, at::Tensor table,
      Sampler* sampler, NgramTargetHooks hooks)
      : draft(options), kernels(kernels), device(device), width(options.draft_token_num),
        req_to_token(std::move(table)), sampler(sampler), target(std::move(hooks)),
        verify_buffers(kernels, device, capacity, width), ops(kernels),
        sample_buffers(EagleSampleBuffers::allocate(capacity, width, device)) {
    TORCH_CHECK(target.forward && target.prepare_mamba_track && target.commit_mamba_states &&
        target.move_accept_tokens && target.compute_logprobs,
        "NGRAM requires target forward, recurrent/KV commit and logprob hooks");
    TORCH_CHECK(req_to_token.dim() == 2 && req_to_token.device() == device,
        "NGRAM requires the target request-to-token table");
  }

  NgramGenerationResult forward(NgramGenerationBatch batch,
      const std::function<void(const at::Tensor&)>& on_publish) {
    auto& f = batch.forward;
    const auto bs = static_cast<std::int64_t>(batch.requests.size());
    const bool decode = is_decode(f.forward_mode);
    std::shared_ptr<NgramVerifyInput> verify;
    NgramDraftBatch proposals;
    if (decode) {
      TORCH_CHECK(bs > 0 && f.batch_size == bs,
          "NGRAM request rows must match the target decode batch");
      // Build these before waiting for the previous accepted-token relay.
      auto prefix = verify_buffers.prefix_masks(f.seq_lens_cpu);
      std::vector<std::int32_t> tokens;
      std::vector<std::size_t> lengths;
      if (std::any_of(batch.requests.begin(), batch.requests.end(),
                      [](const auto& req) { return req.inflight_steps > 1; })) {
        TORCH_CHECK(batch.previous, "NGRAM pending decode requires an accepted-token relay");
        const auto ids = batch.previous->accept_tokens.to(at::kCPU, at::kInt).contiguous();
        const auto counts = batch.previous->accept_lens.to(at::kCPU, at::kLong).contiguous();
        TORCH_CHECK(ids.numel() == bs * width && counts.numel() == bs,
            "NGRAM accepted-token relay differs from decode rows");
        tokens.assign(ids.const_data_ptr<std::int32_t>(),
                      ids.const_data_ptr<std::int32_t>() + ids.numel());
        for (std::int64_t row = 0; row < bs; ++row)
          lengths.push_back(static_cast<std::size_t>(counts.const_data_ptr<std::int64_t>()[row]));
      }
      proposals = draft.prepare_draft_tokens(batch.requests, {tokens, lengths});
      verify = std::make_shared<NgramVerifyInput>(verify_buffers.prepare(
          proposals.tree, f.seq_lens, prefix));
      f.forward_mode = ForwardMode::TARGET_VERIFY;
      f.input_ids = verify->draft_token;
      f.positions = verify->positions;
      f.out_cache_loc = eagle_device_attention(req_to_token,
          f.req_pool_indices.to(at::kLong), f.seq_lens, {}, bs, 0, width, 1, 0).cache_loc;
      target.prepare_mamba_track(f);
      f.spec_info = verify;
      // Target metadata/graph planning must see the new verify mode and tree.
      f.forward_metadata_ready = false;
    }

    auto target_result = target.forward(f, decode, batch.sampling);
    NgramGenerationResult result;
    result.output = std::move(target_result.output);
    result.sample = std::move(target_result.sample);
    result.accept_lens = at::ones({bs}, f.seq_lens.options().dtype(at::kInt));
    at::Tensor accepted;
    if (decode) {
      auto& logits = result.output.logits_output.next_token_logits;
      if (batch.grammar_barrier) batch.grammar_barrier();
      if (batch.sampling) {
        batch.sampling->apply_penalties_and_bias(logits, width, kernels);
        if (std::any_of(batch.sampling->grammars.begin(), batch.sampling->grammars.end(),
                        [](const auto* grammar) { return grammar != nullptr; })) {
          // Host corpus proposals: derive after target launch, with no device
          // readback or pending grammar barrier.
          const auto links = derive_ngram_tree_links(proposals.tree.mask, bs, width);
          const auto candidates = at::tensor(
              std::vector<std::int64_t>(proposals.tree.tokens.begin(), proposals.tree.tokens.end()),
              at::kLong).view({bs, width});
          apply_speculative_tree_grammar(logits, candidates,
              at::tensor(links.next_token, at::kLong).view({bs, width}),
              at::tensor(links.next_sibling, at::kLong).view({bs, width}),
              batch.sampling->grammars, kernels);
        }
      }
      const EagleSampleInput sample_input{verify->draft_token.view({bs, width}),
          verify->retrieve_index, verify->retrieve_next_token, verify->retrieve_next_sibling,
          verify->max_tree_depth()};
      auto sampled = eagle_sample(sample_input, logits, f.seq_lens, batch.sampling,
          ops, sampler, sample_buffers, &kernels, target.sync_acceptance);
      result.accept_lens = sampled.accept_lens();
      result.new_seq_lens = f.seq_lens + result.accept_lens;
      target.commit_mamba_states(f, result.accept_lens, sampled.accept_index, width);
      // -1 padding indexes the last predict row; counts delimit valid IDs.
      accepted = sampled.predict.flatten().index({sampled.accept_index.to(at::kLong)}).flatten();
      result.next_token_ids = accepted;
      target.move_accept_tokens(f, sampled.accept_index, sampled.num_correct_drafts);
      if (f.return_logprob)
        target.compute_logprobs(f, result.output, sampled.predict.flatten(), sampled.accept_index,
                               batch.sampling);
      if (on_publish) on_publish(result.new_seq_lens);
      draft.update_ngram_corpus();
      f.forward_mode = ForwardMode::DECODE;
    } else {
      result.next_token_ids = std::move(target_result.next_token_ids);
      result.new_seq_lens = f.seq_lens.clone();
      accepted = at::zeros({bs, width}, f.seq_lens.options().dtype(at::kInt));
      accepted.select(1, 0).copy_(result.next_token_ids);
      accepted = accepted.flatten();
      if (on_publish) on_publish(result.new_seq_lens);
    }
    result.speculative_num_draft_tokens = width;
    result.next_draft_input.draft_token_num = width;
    result.next_draft_input.new_seq_lens = result.new_seq_lens;
    result.next_draft_input.accept_tokens = accepted;
    result.next_draft_input.accept_lens = result.accept_lens;
    return result;
  }
};

NGRAMWorker::NGRAMWorker(NgramCorpusOptions options, const PackageKernels& kernels,
    const at::Device& device, std::int64_t capacity, at::Tensor table, Sampler* sampler,
    NgramTargetHooks hooks)
    : impl_(std::make_unique<Impl>(std::move(options), kernels, device, capacity,
                                 std::move(table), sampler, std::move(hooks))) {}
NGRAMWorker::~NGRAMWorker() = default;
NGRAMWorker::NGRAMWorker(NgramCorpusOptions options, ModelRunner& runner,
    bool enable_mamba_extra_buffer, std::int64_t mamba_track_interval)
    : NGRAMWorker(std::move(options), runner.package_kernels(), runner.device(),
        runner.state_slots() - 1, runner.request_pool()->req_to_token(), &runner.sampler(),
        bind_ngram_target_runtime(runner, enable_mamba_extra_buffer, mamba_track_interval)) {}
NgramGenerationResult NGRAMWorker::forward_batch_generation(NgramGenerationBatch batch,
    const std::function<void(const at::Tensor&)>& on_publish) {
  return impl_->forward(batch, on_publish);
}
void NGRAMWorker::clear_cache_pool() {
  impl_->draft.clear_cache_pool();
  if (target_) target_->clear_cache_pool();
}
NgramCorpus& NGRAMWorker::corpus() noexcept { return impl_->draft.corpus(); }
}  // namespace qvac_grid
