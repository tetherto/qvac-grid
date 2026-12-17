#pragma once
#include "qvac_grid/layers/logits_processor.h"
#include "qvac_grid/layers/vocab_parallel_embedding.h"
#include <numeric>

inline void check_dp_logits(const std::shared_ptr<qvac_grid::NcclGroup>& tp,
    const std::shared_ptr<qvac_grid::NcclGroup>& attention,
    const qvac_grid::ParallelTopology& topology, qvac_grid::PackageKernels& kernels) {
  using namespace qvac_grid;
  const auto rank = tp->rank(), slot = topology.attn_dp_rank(rank);
  const auto stream = c10::cuda::getStreamFromPool(false, tp->devices().front());
  const c10::cuda::CUDAStreamGuard guard(stream);
  for (const auto dtype : {at::kFloat, at::kBFloat16}) {
    auto options = at::TensorOptions().device(at::kCUDA, tp->devices().front()).dtype(dtype);
    const auto vocab = tp->world_size() * 3 - 1; // exercise padded vocab after scatter
    DpAttentionConfig config{topology, rank, 3, dtype};
    LogitsProcessor processor({.vocab_size=vocab, .final_logit_softcapping=4.0,
        .logit_scale=0.5, .enable_dp_attention=true}, &kernels, 2,
        DpAttentionLogitsContext{config, tp, attention});
    for (int mode = 0; mode < 3; ++mode) {
      std::vector<std::int64_t> counts(topology.attn_dp_size());
      for (std::int64_t d = 0; d < topology.attn_dp_size(); ++d) counts[d] = (d + mode) % 4;
      const auto total = std::accumulate(counts.begin(), counts.end(), std::int64_t{0});
      auto hidden = at::full({3,3}, slot + 1, options);
      LogitsMetadata metadata;
      metadata.forward_mode = mode == 0 ? ForwardMode::DECODE :
          mode == 1 ? ForwardMode::EXTEND : ForwardMode::IDLE;
      // EXTEND pruning takes the last of each one-token request. IDLE may
      // still carry padded rows, which scatter must zero.
      metadata.extend_seq_lens = at::ones({3}, options.dtype(at::kInt));
      metadata.global_num_tokens_for_logprob_gpu = at::tensor(counts, at::kLong).to(options.device());
      metadata.global_num_tokens_for_logprob_cpu = counts;
      metadata.global_dp_buffer_len = total + 4;
      int head_calls = 0;
      auto head = [&](const at::Tensor& input) {
        ++head_calls;
        const auto expected_rows = topology.attn_dp_size() > 1 ? total : 3;
        TORCH_CHECK(input.size(0) == expected_rows, "DP head not compacted before projection");
        return (input + rank).contiguous();
      };
      auto gather = [&](const std::vector<at::Tensor>& shards) {
        TORCH_CHECK(shards.front().scalar_type() == dtype, "DP logits cast before collective");
        return tp->all_gather(shards.front());
      };
      at::Tensor output;
      auto forward = [&] { output = processor.forward(hidden, metadata, {head}, gather).next_token_logits; };
      auto expected = [&] {
        std::vector<at::Tensor> pieces;
        for (int r = 0; r < tp->world_size(); ++r) pieces.push_back((hidden + r) * 0.5);
        auto value = at::cat(pieces, 1).narrow(1,0,vocab).to(at::kFloat);
        if (topology.attn_dp_size() > 1 && counts[slot] < 3) value.narrow(0, counts[slot], 3-counts[slot]).zero_();
        return 4.0 * at::tanh(value / 4.0);
      };
      forward();
      TORCH_CHECK(head_calls == 1 && at::allclose(output, expected(), 1e-5, 1e-6),
          "DP eager logits mismatch: dp=",topology.attn_dp_size()," rank=",rank,
          " mode=",mode," dtype=",dtype," actual=",output," expected=",expected());
      // No host counts during graph replay; retain a fixed global capacity
      // and rotate device counts without changing the sum or launch shape.
      metadata.global_num_tokens_for_logprob_cpu.reset();
      metadata.global_dp_buffer_len = total;
      at::cuda::CUDAGraph graph;
      graph.capture_begin(); forward(); graph.capture_end();
      for (int replay=0; replay<3; ++replay) {
        std::rotate(counts.begin(), counts.begin()+1, counts.end());
        metadata.global_num_tokens_for_logprob_gpu.copy_(at::tensor(counts, at::kLong).to(options.device()));
        graph.replay();
        TORCH_CHECK(at::allclose(output, expected(), 1e-5, 1e-6), "DP graph logits/offset mismatch");
      }
    }
    // Shards select different counts of input-logprob rows (including idle).
    // A local chunk-size decision here would issue unequal TP collectives.
    std::vector<std::int64_t> counts(topology.attn_dp_size());
    for (std::int64_t d=0; d<topology.attn_dp_size(); ++d) counts[d] = d == 0 ? 0 : d+3;
    const auto local_rows = counts[slot];
    auto hidden = at::full({local_rows,3}, slot+1, options);
    LogitsMetadata m;
    m.forward_mode = local_rows ? ForwardMode::EXTEND : ForwardMode::IDLE;
    m.extend_return_logprob = local_rows > 0;
    if (local_rows) m.input_logprob_rows = {{local_rows,0,0,std::vector<std::int64_t>(local_rows,0)}};
    m.global_num_tokens_for_logprob_cpu = counts;
    m.global_num_tokens_for_logprob_gpu = at::tensor(counts,at::kLong).to(options.device());
    int calls = 0;
    const auto head = [&](const at::Tensor& input) { ++calls; return (input+rank).contiguous(); };
    const auto gather = [&](const std::vector<at::Tensor>& shards) { return tp->all_gather(shards.front()); };
    const auto actual = processor.forward(hidden,m,{head},gather);
    TORCH_CHECK(calls == 1, "DP logprob path issued multiple head collectives");
    m.global_num_tokens_for_logprob_cpu.reset(); m.global_num_tokens_for_logprob_gpu = at::Tensor{};
    LogitsProcessor local({.vocab_size=vocab,.final_logit_softcapping=4.0,.logit_scale=0.5}, &kernels, 2);
    const auto full_head = [&](const at::Tensor& input) {
      std::vector<at::Tensor> shards;
      for (int r=0; r<tp->world_size(); ++r) shards.push_back(input+r);
      return at::cat(shards,1);
    };
    const auto expected = local.forward(hidden,m,{full_head});
    TORCH_CHECK(at::allclose(actual.next_token_logits,expected.next_token_logits,1e-5,1e-6));
    TORCH_CHECK(actual.input_token_logprobs == expected.input_token_logprobs);
  }
}

inline void check_attention_local_vocab(const std::shared_ptr<qvac_grid::NcclGroup>& tp,
    const std::shared_ptr<qvac_grid::NcclGroup>& attention,
    const qvac_grid::ParallelTopology& topology, qvac_grid::PackageKernels& kernels) {
  using namespace qvac_grid;
  const auto rank = tp->rank(), slot = topology.attn_dp_rank(rank);
  const auto stream = c10::cuda::getStreamFromPool(false, tp->devices().front());
  const c10::cuda::CUDAStreamGuard guard(stream);
  constexpr std::int64_t vocab = 128, width = 32;
  TORCH_CHECK(!make_logits_gatherer(tp, kernels, 128, 0, 0, true),
      "attention-local head must not allocate a parent-TP multimem gatherer");
  for (const auto dtype : {at::kFloat, at::kBFloat16}) {
    auto options = at::TensorOptions().device(at::kCUDA, tp->devices().front()).dtype(dtype);
    VocabParallelOptions layer_options;
    layer_options.params_dtype = dtype;
    layer_options.device = options.device();
    layer_options.tp_group = {rank, tp->world_size()};
    layer_options.use_attn_tp_group = true;
    layer_options.attn_tp_group = LinearParallelGroup{attention->rank(), attention->world_size()};
    layer_options.kernels = &kernels;
    VocabParallelEmbedding embedding(vocab, width, layer_options);
    ParallelLMHead head(vocab, width, layer_options);
    auto weight = (at::arange(vocab * width, options).remainder(17) / 16).reshape({vocab,width});
    embedding.weight_loader(embedding.param("weight"), weight, {});
    head.weight_loader(head.param("weight"), weight, {});
    DpAttentionConfig config{topology, rank, width, dtype};
    LogitsProcessor processor({.vocab_size=vocab,.final_logit_softcapping=4.0,
        .logit_scale=0.5,.enable_dp_attention=true,.enable_dp_lm_head=true}, &kernels, 2,
        DpAttentionLogitsContext{config,tp,attention});
    const auto forbidden_gather = [](const std::vector<at::Tensor>&) -> at::Tensor {
      throw std::runtime_error("attention-local head called parent TP gather");
    };
    {
      // One attention group prefills a real request. Its idle peers carry
      // dummy rows through the MLP and have no local vocabulary projection.
      ForwardBatch batch;
      batch.forward_mode = ForwardMode::EXTEND;
      batch.is_extend_in_batch = true;
      batch.capture_hidden_mode = CaptureHiddenMode::FULL;
      batch.extend_seq_lens = at::full({1}, 3, options.dtype(at::kInt));
      if (slot != 0) {
        batch.original_forward_mode = ForwardMode::IDLE;
        batch.original_num_tokens = 0;
      }
      const auto hidden = at::ones({3, width}, options);
      int calls = 0;
      auto output = processor.forward(hidden, LogitsMetadata::from_forward_batch(batch),
          {[&](const at::Tensor& rows) { ++calls; return head.logits(rows); }}, forbidden_gather);
      TORCH_CHECK(calls == (slot == 0) && output.next_token_logits.size(0) == (slot == 0) &&
          output.next_token_logits.size(1) == vocab && output.next_token_logits.scalar_type() == at::kFloat,
          "attention-local prefill projected padding on an idle shard");
      TORCH_CHECK(at::equal(output.hidden_states, hidden), "FULL capture changed before DP restoration");
      if (slot == 0) {
        auto expected = 4.0 * at::tanh((at::matmul(hidden.narrow(0, 2, 1), weight.t()) * 0.5).to(at::kFloat) / 4.0);
        TORCH_CHECK(at::allclose(output.next_token_logits, expected, 1e-5, 1e-6));
      }
    }
    for (const auto count : {std::int64_t{0}, slot+1}) {
      auto ids = (at::arange(count, options.dtype(at::kLong)) + slot*13).remainder(vocab);
      auto hidden = embedding.forward(ids);
      std::vector<at::Tensor> partials{hidden}; attention->all_reduce_sum(partials);
      hidden = partials.front();
      TORCH_CHECK(at::equal(hidden, weight.index_select(0, ids)), "attention-local embedding mixed shards");
      LogitsMetadata m; m.forward_mode = count ? ForwardMode::DECODE : ForwardMode::IDLE;
      at::Tensor output;
      auto forward = [&] { output = processor.forward(hidden,m,
          {[&](const at::Tensor& input) { return head.logits(input); }},forbidden_gather).next_token_logits; };
      auto expected = [&] { return 4.0 * at::tanh((at::matmul(hidden,weight.t()) * 0.5).to(at::kFloat) / 4.0); };
      forward();
      TORCH_CHECK(at::allclose(output,expected(),1e-5,1e-6), "attention-local eager logits mismatch");
      at::cuda::CUDAGraph graph;
      graph.capture_begin(); forward(); graph.capture_end();
      for (int replay=0; replay<3; ++replay) {
        hidden.fill_(slot+replay+1);
        graph.replay();
        TORCH_CHECK(at::allclose(output,expected(),1e-5,1e-6), "attention-local graph logits mismatch");
      }
    }
    // Different DP shards execute different numbers of logprob chunks.
    // All attention peers have identical rows, so this needs no parent vote.
    const auto count = slot == 0 ? 0 : slot+3;
    auto hidden = at::full({count,width},slot+1,options);
    LogitsMetadata m; m.forward_mode = count ? ForwardMode::EXTEND : ForwardMode::IDLE;
    m.extend_return_logprob = count > 0;
    if (count) m.input_logprob_rows = {{count,0,0,std::vector<std::int64_t>(count,0)}};
    int calls = 0;
    auto actual = processor.forward(hidden,m,{[&](const at::Tensor& input) {
      ++calls; return head.logits(input);
    }},forbidden_gather);
    TORCH_CHECK(calls == (count ? (count+1)/2 : 1), "attention-local input logprobs lost chunking");
    LogitsProcessor reference({.vocab_size=vocab,.final_logit_softcapping=4.0,.logit_scale=0.5},&kernels,2);
    auto expected = reference.forward(hidden,m,{[&](const at::Tensor& x) { return at::matmul(x,weight.t()); }});
    TORCH_CHECK(at::allclose(actual.next_token_logits,expected.next_token_logits,1e-5,1e-6));
    TORCH_CHECK(actual.input_token_logprobs == expected.input_token_logprobs);

    // The unequal-width destination-list branch is column-major.
    // Exercise the raw head contract independently of padded embedding weights.
    const auto odd_vocab = attention->world_size()*3+1;
    LogitsProcessor uneven({.vocab_size=odd_vocab,.enable_dp_attention=true,.enable_dp_lm_head=true},
        &kernels,2,DpAttentionLogitsContext{config,tp,attention});
    for (const auto rows : {std::int64_t{0},slot+2}) {
      auto values = at::arange(rows*odd_vocab,options).reshape({rows,odd_vocab});
      auto input = at::zeros({rows,width},options);
      auto slices = at::tensor_split(values,attention->world_size(),-1);
      const auto local = slices[attention->rank()].contiguous();
      LogitsMetadata decode; decode.forward_mode = ForwardMode::DECODE;
      at::Tensor output;
      auto forward = [&] { output = uneven.forward(input,decode,
          {[&](const at::Tensor&) { return local; }},forbidden_gather).next_token_logits; };
      forward();
      TORCH_CHECK(at::equal(output,values.to(at::kFloat)), "unequal attention vocabulary gather mismatch");
      at::cuda::CUDAGraph graph;
      graph.capture_begin(); forward(); graph.capture_end(); graph.replay();
      TORCH_CHECK(at::equal(output,values.to(at::kFloat)), "unequal attention vocabulary graph mismatch");
    }
  }
}
