#include "qvac_grid/layers/logits_processor.h"
#include "qvac_grid/entrypoints/http_json.h"
#include "qvac_grid/layers/vocab_parallel_embedding.h"
#include <ATen/Parallel.h>
#include <iostream>
using namespace qvac_grid;
using V = json::Value;

void checks() {
  // Unequal prompt lengths would cause a different number of TP collectives
  // if each shard independently used the configured logprob chunk size.
  InputLogprobProcessor p(nullptr, 2);
  const auto hidden = at::arange(21, at::kFloat).reshape({7,3});
  const std::vector<InputLogprobRow> rows{{4, 1, 0, {0,1,2}}, {3, 3, 0, {}}};
  int calls = 0;
  auto logits = [&](const at::Tensor& x) { ++calls; return x; };
  const auto chunked = p.forward(hidden, rows, logits);
  TORCH_CHECK(calls == 2);
  calls = 0;
  const auto dp = p.forward(hidden, rows, logits, true);
  TORCH_CHECK(calls == 1 && at::equal(chunked.sampled_logits, dp.sampled_logits));
  TORCH_CHECK(chunked.token_logprobs == dp.token_logprobs);
  calls = 0;
  const auto empty = p.forward(hidden.narrow(0,0,0), {}, logits, true);
  TORCH_CHECK(calls == 1 && empty.sampled_logits.sizes() == at::IntArrayRef({0,3}));
  ForwardBatch idle;
  idle.forward_mode = ForwardMode::EXTEND;
  idle.original_forward_mode = ForwardMode::IDLE;
  idle.return_logprob = true; // dummy extend must not require prompt metadata
  TORCH_CHECK(LogitsMetadata::from_forward_batch(idle).forward_mode == ForwardMode::IDLE);
}
V run(const V& t) {
  if (t.object().contains("vocab")) {
    VocabParallelOptions options;
    const auto tp = t.at("tp").integer(), dp = t.at("dp").integer(), rank = t.at("rank").integer();
    options.tp_group = {rank, tp};
    options.attn_tp_group = LinearParallelGroup{rank % (tp / dp), tp / dp};
    options.enable_tp = t.at("enable_tp").boolean();
    options.use_attn_tp_group = t.at("use_attn").boolean();
    options.org_num_embeddings = t.at("org").integer();
    options.params_dtype = at::kFloat;
    const auto vocab = t.at("vocab").integer();
    options.padding_size = t.at("padding").integer();
    try {
      VocabParallelEmbedding embedding(vocab, 3, options);
      ParallelLMHead head(vocab, 3, options);
      auto weight = at::arange(*options.org_num_embeddings * 3, at::kFloat).reshape({-1, 3});
      embedding.weight_loader(embedding.param("weight"), weight, {});
      head.weight_loader(head.param("weight"), weight, {});
      TORCH_CHECK(at::equal(embedding.param("weight").data, head.param("weight").data));
      auto ids = at::arange(*options.org_num_embeddings, at::kLong);
      const auto& s = embedding.shard_indices();
      auto expected = weight.clone();
      expected.narrow(0, 0, s.org_vocab_start_index).zero_();
      expected.narrow(0, s.org_vocab_end_index, weight.size(0)-s.org_vocab_end_index).zero_();
      TORCH_CHECK(at::equal(embedding.forward(ids), expected));
      const auto group = embedding.tp_group();
      return V(V::Object{{"rank", V(group.rank_in_group)}, {"size", V(group.world_size)},
          {"padded", V(embedding.num_embeddings_padded())},
          {"indices", V(V::Array{V(s.padded_org_vocab_start_index), V(s.padded_org_vocab_end_index),
              V(s.padded_added_vocab_start_index), V(s.padded_added_vocab_end_index),
              V(s.org_vocab_start_index), V(s.org_vocab_end_index),
              V(s.added_vocab_start_index), V(s.added_vocab_end_index)})}});
    } catch (const std::invalid_argument&) { return V(V::Object{{"error", V(true)}}); }
  }
  std::vector<std::int64_t> counts;
  for (const auto& n : t.at("counts").array()) counts.push_back(n.integer());
  DpAttentionConfig config{ParallelTopology(t.at("tp").integer(), t.at("dp").integer()),
      t.at("rank").integer(), 3, at::kFloat};
  ForwardBatch b;
  b.global_num_tokens_for_logprob_gpu = at::tensor(counts, at::kLong);
  b.global_dp_buffer_len = t.at("capacity").integer();
  // Attention offsets must not leak into the compact logits row layout.
  b.dp_local_start_pos = at::scalar_tensor(1000, at::kLong);
  b.dp_local_num_tokens = at::scalar_tensor(1000, at::kLong);
  b.dp_padding_mode = DpPaddingMode::MAX_LEN;
  if (t.at("host").boolean()) b.global_num_tokens_for_logprob_cpu = counts;
  auto m = LogitsMetadata::from_forward_batch(b);
  const auto rows = m.compute_dp_attention_metadata(config);
  TORCH_CHECK(rows.dp_padding_mode == DpPaddingMode::SUM_LEN);
  return V(V::Object{{"start",V(rows.dp_local_start_pos.item<std::int64_t>())},
      {"count",V(rows.dp_local_num_tokens.item<std::int64_t>())},
      {"capacity",V(rows.global_dp_buffer_len)}});
}
int main() {
  try {
    at::set_num_threads(1);
    checks();
    std::string line;
    while (std::getline(std::cin,line)) std::cout << http_json::serialize_json(run(json::parse(line))) << '\n';
  } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
