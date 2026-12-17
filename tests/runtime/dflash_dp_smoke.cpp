// DFLASH with attention DP on CPU: the draft's linear group, the verify graph
// vote (idle and mixed guards), the idle shard's verify batch through the
// shared MLP-sync preparation, the full embedding table assembly, the shared
// TARGET_VERIFY graph runner under DP, and the prefill locations an
// MLP-synchronized target forward leaves padded.
#include <numeric>
#include "qvac_grid/model_executor/cuda_graph_runner.h"
#include "qvac_grid/entrypoints/http_json.h"
#include "qvac_grid/layers/dp_attention.h"
#include "qvac_grid/layers/logits_processor.h"
#include "qvac_grid/distributed/nccl_group.h"
#include "qvac_grid/speculative/dflash_embedding.h"
#include "qvac_grid/speculative/dflash_info.h"
#include "qvac_grid/speculative/dflash_worker_v2.h"
#include "qvac_grid/layers/vocab_parallel_embedding.h"
#include <algorithm>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

using namespace qvac_grid;
namespace {
void require(bool ok, const std::string& what) {
  if (!ok) throw std::runtime_error(what);
}
template <class F> bool throws(F f) {
  try { f(); } catch (const std::exception&) { return true; }
  return false;
}
using Counts = std::vector<std::int64_t>;
constexpr std::int64_t kBlock = 8;  // the GLM DFlash2 draft's block width

void draft_group() {
  const auto tp = NcclGroup::create_process_group(0, 0, 1, ncclUniqueId{});
  const auto attention = NcclGroup::create_process_group(0, 0, 1, ncclUniqueId{});
  auto group = dflash_draft_tp_group(tp, tp, false);
  require(group.rank_in_group == 0 && group.world_size == 1 && !group.communicator,
          "without DP the draft keeps the target's TP partition and process group");
  group = dflash_draft_tp_group(tp, attention, true);
  require(group.world_size == 1 && group.communicator == attention,
          "under DP the draft reduces over the attention-TP group");
  require(throws([&] { (void)dflash_draft_tp_group(tp, nullptr, true); }),
          "DP draft without an attention group");
  group = dflash_draft_tp_group(nullptr, nullptr, false);
  require(group.world_size == 1 && !group.communicator, "replicated draft without a TP group");
}

void graph_vote() {
  SpeculativeDpStep step{{2, 1}, {2, 1}, true, false};
  require(dflash_dp_verify_graph_vote(step), "busy shards with a positive vote replay");
  require(!dflash_dp_verify_graph_vote(step, true), "mixed guard");
  step.num_tokens = {2, 0};
  require(!dflash_dp_verify_graph_vote(step), "idle guard");
  require(dflash_dp_verify_graph_vote(step, false, true), "padded idle verify graph");
  require(!dflash_dp_verify_graph_vote(step, true, true), "mixed idle verify must run eager");
  step.num_tokens = {0, 3};
  require(dflash_dp_verify_graph_vote(step, false, true), "dense verify with an idle shard replays");
  step.num_tokens = {1, 2};
  require(dflash_dp_verify_graph_vote(step, false, true), "dense verify with all shards busy replays");
  step.num_tokens = {2, 3};
  require(dflash_dp_draft_graph_eligible(step, 3, 4), "dense round with capacity on every shard");
  require(!dflash_dp_draft_graph_eligible(step, 2, 3), "full peer keeps the local draft eager");
  require(!dflash_dp_draft_graph_eligible(step, 3, 3), "full local shard keeps its draft eager");
  step.num_tokens = {2, 0};
  require(dflash_dp_draft_graph_eligible(step, 2, 2), "low-load round retains independent draft replay");
  require(!dflash_dp_draft_graph_eligible(step, 0, 2), "idle shard has no draft");
  step.num_tokens = {0, 0};
  require(!dflash_dp_verify_graph_vote(step, false, true), "no work on any shard");
  step.num_tokens = {-1, 1};
  require(!dflash_dp_verify_graph_vote(step, false, true), "invalid shard count");
  step.num_tokens = {2, 1};
  step.can_run_decode_cuda_graph = false;
  require(!dflash_dp_verify_graph_vote(step), "MIN-reduced vote");
}

// The idle verify through the shared prepare/post pair the worker's eager DP
// verify runs.
void idle_verify(std::int64_t dp, const Counts& requests, bool hybrid, std::int64_t rows,
                 DpPaddingMode mode) {
  auto batch = dflash_idle_verify_batch(at::Device(at::kCPU), kBlock);
  require(is_idle(batch.forward_mode) && batch.batch_size == 0 && batch.num_tokens() == 0 &&
          !batch.can_run_decode_cuda_graph && batch.decode_cuda_graph_token_width == kBlock &&
          batch.capture_hidden_mode == CaptureHiddenMode::FULL && batch.spec_info &&
          batch.spec_info->num_tokens_per_req() == kBlock &&
          batch.spec_info->num_tokens_for_logprob_per_req() == kBlock &&
          !batch.spec_info->is_draft_input(), "idle verify batch geometry");
  DpAttentionConfig config{ParallelTopology(4, dp), 4 - 1, 128};
  config.speculative = true;
  config.hybrid_ssm = hybrid;
  require(requests[config.topology.attn_dp_rank(config.tp_rank)] == 0, "test shard must be idle");
  batch.init_speculative_mlp_sync_fields(requests, requests,
      dflash_dp_verify_graph_vote({requests, requests, true, false}));
  require(!batch.can_run_decode_cuda_graph && batch.max_dp_batch_size() ==
          *std::max_element(requests.begin(), requests.end()), "idle shard is forced eager");
  for (std::size_t i = 0; i < requests.size(); ++i)
    require((*batch.global_num_tokens_cpu)[i] == requests[i] * kBlock &&
            (*batch.global_num_tokens_for_logprob_cpu)[i] == requests[i] * kBlock,
            "counts scale by the block width");
  batch.prepare_mlp_sync_batch(config, 1);
  require(batch.dp_padding_mode == mode, "idle shard padding mode");
  require(batch.batch_size == rows && batch.num_tokens() == rows * kBlock,
          "idle shard rows are the padded request count");
  require(batch.forward_mode == (hybrid ? ForwardMode::TARGET_VERIFY : ForwardMode::IDLE),
          "a hybrid target relabels the idle shard's verify");
  LogitsProcessorOutput output;
  output.next_token_logits = at::zeros({batch.num_tokens(), 3});
  output.hidden_states = at::zeros({batch.num_tokens(), 2});
  batch.post_forward_mlp_sync_batch(output);
  require(is_idle(batch.forward_mode) && batch.batch_size == 0 && batch.num_tokens() == 0 &&
          output.next_token_logits.size(0) == 0 && output.hidden_states.size(0) == 0,
          "idle shard publishes no rows");
}

void busy_verify() {
  // TP4 DP2, shards with 2 and 1 requests: both pad to 2 requests (MAX_LEN).
  for (const std::int64_t rank : {0, 2}) {
    DpAttentionConfig config{ParallelTopology(4, 2), rank, 128};
    config.speculative = config.hybrid_ssm = true;
    const Counts requests{2, 1};
    const auto local = requests[config.topology.attn_dp_rank(rank)];
    ForwardBatch committed;
    committed.device = at::Device(at::kCPU);
    committed.forward_mode = ForwardMode::DECODE;
    committed.batch_size = local;
    committed.seq_lens = at::full({local}, 9, at::kLong);
    committed.req_pool_indices = at::arange(local, at::kLong) + 1;
    committed.seq_lens_cpu.assign(local, 9);
    committed.req_pool_indices_cpu.assign(local, 1);
    committed.out_cache_loc = at::arange(local * kBlock, at::kLong) + 30;
    auto ids = at::arange(local * kBlock, at::kLong) + 100;
    DFlashVerifyInput input(ids, ids - 100, kBlock);
    auto batch = input.prepare_forward_batch(dflash_verify_host_bounds(committed, kBlock), nullptr, {});
    batch.init_speculative_mlp_sync_fields(requests, requests,
        dflash_dp_verify_graph_vote({requests, requests, true, false}));
    require(batch.can_run_decode_cuda_graph && batch.max_dp_batch_size() == 2,
            "busy shards vote for the bucket of the largest request count");
    batch.prepare_mlp_sync_batch(config, 1);
    require(batch.dp_padding_mode == DpPaddingMode::MAX_LEN && batch.batch_size == 2 &&
            batch.num_tokens() == 2 * kBlock && is_target_verify(batch.forward_mode),
            "busy verify pads to tokens / width requests");
    LogitsProcessorOutput output;
    output.next_token_logits = at::arange(batch.num_tokens(), at::kFloat).unsqueeze(1);
    output.hidden_states = output.next_token_logits.clone();
    batch.post_forward_mlp_sync_batch(output);
    require(batch.batch_size == local && batch.num_tokens() == local * kBlock &&
            batch.positions.size(0) == local * kBlock &&
            output.hidden_states.size(0) == local * kBlock &&
            output.next_token_logits.size(0) == local * kBlock,
            "verify logits and hidden states trim to bs x block");
  }
}

void embedding_table() {
  for (const std::int64_t world : {1, 2, 4}) {
    for (const auto& [vocab, org] : std::vector<std::pair<std::int64_t, std::int64_t>>{
             {100, 100}, {1016, 1000}, {37, 37}, {64, 64}}) {
      std::vector<at::Tensor> shards;
      std::vector<std::unique_ptr<VocabParallelEmbedding>> layers;
      for (std::int64_t rank = 0; rank < world; ++rank) {
        VocabParallelOptions options;
        options.params_dtype = at::kFloat;
        options.org_num_embeddings = org;
        options.padding_size = 8;
        options.tp_group = {rank, world};
        layers.push_back(std::make_unique<VocabParallelEmbedding>(vocab, 3, options));
        auto& weight = layers.back()->param("weight").data;
        weight.fill_(-1);
        const auto s = layers.back()->shard_indices();
        require(s.org_vocab_start_index == layers.back()->shard_indices_of(rank).org_vocab_start_index &&
                s.added_vocab_end_index == layers.back()->shard_indices_of(rank).added_vocab_end_index,
                "shard_indices_of agrees with the constructed shard");
        for (auto v = s.org_vocab_start_index; v < s.org_vocab_end_index; ++v)
          weight[v - s.org_vocab_start_index].fill_(static_cast<double>(v));
        for (auto v = s.added_vocab_start_index; v < s.added_vocab_end_index; ++v)
          weight[s.num_org_elements_padded() + v - s.added_vocab_start_index].fill_(static_cast<double>(v));
        shards.push_back(weight);
      }
      const auto& first = *layers.front();
      at::Tensor full = world == 1 ? gather_vocab_parallel_table(first, nullptr)
                                   : assemble_vocab_parallel_table(first, at::stack(shards));
      const auto expected = at::arange(vocab, at::kFloat).unsqueeze(1).expand({vocab, 3});
      require(full.sizes() == expected.sizes() && at::equal(full, expected),
              "full table rows are the global vocabulary, world " + std::to_string(world) +
              " vocab " + std::to_string(vocab));
      if (world == 1 && vocab == org)
        require(full.data_ptr() == shards.front().data_ptr(), "one-rank table is its weight");
      if (world > 1)
        require(throws([&] { (void)gather_vocab_parallel_table(first, nullptr); }),
                "a sharded table needs its vocabulary group");
    }
  }
}

void compact_counts() {
  const Counts counts{0, kBlock, 0, kBlock};
  for (int rank = 0; rank < 4; ++rank) {
    DpAttentionConfig dp{ParallelTopology(4,4),rank,128};
    ForwardBatch fixed, live;
    fixed.forward_mode = ForwardMode::TARGET_VERIFY;
    fixed.batch_size = 1;
    fixed.input_ids = at::zeros({kBlock},at::kLong);
    fixed.init_dp_graph_counts(dp,kBlock,kBlock);
    fixed.init_compact_verify_counts(dp,2);
    require(fixed.global_dp_buffer_len == 2*kBlock && fixed.dp_padding_mode == DpPaddingMode::SUM_LEN,
            "compact verify FFN must contain exactly two windows");
    auto saved_count = fixed.dp_local_num_tokens;
    auto saved_offset = fixed.dp_local_start_pos;
    auto rotated = counts;
    for (int replay = 0; replay < 4; ++replay) {
      live.global_num_tokens_gpu = at::tensor(rotated,at::kLong);
      live.global_num_tokens_for_logprob_gpu = live.global_num_tokens_gpu.clone();
      fixed.stage_compact_verify_counts(live,rank,true);
      require(saved_count.item<int64_t>() == rotated[rank] &&
              saved_offset.item<int64_t>() == std::accumulate(rotated.begin(),rotated.begin()+rank,int64_t{0}) &&
              at::equal(fixed.global_num_tokens_for_logprob_gpu, live.global_num_tokens_gpu),
              "compact replay must restage offsets and counts in captured storage");
      std::rotate(rotated.begin(),rotated.begin()+1,rotated.end());
    }
  }
}

void graph_runner() {
  const std::vector<std::int64_t> buckets{1, 2, 4, 8};
  CudaGraphRunner::BucketFactory factory = [](const DecodeGraphKey&, c10::MempoolId_t) {
    return std::unique_ptr<CudaGraphBucket>();
  };
  CudaGraphRunner runner(buckets, c10::MempoolId_t{1, 0}, factory, {0},
                         ForwardMode::TARGET_VERIFY, kBlock, true);
  ForwardBatch batch;
  batch.forward_mode = ForwardMode::TARGET_VERIFY;
  batch.batch_size = 1;
  batch.original_global_num_tokens_cpu = Counts{3, 1};
  require(runner.replay_batch_size(batch) == 4, "DP verify replays pad(max raw request count)");
  batch.decode_cuda_graph_token_width = kBlock;
  batch.can_run_decode_cuda_graph = true;
  require(!runner.can_run_graph(batch), "an uncaptured bucket is never replayed");
}

void prefill_locations() {
  // A DP target forward pads out_cache_loc and leaves it padded (no spec
  // input), while trimming its hidden states: the context write needs the
  // pre-forward locations, whose length the trimmed hidden rows match.
  DpAttentionConfig config{ParallelTopology(4, 2), 0, 128};
  config.max_len_with_idle = true;
  ForwardBatch b;
  b.forward_mode = ForwardMode::EXTEND;
  b.is_extend_in_batch = true;
  const std::int64_t n = 5;
  b.batch_size = 1;
  b.input_ids = at::arange(n, at::kLong);
  b.positions = at::arange(n, at::kLong);
  b.out_cache_loc = at::arange(n, at::kLong) + 20;
  b.req_pool_indices = at::ones({1}, at::kLong);
  b.seq_lens = at::full({1}, n, at::kLong);
  b.seq_lens_cpu = {n};
  b.req_pool_indices_cpu = {1};
  b.seq_lens_sum = n;
  b.extend_num_tokens = n;
  b.extend_seq_lens = at::full({1}, n, at::kInt);
  b.extend_prefix_lens = at::zeros({1}, at::kInt);
  b.extend_seq_lens_cpu = std::vector<std::int32_t>{static_cast<std::int32_t>(n)};
  b.extend_prefix_lens_cpu = std::vector<std::int32_t>{0};
  b.extend_logprob_start_lens_cpu = std::vector<std::int32_t>{0};
  b.global_num_tokens_cpu = Counts{n, 0};
  b.global_num_tokens_for_logprob_cpu = Counts{1, 0};
  b.global_num_tokens_gpu = at::tensor(*b.global_num_tokens_cpu, at::kLong);
  const auto locations = b.out_cache_loc;
  const auto positions = b.positions;
  b.prepare_mlp_sync_batch(config, 1);
  require(b.dp_padding_mode == DpPaddingMode::MAX_LEN && b.num_tokens() == 6,
          "extend pads to attention-TP-aligned MAX_LEN rows");
  LogitsProcessorOutput output;
  output.hidden_states = at::zeros({b.num_tokens(), 2});
  b.post_forward_mlp_sync_batch(output);
  require(output.hidden_states.size(0) == n && b.out_cache_loc.size(0) == 6 &&
          locations.size(0) == n && positions.size(0) == n &&
          at::equal(b.positions, positions),
          "local locations match the trimmed hidden rows; the batch keeps padded locations");
}
// dflash_dp_embedding_differential.py: per-rank shards filled with
// rank * 10000 + row * 10 + column, reassembled into the full table.
int table_probe() {
  for (std::string line; std::getline(std::cin, line);) {
    const auto test = json::parse(line);
    const auto world = test.at("tp").integer(), hidden = test.at("hidden").integer();
    std::vector<std::unique_ptr<VocabParallelEmbedding>> layers;
    std::vector<at::Tensor> shards;
    for (std::int64_t rank = 0; rank < world; ++rank) {
      VocabParallelOptions options;
      options.params_dtype = at::kFloat;
      options.org_num_embeddings = test.at("org").integer();
      options.padding_size = test.at("padding").integer();
      options.tp_group = {rank, world};
      layers.push_back(std::make_unique<VocabParallelEmbedding>(test.at("vocab").integer(), hidden, options));
      auto& weight = layers.back()->param("weight").data;
      weight.copy_(rank * 10000 + at::arange(weight.size(0), at::kFloat).unsqueeze(1) * 10 +
                   at::arange(hidden, at::kFloat));
      shards.push_back(weight);
    }
    const auto full = (world == 1 ? gather_vocab_parallel_table(*layers.front(), nullptr)
        : assemble_vocab_parallel_table(*layers.front(), at::stack(shards))).to(at::kLong).contiguous();
    json::Value::Array values;
    for (std::int64_t i = 0; i < full.numel(); ++i) values.emplace_back(full.data_ptr<std::int64_t>()[i]);
    std::cout << http_json::serialize_json(json::Value(json::Value::Object{
        {"rows", json::Value(full.size(0))}, {"values", json::Value(std::move(values))}})) << '\n';
  }
  return 0;
}
}  // namespace

int main(int argc, char** argv) {
  if (argc > 1 && std::string(argv[1]) == "--table") {
    try { return table_probe(); } catch (const std::exception& error) {
      std::cerr << error.what() << '\n';
      return 1;
    }
  }
  try {
    draft_group();
    graph_vote();
    // TP4 DP2, one request on shard 0: MAX_LEN, one padding request.
    idle_verify(2, {1, 0}, true, 1, DpPaddingMode::MAX_LEN);
    idle_verify(2, {1, 0}, false, 1, DpPaddingMode::MAX_LEN);
    // TP4 DP4, one busy shard: SUM_LEN, no rows (the worker forwards IDLE).
    idle_verify(4, {1, 0, 0, 0}, true, 0, DpPaddingMode::SUM_LEN);
    idle_verify(4, {2, 2, 0, 0}, true, 2, DpPaddingMode::MAX_LEN);
    busy_verify();
    embedding_table();
    compact_counts();
    graph_runner();
    prefill_locations();
    std::cout << "DFLASH attention-DP helpers pass\n";
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
  return 0;
}
