#include "qvac_grid/model_executor/model_runner.h"
#include "qvac_grid/layers/attention/dsa_attention_backend.h"
#include "qvac_grid/model_executor/prefill_cuda_graph_runner.h"
#include "qvac_grid/speculative/dflash_info.h"
#include "qvac_grid/entrypoints/http_json.h"
#include <iostream>
using namespace qvac_grid;
using V = json::Value;
namespace {
V arr(const std::vector<std::int64_t>& values) {
  V::Array out; for (auto v : values) out.emplace_back(v); return V(std::move(out));
}
V tensor(const at::Tensor& t) {
  if (!t.defined()) return {};
  auto flat = t.to(at::kLong).flatten().contiguous();
  return arr({flat.data_ptr<std::int64_t>(), flat.data_ptr<std::int64_t>() + flat.numel()});
}
V snapshot(const ForwardBatch& b) {
  return V(V::Object{
    {"mode", V(static_cast<std::int64_t>(b.forward_mode))}, {"bs", V(b.batch_size)},
    {"logical_mode", V(static_cast<std::int64_t>(b.logical_forward_mode()))},
    {"sum", V(b.seq_lens_sum)}, {"buffer", V(b.global_dp_buffer_len)},
    {"padding", V(static_cast<std::int64_t>(*b.dp_padding_mode))},
    {"counts", arr(*b.global_num_tokens_cpu)}, {"logprobs", arr(*b.global_num_tokens_for_logprob_cpu)},
    {"ids", tensor(b.input_ids)}, {"positions", tensor(b.positions)},
    {"slots", tensor(b.req_pool_indices)}, {"lengths", tensor(b.seq_lens)},
    {"cpu_lengths", arr(b.seq_lens_cpu)}, {"cpu_slots", arr(b.req_pool_indices_cpu)},
    {"cache", tensor(b.out_cache_loc)}, {"embeds", tensor(b.input_embeds)},
    {"mrope", tensor(b.mrope_positions)}, {"extend", tensor(b.extend_seq_lens)},
    {"prefix", tensor(b.extend_prefix_lens)}, {"track", tensor(b.mamba_track_mask)},
    {"count_gpu", tensor(b.global_num_tokens_gpu)}});
}
V run(const V& test) {
  const int tp = test.at("tp").integer(), dp = test.at("dp").integer(), rank = test.at("rank").integer();
  const auto ep = test.object().contains("ep") ? test.at("ep").integer() : 1;
  DpAttentionConfig config{ParallelTopology(tp, dp, ep), rank, 128, at::kBFloat16,
      test.at("hybrid").boolean(), test.at("force").boolean()};
  // A uniform verify block (DFLASH): counts are already scaled by its width.
  const auto width = test.object().contains("spec_width") ? test.at("spec_width").integer() : 0;
  if (width) {
    config.speculative = true;
    config.hybrid_ssm = test.at("hybrid_ssm").boolean();
  }
  ForwardBatch b;
  b.forward_mode = static_cast<ForwardMode>(test.at("mode").integer());
  b.is_extend_in_batch = test.at("extend_in_batch").boolean();
  std::vector<std::int64_t> counts;
  for (const auto& n : test.at("counts").array()) counts.push_back(n.integer());
  const auto n = counts[counts.size() == 1 ? 0 : config.topology.attn_dp_rank(rank)];
  b.batch_size = width ? n / width : is_decode(b.forward_mode) ? n : is_idle(b.forward_mode) ? 0 : 1;
  const auto bs = b.batch_size;
  b.input_ids = at::arange(n, at::kLong) + 10;
  b.positions = at::arange(n, at::kLong);
  b.input_embeds = at::arange(n * 2, at::kFloat).reshape({n, 2});
  if (width) b.spec_info = std::make_shared<DFlashVerifyInput>(b.input_ids, b.positions, width);
  else b.mrope_positions = at::arange(n * 3, at::kLong).reshape({3, n});
  b.req_pool_indices = at::arange(bs, at::kLong) + 1;
  b.seq_lens = at::full({bs}, 5, at::kLong);
  b.orig_seq_lens = b.seq_lens.clone();
  b.seq_lens_sum = bs * 5;
  b.seq_lens_cpu.assign(bs, 5);
  for (int i = 0; i < bs; ++i) b.req_pool_indices_cpu.push_back(i + 1);
  b.out_cache_loc = at::arange(n, at::kLong) + 20;
  b.mamba_track_mask = at::ones({bs}, at::kBool);
  b.global_num_tokens_cpu = counts;
  b.global_num_tokens_for_logprob_cpu = counts;
  b.global_num_tokens_gpu = at::tensor(counts, at::kLong);
  if (!width && is_extend(b.forward_mode)) {
    b.extend_num_tokens = n;
    b.extend_seq_lens = at::full({bs}, n, at::kInt);
    b.extend_prefix_lens = at::full({bs}, 2, at::kInt);
    b.extend_seq_lens_cpu = std::vector<std::int32_t>(bs, n);
    b.extend_prefix_lens_cpu = std::vector<std::int32_t>(bs, 2);
    b.extend_logprob_start_lens_cpu = std::vector<std::int32_t>(bs, 0);
  }
  b.mark_forward_metadata_ready();
  ModelRunnerOutput result;
  V before;
  const auto capacity = test.at("capacity").integer();
  std::vector<std::int64_t> prefill_buckets;
  if (test.object().contains("prefill_buckets"))
    for (const auto& size : test.at("prefill_buckets").array())
      prefill_buckets.push_back(size.integer());
  b.can_run_dp_prefill_cuda_graph = test.object().contains("prefill_vote") &&
      test.at("prefill_vote").boolean();
  const bool tolerates_sum_len = test.object().contains("prefill_sum_len") &&
      test.at("prefill_sum_len").boolean();
  // CPU differential tests batch arithmetic without inventing communicators.
  // Real runner planning/restoration is covered by dp_runner_tp*_dp*.
  b.prepare_mlp_sync_batch(config, 1, nullptr, capacity, prefill_buckets, tolerates_sum_len);
  if (test.object().contains("expected_graph") &&
      b.can_run_dp_prefill_cuda_graph != test.at("expected_graph").boolean())
    throw std::logic_error("DP prefill replay decision differs from the expected group vote");
  before = snapshot(b);
  result.logits_output.next_token_logits = b.input_ids.reshape({-1, 1});
  result.logits_output.hidden_states = b.input_embeds;
  b.post_forward_mlp_sync_batch(result.logits_output);
  // A verify batch's restored rows are what the worker reads: its mode,
  // requests and the trimmed logits/hidden rows.
  const auto after = width ? V(V::Object{{"mode", V(static_cast<std::int64_t>(b.forward_mode))},
      {"bs", V(b.batch_size)}}) : snapshot(b);
  return V(V::Object{{"before", before}, {"after", after},
      {"logits", tensor(result.logits_output.next_token_logits)},
      {"hidden", tensor(result.logits_output.hidden_states)}});
}
void speculative_geometry() {
  using Counts = std::vector<std::int64_t>;
  for (const auto dp : {2, 4}) {
    Counts requests(dp, 0), logprobs(dp, 0);
    requests[0] = 3;
    logprobs[0] = 2;
    if (dp == 4) requests[2] = logprobs[2] = 1;
    for (int rank = 0; rank < 4; ++rank) {
      DpAttentionConfig config{ParallelTopology(4, dp), rank, 128};
      config.hybrid_ssm = config.speculative = true;
      const auto local = requests[config.topology.attn_dp_rank(rank)];
      for (const auto mode : {ForwardMode::DECODE, ForwardMode::TARGET_VERIFY, ForwardMode::DRAFT_EXTEND_V2}) {
        const auto width = is_decode(mode) ? 1 : 4;
        ForwardBatch b;
        b.forward_mode = local ? mode : ForwardMode::IDLE;
        const auto original_mode = b.forward_mode;
        b.batch_size = local;
        b.input_ids = at::arange(local * width, at::kLong);
        b.positions = b.input_ids.clone();
        b.out_cache_loc = b.input_ids + 1;
        b.seq_lens = at::full({local}, 9, at::kLong);
        b.req_pool_indices = at::arange(local, at::kLong) + 1;
        b.seq_lens_cpu.assign(local, 9);
        b.req_pool_indices_cpu.assign(local, 1);
        if (is_draft_extend_v2(mode)) {
          b.extend_seq_lens = at::full({local}, width, at::kInt);
          b.extend_seq_lens_cpu = std::vector<std::int32_t>(local, width);
        }
        std::shared_ptr<DsaSpecInput> spec;
        if (is_target_verify(mode)) spec = std::make_shared<DsaSpecInput>();
        else spec = std::make_shared<DsaDraftInput>();
        spec->draft_token_num = width;
        b.spec_info = spec;
        b.init_speculative_mlp_sync_fields(requests, logprobs, true);
        if (b.max_dp_batch_size() != 3 || b.global_num_tokens_cpu->front() != 3 * width ||
            b.global_num_tokens_for_logprob_cpu->front() != 2 * width)
          throw std::logic_error("speculative DP confused request, token or projection counts");
        b.prepare_mlp_sync_batch(config, 1);
        if (!local && is_target_verify(mode) && b.forward_mode != mode)
          throw std::logic_error("hybrid verify lost its idle shard's mode");
        if (local && is_draft_extend_v2(mode) && !b.extend_seq_lens.eq(width).all().item<bool>())
          throw std::logic_error("padded draft extension lost the request width");
        LogitsProcessorOutput output;
        output.hidden_states = at::zeros({b.num_tokens(), 2});
        b.post_forward_mlp_sync_batch(output);
        if (b.forward_mode != original_mode || b.batch_size != local ||
            b.num_tokens() != local * width || output.hidden_states.size(0) != local * width)
          throw std::logic_error("speculative DP leaked padding into local acceptance rows");
        b.batch_size = 4;
        b.input_ids = at::zeros({4 * width}, at::kLong);
        const auto head_width = is_target_verify(mode) ? width : 1;
        b.init_dp_graph_counts(config, width, head_width);
        if (b.max_dp_batch_size() != 4 || *b.global_num_tokens_cpu != Counts(dp, 4 * width) ||
            *b.global_num_tokens_for_logprob_cpu != Counts(dp, 4 * head_width) ||
            b.global_dp_buffer_len != dp * 4 * width || b.dp_padding_mode != DpPaddingMode::MAX_LEN)
          throw std::logic_error("speculative DP capture counts differ from the fixed bucket");
      }
    }
  }
}
V prefill_capture(const V& test) {
  const auto tp = test.at("tp").integer(), dp = test.at("dp").integer();
  const auto rank = test.at("rank").integer(), rows = test.at("rows").integer();
  std::optional<DpAttentionConfig> config;
  if (dp > 1) config = DpAttentionConfig{ParallelTopology(tp, dp), rank, 128};
  PrefillCudaGraphRunner runner({rows}, {0}, rows, false, config);
  ForwardBatch batch;
  batch.forward_mode = ForwardMode::EXTEND;
  batch.input_ids = at::ones({rows}, at::kLong);
  const auto original = batch.input_ids;
  runner.prepare_capture_batch(batch, rows);
  if (!batch.input_ids.is_same(original) || batch.original_batch_size ||
      batch.original_num_tokens || batch.prefill_cuda_graph_num_tokens)
    throw std::runtime_error("capture geometry replaced model input or replay ownership");
  return V(V::Object{
      {"counts", batch.global_num_tokens_cpu ? arr(*batch.global_num_tokens_cpu) : V{}},
      {"gpu", tensor(batch.global_num_tokens_gpu)},
      {"logprob_gpu", tensor(batch.global_num_tokens_for_logprob_gpu)},
      {"buffer", V(batch.global_dp_buffer_len)},
      {"padding", batch.dp_padding_mode ? V(static_cast<std::int64_t>(*batch.dp_padding_mode)) : V{}},
      {"start", tensor(batch.dp_local_start_pos)}, {"local", tensor(batch.dp_local_num_tokens)}});
}
}
int main(int argc, char** argv) {
  try {
    const bool capture = argc > 1 && std::string_view(argv[1]) == "--prefill-capture";
    if (argc > 1 && !capture) {
      speculative_geometry();
      for (const int ep : {1, 2}) {
        for (const bool force_max : {false, true}) {
          for (int rank = 0; rank < 2; ++rank) {
            const bool packed = ep == 2 && !force_max;
            auto fields = json::parse(
                R"({"tp":2,"dp":2,"counts":[0,9],"hybrid":false,"extend_in_batch":true,"capacity":0,"prefill_vote":true,"prefill_buckets":[16]})").object();
            fields["ep"] = V(std::int64_t{ep});
            fields["rank"] = V(std::int64_t{rank});
            fields["mode"] = V(static_cast<std::int64_t>(rank ? ForwardMode::EXTEND : ForwardMode::IDLE));
            fields["force"] = V(force_max);
            fields["expected_graph"] = V(!packed);
            const auto output = run(V(std::move(fields)));
            const auto& before = output.at("before");
            const auto& counts = before.at("counts").array();
            if (counts[0].integer() != (packed ? 0 : 16) ||
                counts[1].integer() != (packed ? 9 : 16) ||
                before.at("buffer").integer() != (packed ? 9 : 32))
              throw std::logic_error("expert-parallel prefill lost the collective row layout");
          }
        }
      }
      for (const auto* counts : {"[0,3]", "[1,3]", "[3,0]", "[2,7]"}) {
        const auto v = json::parse(std::string("{\"tp\":4,\"dp\":2,\"rank\":0,\"mode\":") +
            (std::string(counts) == "[0,3]" ? "4" : "2") +
            ",\"counts\":" + counts + ",\"hybrid\":false,\"force\":false,\"extend_in_batch\":false,\"capacity\":0}");
        (void)run(v);
      }
      // Unequal shards choose one captured bucket only after a positive
      // group vote. Oversize, vetoed and SUM_LEN-safe bodies remain eager-sized.
      for (int policy = 0; policy < 4; ++policy) {
        const auto v = json::parse(std::string(
            R"({"tp":4,"dp":2,"rank":0,"mode":1,"counts":[1,9],"hybrid":false,"force":false,"extend_in_batch":true,"capacity":0,"prefill_vote":)") +
            (policy == 1 ? "false" : "true") + ",\"prefill_sum_len\":" +
            (policy == 2 ? "true" : "false") + ",\"prefill_buckets\":" +
            (policy == 3 ? "[2,4]}" : "[8,16,32]}"));
        const auto output = run(v);
        const auto& counts = output.at("before").at("counts").array();
        if (counts[0].integer() != (policy == 0 ? 16 : 2) ||
            counts[1].integer() != (policy == 0 ? 16 : 10) ||
            output.at("after").at("bs").integer() != 1)
          throw std::logic_error("DP prefill bucket vote/restoration mismatch");
      }
      std::cout << "DP batch idle/unequal rows and restoration pass\n"; return 0;
    }
    std::string line;
    while (std::getline(std::cin, line)) std::cout << http_json::serialize_json(
        capture ? prefill_capture(json::parse(line)) : run(json::parse(line))) << '\n';
  } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
