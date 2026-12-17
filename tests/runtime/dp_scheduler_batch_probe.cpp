#include "qvac_grid/managers/scheduler_components/dp_attn.h"
#include "qvac_grid/entrypoints/http_json.h"
#include "qvac_grid/model_executor/forward_batch.h"
#include "qvac_grid/multimodal/multimodal.h"
#include <string_view>
#include <iostream>
using namespace qvac_grid;
using Value = json::Value;
namespace {
template<class T> Value array(const T& values) {
  Value::Array a;
  for (auto value : values) a.emplace_back(static_cast<std::int64_t>(value));
  return Value(std::move(a));
}
Value run(const Value& test) {
  std::optional<ScheduleBatch> batch;
  if (!test.at("mode").is_null()) {
    batch.emplace();
    batch->forward_mode = static_cast<ForwardMode>(test.at("mode").integer());
    batch->extend_logprob_start_lens.emplace();
    for (const auto& value : test.at("rows").array()) {
      const auto& a = value.array();
      batch->reqs.push_back(std::make_shared<Req>(a[4].boolean() ? "HEALTH_CHECK_x" : "request",
                                                std::vector<SchedulerTokenId>{65}, 4));
      batch->prefix_lens.push_back(a[0].integer());
      batch->extend_lens.push_back(a[1].integer());
      batch->extend_logprob_start_lens->push_back(a[2].integer());
      batch->seq_lens.push_back(a[3].integer());
    }
  }
  const bool shutdown = test.at("shutdown").boolean();
  const bool disable_graph = test.at("disable_graph").boolean();
  const auto local = SchedulerDPAttnAdapter::local_row(batch ? &*batch : nullptr, shutdown,
                                                     disable_graph);
  int calls = 0;
  SchedulerDPAttnAdapter adapter(
      ParallelTopology(test.at("tp").integer(), test.at("dp").integer()),
      [&](const auto& row) {
        ++calls;
        if (row != local.to_wire()) throw std::runtime_error("row changed at exchange");
        std::vector<MLPSyncBatchRow::Wire> rows;
        for (const auto& value : test.at("peers").array()) {
          MLPSyncBatchRow::Wire wire{};
          for (std::size_t i = 0; i < wire.size(); ++i) wire[i] = value.array().at(i).integer();
          rows.push_back(wire);
        }
        return rows;
      }, test.at("gather").boolean(), disable_graph);
  const auto info = adapter.prepare_mlp_sync_batch(batch, shutdown);
  Value out_batch;
  if (batch && !info.any_shutting_down) out_batch = Value(Value::Object{
    {"mode", Value(static_cast<std::int64_t>(batch->forward_mode))},
    {"tokens", array(*batch->global_num_tokens)},
    {"logprobs", array(*batch->global_num_tokens_for_logprob)},
    {"extend", Value(batch->is_extend_in_batch)},
    {"decode_graph", Value(batch->can_run_decode_cuda_graph)},
    {"prefill_graph", Value(batch->can_run_dp_prefill_cuda_graph)}});
  return Value(Value::Object{{"row", array(local.to_wire())}, {"batch", std::move(out_batch)},
      {"shutdown", Value(info.any_shutting_down)}, {"calls", Value(std::int64_t{calls})}});
}
Value convert(const Value& test) {
  if (test.at("mode").is_null()) {
    std::optional<ScheduleBatch> empty;
    SchedulerDPAttnAdapter::maybe_convert_decode_to_extend(empty);
    if (empty) throw std::runtime_error("conversion fabricated an idle batch");
    return {};
  }
  ScheduleBatch plan;
  plan.forward_mode = static_cast<ForwardMode>(test.at("mode").integer());
  plan.is_extend_in_batch = test.at("extend").boolean();
  plan.can_run_dp_prefill_cuda_graph = test.at("graph").boolean();
  plan.is_prefill_only = true;
  for (const auto& n : test.at("lengths").array()) {
    plan.reqs.push_back(std::make_shared<Req>("row", std::vector<SchedulerTokenId>{65}, 4));
    plan.seq_lens.push_back(n.integer());
    plan.input_ids.push_back(66);
    plan.req_pool_indices.push_back(plan.reqs.size());
    plan.out_cache_loc.push_back(plan.reqs.size());
  }
  plan.chunked_req = plan.reqs.front();
  if (!test.at("counts").is_null()) {
    plan.global_num_tokens.emplace();
    for (const auto& n : test.at("counts").array()) plan.global_num_tokens->push_back(n.integer());
    plan.global_num_tokens_for_logprob = plan.global_num_tokens;
  }
  std::optional<ScheduleBatch> worker{plan};
  SchedulerDPAttnAdapter::maybe_convert_decode_to_extend(worker, test.at("coordination").boolean());
  const bool changed = worker->forward_mode != plan.forward_mode;
  if (worker->input_ids != plan.input_ids || worker->out_cache_loc != plan.out_cache_loc ||
      worker->req_pool_indices != plan.req_pool_indices || worker->reqs != plan.reqs ||
      !plan.chunked_req || !plan.is_prefill_only || plan.extend_num_tokens)
    throw std::runtime_error("conversion changed request/token/KV or original plan ownership");
  if (changed) {
    auto forward = ForwardBatch::init_new(*worker, at::Device(at::kCPU));
    for (std::size_t i = 0; i < plan.batch_size(); ++i)
      if (forward.positions[i].item<std::int64_t>() != plan.seq_lens[i] - 1)
        throw std::runtime_error("converted forward lost decode positions");
    forward.global_num_tokens_cpu = std::vector<std::int64_t>{static_cast<std::int64_t>(plan.batch_size()), 12};
    forward.global_num_tokens_for_logprob_cpu = forward.global_num_tokens_cpu;
    forward.global_num_tokens_gpu = at::zeros({2}, at::kLong);
    DpAttentionConfig config{ParallelTopology(2, 2), 0, 128, at::kBFloat16, false, true};
    forward.prepare_mlp_sync_batch(config, 1);
    if (forward.logical_forward_mode() != ForwardMode::EXTEND || forward.num_tokens() != 12 ||
        forward.batch_size != static_cast<std::int64_t>(plan.batch_size()))
      throw std::runtime_error("scheduler conversion did not survive physical MLP padding");
  }
  return Value(Value::Object{
      {"mode", Value(static_cast<std::int64_t>(worker->forward_mode))},
      {"chunked", Value(bool(worker->chunked_req))}, {"prefill_only", Value(worker->is_prefill_only)},
      {"prefix", changed ? array(worker->prefix_lens) : Value{}},
      {"lengths", changed ? array(worker->extend_lens) : Value{}},
      {"logprob_start", changed ? array(*worker->extend_logprob_start_lens) : Value{}},
      {"tokens", changed ? Value(*worker->extend_num_tokens) : Value{}}});
}
// Local prefill CUDA-graph vote: the vote plus the query handed to the
// runner's can_replay_locally (null when the vote never consulted it).
Value prefill_vote(const Value& test) {
  std::optional<ScheduleBatch> batch;
  if (!test.at("mode").is_null()) {
    batch.emplace();
    batch->forward_mode = static_cast<ForwardMode>(test.at("mode").integer());
    const auto size = test.at("batch_size").integer();
    for (std::int64_t i = 0; i < size; ++i) {
      batch->reqs.push_back(std::make_shared<Req>("request", std::vector<SchedulerTokenId>{65}, 4));
      if (i == 0 && test.at("mm").boolean())
        batch->reqs.back()->mm_inputs = std::make_shared<MultimodalProcessorOutput>();
    }
    batch->num_prefill_reqs = static_cast<std::size_t>(test.at("prefill_reqs").integer());
    if (test.at("embeds").boolean()) batch->input_embeds = std::make_shared<at::Tensor>();
    if (test.at("replace").boolean()) batch->replace_embeds = std::make_shared<at::Tensor>();
    batch->return_logprob = test.at("logprob").boolean();
    batch->has_grammar = test.at("grammar").boolean();
  }
  PrefillCudaGraphVote vote;
  std::optional<PrefillReplayQuery> seen;
  const bool replay = test.at("replay").boolean();
  if (test.at("runner").boolean())
    vote.can_replay_locally = [&](const PrefillReplayQuery& query) { seen = query; return replay; };
  vote.breakable = test.at("breakable").boolean();
  vote.speculative = test.at("spec").boolean();
  vote.uses_ssm_state = test.at("ssm").boolean();
  const bool result = local_prefill_cuda_graph_vote(
      batch ? &*batch : nullptr, test.at("num_tokens").integer(), vote);
  Value query;
  if (seen) query = Value(Value::Object{
      {"batch_size", Value(seen->batch_size)},
      {"num_tokens", seen->num_tokens ? Value(*seen->num_tokens) : Value{}},
      {"input_embeds", Value(seen->input_embeds)}, {"replace_embeds", Value(seen->replace_embeds)},
      {"is_target_verify", Value(seen->is_target_verify)}, {"is_mixed", Value(seen->is_mixed)},
      {"packed_prefill", Value(seen->packed_prefill)}});
  return Value(Value::Object{{"vote", Value(result)}, {"query", std::move(query)}});
}
}
int main(int argc, char** argv) {
  try {
    std::string line;
    const std::string_view mode = argc > 1 ? argv[1] : "";
    while (std::getline(std::cin, line)) {
      const auto test = json::parse(line);
      std::cout << http_json::serialize_json(mode == "--prefill-vote" ? prefill_vote(test)
          : argc > 1 ? convert(test) : run(test)) << '\n';
    }
  } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
