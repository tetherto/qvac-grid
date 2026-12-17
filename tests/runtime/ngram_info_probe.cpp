#include "qvac_grid/speculative/ngram_info.h"
#include "qvac_grid/entrypoints/http_json.h"

#include <iostream>
#include <iterator>

using qvac_grid::json::Value;
namespace {
at::Tensor tensor(const Value& value) {
  if (value.is_null()) return {};
  std::vector<std::int64_t> values;
  for (const auto& n : value.array()) values.push_back(n.is_boolean() ? n.boolean() : n.integer());
  return at::tensor(values, at::kLong);
}
Value array(const at::Tensor& value) {
  if (!value.defined()) return {};
  const auto flat = value.to(at::kLong).flatten().contiguous();
  Value::Array result;
  for (std::int64_t i=0; i<flat.numel(); ++i) result.emplace_back(flat.const_data_ptr<std::int64_t>()[i]);
  return Value(std::move(result));
}
qvac_grid::NgramVerifyInput relay(const Value& value, std::int64_t width) {
  qvac_grid::NgramVerifyInput result;
  result.draft_token_num = width;
  result.future_indices = tensor(value.at("future_indices"));
  result.new_seq_lens = tensor(value.at("new_seq_lens"));
  result.accept_tokens = tensor(value.at("accept_tokens"));
  result.accept_lens = tensor(value.at("accept_lens"));
  return result;
}
Value snapshot(const qvac_grid::NgramVerifyInput& input) {
  return Value(Value::Object{{"future_indices", array(input.future_indices)},
      {"new_seq_lens", array(input.new_seq_lens)}, {"accept_tokens", array(input.accept_tokens)},
      {"accept_lens", array(input.accept_lens)}, {"draft_token", array(input.draft_token)},
      {"max_tree_depth", Value(input.max_tree_depth())}, {"tree_topk", Value(input.tree_topk())},
      {"num_tokens_per_req", Value(input.num_tokens_per_req())},
      {"num_tokens_for_logprob_per_req", Value(input.num_tokens_for_logprob_per_req())}});
}
}  // namespace
int main() {
  try {
    const std::string input{std::istreambuf_iterator<char>(std::cin), {}};
    const auto scenario = qvac_grid::json::parse(input);
    const auto width = scenario.at("width").integer();
    if (scenario.object().contains("attention")) {
      qvac_grid::NgramVerifyInput state;
      state.draft_token_num = width;
      state.custom_mask = tensor(scenario.at("mask")).to(at::kBool);
      const auto original = state.custom_mask.clone();
      const auto* address = state.custom_mask.const_data_ptr();
      const auto table = tensor(scenario.at("table")).reshape({
          scenario.at("table_rows").integer(), scenario.at("table_width").integer()})
          .to(scenario.at("table_int32").boolean() ? at::kInt : at::kLong);
      const auto rows = tensor(scenario.at("rows"));
      const auto lengths = tensor(scenario.at("lengths"));
      std::int64_t calls = 0;
      qvac_grid::TreeSpecInput& phase = state;
      auto args = phase.generate_attn_arg_prefill(rows, lengths, lengths.sum().item<std::int64_t>(),
          [&](const auto& indices, const auto& widened, const auto& indptr, const auto& out) {
            ++calls;
            TORCH_CHECK(at::equal(rows, indices) && at::equal(widened, lengths + width));
            TORCH_CHECK(indptr.scalar_type() == at::kInt && out.scalar_type() == at::kInt);
            for (std::int64_t i = 0; i < rows.numel(); ++i)
              out.slice(0, indptr[i].template item<std::int64_t>(),
                           indptr[i + 1].template item<std::int64_t>())
                  .copy_(table[rows[i].template item<std::int64_t>()]
                      .slice(0, 0, widened[i].template item<std::int64_t>()));
          });
      TORCH_CHECK(phase.is_verify_input() && calls == 1 &&
          state.custom_mask.const_data_ptr() == address && at::equal(state.custom_mask, original));
      TORCH_CHECK(at::equal(state.qo_indptr, args.qo_indptr));
      std::cout << qvac_grid::http_json::serialize_json(Value(Value::Object{
          {"kv_indices", array(args.kv_indices)}, {"kv_indptr", array(args.kv_indptr)},
          {"qo_indptr", array(args.qo_indptr)}, {"custom_mask", array(args.custom_mask)}})) << '\n';
      return 0;
    }
    auto state = relay(scenario.at("initial"), width);
    state.draft_token = at::arange(width, at::kLong);
    Value::Array results{snapshot(state)};
    for (const auto& op : scenario.at("operations").array()) {
      try {
        if (op.at("op").string() == "filter") {
          auto indices = tensor(op.at("indices"));
          if (op.object().contains("boolean")) indices = indices.to(at::kBool);
          state.filter_batch(indices);
        } else state.merge_batch(relay(op.at("other"), width));
        results.push_back(snapshot(state));
      } catch (const std::exception&) {
        results.emplace_back(Value::Object{{"error", Value(true)}});
      }
    }
    std::cout << qvac_grid::http_json::serialize_json(Value(std::move(results))) << '\n';
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
