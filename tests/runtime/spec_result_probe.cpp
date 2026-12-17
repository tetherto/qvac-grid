#include "qvac_grid/managers/scheduler_components/batch_result_processor.h"
#include "qvac_grid/entrypoints/http_json.h"
#include "qvac_grid/model_executor/constrained_decoding.h"
#include "qvac_grid/sampling/grammar_accept.h"
#include <ATen/Parallel.h>
#include <iostream>

using namespace qvac_grid;
using V = json::Value;
namespace {
std::vector<std::int64_t> numbers(const V& input) {
  std::vector<std::int64_t> out;
  for (const auto& value : input.array()) out.push_back(value.integer());
  return out;
}
V array(std::span<const std::int64_t> values) {
  V::Array out;
  for (auto value : values) out.emplace_back(value);
  return V(std::move(out));
}
V nested(const std::vector<std::vector<std::int64_t>>& values) {
  V::Array out;
  for (const auto& row : values) out.push_back(array(row));
  return V(std::move(out));
}
at::Tensor tensor(const V& v, at::ScalarType dtype) {
  const auto values = numbers(v);
  // Host views are accepted; do not require contiguous input for resolution.
  auto out = at::zeros({static_cast<std::int64_t>(values.size()) * 2}, at::kLong);
  auto view = out.slice(0, 0, out.numel(), 2);
  if (!values.empty()) view.copy_(at::tensor(values, at::kLong));
  return dtype == at::kLong ? view : view.to(dtype);
}
struct Grammar final : TokenConstraint {
  std::int64_t stop = -1, reject = -1;
  bool fatal = false;
  std::vector<std::int64_t> accepted;
  void accept(std::uint32_t token) override {
    if (token == reject) {
      if (fatal) throw std::runtime_error("unexpected matcher failure");
      throw GrammarAcceptError("rejected token");
    }
    accepted.push_back(token);
  }
  bool completed() const override { return terminated(); }
  bool terminated() const override { return !accepted.empty() && accepted.back() == stop; }
  void fill_bitmask_cpu(at::Tensor&) override { throw std::logic_error("unexpected mask"); }
  bool accept_speculative(std::uint32_t) override { throw std::logic_error("unexpected proposal"); }
  void rollback_speculative(std::uint32_t) override { throw std::logic_error("unexpected rollback"); }
};
V grammar_case(const V& c) {
  GenerationBatchResult result;
  result.next_token_ids = tensor(c.at("tokens"), at::kLong);
  if (!c.at("accepted").is_null()) result.accept_lens = tensor(c.at("accepted"), at::kInt);
  result.speculative_num_draft_tokens = c.at("width").integer();
  if (!c.at("stride").is_null()) result.speculative_output_stride = c.at("stride").integer();
  result.grammar_advanced = c.at("advanced").boolean();
  result.host_copy_done = std::make_shared<HostCopyDone>();
  result.host_copy_done->set_done(c.at("copy_error").boolean()
      ? std::make_exception_ptr(std::runtime_error("copy failed")) : nullptr);
  const auto n = c.at("live").array().size();
  std::vector<Grammar> grammars(n);
  std::vector<GrammarResultRow> rows;
  V::Array finishes, iterations;
  for (std::size_t i = 0; i < n; ++i) {
    auto& grammar = grammars[i];
    grammar.stop = c.at("stop").integer(); grammar.reject = c.at("reject").integer();
    grammar.fatal = c.at("fatal").boolean();
    rows.push_back({c.at("grammar").array()[i].boolean() ? &grammar : nullptr,
        c.at("live").array()[i].boolean(), c.at("chunked").integer() == static_cast<std::int64_t>(i),
        [&, i](const FinishReason& reason) {
          finishes.emplace_back(V::Array{V(static_cast<std::int64_t>(i)),
              V(reason.message), V(static_cast<std::int64_t>(reason.status_code.value())), V(reason.err_type.value())});
        }});
  }
  for (int iteration = 0; iteration < 2; ++iteration) {
    V error;
    try {
      advance_grammar_fsm(result, static_cast<ForwardMode>(c.at("mode").integer()),
          c.at("has_grammar").boolean(), rows);
    } catch (const std::exception& e) { error = V(std::string(e.what())); }
    V retained;
    if (result.grammar_retained_tokens) {
      V::Array values;
      for (const auto& row : *result.grammar_retained_tokens)
        values.push_back(row ? array(*row) : V());
      retained = V(std::move(values));
    }
    V::Array accepted;
    for (const auto& grammar : grammars) accepted.push_back(array(grammar.accepted));
    iterations.emplace_back(V::Array{V(result.grammar_advanced), retained, V(accepted), V(finishes), error});
  }
  return V(iterations);
}
}
int main() {
  at::set_num_threads(1);
  for (std::string line; std::getline(std::cin, line);) {
    try {
      const auto c = json::parse(line);
      if (c.object().contains("mode")) {
        std::cout << http_json::serialize_json(grammar_case(c)) << '\n';
        continue;
      }
      GenerationBatchResult result;
      result.next_token_ids = tensor(c.at("tokens"), at::kLong);
      result.accept_lens = tensor(c.at("accepted"), at::kInt);
      if (!c.at("width").is_null()) result.speculative_num_draft_tokens = c.at("width").integer();
      if (!c.at("stride").is_null()) result.speculative_output_stride = c.at("stride").integer();
      result.num_non_draft_tokens_per_req = c.at("non_draft").integer();
      if (!c.at("blocks").is_null()) result.block_accept_lens = tensor(c.at("blocks"), at::kInt);
      if (!c.at("caps").is_null()) result.cap_lens = tensor(c.at("caps"), at::kLong);
      const auto n = c.at("live").array().size();
      std::vector<SpecDecodeStats> stats(n);
      std::vector<std::int64_t> committed(n, 100);
      V::Array events, iterations;
      std::vector<SpecDecodeResultRow> rows;
      for (std::size_t i = 0; i < n; ++i) {
        const bool live = c.at("live").array()[i].boolean();
        rows.push_back({live, c.at("grammar").array()[i].boolean(),
            live ? &stats[i] : nullptr, live ? std::function<void(std::int64_t)>([&, i](auto count) {
              events.emplace_back(V::Array{V(std::string("commit")), V(static_cast<std::int64_t>(i)), V(count)});
              committed[i] += count;
            }) : std::function<void(std::int64_t)>{}});
      }
      SpecDecodeResultServices services;
      services.snapshot_spec_decode_metrics = [&] {
        events.emplace_back(V::Array{V(std::string("snapshot")), V(result.num_correct_drafts)});
      };
      services.on_verify_complete_cpu = [&](auto correct, auto count) {
        events.emplace_back(V::Array{V(std::string("adaptive")), array(correct), V(static_cast<std::int64_t>(count))});
      };
      services.advance_grammar_fsm = [&] {
        events.emplace_back(V::Array{V(std::string("grammar")), V(result.grammar_advanced)});
        if (result.grammar_advanced) return;
        result.grammar_retained_tokens.emplace(n);
        for (std::size_t i = 0; i < n; ++i)
          if (!c.at("retained").array()[i].is_null())
            (*result.grammar_retained_tokens)[i] = numbers(c.at("retained").array()[i]);
        result.grammar_advanced = true;
      };
      for (int iteration = 0; iteration < 2; ++iteration) {
        const auto tokens = resolve_spec_v2_tokens(result, rows, services);
        V::Array request_stats;
        for (std::size_t i = 0; i < n; ++i) {
          const auto& s = stats[i];
          request_stats.emplace_back(V::Array{V(committed[i]), V(s.spec_verify_ct),
              V(s.spec_num_correct_drafts), array(s.spec_correct_drafts_histogram),
              V(s.spec_num_block_accept_tokens), V(s.spec_num_cap_tokens), array(s.spec_cap_lens_histogram)});
        }
        iterations.emplace_back(V::Array{nested(tokens), array(*result.num_correct_drafts_per_req_cpu),
            V(result.num_correct_drafts), V(result.num_block_accept_tokens), V(result.num_cap_tokens),
            V(request_stats), V(events)});
      }
      std::cout << http_json::serialize_json(V(iterations)) << '\n';
    } catch (const std::runtime_error& e) {
      if (std::string(e.what()) != "speculative result is missing a positive output row stride") throw;
      std::cout << http_json::serialize_json(V(V::Array{V(std::string(e.what()))})) << '\n';
    }
  }
}
