#include "qvac_grid/layers/layer_boundary/residual.h"
#include "qvac_grid/model_executor/forward_batch.h"
#include "qvac_grid/distributed/nccl_group.h"
#include "qvac_grid/entrypoints/http_json.h"
#include <ATen/Parallel.h>
#include <iostream>

using namespace qvac_grid;
using namespace qvac_grid::layer_boundary;
namespace rb = qvac_grid::layer_boundary::residual_batch;
using V = json::Value;

struct Finalize : DeferredFinalize {
  at::Tensor value;
  int& count;
  Finalize(at::Tensor value, int& count) : value(std::move(value)), count(count) {}
  at::Tensor complete() override { ++count; return value * 2; }
};
template<class F> void rejects(F&& fn) {
  bool failed = false;
  try { fn(); } catch (const std::exception&) { failed = true; }
  TORCH_CHECK(failed);
}
void checks() {
  ForwardBatch batch;
  rb::start(batch);
  auto group = NcclGroup::create_process_group(0, 0, 1, ncclUniqueId{});
  auto value = at::tensor({1., 2., 3.});
  auto add = plain_add(group);
  auto copy = value.clone();
  TORCH_CHECK(add->update(copy, value).is_same(copy));
  TORCH_CHECK(at::equal(copy, value * 2));
  TORCH_CHECK(at::equal(add->slice_residual_attn_tp(value), value));
  rejects([&] { UnreducedOutput(value, {}, [](auto x){return x;}, [](auto x){return x;}); });
  auto declared = DeclaredSum{group, [](at::Tensor x) { return x; }};
  TORCH_CHECK(at::equal(declared.complete(value), value));
  auto token = std::make_shared<int>(42);
  std::weak_ptr<int> retained = token;
  auto update = std::make_shared<ResidualUpdate>(*add);
  update->update = [token](at::Tensor x, at::Tensor r) { return x + r + *token; };
  auto hidden = rb::stream_of(batch).record(value, update, declared);
  auto stale = hidden;
  update.reset(); token.reset();
  TORCH_CHECK(!retained.expired());
  rb::stream_of(batch).write(value.clone());
  TORCH_CHECK(retained.expired() && !buffer(stale).defined());
  rejects([&] { rb::stream_of(batch).check(stale); });

  // Completing a reduction invalidates the opaque handle but keeps its update.
  rb::start(batch);
  int calls = 0;
  hidden = rb::stream_of(batch).record(UnreducedOutput(value, {}, {},
      [&](auto x) { ++calls; return x * 2; }), add);
  stale = hidden;
  hidden = rb::complete_output(hidden, batch);
  TORCH_CHECK(calls == 1 && rb::stream_of(batch).pending->update == add);
  rb::complete_output(hidden, batch);
  TORCH_CHECK(calls == 1);
  rejects([&] { rb::stream_of(batch).check(stale); });
  rb::clear(batch);
  TORCH_CHECK(!buffer(stale).defined());

  // Invocation bindings preserve all capabilities and do not retain a binder.
  auto binding = std::make_shared<ResidualUpdate>(*add);
  for (int field = 0; field < 5; ++field) {
    binding->bind = [add, field](ForwardBatch&, const std::any&) {
      auto bound = std::make_shared<ResidualUpdate>(*add);
      bool* flags[]{&bound->is_plain_add, &bound->applied_at_exit, &bound->outlives_layer,
                    &bound->writes_stream, &bound->quantized_sum};
      *flags[field] = !*flags[field];
      return bound;
    };
    rejects([&] { bind_update(binding, batch); });
  }
  binding->bind = [add](ForwardBatch&, const std::any& context) {
    auto bound = std::make_shared<ResidualUpdate>(*add);
    const int live = std::any_cast<int>(context);
    bound->update = [live](at::Tensor x, at::Tensor r) { return x + r + live; };
    return bound;
  };
  auto live = bind_update(binding, batch, 7);
  TORCH_CHECK(at::equal(live->update(value, value), value * 2 + 7));
  rb::start(batch);
  rejects([&] { rb::stream_of(batch).record(value, binding); });
  auto bound = std::make_shared<ResidualUpdate>(*live);
  bound->replay_update = binding;
  batch.residual_stream = std::make_shared<ResidualStream>(value);
  hidden = rb::stream_of(batch).record(value.clone(), bound);
  auto handoff = rb::export_replay_handoff(hidden, batch);
  hidden = rb::import_replay_handoff(handoff, batch, 9);
  TORCH_CHECK(at::equal(rb::stream_of(batch).pending->update->update(value, value), value * 2 + 9));
  rb::clear(batch);

  // Terminal norm receives the pair before any rounding/materialized snapshot.
  auto residual = value.clone();
  batch.residual_stream = std::make_shared<ResidualStream>(residual);
  hidden = rb::stream_of(batch).record(value, add);
  bool capture = false;
  auto normalized = rb::final_norm(hidden, batch, [&](auto x, auto r) {
    TORCH_CHECK(x.is_same(value) && r.is_same(residual) && !batch.residual_stream);
    return std::pair{x + r + 10, x + r};
  }, [&](const auto& written) { capture = true; TORCH_CHECK(at::equal(written, value * 2)); });
  TORCH_CHECK(capture && at::equal(normalized, value * 2 + 10));
  auto empty = value.narrow(0,0,0);
  rb::set_written(empty, batch);
  rb::final_norm(empty, batch, [](auto, auto) -> std::pair<at::Tensor,at::Tensor> {
    throw std::runtime_error("empty norm must be skipped");
  }, {}, {}, true);

  // Clearing after a failed terminal norm releases all invocation state.
  rb::set_written(value, batch);
  rejects([&] { rb::final_norm(value, batch, [](auto, auto) -> std::pair<at::Tensor,at::Tensor> {
    throw std::runtime_error("norm failed");
  }); });
  TORCH_CHECK(!batch.residual_stream);
}

V values(const at::Tensor& value) {
  if (!value.defined()) return V();
  V::Array result;
  for (std::int64_t i = 0; i < value.numel(); ++i) result.emplace_back(value.flatten()[i].item<double>());
  return V(std::move(result));
}
V run(const V& test) {
  ForwardBatch batch;
  rb::start(batch);
  auto value = at::tensor({1., 2., 3.});
  auto residual = test.at("residual").boolean() ? at::tensor({10., 20., 30.}) : at::Tensor{};
  rb::stream_of(batch).residual = residual;
  auto update = std::make_shared<ResidualUpdate>(*plain_add());
  update->is_plain_add = test.at("plain").boolean();
  int calls = 0;
  auto complete = [&](at::Tensor x) { ++calls; x.mul_(2); return x; };
  const auto kind = test.at("kind").string();
  LayerOutput hidden;
  if (kind == "written") hidden = rb::stream_of(batch).write(value);
  else if (kind == "initial") hidden = value;
  else if (kind == "declared") hidden = rb::stream_of(batch).record(value, update, DeclaredSum{{}, complete});
  else if (kind == "unreduced") hidden = rb::stream_of(batch).record(UnreducedOutput(value, {}, {}, complete), update);
  else if (kind == "dp") hidden = rb::stream_of(batch).record(UnreducedOutput(value, {}, complete), update);
  else if (kind == "finalize") hidden = rb::stream_of(batch).record(std::make_shared<Finalize>(value, calls), update);
  else hidden = rb::stream_of(batch).record(value, update);
  auto stale = hidden;
  V::Array trace;
  for (const auto& item : test.at("actions").array()) {
    const auto action = item.string();
    V::Object event;
    try {
      if (action == "snapshot") event["value"] = values(rb::snapshot(hidden, batch));
      else if (action == "complete") { hidden = rb::complete_output(hidden, batch); event["value"] = values(buffer(hidden)); }
      else if (action == "stale") rb::stream_of(batch).check(stale);
      else if (action == "wrong") rb::stream_of(batch).check(value.clone());
      else if (action == "input") {
        auto [out, r] = rb::stream_of(batch).input(hidden);
        event["wrapped"] = V(!std::holds_alternative<at::Tensor>(out));
        event["residual"] = values(r);
      } else if (action == "write") hidden = rb::stream_of(batch).write(value.clone());
      else if (action == "again") hidden = rb::stream_of(batch).record(value.clone(), update);
      else if (action == "fold") { hidden = rb::fold(hidden, batch); event["value"] = values(buffer(hidden)); }
      else if (action == "replay") {
        const auto handoff = rb::export_replay_handoff(hidden, batch);
        hidden = rb::import_replay_handoff(handoff, batch);
      } else if (action == "export") {
        auto [out, r] = rb::stream_of(batch).export_output(hidden, true);
        event["wrapped"] = V(!std::holds_alternative<at::Tensor>(out));
        event["residual"] = values(r);
      } else if (action == "final") {
        event["value"] = values(rb::final_norm(hidden, batch, [](auto x, auto r) {
          auto written = r.defined() ? x + r : x;
          return std::pair{written * 3, written};
        }));
      } else if (action == "take") hidden = rb::take_output(hidden, batch);
      else if (action == "clear") rb::clear(batch);
      else throw std::runtime_error("unknown action");
    } catch (const std::exception&) { event = V::Object{{"error", V(true)}}; }
    event["calls"] = V(static_cast<std::int64_t>(calls));
    event["stream"] = V(bool(batch.residual_stream));
    if (batch.residual_stream) {
      event["pending"] = V(bool(batch.residual_stream->pending));
      event["owed"] = V(batch.residual_stream->pending && batch.residual_stream->pending->has_owed());
      event["state_residual"] = values(batch.residual_stream->residual);
    }
    event["stale_buffer"] = values(buffer(stale));
    trace.emplace_back(std::move(event));
  }
  return V(std::move(trace));
}
int main() {
  try {
    at::set_num_threads(1);
    checks();
    std::string line;
    while (std::getline(std::cin, line)) std::cout << http_json::serialize_json(run(json::parse(line))) << '\n';
  } catch (const std::exception& error) { std::cerr << error.what() << '\n'; return 1; }
}
