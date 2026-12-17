#include "qvac_grid/layers/layer_boundary/row_transport.h"
#include "qvac_grid/model_executor/forward_batch.h"
#include "qvac_grid/distributed/nccl_group.h"
#include "qvac_grid/entrypoints/http_json.h"
#include <ATen/Parallel.h>
#include <iostream>

using namespace qvac_grid;
using namespace qvac_grid::layer_boundary;
using V = json::Value;
V values(const at::Tensor& value) {
  if (!value.defined()) return V();
  V::Array result;
  for (std::int64_t i = 0; i < value.numel(); ++i) result.emplace_back(value.flatten()[i].item<double>());
  return V(std::move(result));
}
struct Invocation : ComputeTransport {
  V::Array events;
  std::string fault;
  void event(const char* name) {
    events.emplace_back(std::string(name));
    if (fault == name) throw std::runtime_error(name);
  }
  void enter_scope() override { event("enter"); }
  void exit_scope(std::exception_ptr error) override { event(error ? "exit_error" : "exit"); }
  void release() override { event("release"); input = at::Tensor{}; }
  ProducerOutput prepare_output(ProducerOutput output) override { event("prepare"); return output; }
  ProducerOutput return_output(ProducerOutput output) override {
    event("return");
    if (auto* value = std::get_if<at::Tensor>(&output)) return *value * 3;
    return output;
  }
};
struct Finalize : DeferredFinalize {
  Invocation& invocation;
  at::Tensor value;
  Finalize(Invocation& invocation, at::Tensor value) : invocation(invocation), value(std::move(value)) {}
  at::Tensor complete() override { invocation.event("complete"); return value * 2; }
};
V run(const V& test) {
  bool failed = false;
  auto inv = std::make_shared<Invocation>();
  TransportRows rows{Layout{1}, Layout{static_cast<std::uint8_t>(test.at("compute").integer())}, Layout{1}, {}, {}};
  if (test.at("group").boolean()) rows.group = SumGroup::MOE_OUTPUT;
  if (test.at("decode").boolean()) rows.decode_group = SumGroup::ATTN_TP;
  inv->rows = rows;
  inv->defers_sum = test.at("defer").boolean();
  inv->sum_in_return = test.at("sum_return").boolean();
  inv->is_overlapped = test.at("overlap").boolean();
  std::optional<TransportRows> overlap;
  if (test.at("overlap_declared").boolean()) overlap = rows;
  if (test.at("mismatch").boolean()) inv->rows.returned = Layout{4};
  try { validate_invocation(*inv, rows, overlap); } catch (const std::exception&) { failed = true; }
  if (test.at("validation").boolean()) return V(failed);

  ForwardBatch batch;
  residual_batch::start(batch);
  auto stream_owner = batch.residual_stream;
  auto& stream = *batch.residual_stream;
  stream.residual = at::tensor({10.,20.,30.});
  inv->input = at::tensor({1.,2.,3.});
  inv->fault = test.at("fault").string();
  int stage = 0, other = 1;
  RowTransport transport{{{BatchVariant::ORDINARY, rows}},
      [inv](auto, auto&, const auto&, const auto&, const auto&) { return inv; }, {}};
  if (overlap) transport.overlapped_rows = RowTransport::Rows{{BatchVariant::ORDINARY, *overlap}};
  auto group = NcclGroup::create_process_group(0, 0, 1, ncclUniqueId{});
  auto other_group = NcclGroup::create_process_group(0, 0, 1, ncclUniqueId{});
  const auto action = test.at("action").string(), kind = test.at("kind").string();
  const bool writes = test.at("writes").boolean();
  auto update = std::make_shared<ResidualUpdate>(*plain_add());
  update->update = [&](at::Tensor x, at::Tensor r) { inv->event("update"); return x + r; };
  at::Tensor result;
  try {
    bind_transport(&stage, transport, BatchVariant::ORDINARY, inv->input, batch);
    TORCH_CHECK(transport_context(&stage, batch) == inv);
    TORCH_CHECK(!transport.facts().bind && transport.facts().rows == transport.rows);
    if (action == "replace") bind_transport(&stage, transport, BatchVariant::ORDINARY, inv->input, batch);
    if (action == "clear") residual_batch::clear(batch);
    else {
      TransportExit exit(action == "wrong_owner" ? &other : &stage, batch, update, writes,
          [&](SumGroup which) { return which == SumGroup::MOE_OUTPUT ? group : other_group; });
      ProducerOutput output = inv->input;
      if (kind == "finalize") output = std::make_shared<Finalize>(*inv, inv->input);
      else if (kind == "partial" || kind == "other_group")
        output = UnreducedOutput(inv->input, kind == "partial" ? group : other_group);
      else if (kind == "custom") output = UnreducedOutput(inv->input, group, {}, [](auto x){return x;});
      else if (kind == "redistribute") output = UnreducedOutput(inv->input, group, [](auto x){return x;});
      exit.run([&](TransportExit& scope) {
        if (action == "body_error") throw std::runtime_error("body");
        if (action == "missing") return;
        auto hidden = scope.finish(output);
        if (auto* tensor = std::get_if<at::Tensor>(&hidden)) result = *tensor;
        if (action == "twice") scope.finish(output);
      });
    }
  } catch (const std::exception&) { failed = true; }
  return V(V::Object{{"error",V(failed)}, {"events",V(std::move(inv->events))},
      {"transport",V(bool(stream.transport))}, {"pending",V(bool(stream.pending))},
      {"owed",V(stream.pending && stream.pending->has_owed())},
      {"residual",values(stream.residual)}, {"value",values(result)},
      {"input",V(inv->input.defined())}});
}
int main() {
  try {
    at::set_num_threads(1);
    std::string line;
    while (std::getline(std::cin,line)) std::cout << http_json::serialize_json(run(json::parse(line))) << '\n';
  } catch (const std::exception& error) { std::cerr << error.what() << '\n'; return 1; }
}
