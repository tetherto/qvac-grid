#include "qvac_grid/managers/overlap_utils.h"
#include "qvac_grid/layers/attention/attention_backend.h"
#include "qvac_grid/speculative/dflash_info_v2.h"
#include "qvac_grid/utils/json.h"
#include <ATen/Parallel.h>
#include <c10/cuda/CUDAGuard.h>
#include <iostream>

using namespace qvac_grid;
using V = json::Value;
namespace {
std::vector<std::int64_t> integers(const V& value) {
  std::vector<std::int64_t> out;
  for (const auto& x : value.array()) out.push_back(x.integer());
  return out;
}
void write(const V& value) {
  if (value.is_null()) std::cout << "null";
  else if (value.is_boolean()) std::cout << (value.boolean() ? "true" : "false");
  else if (value.is_number()) std::cout << value.integer();
  else {
    std::cout << '['; bool comma = false;
    for (const auto& x : value.array()) { if (comma) std::cout << ','; comma = true; write(x); }
    std::cout << ']';
  }
}
V values(const at::Tensor& tensor) {
  if (!tensor.defined()) return V();
  const auto host = tensor.to(at::kCPU, at::kLong).contiguous();
  V::Array out;
  for (std::int64_t i = 0; i < host.numel(); ++i) out.emplace_back(host.data_ptr<std::int64_t>()[i]);
  return V(out);
}
}
int main() {
  at::set_num_threads(1);
  for (std::string line; std::getline(std::cin, line);) {
    try {
      const auto c = json::parse(line);
      if (c.object().contains("policy")) {
        std::vector<std::unique_ptr<AttentionBackend>> owners;
        std::vector<AttentionBackend*> backends;
        for (const auto& flag : c.at("backends").array()) {
          if (flag.is_null()) { backends.push_back(nullptr); continue; }
          auto backend = std::make_unique<AttentionBackend>();
          if (flag.is_boolean()) backend->needs_cpu_seq_lens = flag.boolean();
          backends.push_back(backend.get());
          owners.push_back(std::move(backend));
        }
        const bool needs_cpu = decide_needs_cpu_seq_lens(backends,
            c.at("tbo").boolean(), c.at("ngram").boolean());
        FutureMap map(at::kCPU, 2, needs_cpu);
        const auto rows = at::tensor({1}, at::kLong);
        map.publish(rows, at::tensor({37}, at::kLong));
        const std::array<std::int64_t, 1> host{1};
        const auto result = map.resolve_seq_lens_cpu(rows, host);
        TORCH_CHECK(result && result->seq_lens.item<std::int64_t>() == 37 &&
            result->seq_lens_cpu.defined() == needs_cpu &&
            result->seq_lens_sum.has_value() == needs_cpu,
            "backend policy disagrees with FutureMap readback");
        write(V(needs_cpu)); std::cout << '\n';
        continue;
      }
      const at::Device device(c.at("device").string());
      std::optional<c10::cuda::CUDAStream> producer;
      if (device.is_cuda()) producer = c10::cuda::getStreamFromPool(false, device.index());
      FutureMap map(device, 17, c.at("needs_cpu").boolean());
      map.new_seq_lens_buf.copy_(at::arange(17, map.new_seq_lens_buf.options()) + 100);
      map.output_tokens_buf.copy_(at::arange(17, map.output_tokens_buf.options()) + 200);
      V::Array outputs;
      std::vector<at::Tensor> inputs;
      std::vector<std::pair<at::Tensor, at::Tensor>> retained;
      for (const auto& op : c.at("ops").array()) {
        auto slots = at::tensor(integers(op.at("slots")), at::kLong).to(device);
        auto lengths = at::tensor(integers(op.at("lengths")), at::kLong).to(device);
        auto tokens = lengths + 1000;
        if (op.at("int32").boolean()) { lengths = lengths.to(at::kInt); tokens = tokens.to(at::kInt); }
        auto fi = op.at("future").is_null() ? at::Tensor{} :
            at::tensor(integers(op.at("future")), at::kLong).to(device);
        const auto host = integers(op.at("host"));
        for (const auto& t : {slots, lengths, tokens, fi}) if (t.defined()) inputs.push_back(t);
        std::unique_ptr<c10::cuda::CUDAStreamGuard> stream_guard;
        if (producer) {
          at::cuda::CUDAEvent ready;
          ready.record(c10::cuda::getCurrentCUDAStream(device.index()));
          ready.block(*producer);
          stream_guard = std::make_unique<c10::cuda::CUDAStreamGuard>(*producer);
        }
        if (op.at("publish").boolean()) {
          auto next = make_draft_input_v2(tokens, lengths);
          map.stash_bonus_tokens(slots, next);
          TORCH_CHECK(!next.future_indices.defined(), "stash installed the scheduler's next handle");
          map.publish(slots, lengths);
          lengths.zero_(); tokens.zero_();  // graph output reuse
        }
        const bool ordered = op.at("ordered").boolean();
        if (!ordered) stream_guard.reset();
        auto input = make_draft_input_v2(at::tensor({-7, -8}, at::kLong).to(device),
            at::tensor({-9}, at::kLong).to(device));
        input.future_indices = fi;
        const auto legacy_lengths = input.new_seq_lens;
        const auto legacy_topk = input.topk_p;
        const auto legacy_hidden = input.hidden_states;
        auto result = map.resolve_seq_lens_cpu(&input, host, ordered);
        // A missing input is the prefill branch. Missing handle is valid
        // for length bootstrap, but is not a valid forward-stage draft input.
        map.resolve_spec_extras(fi.defined() ? &input : nullptr);
        TORCH_CHECK(input.new_seq_lens.is_same(legacy_lengths) &&
            input.topk_p.is_same(legacy_topk) && input.hidden_states.is_same(legacy_hidden),
            "bonus relay replaced legacy draft fields");
        if (!result) outputs.emplace_back();
        else {
          outputs.emplace_back(V::Array{values(result->seq_lens), values(result->seq_lens_cpu),
              result->seq_lens_sum ? V(*result->seq_lens_sum) : V(),
              values(map.output_tokens_buf.index({fi})), values(input.bonus_tokens),
              values(input.new_seq_lens)});
          retained.emplace_back(result->seq_lens, result->seq_lens.cpu().clone());
          retained.emplace_back(input.bonus_tokens, input.bonus_tokens.cpu().clone());
          if (result->seq_lens_cpu.defined())
            retained.emplace_back(result->seq_lens_cpu, result->seq_lens_cpu.clone());
        }
        for (const auto& [tensor, expected] : retained)
          TORCH_CHECK(at::equal(tensor.cpu(), expected), "relay overwrote retained batch lengths");
      }
      if (producer) producer->synchronize();
      write(V(outputs)); std::cout << '\n';
    } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
  }
}
