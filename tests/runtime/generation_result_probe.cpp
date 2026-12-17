#include "qvac_grid/managers/generation_batch_result.h"
#include "qvac_grid/managers/overlap_utils.h"
#include "qvac_grid/scheduler/scheduler.h"
#include "qvac_grid/speculative/dflash_info_v2.h"
#include "qvac_grid/utils/json.h"

#include <ATen/Parallel.h>
#include <c10/cuda/CUDAGuard.h>
#include <iostream>
#include <array>
#include <tuple>

using namespace qvac_grid;
using V = json::Value;
namespace {
void write(const V& v) {
  if (v.is_null()) std::cout << "null";
  else if (v.is_boolean()) std::cout << (v.boolean() ? "true" : "false");
  else if (v.is_number()) std::cout << v.integer();
  else if (v.is_string()) std::cout << json::quote_string(v.string());
  else { std::cout << '['; bool comma = false; for (const auto& x : v.array()) {
    if (comma) std::cout << ','; comma = true; write(x); } std::cout << ']'; }
}
V describe(const at::Tensor& t, const at::Tensor& before) {
  if (!t.defined()) return V();
  V::Array shape, data;
  for (auto n : t.sizes()) shape.emplace_back(n);
  auto cpu = t.flatten().to(at::kCPU, at::kLong).contiguous();
  for (std::int64_t i = 0; i < cpu.numel(); ++i) data.emplace_back(cpu.data_ptr<std::int64_t>()[i]);
  std::string dtype = t.scalar_type() == at::kLong ? "int64" :
      t.scalar_type() == at::kInt ? "int32" : "float32";
  return V(V::Array{V(dtype), V(shape), V(t.device().str()), V(t.is_pinned()),
      V(t.is_same(before)), V(data)});
}
V isolation_case(const V& c) {
  const at::Device device(c.at("device").string());
  const bool overlap = c.at("overlap").boolean(), fail = c.at("fail").boolean();
  const auto n = c.at("n").integer();
  using Record = std::tuple<ScheduleBatch, ForwardBatch, SamplingBatchInfo>;
  std::array<std::shared_ptr<Record>, 2> records;
  std::vector<std::weak_ptr<SpecInput>> weak;
  int record_index = 0, record_count = 0;
  V::Array observations;
  for (int step = 0; step < 4; ++step) {
    V::Array observed;
    {
      ScheduleBatch batch;
      batch.forward_mode = ForwardMode::DECODE;
      batch.input_ids = {step};
      auto input = std::make_shared<DFlashDraftInputV2>();
      input->new_seq_lens = at::full({n}, step, at::TensorOptions().device(device).dtype(at::kLong));
      batch.spec_info = input;
      weak.push_back(input);
      ForwardBatch prepared;
      prepared.forward_mode = ForwardMode::DECODE;
      prepared.seq_lens = input->new_seq_lens;
      const auto lengths = prepared.seq_lens;
      SamplingBatchInfo sampling({}, 4, device, nullptr, false);
      sampling.penalties.frequency = at::full({1}, step,
          at::TensorOptions().device(device).dtype(at::kFloat));
      bool recorded = false, threw = false, snapshot_ok = false;
      RecordForwardBatch record;
      if (overlap) record = [&](const auto& b, const auto& p, const auto& s) {
        TORCH_CHECK(&s != &sampling && s.penalties.frequency.is_same(sampling.penalties.frequency),
            "record did not receive the forward sampling snapshot");
        record_index = (record_index + 1) % 2;
        records[record_index] = std::make_shared<Record>(b, p, s);
        ++record_count; recorded = true;
      };
      try {
        auto result = isolated_speculative_forward(batch, prepared, sampling,
            [&](ScheduleBatch& b, ForwardBatch& p, const SamplingBatchInfo& s) {
              snapshot_ok = &s != &sampling && recorded == overlap &&
                  s.penalties.frequency.is_same(sampling.penalties.frequency);
              p.seq_lens.add_(1); // shallow alias mutation survives restoration
              s.penalties.frequency.add_(1);
              b.input_ids = {99}; b.forward_mode = ForwardMode::TARGET_VERIFY;
              b.spec_info = std::make_shared<DFlashDraftInputV2>();
              p.seq_lens = at::full_like(lengths, 99);
              p.forward_mode = ForwardMode::TARGET_VERIFY;
              if (fail) throw std::runtime_error("worker failure");
              GenerationBatchResult out; out.next_token_ids = p.seq_lens;
              return out;
            }, record);
        TORCH_CHECK(at::all(result.next_token_ids == 99).item<bool>(), "forward result was restored");
      } catch (const std::runtime_error& e) {
        if (std::string(e.what()) != "worker failure") throw;
        threw = true;
      }
      observed = {V(snapshot_ok), V(threw), V(batch.spec_info == input),
          V(batch.forward_mode == ForwardMode::DECODE && prepared.forward_mode == ForwardMode::DECODE),
          V(batch.input_ids == std::vector<std::int64_t>{step}),
          V(prepared.seq_lens.is_same(lengths)),
          V(at::all(prepared.seq_lens == step + 1).item<bool>()),
          V(static_cast<std::int64_t>(sampling.penalties.frequency.item<float>())), V(static_cast<std::int64_t>(record_count))};
    }
    V::Array alive;
    for (const auto& ref : weak) alive.emplace_back(!ref.expired());
    observed.emplace_back(alive);
    observations.emplace_back(observed);
  }
  return V(observations);
}
}
int main() {
  at::set_num_threads(1);
  for (std::string line; std::getline(std::cin, line);) {
    try {
      const auto c = json::parse(line);
      if (c.object().contains("isolation")) {
        write(isolation_case(c)); std::cout << '\n'; continue;
      }
      const bool handoff = c.object().contains("handoff");
      const at::Device device(c.at("device").string());
      std::optional<c10::cuda::CUDAStream> producer;
      std::unique_ptr<c10::cuda::CUDAStreamGuard> producer_guard;
      if (device.is_cuda()) {
        producer = c10::cuda::getStreamFromPool(false, device.index());
        producer_guard = std::make_unique<c10::cuda::CUDAStreamGuard>(*producer);
      }
      const auto n = c.at("n").integer(), width = c.at("width").integer();
      const auto make = [&](std::int64_t count, at::ScalarType dtype, int offset) {
        // Noncontiguous device views exercise the contiguous host allocation.
        return (at::arange(count * 2, at::TensorOptions().device(device).dtype(dtype)) + offset)
            .slice(0, 0, count * 2, 2);
      };
      auto result = std::make_shared<GenerationBatchResult>();
      result->next_token_ids = make(n * width, at::kLong, 10);
      if (c.at("accept").boolean()) result->accept_lens = make(n, at::kInt, 1);
      if (c.at("block").boolean()) result->block_accept_lens = make(n, at::kInt, 2);
      if (c.at("cap").boolean()) result->cap_lens = make(n, at::kLong, 3);
      if (c.at("hidden").boolean()) result->target_output.logits_output.hidden_states =
          make(n * width * 3, at::kFloat, 4).view({n * width, 3});
      result->new_seq_lens = make(n, at::kLong, 100);
      ScheduleBatch scheduled;
      ForwardBatch prepared;
      std::unique_ptr<FutureMap> future;
      std::int64_t cache_updates = 0;
      if (handoff) {
        prepared.req_pool_indices = at::arange(1, n + 1,
            at::TensorOptions().device(device).dtype(at::kLong));
        prepared.seq_lens = make(n, at::kLong, 40);
        for (std::int64_t i = 0; i < n; ++i) scheduled.seq_lens.push_back(40 + 2 * i);
        prepared.seq_lens_cpu = scheduled.seq_lens;
        scheduled.seq_lens_sum = prepared.seq_lens_sum = n * 40 + n * (n - 1);
        scheduled.input_ids = {11}; prepared.input_ids = at::tensor({11}, at::kLong).to(device);
        if (c.at("alias_lengths").boolean()) result->new_seq_lens = prepared.seq_lens;
        if (c.at("overlap").boolean()) future = std::make_unique<FutureMap>(device, n + 2);
      }
      auto draft = std::make_shared<DFlashDraftInputV2>();
      draft->bonus_tokens = result->next_token_ids;
      draft->new_seq_lens = result->new_seq_lens;
      result->next_draft_input = draft;
      result->pending_sample = std::make_unique<Sampler::Pending>();
      result->pending_sample->host_logprobs = at::tensor({-1.0F, -2.0F});
      const auto logprobs = result->pending_sample->host_logprobs;
      const auto lengths = result->new_seq_lens;
      auto fields = [&] { return std::vector<at::Tensor>{result->next_token_ids,
          result->accept_lens, result->block_accept_lens, result->cap_lens,
          result->target_output.logits_output.hidden_states}; };
      auto before = fields();
      const bool hidden = c.at("return_hidden").boolean();
      const auto handoff_result = [&](std::optional<c10::cuda::CUDAStream> stream,
                                      AsyncD2HCopyWorker* worker) {
        SpeculativeResultHandoff services;
        services.future_map = future.get(); services.forward_stream = producer;
        services.copy_stream = stream; services.async_d2h_worker = worker;
        services.return_hidden_states = hidden; services.is_dspark = c.at("dspark").boolean();
        services.needs_cpu_seq_lens = c.at("needs_cpu").boolean();
        services.update_cache = [&] {
          TORCH_CHECK(scheduled.spec_info == draft && scheduled.input_ids.empty() &&
              !prepared.input_ids.defined() && result->next_token_ids.is_same(before[0]),
              "synchronous cache hook ran outside its T handoff boundary");
          ++cache_updates;
        };
        handoff_speculative_result(scheduled, prepared, result, services);
      };
      if (device.is_cuda()) {
        // The scheduling thread need not have the producer current.
        producer_guard.reset();
        const auto original = c10::cuda::getCurrentCUDAStream(device.index());
        const auto stream = c10::cuda::getStreamFromPool(false, device.index());
        std::unique_ptr<AsyncD2HCopyWorker> worker;
        if (c.at("worker").boolean()) worker = std::make_unique<AsyncD2HCopyWorker>(device);
        if (handoff) {
          // Synchronous serving uses its current forward stream.
          c10::cuda::CUDAStreamGuard guard(*producer);
          handoff_result(stream, worker.get());
        } else copy_result_to_cpu(result, *producer, stream, worker.get(), hidden,
            c.at("dspark").boolean());
        TORCH_CHECK(c10::cuda::getCurrentCUDAStream(device.index()) == original,
            "result-copy handoff leaked the copy stream");
        result->synchronize_copy();
      } else if (handoff) handoff_result(std::nullopt, nullptr);
      else result->copy_to_cpu(hidden);
      V::Array out;
      auto after = fields();
      for (std::size_t i = 0; i < after.size(); ++i) out.push_back(describe(after[i], before[i]));
      out.emplace_back(result->new_seq_lens.is_same(lengths) &&
          result->next_draft_input == draft && draft->bonus_tokens.is_same(before[0]) &&
          draft->new_seq_lens.is_same(lengths) && result->pending_sample->host_logprobs.is_same(logprobs));
      out.emplace_back(device.is_cpu() || (result->copy_done && result->copy_done->query()));
      if (device.is_cuda()) out.emplace_back(bool(result->host_copy_done));
      if (handoff) {
        V::Array host;
        for (auto x : scheduled.seq_lens) host.emplace_back(x);
        out.emplace_back(V::Array{V(scheduled.spec_info == draft),
            V(scheduled.input_ids.empty() && !prepared.input_ids.defined()), V(cache_updates),
            V(host), V(*scheduled.seq_lens_sum),
            V(prepared.seq_lens.is_same(lengths)),
            V(draft->future_indices.defined()),
            V(!future || at::equal(future->output_tokens_buf.index_select(0,
                prepared.req_pool_indices), draft->bonus_tokens))});
      }
      write(V(out)); std::cout << '\n';
    } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
  }
}
