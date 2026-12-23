#include "qvac_grid/speculative/eagle_worker.h"
#include "qvac_grid/kernels/package_kernels.h"
#include "qvac_grid/speculative/speculative_aot_ops.h"
#include "qvac_grid/sampling/sampler.h"

#include <filesystem>
#include <memory>

#include <iostream>
#include <stdexcept>
#include <tuple>

namespace {
using namespace qvac_grid;
void require(bool ok, const char *message) {
  if (!ok)
    throw std::runtime_error(message);
}
template <class F> void rejected(F &&fn) {
  bool threw = false;
  try {
    fn();
  } catch (const std::logic_error &) {
    threw = true;
  }
  require(threw, "invalid lifecycle operation was accepted");
}

// Tensor-level coordinator fixture, with no model or checkpoint assumptions.
// The real greedy acceptance kernel decides the accepted chain.
struct Backend : EagleWorkerBackend {
  at::TensorOptions longs =
      at::TensorOptions().device(at::Device(at::kCUDA, 0)).dtype(at::kLong);
  bool reserve_ok = true, fail_draft = false;
  bool verify_submitted = false;
  int reject_at = -1, draft_calls = 0, aborts = 0;
  std::vector<std::int64_t> reserves;
  std::vector<std::tuple<std::int64_t, std::int64_t, std::int64_t>> commits;
  at::Tensor device_lengths;
  at::Tensor selected_rows;
  at::Tensor verified_candidates;
  bool carry_after_extend = false;
  SpeculativeStepState draft_carry;
  // A host-planned backend (needs_cpu_seq_lens attention) receives each
  // row's committed length; every draft checks it against the device length.
  bool host_planned = false;
  int host_checks = 0;
  bool eagle_needs_host_bases() const override { return host_planned; }
  std::int64_t eagle_max_batch() const override { return 2; }
  bool eagle_sequence_ready(std::int64_t) const override { return true; }
  std::int64_t eagle_recurrent_slot(std::int64_t slot) const override {
    return slot;
  }
  bool eagle_reserve(std::int64_t, std::int64_t length) override {
    reserves.push_back(length);
    return reserve_ok;
  }
  at::Tensor logits(const at::Tensor &tokens) {
    auto result = at::zeros({tokens.numel(), 256}, longs.dtype(at::kFloat));
    return result.scatter_(1, tokens.flatten().unsqueeze(1), 1);
  }
  at::Tensor eagle_draft(const at::Tensor &seeds, const at::Tensor &bases,
                         const at::Tensor &, const at::Tensor &,
                         const SpeculativeStepState &carry,
                         std::size_t drafts,
                         std::span<const std::int64_t> host) override {
    ++draft_calls;
    draft_carry = carry;
    if (fail_draft)
      throw std::runtime_error("injected draft failure");
    if (host_planned) {
      const at::Tensor device_bases = bases.cpu();
      require(host.size() == static_cast<std::size_t>(device_bases.numel()),
              "host-planned draft lacks its committed host lengths");
      for (std::size_t row = 0; row < host.size(); ++row)
        require(host[row] == device_bases[static_cast<std::int64_t>(row)].item<std::int64_t>(),
                "committed host length differs from the device length");
      ++host_checks;
    } else {
      require(host.empty(), "device-planned draft received host lengths");
    }
    require(at::equal(seeds, bases + 1),
            "future seed did not advance on device");
    return bases.unsqueeze(1) + at::arange(1, drafts + 1, longs).unsqueeze(0);
  }
  at::Tensor eagle_positions(const at::Tensor &positions) const override {
    return positions;
  }
  EagleForwardOutput eagle_verify(const at::Tensor &candidates,
                                  const at::Tensor &positions,
                                  const at::Tensor &slots,
                                  const at::Tensor &) override {
    verify_submitted = true;
    verified_candidates = candidates.cpu();
    auto tokens = positions + 1;
    if (reject_at >= 0)
      tokens.view({slots.numel(), -1}).select(1, reject_at).fill_(100);
    return {logits(tokens), positions.unsqueeze(1), {}};
  }
  void eagle_commit_device(const SpeculativeStep &, const at::Tensor &,
                           const at::Tensor &, const at::Tensor &,
                           const at::Tensor &, const at::Tensor &lens,
                           const at::Tensor &bases, const at::Tensor&) override {
    require(lens.scalar_type() == at::kLong,
            "backend commit lengths must preserve the int64 contract");
    device_lengths = (bases + lens).cpu();
  }
  EagleForwardOutput eagle_extend(const at::Tensor &predicts,
                                  const at::Tensor &, const at::Tensor &hidden,
                                  const at::Tensor &slots,
                                  const at::Tensor &select_index) override {
    require(select_index.numel() == slots.numel(),
            "draft extend did not receive one accepted row per request");
    selected_rows = select_index.cpu();
    return {logits(predicts.index_select(0, select_index) + 1),
            hidden.index_select(0, select_index),
            carry_after_extend ? SpeculativeStepState{at::full(
                {predicts.numel(), 2}, 42, longs.dtype(at::kInt))}
                               : SpeculativeStepState{}};
  }
  void eagle_commit_host(const SpeculativeStep &, std::size_t,
                         std::int64_t previous, std::int64_t count,
                         std::int64_t keep,
                         std::span<const std::int64_t> verified) override {
    require(verified.size() == static_cast<std::size_t>(count),
            "incorrect verified prefix");
    commits.emplace_back(previous, count, keep);
  }
  void eagle_abort(std::int64_t) noexcept override { ++aborts; }
  void seed(EagleWorker &worker, std::int64_t slot, std::int64_t base,
            bool with_carry = true) {
    auto tail = at::full({1}, base, longs);
    auto hidden = at::full({16, 1}, base, longs);
    auto auxiliary = at::full({16, 2}, base, longs.dtype(at::kInt));
    worker.seed(
        slot, base, tail,
        {logits(at::full({1}, base + 1, longs)), hidden.narrow(0, 15, 1)},
        with_carry ? SpeculativeStepState{auxiliary.narrow(0, 15, 1)}
                   : SpeculativeStepState{});
    require(hidden.storage().use_count() == 1 &&
                auxiliary.storage().use_count() == 1,
            "prefill seed retained full prompt storage");
    // The session must own the queued device value, not alias a sampler
    // buffer that a later launch may reuse.
    tail.fill_(255);
  }
};

// Non-contiguous accepted path 0 -> 2 -> 3: sibling 1 is rejected.
// Verify, KV commits, draft extend and host results must share this ordering.
struct TreeBackend final : Backend {
  at::Tensor next, sibling, indices, draft_hidden, draft_predictions;
  at::Tensor eagle_draft(const at::Tensor&, const at::Tensor& bases, const at::Tensor&,
      const at::Tensor&, const SpeculativeStepState&, std::size_t,
      std::span<const std::int64_t>) override {
    next = at::tensor({1, -1, 3, -1}, at::kLong).view({1, 4}).to(longs.device());
    sibling = at::tensor({-1, 2, -1, -1}, at::kLong).view({1, 4}).to(longs.device());
    return at::stack({at::full_like(bases, 99), bases + 1, bases + 2}, 1);
  }
  std::optional<EagleVerifyInput> eagle_verify_input() const override {
    return EagleVerifyInput{{}, at::arange(4, longs).view({1, 4}), next, sibling, {}, 2};
  }
  EagleForwardOutput eagle_verify(const at::Tensor&, const at::Tensor& positions,
      const at::Tensor&, const at::Tensor&) override {
    verify_submitted = true;
    const auto base = positions[0];
    return {logits(at::stack({base + 1, base + 20, base + 2, base + 3})),
        at::arange(100, 104, longs).view({4, 1}), {}};
  }
  void eagle_commit_device(const SpeculativeStep&, const at::Tensor&, const at::Tensor&,
      const at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&,
      const at::Tensor& accepted) override { indices = accepted.cpu(); }
  EagleForwardOutput eagle_extend(const at::Tensor& predicts, const at::Tensor& positions,
      const at::Tensor& hidden, const at::Tensor& slots, const at::Tensor& selected) override {
    draft_hidden = hidden.cpu(); draft_predictions = predicts.cpu();
    return Backend::eagle_extend(predicts, positions, hidden, slots, selected);
  }
};
void check_tree(SpeculativeAotOps& ops, const PackageKernels& kernels) {
  TreeBackend backend;
  EagleWorker worker(backend, &ops, at::Device(at::kCUDA, 0), {0}, 4, 4, nullptr, &kernels);
  backend.seed(worker, 1, 10, false);
  ResolvedSamplingParameters params;
  params.top_k = 1; params.return_logprobs = true; params.top_logprobs = 2;
  const std::vector<SamplingRow> rows{{&params}};
  const SamplingBatchInfo sampling(rows, 256, at::Device(at::kCUDA, 0), nullptr, true);
  auto first = worker.launch(std::vector<std::int64_t>{1}, 3, {}, 0, &sampling);
  require(first && at::equal(backend.indices, at::tensor({0, 2, 3}, at::kInt).view({1, 3})),
          "tree acceptance ignored sibling topology");
  require(at::equal(backend.draft_hidden.narrow(0, 0, 3).flatten(), at::tensor({100, 102, 103}, at::kLong)) &&
          at::equal(backend.draft_predictions.narrow(0, 0, 3), at::tensor({11, 12, 13}, at::kLong)),
          "accepted tree path was not compacted before draft extend");
  auto second = worker.launch(std::vector<std::int64_t>{1}, 3, {}, 0, &sampling);
  require(second && worker.in_flight(1) == 2, "tree steps did not overlap");
  auto output = worker.collect(*first, std::vector<SpeculativeDecodeRequest>{{1, 10, 10, 100}});
  require(output[0].token_ids == std::vector<std::uint32_t>({11, 12, 13}) && output[0].committed_tokens == 3,
          "tree host output did not follow acceptance indices");
  require(at::equal(output[0].top_indices.narrow(0, 0, 3).select(1, 0), at::tensor({11, 12, 13}, at::kLong)),
          "tree logprobs did not gather the accepted verify rows");
  output = worker.collect(*second, std::vector<SpeculativeDecodeRequest>{{1, 13, 13, 100}});
  require(output[0].token_ids == std::vector<std::uint32_t>({14, 15, 16}),
          "tree future length or bonus token did not advance");
}

void check_mixed_carry(SpeculativeAotOps &ops) {
  for (bool old_carry : {false, true}) {
    for (bool new_carry : {false, true}) {
      for (bool fresh_first : {false, true}) {
        Backend backend;
        backend.carry_after_extend = old_carry;
        EagleWorker worker(backend, &ops, at::Device(at::kCUDA, 0), {0}, 4, 4);
        backend.seed(worker, 1, 10);
        auto advance = worker.launch(std::vector<std::int64_t>{1}, 3);
        require(advance.has_value(), "carry setup failed reservation");
        worker.collect(*advance, std::vector<SpeculativeDecodeRequest>{{1, 10, 10, 100}});
        backend.seed(worker, 2, 20, new_carry);
        const std::vector<std::int64_t> slots = fresh_first
            ? std::vector<std::int64_t>{2, 1} : std::vector<std::int64_t>{1, 2};
        auto mixed = worker.launch(slots, 3);
        require(mixed.has_value(), "mixed carry failed reservation");
        require(backend.draft_carry.empty() == !(old_carry && new_carry),
                "optional carry did not match EagleDraftInput.merge");
        if (old_carry && new_carry) {
          require(backend.draft_carry.size() == 1 &&
                      backend.draft_carry[0].sizes() == at::IntArrayRef({2, 2}),
                  "complete carry was not packed");
          for (std::size_t row = 0; row < slots.size(); ++row)
            require(backend.draft_carry[0][row].eq(slots[row] == 1 ? 42 : 20).all().item<bool>(),
                    "carry row order changed");
        }
        std::vector<SpeculativeDecodeRequest> requests;
        for (auto slot : slots) {
          const std::uint32_t base = slot == 1 ? 14 : 20;
          requests.push_back({slot, base, base, 100});
        }
        const auto outputs = worker.collect(*mixed, requests);
        require(outputs.size() == 2 && worker.in_flight(1) == 0 && worker.in_flight(2) == 0,
                "mixed carry did not drain");
      }
    }
  }
}

void check_width(SpeculativeAotOps &ops, std::int64_t width, bool host_planned = false) {
  Backend backend;
  backend.host_planned = host_planned;
  EagleWorker worker(backend, &ops, at::Device(at::kCUDA, 0), {0}, 4, width);
  rejected([&] {
    worker.seed(1, 10, at::full({1}, 10, at::TensorOptions().dtype(at::kLong)), {}, {});
  });
  backend.seed(worker, 1, 10);
  backend.seed(worker, 2, 20);
  const std::vector<std::int64_t> slots{1, 2};
  auto first = worker.launch(slots, width - 1);
  require(backend.verified_candidates[0].item<std::int64_t>() == 10 &&
              backend.verified_candidates[width].item<std::int64_t>() == 20,
          "device prefill tail was aliased or lost");
  auto second = worker.launch(slots, width - 1);
  require(at::equal(backend.selected_rows,
                    at::tensor(std::vector<std::int64_t>{width - 1, 2 * width - 1})),
          "full acceptance selected the wrong draft-extend rows");
  require(first && second && worker.in_flight(1) == 2,
          "two-step launch failed");
  require(backend.reserves ==
              std::vector<std::int64_t>(
                  {10 + width, 20 + width, 10 + 2 * width, 20 + 2 * width}),
          "overlap reserve did not include both steps");
  require(backend.device_lengths[0].item<std::int64_t>() == 10 + 2 * width,
          "second step read stale host length");
  rejected([&] { worker.launch(slots, width - 1); });
  std::vector<SpeculativeDecodeRequest> requests{{1, 10, 10, 1},
                                                 {2, 20, 20, 100}};
  auto outputs = worker.collect(*first, requests);
  require(outputs[0].token_ids == std::vector<std::uint32_t>{11} &&
              outputs[0].committed_tokens == width &&
              outputs[1].token_ids.size() == static_cast<std::size_t>(width),
          "budget clipping changed device commit");
  require(std::get<2>(backend.commits[0]) == 10 + 2 * width,
          "collection truncated in-flight suffix");
  requests[0].remaining_generation_tokens = 0; // Drain a finished request.
  requests[1].current_position += width;
  outputs = worker.collect(*second, requests);
  require(outputs[0].token_ids.empty() &&
              outputs[0].committed_tokens == width &&
              outputs[1].token_ids.front() == 21 + width &&
              worker.in_flight(1) == 0,
          "terminal overlap drain failed");
  rejected([&] { worker.collect(*second, requests); });
  worker.clear(1);
  require(!worker.active(1), "clear left session active");
  backend.seed(worker, 1, 30);
  auto reused = worker.launch(std::vector<std::int64_t>{1}, width - 1);
  requests = {{1, 30, 30, 100, {31}, false}};
  outputs = worker.collect(*reused, requests);
  require(outputs[0].stopped &&
              outputs[0].token_ids == std::vector<std::uint32_t>{31},
          "slot reuse or stop clipping failed");

  backend.seed(worker, 1, 10);
  backend.reject_at = 1;
  auto partial = worker.launch(std::vector<std::int64_t>{1}, width - 1);
  require(backend.selected_rows.item<std::int64_t>() == 1,
          "partial rejection selected the last padded row");
  requests = {{1, 10, 10, 100}};
  outputs = worker.collect(*partial, requests);
  require(outputs[0].token_ids == std::vector<std::uint32_t>({11, 100}) &&
              outputs[0].committed_tokens == 2 &&
              outputs[0].accepted_draft_tokens == 1,
          "partial rejection committed rejected suffix");

  backend.reserve_ok = false;
  const int before = backend.draft_calls;
  auto fallback = worker.decode_batch(requests, width - 1);
  require(fallback[0].draft_disabled && fallback[0].token_ids.empty() &&
              before == backend.draft_calls && worker.in_flight(1) == 0,
          "capacity fallback launched a draft");
  backend.reserve_ok = true;
  backend.fail_draft = true;
  bool failed = false;
  try {
    worker.launch(std::vector<std::int64_t>{1}, width - 1);
  } catch (const std::runtime_error &) {
    failed = true;
  }
  require(failed && backend.aborts == 1 && !worker.active(1) &&
              worker.in_flight(1) == 0,
          "failed launch retained corrupt session");
  require(!host_planned || backend.host_checks == 4,
          "host-planned launches did not all check their lengths");
}
// A matcher whose allowed token advances by one. Each speculative walk must
// restore its starting state; only phase-one result processing commits it.
struct ChainGrammar final : TokenConstraint {
  std::uint32_t next = 11;
  int masks = 0, commits = 0;
  bool completed() const override { return false; }
  bool terminated() const override { return false; }
  void accept(std::uint32_t token) override {
    require(token == next, "grammar committed a stale or duplicate token");
    ++next; ++commits;
  }
  bool accept_speculative(std::uint32_t token) override {
    if (token != next) return false;
    ++next; return true;
  }
  void rollback_speculative(std::uint32_t count) override { next -= count; }
  void fill_bitmask_cpu(at::Tensor &row) override {
    ++masks;
    row.zero_();
    row[next / 32].fill_(static_cast<std::int32_t>(1U << (next % 32)));
  }
};

void check_grammar_barrier(SpeculativeAotOps &ops, const PackageKernels &kernels) {
  Backend backend;
  Sampler sampler(kernels, at::Device(at::kCUDA, 0), 42, SamplingBackend::kPyTorch);
  EagleWorker worker(backend, &ops, at::Device(at::kCUDA, 0), {0}, 4, 3, &sampler, &kernels);
  ChainGrammar grammar;
  ResolvedSamplingParameters params;
  params.top_k = 1;
  params.return_logprobs = true;
  params.top_logprobs = 2;
  const std::vector<SamplingRow> rows{{&params, -1, &grammar, 42, 10}};
  const SamplingBatchInfo sampling(rows, 256, at::Device(at::kCUDA, 0), nullptr, true);
  backend.seed(worker, 1, 10);
  const std::vector<std::int64_t> slots{1};
  const auto first = worker.launch(slots, 2, {}, 0, &sampling);
  require(first.has_value() && grammar.next == 11 && grammar.commits == 0,
          "draft mask walk changed the committed grammar");
  std::vector<SpeculativeDecodeRequest> requests{{1, 10, 10, 100}};
  const auto peek = worker.peek(*first, requests);
  require(worker.peek(*first, requests)[0].token_ids == peek[0].token_ids &&
          worker.in_flight(1) == 1 && backend.commits.empty(), "peek committed the step");
  backend.verify_submitted = false;
  int barriers = 0;
  const auto second = worker.launch(slots, 2, {}, 0, &sampling, [&] {
    require(backend.verify_submitted && grammar.next == 11,
            "grammar barrier ran before the target forward");
    const auto previous = worker.peek(*first, requests);
    for (auto token : previous[0].token_ids) grammar.accept(token);
    ++barriers;
  });
  require(barriers == 1 && grammar.next == 14 && grammar.commits == 3,
          "masking observed the previous grammar state");
  auto outputs = worker.collect(*first, requests);
  require(outputs[0].token_ids == std::vector<std::uint32_t>({11,12,13}) &&
          outputs[0].logprobs.defined() && outputs[0].top_indices.size(1) == 2 &&
          outputs[0].logprobs.eq(0).all().item<bool>(), "masked logprobs or tokens differ");
  requests[0].current_position += 3;
  outputs = worker.collect(*second, requests);
  require(outputs[0].token_ids == std::vector<std::uint32_t>({14,15,16}) && grammar.next == 14,
          "collection advanced a pre-advanced grammar twice");
}
} // namespace

int main(int argc, char **argv) {
  try {
    if (argc != 2)
      throw std::invalid_argument("expected a kernel package manifest path");
    const std::filesystem::path manifest(argv[1]);
    auto package = std::make_shared<qvac_grid::AotKernelPackage>(
        qvac_grid::KernelManifest::from_file(manifest), manifest.parent_path());
    qvac_grid::PackageKernels kernels(package, 0);
    qvac_grid::SpeculativeAotOps ops(kernels);
    check_width(ops, 2);
    check_width(ops, 3);
    check_width(ops, 4);
    // Overlapped launches of a host-planned backend: the second step's
    // lengths come from the first step's acceptance readback.
    check_width(ops, 3, true);
    check_mixed_carry(ops);
    check_tree(ops, kernels);
    check_grammar_barrier(ops, kernels);
    std::cout << "widths=2,3,4 device_seed=pass selected_rows=pass overlap=pass rejection=pass terminal_drain=pass "
                 "reuse=pass capacity=pass failure=pass host_lengths=pass\n";
    return 0;
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
