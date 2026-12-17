// Greedy EAGLE chain steps at --speculative-num-steps 1, 2 and 3 against
// SGLang: tools/upstream_reference/eagle_step_fixture.py runs
// build_chain_tree, the greedy argmax, verify_tree_greedy_func and
// prepare_verify_commit_outputs on seeded inputs. Each case runs through the
// shared EagleWorker with a tensor-level backend (the fixture's drafts and
// target logits, no model) and must give the fixture's verify tokens and
// positions (sample inputs), predictions and accept lengths (accept), the
// committed lengths, next bonus tokens, last accepted and interval-crossing
// commit steps (Qwen4Exp's verify_commit_steps construction), and the
// draft-extend select rows and input ids (commit). A second launch reads the
// committed lengths and bonus tokens from the worker's device state.
//
//   eagle_step_smoke MANIFEST FIXTURE

#include "qvac_grid/kernels/aot_kernel_package.h"
#include "qvac_grid/speculative/eagle_worker.h"
#include "qvac_grid/layers/attention/gated_delta_net.h"
#include "qvac_grid/model_loader/kernel_manifest.h"
#include "qvac_grid/kernels/package_kernels.h"
#include "qvac_grid/model_loader/safetensors.h"
#include "qvac_grid/speculative/speculative_aot_ops.h"
#include "qvac_grid/sampling/sampler.h"

#include <ATen/ATen.h>
#include <torch/cuda.h>

#include <cstdint>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace qvac_grid;

at::Tensor load(const SafetensorsFile &file, const std::string &name) {
  const TensorInfo &info = file.tensor(name);
  const auto dtype = info.dtype == "I64"   ? at::kLong
                     : info.dtype == "F32" ? at::kFloat
                                           : throw std::runtime_error(
                                                 "unexpected fixture dtype " + info.dtype);
  at::Tensor host = at::empty(info.shape, at::TensorOptions().dtype(dtype));
  const auto bytes = file.data(name);
  if (bytes.size() != static_cast<std::size_t>(host.nbytes()))
    throw std::runtime_error("fixture size mismatch for " + name);
  std::memcpy(host.data_ptr(), bytes.data(), bytes.size());
  return host;
}

struct Backend final : EagleWorkerBackend {
  const PackageKernels &kernels;
  at::Device device;
  at::Tensor drafts, logits;
  std::int64_t batch = 0;
  // Recorded per launch.
  at::Tensor candidates, positions, accepted_steps, prepared_last, accept_lens, bases, track,
      extend_ids, select;

  Backend(const PackageKernels &k, at::Device d) : kernels(k), device(d) {}
  std::int64_t eagle_max_batch() const override { return batch; }
  bool eagle_sequence_ready(std::int64_t) const override { return true; }
  std::int64_t eagle_recurrent_slot(std::int64_t slot) const override { return slot; }
  bool eagle_reserve(std::int64_t, std::int64_t) override { return true; }
  at::Tensor eagle_draft(const at::Tensor &, const at::Tensor &, const at::Tensor &,
                         const at::Tensor &, const SpeculativeStepState &,
                         std::size_t count, std::span<const std::int64_t>) override {
    if (drafts.size(1) != static_cast<std::int64_t>(count))
      throw std::logic_error("draft width differs from the fixture");
    return drafts;
  }
  at::Tensor eagle_positions(const at::Tensor &p) const override { return p; }
  EagleForwardOutput eagle_verify(const at::Tensor &tokens, const at::Tensor &p,
                                  const at::Tensor &, const at::Tensor &) override {
    candidates = tokens.cpu();
    positions = p.cpu();
    return {logits.clone(), at::zeros({logits.size(0), 4}, logits.options()), {}};
  }
  void eagle_commit_device(const SpeculativeStep &step, const at::Tensor &,
                           const at::Tensor &, const at::Tensor &,
                           const at::Tensor &steps, const at::Tensor &lens,
                           const at::Tensor &base, const at::Tensor&) override {
    if (lens.scalar_type() != at::kLong)
      throw std::logic_error("backend commit lengths must preserve the int64 contract");
    accepted_steps = steps.cpu();
    accept_lens = lens.cpu();
    bases = base.cpu();
    if (!step.last_correct_step.defined())
      throw std::logic_error("linear EAGLE did not prepare recurrent commit steps");
    prepared_last = step.last_correct_step.cpu();
    track = at::Tensor();
    if (!step.track_slots.empty()) {
      if (!step.track_step.defined())
        throw std::logic_error("tracked EAGLE did not prepare track steps");
      track = step.track_step.cpu();
    } else if (step.track_step.defined()) {
      throw std::logic_error("untracked EAGLE prepared track steps");
    }
  }
  EagleForwardOutput eagle_extend(const at::Tensor &predicts, const at::Tensor &,
                                  const at::Tensor &, const at::Tensor &,
                                  const at::Tensor &select_index) override {
    extend_ids = predicts.cpu();
    select = select_index.cpu();
    const auto rows = select_index.size(0);
    return {at::zeros({rows, logits.size(1)}, logits.options()),
            at::zeros({rows, 4}, logits.options()), {}};
  }
  void eagle_commit_host(const SpeculativeStep &, std::size_t, std::int64_t,
                         std::int64_t, std::int64_t,
                         std::span<const std::int64_t>) override {}
  void eagle_abort(std::int64_t) noexcept override {}
};

bool same(const at::Tensor &actual, const at::Tensor &expected, const std::string &what,
          int c) {
  if (actual.sizes() == expected.sizes() && at::equal(actual.to(at::kLong), expected))
    return true;
  std::cerr << "case" << c << " " << what << " differs\n  native   "
            << actual.to(at::kLong).flatten() << "\n  upstream " << expected.flatten()
            << '\n';
  return false;
}

} // namespace

int main(int argc, char **argv) {
  try {
    if (argc != 3)
      throw std::invalid_argument("usage: eagle_step_smoke MANIFEST FIXTURE");
    if (!torch::cuda::is_available()) {
      std::cout << "QVAC_GRID_TEST_SKIPPED: CUDA is unavailable\n";
      return 0;
    }
    const std::filesystem::path manifest(argv[1]);
    auto package = std::make_shared<AotKernelPackage>(
        KernelManifest::from_file(manifest), manifest.parent_path());
    PackageKernels kernels(package, 0);
    SpeculativeAotOps ops(kernels);
    const at::Device device(at::kCUDA, 0);
    const SafetensorsFile fixture(argv[2]);
    int cases = 0, failures = 0;
    std::vector<int> widths;
    for (; fixture.tensors().contains("case" + std::to_string(cases) + ".width"); ++cases) {
      const std::string prefix = "case" + std::to_string(cases) + ".";
      const auto get = [&](const char *name) { return load(fixture, prefix + name); };
      const std::int64_t width = get("width").item<std::int64_t>();
      const std::int64_t interval = get("interval").item<std::int64_t>();
      const at::Tensor seq_lens = get("seq_lens"), bonus = get("bonus");
      const std::int64_t bs = seq_lens.size(0);
      widths.push_back(static_cast<int>(width));
      Backend backend(kernels, device);
      backend.batch = bs;
      backend.drafts = get("drafts").to(device);
      backend.logits = get("logits").to(device);
      Sampler sampler(kernels, device, 42, SamplingBackend::kPyTorch);
      EagleWorker worker(backend, &ops, device, {0}, bs + 1, width, &sampler, &kernels);
      std::vector<ResolvedSamplingParameters> params(bs);
      std::vector<SamplingRow> rows;
      std::unique_ptr<SamplingBatchInfo> sampling;
      if (fixture.tensors().contains(prefix + "temperatures")) {
        for (std::int64_t row = 0; row < bs; ++row) {
          auto &p = params[row];
          p.temperature = get("temperatures")[row].item<float>();
          p.top_k = get("top_ks")[row].item<std::int64_t>();
          p.top_p = get("top_ps")[row].item<float>();
          p.return_logprobs = true;
          p.top_logprobs = 3;
          const auto bias = get("bias")[row];
          for (std::int64_t token = 0; token < bias.numel(); ++token)
            if (const auto value = bias[token].item<float>(); value != 0.0F)
              p.logit_bias.emplace_back(token, value);
          rows.push_back({&p, -1, nullptr,
              static_cast<std::uint64_t>(get("seeds")[row].item<std::int64_t>()),
              seq_lens[row].item<std::int64_t>()});
        }
        sampling = std::make_unique<SamplingBatchInfo>(rows, backend.logits.size(1), device, nullptr, true);
        // bs=1 retains a sampled row so this fixture also covers the sampling
        // kernel at concurrency one, rather than taking the greedy shortcut.
      }
      std::vector<std::int64_t> slots;
      for (std::int64_t row = 0; row < bs; ++row) {
        const std::int64_t slot = row + 1;
        slots.push_back(slot);
        worker.seed(slot, seq_lens[row].item<std::int64_t>(),
                    bonus.narrow(0, row, 1).to(device),
                    {at::zeros({1, 8}, backend.logits.options()),
                     at::zeros({1, 4}, backend.logits.options())},
                    {});
      }
      const std::vector<std::int64_t> track_slots =
          interval > 0 ? slots : std::vector<std::int64_t>{};
      const auto first = worker.launch(slots, width - 1, track_slots, interval, sampling.get());
      if (!first)
        throw std::logic_error("launch reserved no KV");
      bool ok = same(backend.candidates, get("tokens"), "verify tokens", cases) &&
                same(backend.positions, get("positions"), "verify positions", cases) &&
                same(backend.accept_lens, get("accept_lens"), "accept lengths", cases) &&
                same(backend.extend_ids, get("predict"), "predictions", cases) &&
                same(backend.extend_ids, get("ids"), "draft-extend ids", cases) &&
                same(backend.select, get("select"), "draft-extend select rows", cases) &&
                same(backend.accepted_steps, get("last_steps"), "last commit steps", cases) &&
                same(backend.prepared_last, get("last_steps"), "fused commit steps", cases) &&
                same(backend.bases + backend.accept_lens, get("new_seq_lens"),
                     "committed lengths", cases);
      if (interval > 0)
        ok = ok && same(backend.track, get("track_steps"), "track commit steps", cases);
      if (sampling) {
        std::vector<SpeculativeDecodeRequest> requests;
        for (std::int64_t row = 0; row < bs; ++row)
          requests.push_back({row + 1, 0, seq_lens[row].item<std::int64_t>(), 100});
        const auto outputs = worker.peek(*first, requests);
        for (std::int64_t row = 0; row < bs; ++row) {
          const auto length = static_cast<std::int64_t>(outputs[row].token_ids.size());
          const bool values_match = at::allclose(outputs[row].logprobs.narrow(0, 0, length),
              get("logprobs")[row].narrow(0, 0, length), 1e-5, 1e-5);
          const bool tops_match = at::allclose(outputs[row].top_values.narrow(0, 0, length),
              get("top_values").view({bs, width, 3})[row].narrow(0, 0, length), 1e-5, 1e-5);
          ok = ok && values_match && tops_match && same(outputs[row].top_indices.narrow(0, 0, length),
              get("top_indices").view({bs, width, 3})[row].narrow(0, 0, length), "top logprob IDs", cases);
        }
      }
      // The next step reads the committed length and bonus token on the device.
      const auto second = worker.launch(slots, width - 1, track_slots, interval, sampling.get());
      if (!second)
        throw std::logic_error("second launch reserved no KV");
      const at::Tensor next = backend.candidates.view({bs, width});
      const at::Tensor bases = backend.positions.view({bs, width}).select(1, 0);
      ok = ok && same(next.select(1, 0), get("next_bonus"), "next bonus tokens", cases) &&
           same(bases, get("new_seq_lens"), "next step bases", cases);
      if (!ok)
        ++failures;
    }
    if (cases == 0)
      throw std::runtime_error("fixture holds no cases");
    std::cout << "eagle_step cases=" << cases << " failures=" << failures
              << " widths=2,3,4 sample=argmax accept=verify_tree_greedy "
                 "commit=prepare_verify_commit_outputs\n";
    return failures == 0 ? 0 : 1;
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
