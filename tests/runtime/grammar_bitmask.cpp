#include "qvac_grid/model_executor/constrained_decoding.h"
#include "qvac_grid/kernels/grammar_ops.h"
#include "qvac_grid/kernels/package_kernels.h"
#include "qvac_grid/sampling/sampling_batch_info.h"
#include "qvac_grid/speculative/grammar_tree.h"

#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>

#include <filesystem>
#include <atomic>
#include <thread>
#include <iostream>
#include <limits>
#include <stdexcept>

namespace {
using namespace qvac_grid;
void require(bool ok, const char* message) {
  if (!ok) throw std::runtime_error(message);
}

struct Grammar final : TokenConstraint {
  std::uint32_t next = 31;
  bool done = false, fail = false;
  bool completed() const override { return done; }
  bool terminated() const override { return done; }
  void accept(std::uint32_t token) override {
    require(accept_speculative(token), "invalid grammar accept");
  }
  bool accept_speculative(std::uint32_t token) override {
    if (token != next || (fail && token == 32)) return false;
    ++next;
    return true;
  }
  void rollback_speculative(std::uint32_t count) override { next -= count; }
  void fill_bitmask_cpu(at::Tensor& row) override {
    row.zero_();
    row.data_ptr<std::int32_t>()[next / 32] =
        static_cast<std::int32_t>(1U << (next % 32));
  }
};

void check_masks(const PackageKernels& kernels, const at::Device& device) {
  // Word/block boundaries, non-vector-aligned tails and several batch sizes.
  for (const auto dtype : {at::kFloat, at::kHalf, at::kBFloat16}) {
    for (const std::int64_t vocab : {31, 32, 33, 4095, 4096, 4097, 129280}) {
      for (const std::int64_t batch : {1, 8}) {
        auto host = allocate_token_bitmask(vocab, batch, device);
        require(host.is_pinned(), "batch mask is pageable");
        auto expected = at::ones({batch, vocab});
        for (std::int64_t row = 0; row < batch; ++row) {
          // Unconstrained and fully masked rows occur in mixed traffic.
          for (std::int64_t token = 0; token < vocab; ++token) {
            if (row == 1 || (row != 2 && (token + row) % 3 != 0)) continue;
            host.data_ptr<std::int32_t>()[row * host.size(1) + token / 32] &=
                ~static_cast<std::int32_t>(1U << (token % 32));
            expected.data_ptr<float>()[row * vocab + token] =
                -std::numeric_limits<float>::infinity();
          }
        }
        auto actual = at::ones({batch, vocab}, expected.options().dtype(dtype).device(device));
        apply_token_bitmask_inplace(actual, host.to(device, true), kernels);
        require(at::equal(actual.cpu(), expected.to(dtype)), "batched grammar kernel differs from reference");
      }
    }
  }
  // A shorter mask leaves vocabulary padding untouched.
  auto mask = allocate_token_bitmask(32, 2, device).zero_().to(device, true);
  auto padded = at::ones({2, 65}, at::TensorOptions().device(device));
  apply_token_bitmask_inplace(padded, mask, kernels);
  require(padded.narrow(1, 0, 32).isneginf().all().item<bool>() &&
              padded.narrow(1, 32, 33).eq(1).all().item<bool>(), "vocabulary padding was masked");
}

void check_sampling_and_chain(const PackageKernels& kernels, const at::Device& device) {
  Grammar grammar, terminated;
  terminated.done = true;
  ResolvedSamplingParameters params;
  params.top_k = 1;
  params.logit_bias.emplace_back(31, 2.0F);
  std::vector<SamplingRow> rows{{&params, -1, &grammar}, {&params}, {&params, -1, &terminated}};
  SamplingBatchInfo sampling(rows, 65, device, nullptr, false);
  auto logits = at::ones({3, 65}, at::TensorOptions().device(device));
  sampling.apply_logits_bias(logits, kernels);
  auto expected = at::ones({3, 65});
  expected[0].fill_(-std::numeric_limits<float>::infinity());
  expected[0][31].fill_(1);
  expected.select(1, 31).add_(2);
  require(at::equal(logits.cpu(), expected), "mixed grammar/bias order differs");
  require(grammar.next == 31, "sampling advanced the grammar");

  const auto candidates = at::tensor({0, 31, 32, 33, 0, 31, 64, 33}, at::kLong)
                              .view({2, 4}).to(device);
  const auto tree = GrammarTree::from_linear_chain(candidates);
  std::vector<TokenConstraint*> grammars{&grammar, &grammar};
  auto verify = at::ones({8, 65}, at::TensorOptions().device(device));
  apply_speculative_chain_grammar(verify, tree.resolve(), grammars, kernels);
  auto reference = at::ones({8, 65});
  for (int row = 0; row < 6; ++row) {
    reference[row].fill_(-std::numeric_limits<float>::infinity());
    reference[row][31 + row % 4].fill_(1);
  }
  require(at::equal(verify.cpu(), reference), "chain masks or invalid-child rows differ");
  require(grammar.next == 31, "speculative walk did not roll back");
  grammar.fail = true;
  verify.fill_(1);
  apply_speculative_chain_grammar(verify, tree.resolve(), grammars, kernels);
  require(verify[1][32].isneginf().item<bool>() && grammar.next == 31,
          "matcher disagreement was not pruned and rolled back");
}
void check_tree(const PackageKernels& kernels, const at::Device& device) {
  Grammar grammar;
  // Child 1 is invalid; sibling 2 and its child 3 are valid. A second row
  // has no grammar. Traversal must restore the matcher, including on error.
  const auto candidates = at::tensor({0, 64, 31, 32, 0, 64, 31, 32}, at::kLong).view({2, 4}).to(device);
  const auto next = at::tensor({1, -1, 3, -1, 1, -1, 3, -1}, at::kLong).view({2, 4}).to(device);
  const auto sibling = at::tensor({-1, 2, -1, -1, -1, 2, -1, -1}, at::kLong).view({2, 4}).to(device);
  std::vector<TokenConstraint*> grammars{&grammar, nullptr};
  auto actual = at::ones({8, 65}, at::TensorOptions().device(device));
  auto expected = at::ones({8, 65});
  for (auto [node, token] : {std::pair{0, 31}, std::pair{2, 32}, std::pair{3, 33}}) {
    expected[node].fill_(-std::numeric_limits<float>::infinity());
    expected[node][token].fill_(1);
  }
  const auto tree = GrammarTree::from_device(next, sibling, candidates);
  apply_speculative_tree_grammar(actual, tree.resolve(), tree.next_token(), tree.next_sibling(), grammars, kernels);
  require(at::equal(actual.cpu(), expected) && grammar.next == 31,
          "tree masks, rejected siblings, unrestricted rows or rollback differ");
  grammar.fail = true;
  actual.fill_(1);
  apply_speculative_tree_grammar(actual, tree.resolve(), tree.next_token(), tree.next_sibling(), grammars, kernels);
  require(actual[2][32].isneginf().item<bool>() && grammar.next == 31,
          "tree matcher disagreement was not pruned and rolled back");
}

void check_grammar_snapshot(const at::Device& device, bool branching) {
  auto candidates = at::arange(8, at::TensorOptions().dtype(at::kLong).device(device))
                        .view({2, 4});
  auto next = at::tensor({1, -1, 3, -1, 1, -1, 3, -1}, at::kLong).view({2, 4}).to(device);
  auto sibling = at::tensor({-1, 2, -1, -1, -1, 2, -1, -1}, at::kLong).view({2, 4});
  const auto tree = branching ? GrammarTree::from_device(next, sibling, candidates)
                              : GrammarTree::from_linear_chain(candidates);
  // Model work queued after staging must neither alter the snapshot nor hold
  // its resolve event. A host callback holds that later stream frontier open.
  struct Gate {
    std::atomic<bool> release{false};
    cudaStream_t stream;
    ~Gate() {
      release.store(true);
      (void)cudaStreamSynchronize(stream);
    }
  } gate{{false}, c10::cuda::getCurrentCUDAStream(device.index()).stream()};
  const auto stream = c10::cuda::getCurrentCUDAStream(device.index());
  const auto status = cudaLaunchHostFunc(stream.stream(), [](void* data) {
    auto& release = static_cast<Gate*>(data)->release;
    while (!release.load()) std::this_thread::yield();
  }, &gate);
  require(status == cudaSuccess, "cannot enqueue the target-forward gate");
  at::cuda::CUDAEvent later;
  later.record(stream);
  const auto& host = tree.resolve();
  require(host.is_pinned() && at::equal(host, at::arange(8, at::kLong).view({2, 4})),
          "grammar snapshot is not a pinned copy of the draft frontier");
  if (branching)
    require(tree.next_token().is_pinned() &&
                tree.next_token()[0][2].item<std::int64_t>() == 3 &&
                tree.next_sibling()[0][1].item<std::int64_t>() == 2,
            "grammar tree links were not staged with the draft frontier");
  require(!later.query(), "grammar resolve waited for the target frontier");
  gate.release.store(true);
  later.synchronize();
  candidates.fill_(99);
  next.fill_(99);
  sibling.fill_(99);
  if (branching)
    require(tree.next_token()[0][2].item<std::int64_t>() == 3 &&
                tree.next_sibling()[0][1].item<std::int64_t>() == 2,
            "grammar snapshot aliases live tree links");
  require(host[0][0].item<std::int64_t>() == 0, "grammar snapshot aliases live candidates");
}
}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc != 2) throw std::invalid_argument("expected a kernel package manifest");
    const std::filesystem::path manifest(argv[1]);
    auto package = std::make_shared<qvac_grid::AotKernelPackage>(
        qvac_grid::KernelManifest::from_file(manifest), manifest.parent_path());
    qvac_grid::PackageKernels kernels(package, 0);
    const at::Device device(at::kCUDA, 0);
    // Production kernels and the H2D must respect the caller's current stream.
    const c10::cuda::CUDAStreamGuard stream(c10::cuda::getStreamFromPool(false, 0));
    check_grammar_snapshot(device, false);
    check_grammar_snapshot(device, true);
    check_masks(kernels, device);
    check_sampling_and_chain(kernels, device);
    check_tree(kernels, device);
    std::cout << "batch_mask=pass mixed_rows=pass rollback=pass current_stream=pass\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
