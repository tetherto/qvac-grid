#include "qvac_grid/speculative/dflash_worker_v2.h"
#include "qvac_grid/kernels/dflash_ops.h"
#include "qvac_grid/kernels/package_kernels.h"
#include "qvac_grid/model_loader/safetensors.h"
#include <ATen/cuda/CUDAGraph.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAFunctions.h>
#include <cstring>
#include <iostream>

using namespace qvac_grid;
namespace {
struct Fixture {
  SafetensorsFile file;
  explicit Fixture(const std::filesystem::path& p) : file(p) {}
  at::Tensor get(const std::string& name, bool host = false) const {
    const auto& info = file.tensor(name);
    auto dtype = info.dtype == "F32" ? at::kFloat : info.dtype == "I32" ? at::kInt : at::kLong;
    auto t = at::empty(info.shape, at::TensorOptions().dtype(dtype));
    const auto data = file.data(name);
    if (data.size() != t.nbytes()) throw std::runtime_error("Fixture dtype mismatch");
    std::memcpy(t.data_ptr(), data.data(), data.size());
    return host ? t : t.to(at::Device(at::kCUDA, 0));
  }
};
void check_equal(const at::Tensor& a, const at::Tensor& b, const std::string& label) {
  if (a.scalar_type() != b.scalar_type() || a.sizes() != b.sizes() || !at::equal(a, b))
    throw std::runtime_error(label + " differs from T");
}
struct Model final : DFlashModelHooks {
  std::size_t context_layer_count() const override { return 0; }
  const DFlashContextAttention& context_attention(std::size_t) const override { throw std::logic_error("unused"); }
  at::Tensor project_target_hidden(const at::Tensor&) const override { throw std::logic_error("unused"); }
};
}
int main(int argc, char** argv) {
  if (argc != 3) return 2;
  if (!c10::cuda::device_count()) return 77;
  try {
    c10::cuda::CUDAGuard guard(0);
    const at::Device device(at::kCUDA, 0);
    const std::filesystem::path manifest(argv[1]);
    auto package = std::make_shared<AotKernelPackage>(KernelManifest::from_file(manifest), manifest.parent_path());
    PackageKernels kernels(package, 0);
    Model model; KVLayerView view; KVLayerRouter router(view, {});
    int comparisons = 0;
    for (const auto& entry : std::filesystem::directory_iterator(argv[2])) {
      Fixture initial(entry.path() / "0.safetensors");
      auto cfg = initial.get("config", true);
      auto block = cfg[0].item<std::int64_t>(), bs = cfg[3].item<std::int64_t>();
      DFlashWorkerV2 worker(kernels, model, router, device, 0, std::nullopt, 1, block);
      int sync_count = 0;
      auto sync = [&](at::Tensor& t) { ++sync_count; if (bs > 1) t.copy_(t.flip({0})); };
      auto check = [&](const DFlashAcceptOutput& out, const Fixture& f, bool exact_mode) {
        check_equal(out.accept_len, f.get("accept"), "accepted drafts");
        check_equal(out.commit_lens, f.get("commit"), "committed lengths");
        check_equal(out.bonus, f.get("bonus"), "bonus IDs");
        check_equal(out.out_tokens, f.get("tokens"), "whole committed block including tail");
        check_equal(dflash_chain_accept_indices(out.commit_lens, block), f.get("indices"), "chain offsets");
        bool fused = f.get("fused", true)[0].item<bool>();
        if (exact_mode && (out.new_seq_lens.defined() != fused || worker.uses_triton_accept_bonus() != fused))
          throw std::runtime_error("Sticky accept fallback differs from T");
        if (out.new_seq_lens.defined()) {
          auto prefix = f.get("prefix_storage").slice(0, 0, bs * 2, 2);
          // The fused kernel adds in prefix's arithmetic dtype before store.
          check_equal(out.new_seq_lens, (prefix + f.get("commit")).to(at::kLong), "new sequence lengths");
          if (fused) check_equal(out.new_seq_lens, f.get("next"), "fused sequence lengths");
        }
        ++comparisons;
      };
      DFlashAcceptOutput previous;
      at::Tensor previous_tokens, previous_bonus, previous_commit, previous_next;
      void* first_tokens = nullptr;
      for (int version = 0; version < 3; ++version) {
        Fixture f(entry.path() / (std::to_string(version) + ".safetensors"));
        auto storage = f.get("candidates_storage"), candidates = storage.slice(1, 0, block);
        auto prefix_storage = f.get("prefix_storage"), prefix = prefix_storage.slice(0, 0, bs * 2, 2);
        auto out = worker.accept_block_greedy(candidates, f.get("logits"), prefix,
            version == 2 ? at::Tensor{} : f.get("predict"), sync);
        check(out, f, true);
        if (previous_tokens.defined()) {
          check_equal(previous.out_tokens, previous_tokens, "previous output slot lifetime");
          check_equal(previous.bonus, previous_bonus, "previous bonus slot lifetime");
          check_equal(previous.commit_lens, previous_commit, "previous commit slot lifetime");
          if (previous_next.defined()) check_equal(previous.new_seq_lens, previous_next, "previous length slot lifetime");
        }
        if (worker.uses_triton_accept_bonus()) {
          if (version == 0) first_tokens = out.out_tokens.data_ptr();
          if (version == 1 && out.out_tokens.data_ptr() == first_tokens) throw std::runtime_error("Missing double buffer");
          if (version == 2 && out.out_tokens.data_ptr() != first_tokens) throw std::runtime_error("Output slot not reused");
        }
        previous = out; previous_tokens = out.out_tokens.clone(); previous_bonus = out.bonus.clone();
        previous_commit = out.commit_lens.clone(); previous_next = out.new_seq_lens.defined() ? out.new_seq_lens.clone() : at::Tensor{};
      }
      if (sync_count != 3) throw std::runtime_error("Missing greedy TP sync");

      auto candidates = initial.get("candidates_storage").slice(1, 0, block).contiguous();
      auto logits = initial.get("logits"), prefix_storage = initial.get("prefix_storage");
      auto prefix = prefix_storage.slice(0, 0, bs * 2, 2);
      DFlashAcceptOutput out;
      auto run = [&] { out = worker.accept_block_greedy(candidates, logits, prefix, {}, sync); };
      C10_CUDA_CHECK(cudaDeviceSynchronize());
      auto stream = c10::cuda::getStreamFromPool(); c10::cuda::CUDAStreamGuard sg(stream);
      run();
      at::cuda::CUDAGraph graph; graph.capture_begin(); run(); graph.capture_end();
      for (int version = 0; version < 3; ++version) {
        Fixture f(entry.path() / (std::to_string(version) + ".safetensors"));
        candidates.copy_(f.get("candidates_storage").slice(1, 0, block));
        logits.copy_(f.get("logits")); prefix_storage.copy_(f.get("prefix_storage"));
        graph.replay(); check(out, f, false);
      }
      // Grow and shrink without changing the fixed model block width. Only
      // capacity growth may reallocate the alternating slots.
      DFlashWorkerV2 growth(kernels, model, router, device, 0, std::nullopt, 1, block);
      for (auto n : {std::int64_t(1), bs, std::min<std::int64_t>(3, bs), bs}) {
        auto c = candidates.slice(0, 0, n), p = prefix.slice(0, 0, n);
        auto prediction = at::argmax(logits, -1).view({bs, block}).slice(0, 0, n);
        auto result = growth.accept_block_greedy(c, {}, p, prediction);
        auto [accepted, bonus] = compute_dflash_correct_drafts_and_bonus(kernels, c, prediction);
        check_equal(result.accept_len, accepted, "growth accept");
        check_equal(result.bonus, bonus, "growth bonus");
      }
    }
    std::cout << comparisons << " acceptance eager/graph comparisons and buffer lifetime checks PASS\n";
  } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
  return 0;
}
