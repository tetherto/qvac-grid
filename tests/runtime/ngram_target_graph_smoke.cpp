#include "qvac_grid/speculative/ngram_cuda_graph.h"
#include "qvac_grid/speculative/ngram_info.h"
#include "qvac_grid/model_executor/speculative_cuda_graph_runner.h"
#include "qvac_grid/model_executor/model_runner.h"
#include "qvac_grid/layers/attention/paged_attention_backend.h"
#include "qvac_grid/kernels/package_kernels.h"
#include "qvac_grid/layers/attention/gdn_attention_metadata.h"

#include <c10/cuda/CUDAGuard.h>
#include <cstdlib>
#include <iostream>
#include <numeric>

using namespace qvac_grid;
namespace {
class Plan final : public PagedAttentionPlan {
 public:
  using PagedAttentionPlan::PagedAttentionPlan;
  at::Tensor packed, mask_indptr;
  void plan(const at::Tensor&, const at::Tensor&, const at::Tensor&,
            std::int64_t, ForwardMode, std::optional<std::int64_t>) override {}
  void set_custom_mask(const at::Tensor& mask, const at::Tensor& indptr) override {
    packed = mask; mask_indptr = indptr;
  }
 protected:
  void bind_wrapper(FullAttentionBatch&) const override {}
};
class Backend final : public PagedAttentionBackend {
 public:
  using PagedAttentionBackend::PagedAttentionBackend;
  at::ScalarType index_dtype() const override { return at::kInt; }
  std::unique_ptr<PagedAttentionPlan> create_plan(bool) override {
    return std::make_unique<Plan>(*this);
  }
 protected:
  void run(const at::Tensor&, const at::Tensor&, const at::Tensor&, const RadixAttention&,
           const PagedAttentionForwardArgs&) const override {}
};
// Exercises actual target ModelRunner capture/dispatch and production CSR/
// segment-packbits staging. Arithmetic-free model fixtures elsewhere cannot
// detect stale captured input addresses; this result depends on every buffer.
class Target final : public ExecutableModel {
 public:
  Target(ModelRunner& runner, const PackageKernels& kernels, std::int64_t width)
      : runner(runner), kernels(kernels), width(width) {}
  ModelRunner& runner;
  const PackageKernels& kernels;
  std::int64_t width, forwards = 0;
  std::string_view architecture() const noexcept override { return "target-graph-fixture"; }
  std::int64_t vocab_size() const noexcept override { return 1; }
  void load_weights() override {}
  std::unique_ptr<AttentionBackend> make_attention_backend() override {
    const auto i32 = at::TensorOptions().device(runner.device()).dtype(at::kInt);
    PagedAttentionGeometry geometry{"unused", runner.device(), 1, 1, 128, 1};
    geometry.req_to_token = at::arange(5 * 256, i32).view({5, 256});
    return std::make_unique<Backend>(kernels, geometry);
  }
  CudaGraphInit cuda_graph_init() override {
    CudaGraphInit init;
    init.verify = ngram_target_graph_init(runner, {1, 4}, width);
    return init;
  }
  void prepare_speculative_graph_inputs(ForwardBatch& f) override {
    // Simulate model-owned multimodal position deltas changing per request.
    f.mrope_positions = (f.positions + f.req_pool_indices.to(at::kLong).repeat_interleave(width) * 17)
        .expand({3, f.num_tokens()}).contiguous();
  }
  ModelRunnerOutput forward(ForwardBatch& f, std::int64_t) override {
    ++forwards;
    const auto& spec = static_cast<const NgramVerifyInput&>(*f.spec_info);
    const auto& plan = dynamic_cast<const Plan&>(
        dynamic_cast<Backend&>(*runner.attention_backend()).active_plan());
    const auto gdn = GatedDeltaBatch::target_verify_batch(f, f.mamba_cache_indices,
        at::arange(f.batch_size, f.seq_lens.options().dtype(at::kInt)));
    const auto ends = spec.attn_args.kv_indptr.slice(0, 1).to(at::kLong) - 1;
    const auto mask_ends = plan.mask_indptr.slice(0, 1).to(at::kLong) - 1;
    auto rows = spec.attn_args.kv_indices.index_select(0, ends).to(at::kLong) +
        plan.packed.index_select(0, mask_ends).to(at::kLong) + f.seq_lens +
        f.mamba_cache_indices.to(at::kLong) + f.req_pool_indices.to(at::kLong) +
        gdn.query_start_loc.slice(0, 1).to(at::kLong);
    auto values = f.input_ids + f.positions + f.out_cache_loc + f.mrope_positions.select(0, 0) +
        spec.retrieve_next_token.flatten() + spec.retrieve_next_sibling.flatten() +
        rows.repeat_interleave(width);
    ModelRunnerOutput result;
    result.state_updated = true;
    result.logits_output.hidden_states = values.unsqueeze(1);
    result.logits_output.next_token_logits = values.to(at::kFloat).unsqueeze(1);
    return result;
  }
};
}
int main() {
  const char* path = std::getenv("QVAC_GRID_TEST_NGRAM_PACKAGE");
  int devices = 0;
  if (!path || cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
    std::cout << "SKIP: NGRAM package and GPU required\n";
    return 77;
  }
  try {
    c10::cuda::CUDAGuard guard(0);
    const auto package_path = std::filesystem::path(path);
    auto package = std::make_shared<AotKernelPackage>(
        KernelManifest::from_file(package_path / "manifest.json"), package_path);
    PackageKernels kernels(package, 0);
    std::int64_t checks = 0;
    for (const auto width : {1, 4, 12, 33}) {
      ModelRunnerConfig config;
      config.devices = {0}; config.init_collectives = false;
      config.state_slots = 5; config.max_sequence_length = 256;
      config.sampling_kernels = &kernels;
      Target* model = nullptr;
      ModelRunner runner(config, ModelFactory{[&](ModelRunner& r) {
        auto result = std::make_unique<Target>(r, kernels, width);
        model = result.get(); return result;
      }});
      runner.initialize(); runner.alloc_memory_pool(); runner.init_attention_backends();
      runner.init_cuda_graphs();
      TORCH_CHECK(runner.speculative_graph_runner()->state(
          SpeculativeCudaGraphRunner::Phase::Verify, width).capture_count == 2,
          "target verify buckets were not captured");
      for (const auto bs : {3, 1, 4, 2, 1}) {
        ForwardBatch f;
        f.forward_mode = ForwardMode::TARGET_VERIFY;
        f.device = runner.device(); f.batch_size = bs;
        const auto i64 = at::TensorOptions().device(f.device).dtype(at::kLong);
        f.input_ids = at::arange(bs * width, i64) + checks;
        f.positions = at::arange(bs * width, i64) + 7;
        f.out_cache_loc = at::arange(bs * width, i64) + 29;
        f.req_pool_indices = at::arange(1, bs + 1, i64.dtype(at::kInt)).flip(0);
        f.mamba_cache_indices = at::arange(bs, i64.dtype(at::kInt)) + 5;
        std::vector<std::int64_t> lengths;
        for (int row = 0; row < bs; ++row) {
          lengths.push_back((checks * 13 + row * 11) % 100 + 1);
          f.req_pool_indices_cpu.push_back(bs - row);
        }
        f.seq_lens = at::tensor(lengths, at::kLong).to(f.device);
        f.seq_lens_cpu = lengths;
        f.seq_lens_sum = std::accumulate(lengths.begin(), lengths.end(), std::int64_t{0});
        auto spec = std::make_shared<NgramVerifyInput>();
        spec->draft_token_num = width;
        spec->retrieve_next_token = at::arange(bs * width, i64).view({bs, width}) % width;
        spec->retrieve_next_sibling = -spec->retrieve_next_token - 1;
        spec->custom_mask = at::arange((f.seq_lens_sum + bs * width) * width, i64) % 3 != 0;
        f.spec_info = spec;
        runner.attention_backend()->init_forward_metadata(f); f.mark_forward_metadata_ready();
        model->prepare_speculative_graph_inputs(f);
        const auto expected = runner.forward_prepared(f);
        const auto before = model->forwards;
        const auto actual = runner.forward(f);
        TORCH_CHECK(actual.can_run_graph && model->forwards == before,
            "target verification silently ran eager");
        TORCH_CHECK(at::equal(actual.logits_output.next_token_logits,
                             expected.logits_output.next_token_logits) &&
            at::equal(actual.logits_output.hidden_states, expected.logits_output.hidden_states),
            "target replay changed logits/hidden states after input, mask or batch changes");
        ++checks;
      }
      runner.release_cuda_graphs();
    }
    std::cout << checks << " changing-input target graph replays equal eager; padded rows and masks isolated\n";
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n'; return 1;
  }
}
