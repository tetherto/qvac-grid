#include "qvac_grid/speculative/spec_utils.h"
#include "qvac_grid/speculative/target_runtime.h"
#include "qvac_grid/model_executor/model_runner.h"
#include "qvac_grid/layers/attention/gdn_attention_metadata.h"
#include "qvac_grid/mem_cache/mamba_state_pool.h"
#include "qvac_grid/mem_cache/paged_attention_kv_pool.h"
#include "qvac_grid/kernels/package_kernels.h"
#include "qvac_grid/model_loader/torch_checkpoint.h"
#include <c10/cuda/CUDAGuard.h>
#include <fstream>
#include <iostream>
#include <sstream>

using namespace qvac_grid;
namespace {
// Exercising the real runner/pool binding does not require checkpoint weights.
// Model arithmetic is covered by whole-model serving qualification separately.
class Target final : public ExecutableModel {
 public:
  explicit Target(ModelRunner& runner) : runner(runner) {}
  std::string_view architecture() const noexcept override { return "target-runtime-fixture"; }
  std::int64_t vocab_size() const noexcept override { return 1; }
  void load_weights() override {}
  ModelRunnerOutput forward(ForwardBatch& f, std::int64_t) override {
    TORCH_CHECK(is_target_verify(f.forward_mode) && f.mamba_cache_indices.defined(),
        "target runner did not receive the resolved state slots");
    // Recycle the mapping inside the forward, after metadata resolution.
    // A post-forward gather would commit to these wrong destinations.
    for (const auto slot : std::vector<std::int64_t>{f.req_pool_indices_cpu.front()}) {
      runner.end_kv_sequence(slot);
      runner.begin_external_sequence(slot, 7, 0);
    }
    ++forwards;
    ModelRunnerOutput result;
    result.state_updated = true;
    result.logits_output.next_token_logits = at::zeros({f.num_tokens(), 1},
                                                       f.seq_lens.options().dtype(at::kFloat));
    return result;
  }
  ModelRunner& runner;
  int forwards = 0;
};
}
int main(int argc, char** argv) {
  if (argc != 3) return 77;
  try {
    c10::cuda::CUDAGuard guard(0);
    const at::Device device(at::kCUDA, 0);
    const std::filesystem::path root(argv[1]), path(argv[2]);
    auto package = std::make_shared<AotKernelPackage>(
        KernelManifest::from_file(path / "manifest.json"), path);
    PackageKernels kernels(package, 0);
    TorchCheckpoint tensors(root);
    std::ifstream file(root / "cases.json");
    std::stringstream contents; contents << file.rdbuf();
    std::size_t cases = 0, checks = 0;
    const auto scenarios = json::parse(contents.str());
    for (const auto& c : scenarios.array()) {
      const auto name = c.at("id").string();
      const auto load = [&](const char* key) { return tensors.load(name + "." + key).to(device); };
      const auto compare = [&](const at::Tensor& actual, const char* key) {
        TORCH_CHECK(at::equal(actual, load(key)), "target commit differs from T: ", name, ".", key);
        ++checks;
      };
      const auto width = c.at("width").integer(), bs = c.at("bs").integer();
      const auto index = load("accept_index"), lens = load("accept_lens"), seq = load("seq_lens");
      const auto state = load("state_indices"), track = c.at("track").boolean()
          ? load("track_indices") : at::Tensor();
      const auto steps = verify_commit_steps(kernels, index, lens,
          track.defined() ? seq : at::Tensor(), width, 8);
      compare(steps.last_correct, "last_correct");
      if (track.defined()) compare(steps.track, "steps_to_track");
      ModelRunnerConfig config;
      config.devices = {0}; config.init_collectives = false;
      config.state_slots = 5; config.max_sequence_length = 64 + width*3;
      config.sampling_kernels = &kernels;
      Target* target = nullptr;
      ModelFactory factory{[&](ModelRunner& runner) {
        auto model = std::make_unique<Target>(runner); target = model.get(); return model;
      }};
      ModelRunner runner(config, factory);
      runner.initialize();
      ModelMemoryLayout layout;
      layout.kv_page_size = 1; layout.kv_head_dim = 8; layout.kv_dtype = at::kFloat;
      layout.gated_delta_layers = 2; layout.gated_delta_conv_width = 3;
      layout.gated_delta_conv_length = 4; layout.gated_delta_value_heads = 1;
      layout.gated_delta_value_dim = 2; layout.gated_delta_key_dim = 2;
      layout.gated_delta_conv_dtype = at::kBFloat16; layout.gated_delta_state_dtype = at::kFloat;
      runner.init_memory_pool(layout, load("key0").size(0)-1, 7);
      runner.alloc_memory_pool(); runner.init_attention_backends();
      auto& pool = *runner.state_pools().front();
      for (int i=0; i<2; ++i) (void)pool.register_gdn_layer(3, 4, 1, 2, 2);
      // Irregular NGRAM and learned-draft chain layouts share the commit.
      pool.reserve_speculative(bs, width, c.at("topk").integer());
      pool.packed_gdn_temporal().copy_(load("temporal"));
      pool.packed_gdn_convolution().copy_(load("conv"));
      pool.packed_gdn_intermediate_temporal().copy_(load("intermediate_temporal"));
      pool.packed_gdn_intermediate_convolution_windows().copy_(load("intermediate_conv"));
      // No recurrent component is a valid target, including empty batches.
      commit_mamba_states_after_verify(kernels, nullptr, {}, {}, index, width, {}, {}, 0);
      auto& kv = *runner.kv_pools().front();
      (void)kv.register_mha_layer(2);
      (void)kv.register_mha_layer(2);
      for (std::size_t layer=0; layer<kv.layer_count(); ++layer) {
        const auto suffix = std::to_string(layer);
        kv.key_cache(layer).copy_(load(("key"+suffix).c_str()));
        kv.value_cache(layer).copy_(load(("value"+suffix).c_str()));
      }
      kv.init_kv_copy_and_warmup(kernels);
      ForwardBatch f;
      f.device = device; f.batch_size = bs; f.forward_mode = ForwardMode::TARGET_VERIFY;
      f.req_pool_indices = at::arange(1, bs+1, seq.options().dtype(at::kInt));
      f.seq_lens = seq; f.positions = at::zeros({bs*width}, seq.options());
      f.input_ids = at::zeros({bs*width}, seq.options());
      f.out_cache_loc = load("verify_loc");
      f.mamba_track_indices = track;
      f.mamba_track_mask = at::ones({bs}, seq.options().dtype(at::kBool));
      f.mamba_track_seqlens = seq;
      auto spec = std::make_shared<NgramVerifyInput>(); spec->draft_token_num = width;
      f.spec_info = spec;
      const auto cpu_seq = seq.cpu(), cpu_state = state.cpu();
      std::int32_t next_location = bs*width+1;
      for (std::int64_t row=0; row<bs; ++row) {
        const auto slot = row+1, length = cpu_seq[row].item<std::int64_t>();
        f.req_pool_indices_cpu.push_back(slot); f.seq_lens_cpu.push_back(length);
        f.seq_lens_sum += length;
        runner.begin_external_sequence(slot, cpu_state[row].item<std::int64_t>(), 0);
        std::vector<std::int32_t> locations;
        for (std::int64_t i=0; i<length; ++i) locations.push_back(next_location++);
        runner.assign_kv_locations(slot, 0, locations);
      }
      auto hooks = bind_ngram_target_runtime(runner, true, 8);
      hooks.prepare_mamba_track(f);
      TORCH_CHECK(at::equal(f.mamba_cache_indices, state) &&
          !f.mamba_track_mask.defined() && !f.mamba_track_seqlens.defined(),
          "target preparation lost state slots or retained extend-time tracking");
      const auto output = hooks.forward(f, true, nullptr);
      TORCH_CHECK(target->forwards == 1 && output.output.state_updated &&
          !at::equal(runner.recurrent_state_indices(f.req_pool_indices), state),
          "target verify did not run through the existing model runner");
      // Both mapping tables now disagree with the forward's snapshots.
      kv.state_to_token().fill_(bs*width+3);
      hooks.commit_mamba_states(f, lens, index, width);
      hooks.move_accept_tokens(f, index, lens-1);
      compare(pool.packed_gdn_temporal(), "expected_temporal");
      compare(pool.packed_gdn_convolution(), "expected_conv");
      for (std::size_t layer=0; layer<kv.layer_count(); ++layer) {
        const auto suffix = std::to_string(layer);
        compare(kv.key_cache(layer), ("expected_key"+suffix).c_str());
        compare(kv.value_cache(layer), ("expected_value"+suffix).c_str());
      }
      ++cases;
    }
    std::cout << cases << " real target pool commits / " << checks << " exact T tensors pass\n";
  } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
