#include "qvac_grid/model_executor/model_runner.h"
#include "qvac_grid/mem_cache/kv_cache_configurator.h"

#include <c10/cuda/CUDAFunctions.h>
#include <iostream>
#include <limits>
#include <stdexcept>

using namespace qvac_grid;
namespace {
class PoolModel final : public ExecutableModel {
 public:
  std::string_view architecture() const noexcept override { return "PoolFixture"; }
  void load_weights() override {}
  ModelRunnerOutput forward(ForwardBatch&, std::int64_t) override { return {}; }
  std::int64_t vocab_size() const noexcept override { return 16; }
};
void require(bool ok, const char* message) {
  if (!ok) throw std::runtime_error(message);
}
template<class F> void rejects(F work) {
  bool rejected = false;
  try { work(); } catch (const std::exception&) { rejected = true; }
  require(rejected, "invalid DSA runner pool operation was accepted");
}
}
int main(int argc, char** argv) {
  try {
    const bool validation_only = argc == 2 && std::string_view(argv[1]) == "--validation-only";
    if (!validation_only && !c10::cuda::device_count()) {
      std::cout << "QVAC_GRID_TEST_SKIPPED: CUDA required\n"; return 77;
    }
    ModelFactory factory;
    factory.make_model = [](ModelRunner&) { return std::make_unique<PoolModel>(); };
    ModelRunnerConfig config;
    config.devices = {0}; config.init_collectives = false;
    config.state_slots = 3; config.max_sequence_length = 513;
    ModelRunner runner(config, factory);
    ModelMemoryLayout layout;
    layout.kv_page_size = 256; layout.kv_head_dim = 8;
    layout.defer_kv_storage = true; layout.external_kv_device_mapping = true;
    layout.dsa_pool.emplace();
    auto& d = *layout.dsa_pool;
    d.page_size = 256; d.kv_lora_rank = 8; d.index_head_dim = 128;
    d.index_kpool = 4; d.index_kpool_compress = true;
    d.layer_ids = {3, 7}; d.skip_topk_layers = {false, true};
    require(KVCacheConfigurator::compute_cell_size(layout) == 65,
        "DSA compact-layer coefficient must price latent storage and active index keys");
    rejects([&] { (void)KVCacheConfigurator::compute_cell_size(layout, 1); });
    auto invalid = layout; invalid.kv_page_size = 64;
    rejects([&] { runner.init_memory_pool(invalid, 512, 2); });
    invalid = layout;
    invalid.dsa_pool->qk_rope_head_dim = std::numeric_limits<std::int64_t>::max();
    rejects([&] { runner.init_memory_pool(invalid, 512, 2); });
    rejects([&] { runner.init_memory_pool(layout, 513, 2); });
    require(runner.kv_pools().empty() && runner.dsa_pools().empty(),
        "invalid descriptor partially initialized runner pools");
    if (validation_only) {
      std::cout << "PASS DSA runner descriptor pricing and pre-allocation rejection without CUDA initialization\n";
      return 0;
    }
    runner.init_memory_pool(layout, 512, 2);
    require(runner.dsa_pools().size() == 1 && runner.kv_pools().size() == 1 &&
        runner.kv_pools()[0]->memory_usage_bytes() == 0,
        "DSA runner must allocate alternate storage without duplicate MHA KV");
    auto& pool = *runner.dsa_pools()[0];
    require(pool.descriptor().size == 512 && pool.descriptor().max_running_requests == 2 &&
        pool.get_key_buffer(3).sizes() == at::IntArrayRef({768, 1, 8}) &&
        pool.get_index_k_with_scale_buffer(7).size(0) == 0 &&
        pool.compress_tail_k(3).sizes() == at::IntArrayRef({3, 4, 128}),
        "runner did not resolve capacities from shared request/token limits");
    rejects([&] { (void)runner.begin_kv_sequence(1, 3); });
    runner.begin_external_sequence(1, 1, 0);
    const std::vector<std::int32_t> places{256, 257, 258};
    runner.assign_kv_locations(1, 0, places);
    require(runner.reserve_kv_sequence(1, 3) && runner.kv_sequence_length(1) == 3 &&
        runner.kv_pools()[0]->state_to_token()[1][2].item<int>() == 258,
        "DSA physical locations did not follow shared allocator placement");
    pool.get_key_buffer(3)[256].fill_(7);
    pool.compress_tail_k(3)[1].fill_(5);
    runner.end_kv_sequence(1);
    require(!runner.has_active_sequences() && pool.get_key_buffer(3)[256][0][0].item<float>() == 7 &&
        pool.compress_tail_k(3)[1][0][0].item<float>() == 5,
        "releasing a request destroyed allocator-owned prefix storage");
    runner.begin_external_sequence(2, 2, 3);
    runner.assign_kv_locations(2, 0, places);
    runner.reset_state();
    require(!runner.has_active_sequences() &&
        runner.kv_pools()[0]->state_to_token().count_nonzero().item<int>() == 0 &&
        pool.get_key_buffer(3)[256][0][0].item<float>() == 7,
        "reset did not clear placement independently of physical DSA storage");
    std::cout << "PASS DSA descriptor sizing, runner ownership, external placement, release/reuse/reset and unsupported-layout rejections\n";
    return 0;
  } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
