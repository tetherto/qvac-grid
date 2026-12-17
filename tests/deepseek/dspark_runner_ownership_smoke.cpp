#include "qvac_grid/models/deepseek_v4/deepseek_v4_executable_model.h"
#include "qvac_grid/managers/draft_tp_worker.h"
#include <iostream>
using namespace qvac_grid;
namespace {
void require(bool value) { if (!value) throw std::runtime_error("DSpark runner ownership regression"); }
template<class F> void rejects(F&& fn) {
  try { fn(); } catch (const std::logic_error&) { return; }
  throw std::runtime_error("invalid DSpark draft operation accepted");
}
}
int main(int argc, char** argv) {
  try {
    if (argc != 2) return 2;
    ModelRunnerConfig config;
    config.devices = {0}; config.init_collectives = false;
    ModelFactory factory{[](ModelRunner&) {
        return std::make_unique<DeepseekV4DSparkExecutableModel>(2, nullptr, nullptr,
            DeepseekV4ForCausalLM::AllReduce{}, DeepseekV4ForCausalLM::AllGather{});
      }};
    DraftTpModelWorker worker(std::make_unique<ModelRunner>(config, factory));
    auto& runner = worker.runner();
    require(runner.architecture() == "DeepseekV4ForCausalLMDSpark");
    require(runner.kv_pools().empty() && runner.dsa_pools().empty());
    ForwardBatch batch;
    batch.spec_info = std::make_shared<DSparkForwardInput>();
    batch.forward_metadata_ready = true;
    for (auto mode : {ForwardMode::EXTEND, ForwardMode::DECODE,
                      ForwardMode::DRAFT_EXTEND_V2, ForwardMode::TARGET_VERIFY}) {
      batch.forward_mode = mode;
      rejects([&] { runner.forward_prepared(batch); });
    }
    rejects([&] { runner.initialize(); });
    rejects([&] { static_cast<DeepseekV4DSparkExecutableModel&>(runner.model()).model(); });
    require(runner.forward_pass_id() == 0);
    const auto model_config = DeepseekV4ModelConfig::from_model_directory(argv[1]);
    DeepseekV4KvPool pool(model_config, {256, 256, 256, 128, 16, 256},
        model_config.dspark_block_size + 1, at::Device(at::kCPU));
    const auto bytes = pool.allocated_bytes();
    const auto* data = pool.dspark_swa_buffer(0).const_data_ptr();
    std::vector<at::Tensor> owned;
    pool.transfer_dspark_storage(owned);
    require(owned.size() == model_config.dspark_target_layer_ids.size());
    require(pool.allocated_bytes() == bytes && owned[0].const_data_ptr() == data);
    require(pool.dspark_swa_buffer(0).const_data_ptr() == data);
    pool.dspark_swa_buffer(0).fill_(7);
    require(owned[0].eq(7).all().item<bool>());
    rejects([&] { pool.transfer_dspark_storage(owned); });
    std::cout << "DSpark typed-mode rejection, distinct runner and stage storage transfer PASS\n";
  } catch (const std::exception& error) { std::cerr << error.what() << '\n'; return 1; }
}
