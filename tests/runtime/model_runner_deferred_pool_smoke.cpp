#include "qvac_grid/model_executor/executable_model.h"
#include "qvac_grid/model_executor/model_runner.h"
#include "qvac_grid/model_executor/model_runner_output.h"
#include "qvac_grid/models/qwen4_exp/qwen_executable_model.h"
#include <c10/cuda/CUDAFunctions.h>

#include <iostream>
#include <memory>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace {

class DeferredPoolModel final : public qvac_grid::ExecutableModel {
 public:
  std::string_view architecture() const noexcept override { return "DeferredPool"; }
  void load_weights() override {}
  qvac_grid::ModelRunnerOutput forward(qvac_grid::ForwardBatch&, std::int64_t) override {
    return {};
  }
  std::int64_t vocab_size() const noexcept override { return 16; }
};

void require(bool condition, const char* message) {
  if (!condition) throw std::runtime_error(message);
}

class NoHostSync {
 public:
  NoHostSync() : previous_(c10::cuda::warning_state().get_sync_debug_mode()) {
    c10::cuda::warning_state().set_sync_debug_mode(c10::cuda::SyncDebugMode::L_ERROR);
  }
  ~NoHostSync() {
    c10::cuda::warning_state().set_sync_debug_mode(previous_);
  }
 private:
  c10::cuda::SyncDebugMode previous_;
};

}  // namespace

int main() {
  try {
    // Exercise the real model's metadata, not just a hand-built shared layout.
    // Qwen4Exp registers GDN temporal state as FP32; reserving the shared
    // default BF16 state made the model fail before serving its first request.
    qvac_grid::QwenModelConfig qwen_config;
    qwen_config.num_hidden_layers = 1;
    qwen_config.layer_types = {"linear_attention"};
    qwen_config.linear_num_key_heads = 2;
    qwen_config.linear_num_value_heads = 4;
    qwen_config.linear_key_head_dim = 2;
    qwen_config.linear_value_head_dim = 2;
    qwen_config.linear_conv_kernel_dim = 4;
    const auto qwen_layout = qvac_grid::QwenExecutableModel::memory_layout(
        qwen_config, /*tp_size=*/2, /*layer_limit=*/0);
    require(qwen_layout.gated_delta_layers == 1 &&
                qwen_layout.external_kv_device_mapping &&
                qwen_layout.gated_delta_conv_dtype == at::kBFloat16 &&
                qwen_layout.gated_delta_state_dtype == at::kFloat,
            "Qwen4Exp shared state metadata disagrees with its GDN layer");
    qvac_grid::ModelRunnerConfig config;
    config.devices = {0};
    config.state_slots = 5;
    config.max_sequence_length = 16;
    config.init_collectives = false;
    qvac_grid::ModelFactory factory;
    factory.make_model = [](qvac_grid::ModelRunner&) {
      return std::make_unique<DeferredPoolModel>();
    };
    qvac_grid::ModelRunner runner(config, factory);
    require(runner.kv_pools().empty() && runner.state_pools().empty(),
            "constructor allocated deferred pools");
    require(runner.kv_sequence_length(1) == 0,
            "inactive own-cache slot did not report length zero");

    runner.configure_request_capacity(3);
    qvac_grid::ModelMemoryLayout layout;
    layout.kv_page_size = 1;
    layout.kv_head_dim = 4;
    layout.kv_dtype = at::kFloat8_e4m3fn;
    layout.defer_kv_storage = true;
    layout.gated_delta_layers = 1;
    layout.gated_delta_conv_width = 6;
    layout.gated_delta_conv_length = 3;
    layout.gated_delta_value_heads = 2;
    layout.gated_delta_value_dim = 2;
    layout.gated_delta_key_dim = 2;
    layout.gated_delta_state_dtype = qwen_layout.gated_delta_state_dtype;
    runner.init_memory_pool(layout, /*max_total_tokens=*/32,
                            /*recurrent_slots=*/2);
    auto& kv = *runner.kv_pools().front();
    auto& state = *runner.state_pools().front();
    const std::size_t kv_layer = kv.register_mha_layer(/*kv_heads=*/2);
    const std::size_t state_layer = state.register_gdn_layer(
        6, 3, 2, 2, 2, at::kBFloat16, at::kFloat);
    require(!kv.storage_allocated(), "deferred KV storage was allocated by registration");
    runner.reset_state();
    require(!kv.storage_allocated(), "clearing descriptors allocated deferred KV storage");
    kv.allocate_storage();
    require(kv.key_cache(kv_layer).sizes() == at::IntArrayRef({33, 2, 4}) &&
                kv.key_cache(kv_layer).scalar_type() == at::kFloat8_e4m3fn,
            "deferred KV storage shape or dtype");
    require(state.gdn_convolution_state(state_layer).sizes() ==
                at::IntArrayRef({3, 6, 3}) &&
                state.gdn_temporal_state(state_layer).scalar_type() == at::kFloat,
            "deferred recurrent storage shape or dtype");

    {
      NoHostSync guard;
      runner.begin_external_sequence(1, 1, 0);
    }
    runner.assign_kv_locations(1, 0, std::vector<std::int32_t>{1, 2, 3});
    const auto locations = runner.request_token_locations(1);
    require(std::vector<std::int32_t>(locations.begin(), locations.end()) ==
                std::vector<std::int32_t>({1, 2, 3}) &&
                runner.kv_sequence_length(1) == 3 &&
                runner.recurrent_state_slot(1) == 1,
            "external placement did not bind to the shared pools");
    // The runner owns this request row, so it writes the shared request
    // table; a host-planned model maps no device pages.
    const auto placed_row = [&] {
      return at::equal(kv.state_to_token().select(0, 1).narrow(0, 0, 4).cpu(),
                       at::tensor({1, 2, 3, 0}, at::kInt)) &&
             kv.state_to_token().select(0, 1).narrow(0, 4, 12).count_nonzero().item<int>() == 0;
    };
    require(placed_row(), "external placement did not write the request row");
    require(kv.page_table().select(0, 1).count_nonzero().item<int>() == 0,
            "host-planned external placement uploaded device pages");
    runner.ensure_kv_capacity(1, 3);
    bool rejected_unplaced_capacity = false;
    try {
      runner.ensure_kv_capacity(1, 4);
    } catch (const std::logic_error&) {
      rejected_unplaced_capacity = true;
    }
    require(rejected_unplaced_capacity && runner.kv_sequence_length(1) == 3 && placed_row(),
            "external capacity validation accepted an unplaced position");
    require(runner.reserve_kv_sequence(1, 3),
            "host-planned external placement was not registered with the pool");
    bool rejected_truncation = false;
    try {
      runner.truncate_kv_sequence(1, 4);
    } catch (const std::invalid_argument&) {
      rejected_truncation = true;
    }
    require(rejected_truncation && runner.kv_sequence_length(1) == 3,
            "invalid external truncation changed shared-pool state");
    bool rejected_busy_state = false;
    try {
      runner.begin_external_sequence(2, 1, 0);
    } catch (const std::logic_error&) {
      rejected_busy_state = true;
    }
    require(rejected_busy_state && !runner.kv_sequence_active(2) &&
                runner.kv_state_slot_cleared(2),
            "failed external binding retained partial KV ownership");
    runner.truncate_kv_sequence(1, 2);
    require(runner.kv_sequence_length(1) == 3 && placed_row(),
            "external truncation did not preserve allocator lookahead");
    require(runner.reserve_kv_sequence(1, 3),
            "retained external placement could not be recommitted");
    runner.end_kv_sequence(1);
    require(!runner.has_active_sequences(), "external sequence survived release");

    // Reusing logical rows with different recurrent slots must enqueue the
    // mapping writes without waiting for the preceding model forward.
    {
      NoHostSync guard;
      runner.begin_external_sequence(1, 2, 0);
      runner.begin_external_sequence(2, 1, 0);
    }
    const auto rows = at::arange(3, at::TensorOptions().device(at::kCUDA).dtype(at::kInt));
    auto mapped = runner.recurrent_state_indices(rows).cpu();
    require(mapped[0].item<int>() == 0 && mapped[1].item<int>() == 2 &&
                mapped[2].item<int>() == 1,
            "reused request rows have stale recurrent mappings");
    runner.end_kv_sequence(1);
    runner.end_kv_sequence(2);
    {
      NoHostSync guard;
      require(runner.begin_kv_sequence(1, 0), "standalone sequence allocation failed");
    }
    mapped = runner.recurrent_state_indices(rows).cpu();
    require(mapped[1].item<int>() == runner.recurrent_state_slot(1) &&
                mapped[2].item<int>() == 0,
            "standalone recurrent mapping or released row is stale");
    runner.end_kv_sequence(1);

    std::cout << "model_runner_deferred_pool_smoke: ok\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "model_runner_deferred_pool_smoke: " << error.what() << '\n';
    return 1;
  }
}
