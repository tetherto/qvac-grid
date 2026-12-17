#include "qvac_grid/managers/draft_tp_worker.h"
#include "qvac_grid/distributed/nccl_group.h"
#include "qvac_grid/speculative/draft_worker_common.h"
#include <iostream>
using namespace qvac_grid;
namespace {
void require(bool ok) { if (!ok) throw std::runtime_error("prepared runner regression"); }
template<class F> void rejects(F f) {
  try { f(); } catch (const std::exception&) { return; }
  throw std::runtime_error("invalid prepared forward accepted");
}
struct Inputs final : AttentionSpecInput { at::Tensor selected; };
struct Model final : ExecutableModel {
  bool loaded = false;
  std::int64_t ended = -1;
  void end_sequence(std::int64_t slot) override { ended = slot; }
  std::string_view architecture() const noexcept override { return "prepared-test"; }
  std::int64_t vocab_size() const noexcept override { return 2; }
  void load_weights() override { loaded = true; }
  ModelRunnerOutput forward(ForwardBatch& batch, std::int64_t) override {
    auto inputs = std::dynamic_pointer_cast<Inputs>(batch.spec_info);
    if (!loaded || !inputs || !batch.hidden_states.defined())
      throw std::invalid_argument("prepared model inputs missing");
    auto hidden = batch.hidden_states + batch.input_ids.unsqueeze(1);
    if (inputs->selected.defined()) hidden = hidden.index_select(0, inputs->selected);
    ModelRunnerOutput out;
    out.logits_output.hidden_states = hidden;
    out.logits_output.next_token_logits = hidden * 2;
    return out;
  }
};
}
int main() {
  try {
    ModelRunnerConfig config;
    config.devices = {0}; config.state_slots = 4; config.init_collectives = false;
    ModelFactory factory{[](ModelRunner&) { return std::make_unique<Model>(); }};
    ModelRunner target(config, factory);
    DraftTpModelWorker draft(std::make_unique<ModelRunner>(config, factory));
    auto& runner = draft.runner();
    for (auto* r : {&target, &runner}) { r->initialize(); r->alloc_memory_pool(); r->init_attention_backends(); }
    require(draft.kv_sequence_length(1) == 0);
    draft.end_kv_sequence(1);
    require(static_cast<Model&>(runner.model()).ended == 1);
    require(static_cast<Model&>(target.model()).ended == -1);
    ForwardBatch batch;
    batch.input_ids = at::arange(3, at::kFloat);
    batch.hidden_states = at::ones({3, 2});
    auto inputs = std::make_shared<Inputs>();
    batch.spec_info = inputs;
    batch.forward_metadata_ready = true;
    for (auto mode : {ForwardMode::EXTEND, ForwardMode::DECODE,
                      ForwardMode::DRAFT_EXTEND_V2, ForwardMode::TARGET_VERIFY}) {
      batch.forward_mode = mode;
      inputs->selected = mode == ForwardMode::DRAFT_EXTEND_V2 ? at::tensor({2}, at::kLong) : at::Tensor{};
      auto out = runner.forward_prepared(batch);
      auto expected = batch.hidden_states + batch.input_ids.unsqueeze(1);
      if (inputs->selected.defined()) expected = expected.index_select(0, inputs->selected);
      require(at::equal(out.logits_output.hidden_states, expected));
      require(at::equal(out.logits_output.next_token_logits, expected * 2));
      require(target.forward_pass_id() == 0);
    }
    require(runner.forward_pass_id() == 4);
    std::vector<int> tail_order;
    auto sampler_hook = make_draft_sampler_capture_hook(
        [&](const at::Tensor& hidden, const at::Tensor& ids) {
          require(at::equal(hidden, batch.hidden_states + ids.unsqueeze(1)));
          tail_order.push_back(2);
        });
    runner.capture_tail_hooks.push_back([&](ModelRunner& owner, const ModelRunnerOutput& out,
        const ForwardBatch& forwarded, std::int64_t tokens) {
      require(&owner == &runner && &forwarded == &batch && tokens == 3);
      require(out.forward_pass_id == runner.forward_pass_id());
      tail_order.push_back(1);
    });
    runner.capture_tail_hooks.push_back(sampler_hook);
    runner.capture_tail_hooks.push_back([&](auto&, const auto&, const auto&, auto) {
      tail_order.push_back(3);
    });
    runner.forward_prepared(batch);
    require(tail_order.empty());
    runner.forward_prepared_capture(batch);
    require(tail_order == std::vector<int>({1, 2, 3}));
    // Missing capture output must fail before the sampler is invoked.
    try {
      sampler_hook(runner, {}, batch, 3);
      throw std::logic_error("missing hidden states accepted");
    } catch (const std::runtime_error& error) {
      require(std::string(error.what()) == "draft sampler set but the draft forward has no "
          "hidden_states to capture into the graph.");
    }
    require(tail_order == std::vector<int>({1, 2, 3}));
    batch.forward_mode = ForwardMode::TARGET_VERIFY;
    target.forward_prepared(batch);
    require(target.forward_pass_id() == 1 && runner.forward_pass_id() == 6);
    for (auto mode : {ForwardMode::IDLE, ForwardMode::PREBUILT}) {
      batch.forward_mode = mode;
      rejects([&] { runner.forward_prepared(batch); });
    }
    // IDLE with synchronized counts is an attention-DP shard's prepared
    // phase; without DP geometry, or without counts, it stays rejected.
    batch.forward_mode = ForwardMode::IDLE;
    batch.global_num_tokens_cpu = std::vector<std::int64_t>{0};
    rejects([&] { runner.forward_prepared(batch); });
    {
      ModelRunnerConfig dp = config;
      dp.dp_attention = DpAttentionConfig{ParallelTopology(1), 0, 2};
      dp.group = NcclGroup::create_process_group(0, 0, 1, ncclUniqueId{});
      ModelRunner shard(dp, factory);
      shard.initialize(); shard.alloc_memory_pool(); shard.init_attention_backends();
      auto out = shard.forward_prepared(batch);
      require(at::equal(out.logits_output.hidden_states, batch.hidden_states + batch.input_ids.unsqueeze(1)));
      require(shard.forward_pass_id() == 1);
      batch.global_num_tokens_cpu.reset();
      rejects([&] { shard.forward_prepared(batch); });
      batch.forward_mode = ForwardMode::TARGET_VERIFY;
      require(at::equal(shard.forward_prepared(batch).logits_output.hidden_states,
                        batch.hidden_states + batch.input_ids.unsqueeze(1)));
    }
    batch.global_num_tokens_cpu.reset();
    batch.forward_mode = ForwardMode::DECODE;
    batch.forward_metadata_ready = false;
    rejects([&] { runner.forward_prepared(batch); });
    batch.forward_metadata_ready = true;
    batch.spec_info.reset();
    rejects([&] { runner.forward_prepared(batch); });
    batch.spec_info = std::make_shared<AttentionSpecInput>();
    rejects([&] { runner.forward_prepared(batch); });
    runner.set_draft_attention_backends({}, std::make_unique<AttentionBackend>());
    require(&runner.draft_extend_attention_backend() != nullptr);
    rejects([&] { runner.draft_attention_backend(0, 1); });
    rejects([&] { runner.set_draft_attention_backends({}, std::make_unique<AttentionBackend>()); });
    std::cout << "prepared target/draft phase dispatch and isolation PASS\n";
  } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
