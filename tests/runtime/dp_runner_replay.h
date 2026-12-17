#pragma once

#include "qvac_grid/model_executor/model_runner.h"
#include "qvac_grid/utils/host_tensor.h"

namespace dp_runner_test {
using namespace qvac_grid;

class Backend final : public AttentionBackend {
 public:
  std::int64_t get_cuda_graph_seq_len_fill_value() const override { return 1; }
  void init_forward_metadata(ForwardBatch& batch) override {
    if (!batch.dp_padding_mode)
      throw std::runtime_error("attention planning preceded DP padding");
  }
};

class Model final : public ExecutableModel {
 public:
  std::string_view architecture() const noexcept override { return "runner-collective-test"; }
  std::int64_t vocab_size() const noexcept override { return 64; }
  void load_weights() override {}
  std::unique_ptr<AttentionBackend> make_attention_backend() override {
    return std::make_unique<Backend>();
  }
  ModelRunnerOutput forward(ForwardBatch& batch, std::int64_t) override {
    if (!batch.dp_padding_mode || !batch.original_batch_size ||
        (!is_idle(batch.forward_mode) && batch.needs_forward_metadata_init()))
      throw std::runtime_error("runner skipped padding or attention planning");
    ModelRunnerOutput output;
    output.logits_output.next_token_logits = batch.input_ids.reshape({-1, 1}).to(at::kFloat);
    output.logits_output.hidden_states = batch.input_embeds;
    return output;
  }
};

class Grammar final : public TokenConstraint {
 public:
  void accept(std::uint32_t) override {}
  bool completed() const override { return false; }
  bool terminated() const override { return false; }
  void fill_bitmask_cpu(at::Tensor& row) override { row.fill_(-1); }
  bool accept_speculative(std::uint32_t) override { return true; }
  void rollback_speculative(std::uint32_t) override {}
};

inline void sample(ModelRunner& runner, const ParallelTopology& topology, int rank) {
  Grammar grammar;
  ResolvedSamplingParameters params;
  params.top_k = 1;
  // Different replicas own different row counts and token IDs. A full-TP
  // MIN would either cross-contaminate tokens or deadlock on these shapes.
  const auto dp_rank = topology.attn_dp_rank(rank);
  const auto leader = topology.scheduler_leader(dp_rank);
  const auto options = at::TensorOptions().device(runner.device()).dtype(at::kFloat);
  for (bool unequal : {false, true}) {
    const std::size_t rows = unequal ? dp_rank + 1 : 2;
    std::vector<SamplingRow> sampling_rows(rows, SamplingRow{&params, -1, &grammar});
    SamplingBatchInfo info(sampling_rows, 64, runner.device(), nullptr, false);
    auto logits = at::zeros({static_cast<std::int64_t>(rows), 64}, options);
    logits.select(1, rank + 4).fill_(10);
    const auto tokens = runner.sampler().sample(logits, info);
    for (const auto& token : tokens)
      if (token.token_id != static_cast<std::uint32_t>(leader + 4))
        throw std::runtime_error("sampler synchronized independent DP replicas");
  }
}

inline void forward(ModelRunner& runner, const ParallelTopology& topology, int rank) {
  for (int idle_replica = -1; idle_replica < topology.attn_dp_size(); ++idle_replica) {
    std::vector<std::int64_t> counts;
    for (int r = 0; r < topology.attn_dp_size(); ++r)
      counts.push_back(r == idle_replica ? 0 : 2 * r + 1);
    const auto n = counts[topology.attn_dp_rank(rank)];
    ForwardBatch batch;
    batch.device = runner.device();
    batch.forward_mode = n ? ForwardMode::DECODE : ForwardMode::IDLE;
    batch.batch_size = n;
    const auto options = at::TensorOptions().device(batch.device).dtype(at::kLong);
    batch.input_ids = at::arange(n, options) + 10;
    batch.positions = at::arange(n, options);
    batch.input_embeds = at::arange(n * 2, options).reshape({n, 2}).to(at::kFloat);
    const auto original_ids = batch.input_ids.clone(), original_embeds = batch.input_embeds.clone();
    batch.req_pool_indices = at::arange(n, options) + 1;
    for (std::int64_t r = 0; r < n; ++r) batch.req_pool_indices_cpu.push_back(r + 1);
    batch.seq_lens = at::full({n}, 5, options);
    batch.seq_lens_cpu.assign(n, 5);
    batch.seq_lens_sum = n * 5;
    batch.out_cache_loc = at::arange(n, options) + 20;
    batch.global_num_tokens_cpu = counts;
    batch.global_num_tokens_for_logprob_cpu = counts;
    batch.global_num_tokens_gpu = host_tensor(counts, at::kLong, batch.device);
    batch.mark_forward_metadata_ready();
    const auto output = runner.forward(batch);
    if (batch.batch_size != n || batch.positions.numel() != n ||
        batch.original_batch_size || batch.original_num_tokens ||
        !at::equal(output.logits_output.next_token_logits.flatten(), original_ids.to(at::kFloat)) ||
        !at::equal(output.logits_output.hidden_states, original_embeds))
      throw std::runtime_error("runner did not restore idle/unequal DP outputs");
  }
}

template<class CheckGroup>
void run(int rank, int world, int dp, const char* bootstrap, CheckGroup check_group) {
  const auto root = std::filesystem::path(std::getenv("QVAC_GRID_TEST_DP_PACKAGE"));
  auto package = std::make_shared<AotKernelPackage>(
      KernelManifest::from_file(root / "manifest.json"), root);
  PackageKernels kernels(package, rank);
  setenv("QVAC_GRID_TP_WORLD_SIZE", std::to_string(world).c_str(), 1);
  setenv("QVAC_GRID_TP_RANK", std::to_string(rank).c_str(), 1);
  setenv("QVAC_GRID_NCCL_UNIQUE_ID", bootstrap, 1);
  const ParallelTopology topology(world, dp);
  ModelRunnerConfig config;
  config.devices = {rank};
  config.dp_attention = DpAttentionConfig{topology, rank, 16};
  config.sampling_kernels = &kernels;
  config.sampling_backend = SamplingBackend::kPyTorch;
  // Subgroup initialization must precede the model factory and the memory
  // baseline, even when the model supplies no custom communicator. A derived
  // subgroup's NCCL communicator stays unconnected there; it connects at
  // first use.
  config.profile_memory_before_load = true;
  std::weak_ptr<NcclGroup> weak_tp, weak_attention;
  {
    ModelFactory factory;
    factory.make_model = [&](ModelRunner& runner) {
      if (!runner.attention_tp_group() ||
          runner.attention_tp_group()->rank() != topology.attn_tp_rank(rank) ||
          runner.attention_tp_group()->world_size() != topology.attn_tp_size() ||
          (runner.group() == runner.attention_tp_group()) != (dp == 1) ||
          runner.pre_model_load_available_bytes() <= 0)
        throw std::runtime_error("runner did not publish attention geometry before model construction");
      if (runner.attention_tp_group()->world_size() > 1 && runner.attention_tp_group() != runner.group() &&
          !runner.attention_tp_group()->nccl_connect_pending())
        throw std::runtime_error("attention TP NCCL connected before the memory baseline");
      return std::make_unique<Model>();
    };
    ModelRunner target(config, factory);
    target.initialize(); target.alloc_memory_pool(); target.init_attention_backends();
    weak_tp = target.group(); weak_attention = target.attention_tp_group();
    check_group(target.attention_tp_group(), topology, rank);
    forward(target, topology, rank);
    sample(target, topology, rank);
    {
      auto adopted = config;
      adopted.init_collectives = false;
      adopted.profile_memory_before_load = false;
      adopted.group = target.group();
      adopted.attention_tp_group = target.attention_tp_group();
      ModelFactory draft_factory;
      draft_factory.make_model = [](ModelRunner&) { return std::make_unique<Model>(); };
      ModelRunner draft(adopted, draft_factory);
      if (draft.attention_tp_group() != target.attention_tp_group())
        throw std::runtime_error("draft replaced target attention communicator");
      sample(draft, topology, rank);
    }
    // Destroying a draft leaves target groups usable. Explicit shutdown is
    // idempotent and covers both groups after graph owners are released.
    target.group()->barrier();
    sample(target, topology, rank);
    target.shutdown_collectives(); target.shutdown_collectives();
  }
  if (!weak_tp.expired() || !weak_attention.expired())
    throw std::runtime_error("runner attention/TP group lifetime leaked");
}
}  // namespace dp_runner_test
