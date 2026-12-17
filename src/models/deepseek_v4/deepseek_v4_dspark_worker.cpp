#include "qvac_grid/models/deepseek_v4/deepseek_v4_dspark_worker.h"
#include "qvac_grid/models/deepseek_v4/deepseek_dspark_kernels.h"
#include "qvac_grid/models/deepseek_v4/deepseek_v4_attn_backend.h"
#include "qvac_grid/models/deepseek_v4/deepseek_v4_executable_model.h"
#include "qvac_grid/distributed/nccl_group.h"

namespace qvac_grid {
class DeepseekV4DSparkBackend final : public DSparkModelHooks {
 public:
  explicit DeepseekV4DSparkBackend(DeepseekV4TpModelWorker& target)
      : target_(target), ops_(*target.ops_) {
    const auto& model = target.config_;
    config_.device = at::Device(at::kCUDA, target.device_);
    config_.gamma = model.dspark_block_size;
    config_.noise_token = model.dspark_noise_token_id;
    config_.vocab_size = model.vocab_size;
    config_.rank = target.group_->rank();
    config_.world_size = target.group_->world_size();
    // configure_tp_shard under attention DP: the Markov vocabulary shard and
    // its gather follow the LM head, on attention TP with --enable-dp-lm-head.
    if (const auto& attention = target.weights_->attention_parallel();
        attention.dp_attention() && attention.enable_dp_lm_head) {
      lm_head_group_ = target.runner_->attention_tp_group();
      config_.rank = attention.attn_tp_rank;
      config_.world_size = attention.attn_tp_size;
    }
    // The compressed-KV (MoE) draft joins the DP MoE gather on idle shards
    // too.
    config_.draft_moe_collectives = target.dp_attention_;
    config_.random_seed = target.random_seed_;
    config_.sample_from_anchor = model.dspark_sample_from_anchor;
    config_.state_slots = target.cache().request_pool().req_to_token().size(0);
    config_.cuda_graph = target.cuda_graph_;
    config_.graph_batch_sizes = target.graph_batch_sizes_;
  }
  ~DeepseekV4DSparkBackend() override { target_.draft_worker_ = nullptr; }
  const DSparkWorkerConfig& config() const override { return config_; }
  DSparkKernelOps& ops() override { return ops_; }
  const PackageKernels& kernels() const override { return *target_.sampling_kernels_; }
  ModelRunner& target_runner() override { return *target_.runner_; }
  ModelRunner& draft_runner() override { return target_.draft_worker_->runner(); }
  std::shared_ptr<NcclGroup> group() const override { return target_.group_; }
  void validate_prefix(const SpeculativeRoundRow& row) const override {
    if (target_.cache().sequence_length(target_.row(row.state_slot)) != row.seq_len)
      throw std::invalid_argument("DeepSeek DSpark prefix differs from committed KV");
  }
  bool reserve_prefix(std::int64_t slot, std::int64_t committed, std::int64_t upper) const override {
    const auto& row = target_.row(slot);
    if (target_.cache().sequence_length(row) != committed)
      throw std::logic_error("DeepSeek speculative host prefix is out of order");
    return upper <= target_.cache().reserved_length(row);
  }
  // Both phases stage the target verify window (gamma + 1 rows) from the
  // live device slots and prefixes; the draft runs its first query rows.
  void prepare_draft(ForwardBatch& b) override { stage(b); }
  void prepare_verify(ForwardBatch& b) override { stage(b); }
  at::Tensor draft_step_bias(const at::Tensor& previous) override {
    return target_.draft_->step_bias(previous);
  }
  at::Tensor gather_logits(const at::Tensor& x) override {
    return lm_head_group_ ? lm_head_group_->all_gather(x) : target_.all_gather(x);
  }
  // Rank-major candidates in one NCCL all-gather, without the column
  // interleave gather_logits applies.
  at::Tensor gather_stacked(const at::Tensor& x) override {
    NcclGroup& group = lm_head_group_ ? *lm_head_group_ : *target_.group_;
    const at::Tensor input = x.contiguous();
    at::Tensor output = at::empty({group.world_size() * input.size(0), input.size(1)}, input.options());
    group.all_gather_into_tensor(output, input);
    return output;
  }
  // Rejected positions keep their compressor state: a later verify
  // overwrites the ring positions before they are read.
  void commit_target(ForwardBatch&, const at::Tensor&) override {}
  void inject_draft(const ModelRunnerOutput& out, const ForwardBatch& b,
                    const at::Tensor& commits) override {
    // EXTEND/MIXED forwards inject inside the target worker.
    if (b.forward_mode != ForwardMode::TARGET_VERIFY || !commits.defined()) return;
    auto input = std::dynamic_pointer_cast<DeepseekV4DSparkInput>(b.spec_info);
    if (!input || !input->metadata)
      throw std::invalid_argument("DeepSeek DSpark injection requires staged verify metadata");
    target_.draft_->inject_target_hidden_graph(out.logits_output.hidden_states,
        input->metadata->core, commits, target_.cache(), input->requests);
  }
  void commit_request(std::int64_t slot, std::int64_t length) override {
    target_.cache().commit(target_.row(slot), length);
  }

 private:
  void stage(ForwardBatch& b) {
    auto& cache = target_.cache();
    const auto width = b.input_ids.numel() / b.batch_size;
    auto input = std::make_shared<DeepseekV4DSparkInput>();
    input->width = width;
    input->metadata = std::make_shared<DSV4BackendMetadata>();
    input->metadata->core = make_dsv4_attn_metadata_slots(target_.config_, cache,
        b.req_pool_indices, b.positions.view({b.batch_size, width}).select(1, 0),
        config_.gamma + 1);
    refresh_dsv4_attn_metadata(*target_.ops_, target_.config_, cache, input->metadata->core);
    input->requests.reserve(b.req_pool_indices_cpu.size());
    for (const auto slot : b.req_pool_indices_cpu) {
      const auto found = target_.rows_.find(slot);
      if (found != target_.rows_.end()) {
        input->requests.push_back(found->second);
        continue;
      }
      // Padding and capture rows read and write the permanent sink.
      auto sink = cache.allocate_padding_request();
      if (!sink) throw std::runtime_error("DeepSeek DSpark padding sink is unavailable");
      input->requests.push_back(*sink);
    }
    b.spec_info = std::move(input);
  }
  DeepseekV4TpModelWorker& target_;
  DeepseekDSparkKernels ops_;
  DSparkWorkerConfig config_;
  std::shared_ptr<NcclGroup> lm_head_group_;
};

std::unique_ptr<TpModelWorker> make_deepseek_v4_dspark_worker(
    std::unique_ptr<DeepseekV4TpModelWorker> target) {
  if (!target || !target->initial_draft_worker_)
    throw std::invalid_argument("DeepSeek DSpark requires a loaded draft worker");
  auto hooks = std::make_unique<DeepseekV4DSparkBackend>(*target);
  auto draft = std::move(target->initial_draft_worker_);
  return std::make_unique<DSparkWorker>(std::move(target), std::move(draft), std::move(hooks));
}
}  // namespace qvac_grid
