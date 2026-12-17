#include "qvac_grid/speculative/dspark_worker.h"
#include "qvac_grid/speculative/row_argmax.h"
#include "qvac_grid/model_executor/speculative_decoding.h"
#include "qvac_grid/sampling/sampling_batch_info.h"
#include "qvac_grid/model_executor/constrained_decoding.h"
#include "qvac_grid/kernels/batch_invariant_ops.h"
#include "qvac_grid/utils/host_tensor.h"
#include "qvac_grid/distributed/nccl_group.h"
#include "qvac_grid/layers/dp_attention.h"
#include <algorithm>
#include <limits>
#include <numeric>
#include <ranges>
#include <cstring>
#include <iostream>
#include "qvac_grid/entrypoints/http_json.h"
#include <c10/cuda/CUDAGuard.h>
namespace qvac_grid {
DSparkRoundInputs make_dspark_round_inputs(
    const std::vector<std::int64_t>& slots,const std::vector<std::int64_t>& prefixes,
    const std::vector<std::int64_t>& anchors,const std::vector<float>& temperatures,
    const std::vector<std::int64_t>& greedy,std::int64_t capacity,
    std::int64_t draft_width,std::int64_t verify_width,const at::Device& device) {
  const auto live=slots.size();
  constexpr auto bytes_per_row=5*sizeof(std::int64_t)+sizeof(float)+3*sizeof(std::int32_t)+sizeof(std::uint8_t);
  if(live==0 || prefixes.size()!=live || anchors.size()!=live || temperatures.size()!=live || greedy.size()!=live ||
     capacity<static_cast<std::int64_t>(live) || draft_width<=0 || verify_width<=0 ||
     draft_width>std::numeric_limits<std::int32_t>::max() || verify_width>std::numeric_limits<std::int32_t>::max() ||
     static_cast<std::uint64_t>(capacity)>std::numeric_limits<std::size_t>::max()/bytes_per_row)
    throw std::invalid_argument("invalid DSpark round input snapshot");
  std::vector<std::uint8_t> bytes(static_cast<std::size_t>(capacity)*bytes_per_row,0);
  std::size_t offset=0;
  auto append=[&]<typename T>(const std::vector<T>& values) {
    std::memcpy(bytes.data()+offset,values.data(),values.size()*sizeof(T));
    offset+=static_cast<std::size_t>(capacity)*sizeof(T);
  };
  std::vector<std::int64_t> draft_lengths(capacity,draft_width),verify_lengths(capacity,verify_width);
  for(std::size_t i=0;i<live;++i) {
    if(prefixes[i]<0 || prefixes[i]>std::numeric_limits<std::int32_t>::max() ||
       prefixes[i]>std::numeric_limits<std::int64_t>::max()-std::max(draft_width,verify_width))
      throw std::invalid_argument("invalid DSpark round prefix");
    draft_lengths[i]+=prefixes[i];verify_lengths[i]+=prefixes[i];
  }
  append(slots);append(prefixes);append(anchors);append(draft_lengths);append(verify_lengths);append(temperatures);
  append(std::vector<std::int32_t>(prefixes.begin(),prefixes.end()));
  append(std::vector<std::int32_t>(capacity,static_cast<std::int32_t>(draft_width)));
  append(std::vector<std::int32_t>(capacity,static_cast<std::int32_t>(verify_width)));
  std::vector<std::uint8_t> flags;flags.reserve(live);
  for(auto value:greedy)flags.push_back(value!=0);
  append(flags);
  auto packet=host_tensor(bytes,at::kByte,device);
  offset=0;
  auto view=[&](at::ScalarType type,std::size_t size) {
    const auto count=static_cast<std::int64_t>(static_cast<std::size_t>(capacity)*size);
    auto field=packet.narrow(0,static_cast<std::int64_t>(offset),count).view(type);
    offset+=count;return field;
  };
  return {view(at::kLong,sizeof(std::int64_t)),view(at::kLong,sizeof(std::int64_t)),
      view(at::kLong,sizeof(std::int64_t)),view(at::kLong,sizeof(std::int64_t)),view(at::kLong,sizeof(std::int64_t)),
      view(at::kFloat,sizeof(float)),view(at::kInt,sizeof(std::int32_t)),view(at::kInt,sizeof(std::int32_t)),
      view(at::kInt,sizeof(std::int32_t)),view(at::kBool,sizeof(std::uint8_t))};
}
namespace {
struct RoundSampling {
  const std::vector<std::pair<std::int64_t,float>>* logit_bias{};
  TokenConstraint* grammar{};
};
at::Tensor top_p_normalize_probs(
    const at::Tensor& probs, const at::Tensor& top_ps) {
  // Top-k is applied first when present, then the surviving probabilities are
  // sorted and renormalized.
  auto sorted = probs.sort(-1, true);
  at::Tensor values = std::get<0>(sorted).contiguous();
  const at::Tensor indices = std::get<1>(sorted);
  values.masked_fill_(
      values.cumsum(-1).sub(values).gt(top_ps.view({-1, 1})), 0.0);
  values.div_(values.sum(-1, true));
  return at::zeros_like(probs).scatter_(-1, indices, values);
}

at::Tensor build_dflash_verify_target_probs(
    DSparkKernelOps& ops, const at::Tensor& target_logits,
    const at::Tensor& temperatures, const at::Tensor& top_ks,
    const at::Tensor& top_ps, std::int64_t rows_per_request,
    std::int64_t max_top_k, bool need_top_k, bool need_top_p) {
  const std::int64_t vocab = target_logits.size(-1);
  const std::int64_t batch = temperatures.numel();
  if (target_logits.dim() != 2 ||
      target_logits.size(0) != batch * rows_per_request ||
      top_ks.numel() != batch || top_ps.numel() != batch) {
    throw std::invalid_argument("invalid DFLASH target probability metadata");
  }
  at::Tensor probs;
  if (need_top_k && max_top_k > 0 && max_top_k < vocab) {
    // Sparse top-k-first branch.
    at::Tensor row_temps = temperatures.repeat_interleave(rows_per_request);
    at::Tensor scaled = target_logits.to(at::kFloat) /
        row_temps.view({-1, 1});
    auto top = scaled.topk(max_top_k, -1, true, true);
    at::Tensor values = std::get<0>(top);
    at::Tensor indices = std::get<1>(top);
    at::Tensor ranks = at::arange(
        max_top_k, top_ks.options().dtype(at::kLong));
    at::Tensor row_top_ks = top_ks.repeat_interleave(rows_per_request)
        .clamp(1, vocab).to(at::kLong);
    values.masked_fill_(ranks.view({1, -1}).ge(
        row_top_ks.view({-1, 1})),
        -std::numeric_limits<float>::infinity());
    at::Tensor top_probs = at::softmax(values, -1);
    if (need_top_p) {
      top_probs = top_p_normalize_probs(
          top_probs, top_ps.repeat_interleave(rows_per_request));
    }
    probs = at::zeros_like(scaled).scatter_(-1, indices, top_probs);
  } else {
    probs = ops.dspark_softmax_temp(
        target_logits.contiguous(), temperatures, rows_per_request);
    if (need_top_k) {
      at::Tensor row_top_ks = top_ks.repeat_interleave(rows_per_request)
          .clamp(1, vocab).to(at::kLong);
      auto top = probs.topk(max_top_k, -1, true, true);
      at::Tensor values = std::get<0>(top);
      at::Tensor indices = std::get<1>(top);
      at::Tensor ranks = at::arange(
          max_top_k, top_ks.options().dtype(at::kLong));
      values.masked_fill_(ranks.view({1, -1}).ge(
          row_top_ks.view({-1, 1})), 0.0);
      values.div_(values.sum(-1, true));
      probs = at::zeros_like(probs).scatter_(-1, indices, values);
    }
    if (need_top_p) {
      probs = top_p_normalize_probs(
          probs, top_ps.repeat_interleave(rows_per_request));
    }
  }
  return probs.view({batch, rows_per_request, vocab}).contiguous();
}


// DFLASH verify adjustments without penalties (DFLASH decode accumulates no
// output ids): each row's logit_bias on its verify window.
at::Tensor adjust_dspark_verify_logits(
    const at::Tensor& logits, std::int64_t verify_window,
    const std::vector<RoundSampling>& rows) {
  if (std::none_of(rows.begin(), rows.end(), [](const auto& row) {
        return row.logit_bias != nullptr && !row.logit_bias->empty();
      }))
    return logits;
  if (logits.dim() != 2 ||
      logits.size(0) != static_cast<std::int64_t>(rows.size()) * verify_window)
    throw std::invalid_argument("invalid DSpark verify logits adjustment rows");
  at::Tensor adjusted = logits.clone();
  const std::int64_t vocab = adjusted.size(1);
  for (std::size_t row_index = 0; row_index < rows.size(); ++row_index) {
    const auto* bias = rows[row_index].logit_bias;
    if (bias == nullptr || bias->empty()) continue;
    at::Tensor row = adjusted.narrow(0, static_cast<std::int64_t>(row_index) * verify_window,
                                     verify_window);
    const auto index_options = row.options().dtype(at::kLong);
    const auto float_options = row.options().dtype(at::kFloat);
    std::vector<std::int64_t> ids;
    std::vector<float> values;
    ids.reserve(bias->size());
    values.reserve(ids.capacity());
    for (const auto& [token, value] : *bias) {
      if (token < 0 || token >= vocab)
        throw std::invalid_argument("DSpark logit bias exceeds vocabulary");
      ids.push_back(token);
      values.push_back(value);
    }
    row.index_add_(1, at::tensor(ids, index_options),
                   at::tensor(values, float_options)
                       .to(row.scalar_type())
                       .view({1, static_cast<std::int64_t>(values.size())})
                       .expand({verify_window, static_cast<std::int64_t>(values.size())}));
  }
  return adjusted;
}

// Linear-chain grammar tree traversal: column 0 is already committed, each
// later draft token is visited only when allowed by its parent's mask, and the
// matcher is rolled back before accept commits the selected output tokens. The
// mask application itself is an AOT kernel.
void apply_dspark_grammar_tree_mask(
    DSparkKernelOps& ops, at::Tensor& target_logits, const at::Tensor& candidate_ids,
    std::int64_t verify_window,
    const std::vector<RoundSampling>& rows) {
  if (std::none_of(rows.begin(), rows.end(),
                   [](const auto& row) { return row.grammar != nullptr && !row.grammar->terminated(); }))
    return;
  const auto host_ids=candidate_ids.cpu();
  const std::int64_t vocab = target_logits.size(1);
  if (!host_ids.device().is_cpu() || host_ids.scalar_type() != at::kLong ||
      !host_ids.is_contiguous() ||
      host_ids.numel() != static_cast<std::int64_t>(rows.size()) * verify_window)
    throw std::invalid_argument("invalid grammar tree copy");
  const auto* candidates = host_ids.const_data_ptr<std::int64_t>();
  at::Tensor host_mask = at::full(
      {static_cast<std::int64_t>(rows.size()) * verify_window, (vocab + 31) / 32}, -1,
      at::TensorOptions().device(at::kCPU).dtype(at::kInt).pinned_memory(true));
  for (std::size_t row = 0; row < rows.size(); ++row) {
    TokenConstraint* grammar = rows[row].grammar;
    if (!grammar || grammar->terminated()) continue;
    const std::int64_t offset = static_cast<std::int64_t>(row) * verify_window;
    std::uint32_t walked = 0;
    try {
      at::Tensor root_mask = host_mask.select(0, offset);
      grammar->fill_bitmask_cpu(root_mask);
      for (std::int64_t step = 1; step < verify_window; ++step) {
        const std::int64_t candidate = candidates[offset + step];
        const at::Tensor parent = host_mask.select(0, offset + step - 1);
        const auto* words = parent.const_data_ptr<std::int32_t>();
        const bool valid = candidate >= 0 && candidate < vocab &&
                           (static_cast<std::uint32_t>(words[candidate / 32]) &
                            (1U << (candidate % 32))) != 0;
        if (!valid) break;
        if (!grammar->accept_speculative(static_cast<std::uint32_t>(candidate)))
          throw std::runtime_error("DSpark grammar bitmask accepted an invalid draft token");
        ++walked;
        // A speculative EOS terminates XGrammar's matcher. The linear-chain
        // mask leaves later (uncommitted) rows unrestricted; asking the
        // terminated matcher for another mask aborts the worker.
        if (grammar->terminated()) break;
        at::Tensor row_mask = host_mask.select(0, offset + step);
        grammar->fill_bitmask_cpu(row_mask);
      }
    } catch (...) {
      grammar->rollback_speculative(walked);
      throw;
    }
    grammar->rollback_speculative(walked);
  }
  const at::Tensor device_mask = host_mask.to(target_logits.device(), true);
  ops.apply_grammar_bitmask(target_logits, device_mask);
}

ForwardBatch prepared_batch(const at::Tensor& ids,const std::vector<std::int64_t>& slots,
    const std::vector<std::int64_t>& prefixes,std::int64_t width,
    const at::Device& device,const DSparkRoundInputs* inputs=nullptr,bool draft=false,
    const at::Tensor& block_positions={}) {
  ForwardBatch b;b.forward_mode=ForwardMode::TARGET_VERIFY;b.device=device;b.batch_size=slots.size();
  b.input_ids=ids.flatten().contiguous();b.req_pool_indices_cpu=slots;
  auto take=[&](const at::Tensor& x){return x.narrow(0,0,b.batch_size);};
  b.req_pool_indices=inputs?take(inputs->requests):host_tensor(slots,at::kLong,device);
  auto prefix=inputs?take(inputs->prefixes):host_tensor(prefixes,at::kLong,device);
  const auto offsets=block_positions.defined()?block_positions.narrow(0,0,width):at::arange(width,prefix.options());
  b.positions=(prefix.unsqueeze(1)+offsets.unsqueeze(0)).flatten();
  b.extend_seq_lens_cpu=std::vector<std::int32_t>(slots.size(),static_cast<std::int32_t>(width));
  b.extend_prefix_lens_cpu=std::vector<std::int32_t>(prefixes.begin(),prefixes.end());
  b.extend_seq_lens=inputs?take(draft?inputs->draft_extend_lens:inputs->verify_extend_lens):host_tensor(*b.extend_seq_lens_cpu,at::kInt,device);
  b.extend_prefix_lens=inputs?take(inputs->prefix_lens):host_tensor(*b.extend_prefix_lens_cpu,at::kInt,device);
  for(auto prefix_length:prefixes)b.seq_lens_cpu.push_back(prefix_length+width);
  b.seq_lens=inputs?take(draft?inputs->draft_seq_lens:inputs->verify_seq_lens):host_tensor(b.seq_lens_cpu,at::kLong,device);
  b.seq_lens_sum=std::accumulate(b.seq_lens_cpu.begin(),b.seq_lens_cpu.end(),std::int64_t{});
  b.capture_hidden_mode=CaptureHiddenMode::FULL;
  return b;
}
ForwardBatch prepared_future_batch(const at::Tensor& ids,const std::vector<std::int64_t>& slots,
    const DSparkRoundInputs& inputs,std::int64_t width,bool draft,bool captured,const at::Tensor& offsets) {
  const auto rows=static_cast<std::int64_t>(slots.size());
  if(!captured) {
    // Eager metadata still takes an actual CPU mirror. Captured static
    // metadata reads only staged device tensors, like needs_cpu_seq_lens=False.
    auto host=inputs.prefixes.narrow(0,0,rows).cpu().contiguous();
    const auto* p=host.const_data_ptr<std::int64_t>();
    return prepared_batch(ids,slots,std::vector<std::int64_t>(p,p+rows),width,ids.device(),&inputs,draft,offsets);
  }
  ForwardBatch b;b.forward_mode=ForwardMode::TARGET_VERIFY;b.device=ids.device();b.batch_size=rows;
  auto take=[&](const at::Tensor& x){return x.narrow(0,0,rows);};
  b.input_ids=ids.flatten().contiguous();b.req_pool_indices_cpu=slots;b.req_pool_indices=take(inputs.requests);
  b.positions=(take(inputs.prefixes).unsqueeze(1)+offsets.narrow(0,0,width).unsqueeze(0)).flatten();
  b.seq_lens=take(draft?inputs.draft_seq_lens:inputs.verify_seq_lens);
  b.extend_seq_lens=take(draft?inputs.draft_extend_lens:inputs.verify_extend_lens);
  b.extend_prefix_lens=take(inputs.prefix_lens);
  b.extend_seq_lens_cpu=std::vector<std::int32_t>(slots.size(),static_cast<std::int32_t>(width));
  // No invented host prefix/sequence lengths: the graph owns fixed metadata
  // capacity and recomputes its live lengths from positions on the device.
  b.capture_hidden_mode=CaptureHiddenMode::FULL;return b;
}
class DSparkGraphInput final : public SpeculativeGraphInput {
 public:
  using Tail=std::function<std::pair<at::Tensor,at::Tensor>(const ModelRunnerOutput&,const ForwardBatch&,const at::Tensor&)>;
  using VerifyTail=std::function<DSparkVerifyResult(const ModelRunnerOutput&,ForwardBatch&,const at::Tensor&)>;
  DSparkGraphInput(DSparkModelHooks& hooks,bool draft,ForwardBatch batch,Tail tail,VerifyTail verify_tail)
      :hooks_(hooks),draft_(draft),batch_(std::move(batch)),tail_(std::move(tail)),verify_tail_(std::move(verify_tail)) {
    if(draft_)step_temperatures_=at::zeros({batch_.batch_size},batch_.input_ids.options().dtype(at::kFloat));
    else commit_gate_=at::zeros({batch_.batch_size},batch_.input_ids.options().dtype(at::kInt));
  }
  void prepare_capture() override {}
  at::Tensor forward() override {
    // Graph metadata initialization upgrades raw inputs inside the recorded
    // forward; replay must recompute from the staged live rows.
    if(draft_)hooks_.prepare_draft(batch_);else hooks_.prepare_verify(batch_);
    batch_.mark_forward_metadata_ready();
    output_=(draft_?hooks_.draft_runner():hooks_.target_runner()).forward_prepared(batch_);
    if(tail_)proposal_=tail_(output_,batch_,step_temperatures_);
    if(verify_tail_)accepted_=verify_tail_(output_,batch_,commit_gate_);
    return output_.logits_output.next_token_logits;
  }
  void after_warmup() override {hooks_.after_graph_warmup(batch_);}
  void stage(const ForwardBatch& live) {
    if(live.batch_size!=batch_.batch_size || live.input_ids.sizes()!=batch_.input_ids.sizes())
      throw std::invalid_argument("DSpark graph input capacity changed");
    batch_.input_ids.copy_(live.input_ids);batch_.positions.copy_(live.positions);
    batch_.req_pool_indices.copy_(live.req_pool_indices);batch_.seq_lens.copy_(live.seq_lens);
    batch_.extend_seq_lens.copy_(live.extend_seq_lens);batch_.extend_prefix_lens.copy_(live.extend_prefix_lens);
  }
  void stage_sampling(const at::Tensor& temperatures) {
    if(!draft_ || !temperatures.defined() || temperatures.dim()!=1 || temperatures.numel()>batch_.batch_size)
      throw std::invalid_argument("DSpark folded proposal needs live sampling temperatures");
    step_temperatures_.zero_();step_temperatures_.narrow(0,0,temperatures.numel()).copy_(temperatures);
  }
  void stage_greedy_commit(std::int64_t rows) {
    if(draft_ || rows<0 || rows>batch_.batch_size)throw std::invalid_argument("DSpark graph commit row count changed");
    commit_gate_.zero_();if(rows)commit_gate_.narrow(0,0,rows).fill_(1);
  }
  DSparkVerifyResult accepted(std::int64_t rows) const {
    auto take=[&](const at::Tensor& x){return x.defined()?x.narrow(0,0,rows):x;};
    const auto width=batch_.input_ids.numel()/batch_.batch_size;
    return {accepted_.target_predict.narrow(0,0,rows*width),take(accepted_.correct_len),take(accepted_.bonus),
        take(accepted_.cap_trim_lens),take(accepted_.commit_lens),take(accepted_.new_seq_lens),take(accepted_.out_tokens)};
  }
  const std::pair<at::Tensor,at::Tensor>& proposal() const {return proposal_;}
  ModelRunnerOutput output() const {auto out=output_;out.can_run_graph=true;return out;}
  ForwardBatch& batch() {return batch_;}
 private:
  DSparkModelHooks& hooks_;
  bool draft_;
  ForwardBatch batch_;
  ModelRunnerOutput output_;
  Tail tail_;
  at::Tensor step_temperatures_;
  std::pair<at::Tensor,at::Tensor> proposal_;
  VerifyTail verify_tail_;
  at::Tensor commit_gate_;
  DSparkVerifyResult accepted_;
};

}
DSparkWorker::DSparkWorker(std::unique_ptr<TpModelWorker> target,std::unique_ptr<DraftTpModelWorker> draft,
    std::unique_ptr<DSparkModelHooks> hooks,std::optional<DSparkAdaptiveConfig> adaptive)
    :target_(std::move(target)),draft_(std::move(draft)),hooks_(std::move(hooks)) {
  if(!target_ || !draft_ || !hooks_)throw std::invalid_argument("DSpark requires target/draft workers and typed model hooks");
  const auto& c=hooks_->config();
  if(c.gamma<=0 || c.vocab_size<=0 || c.world_size<=0 || c.rank<0 || c.rank>=c.world_size ||
     c.noise_token<0 || c.noise_token>=c.vocab_size || !c.device.is_cuda() || c.state_slots<2)
    throw std::invalid_argument("invalid DSpark worker configuration");
  constexpr std::uint64_t domain=0x2D2A9C317E44B1F3ULL;
  noise_key_=static_cast<std::int64_t>((c.random_seed^domain)&0x7FFFFFFFFFFFFFFFULL);
  noise_offset_=at::zeros({1},at::TensorOptions().device(c.device).dtype(at::kLong));
  block_positions_=at::arange(c.gamma+1,noise_offset_.options());
  active_steps_=adaptive?adaptive->initial_steps:c.gamma;
  active_graph_batches_=c.graph_batch_sizes;
  CostAdaptiveParams* cost=nullptr;
  if(adaptive) {
    if(!c.cuda_graph || c.graph_batch_sizes.empty() ||
       c.graph_batch_sizes.back()<static_cast<std::int64_t>(target_->info().max_running_requests) ||
       active_steps_<=0 || active_steps_>c.gamma)
      throw std::invalid_argument("DSpark cost policy needs captured graphs and a positive initial draft width within the sized capacity");
    const auto parsed=load_adaptive_config(adaptive->config);
    CostPolicyOptions options;
    const auto& top=parsed.config.object();
    if(const auto it=top.find("ema_alpha");it!=top.end())options.ema_alpha=it->second.number();
    if(const auto it=top.find("probe_interval");it!=top.end())options.probe_interval=it->second.integer();
    auto policy=std::make_unique<CostAdaptiveParams>(active_steps_,parsed,SpeculativeCostTable{},options);
    cost=policy.get();policy->set_cuda_graph_bs(c.graph_batch_sizes);
    for(const auto k:policy->candidate_steps())if(k<=0 || k>c.gamma)
      throw std::invalid_argument("DSpark adaptive candidate must be positive and within the sized draft capacity");
    active_graph_batches_=policy->cuda_graph_bs_for_step(active_steps_).value();
    adaptive_=std::make_unique<AdaptiveController>(static_cast<AdaptiveSpecWorker&>(*this),std::move(policy));
    adaptive_->register_state(active_steps_);
  }
  if(c.cuda_graph)capture_graphs();
  if(adaptive_) {
    adaptive_->init_states(c.graph_batch_sizes);
    auto table=adaptive->costs?*adaptive->costs:measure_costs(adaptive_->candidate_steps());
    if(table.round_ms.empty())throw std::invalid_argument("DSpark cost policy has no captured round costs");
    cost->set_costs(std::move(table));
    noise_offset_.fill_(2*static_cast<std::int64_t>(c.graph_batch_sizes.size()));
  }
  info_=target_->info();
  info_.speculative.kind=Info::Speculative::Kind::kStep;
  info_.speculative.prefill_features=Info::Speculative::PrefillFeatures::ModelInjected;
  future_=std::make_unique<SpeculativeFutureMap>(c.device,c.state_slots,
      static_cast<std::int64_t>(info_.max_running_requests),c.gamma+1);
  sessions_.resize(c.state_slots);
}
void DSparkWorker::apply_runtime_state(std::int64_t steps) {
  active_steps_=steps;
  active_graph_batches_=graph_batches_by_step_.at(steps);
  hooks_->draft_runner().speculative_graph_runner()->select_variant(steps);
  hooks_->target_runner().speculative_graph_runner()->select_variant(steps);
}
void DSparkWorker::build_adaptive_runtime_state(std::int64_t steps,std::int64_t,
    const std::optional<std::vector<std::int64_t>>& batches) {
  const auto previous=active_steps_;
  active_steps_=steps;active_graph_batches_=batches.value_or(std::vector<std::int64_t>{});
  capture_graphs();apply_runtime_state(previous);
}
SpeculativeCostTable DSparkWorker::measure_costs(const std::vector<std::int64_t>& candidates) {
  const auto previous=active_steps_;
  const auto& c=hooks_->config();
  const auto stream=c10::cuda::getCurrentCUDAStream(c.device.index());
  std::vector<double> flat;
  using Phase=SpeculativeCudaGraphRunner::Phase;
  for(const auto k:candidates) {
    apply_runtime_state(k);
    for(const auto bs:c.graph_batch_sizes) {
      auto& draft=*hooks_->draft_runner().speculative_graph_runner();
      auto& verify=*hooks_->target_runner().speculative_graph_runner();
      if(!draft.contains(Phase::Draft,bs) || !verify.contains(Phase::Verify,bs)) {flat.push_back(-1);continue;}
      const auto round=[&]{draft.replay(Phase::Draft,bs);verify.replay(Phase::Verify,bs);};
      for(int i=0;i<3;++i)round();
      at::cuda::CUDAEvent start(cudaEventDefault),stop(cudaEventDefault);
      start.record(stream);for(int i=0;i<20;++i)round();stop.record(stream);stop.synchronize();
      flat.push_back(start.elapsed_time(stop)/20.0);
    }
  }
  // All ranks replay the same collectives, then take rank zero's timings.
  auto values=at::tensor(flat,at::kDouble).to(at::kFloat).to(c.device);synchronize(values);
  const auto host=values.to(at::kDouble).cpu();const auto* data=host.const_data_ptr<double>();
  SpeculativeCostTable table;std::size_t i=0;
  for(const auto k:candidates)for(const auto bs:c.graph_batch_sizes)
    if(const auto ms=data[i++];ms>0)table.round_ms[k][bs]=ms;
  apply_runtime_state(previous);
  // Calibration's Markov draws must not change the served RNG stream.
  noise_offset_.fill_(2*static_cast<std::int64_t>(c.graph_batch_sizes.size()));
  if(c.rank==0)std::cerr<<"DSpark speculative cost table: "<<http_json::serialize_json(table.to_json())<<'\n';
  return table;
}
void DSparkWorker::complete_adaptive_round(std::span<const std::int64_t> accepted,std::int64_t steps) {
  if(adaptive_)adaptive_->on_verify_complete(accepted,static_cast<std::int64_t>(accepted.size()),steps);
}
DSparkWorker::~DSparkWorker(){release_graphs();future_.reset();hooks_.reset();draft_.reset();}
void DSparkWorker::release_graphs(){hooks_->draft_runner().release_cuda_graphs();hooks_->target_runner().release_cuda_graphs();}
void DSparkWorker::synchronize(at::Tensor& x,SpecTpSyncSite site) const {
  if(SpecTpSync(hooks_->group()).enabled(site))synchronize(x);
}
void DSparkWorker::synchronize(at::Tensor& x) const {
  // SpecTpSync over get_dp_tp_group(): each shard owns its own rows.
  if(hooks_->target_runner().dp_attention_config()) {
    if(const auto& group=hooks_->target_runner().attention_tp_group();group && group->process_rank_mode())
      group->broadcast(x,0);
    return;
  }
  hooks_->group()->broadcast(x,0);
}
bool DSparkWorker::supports_dp_speculation() const noexcept {
  return supports_dp_attention() && hooks_->target_runner().dp_attention_config().has_value();
}
void DSparkWorker::set_speculative_dp_step(SpeculativeDpStep step) {
  if(!supports_dp_speculation() || dp_step_ || step.num_tokens.empty() ||
     step.num_tokens.size()!=step.num_tokens_for_logprob.size())
    throw std::logic_error("DP speculative step requires attention DP and one count per shard");
  dp_step_=std::move(step);
}
void DSparkWorker::set_device_timer(std::shared_ptr<DeviceTimer> t){draft_->set_device_timer(t);target_->set_device_timer(std::move(t));}
ModelRunnerOutput DSparkWorker::forward(ForwardBatch& b) {
  auto out=target_->forward(b);
  if(b.forward_mode!=ForwardMode::IDLE)hooks_->inject_draft(out,b);
  return out;
}
void DSparkWorker::invalidate_decode_cuda_graphs(){release_graphs();target_->invalidate_decode_cuda_graphs();}
void DSparkWorker::shutdown_collectives(){release_graphs();target_->shutdown_collectives();}
std::optional<SpeculativeStep> DSparkWorker::launch_speculative_step(
    std::span<const std::int64_t> slots,std::size_t drafts,std::span<const std::int64_t> tracks,std::int64_t interval) {
  return launch_speculative_step(slots,drafts,tracks,interval,nullptr,{});
}
std::optional<SpeculativeStep> DSparkWorker::launch_speculative_step(
    std::span<const std::int64_t> slots,std::size_t drafts,std::span<const std::int64_t> tracks,std::int64_t interval,
    const SamplingBatchInfo* sampling,const std::function<void()>& grammar_barrier) {
  const auto dp_step=std::exchange(dp_step_,std::nullopt);
  struct RoundScope {
    const SpeculativeDpStep*& slot;
    ~RoundScope(){slot=nullptr;}
  } round_scope{round_dp_};
  round_dp_=dp_step?&*dp_step:nullptr;
  if(dp_step && adaptive_)throw std::logic_error("adaptive speculation is off under attention DP");
  if(dp_step && slots.empty()) {
    // An IDLE batch: the draft (MoE drafts only) and the verify run their
    // collectives over zero local rows; nothing is committed.
    idle_round();
    return std::nullopt;
  }
  const auto& c=hooks_->config();const auto width=c.gamma+1;
  if(slots.empty() || slots.size()>info_.max_running_requests || drafts!=static_cast<std::size_t>(c.gamma) ||
     (!tracks.empty() && tracks.size()!=slots.size()) || (sampling && sampling->size()!=static_cast<std::int64_t>(slots.size())))
    throw std::invalid_argument("invalid DSpark step launch");
  std::vector<SpeculativeRoundRow> rows;rows.reserve(slots.size());
  for(std::size_t i=0;i<slots.size();++i) {
    const auto slot=slots[i];
    if(slot<=0 || slot>=c.state_slots)throw std::invalid_argument("invalid DSpark request slot");
    const auto& session=sessions_[slot];
    if(!session.active || session.in_flight>=2)throw std::logic_error("DSpark step is unseeded or already has two pending results");
    if(session.host_base>std::numeric_limits<std::int64_t>::max()-width*(session.in_flight+1) ||
       !hooks_->reserve_prefix(slot,session.host_base,session.host_base+width*(session.in_flight+1))) {
      // Peers already launched this step's collectives: no row may drop out.
      if(dp_step)throw std::logic_error("a DP-attention speculative step could not reserve its KV");
      return std::nullopt;
    }
    rows.push_back({slot,session.host_base,0,tracks.empty()?0:tracks[i],false});
  }
  auto indices=host_tensor(std::vector<std::int64_t>(slots.begin(),slots.end()),at::kLong,c.device);
  auto next=future_->resolve(indices);
  ResolvedSamplingParameters greedy;greedy.temperature=0;greedy.top_k=1;
  std::vector<SamplingRow> defaults(slots.size(),SamplingRow{&greedy,-1,nullptr});
  std::unique_ptr<SamplingBatchInfo> default_sampling;
  if(!sampling) {
    default_sampling=std::make_unique<SamplingBatchInfo>(defaults,c.vocab_size,c.device,nullptr,false);
    sampling=default_sampling.get();
  }
  auto round=compute_round(rows,*sampling,next.seq_lens,next.bonus_tokens,grammar_barrier);
  const auto round_steps=active_steps_;
  const auto ticket=future_->publish(indices,round.accepted.new_seq_lens,round.accepted.bonus,
      round.accepted.commit_lens,round.accepted.out_tokens,round.logprobs,round.top_values,round.top_indices);
  pending_steps_[ticket%pending_steps_.size()]=round_steps;
  SpeculativeStep step;step.state_slots.assign(slots.begin(),slots.end());step.buffer=ticket;
  step.track_slots.assign(tracks.begin(),tracks.end());step.track_interval=interval;
  pending_slots_[ticket%pending_slots_.size()]=step.state_slots;
  for(std::size_t i=0;i<slots.size();++i) {
    ++sessions_[slots[i]].in_flight;step.return_logprobs.push_back(sampling->params[i]->return_logprobs);
    step.top_logprobs.push_back(sampling->params[i]->top_logprobs);
  }
  return step;
}
std::vector<SpeculativeModelOutput> DSparkWorker::peek_speculative_step(
    const SpeculativeStep& step,std::span<const SpeculativeDecodeRequest> requests) {
  auto snapshot=future_->peek(step.buffer);
  if(requests.size()!=step.state_slots.size() || pending_slots_[step.buffer%pending_slots_.size()]!=step.state_slots)
    throw std::invalid_argument("invalid DSpark result collection");
  const auto width=hooks_->config().gamma+1;const auto* data=snapshot.values.const_data_ptr<std::int64_t>();
  std::vector<SpeculativeModelOutput> outputs;outputs.reserve(requests.size());
  for(std::size_t i=0;i<requests.size();++i) {
    const auto& request=requests[i];const auto slot=step.state_slots[i];const auto& session=sessions_.at(slot);
    if(request.state_slot!=slot || !session.active || session.in_flight<1 ||
       (request.remaining_generation_tokens && request.current_position!=session.host_base))
      throw std::logic_error("DSpark step collected out of order");
    const auto* row=data+i*(width+1);const auto committed=row[0];
    if(committed<=0 || committed>pending_steps_[step.buffer%pending_steps_.size()]+1)
      throw std::runtime_error("invalid DSpark GPU acceptance count");
    std::vector<std::uint32_t> tokens;tokens.reserve(committed);
    for(std::int64_t j=0;j<committed;++j)tokens.push_back(static_cast<std::uint32_t>(row[j+1]));
    const auto accepted=finalize_greedy_speculation(tokens,static_cast<std::size_t>(committed-1),
        request.remaining_generation_tokens,request.stop_token_ids,request.ignore_eos,
        request.generated_tokens_before,request.min_new_tokens);
    SpeculativeModelOutput output{accepted.emitted_tokens,accepted.accepted_draft_tokens,accepted.stopped,
        false,false,committed};
    if(snapshot.logprobs.defined() && step.return_logprobs[i]) {
      output.logprobs=snapshot.logprobs[i];
      const auto k=std::min(step.top_logprobs[i],snapshot.top_values.size(2));
      if(k>0) {output.top_values=snapshot.top_values[i].narrow(1,0,k);output.top_indices=snapshot.top_indices[i].narrow(1,0,k);}
    }
    outputs.push_back(std::move(output));
  }
  return outputs;
}
std::vector<SpeculativeModelOutput> DSparkWorker::collect_speculative_step(
    const SpeculativeStep& step,std::span<const SpeculativeDecodeRequest> requests) {
  auto outputs=peek_speculative_step(step,requests);
  for(std::size_t i=0;i<outputs.size();++i) {
    auto& session=sessions_.at(step.state_slots[i]);session.host_base+=outputs[i].committed_tokens;--session.in_flight;
    hooks_->commit_request(step.state_slots[i],session.host_base);
  }
  if(adaptive_) {
    std::vector<std::int64_t> accepted;
    for(const auto& output:outputs)accepted.push_back(output.committed_tokens-1);
    complete_adaptive_round(accepted,pending_steps_[step.buffer%pending_steps_.size()]);
  }
  future_->release(step.buffer);pending_slots_[step.buffer%pending_slots_.size()].clear();return outputs;
}
std::vector<SpeculativeModelOutput> DSparkWorker::speculative_decode_greedy_batch(std::span<const SpeculativeDecodeRequest>,std::size_t,std::span<const std::int64_t>,std::int64_t){throw std::logic_error("DSpark runs shared whole rounds");}
void DSparkWorker::extend_speculative_sequence(std::int64_t slot,std::int64_t start,const at::Tensor& ids,
    const at::Tensor&,const at::Tensor&,const at::Tensor& tail,bool) {
  if(slot<=0 || slot>=hooks_->config().state_slots || ids.numel()<1 || start<0)
    throw std::invalid_argument("invalid DSpark prefill seed");
  auto& session=sessions_[slot];
  if(session.in_flight)throw std::logic_error("DSpark prefill cannot overwrite an in-flight request");
  const auto length=start+ids.numel();
  if(!hooks_->reserve_prefix(slot,length,length))throw std::logic_error("DSpark seed exceeds placed prefill");
  future_->seed(slot,length,tail);session={true,length,0};
}
void DSparkWorker::extend_speculative_batch(std::span<const SpeculativePrefillRequest> rows) {
  for(const auto& row:rows)extend_speculative_sequence(row.state_slot,row.start,row.token_ids,row.positions,
      row.hidden_states,row.tail_token,row.seed);
}
void DSparkWorker::end_speculative_sequence(std::int64_t slot) {
  if(slot<=0 || slot>=hooks_->config().state_slots)throw std::invalid_argument("invalid DSpark end slot");
  auto& session=sessions_[slot];if(session.in_flight)throw std::logic_error("DSpark request released with pending results");
  session={};
}
std::pair<at::Tensor,at::Tensor> DSparkWorker::propose(const at::Tensor& raw_logits,
    const at::Tensor& anchors,const at::Tensor& temperatures) {
  const auto& c=hooks_->config();const auto gamma=active_steps_;
  const auto batch=anchors.numel(),query=c.sample_from_anchor?gamma:gamma+1;
  if(raw_logits.dim()!=2 || raw_logits.size(0)!=batch*query || !raw_logits.is_contiguous())
    throw std::invalid_argument("DSpark draft logits do not match the query block");
  const auto local=raw_logits.size(1);
  auto base=raw_logits.view({batch,query,local}).narrow(1,c.sample_from_anchor?0:1,gamma);
  // The kept step logits stay on this rank's vocabulary shard: each step
  // exchanges only per-block (value, id) candidates, and the sampled verifier
  // gathers them whole (full_step_logits) only when a row samples. Gathering
  // every step's logits whole before the pick gives bitwise the same picked
  // tokens and kept values.
  auto corrected=at::empty({batch,gamma,local},raw_logits.options().dtype(at::kFloat));
  std::vector<at::Tensor> tokens;auto previous=anchors;
  for(std::int64_t step=0;step<gamma;++step) {
    DSparkMarkovStep args;args.base_logits=base.select(1,step);args.bias=hooks_->draft_step_bias(previous);
    args.temperatures=temperatures;args.key=noise_key_;args.offset=noise_offset_;args.step=step;
    args.logits_out=corrected.select(1,step);
    if(c.world_size>1){args.vocab_start=c.rank*(c.vocab_size/c.world_size);args.gather_stacked=[&](const at::Tensor& x){return hooks_->gather_stacked(x);};}
    auto token=hooks_->ops().markov_step(args);synchronize(token,SpecTpSyncSite::DSPARK_DRAFT);
    tokens.push_back(token);previous=std::move(token);
  }
  noise_offset_.add_(1);
  return {at::stack(tokens,1),corrected};
}
at::Tensor DSparkWorker::full_step_logits(const at::Tensor& local) {
  const auto& c=hooks_->config();
  if(local.dim()!=3)throw std::invalid_argument("DSpark kept step logits must be [batch, gamma, width]");
  if(c.world_size<=1)return local;
  // One whole-vocabulary gather per step, done here rather than inside each
  // step; only sampled rounds read the draft distribution.
  std::vector<at::Tensor> steps;steps.reserve(local.size(1));
  for(std::int64_t step=0;step<local.size(1);++step)
    steps.push_back(hooks_->gather_logits(local.select(1,step).contiguous()).narrow(1,0,c.vocab_size));
  return at::stack(steps,1);
}
void DSparkWorker::capture_graphs() {
  const auto& c=hooks_->config();
  if(c.graph_batch_sizes.empty() || !std::is_sorted(c.graph_batch_sizes.begin(),c.graph_batch_sizes.end()) ||
     std::adjacent_find(c.graph_batch_sizes.begin(),c.graph_batch_sizes.end())!=c.graph_batch_sizes.end() || c.graph_batch_sizes.front()<1)
    throw std::invalid_argument("DSpark graph buckets must be distinct positive sorted batch sizes");
  c10::cuda::CUDAGuard guard(c.device);
  if(!hooks_->draft_runner().speculative_graph_runner()) {
    const auto pool=at::cuda::graph_pool_handle();
    hooks_->draft_runner().set_speculative_graph_runner(std::make_unique<SpeculativeCudaGraphRunner>(c.device.index(),pool));
    hooks_->target_runner().set_speculative_graph_runner(std::make_unique<SpeculativeCudaGraphRunner>(c.device.index(),pool));
  }
  graph_batches_by_step_[active_steps_]=active_graph_batches_;
  hooks_->draft_runner().speculative_graph_runner()->select_variant(active_steps_);
  hooks_->target_runner().speculative_graph_runner()->select_variant(active_steps_);
  using Phase=SpeculativeCudaGraphRunner::Phase;
  // Capture the largest scratch allocations first so smaller buckets can reuse them.
  for (const auto batch : std::views::reverse(active_graph_batches_)) for (const auto phase : {Phase::Draft, Phase::Verify}) {
    const bool draft=phase==Phase::Draft;
    const auto width=draft?(c.sample_from_anchor?active_steps_:active_steps_+1):active_steps_+1;
    std::vector<std::int64_t> slots,prefixes(batch,0);
    for(std::int64_t row=0;row<batch;++row)slots.push_back(row+1);
    auto ids=at::full({batch,width},c.noise_token,at::TensorOptions().device(c.device).dtype(at::kLong));
    auto b=prepared_batch(ids,slots,prefixes,width,c.device);
    if(const auto& dp=(draft?hooks_->draft_runner():hooks_->target_runner()).dp_attention_config())
      b.init_dp_graph_counts(*dp,width,width);
    if(draft)hooks_->prepare_draft(b);else hooks_->prepare_verify(b);
    b.mark_forward_metadata_ready();
    auto& runner=draft?hooks_->draft_runner():hooks_->target_runner();
    DSparkGraphInput::Tail tail;
    if(draft)tail=[this](const ModelRunnerOutput& out,const ForwardBatch& b,const at::Tensor& temperatures) {
      return propose(out.logits_output.next_token_logits,b.input_ids.view({b.batch_size,-1}).select(1,0),temperatures);
    };
    DSparkGraphInput::VerifyTail verify_tail;
    if(!draft && !hooks_->target_runner().dp_attention_config())verify_tail=[this](const ModelRunnerOutput& out,ForwardBatch& b,const at::Tensor& gate) {
      const auto width=active_steps_+1;
      auto predictions=speculative_row_argmax(hooks_->kernels(),out.logits_output.next_token_logits);
      auto accepted=hooks_->ops().greedy(b.input_ids.view({b.batch_size,width}),out.logits_output.next_token_logits,
          b.positions.view({b.batch_size,width}).select(1,0).contiguous(),
          [this](at::Tensor& x){synchronize(x,SpecTpSyncSite::DSPARK_ACCEPT_GRAPH);},predictions);
      hooks_->inject_draft(out,b,accepted.commit_lens*gate);
      return accepted;
    };
    runner.speculative_graph_runner()->capture(phase,batch,{c.device.index()},hooks_->group(),
        std::make_unique<DSparkGraphInput>(*hooks_,draft,std::move(b),std::move(tail),std::move(verify_tail)));
  }
  // Start the draft noise offset at two draws per captured draft bucket: the
  // state a startup that runs each bucket twice before recording leaves, with
  // every run advancing the offset once. This capture's own draws do not count.
  noise_offset_.fill_(2*static_cast<std::int64_t>(c.graph_batch_sizes.size()));
}
std::optional<std::int64_t> DSparkWorker::dp_graph_bucket(SpeculativeCudaGraphRunner::Phase phase) const {
  // decode_cuda_graph_runner.can_run_graph under DP: the MIN-reduced vote,
  // then the bucket of the largest raw request count across shards.
  const auto& c=hooks_->config();
  if(!round_dp_ || !round_dp_->can_run_decode_cuda_graph || !c.cuda_graph || active_graph_batches_.empty())
    return std::nullopt;
  const auto requests=*std::max_element(round_dp_->num_tokens.begin(),round_dp_->num_tokens.end());
  if(requests>active_graph_batches_.back())return std::nullopt;
  auto& runner=phase==SpeculativeCudaGraphRunner::Phase::Draft?hooks_->draft_runner():hooks_->target_runner();
  auto* graphs=runner.speculative_graph_runner();
  if(!graphs || graphs->empty(phase))return std::nullopt;
  const auto bucket=graphs->bucket(phase,std::max<std::int64_t>(requests,1));
  return graphs->contains(phase,bucket)?std::optional(bucket):std::nullopt;
}
bool DSparkWorker::replays_graph(SpeculativeCudaGraphRunner::Phase phase,std::int64_t size) const {
  if(round_dp_)return dp_graph_bucket(phase)==size;
  auto& runner=phase==SpeculativeCudaGraphRunner::Phase::Draft?hooks_->draft_runner():hooks_->target_runner();
  auto* graphs=runner.speculative_graph_runner();return graphs && graphs->contains(phase,size);
}
std::int64_t DSparkWorker::dp_eager_rows(SpeculativeCudaGraphRunner::Phase phase,std::int64_t live) const {
  // prepare_mlp_sync_batch's rows for this shard, applied before the window
  // is built so padding rows are ordinary sink rows, as a graph bucket's are.
  const auto& c=hooks_->config();
  const auto width=phase==SpeculativeCudaGraphRunner::Phase::Draft && c.sample_from_anchor
      ?active_steps_:active_steps_+1;
  const auto& runner=phase==SpeculativeCudaGraphRunner::Phase::Draft?hooks_->draft_runner():hooks_->target_runner();
  const auto& dp=runner.dp_attention_config();
  if(!dp)throw std::logic_error("DSpark DP rows require the runner's attention-DP geometry");
  const auto rows=speculative_dp_padded_requests(round_dp_->num_tokens,width,*dp);
  if(rows<live)throw std::logic_error("DSpark DP shard counts do not cover the local window");
  return rows;
}
std::int64_t DSparkWorker::graph_batch(SpeculativeCudaGraphRunner::Phase phase,std::int64_t live) const {
  if(round_dp_) {
    if(const auto bucket=dp_graph_bucket(phase))return *bucket;
    return dp_eager_rows(phase,live);
  }
  const auto& c=hooks_->config();
  if(!c.cuda_graph || active_graph_batches_.empty() || live>active_graph_batches_.back())return live;
  auto& runner=phase==SpeculativeCudaGraphRunner::Phase::Draft?hooks_->draft_runner():hooks_->target_runner();
  auto* graphs=runner.speculative_graph_runner();
  return graphs && !graphs->empty(phase) ? graphs->bucket(phase,live) : live;
}
std::pair<ModelRunnerOutput,ForwardBatch*> DSparkWorker::run_phase(SpeculativeCudaGraphRunner::Phase phase,ForwardBatch& b,const at::Tensor& step_temperatures,std::int64_t greedy_commit_rows) {
  auto& runner=phase==SpeculativeCudaGraphRunner::Phase::Draft?hooks_->draft_runner():hooks_->target_runner();
  auto* graphs=runner.speculative_graph_runner();
  if(replays_graph(phase,b.batch_size)) {
    graphs->activate(phase,b.batch_size);
    auto& input=dynamic_cast<DSparkGraphInput&>(graphs->input(phase,b.batch_size));
    input.stage(b);
    if(phase==SpeculativeCudaGraphRunner::Phase::Draft)input.stage_sampling(step_temperatures);
    else input.stage_greedy_commit(greedy_commit_rows);
    graphs->replay(phase,b.batch_size);++graph_replays_;
    return {input.output(),&input.batch()};
  }
  if(round_dp_) {
    // Eager under DP (prepare_mlp_sync_batch on the draft/verify batch): counts
    // scale by the window width, shards pad together, an empty shard forwards
    // IDLE.
    const auto width=b.batch_size?b.input_ids.numel()/b.batch_size:idle_width_;
    b.spec_info=std::make_shared<DSparkPhaseInput>(width);
    b.init_speculative_mlp_sync_fields(round_dp_->num_tokens,round_dp_->num_tokens_for_logprob,false);
    if(!b.batch_size) {
      // ModelRunner.forward prepares, forwards and restores the IDLE batch.
      b.forward_mode=ForwardMode::IDLE;
      return {runner.forward(b),&b};
    }
    // graph_batch already padded the window to its MLP-synchronized rows
    // (dp_eager_rows), so every row carries uniform window metadata.
    b.prepare_mlp_sync_batch(*runner.dp_attention_config(),
        runner.attention_backend()->get_cuda_graph_seq_len_fill_value(),&hooks_->kernels());
    if(b.batch_size*width!=b.input_ids.numel())
      throw std::logic_error("DSpark DP window was not padded to its synchronized rows");
  }
  if(phase==SpeculativeCudaGraphRunner::Phase::Draft)hooks_->prepare_draft(b);else hooks_->prepare_verify(b);
  b.mark_forward_metadata_ready();
  auto out=runner.forward_prepared(b);
  if(round_dp_)b.post_forward_mlp_sync_batch(out.logits_output);
  return {std::move(out),&b};
}
void DSparkWorker::idle_round() {
  using Phase=SpeculativeCudaGraphRunner::Phase;
  const auto& c=hooks_->config();
  const auto query=c.sample_from_anchor?active_steps_:active_steps_+1,width=active_steps_+1;
  const auto run=[&](Phase phase,std::int64_t tokens) {
    const auto bucket=dp_graph_bucket(phase).value_or(0);
    // A replaying idle shard stages padding rows only (the request sink).
    std::vector<std::int64_t> slots(bucket,0),prefixes(bucket,0);
    auto ids=at::full({bucket,tokens},c.noise_token,at::TensorOptions().device(c.device).dtype(at::kLong));
    auto b=prepared_batch(ids,slots,prefixes,tokens,c.device,nullptr,phase==Phase::Draft,block_positions_);
    idle_width_=tokens;
    // Idle replays of the captured proposal advance the draft noise offset too.
    run_phase(phase,b,phase==Phase::Draft?at::zeros({bucket},ids.options().dtype(at::kFloat)):at::Tensor{},0);
  };
  if(c.draft_moe_collectives)run(Phase::Draft,query);
  run(Phase::Verify,width);
}
DecodeGraphState DSparkWorker::decode_cuda_graph_state() const {
  DecodeGraphState state;state.batch_sizes=active_graph_batches_;state.replay_count=graph_replays_;
  using Phase=SpeculativeCudaGraphRunner::Phase;
  for(const auto phase:{Phase::Draft,Phase::Verify}) {
    auto* graphs=(phase==Phase::Draft?hooks_->draft_runner():hooks_->target_runner()).speculative_graph_runner();
    if(!graphs)continue;
    const auto width=phase==Phase::Draft && hooks_->config().sample_from_anchor?active_steps_:active_steps_+1;
    for(auto batch:state.batch_sizes)if(graphs->contains(phase,batch)) {
      ++state.capture_count;state.captured_graphs.push_back({ForwardMode::TARGET_VERIFY,width,batch});
    }
  }
  return state;
}
std::size_t DSparkWorker::decode_cuda_graph_node_count(const DecodeGraphKey& key) const {
  if(key.forward_mode!=ForwardMode::TARGET_VERIFY)return 0;
  using Phase=SpeculativeCudaGraphRunner::Phase;std::size_t count=0;
  for(const auto phase:{Phase::Draft,Phase::Verify}) {
    const auto width=phase==Phase::Draft && hooks_->config().sample_from_anchor?active_steps_:active_steps_+1;
    auto* graphs=(phase==Phase::Draft?hooks_->draft_runner():hooks_->target_runner()).speculative_graph_runner();
    if(graphs && width==key.token_width)count+=graphs->node_count(phase,key.batch_size);
  }
  return count;
}
DSparkWorker::DeviceRound DSparkWorker::compute_round(
    std::span<const SpeculativeRoundRow> rows,const SamplingBatchInfo& sampling,
    const at::Tensor& device_prefixes,const at::Tensor& device_anchors,const std::function<void()>& grammar_barrier) {
  if(rows.empty() || sampling.size()!=static_cast<std::int64_t>(rows.size()))
    throw std::invalid_argument("invalid DSpark round");
  const auto& config=hooks_->config();
  const auto batch=static_cast<std::int64_t>(rows.size());
  if(adaptive_)adaptive_->activate_step_by_batch(batch);
  const auto gamma=active_steps_,width=gamma+1,vocab=config.vocab_size;
  const auto device=config.device;
  std::vector<std::int64_t> slots,prefixes,anchors,greedy_values;
  std::vector<float> temps,top_ps;
  std::vector<std::int32_t> top_ks;
  std::vector<RoundSampling> adjustments;
  bool any_sampled=false,any_greedy=false,need_top_p=false,need_top_k=false;
  std::int64_t max_top_k=0;
  for(std::size_t i=0;i<rows.size();++i) {
    const auto& row=rows[i];const auto& p=*sampling.params[i];
    if(!device_prefixes.defined())hooks_->validate_prefix(row);
    slots.push_back(row.state_slot);prefixes.push_back(row.seq_len);anchors.push_back(row.bonus_token);
    const bool greedy=p.temperature<=0 || p.top_k==1;
    greedy_values.push_back(greedy);any_greedy|=greedy;any_sampled|=!greedy;
    temps.push_back(greedy?1.0F:std::max(1e-5F,p.temperature));top_ps.push_back(p.top_p);
    top_ks.push_back(greedy?1:p.top_k>0?std::min<std::int64_t>(p.top_k,vocab):vocab);
    max_top_k=std::max<std::int64_t>(max_top_k,top_ks.back());
    need_top_k|=top_ks.back()<vocab;need_top_p|=p.top_p<1.0F;
    adjustments.push_back({&p.logit_bias,sampling.grammars[i]});
  }
  const auto query_tokens=config.sample_from_anchor?gamma:gamma+1;
  using Phase=SpeculativeCudaGraphRunner::Phase;
  const auto draft_batch_size=graph_batch(Phase::Draft,batch);
  const auto verify_batch_size=graph_batch(Phase::Verify,batch);
  DSparkRoundInputs inputs;const auto capacity=std::max(draft_batch_size,verify_batch_size);
  if(device_prefixes.defined()) {
    if(device_prefixes.device()!=device || device_anchors.device()!=device ||
       device_prefixes.numel()!=batch || device_anchors.numel()!=batch)
      throw std::invalid_argument("invalid DSpark future inputs");
    auto padded_slots=slots;padded_slots.resize(capacity,0);
    inputs.requests=host_tensor(padded_slots,at::kLong,device);
    inputs.prefixes=at::zeros({capacity},device_prefixes.options());
    inputs.prefixes.narrow(0,0,batch).copy_(device_prefixes);
    inputs.anchors=device_anchors;inputs.temperatures=host_tensor(temps,at::kFloat,device);
    std::vector<std::uint8_t> greedy;for(auto x:greedy_values)greedy.push_back(x!=0);
    inputs.greedy=host_tensor(greedy,at::kByte,device).view(at::kBool);
    inputs.prefix_lens=inputs.prefixes.to(at::kInt);
    inputs.draft_seq_lens=inputs.prefixes+query_tokens;inputs.verify_seq_lens=inputs.prefixes+width;
    inputs.draft_extend_lens=at::full({capacity},query_tokens,inputs.prefix_lens.options());
    inputs.verify_extend_lens=at::full({capacity},width,inputs.prefix_lens.options());
  } else inputs=make_dspark_round_inputs(slots,prefixes,anchors,temps,greedy_values,capacity,query_tokens,width,device);
  auto anchor=inputs.anchors.narrow(0,0,batch),prefix=inputs.prefixes.narrow(0,0,batch);
  auto temperatures=inputs.temperatures.narrow(0,0,batch),greedy_mask=inputs.greedy.narrow(0,0,batch);
  auto draft_slots=slots,draft_prefixes=prefixes;draft_slots.resize(draft_batch_size,0);draft_prefixes.resize(draft_batch_size,0);
  auto ids=at::full({draft_batch_size,query_tokens},config.noise_token,anchor.options());ids.select(1,0).narrow(0,0,batch).copy_(anchor);
  auto captured=[&](Phase phase,std::int64_t size){return replays_graph(phase,size);};
  auto draft_batch=device_prefixes.defined()
      ?prepared_future_batch(ids,draft_slots,inputs,query_tokens,true,captured(Phase::Draft,draft_batch_size),block_positions_)
      :prepared_batch(ids,draft_slots,draft_prefixes,query_tokens,device,&inputs,true,block_positions_);
  auto step_temperatures=at::where(greedy_mask,at::zeros_like(temperatures),temperatures);
  auto [draft_output,used_draft]=run_phase(Phase::Draft,draft_batch,step_temperatures);
  (void)used_draft;
  at::Tensor draft_tokens,corrected_logits;
  if(draft_output.can_run_graph) {
    auto& input=dynamic_cast<DSparkGraphInput&>(hooks_->draft_runner().speculative_graph_runner()->input(Phase::Draft,draft_batch_size));
    const auto& proposal=input.proposal();
    draft_tokens=proposal.first.narrow(0,0,batch);corrected_logits=proposal.second.narrow(0,0,batch);
  } else {
    std::tie(draft_tokens,corrected_logits)=propose(draft_output.logits_output.next_token_logits.narrow(0,0,batch*query_tokens),anchor,step_temperatures);
  }
  auto candidates=at::cat({anchor.unsqueeze(1),draft_tokens},1).contiguous();
  auto verify_slots=slots,verify_prefixes=prefixes;verify_slots.resize(verify_batch_size,0);verify_prefixes.resize(verify_batch_size,0);
  auto verify_ids=at::zeros({verify_batch_size,width},candidates.options());verify_ids.narrow(0,0,batch).copy_(candidates);
  auto verify_batch=device_prefixes.defined()
      ?prepared_future_batch(verify_ids,verify_slots,inputs,width,false,captured(Phase::Verify,verify_batch_size),block_positions_)
      :prepared_batch(verify_ids,verify_slots,verify_prefixes,width,device,&inputs,false,block_positions_);
  const bool fold_greedy=!round_dp_ && !any_sampled && std::all_of(adjustments.begin(),adjustments.end(),[](const auto& a){return !a.grammar && (!a.logit_bias || a.logit_bias->empty());});
  auto [verified_target,used_verify]=run_phase(Phase::Verify,verify_batch,{},fold_greedy?batch:0);
  const bool folded=fold_greedy && verified_target.can_run_graph;
  if(grammar_barrier)grammar_barrier();
  auto logits=adjust_dspark_verify_logits(verified_target.logits_output.next_token_logits.narrow(0,0,batch*width).contiguous(),width,adjustments);
  apply_dspark_grammar_tree_mask(hooks_->ops(),logits,candidates,width,adjustments);
  const auto sync_site=any_sampled?SpecTpSyncSite::DSPARK_ACCEPT_SAMPLE:SpecTpSyncSite::DSPARK_ACCEPT_GREEDY;
  const auto sync=[&](at::Tensor& x){synchronize(x,sync_site);};
  DSparkVerifyResult accepted;
  at::Tensor predictions;
  if(!folded && any_greedy)predictions=speculative_row_argmax(hooks_->kernels(),logits);
  if(folded)accepted=dynamic_cast<DSparkGraphInput&>(hooks_->target_runner().speculative_graph_runner()->input(Phase::Verify,verify_batch_size)).accepted(batch);
  else if(!any_sampled)accepted=hooks_->ops().greedy(candidates,logits,prefix,sync,predictions);
  else {
    auto target_probs=build_dflash_verify_target_probs(hooks_->ops(),logits,temperatures,
        host_tensor(top_ks,at::kInt,device),host_tensor(top_ps,at::kFloat,device),width,max_top_k,need_top_k,need_top_p);
    auto draft_probs=hooks_->ops().dspark_softmax_temp(full_step_logits(corrected_logits).view({batch*gamma,vocab}).contiguous(),temperatures,gamma).view({batch,gamma,vocab});
    auto uniforms=hooks_->target_runner().sampler().uniform({batch,gamma});
    auto final_uniforms=hooks_->target_runner().sampler().uniform({batch});
    accepted=any_greedy ? hooks_->ops().mixed(candidates,logits,target_probs,draft_probs,prefix,
        greedy_mask,uniforms,final_uniforms,sync,predictions) : hooks_->ops().sampled(candidates,target_probs,draft_probs,prefix,uniforms,final_uniforms,sync);
  }
  auto committed=accepted.commit_lens;
  if(verify_batch_size>batch)committed=at::cat({committed,at::zeros({verify_batch_size-batch},committed.options())},0);
  hooks_->commit_target(*used_verify,committed);
  if(!folded)hooks_->inject_draft(verified_target,*used_verify,committed);
  DeviceRound output;output.accepted=accepted;
  std::int64_t top_count=0;bool logprobs=false;
  for(const auto* p:sampling.params)if(p->return_logprobs){logprobs=true;top_count=std::max<std::int64_t>(top_count,std::min<std::int64_t>(p->top_logprobs,vocab));}
  if(logprobs) {
    output.logprobs=at::zeros({batch,width},logits.options().dtype(at::kFloat));
    output.top_values=at::zeros({batch,width,top_count},output.logprobs.options());
    output.top_indices=at::zeros({batch,width,top_count},output.logprobs.options().dtype(at::kLong));
    for(std::int64_t row=0;row<batch;++row)if(sampling.params[row]->return_logprobs) {
      auto x=logits.narrow(0,row*width,width);
      if(!greedy_values[row])x=x/temps[row];
      // compute_spec_logprobs clamps to finfo.min: grammar-masked tokens
      // report a finite logprob, not -inf.
      auto probs=batch_invariant::log_softmax(x,1,&hooks_->kernels()).clamp_(std::numeric_limits<float>::lowest());
      auto tokens=accepted.out_tokens[row].clamp(0,vocab-1).to(at::kLong).unsqueeze(1);
      output.logprobs[row].copy_(probs.gather(1,tokens).flatten());
      const auto k=std::min<std::int64_t>(sampling.params[row]->top_logprobs,vocab);
      if(k>0){auto top=probs.topk(k,1);output.top_values[row].narrow(1,0,k).copy_(std::get<0>(top));output.top_indices[row].narrow(1,0,k).copy_(std::get<1>(top));}
    }
  }
  return output;
}
SpeculativeRoundOutput DSparkWorker::speculative_round(
    std::span<const SpeculativeRoundRow> rows,const SamplingBatchInfo& sampling,std::int64_t) {
  auto device=compute_round(rows,sampling);
  auto commits=device.accepted.commit_lens.cpu().contiguous();const auto* counts=commits.const_data_ptr<std::int32_t>();
  const auto batch=static_cast<std::int64_t>(rows.size()),width=active_steps_+1;
  SpeculativeRoundOutput output;output.accept_lens=commits;output.predict=device.accepted.out_tokens.cpu().to(at::kInt).flatten();
  output.accept_index=at::full({batch,width},-1,at::TensorOptions().dtype(at::kInt));auto* indices=output.accept_index.data_ptr<std::int32_t>();
  for(std::int64_t i=0;i<batch;++i) {
    if(counts[i]<=0 || counts[i]>width)throw std::runtime_error("DSpark acceptance made invalid progress");
    hooks_->commit_request(rows[i].state_slot,rows[i].seq_len+counts[i]);
    for(std::int64_t j=0;j<counts[i];++j)indices[i*width+j]=i*width+j;
  }
  if(adaptive_) {
    std::vector<std::int64_t> accepted;
    for(std::int64_t i=0;i<batch;++i)accepted.push_back(counts[i]-1);
    complete_adaptive_round(accepted,active_steps_);
  }
  if(device.logprobs.defined()) {output.logprobs=device.logprobs.cpu();output.top_values=device.top_values.cpu();output.top_indices=device.top_indices.cpu();}
  return output;
}
}
