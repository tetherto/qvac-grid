#include "qvac_grid/models/glm5_next/glm5_next_model.h"
#include "qvac_grid/models/glm5_next/glm5_next_eagle_backend.h"
#include "qvac_grid/models/glm5_next/glm5_next_memory.h"
#include "qvac_grid/models/glm5_next/glm5_next_tp_model_worker.h"
#include "qvac_grid/kernels/autotune_table.h"
#include "qvac_grid/kernels/package_kernels.h"
#include "qvac_grid/kernels/topk_ops.h"
#include "qvac_grid/model_executor/forward_context.h"
#include "qvac_grid/utils/host_tensor.h"
#include "qvac_grid/mem_cache/dsa_kv_pool.h"
#include "qvac_grid/distributed/custom_all_reduce_dispatch.h"
#include <c10/cuda/CUDAGuard.h>
#include <cstdlib>
#include <iostream>
using namespace qvac_grid;
namespace {
void exact(const at::Tensor& a, const at::Tensor& b, const char* message) {
  if (a.sizes()!=b.sizes() || a.scalar_type()!=b.scalar_type() ||
      !at::equal(a.contiguous().reshape({-1}).view(at::kByte), b.contiguous().reshape({-1}).view(at::kByte)))
    throw std::runtime_error(message);
}
// One allowed token per position makes the sampled TP/barrier contract exact
// without asserting numerical parity for this nondeterministic model.
struct ChainGrammar final : TokenConstraint {
  std::uint32_t next=100;
  int commits=0;
  bool completed() const override { return false; }
  bool terminated() const override { return false; }
  void accept(std::uint32_t token) override {
    if(token!=next)throw std::runtime_error("GLM grammar committed a stale token");
    ++next;++commits;
  }
  bool accept_speculative(std::uint32_t token) override {
    if(token!=next)return false;
    ++next;return true;
  }
  void rollback_speculative(std::uint32_t count) override { next-=count; }
  void fill_bitmask_cpu(at::Tensor& row) override {
    row.zero_();row[next/32].fill_(static_cast<std::int32_t>(1U<<(next%32)));
  }
};
}
int main(int argc, char** argv) {
  try {
    const bool graphs = argc == 1;
    if (argc > 2 || (!graphs && std::string(argv[1]) != "--eager"))
      throw std::invalid_argument("expected optional --eager");
    const auto* manifest = std::getenv("QVAC_GRID_TEST_MARLIN_MANIFEST");
    const auto* directory = std::getenv("QVAC_GRID_TEST_GLM5_NEXT_MODEL");
    const auto* rank_text = std::getenv("QVAC_GRID_TP_RANK");
    const auto* world_text = std::getenv("QVAC_GRID_TP_WORLD_SIZE");
    if (!manifest || !directory || !rank_text || !world_text) {
      std::cout << "QVAC_GRID_TEST_SKIPPED: checkpoint, package and TP process group required\n"; return 77;
    }
    const auto rank = std::stoi(rank_text), world = std::stoi(world_text);
    const at::Device device(at::kCUDA, rank);
    const c10::cuda::CUDAGuard guard(device);
    const auto config = Glm5NextConfig::from_model_directory(directory);
    auto package = std::make_shared<AotKernelPackage>(KernelManifest::from_file(manifest),
        std::filesystem::path(manifest).parent_path());
    auto kernels = std::make_shared<PackageKernels>(package, rank);
    auto tuning = std::make_shared<AutotuneTable>(kernels->data("tuning"));
    auto topk = std::make_shared<TopkV2Ops>(*package, rank);
    auto group = std::make_shared<NcclGroup>(std::vector<int>{rank}, "", nullptr, 1,
        config.integer("hidden_size"), false);
    dispatch_custom_allreduce(*group, *package, *kernels, collective_group_devices(*group), false, "GLM verify test");
    ModelRuntimeContext context;
    context.parallel.tp_size = world; context.parallel.tp_rank = rank;
    context.parallel.local_devices = {rank}; context.max_sequence_length = 512;
    context.backend.mamba_radix_cache_strategy = "extra_buffer";  // resolve_server_args
    const auto resolved = resolve_glm5_next_runtime_config(config, context);
    constexpr std::int64_t width = 4, requests = 3;
    auto pools = make_glm5_next_pools(config, resolved, device, resolved.page_size*8, requests, 8, width);
    auto bindings = make_glm5_next_model_bindings(directory,config,pools,kernels,*tuning,
        device,{rank,world},group,topk,make_logits_gatherer(group,*kernels,requests,width,1));
    bindings.rotary_cache_reservation.context_length = resolved.context_length;
    bindings.rotary_cache_reservation.speculative_steps = width - 1;
    bindings.rotary_cache_reservation.speculative_drafts = width;
    const KernelArtifactRecord* fa3 = nullptr;
    for (const auto& a : package->manifest().artifacts())
      if ((a.operation=="sgl_kernel_fwd" || a.operation=="sgl_fa3_fwd") &&
          a.abi_kind=="c10_dispatcher") fa3=&a;
    if (!fa3) throw std::runtime_error("missing FA3 module");
    auto shared=std::make_shared<FlashAttentionOps>(package->load_c10_dispatcher(*fa3));
    auto descriptor=glm5_next_dsa_pool_descriptor(config,resolved.page_size,width,true);
    descriptor.size=resolved.page_size*8;descriptor.max_running_requests=requests;
    auto draft_pool=std::make_shared<DSATokenToKVPool>(descriptor,device);
    auto reduce=[group](const at::Tensor& x) {
      std::vector<at::Tensor> values{x};group->all_reduce_sum(values);return values.front();
    };
    auto draft=std::make_unique<Glm5NextDraftModel>(directory,config,kernels,device,
        LinearParallelGroup{rank,world},pools.requests,draft_pool,shared,topk,
        bindings.embed_tokens,bindings.head_logits,reduce);
    ModelRunnerConfig dc;
    dc.devices={rank};dc.state_slots=requests+1;dc.max_sequence_length=resolved.context_length;
    dc.request_pool=pools.requests;
    dc.init_collectives=false;dc.group=group;
    auto draft_worker=std::make_unique<DraftTpModelWorker>(std::make_unique<ModelRunner>(dc,std::move(draft)));
    draft_worker->runner().initialize();
    draft_worker->runner().alloc_memory_pool();
    draft_worker->runner().init_attention_backends();
    auto backend = make_glm5_next_attention_backend(config,pools,*kernels,*tuning,
        std::make_shared<FlashAttentionOps>(package->load_c10_dispatcher(*fa3)),topk,true,world);
    ModelRunnerConfig rc;
    rc.devices={rank}; rc.state_slots=requests+1; rc.max_sequence_length=resolved.context_length;
    rc.init_collectives=false; rc.group=group; rc.sampling_kernels=kernels.get(); rc.random_seed=42;
    const auto embed_tokens=bindings.embed_tokens;
    auto worker=make_glm5_next_tp_worker(rc,config,resolved,pools,std::move(bindings),std::move(backend));
    worker->retain_tuning(tuning);
    auto& target=dynamic_cast<Glm5NextExecutableModel&>(worker->runner().model());
    if (graphs) capture_glm5_next_verify(worker->runner(),{2,4},width,requests);
    auto eagle=std::make_unique<Glm5NextEagleDraftWorker>(
        worker->runner(),config,pools,std::move(draft_worker),kernels,width,requests,graphs);
    if (graphs) {
    bool invalid=false;
    try {eagle->capture_draft_graphs({2,1});}catch(const std::invalid_argument&){invalid=true;}
    if(!invalid)throw std::runtime_error("draft capture accepted unsorted buckets");
    auto request_table=pools.requests->req_to_token().clone();
    eagle->capture_draft_graphs({2,3});
    exact(request_table,pools.requests->req_to_token(),"draft capture mutated scheduler placement");
    for(auto bucket:{2,3})for(bool extend:{false,true})
      if(eagle->draft_graph_node_count(bucket,extend)==0)
        throw std::runtime_error("missing draft or accepted-row extension graph");
    }
    auto& target_runner=worker->runner();
    auto shared_worker=std::make_unique<EagleWorker>(std::move(worker),std::move(eagle));
    if (!shared_worker->info().speculative_enabled() ||
        shared_worker->max_speculative_step_batch()!=requests)
      throw std::runtime_error("shared worker not advertised");
    const std::vector<std::int64_t> recurrent{0,5,2,7}, order{3,1,2};
    const std::vector<std::int64_t> initial{0,250,8,20};
    std::vector<std::int64_t> lengths{0,0,0,0};
    int checks=0,rounds=0;
    for (std::int64_t row=1;row<=requests;++row) {
      shared_worker->begin_external_sequence(row,recurrent[row],0);shared_worker->clear_recurrent_slot(recurrent[row]);
      std::vector<std::int32_t> locations;
      for (int i=0;i<resolved.page_size*2;++i) locations.push_back(resolved.page_size*2*row+i);
      shared_worker->assign_kv_locations(row,0,locations);
    }
    // Middle and final packed chunks; real target hidden states seed the draft.
    for (int chunk=0;chunk<2;++chunk) {
      ScheduleBatch sb;sb.forward_mode=ForwardMode::EXTEND;
      sb.extend_seq_lens=std::vector<std::int32_t>{};sb.extend_prefix_lens=std::vector<std::int32_t>{};
      std::vector<std::int64_t> offsets{0};
      for (auto row:order) {
        const auto count=chunk?4:initial[row];
        sb.req_pool_indices.push_back(row);sb.seq_lens.push_back(lengths[row]+count);
        sb.extend_seq_lens->push_back(count);sb.extend_prefix_lens->push_back(lengths[row]);
        for(int i=0;i<count;++i) {
          sb.input_ids.push_back(100+row+i);sb.out_cache_loc.push_back(resolved.page_size*2*row+lengths[row]+i);
        }
        offsets.push_back(sb.input_ids.size());
      }
      auto batch=ForwardBatch::init_new(sb,device);batch.capture_hidden_mode=CaptureHiddenMode::FULL;
      // Target-produced image rows contain out-of-vocabulary hashed IDs.
      // Draft extend must consume their embeddings and only look up tails.
      if(!chunk) {
        batch.input_embeds=embed_tokens(batch.input_ids);
        for(std::size_t i=0;i<order.size();++i)
          batch.input_ids.narrow(0,offsets[i]+1,offsets[i+1]-offsets[i]-2).fill_(config.integer("vocab_size")+123456);
      }
      auto output=shared_worker->forward(batch);
      std::vector<SpeculativePrefillRequest> prefill;
      for(std::size_t i=0;i<order.size();++i) {
        const auto row=order[i],n=offsets[i+1]-offsets[i];
        auto tail=chunk?output.logits_output.next_token_logits[i].argmax(-1).to(at::kLong).view({1}):
            at::full({1},100+row,batch.input_ids.options());
        prefill.push_back({row,lengths[row],batch.input_ids.narrow(0,offsets[i],n),
            batch.positions.narrow(0,offsets[i],n),output.logits_output.hidden_states.narrow(0,offsets[i],n),tail,chunk==1,
            batch.input_embeds.defined()?batch.input_embeds.narrow(0,offsets[i],n):at::Tensor{}});
        lengths[row]+=n;
      }
      shared_worker->extend_speculative_batch(prefill);++checks;
    }
    auto requests_for=[&](const std::vector<std::int64_t>& rows,std::size_t budget=64) {
      std::vector<SpeculativeDecodeRequest> result;
      for(auto row:rows) {
        SpeculativeDecodeRequest r;r.state_slot=row;r.current_position=lengths[row];
        r.remaining_generation_tokens=budget;r.ignore_eos=true;result.push_back(r);
      }
      return result;
    };
    auto collect=[&](const SpeculativeStep& step,const std::vector<SpeculativeDecodeRequest>& inputs) {
      std::vector<std::vector<std::int32_t>> placed;
      for(const auto& input:inputs) {
        const auto locations=target_runner.request_token_locations(input.state_slot);
        placed.emplace_back(locations.begin(),locations.end());
      }
      auto result=shared_worker->collect_speculative_step(step,inputs);
      for(std::size_t i=0;i<result.size();++i) {
        const auto& out=result[i];const auto row=inputs[i].state_slot;
        const auto locations=target_runner.request_token_locations(row);
        if(std::vector<std::int32_t>(locations.begin(),locations.end())!=placed[i])
          throw std::runtime_error("acceptance discarded scheduler-owned KV lookahead");
        ++checks;
        if(out.committed_tokens<1 || out.committed_tokens>width || out.token_ids.empty() ||
            out.used_fallback || out.draft_disabled || out.accepted_draft_tokens>=width ||
            out.token_ids.size()>inputs[i].remaining_generation_tokens)
          throw std::runtime_error("invalid shared EAGLE acceptance/stop output");
        lengths[row]+=out.committed_tokens;
        auto local=host_tensor(std::vector<std::int64_t>(out.token_ids.begin(),out.token_ids.end()),at::kLong,device).view({1,-1});
        auto peers=group->all_gather(local);
        for(int p=1;p<world;++p)exact(peers.narrow(1,0,local.size(1)),peers.narrow(1,p*local.size(1),local.size(1)),
            "TP acceptance disagreement");
        checks+=world;
      }
      ++rounds;return result;
    };
    // Advance one row, then merge fresh-first and carried-first admissions.
    // Row 1 remains at the tracking boundary for the overlapped check below.
    for (const auto& rows : std::vector<std::vector<std::int64_t>>{{3},{2,3}}) {
      auto inputs=requests_for(rows);
      auto step=shared_worker->launch_speculative_step(rows,3,{},0);
      if(!step)throw std::runtime_error("mixed seed failed reservation");
      collect(*step,inputs);
    }
    const std::vector<std::int64_t> tracks{6,4,-1};
    // Two steps in flight, then variable and padded graph batches. The
    // scheduler's KV placement is retained through the first collection.
    auto first=shared_worker->launch_speculative_step(order,3,tracks,256);
    if(!first)throw std::runtime_error("first shared step failed reservation");
    auto first_inputs=requests_for(order);
    auto scratch_first=pools.kda->gdn_intermediate_temporal(0)[1].clone();
    auto conv_first=pools.kda->gdn_intermediate_convolution_windows(0)[1].clone();
    auto track_first=pools.kda->kda_temporal_state(0)[4].clone();
    auto track_conv_first=pools.kda->kda_convolution_state(0)[4].clone();
    auto second=shared_worker->launch_speculative_step(order,3,tracks,256);
    if(!second)throw std::runtime_error("second shared step failed reservation");
    auto first_result=collect(*first,first_inputs);
    const auto pre_second=lengths[1];
    auto second_result=collect(*second,requests_for(order));
    const auto crossing=first_inputs[1].current_position/256!=pre_second/256;
    if(crossing) {
      const auto index=pre_second/256*256-first_inputs[1].current_position-1;
      exact(track_first,scratch_first[index],"first overlapped step lost track recurrence");
      exact(track_conv_first,conv_first[index],"first overlapped step lost track convolution");
    } else {
      if(pre_second/256==lengths[1]/256)throw std::runtime_error("test did not cross track boundary");
      const auto index=lengths[1]/256*256-pre_second-1;
      exact(pools.kda->kda_temporal_state(0)[4],pools.kda->gdn_intermediate_temporal(0)[1][index],
          "second overlapped step lost track recurrence");
      exact(pools.kda->kda_convolution_state(0)[4],pools.kda->gdn_intermediate_convolution_windows(0)[1][index],
          "second overlapped step lost track convolution");
    }
    checks+=2;
    for(const auto& rows:std::vector<std::vector<std::int64_t>>{{1},{2,3},{3,1,2}}) {
      // The scheduler places only newly allocated locations. Collection must
      // retain its existing lookahead across synchronous/overlapped steps.
      auto inputs=requests_for(rows);
      auto step=shared_worker->launch_speculative_step(rows,3,{},0);
      if(!step)throw std::runtime_error("variable shared step failed reservation");
      auto result=collect(*step,inputs);
      for(std::size_t i=0;i<rows.size();++i) for(std::size_t layer=0;layer<resolved.kda_layers.size();++layer) {
        const auto accepted=result[i].committed_tokens-1;
        exact(pools.kda->kda_temporal_state(layer)[recurrent[rows[i]]],
            pools.kda->gdn_intermediate_temporal(layer)[i][accepted],"shared worker committed wrong recurrent step");
        exact(pools.kda->kda_convolution_state(layer)[recurrent[rows[i]]],
            pools.kda->gdn_intermediate_convolution_windows(layer)[i][accepted],"shared worker committed wrong conv window");
        checks+=2;
      }
    }
    // Exercise the model boundary: sampled acceptance, TP rank-0
    // ownership, accepted-token logprobs and peek before an overlapped barrier.
    const std::vector<std::int64_t> sampled_rows{3};
    ChainGrammar grammar;
    ResolvedSamplingParameters params;
    params.temperature=0.8f;params.top_k=2;params.top_p=0.95f;
    params.return_logprobs=true;params.top_logprobs=2;
    const std::vector<SamplingRow> sampling_rows{{&params,-1,&grammar,42,lengths[3]}};
    const SamplingBatchInfo sampling(sampling_rows,config.integer("vocab_size"),device,nullptr,true);
    auto sampled_inputs=requests_for(sampled_rows);
    auto sampled_first=shared_worker->launch_speculative_step(sampled_rows,3,{},0,&sampling,{});
    if(!sampled_first || grammar.next!=100 || grammar.commits!=0)
      throw std::runtime_error("GLM speculative mask walk changed committed grammar");
    const auto peek=shared_worker->peek_speculative_step(*sampled_first,sampled_inputs);
    int barriers=0;
    auto sampled_second=shared_worker->launch_speculative_step(sampled_rows,3,{},0,&sampling,[&] {
      const auto previous=shared_worker->peek_speculative_step(*sampled_first,sampled_inputs);
      if(previous[0].token_ids!=peek[0].token_ids || grammar.commits!=0)
        throw std::runtime_error("GLM peek changed pending tokens or committed grammar");
      for(auto token:previous[0].token_ids)grammar.accept(token);
      ++barriers;
    });
    if(!sampled_second || barriers!=1 || grammar.commits!=static_cast<int>(peek[0].token_ids.size()))
      throw std::runtime_error("GLM grammar barrier did not commit previous acceptance once");
    auto check_sampled=[&](const SpeculativeModelOutput& out,std::uint32_t start) {
      const auto emitted=static_cast<std::int64_t>(out.token_ids.size());
      // The grammar walk stops at the first rejected draft. Later verify
      // rows are unmasked scratch, not accepted-token logprob results.
      if(!out.logprobs.defined() || out.top_indices.size(1)!=2 ||
          !out.logprobs.narrow(0,0,emitted).eq(0).all().item<bool>())
        throw std::runtime_error("GLM accepted grammar logprobs differ");
      for(std::int64_t i=0;i<emitted;++i)
        if(out.token_ids[i]!=start+i || out.top_indices[i][0].item<std::int64_t>()!=start+i)
          throw std::runtime_error("GLM accepted grammar tokens/top-logprobs differ");
    };
    auto sampled_output=collect(*sampled_first,sampled_inputs);
    if(sampled_output[0].token_ids!=peek[0].token_ids)
      throw std::runtime_error("GLM sampled peek/collect tokens differ");
    check_sampled(sampled_output[0],100);
    sampled_output=collect(*sampled_second,requests_for(sampled_rows));
    check_sampled(sampled_output[0],grammar.next);
    for(auto token:sampled_output[0].token_ids)grammar.accept(token);
    checks+=6;
    // A one-token generation budget truncates emission, retaining the device
    // commit count until the scheduler closes the sequence.
    const std::vector<std::int64_t> tail_rows{3};
    auto stopped=shared_worker->launch_speculative_step(tail_rows,3,{},0);
    if(!stopped)throw std::runtime_error("stop step failed reservation");
    auto stop_output=collect(*stopped,requests_for(tail_rows,1));
    if(stop_output[0].token_ids.size()!=1)
      throw std::runtime_error("shared worker failed generation budget stop");
    for(auto row:order) {shared_worker->end_speculative_sequence(row);shared_worker->end_kv_sequence(row);}
    if(target_runner.has_active_sequences())throw std::runtime_error("shared worker leaked target sessions");
    target_runner.release_cuda_graphs();group->barrier();shared_worker->shutdown_collectives();
    std::cout<<"PASS rank="<<rank<<" shared EAGLE "<<(graphs?"graph ":"eager ")<<rounds<<" rounds, "<<checks<<" lifecycle/state checks\n";
  } catch(const std::exception& e) {std::cerr<<e.what()<<'\n';return 1;}
}
