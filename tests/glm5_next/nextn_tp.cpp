#include "qvac_grid/models/glm5_next/glm5_next_draft_model.h"
#include "qvac_grid/models/glm5_next/glm5_next_model.h"
#include "qvac_grid/models/glm5_next/glm5_next_memory.h"
#include "qvac_grid/models/glm5_next/glm5_next_weight_loader.h"
#include "qvac_grid/kernels/autotune_table.h"
#include "qvac_grid/distributed/custom_all_reduce_dispatch.h"
#include "qvac_grid/kernels/topk_ops.h"
#include "qvac_grid/utils/host_tensor.h"
#include "qvac_grid/model_executor/forward_context.h"
#include "qvac_grid/model_executor/multi_device_cuda_graph.h"
#include "qvac_grid/model_executor/cuda_graph_warmup.h"
#include <c10/cuda/CUDAGuard.h>
#include <cstdlib>
#include <iostream>
using namespace qvac_grid;
namespace {
void exact(const at::Tensor& x,const at::Tensor& y,const char* message) {
  if (x.sizes()!=y.sizes() || x.scalar_type()!=y.scalar_type() ||
      !at::equal(x.contiguous().reshape({-1}).view(at::kByte),y.contiguous().reshape({-1}).view(at::kByte)))
    throw std::runtime_error(message);
}
template<class F> void rejects(F f) {
  try { f(); } catch (const std::invalid_argument&) { return; }
  throw std::runtime_error("draft accepted an invalid lifecycle/input");
}
}
int main() {
  try {
    const auto* manifest=std::getenv("QVAC_GRID_TEST_MARLIN_MANIFEST");
    const auto* directory=std::getenv("QVAC_GRID_TEST_GLM5_NEXT_MODEL");
    const auto* rank_text=std::getenv("QVAC_GRID_TP_RANK");
    const auto* world_text=std::getenv("QVAC_GRID_TP_WORLD_SIZE");
    if (!manifest || !directory || !rank_text || !world_text) {
      std::cout<<"QVAC_GRID_TEST_SKIPPED: checkpoint/package and TP process group required\n";return 77;
    }
    const auto rank=std::stoi(rank_text),world=std::stoi(world_text);
    const at::Device device(at::kCUDA,rank); const c10::cuda::CUDAGuard guard(device);
    const auto config=Glm5NextConfig::from_model_directory(directory);
    auto package=std::make_shared<AotKernelPackage>(KernelManifest::from_file(manifest),
        std::filesystem::path(manifest).parent_path());
    auto kernels=std::make_shared<PackageKernels>(package,rank);
    auto tuning=std::make_shared<AutotuneTable>(kernels->data("tuning"));
    auto topk=std::make_shared<TopkV2Ops>(*package,rank);
    auto group=std::make_shared<NcclGroup>(std::vector<int>{rank},"",nullptr,1,config.integer("hidden_size"),false);
    dispatch_custom_allreduce(*group,*package,*kernels,collective_group_devices(*group),false,"GLM draft test");
    ModelRuntimeContext context;
    context.parallel.tp_size=world;context.parallel.tp_rank=rank;context.parallel.local_devices={rank};
    context.max_sequence_length=512;
    context.backend.mamba_radix_cache_strategy = "extra_buffer";  // resolve_server_args
    const auto resolved=resolve_glm5_next_runtime_config(config,context);
    constexpr std::int64_t width=4,rows=3;
    auto pools=make_glm5_next_pools(config,resolved,device,resolved.page_size*4,rows,8,width);
    auto target=make_glm5_next_model_bindings(directory,config,pools,kernels,*tuning,device,{rank,world},group,topk,
        make_logits_gatherer(group,*kernels,rows,width,1));
    target.load_weights();
    auto descriptor=glm5_next_dsa_pool_descriptor(config,resolved.page_size,width,true);
    descriptor.size=resolved.page_size*4;descriptor.max_running_requests=rows;
    auto pool=std::make_shared<DSATokenToKVPool>(descriptor,device);
    const KernelArtifactRecord* fa3=nullptr;
    for (const auto& a:package->manifest().artifacts())
      if((a.operation=="sgl_kernel_fwd" || a.operation=="sgl_fa3_fwd") &&
          a.abi_kind=="c10_dispatcher") fa3=&a;
    if(!fa3) throw std::runtime_error("missing FA3 module");
    auto reduce=[group](const at::Tensor& x) {
      std::vector<at::Tensor> values{x};group->all_reduce_sum(values);return values.front();
    };
    Glm5NextDraftModel draft(directory,config,kernels,device,{rank,world},{},{},
        std::make_shared<FlashAttentionOps>(package->load_c10_dispatcher(*fa3)),topk,
        target.embed_tokens,target.head_logits,reduce);
    draft.load_weights();
    bool unbound=false;
    try { (void)draft.draft_extend_attention_backend(); } catch(const std::logic_error&) {unbound=true;}
    if(!unbound)throw std::runtime_error("draft exposed an unbound attention backend");
    draft.bind_pools(pools.requests,pool);
    rejects([&]{draft.bind_pools(pools.requests,pool);});
    if (const auto* fixture_directory=std::getenv("QVAC_GRID_TEST_GLM_NEXTN_HANDOFF_FIXTURE")) {
      TorchCheckpoint fixture(fixture_directory);
      auto lease=pools.requests->allocate_row(1);
      if (!lease) throw std::runtime_error("handoff request lease unavailable");
      std::vector<std::int32_t> locations;
      for (int i=0;i<128;++i) locations.push_back(resolved.page_size+i);
      pools.requests->write(*lease,0,locations);
      draft.begin_external_sequence(1,0);draft.assign_locations(1,0,locations);
      const auto slots=host_tensor(std::vector<std::int64_t>{1},at::kLong,device);
      ModelWeights replay_weights;
      Glm5NextNextNMoeBackends replay_backends;
      replay_backends.enable_shared_expert_fusion=false;
      Glm5NextNextNBoundary boundary(replay_weights,config,*kernels,device,true);
      Glm5NextAttention attention(replay_weights,config,nullptr,"model.decoder.self_attn",0,
          *kernels,device,{rank,world},true);
      ForwardBatch* replay_batch=nullptr;
      at::Tensor carried;
      std::string replay_key;
      const auto physical_offset=resolved.page_size-
          fixture.load("rank"+std::to_string(rank)+".step0.loc",device)[0].item<std::int64_t>();
      auto relocate=[&](const at::Tensor& indices) {
        return at::where(indices>=0,indices+physical_offset,indices);
      };
      auto compare=[&](const char* name,const at::Tensor& value) {
        auto field=std::string(name);
        if (!fixture.contains(replay_key+field) && field.ends_with("0")) field.pop_back();
        auto expected=fixture.load(replay_key+field,device);
        auto delta=(value.to(at::kFloat)-expected.to(at::kFloat)).abs();
        std::cout << "HANDOFF_STAGE rank=" << rank << " key=" << replay_key << " stage=" << name
                  << " max=" << delta.max().item<double>() << " mean=" << delta.mean().item<double>() << std::endl;
      };
      Glm5NextNextNDecoder decoder(replay_weights,config,*kernels,device,rank,world,
          [&](const at::Tensor& input) {
            compare("attention_input",input);
            if (fixture.contains(replay_key+"fa3_query") || fixture.contains(replay_key+"kv_norm")) {
              auto projected=attention.project(input);
              if (fixture.contains(replay_key+"kv_norm")) compare("kv_norm",projected.latent);
              if (fixture.contains(replay_key+"fa3_query")) {
                auto expected=fixture.load(replay_key+"fa3_query",device);
                compare("fa3_query",attention.absorb_query(projected.query).reshape_as(expected));
              }
            }
            auto output=attention.forward(input,*replay_batch,*pool,*topk,carried);
            if (fixture.contains(replay_key+"fa3_indices"))
              compare("fa3_kv",pool->get_key_buffer(0).reshape({-1,config.integer("kv_lora_rank")})
                  .index_select(0,relocate(fixture.load(replay_key+"fa3_indices",device)).to(at::kLong)));
            compare("attention_output0",output);
            return output;
          },reduce,reduce,replay_backends);
      TorchCheckpoint checkpoint(directory);
      glm5_next_load_checkpoint(replay_weights,checkpoint,config.integer("num_hidden_layers"),true,
          config.integer("n_routed_experts"),0,true);
      for (int step=0;step<12;++step) {
        const auto key="rank"+std::to_string(rank)+".step"+std::to_string(step)+".";
        auto get=[&](const char* name){return fixture.load(key+name,device);};
        auto ids=get("ids"),positions=get("positions"),previous=get("previous"),expected=get("output");
        const auto mode=get("mode").item<int>();
        ForwardBatch batch;
        if (mode==0) {
          ScheduleBatch sb;sb.forward_mode=ForwardMode::EXTEND;
          sb.input_ids.assign(ids.numel(),0);sb.req_pool_indices={1};sb.seq_lens={ids.numel()};
          sb.extend_seq_lens=std::vector<std::int32_t>{static_cast<std::int32_t>(ids.numel())};
          sb.extend_prefix_lens=std::vector<std::int32_t>{0};sb.out_cache_loc.assign(ids.numel(),0);
          batch=ForwardBatch::init_new(sb,device);batch.input_ids=ids;batch.positions=positions;
          batch.out_cache_loc=pools.requests->req_to_token().index({at::ones_like(positions),positions}).to(at::kLong);
        } else {
          const auto selected=host_tensor(std::vector<std::int64_t>{ids.numel()-1},at::kLong,device);
          batch=draft.graph_batch(mode==1?ForwardMode::DECODE:ForwardMode::DRAFT_EXTEND_V2,
              positions,slots,mode==1?at::Tensor():selected);
          batch.input_ids=ids;
          if(mode==2)dynamic_cast<DsaSpecInput&>(*batch.spec_info).num_accept_tokens=get("num_accept_tokens");
        }
        for(bool reference_lengths:{false,true}) {
          batch.seq_lens=reference_lengths?get("seq").to(at::kInt):
              (positions.reshape({1,-1}).select(1,ids.numel()-1)+1).to(at::kInt);
          auto& backend=draft.draft_extend_attention_backend();
          if(mode==0)backend.init_forward_metadata(batch);
          else backend.init_forward_metadata_out_graph(batch);
          ForwardContextScope scope({backend});backend.init_forward_metadata_in_graph(batch);
          replay_key=key;replay_batch=&batch;carried=mode==1?relocate(get("dsa_topk_indices")):at::Tensor();
          auto projected=boundary.prepare_inputs(target.embed_tokens(ids),previous);
          compare("projected",projected);
          auto output=decoder.forward(projected);
          compare("post_attention1",output.residual);
          boundary.normalize_output(output.hidden,output.residual);
          auto delta=(output.hidden.to(at::kFloat)-expected.to(at::kFloat)).abs();
          std::cout << "HANDOFF rank=" << rank << " step=" << step << " mode=" << mode
                    << " reference_lengths=" << reference_lengths
                    << " max=" << delta.max().item<double>() << " mean=" << delta.mean().item<double>()
                    << " top1=" << at::equal(target.head_logits(output.hidden).argmax(-1),target.head_logits(expected).argmax(-1)) << std::endl;
        }
      }
      group->barrier();group->shutdown();return 0;
    }
    if(draft.algorithm()!=SpeculativeAlgorithm::EAGLE || !draft.capabilities().batch_decode ||
        !draft.capabilities().cuda_graph || !draft.capabilities().reusable_step_state)
      throw std::runtime_error("missing generic draft capabilities");
    std::vector<RequestSlotAllocation> leases;
    int checks=0,cases=0;
    rejects([&]{draft.begin_sequence(1);});
    for(std::int64_t row=1;row<=rows;++row) {
      auto lease=pools.requests->allocate_row(row);
      if(!lease)throw std::runtime_error("request lease unavailable");
      leases.push_back(*lease);
      std::vector<std::int32_t> locations;
      for(int p=0;p<64;++p)locations.push_back(resolved.page_size*row+p);
      pools.requests->write(*lease,0,locations);
      draft.begin_external_sequence(row,0);draft.assign_locations(row,0,locations);
      if(!draft.reserve_sequence(row,64) || draft.reserve_sequence(row,65))
        throw std::runtime_error("draft reserve differs from scheduler placement");
      rejects([&]{draft.begin_external_sequence(row,0);});
      rejects([&]{draft.truncate_sequence(row,65);});checks+=4;
    }
    const auto table=pools.requests->req_to_token().clone();
    const auto target_cache=pools.dsa->get_key_buffer(config.full_attention_layer_ids().front()).clone();
    auto consensus=[&](const SpeculativeDraftOutput& output,std::int64_t n) {
      if(output.logits.sizes()!=at::IntArrayRef({n,config.integer("vocab_size")}) ||
          output.hidden_states.sizes()!=at::IntArrayRef({n,config.integer("hidden_size")}) ||
          !at::isfinite(output.logits).all().item<bool>() || !at::isfinite(output.hidden_states).all().item<bool>())
        throw std::runtime_error("distributed draft output shape/values invalid");
      auto tokens=group->all_gather(output.logits.argmax(-1,true));
      exact(std::get<0>(tokens.min(1)),std::get<0>(tokens.max(1)),"TP draft prediction disagreement");
      exact(table,pools.requests->req_to_token(),"draft changed target-owned request mapping");
      exact(target_cache,pools.dsa->get_key_buffer(config.full_attention_layer_ids().front()),"draft wrote target KV");
      checks+=4;++cases;
    };
    // Packed prefill, followed by a prefix chunk on the permuted same rows.
    const std::vector<std::int64_t> slots_cpu{3,1,2};
    const auto slots=host_tensor(slots_cpu,at::kLong,device);
    for(int chunk=0;chunk<2;++chunk) {
      std::vector<std::int32_t> counts{4,8,12};
      std::vector<std::int64_t> starts,pos_cpu;
      for(auto row:slots_cpu) {
        const auto start=draft.sequence_length(row);starts.push_back(start);
        const auto count=counts[starts.size()-1];
        for(int t=0;t<count;++t)pos_cpu.push_back(start+t);
      }
      auto pos=host_tensor(pos_cpu,at::kLong,device);
      auto ids=(pos+19+chunk).remainder(config.integer("vocab_size"));
      auto hidden=at::sin(at::arange(ids.numel()*config.integer("hidden_size"),ids.options().dtype(at::kFloat))*.001+chunk)
          .to(at::kBFloat16).view({ids.numel(),config.integer("hidden_size")});
      consensus(draft.prefill_batch(ids,pos,hidden,slots_cpu,starts,counts),rows);
      for(std::size_t i=0;i<slots_cpu.size();++i)
        if(draft.sequence_length(slots_cpu[i])!=starts[i]+counts[i])throw std::runtime_error("draft lost prefill length");
    }
    // A whole multi-step chain, including live input changes in one graph.
    auto bases=host_tensor(std::vector<std::int64_t>{24,8,16},at::kLong,device);
    auto positions=at::cat({bases,bases+1});
    auto seed=at::full({rows},31,bases.options());
    auto hidden=at::ones({rows,config.integer("hidden_size")},bases.options().dtype(at::kBFloat16));
    std::vector<ForwardBatch> batches;
    for(int step=0;step<2;++step) {
      batches.push_back(draft.graph_batch(ForwardMode::DECODE,positions.narrow(0,step*rows,rows),slots));
      draft.draft_attention_backend(step,3).init_forward_metadata_out_graph(batches.back(),true);
    }
    auto chain_forward=[&] {return draft.draft_graph(seed,positions,hidden,slots,{},3,batches);};
    MultiDeviceCudaGraph graph({rank},at::cuda::graph_pool_handle());
    graph.activate_streams();auto collective=group->graph_capture();
    run_cuda_graph_warmup([&]{graph.synchronize();graph.activate_streams();},[&]{group->barrier();},chain_forward,[]{});
    graph.capture(chain_forward);collective.finish();
    if(!graph.node_count())throw std::runtime_error("empty draft graph");
    for(int variant=0;variant<2;++variant) {
      seed.fill_(31+variant);hidden.fill_(1+variant*.125);
      positions.copy_(at::cat({bases+variant,bases+variant+1}));
      for(int step=0;step<2;++step) {
        auto next=draft.graph_batch(ForwardMode::DECODE,positions.narrow(0,step*rows,rows),slots);
        batches[step].seq_lens.copy_(next.seq_lens);batches[step].out_cache_loc.copy_(next.out_cache_loc);
        draft.draft_attention_backend(step,3).init_forward_metadata_out_graph(batches[step]);
      }
      graph.replay();
      auto chain=graph.output().view({rows,3});
      exact(chain.select(1,0),seed,"draft graph lost chain seed");
      auto gathered=group->all_gather(chain);
      for(int peer=1;peer<world;++peer)exact(gathered.narrow(1,0,3),gathered.narrow(1,peer*3,3),"TP draft chain disagreement");
      checks+=world;++cases;
    }
    // Full-width draft extension selects each accepted seed before the head.
    auto pos=(bases.unsqueeze(1)+at::arange(width,bases.options())).flatten();
    auto ids=(pos+47).contiguous();
    auto previous=hidden.repeat_interleave(width,0);
    auto selected=host_tensor(std::vector<std::int64_t>{0,6,11},at::kLong,device);
    auto b=draft.graph_batch(ForwardMode::DRAFT_EXTEND_V2,pos,slots,selected);
    draft.draft_extend_attention_backend().init_forward_metadata_out_graph(b,true);
    auto extend=[&]{return draft.extend_graph(ids,pos,previous,slots,selected,b);};
    consensus(extend(),rows);
    MultiDeviceCudaGraph extend_graph({rank},at::cuda::graph_pool_handle());
    extend_graph.activate_streams();auto extension_collective=group->graph_capture();
    SpeculativeDraftOutput output;
    auto extend_capture=[&]{output=extend();return output.logits;};
    run_cuda_graph_warmup([&]{extend_graph.synchronize();extend_graph.activate_streams();},[&]{group->barrier();},extend_capture,[]{});
    extend_graph.capture(extend_capture);extension_collective.finish();
    for(int variant=0;variant<2;++variant) {
      ids.add_(1);previous.add_(.125);selected.copy_(variant?host_tensor(std::vector<std::int64_t>{3,4,9},at::kLong,device):
          host_tensor(std::vector<std::int64_t>{0,6,11},at::kLong,device));
      auto next=draft.graph_batch(ForwardMode::DRAFT_EXTEND_V2,pos,slots,selected);
      b.spec_info=next.spec_info;draft.draft_extend_attention_backend().init_forward_metadata_out_graph(b);
      extend_graph.replay();consensus(output,rows);
      const auto state=draft.step_state_rows(),last=draft.step_state();
      if(!state.empty()) {
        exact(last.at(0),state.at(0).index_select(0,selected),"draft extend carry lost accepted rows");++checks;
      }
    }
    if(!extend_graph.node_count())throw std::runtime_error("empty draft extend graph");
    for(auto row:slots_cpu){draft.truncate_sequence(row,16);draft.end_sequence(row);draft.begin_external_sequence(row,16);draft.end_sequence(row);}
    group->barrier();group->shutdown();
    std::cout<<"PASS rank="<<rank<<" distributed draft "<<cases<<" cases, "<<checks<<" lifecycle/consensus checks; two changed-input graphs\n";
  }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}
