#include "qvac_grid/models/glm5_next/glm5_next_nextn.h"
#include "qvac_grid/models/glm5_next/glm5_next_memory.h"
#include "qvac_grid/models/glm5_next/glm5_next_weight_loader.h"
#include "qvac_grid/layers/attention/dsa_attention_backend.h"
#include "qvac_grid/model_executor/forward_context.h"
#include "qvac_grid/kernels/topk_ops.h"
#include <ATen/Context.h>
#include <ATen/cuda/CUDAGraph.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cstdlib>
#include <iostream>
using namespace qvac_grid;
namespace {
void exact(const at::Tensor& x,const at::Tensor& y,const std::string& name) {
  if (x.sizes()!=y.sizes() || x.scalar_type()!=y.scalar_type() ||
      !at::equal(x.contiguous().reshape({-1}).view(at::kByte),y.contiguous().reshape({-1}).view(at::kByte))) {
    std::cerr << name << " actual=" << x.sizes() << " expected=" << y.sizes() << '\n';
    if (x.sizes()==y.sizes() && x.numel())
      std::cerr << "max_abs=" << (x.to(at::kFloat)-y.to(at::kFloat)).abs().max().item<double>() << '\n';
    throw std::runtime_error("NEXTN live module differs from pinned upstream: "+name);
  }
}
}
int main(int argc, char** argv) {
  try {
    const auto* manifest=std::getenv("QVAC_GRID_TEST_DSA_MANIFEST");
    const auto* library=std::getenv("QVAC_GRID_TEST_DSA_FA3_LIBRARY");
    const auto* model=std::getenv("QVAC_GRID_TEST_GLM5_NEXT_MODEL");
    const bool speculative = argc == 2 && std::string(argv[1]) == "--speculative";
    if (argc > 1 && !speculative) throw std::invalid_argument("unknown live replay argument");
    const auto* directory=std::getenv(speculative ? "QVAC_GRID_TEST_DSA_SPECULATIVE_LIVE_FIXTURE" :
        "QVAC_GRID_TEST_GLM5_NEXT_NEXTN_LIVE_FIXTURE");
    if (!manifest || !library || !model || !directory) {
      std::cout<<"QVAC_GRID_TEST_SKIPPED: NEXTN live fixture, checkpoint, FA3 and package required\n";return 77;
    }
    const c10::cuda::CUDAGuard guard(0);
    at::globalContext().setAllowTF32CuBLAS(false);
    const at::Device device(at::kCUDA,0);
    auto package=std::make_shared<AotKernelPackage>(KernelManifest::from_file(manifest),std::filesystem::path(manifest).parent_path());
    PackageKernels kernels(package,0);
    auto topk=std::make_shared<TopkV2Ops>(*package,0);
    auto attention=std::make_shared<FlashAttentionOps>(library);
    const auto config=Glm5NextConfig::from_model_directory(model);
    TorchCheckpoint checkpoint(model);
    int checks=0,cases=0,graphs=0;
    for (int rank=0;rank<4;++rank) {
      ModelWeights weights;
      const auto identity=[](const at::Tensor& x){return x;};
      Glm5NextNextNModel draft(weights,config,kernels,device,{rank,4},{},topk,identity,identity);
      glm5_next_load_checkpoint(weights,checkpoint,config.integer("num_hidden_layers"),true,
          config.integer("n_routed_experts"),config.integer("n_shared_experts"),true);
      TorchCheckpoint fixture(std::filesystem::path(directory)/("tp4rank"+std::to_string(rank)));
      for (int index=0;fixture.contains("case"+std::to_string(index)+".v0.meta");++index) {
        const auto p="case"+std::to_string(index)+".";
        const auto get=[&](int variant,const std::string& key) {
          return fixture.load(p+"v"+std::to_string(variant)+"."+key,device);
        };
        auto meta=get(0,"meta").cpu();
        const auto mode=meta[0].item<int64_t>();
        const bool decode=mode == 1, carry=meta[3].item<int64_t>();
        if (speculative != (mode >= 2)) throw std::runtime_error("wrong live fixture mode");
        const auto capacity=meta[1].item<int64_t>(), tokens=meta[2].item<int64_t>(), bs=get(0,"rows").numel();
        const auto tail_extra = mode >= 2 ? meta[5].item<int64_t>() : 4;
        auto descriptor=glm5_next_dsa_pool_descriptor(config,64*config.integer("index_kpool"),tail_extra,true);
        descriptor.size=tokens;descriptor.max_running_requests=bs;
        auto pool=std::make_shared<DSATokenToKVPool>(descriptor,device);
        draft.bind_pool(pool);
        RequestToTokenPool requests(bs,capacity,device);
        requests.req_to_token().copy_(get(0,"table"));
        DsaAttentionBackend backend(*pool,requests,kernels,attention,
            {config.integer("index_topk"),config.integer("num_attention_heads")/4,true},topk);
        ForwardContextScope context({backend});
        const auto make_batch=[&](int variant) {
          auto lens=get(variant,"lengths").cpu(),qs=get(variant,"queries").cpu(),rows=get(variant,"rows").cpu();
          auto loc=get(variant,"cache_loc").cpu();
          ScheduleBatch sb;
          sb.forward_mode=mode == 2 ? ForwardMode::TARGET_VERIFY : mode == 3 ? ForwardMode::DRAFT_EXTEND_V2 :
              decode?ForwardMode::DECODE:ForwardMode::EXTEND;
          sb.extend_seq_lens=std::vector<std::int32_t>{};sb.extend_prefix_lens=std::vector<std::int32_t>{};
          for (std::int64_t i=0;i<bs;++i) {
            const auto n=lens[i].item<std::int32_t>(),q=qs[i].item<std::int32_t>();
            sb.seq_lens.push_back(n);sb.req_pool_indices.push_back(rows[i].item<std::int64_t>());
            sb.extend_seq_lens->push_back(q);sb.extend_prefix_lens->push_back(mode == 2 ? n : n-q);
          }
          for (std::int64_t i=0;i<loc.numel();++i) {sb.input_ids.push_back(1);sb.out_cache_loc.push_back(loc[i].item<std::int64_t>());}
          if (speculative) {
            sb.positions = std::vector<std::int64_t>{};
            for (std::int64_t i=0;i<bs;++i) {
              const auto start=lens[i].item<std::int32_t>()-(mode == 3 ? tail_extra : 0);
              for (std::int64_t k=0;k<tail_extra;++k) sb.positions->push_back(start+k);
            }
          }
          auto result=ForwardBatch::init_new(sb,device);
          if (speculative) {
            auto input=std::make_shared<DsaSpecInput>();
            input->draft_token_num=tail_extra;
            if (mode == 3) input->num_accept_tokens=get(variant,"accepted");
            result.spec_info=std::move(input);
          }
          return result;
        };
        auto batch=make_batch(0);
        const auto exact_pages=[&](const at::Tensor& actual, const at::Tensor& expected,
            std::int64_t span, const std::string& name) {
          const auto n=speculative?tail_extra:1;
          for (std::int64_t row=0;row<actual.size(0);++row) {
            const auto length=batch.seq_lens_cpu[row/n]+(mode==2?tail_extra:0);
            const auto live=(length+span-1)/span;
            exact(actual[row].narrow(0,0,live),expected[row].narrow(0,0,live),name);
          }
        };
        auto embedding=get(0,"embedding"),previous=get(0,"previous"),carried=carry?get(0,"carry"):at::Tensor();
        const auto reset=[&](int variant) {
          pool->get_key_buffer(0).copy_(get(variant,"initial_kv"));
          pool->get_index_k_with_scale_buffer(0).copy_(get(variant,"initial_index"));
          pool->compress_tail_k(0).copy_(get(variant,"initial_tail_k"));
          pool->compress_tail_score(0).copy_(get(variant,"initial_tail_score"));
          embedding.copy_(get(variant,"embedding"));previous.copy_(get(variant,"previous"));
          if (carry) carried.copy_(get(variant,"carry"));
        };
        const auto check=[&](const Glm5NextNextNOutput& out,int variant,const at::Tensor& fixed_output=at::Tensor()) {
          for (const auto& [key,value] : std::vector<std::pair<std::string,at::Tensor>>{
              {"kv",pool->get_key_buffer(0)},
              {"index",pool->get_index_k_with_scale_buffer(0)},
              {"tail_k",pool->compress_tail_k(0)},{"tail_score",pool->compress_tail_score(0)}}) {
            exact(value,get(variant,key),"rank="+std::to_string(rank)+" "+p+key);++checks;
          }
          if (out.topk_indices.defined() && speculative) {
            // The parallel top-k emits an unordered history. Compare
            // its exact multiset and the ordered unfinished tail separately.
            const auto reference=get(variant,"topk");
            exact(std::get<0>(out.topk_indices.sort(-1)),std::get<0>(reference.sort(-1)),p+"topk membership");
            auto lengths=get(variant,"expanded").cpu();
            for (std::int64_t i=0;i<lengths.numel();++i) {
              const auto history=std::min(config.integer("index_topk"),lengths[i].item<int32_t>()/
                  config.integer("index_kpool")*config.integer("index_kpool"));
              exact(out.topk_indices[i].slice(0,history),reference[i].slice(0,history),p+"ordered tail/padding");
            }
          } else if (out.topk_indices.defined()) exact(out.topk_indices,get(variant,"topk"),p+"topk");
          else if (get(variant,"topk").numel()) throw std::runtime_error("draft lost top-k carry");
          ++checks;
          // Isolate the composed arithmetic from unordered top-k reduction
          // order, using the fixture's recorded carry on both engines. Graphs
          // record this second forward too; the first still tests live writes.
          auto composed=fixed_output;
          if (speculative && !composed.defined())
            composed=draft.forward(embedding,previous,batch,get(variant,"topk")).hidden;
          exact(speculative?composed:out.hidden,get(variant,"output"),p+"reference-order output");++checks;
          if (speculative) {
            const auto* m=dynamic_cast<DsaAttentionMetadata*>(backend.forward_metadata.get());
            if (!m || !m->indexer.write_plan) throw std::runtime_error("missing speculative write plan");
            const auto& plan=*m->indexer.write_plan;
            for (const auto& [key,value] : std::vector<std::pair<std::string,at::Tensor>>{
                {"plan_req",plan.req},{"plan_write_start",plan.write_start},
                {"plan_tail_logical_start",plan.tail_logical_start},{"plan_write_loc",plan.write_loc},
                {"plan_pool_seqlens_per_q",plan.pool_seqlens_per_q},{"plan_seqlens_per_q",plan.seqlens_per_q},
                {"expanded",m->expanded_seq_lens},{"physical",m->indexer.real_page_table},
                {"pooled",m->indexer.pooled_real_page_table}}) {
              auto expected=get(variant,key);
              if (key == "physical" || key == "pooled") expected=expected.slice(1,0,value.size(1));
              if (batch.can_run_decode_cuda_graph && (key=="physical" || key=="pooled"))
                exact_pages(value,expected,descriptor.index_page_size()*(key=="pooled"?descriptor.index_kpool:1),p+key);
              else exact(value,expected,p+key);
              ++checks;
            }
            reset(variant);
            const auto block="model.language_model.layers."+std::to_string(config.integer("num_hidden_layers"))+".self_attn.indexer.";
            pool->compress_index_speculative(kernels,0,get(variant,"padded_key"),get(variant,"padded_score"),
                checkpoint.load(block+"index_kpool_compress_ape",device).to(at::kFloat),plan,get(variant,"padded_loc"),false);
            for (const auto& [key,value] : std::vector<std::pair<std::string,at::Tensor>>{
                {"padded_index",pool->get_index_k_with_scale_buffer(0)},
                {"padded_tail_k",pool->compress_tail_k(0)},{"padded_tail_score",pool->compress_tail_score(0)}}) {
              exact(value,get(variant,key),p+key);++checks;
            }
          }
        };
        for (int variant : {0,1}) {
          batch=make_batch(variant);backend.init_forward_metadata(batch);reset(variant);
          auto* m=dynamic_cast<DsaAttentionMetadata*>(backend.forward_metadata.get());
          if (!m || m->use_mha!=get(variant,"meta")[4].item<int64_t>())
            throw std::runtime_error("draft dense/sparse selection differs");
          check(draft.forward(embedding,previous,batch,carried),variant);
        }
        if (decode || speculative) {
          backend.init_cuda_graph_state(bs,batch.num_tokens());
          backend.init_forward_metadata_out_graph(batch,true);reset(1);
          check(draft.forward(embedding,previous,batch,carried),1); // warm distinct graph-table shapes
          const auto graph_metadata=std::dynamic_pointer_cast<DsaAttentionMetadata>(backend.forward_metadata);
          const auto metadata_tensors=[](const DsaAttentionMetadata& m) {
            return std::vector<at::Tensor>{m.expanded_seq_lens,m.cache_seqlens_int32,
                m.cu_seqlens_q,m.cu_seqlens_k,m.indexer.page_table_1,
                m.indexer.real_page_table,m.indexer.pooled_real_page_table,
                m.indexer.query_to_batch,m.indexer.seq_lens_int32};
          };
          std::vector<const void*> metadata_addresses;
          for (const auto& t:metadata_tensors(*graph_metadata)) metadata_addresses.push_back(t.const_data_ptr());
          auto fixed_carry=speculative?get(1,"topk"):at::Tensor();
          if (speculative) (void)draft.forward(embedding,previous,batch,fixed_carry);
          const c10::cuda::CUDAStreamGuard stream(c10::cuda::getStreamFromPool(false,0));
          C10_CUDA_CHECK(cudaDeviceSynchronize());
          at::cuda::CUDAGraph graph;
          graph.capture_begin(at::cuda::graph_pool_handle(),cudaStreamCaptureModeThreadLocal);
          auto out=draft.forward(embedding,previous,batch,carried);
          Glm5NextNextNOutput fixed;
          if (speculative) fixed=draft.forward(embedding,previous,batch,fixed_carry);
          graph.capture_end();
          for (int variant : {0,1,0}) {
            auto next=make_batch(variant);
            batch.seq_lens_cpu=next.seq_lens_cpu;batch.req_pool_indices_cpu=next.req_pool_indices_cpu;
            batch.seq_lens.copy_(next.seq_lens);batch.req_pool_indices.copy_(next.req_pool_indices);
            batch.positions.copy_(next.positions);batch.out_cache_loc.copy_(next.out_cache_loc);
            batch.spec_info=next.spec_info;
            batch.can_run_decode_cuda_graph=true;
            // The bounded scan need only refresh live prefixes. Poison
            // stale graph table storage before changed-input replays to also
            // check that attention/indexing never consumes an inactive tail.
            graph_metadata->indexer.page_table_1.fill_(-1);
            graph_metadata->indexer.real_page_table.fill_(-1);
            graph_metadata->indexer.pooled_real_page_table.fill_(-1);
            backend.init_forward_metadata_out_graph(batch);reset(variant);
            const auto current=std::dynamic_pointer_cast<DsaAttentionMetadata>(backend.forward_metadata);
            const auto rebuilt=DsaAttentionBackend::build_metadata(*pool,requests,batch,
                config.integer("index_topk"),true);
            const auto actual=metadata_tensors(*current),expected=metadata_tensors(*rebuilt);
            if (current!=graph_metadata) throw std::runtime_error("DSA replay replaced graph metadata");
            for (std::size_t field=0;field<actual.size();++field) {
              if (actual[field].const_data_ptr()!=metadata_addresses[field])
                throw std::runtime_error("DSA replay replaced captured metadata buffer");
              const auto name=p+"replay metadata "+std::to_string(field);
              if (field>=4 && field<=6)
                exact_pages(actual[field],expected[field],field==4?1:
                    descriptor.index_page_size()*(field==6?descriptor.index_kpool:1),name);
              else exact(actual[field],expected[field],name);
              ++checks;
            }
            if (speculative) fixed_carry.copy_(get(variant,"topk"));
            graph.replay();check(out,variant,fixed.hidden);
          }
          ++graphs;
        }
        ++cases;
        std::cout<<"PASS live NEXTN rank="<<rank<<" "<<p<<'\n';
      }
    }
    if (!cases || !graphs) throw std::runtime_error("empty NEXTN live fixture");
    std::cout<<"PASS "<<checks<<" exact live draft output/cache/carry checks; "<<cases<<" cases, "<<graphs<<" changed-input decode graphs\n";return 0;
  } catch (const std::exception& e) {std::cerr<<e.what()<<'\n';return 1;}
}
