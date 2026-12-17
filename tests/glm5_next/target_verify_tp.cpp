#include "qvac_grid/models/glm5_next/glm5_next_model.h"
#include "qvac_grid/model_executor/speculative_cuda_graph_runner.h"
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
}
int main() {
  try {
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
    auto pools = make_glm5_next_pools(config, resolved, device, resolved.page_size*4, requests, 8, width);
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
    auto backend = make_glm5_next_attention_backend(config,pools,*kernels,*tuning,
        std::make_shared<FlashAttentionOps>(package->load_c10_dispatcher(*fa3)),topk,true,world);
    ModelRunnerConfig rc;
    rc.devices={rank}; rc.state_slots=requests+1; rc.max_sequence_length=resolved.context_length;
    rc.init_collectives=false; rc.group=group; rc.sampling_kernels=kernels.get(); rc.random_seed=42;
    auto worker=make_glm5_next_tp_worker(rc,config,resolved,pools,std::move(bindings),std::move(backend));
    worker->retain_tuning(tuning);
    auto& target=dynamic_cast<Glm5NextExecutableModel&>(worker->runner().model());
    target.reserve_verify(width);
    const std::vector<std::int64_t> recurrent{0,5,2,7};
    for (std::int64_t row=1;row<=requests;++row) {
      worker->begin_external_sequence(row,recurrent[row],0); worker->clear_recurrent_slot(recurrent[row]);
      std::vector<std::int32_t> locations;
      for (int i=0;i<64;++i) locations.push_back(resolved.page_size*row+i);
      worker->assign_kv_locations(row,0,locations);
      ScheduleBatch sb; sb.forward_mode=ForwardMode::EXTEND;
      const auto length=8+row*4;
      sb.input_ids.assign(length,1); sb.req_pool_indices={row}; sb.seq_lens={length};
      sb.out_cache_loc.assign(locations.begin(),locations.begin()+length);
      sb.extend_seq_lens=std::vector<std::int32_t>{static_cast<std::int32_t>(length)};
      sb.extend_prefix_lens=std::vector<std::int32_t>{0};
      auto batch=ForwardBatch::init_new(sb,device); (void)worker->forward(batch);
    }
    const auto state=pools.kda->packed_gdn_temporal().clone();
    const auto conv=pools.kda->packed_gdn_convolution().clone();
    capture_glm5_next_verify(worker->runner(),{2,4},width,requests);
    exact(pools.kda->packed_gdn_temporal(),state,"verify capture changed working recurrence");
    exact(pools.kda->packed_gdn_convolution(),conv,"verify capture changed working convolution");
    int cases=0,checks=2;
    for (bool graph : {false,true}) for (int variant : {0,1}) for (int n : {1,3,2}) {
      const std::vector<std::int64_t> order=variant ? std::vector<std::int64_t>{3,1,2} :
          std::vector<std::int64_t>{2,3,1};
      ScheduleBatch sb; sb.forward_mode=ForwardMode::TARGET_VERIFY;
      std::vector<std::int64_t> positions;
      std::vector<std::int32_t> slots,accepted;
      for (int i=0;i<n;++i) {
        const auto row=order[i], base=8+row*4;
        sb.req_pool_indices.push_back(row); sb.seq_lens.push_back(base);
        slots.push_back(recurrent[row]); accepted.push_back((i+variant)%width+1);
        for (int t=0;t<width;++t) {
          sb.input_ids.push_back(10+variant*7+i*3+t); positions.push_back(base+t);
          sb.out_cache_loc.push_back(resolved.page_size*row+base+t);
        }
      }
      sb.positions=positions;
      auto batch=ForwardBatch::init_new(sb,device);
      batch.capture_hidden_mode=CaptureHiddenMode::FULL;
      auto spec=std::make_shared<Glm5NextVerifyInput>(); spec->draft_token_num=width;
      spec->real_batch_size=n; batch.spec_info=spec;
      Glm5NextTargetOutput out;
      { ForwardContextScope scope({*worker->runner().attention_backend()});
        out=graph ? replay_glm5_next_verify(worker->runner(),batch) : target.forward_target_verify(batch); }
      if (out.logits.next_token_logits.sizes()!=at::IntArrayRef({n*width,config.integer("vocab_size")}) ||
          out.logits.hidden_states.sizes()!=at::IntArrayRef({n*width,config.integer("hidden_size")}) ||
          !at::isfinite(out.logits.next_token_logits).all().item<bool>() ||
          !at::isfinite(out.logits.hidden_states).all().item<bool>())
        throw std::runtime_error("full target verify output shape or values invalid");
      const auto predictions=group->all_gather(out.logits.next_token_logits.argmax(-1,true));
      exact(std::get<0>(predictions.min(1)),std::get<0>(predictions.max(1)),
          "TP ranks disagree on target verify predictions");
      // Compare the verification rows with teacher-forced ordinary decoding
      // from the same prefix. State/window plumbing alone cannot detect a
      // row mapping error in the values consumed by draft extension.
      if (std::getenv("QVAC_GRID_TEST_GLM_VERIFY_DECODE_AUDIT")) {
        auto verified_hidden=out.logits.hidden_states.clone();
        auto verified_logits=out.logits.next_token_logits.clone();
        for (int i=0;i<n;++i) for (int t=0;t<width;++t) {
          const auto row=order[i], base=8+row*4;
          if (!t) {
            pools.kda->packed_gdn_temporal().copy_(state);
            pools.kda->packed_gdn_convolution().copy_(conv);
          }
          ScheduleBatch one; one.forward_mode=ForwardMode::DECODE;
          one.input_ids={sb.input_ids[i*width+t]}; one.req_pool_indices={row};
          one.seq_lens={base+t+1}; one.positions=std::vector<std::int64_t>{base+t};
          one.out_cache_loc={resolved.page_size*row+base+t};
          auto live=ForwardBatch::init_new(one,device); live.capture_hidden_mode=CaptureHiddenMode::FULL;
          auto decoded=worker->forward(live).logits_output;
          auto h=verified_hidden.narrow(0,i*width+t,1), l=verified_logits.narrow(0,i*width+t,1);
          std::cout << "VERIFY_DECODE rank=" << rank << " graph=" << graph << " n=" << n
                    << " variant=" << variant << " row=" << i << " token=" << t
                    << " hidden_max=" << (h.to(at::kFloat)-decoded.hidden_states.to(at::kFloat)).abs().max().item<double>()
                    << " hidden_mean=" << (h.to(at::kFloat)-decoded.hidden_states.to(at::kFloat)).abs().mean().item<double>()
                    << " logits_max=" << (l-decoded.next_token_logits).abs().max().item<double>()
                    << " top1=" << at::equal(l.argmax(-1),decoded.next_token_logits.argmax(-1)) << std::endl;
        }
        pools.kda->packed_gdn_temporal().copy_(state); pools.kda->packed_gdn_convolution().copy_(conv);
        { ForwardContextScope scope({*worker->runner().attention_backend()});
          out=graph ? replay_glm5_next_verify(worker->runner(),batch) : target.forward_target_verify(batch); }
      }
      exact(pools.kda->packed_gdn_temporal(),state,"verify changed working recurrence before acceptance");
      auto ids=host_tensor(slots,at::kInt,device), lens=host_tensor(accepted,at::kInt,device);
      // causal_conv1d_update stages the full draft tail in working
      // convolution rows, even with SAVE_INTERMEDIATE. Acceptance replaces it
      // with the selected positional window. Other rows must stay unchanged.
      auto expected_conv=conv.clone();
      for (std::size_t layer=0;layer<resolved.kda_layers.size();++layer)
        expected_conv[layer].index_copy_(0,ids.to(at::kLong),
            pools.kda->gdn_intermediate_convolution_windows(layer).narrow(0,0,n).select(1,width-1));
      exact(pools.kda->packed_gdn_convolution(),expected_conv,
          "verify convolution differs from full draft windows or changed an inactive row");
      auto index=at::arange(n*width,ids.options()).view({n,width});
      auto steps=verify_commit_steps(*kernels,index,lens,{},width,0);
      commit_verify_states(*kernels,*pools.kda,ids,steps,{});
      for (std::size_t layer=0;layer<resolved.kda_layers.size();++layer) for (int i=0;i<n;++i) {
        exact(pools.kda->kda_temporal_state(layer)[slots[i]],
            pools.kda->gdn_intermediate_temporal(layer)[i][accepted[i]-1],"accepted recurrence differs from positional scratch");
        exact(pools.kda->kda_convolution_state(layer)[slots[i]],
            pools.kda->gdn_intermediate_convolution_windows(layer)[i][accepted[i]-1],"accepted convolution differs from positional scratch");
        checks+=2;
      }
      pools.kda->packed_gdn_temporal().copy_(state); pools.kda->packed_gdn_convolution().copy_(conv);
      checks+=4; ++cases;
      std::cout << "rank=" << rank << " graph=" << graph << " n=" << n << " variant=" << variant << " PASS\n";
    }
    for (auto bucket : {2,4}) if (!worker->runner().speculative_graph_runner()->node_count(SpeculativeCudaGraphRunner::Phase::Verify,bucket)) throw std::runtime_error("empty verify graph");
    worker->runner().release_cuda_graphs(); group->barrier(); worker->shutdown_collectives();
    std::cout << "PASS rank=" << rank << " full target verify " << cases << " eager/graph cases, " << checks << " lifecycle/state checks\n";
  } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
