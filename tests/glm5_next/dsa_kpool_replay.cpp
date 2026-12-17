#include "qvac_grid/mem_cache/dsa_kv_pool.h"
#include "qvac_grid/kernels/aot_kernel_package.h"
#include "qvac_grid/kernels/package_kernels.h"
#include "qvac_grid/model_loader/torch_checkpoint.h"
#include <ATen/cuda/CUDAGraph.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAFunctions.h>

#include <cstdlib>
#include <iostream>

using namespace qvac_grid;
int main() {
  try {
    const auto* manifest = std::getenv("QVAC_GRID_TEST_DSA_MANIFEST");
    const auto* dir = std::getenv("QVAC_GRID_TEST_DSA_KPOOL_FIXTURE");
    if (!manifest || !dir) {
      std::cout << "QVAC_GRID_TEST_SKIPPED: DSA manifest and compression fixture required\n"; return 77;
    }
    const c10::cuda::CUDAGuard guard(0);
    const at::Device device(at::kCUDA, 0);
    auto package = std::make_shared<AotKernelPackage>(KernelManifest::from_file(manifest),
        std::filesystem::path(manifest).parent_path());
    PackageKernels kernels(package, 0);
    TorchCheckpoint fixture(dir);
    int cases = 0, decodes = 0;
    for (; fixture.contains("case" + std::to_string(cases) + ".meta"); ++cases) {
      const auto prefix = "case" + std::to_string(cases) + ".";
      auto meta = fixture.load(prefix + "meta", at::kCPU).contiguous();
      const auto* m = meta.const_data_ptr<std::int64_t>();
      DsaKvPoolDescriptor d;
      d.size = m[0]; d.page_size = m[1]; d.index_kpool = m[2]; d.tail_extra_slots = m[3];
      d.kv_lora_rank = 16; d.index_head_dim = 128; d.index_kpool_compress = true;
      d.max_running_requests = 5; d.layer_ids = {17};
      DSATokenToKVPool pool(d, device);
      auto get = [&](const std::string& name, at::Device dev = at::Device(at::kCUDA, 0)) {
        return fixture.load(prefix + name, dev);
      };
      auto equal = [&](const at::Tensor& t, const std::string& name) {
        auto ref = get(name);
        if (t.scalar_type() != ref.scalar_type() || t.sizes() != ref.sizes() ||
            !at::equal(t.contiguous().view(at::kByte), ref.contiguous().view(at::kByte)))
          throw std::runtime_error("pooled DSA differs from pinned upstream: " + prefix + name);
      };
      auto lens = get("lengths", at::Device(at::kCPU));
      auto queries = get("queries", at::Device(at::kCPU));
      auto rows = get("rows", at::Device(at::kCPU));
      auto cpu = make_kpool_cpu_plan(
          {lens.const_data_ptr<std::int64_t>(), static_cast<std::size_t>(lens.numel())},
          {queries.const_data_ptr<std::int32_t>(), static_cast<std::size_t>(queries.numel())},
          {rows.const_data_ptr<std::int64_t>(), static_cast<std::size_t>(rows.numel())}, d.index_kpool, 64);
      auto pages = get("physical"), expanded = get("expanded");
      warmup_kpool_extend_plan(kernels, d.max_running_requests, pages.size(1) * 64, 64, d.index_kpool);
      auto invalid = cpu;
      invalid.pool_pool_id.at(0) = pages.size(1) * 64;
      bool rejected = false;
      try { (void)make_kpool_extend_plan(kernels, invalid, pages, expanded, d.index_kpool, 64); }
      catch (const std::invalid_argument&) { rejected = true; }
      if (!rejected) throw std::runtime_error("out-of-range DSA plan was not rejected");
      auto plan = make_kpool_extend_plan(kernels, cpu, pages, expanded, d.index_kpool, 64);
      for (const auto& [t, name] : std::initializer_list<std::pair<at::Tensor, std::string>>{
          {plan.req, "req"}, {plan.pool_id, "pool_id"}, {plan.n_from_tail, "n_from_tail"},
          {plan.chunk_src, "chunk_src"}, {plan.tail_logical_base, "tail_logical_base"},
          {plan.write_loc, "write_loc"}, {plan.tail_req, "tail_req"},
          {plan.tail_dst_logical_start, "tail_dst_logical_start"}, {plan.tail_chunk_src, "tail_chunk_src"},
          {plan.tail_n_write, "tail_n_write"}, {plan.pooled_seq_lens_expanded, "pooled_seq_lens_expanded"},
          {plan.ragged_concat_page_table, "ragged_concat_page_table"},
          {plan.ragged_q_ks, "ragged_q_ks"}, {plan.ragged_q_ke, "ragged_q_ke"}}) equal(t, "plan." + name);
      auto reset = [&] {
        pool.get_index_k_with_scale_buffer(17).zero_();
        pool.compress_tail_k(17).copy_(get("tail_k"));
        pool.compress_tail_score(17).copy_(get("tail_score"));
      };
      auto check = [&](const std::string& stage) {
        equal(pool.get_index_k_with_scale_buffer(17), stage + ".index");
        equal(pool.compress_tail_k(17), stage + ".tail_k");
        equal(pool.compress_tail_score(17), stage + ".tail_score");
      };
      auto key = get("key"), score = get("score"), ape = get("ape"), req = get("rows");
      std::cout << prefix << "extend" << std::endl;
      reset();
      pool.compress_index_extend(kernels, 17, key, score, ape, plan, m[4]); check("extend");
      // Compile decode before capture, using the first recorded step.
      auto dk = get("decode0.key"), ds = get("decode0.score"), pos = get("decode0.pos");
      auto seq = get("decode0.seq"), loc = get("decode0.loc");
      auto decode = [&] { pool.compress_index_decode(kernels, 17, dk, ds, ape, pages, req, pos, seq, loc, m[4]); };
      std::cout << prefix << "decode warmup" << std::endl;
      decode(); check("decode0");
      c10::cuda::device_synchronize();
      const auto capture_stream = c10::cuda::getStreamFromPool(false, 0);
      const c10::cuda::CUDAStreamGuard capture_guard(capture_stream);
      at::cuda::CUDAGraph graph;
      graph.capture_begin(at::cuda::graph_pool_handle(), cudaStreamCaptureModeThreadLocal);
      decode();
      graph.capture_end();
      std::cout << prefix << "decode replay" << std::endl;
      // Capture may execute an update: restore the initial extend state.
      reset(); pool.compress_index_extend(kernels, 17, key, score, ape, plan, m[4]);
      for (int step = 0; step < d.index_kpool + 2; ++step) {
        const auto stage = "decode" + std::to_string(step);
        dk.copy_(get(stage + ".key")); ds.copy_(get(stage + ".score"));
        pos.copy_(get(stage + ".pos")); seq.copy_(get(stage + ".seq")); loc.copy_(get(stage + ".loc"));
        graph.replay(); check(stage); ++decodes;
      }
      // Extend graph replay must read old prefix tails, then update new tails.
      at::cuda::CUDAGraph extend_graph;
      extend_graph.capture_begin(at::cuda::graph_pool_handle(), cudaStreamCaptureModeThreadLocal);
      pool.compress_index_extend(kernels, 17, key, score, ape, plan, m[4]);
      extend_graph.capture_end();
      reset(); extend_graph.replay(); check("extend");
    }
    if (!cases) throw std::runtime_error("empty pooled DSA fixture");
    std::cout << "PASS " << cases << " exact device plans and extend graph replays; "
              << decodes << " exact decode graph updates\n";
    return 0;
  } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
