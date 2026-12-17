#include "qvac_grid/kernels/aot_kernel_package.h"
#include "qvac_grid/model_executor/cuda_graph_runner.h"
#include "qvac_grid/layers/attention/dsa_attention_backend.h"
#include "qvac_grid/kernels/package_kernels.h"
#include "qvac_grid/layers/radix_attention.h"
#include "qvac_grid/model_loader/torch_checkpoint.h"
#include "qvac_grid/model_executor/breakable_cuda_graph.h"

#include <ATen/cuda/CUDAGraph.h>
#include <c10/cuda/CUDAGuard.h>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <stdexcept>

using namespace qvac_grid;
namespace {
void require(bool ok, const char* message) {
  if (!ok) throw std::runtime_error(message);
}

// Only test inputs/padding are model-specific here. The production shared
// runner owns warmup, streams, capture, replay, invalidation and destruction.
class AttentionModel final : public CudaGraphModel {
 public:
  AttentionModel(std::int64_t rows, DsaAttentionBackend& backend,
                 RadixAttention& layer, std::int64_t heads, std::int64_t dim)
      : backend_(backend), layer_(layer) {
    const auto opts = at::TensorOptions().device(at::kCUDA, 0);
    batch_.forward_mode = ForwardMode::DECODE;
    batch_.batch_size = rows;
    batch_.can_run_decode_cuda_graph = true;
    batch_.seq_lens_cpu.assign(rows, 1);
    batch_.req_pool_indices_cpu.assign(rows, 0);
    batch_.seq_lens = at::ones({rows}, opts.dtype(at::kInt));
    batch_.req_pool_indices = at::zeros({rows}, opts.dtype(at::kInt));
    q_ = at::zeros({rows, heads, dim}, opts.dtype(at::kBFloat16));
    args_.topk_indices = at::full({rows, 2051}, -1, opts.dtype(at::kInt));
    args_.topk_indices.select(1, 0).zero_();
  }
  AttentionBackend* attention_backend() override { return &backend_; }
  ForwardBatch* attention_capture_batch() override { return &batch_; }
  ForwardBatch& attention_replay_batch(ForwardBatch& live) override {
    // The out-of-graph hook runs before prepare_replay: publish the padded
    // metadata vectors here, exactly as a model's static graph adapter must.
    batch_.seq_lens_cpu.assign(batch_.batch_size, 1);
    batch_.req_pool_indices_cpu.assign(batch_.batch_size, 0);
    batch_.seq_lens.fill_(1); batch_.req_pool_indices.zero_();
    for (std::int64_t i = 0; i < live.batch_size; ++i) {
      batch_.seq_lens_cpu[i] = live.seq_lens_cpu[i];
      batch_.req_pool_indices_cpu[i] = live.req_pool_indices_cpu[i];
    }
    batch_.seq_lens.narrow(0, 0, live.batch_size).copy_(live.seq_lens);
    batch_.req_pool_indices.narrow(0, 0, live.batch_size).copy_(live.req_pool_indices);
    return batch_;
  }
  at::Tensor prepare_replay(ForwardBatch& live) override {
    stage(live); return {};
  }
  void prepare_capture() override {}
  void restore_replay(ForwardBatch& live, const at::Tensor&) override { stage(live); }
  at::Tensor forward() override {
    return backend_.forward(q_, {}, {}, layer_, batch_, false, &args_)
        .reshape({batch_.batch_size, -1});
  }
 private:
  void stage(const ForwardBatch& live) {
    q_.zero_(); args_.topk_indices.fill_(-1);
    args_.topk_indices.select(1, 0).zero_();
    q_.narrow(0, 0, live.batch_size).copy_(live.input_embeds);
    args_.topk_indices.narrow(0, 0, live.batch_size).copy_(live.input_ids);
  }
  DsaAttentionBackend& backend_;
  RadixAttention& layer_;
  ForwardBatch batch_;
  at::Tensor q_;
  DsaAttentionForwardArgs args_;
};
std::vector<const void*> addresses(const DsaAttentionMetadata& m) {
  std::vector<const void*> result;
  for (const auto& t : {m.expanded_seq_lens, m.cache_seqlens_int32,
       m.cu_seqlens_q, m.cu_seqlens_k, m.indexer.page_table_1,
       m.indexer.real_page_table, m.indexer.pooled_real_page_table,
       m.indexer.pooled_seq_lens, m.indexer.seq_lens_int32,
       m.indexer.pooled_context_lens, m.indexer.query_to_batch})
    result.push_back(t.const_data_ptr());
  return result;
}
}
int main(int argc, char** argv) {
  try {
    const auto* manifest = std::getenv("QVAC_GRID_TEST_DSA_MANIFEST");
    const auto* library = std::getenv("QVAC_GRID_TEST_DSA_FA3_LIBRARY");
    const auto* fixtures = std::getenv("QVAC_GRID_TEST_DSA_ATTENTION_FIXTURE");
    if (!manifest || !library || !fixtures) {
      std::cout << "QVAC_GRID_TEST_SKIPPED: DSA manifest, FA3 library and fixture required\n";
      return 77;
    }
    const c10::cuda::CUDAGuard guard(0);
    const at::Device device(at::kCUDA, 0);
    auto package = std::make_shared<AotKernelPackage>(KernelManifest::from_file(manifest),
        std::filesystem::path(manifest).parent_path());
    PackageKernels kernels(package, 0);
    auto ops = std::make_shared<FlashAttentionOps>(library);
    TorchCheckpoint fixture(fixtures);
    const bool prefill = argc == 2 && std::string(argv[1]) == "--prefill";
    int cases = 0;
    for (int c = 0; fixture.contains("case" + std::to_string(c) + ".meta"); ++c) {
      const auto p = "case" + std::to_string(c) + ".";
      auto meta = fixture.load(p + "meta", at::kCPU);
      const auto* m = meta.const_data_ptr<std::int64_t>();
      if (!prefill && m[1] != 1) continue;
      const auto length = m[0], heads = m[3], capacity = m[4], dim = m[5];
      const auto get = [&](const std::string& key) { return fixture.load(p + key, device); };
      DsaKvPoolDescriptor d;
      d.size = capacity; d.page_size = 256; d.kv_lora_rank = dim;
      d.index_head_dim = 128; d.index_kpool = 4; d.index_kpool_compress = true;
      d.layer_ids = {17}; d.max_running_requests = 2;
      DSATokenToKVPool pool(d, device);
      pool.get_key_buffer(17).copy_(get("cache"));
      RequestToTokenPool requests(2, capacity, device);
      std::vector<std::int32_t> locations(length);
      for (std::int64_t i = 0; i < length; ++i) locations[i] = d.page_size + i;
      for (int row : {1, 2}) requests.write(*requests.allocate_row(row), 0, locations);
      DsaAttentionBackend backend(pool, requests, kernels, ops, {m[2], heads, true, false});
      backend.init_cuda_graph_state(2, 2);
      RadixAttention layer(heads, dim, 1.0 / std::sqrt(dim), 1, 17, dim);
      if (prefill) {
        const auto queries = m[1], padded = queries + 3;
        ForwardBatch batch;
        BreakableCudaGraph graph({0});
        at::Tensor retained;
        int dense_calls = 0;
        for (int repeat = 0; repeat < 4; ++repeat) {
          const auto step = repeat % 2;
          const auto end = step ? std::max(queries, length - 1) : length;
          const auto row = step ? 2 : 1;
          ScheduleBatch sb; sb.forward_mode = ForwardMode::EXTEND;
          sb.req_pool_indices = {row}; sb.seq_lens = {end};
          sb.extend_seq_lens = std::vector<std::int32_t>{static_cast<std::int32_t>(queries)};
          sb.extend_prefix_lens = std::vector<std::int32_t>{static_cast<std::int32_t>(end - queries)};
          for (auto j = end - queries; j < end; ++j) {
            sb.input_ids.push_back(1); sb.out_cache_loc.push_back(d.page_size + j);
          }
          batch = ForwardBatch::init_new(sb, device);
          batch.prefill_cuda_graph_num_tokens = padded;
          backend.init_forward_metadata(batch);
          auto metadata = std::dynamic_pointer_cast<DsaAttentionMetadata>(backend.forward_metadata);
          require(metadata && !metadata->use_mha, "breakable DSA prefill selected dense attention");
          auto q = at::full({padded, heads, dim}, 7, get("q").options());
          q.narrow(0, 0, queries).copy_(get(step ? "q2" : "q"));
          auto topk = at::full({padded, 2051}, -1, get("topk").options());
          topk.narrow(0, 0, queries).copy_(get(step ? "topk2" : "topk"));
          // The saved latent writes equal the existing reference cache so
          // output remains comparable while cache destinations change.
          auto key = at::full({padded, 1, dim}, 7, q.options());
          key.narrow(0, 0, queries).copy_(pool.get_key_buffer(17)
              .index_select(0, batch.out_cache_loc.to(at::kLong)));
          const auto before = dense_calls;
          auto result = graph.run({q, topk, key}, [&](const auto& in) {
            ++dense_calls;
            auto projected = in[0] * 1;
            DsaAttentionForwardArgs args; args.topk_indices = in[1];
            auto out = backend.forward(projected, in[2], in[2], layer, batch, true, &args);
            return BreakableCudaGraph::Tensors{out * 1};
          })[0];
          if (repeat) require(dense_calls == before, "prefill replay ran captured dense host work");
          auto expected = get(step ? "output2" : "output");
          require(at::equal(result.narrow(0, 0, queries).contiguous().view(at::kByte),
              expected.contiguous().view(at::kByte)), "DSA breakable prefill differs from pinned FA3");
          require(result.slice(0, queries).count_nonzero().item<int>() == 0,
              "DSA breakable prefill did not zero padded attention output");
          require(at::equal(pool.get_key_buffer(17), get("cache")),
              "breakable attention wrote padded rows or stale cache destinations");
          if (!retained.defined()) retained = result.narrow(0, 0, queries).clone();
          require(at::equal(retained, get("output")), "later prefill replay changed retained output");
        }
        require(graph.replays() == 4, "missing prefill graph replay");
        ++cases; continue;
      }
      auto factory = [&](const DecodeGraphKey& key, c10::MempoolId_t handle) {
        return std::make_unique<CudaGraphBucket>(key, std::vector<int>{0}, handle,
            std::make_unique<AttentionModel>(key.batch_size, backend, layer, heads, dim));
      };
      CudaGraphRunner runner({1, 2}, at::cuda::graph_pool_handle(), factory, {0});
      const auto live = [&](int rows, int step) {
        ForwardBatch b;
        b.forward_mode = ForwardMode::DECODE; b.batch_size = rows;
        b.can_run_decode_cuda_graph = true;
        // First request reverses its request row on every replay.
        b.req_pool_indices_cpu = rows == 1 ? std::vector<std::int64_t>{step ? 2 : 1}
                                          : std::vector<std::int64_t>{2, 1};
        b.seq_lens_cpu.assign(rows, std::max<std::int64_t>(1, length - step));
        b.req_pool_indices = at::tensor(b.req_pool_indices_cpu, at::kLong).to(device);
        b.seq_lens = at::tensor(b.seq_lens_cpu, at::kLong).to(device);
        b.input_embeds = get(step ? "q2" : "q").repeat({rows, 1, 1});
        b.input_ids = get(step ? "topk2" : "topk").repeat({rows, 1});
        return b;
      };
      const auto check = [&](const at::Tensor& output, int rows, int step) {
        auto expected = get(step ? "output2" : "output").repeat({rows, 1, 1}).reshape({rows, -1});
        require(at::equal(output.contiguous().view(at::kByte), expected.contiguous().view(at::kByte)),
            "shared DSA decode graph differs from pinned FA3 reference");
      };
      // Consensus selects a padded bucket for the first, on-demand capture.
      auto b = live(1, 0); b.decode_cuda_graph_bucket_size = 2;
      check(runner.execute(b), 1, 0);
      auto stable = std::dynamic_pointer_cast<DsaAttentionMetadata>(backend.forward_metadata);
      const auto pointers = addresses(*stable);
      require(stable->expanded_seq_lens[1].item<int>() == 1 &&
          stable->indexer.page_table_1[1].count_nonzero().item<int>() == 0,
          "DSA graph padding must read request row zero at length one");
      b = live(2, 1); check(runner.execute_unplanned(b), 2, 1);
      require(backend.forward_metadata == stable && addresses(*stable) == pointers,
          "DSA graph replay replaced metadata storage");
      // Startup capture of another bucket, eager prefill/metadata interleave,
      // then a replay must restore the correct stable metadata object.
      runner.capture({ForwardMode::DECODE, 1, 1, 0});
      // init_cuda_graph_state: every bucket slices one full-context page-table
      // set, so graph metadata memory is the largest bucket's, not the sum.
      auto small = std::dynamic_pointer_cast<DsaAttentionMetadata>(backend.forward_metadata);
      require(small && small != stable &&
          small->indexer.page_table_1.const_data_ptr() == stable->indexer.page_table_1.const_data_ptr() &&
          small->indexer.real_page_table.const_data_ptr() == stable->indexer.real_page_table.const_data_ptr() &&
          small->indexer.pooled_real_page_table.const_data_ptr() ==
              stable->indexer.pooled_real_page_table.const_data_ptr(),
          "DSA graph buckets must share one page-table set");
      auto eager = live(1, 0); eager.can_run_decode_cuda_graph = false;
      backend.init_forward_metadata(eager);
      b = live(2, 0); check(runner.execute_unplanned(b), 2, 0);
      require(backend.forward_metadata == stable && addresses(*stable) == pointers,
          "switching eager/graph buckets lost captured metadata");
      runner.synchronize(); runner.invalidate();
      b = live(2, 1); check(runner.execute_unplanned(b), 2, 1);
      require(backend.forward_metadata == stable && addresses(*stable) == pointers,
          "DSA recapture invalidated existing metadata addresses");
      b = live(1, 0); check(runner.execute_unplanned(b), 1, 0);
      runner.synchronize();
      require(runner.state().capture_count == 4 && runner.state().replay_count == 5,
          "DSA shared graph lifecycle counters differ");
      ++cases;
    }
    require(cases > 0, "empty DSA attention fixture");
    std::cout << "PASS " << cases << (prefill
        ? " upstream-exact padded DSA breakable prefill graphs: live metadata/request/length/top-k/cache writes\n"
        : " upstream-exact DSA shared-runner lifecycles: padded on-demand/startup capture, replay, bucket/eager switching, invalidate/recapture\n");
    return 0;
  } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
