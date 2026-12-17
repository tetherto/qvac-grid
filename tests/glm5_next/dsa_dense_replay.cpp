#include "qvac_grid/layers/attention/dsa_attention_backend.h"
#include "qvac_grid/layers/attention/dsa_indexer.h"
#include "qvac_grid/kernels/package_kernels.h"
#include "qvac_grid/layers/radix_attention.h"
#include "qvac_grid/kernels/topk_ops.h"
#include "qvac_grid/model_loader/torch_checkpoint.h"
#include <c10/cuda/CUDAGuard.h>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iostream>

using namespace qvac_grid;
namespace {
void exact(const at::Tensor& actual, const at::Tensor& expected, const std::string& name) {
  if (actual.sizes() != expected.sizes() || actual.scalar_type() != expected.scalar_type() ||
      !at::equal(actual.contiguous().reshape({-1}).view(at::kByte),
                 expected.contiguous().reshape({-1}).view(at::kByte)))
    throw std::runtime_error("pinned dense DSA differs: " + name);
}
}
int main() {
  try {
    const auto* manifest = std::getenv("QVAC_GRID_TEST_DSA_MANIFEST");
    const auto* library = std::getenv("QVAC_GRID_TEST_DSA_FA3_LIBRARY");
    const auto* dir = std::getenv("QVAC_GRID_TEST_DSA_DENSE_FIXTURE");
    if (!manifest || !library || !dir) {
      std::cout << "QVAC_GRID_TEST_SKIPPED: DSA manifest, FA3 library and dense fixture required\n"; return 77;
    }
    const c10::cuda::CUDAGuard guard(0);
    const at::Device device(at::kCUDA, 0);
    auto package = std::make_shared<AotKernelPackage>(KernelManifest::from_file(manifest), std::filesystem::path(manifest).parent_path());
    PackageKernels kernels(package, 0);
    auto ops = std::make_shared<FlashAttentionOps>(library);
    TorchCheckpoint fixture(dir);
    int count = 0, forwards = 0, rejected_shapes = 0;
    for (; fixture.contains("case" + std::to_string(count) + ".meta"); ++count) {
      const auto p = "case" + std::to_string(count) + ".";
      const auto get = [&](const std::string& name) { return fixture.load(p + name, device); };
      auto meta = fixture.load(p + "meta", at::kCPU);
      const auto* v = meta.const_data_ptr<std::int64_t>();
      const auto bs = v[0], heads = v[1], dim = v[2], value_dim = v[3], capacity = v[4];
      DsaKvPoolDescriptor d;
      d.size = bs * capacity; d.page_size = 256; d.kv_lora_rank = 512;
      d.index_kpool = 4; d.index_head_dim = 128; d.index_kpool_compress = true;
      d.max_running_requests = bs; d.layer_ids = {3};
      DSATokenToKVPool pool(d, device);
      pool.get_key_buffer(3).fill_(0.5);
      RequestToTokenPool requests(bs, capacity, device);
      requests.req_to_token().copy_(get("table"));
      ScheduleBatch sb; sb.forward_mode = ForwardMode::EXTEND;
      const auto lens = get("lengths").cpu(), qs = get("queries").cpu(), rows = get("rows").cpu();
      sb.extend_seq_lens = std::vector<std::int32_t>{}; sb.extend_prefix_lens = std::vector<std::int32_t>{};
      const auto table = get("table").cpu();
      for (std::int64_t i = 0; i < bs; ++i) {
        const auto n = lens[i].item<std::int32_t>(), q = qs[i].item<std::int32_t>();
        const auto row = rows[i].item<std::int64_t>();
        sb.seq_lens.push_back(n); sb.req_pool_indices.push_back(row);
        sb.extend_seq_lens->push_back(q); sb.extend_prefix_lens->push_back(n - q);
        for (auto j = n - q; j < n; ++j) {
          sb.input_ids.push_back(1); sb.out_cache_loc.push_back(table[row][j].item<std::int32_t>());
        }
      }
      auto batch = ForwardBatch::init_new(sb, device);
      batch.prefill_cuda_graph_num_tokens = v[8] ? batch.num_tokens() : 0;
      DsaAttentionOptions options{2048, heads, false, bool(v[7]), v[5], v[6]};
      DsaAttentionBackend backend(pool, requests, kernels, ops, options);
      backend.init_forward_metadata(batch);
      const auto* m = dynamic_cast<DsaAttentionMetadata*>(backend.forward_metadata.get());
      if (!m || m->use_mha != bool(v[9])) throw std::runtime_error("pinned DSA dense policy differs: " + p);
      if (m->use_mha) {
        exact(m->dense_cu_seqlens_q, get("cu_q"), p + "query lengths");
        exact(m->dense_cu_seqlens_k, get("cu_k"), p + "key lengths");
        const bool has_prefix = !std::equal(sb.seq_lens.begin(), sb.seq_lens.end(),
            sb.extend_seq_lens->begin());
        if (has_prefix)
          exact(m->mha_one_shot_kv_indices, get("indices"), p + "packed prefix/current locations");
        else if (m->mha_one_shot_kv_indices.defined())
          throw std::runtime_error("unprefixed dense prefill must retain live BF16 KV: " + p);
        if (count == 0 && fixture.contains(p + "live_output")) {
          ModelWeights weights;
          LinearOptions linear; linear.device = device; linear.kernels = &kernels;
          DsaIndexerOptions index_options{16, 8, 32, 128, 4, 128, false, 2048};
          DsaIndexerKPool indexer(weights, "indexer", index_options, linear, kernels);
          TopkV2Ops topk(*package, 0);
          const auto saved_index = pool.get_index_k_with_scale_buffer(3).clone();
          const auto saved_tail = pool.compress_tail_k(3).clone();
          const auto saved_score = pool.compress_tail_score(3).clone();
          // Retain the preceding extend metadata, just like an idle DP shard.
          // Missing Q and uninitialized weights prove the projection bypass.
          for (const bool idle : {false, true}) for (const auto rows : {0, 2})
            for (const bool return_indices : {false, true}) {
              auto skipped = batch;
              skipped.forward_mode = idle ? ForwardMode::IDLE : ForwardMode::EXTEND;
              if (!idle) skipped.seq_lens = batch.seq_lens.slice(0, 0, 0);
              const auto hidden = at::zeros({rows, 16}, batch.seq_lens.options().dtype(at::kBFloat16));
              exact(indexer.forward({}, hidden, 3, skipped, backend, pool, topk, return_indices),
                  at::full({rows, 2051}, -1, hidden.options().dtype(at::kInt)), "idle pooled indexer");
            }
          exact(pool.get_index_k_with_scale_buffer(3), saved_index, "idle index cache");
          exact(pool.compress_tail_k(3), saved_tail, "idle tail cache");
          exact(pool.compress_tail_score(3), saved_score, "idle tail scores");
        }
        RadixAttention layer(heads, dim, std::pow(dim, -0.5), heads, 3, value_dim);
        const auto kv = get("kv");
        auto k = kv.narrow(-1, 0, dim), value = kv.narrow(-1, dim, value_dim);
        if (v[10]) {
          bool rejected = false;
          try { (void)backend.forward(get("q"), k, value, layer, batch, false); }
          catch (const std::exception& error) { rejected = std::string(error.what()).find("If V headdim is different") != std::string::npos; }
          if (!rejected) throw std::runtime_error("upstream-rejected FA3 head widths accepted: " + p);
          ++rejected_shapes; continue;
        }
        const auto output = backend.forward(get("q"), k, value, layer, batch, false);
        if (fixture.contains(p + "live_output")) {
          // Varlen attention owns only cu_seqlens_q's rows; trailing physical
          // output storage is unspecified and is discarded after MLP
          // synchronization.
          const auto expected = get("live_output");
          if (output.size(0) != get("q").size(0))
            throw std::runtime_error("dense DSA dropped physical MLP rows: " + p);
          exact(output.narrow(0, 0, expected.size(0)), expected, p + "padded MHA live output");
        } else exact(output, get("output"), p + "MHA output");
        if (!at::equal(pool.get_key_buffer(3), at::full_like(pool.get_key_buffer(3), 0.5)))
          throw std::runtime_error("dense forward overwrote model-owned latent cache writes");
        bool rejected = false;
        try { (void)backend.forward(get("q"), k, value, layer, batch, true); }
        catch (const std::invalid_argument&) { rejected = true; }
        if (!rejected) throw std::runtime_error("expanded dense K/V accepted as latent KV");
        ++forwards;
      }
    }
    if (!count || !forwards) throw std::runtime_error("empty dense DSA fixture");
    std::cout << "PASS " << count << " pinned dense policy cases; " << forwards
              << " byte-exact SM90 causal FA3 MHA forwards and prefix/current mappings; "
              << rejected_shapes << " upstream-matching head-width rejections\n";
    return 0;
  } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
