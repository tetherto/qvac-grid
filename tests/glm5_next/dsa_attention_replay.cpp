#include "qvac_grid/layers/attention/dsa_attention_backend.h"
#include "qvac_grid/kernels/aot_kernel_package.h"
#include "qvac_grid/kernels/package_kernels.h"
#include "qvac_grid/layers/radix_attention.h"
#include "qvac_grid/model_loader/torch_checkpoint.h"
#include "qvac_grid/distributed/nccl_group.h"
#include <ATen/cuda/CUDAGraph.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAFunctions.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iostream>

using namespace qvac_grid;
int main() {
  try {
    const auto* manifest = std::getenv("QVAC_GRID_TEST_DSA_MANIFEST");
    const auto* library = std::getenv("QVAC_GRID_TEST_DSA_FA3_LIBRARY");
    const auto* fixture_dir = std::getenv("QVAC_GRID_TEST_DSA_ATTENTION_FIXTURE");
    if (!manifest || !fixture_dir || !library) {
      std::cout << "QVAC_GRID_TEST_SKIPPED: DSA manifest, FA3 library and fixture required\n"; return 77;
    }
    const bool distributed = std::getenv("QVAC_GRID_TEST_DSA_TP_WORLD") != nullptr;
    if (distributed && !std::getenv("QVAC_GRID_TP_RANK"))
      throw std::invalid_argument("DSA TP4 replay requires QVAC_GRID_TP_RANK");
    const int rank = distributed ? std::stoi(std::getenv("QVAC_GRID_TP_RANK")) : 0;
    const c10::cuda::CUDAGuard guard(rank);
    const at::Device device(at::kCUDA, rank);
    std::unique_ptr<NcclGroup> group;
    if (distributed) {
      group = std::make_unique<NcclGroup>(std::vector<int>{rank});
      if (group->world_size() != 4 || !group->process_rank_mode())
        throw std::invalid_argument("DSA TP4 replay requires a four-rank process group");
    }
    auto package = std::make_shared<AotKernelPackage>(KernelManifest::from_file(manifest),
        std::filesystem::path(manifest).parent_path());
    PackageKernels kernels(package, rank);
    auto ops = std::make_shared<FlashAttentionOps>(library);
    TorchCheckpoint fixture(fixture_dir);
    int count = 0;
    for (; fixture.contains("case" + std::to_string(count) + ".meta"); ++count) {
      const auto prefix = "case" + std::to_string(count) + ".";
      const auto meta = fixture.load(prefix + "meta", at::kCPU).contiguous();
      const auto* m = meta.const_data_ptr<std::int64_t>();
      const auto length = m[0], queries = m[1], topk = m[2], heads = m[3], capacity = m[4], dim = m[5];
      const auto get = [&](const std::string& name) { return fixture.load(prefix + name, device); };
      DsaKvPoolDescriptor d;
      d.size = capacity; d.page_size = 256; d.kv_lora_rank = dim;
      d.index_kpool = 4; d.index_head_dim = 128; d.index_kpool_compress = true;
      d.max_running_requests = 1; d.layer_ids = {17};
      DSATokenToKVPool pool(d, device);
      pool.get_key_buffer(17).copy_(get("cache"));
      RequestToTokenPool requests(1, capacity, device);
      const auto row = *requests.allocate_row(1);
      std::vector<std::int32_t> locations(length);
      for (std::int64_t i = 0; i < length; ++i) locations[i] = d.page_size + i;
      requests.write(row, 0, locations);
      ScheduleBatch sb;
      sb.forward_mode = queries == 1 ? ForwardMode::DECODE : ForwardMode::EXTEND;
      sb.seq_lens = {length}; sb.req_pool_indices = {1}; sb.extend_seq_lens = {static_cast<std::int32_t>(queries)};
      sb.extend_prefix_lens = std::vector<std::int32_t>{static_cast<std::int32_t>(length - queries)};
      for (auto t = length - queries; t < length; ++t) { sb.input_ids.push_back(1); sb.out_cache_loc.push_back(locations[t]); }
      auto batch = ForwardBatch::init_new(sb, device);
      AttentionBackendContext context;
      context.bind(DsaAttentionBackendParameters{pool, requests, kernels, ops,
          {topk, heads, true, false}, {}});
      auto backend = attention_backend_registry().create("dsa", context);
      RadixAttention layer(heads, dim, 1.0 / std::sqrt(dim), 1, 17, dim);
      auto q = get("q"); DsaAttentionForwardArgs args; args.topk_indices = get("topk");
      backend->init_forward_metadata(batch);
      if (!backend->get_indexer_metadata(17, batch)) throw std::runtime_error("DSA lost A1 indexer metadata");
      const auto check = [&](const at::Tensor& actual, const char* expected) {
        if (!at::equal(actual.contiguous().view(at::kByte), get(expected).contiguous().view(at::kByte)))
          throw std::runtime_error("DSA FA3 differs from pinned upstream: " + prefix + expected);
        if (group) {
          const auto gathered = group->all_gather(actual.contiguous().view({-1}));
          const auto reference = get(std::string("gathered_") + expected);
          if (!at::equal(gathered.reshape_as(reference).contiguous().view(at::kByte),
                        reference.contiguous().view(at::kByte)))
            throw std::runtime_error("DSA gathered rank outputs differ from pinned TP4: " + prefix + expected);
        }
      };
      const auto new_k = pool.get_key_buffer(17).index_select(0, batch.out_cache_loc.to(at::kLong));
      pool.get_key_buffer(17).index_fill_(0, batch.out_cache_loc.to(at::kLong), 0);
      check(backend->forward(q, new_k, new_k, layer, batch, true, &args), "output");
      if (queries == 1) {
        backend->init_cuda_graph_state(1, 1);
        backend->init_forward_metadata_out_graph(batch, true);
        c10::cuda::device_synchronize();
        const auto capture_stream = c10::cuda::getStreamFromPool(false, rank);
        const c10::cuda::CUDAStreamGuard capture_guard(capture_stream);
        at::cuda::CUDAGraph graph;
        graph.capture_begin(at::cuda::graph_pool_handle(), cudaStreamCaptureModeThreadLocal);
        auto captured = backend->forward(q, {}, {}, layer, batch, false, &args);
        graph.capture_end(); graph.replay(); check(captured, "output");
        const auto* metadata_ptr = static_cast<DsaAttentionMetadata*>(backend->forward_metadata.get());
        const auto* lengths_ptr = metadata_ptr->cache_seqlens_int32.const_data_ptr();
        q.copy_(get("q2")); args.topk_indices.copy_(get("topk2"));
        batch.seq_lens_cpu[0] = std::max<std::int64_t>(1, length - 1);
        batch.seq_lens.fill_(batch.seq_lens_cpu[0]); batch.can_run_decode_cuda_graph = true;
        backend->init_forward_metadata_out_graph(batch);
        if (backend->forward_metadata.get() != metadata_ptr || metadata_ptr->cache_seqlens_int32.const_data_ptr() != lengths_ptr)
          throw std::runtime_error("DSA replay replaced captured metadata storage");
        graph.replay(); check(captured, "output2"); capture_stream.synchronize();
      }
    }
    if (!count) throw std::runtime_error("empty DSA attention fixture");
    if (group) { group->barrier(); group->shutdown(); }
    std::cout << "PASS rank " << rank << ": " << count
              << " exact pooled NoPE FA3 forwards, A1 metadata and decode graph replay"
              << (distributed ? "; four distinct head shards and gathered upstream outputs\n" : "\n");
    return 0;
  } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
