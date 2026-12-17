#include "qvac_grid/layers/attention/flashattention_backend.h"
#include "qvac_grid/layers/attention/attention_registry.h"
#include "qvac_grid/layers/radix_attention.h"
#include "qvac_grid/mem_cache/paged_sequence_allocator.h"
#include "qvac_grid/utils/json.h"
#include "qvac_grid/layers/attention/paged_attention_backend.h"
#include "qvac_grid/layers/attention/gated_full_attention.h"
#include "qvac_grid/utils/confidential_compute.h"
#include <ATen/cuda/CUDAGraph.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAFunctions.h>
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
using namespace qvac_grid;

namespace {
std::string values(at::Tensor t) {
  t = t.to(at::kCPU).to(at::kLong).contiguous().flatten();
  std::string result = "[";
  for (std::int64_t i = 0; i < t.numel(); ++i) {
    if (i) result += ",";
    result += std::to_string(t.data_ptr<std::int64_t>()[i]);
  }
  return result + "]";
}
at::Tensor read_tensor(const std::string& path, const std::vector<std::int64_t>& shape,
                       at::Device device) {
  auto t = at::empty(shape, at::TensorOptions().dtype(at::kBFloat16));
  std::ifstream stream(path, std::ios::binary);
  if (!stream.read(static_cast<char*>(t.data_ptr()), t.nbytes()))
    throw std::runtime_error("missing tensor input: " + path);
  return t.to(device);
}
}
int main(int argc, char** argv) {
  try {
    const bool gpu = argc == 2;
    const auto device = gpu ? at::Device(at::kCUDA, 0) : at::Device(at::kCPU);
    std::shared_ptr<AotKernelPackage> package;
    std::unique_ptr<PackageKernels> kernels;
    if (gpu) {
      const auto path = std::filesystem::path(argv[1]);
      auto manifest = KernelManifest::from_file(path);
      manifest.verify_all(path.parent_path());
      package = std::make_shared<AotKernelPackage>(std::move(manifest), path.parent_path());
      kernels = std::make_unique<PackageKernels>(package, 0);
    }
    std::string line;
    while (std::getline(std::cin, line)) {
      const auto j = json::parse(line);
      const auto lens = [&] { std::vector<std::int64_t> v; for (const auto& x : j.at("lengths").array()) v.push_back(x.integer()); return v; }();
      const auto qs = [&] { std::vector<std::int32_t> v; for (const auto& x : j.at("queries").array()) v.push_back(x.integer()); return v; }();
      const auto page = j.at("page_size").integer();
      const auto heads = j.at("heads").integer(), kv_heads = j.at("kv_heads").integer(), dim = j.at("head_dim").integer();
      const auto max_len = *std::max_element(lens.begin(), lens.end());
      const auto width = (max_len + page - 1) / page;
      const auto pages = width * lens.size() + 1;
      const bool fp8 = j.object().contains("fp8") && j.at("fp8").boolean();
      PagedAttentionKvPool pool(lens.size(), max_len, page, pages - 1, dim, device,
          fp8 ? at::kFloat8_e4m3fn : at::kBFloat16);
      const auto slot = pool.register_mha_layer(kv_heads);
      PagedSequenceAllocator allocator(pool);
      ScheduleBatch sb;
      sb.forward_mode = j.at("decode").boolean() ? ForwardMode::DECODE : ForwardMode::EXTEND;
      if (j.object().contains("mode")) {
        const auto mode = j.at("mode").string();
        if (mode == "verify") sb.forward_mode = ForwardMode::TARGET_VERIFY;
        else if (mode == "draft_extend") sb.forward_mode = ForwardMode::DRAFT_EXTEND_V2;
      }
      sb.seq_lens = lens; sb.extend_seq_lens = qs; sb.extend_prefix_lens.emplace();
      for (std::size_t r = 0; r < lens.size(); ++r) {
        sb.req_pool_indices.push_back(r);
        auto allocation = *allocator.allocate_external_sequence(r);
        std::vector<std::int32_t> loc;
        for (std::int64_t t = 0; t < lens[r]; ++t) loc.push_back((1 + r * width) * page + t);
        allocator.assign_locations(allocation, 0, loc);
        sb.extend_prefix_lens->push_back(lens[r] - qs[r]);
        for (auto t = lens[r] - qs[r]; t < lens[r]; ++t) {
          sb.out_cache_loc.push_back(loc[t]); sb.input_ids.push_back(1);
        }
      }
      sb.positions = std::vector<std::int64_t>(sb.input_ids.size(), 0);
      auto batch = ForwardBatch::init_new(sb, device);
      // Speculative forwards stage query geometry separately.
      batch.extend_seq_lens_cpu = qs;
      batch.extend_seq_lens = at::tensor(qs, at::kInt).to(device);
      auto m = FlashAttentionBackend::build_metadata(pool, batch);
      // Decode scheduling changes request order independently of pool rows.
      // Check that metadata follows the request ids on CPU as well as CUDA.
      auto reordered = batch;
      reordered.req_pool_indices = batch.req_pool_indices.flip({0});
      reordered.seq_lens = batch.seq_lens.flip({0});
      std::reverse(reordered.seq_lens_cpu.begin(), reordered.seq_lens_cpu.end());
      reordered.extend_seq_lens = batch.extend_seq_lens.flip({0});
      if (reordered.extend_seq_lens_cpu)
        std::reverse(reordered.extend_seq_lens_cpu->begin(), reordered.extend_seq_lens_cpu->end());
      auto reversed = FlashAttentionBackend::build_metadata(pool, reordered);
      if (!at::equal(reversed->page_table, m->page_table.flip({0})) ||
          !at::equal(reversed->cache_seqlens_int32, m->cache_seqlens_int32.flip({0})))
        throw std::runtime_error("FA3 metadata lost request row order");
      std::string out = "{\"lengths\":" + values(m->cache_seqlens_int32) +
          ",\"cu_q\":" + values(m->cu_seqlens_q) + ",\"cu_k\":" + values(m->cu_seqlens_k) +
          ",\"pages\":" + values(m->page_table) + ",\"page_shape\":[" +
          std::to_string(m->page_table.size(0)) + "," + std::to_string(m->page_table.size(1)) +
          "],\"max_q\":" + std::to_string(m->max_seq_len_q) + ",\"max_k\":" +
          std::to_string(m->max_seq_len_k) + "}";
      if (gpu) {
        c10::cuda::device_synchronize();
        const auto cuda_stream = c10::cuda::getStreamFromPool(false, 0);
        const c10::cuda::CUDAStreamGuard guard(cuda_stream);
        auto k = read_tensor(j.at("k").string(), {static_cast<std::int64_t>(pages * page), kv_heads, dim}, device);
        auto v = read_tensor(j.at("v").string(), k.sizes().vec(), device);
        const auto ks = fp8 ? j.at("k_scale").number() : 1.;
        const auto vs = fp8 ? j.at("v_scale").number() : 1.;
        pool.key_cache(slot).copy_(fp8 ? (k.to(at::kFloat) / ks).clamp(-448., 448.) : k);
        pool.value_cache(slot).copy_(fp8 ? (v.to(at::kFloat) / vs).clamp(-448., 448.) : v);
        auto q = read_tensor(j.at("q").string(), {batch.num_tokens(), heads, dim}, device);
        if (!kernels) throw std::runtime_error("GPU differential requires the assembled package manifest");
        AttentionBackendContext backend_context;
        KernelSelection selection;
        selection.architecture = package->manifest().architectures().front();
        selection.sm_target = package->manifest().target();
        selection.tensor_parallel_size = 24 / heads;
        const bool spec = j.object().contains("mode");
        // Draft workers share the target request pool, while their KV
        // storage is separate. An unused draft mapping must never be read.
        auto target_mapping = spec ? pool.state_to_token().clone() : at::Tensor{};
        if (spec) pool.state_to_token().zero_();
        backend_context.bind(FlashAttentionBackendParameters{*package, *kernels, selection,
            pool, {{0, slot}}, heads, kv_heads, j.at("deterministic").boolean(),
            (j.object().contains("softcap") ? j.at("softcap").number() : 0.0) > 0, target_mapping});
        auto backend_owner = attention_backend_registry().create("fa3", backend_context);
        auto& backend = *backend_owner;
        RadixAttention layer(heads, dim, 1.0 / std::sqrt(dim), kv_heads, 0);
        if (fp8) {
          layer.k_scale = at::full({}, ks, q.options().dtype(at::kFloat));
          layer.v_scale = at::full({}, vs, q.options().dtype(at::kFloat));
          layer.attn_type = AttentionType::ENCODER_ONLY;
        }
        layer.sliding_window_size = (j.object().contains("window") ? j.at("window").integer() : -1); layer.logit_cap = (j.object().contains("softcap") ? j.at("softcap").number() : 0.0);
        std::shared_ptr<PagedAttentionPlan> plan;
        if (spec) plan = backend.create_plan(true);
        bool pinned_metadata = false;
        // Speculative preparations alternate host indptrs with the sync-free
        // device-length path (eager, capture, replay and eager again), so
        // every output equality below also checks the two paths agree.
        bool device_metadata = false;
        const auto prepare = [&] {
          if (!spec) { backend.init_forward_metadata(batch); return; }
          device_metadata = !device_metadata;
          if (!device_metadata) {
            std::vector<std::int32_t> qo{0};
            for (std::size_t row = 0; row < lens.size(); ++row) qo.push_back(qo.back() + qs[row]);
            auto qo_host = at::tensor(qo, at::kInt);
            const auto requests = batch.req_pool_indices.to(at::kLong);
            init_speculative_device_attention_metadata(plan, qo_host, batch.seq_lens.to(at::kLong),
                batch.num_tokens(), batch.forward_mode, requests);
            qo_host.fill_(-1);
            const auto& metadata = static_cast<const FlashAttentionMetadata&>(*backend.forward_metadata);
            if (!at::equal(metadata.cache_seqlens_int32, batch.seq_lens.to(at::kInt)) ||
                metadata.max_seq_len_k != pool.max_context_length())
              throw std::runtime_error("FA3 device speculative metadata lost live lengths");
            for (std::size_t row = 0; row < lens.size(); ++row) {
              const auto live = batch.seq_lens_cpu[row];
              if (!at::equal(metadata.page_table[row].narrow(0, 0, live),
                             target_mapping[batch.req_pool_indices[row].item<std::int64_t>()].narrow(0, 0, live)))
                throw std::runtime_error("FA3 device speculative page table differs from req_to_token");
            }
            if (batch.forward_mode == ForwardMode::TARGET_VERIFY) {
              // Eager TARGET_VERIFY with a host length mirror: the table is
              // req_to_token[:, :max(seq_lens_cpu) + verify width].
              auto bounded_spec = std::make_shared<PagedAttentionSpecInput>();
              bounded_spec->plan = backend.create_plan(false);
              bounded_spec->qo = at::tensor(qo, at::kInt);
              bounded_spec->kv_lens = batch.seq_lens.to(at::kLong);
              bounded_spec->tokens = batch.num_tokens();
              bounded_spec->req_pool_indices = requests;
              ForwardBatch bounded;
              bounded.forward_mode = ForwardMode::TARGET_VERIFY;
              bounded.spec_info = bounded_spec;
              bounded.seq_lens_cpu.assign(lens.size(), 1);
              backend.init_forward_metadata(bounded);
              const auto max_q = *std::max_element(qs.begin(), qs.end());
              const auto& narrow = static_cast<const FlashAttentionMetadata&>(*backend.forward_metadata);
              if (narrow.max_seq_len_k != 1 + max_q ||
                  narrow.page_table.size(1) != std::min<std::int64_t>(1 + max_q, target_mapping.size(1)))
                throw std::runtime_error("FA3 eager verify ignored the host length bound");
              init_speculative_device_attention_metadata(plan, at::tensor(qo, at::kInt),
                  batch.seq_lens.to(at::kLong), batch.num_tokens(), batch.forward_mode, requests);
            }
            return;
          }
          std::vector<std::int32_t> qo{0}, kv{0};
          for (std::size_t row = 0; row < lens.size(); ++row) {
            qo.push_back(qo.back() + qs[row]);
            kv.push_back(kv.back() + batch.seq_lens_cpu[row]);
          }
          auto qo_host = at::tensor(qo, at::kInt);
          auto kv_host = at::tensor(kv, at::kInt);
          auto requests_host = batch.req_pool_indices.cpu();
          if (pinned_metadata && is_pin_memory_available(device)) {
            qo_host = qo_host.pin_memory();
            kv_host = kv_host.pin_memory();
            requests_host = requests_host.pin_memory();
          }
          pinned_metadata = !pinned_metadata;
          init_speculative_attention_metadata(plan, qo_host, kv_host,
              at::ones({batch.batch_size}, at::kInt),
              batch.num_tokens(), batch.forward_mode, requests_host);
          // Replay preparation enqueues uploads on this nondefault stream.
          // Its caller may immediately reuse/destroy the CPU inputs: metadata
          // must own snapshots until the asynchronous copies have finished.
          qo_host.fill_(-1);
          kv_host.fill_(-1);
          requests_host.fill_(-1);
        };
        prepare();
        const auto locations = batch.out_cache_loc.to(at::kLong);
        auto new_k = k.index_select(0, locations), new_v = v.index_select(0, locations);
        pool.key_cache(slot).view(at::kByte).index_fill_(0, locations, 0);
        pool.value_cache(slot).view(at::kByte).index_fill_(0, locations, 0);
        auto result = backend.forward(q, new_k, new_v, layer, batch, true).to(at::kCPU).contiguous();
        // attention_with_output supplies a graph-pinned buffer. FA3 must
        // write into it directly, including a view into padded storage.
        auto padded_output = at::full({q.size(0) + 3, heads * dim}, 42, q.options());
        batch.attn_output = padded_output.narrow(0, 0, q.size(0));
        auto supplied = backend.forward(q, {}, {}, layer, batch, false);
        if (supplied.data_ptr() != batch.attn_output.data_ptr() ||
            !at::equal(supplied.cpu(), result) ||
            !padded_output.narrow(0, q.size(0), 3).eq(42).all().item<bool>())
          throw std::runtime_error("FA3 did not preserve supplied output storage or padding");
        FullAttentionBatch full;
        full.out_cache_loc = batch.out_cache_loc;
        PagedAttentionForwardArgs args;
        args.batch = &full;
        args.key_cache = pool.key_cache(slot); args.value_cache = pool.value_cache(slot);
        args.output = at::full({q.size(0) + 3, heads, dim}, 42, q.options());
        // As in GatedFullAttention, the forward carries only its mode; the
        // backend already owns the metadata prepared by the model runner.
        ForwardBatch layer_batch;
        layer_batch.forward_mode = batch.forward_mode;
        pool.key_cache(slot).view(at::kByte).index_fill_(0, locations, 0);
        pool.value_cache(slot).view(at::kByte).index_fill_(0, locations, 0);
        auto bridged = backend.forward(q, new_k, new_v, layer, layer_batch, true, &args);
        if (bridged.data_ptr() != args.output.data_ptr() || !at::equal(bridged.cpu(), result) ||
            !args.output.narrow(0, q.size(0), 3)
                .eq(is_decode(batch.forward_mode) ? 42 : 0).all().item<bool>())
          throw std::runtime_error("FA3 shared layer bridge changed output or padded storage");
        // Qwen3.5 passes page-shaped views of the pool's flat storage.
        args.key_cache = args.key_cache.view({-1, page, kv_heads, dim});
        args.value_cache = args.value_cache.view_as(args.key_cache);
        auto paged_result = backend.forward(q, {}, {}, layer, layer_batch, false, &args);
        if (paged_result.data_ptr() != args.output.data_ptr() ||
            !at::equal(paged_result.cpu(), result))
          throw std::runtime_error("FA3 page-shaped layer KV views changed output");
        args.key_cache = args.key_cache.clone();
        bool rejected = false;
        try { (void)backend.forward(q, {}, {}, layer, layer_batch, false, &args); }
        catch (const std::invalid_argument&) { rejected = true; }
        if (!rejected) throw std::runtime_error("FA3 accepted a different layer KV pool");
        if (is_decode(batch.forward_mode) || spec) {
          backend.init_cuda_graph_state(batch.batch_size, batch.batch_size);
          const auto live_lengths = batch.seq_lens.clone();
          const auto live_lengths_cpu = batch.seq_lens_cpu;
          if (spec) prepare();
          else {
            batch.seq_lens.fill_(1);
            std::fill(batch.seq_lens_cpu.begin(), batch.seq_lens_cpu.end(), 1);
            backend.init_forward_metadata_out_graph(batch, true);
            backend.init_forward_metadata_in_graph(batch);
          }
          (void)backend.forward(q, {}, {}, layer, batch, false);
          cuda_stream.synchronize();
          at::cuda::CUDAGraph graph;
          graph.capture_begin(at::cuda::graph_pool_handle(), cudaStreamCaptureModeThreadLocal);
          if (!spec) backend.init_forward_metadata_in_graph(batch);
          auto captured = backend.forward(q, {}, {}, layer, batch, false);
          graph.capture_end();
          if (!spec) {
            batch.seq_lens.copy_(live_lengths);
            batch.seq_lens_cpu = live_lengths_cpu;
            batch.can_run_decode_cuda_graph = true;
            backend.init_forward_metadata_out_graph(batch, false);
          }
          graph.replay();
          cuda_stream.synchronize();
          if (captured.data_ptr() != batch.attn_output.data_ptr())
            throw std::runtime_error("FA3 capture replaced supplied output storage");
          if (!at::equal(captured.cpu(), result)) throw std::runtime_error("FA3 capture differs from eager");
          q.mul_(0.5);
          for (auto& length : batch.seq_lens_cpu) length = std::max<std::int64_t>(1, length - 1);
          batch.seq_lens.sub_(1).clamp_min_(1);
          // Serving can reorder request rows between replays while retaining
          // the graph bucket. Reorder lengths with the request ids so every
          // row remains within that request's mapped KV range.
          batch.req_pool_indices = batch.req_pool_indices.flip({0});
          batch.seq_lens = batch.seq_lens.flip({0});
          std::reverse(batch.seq_lens_cpu.begin(), batch.seq_lens_cpu.end());
          batch.can_run_decode_cuda_graph = true;
          auto graph_metadata = backend.forward_metadata;
          auto scheduler_storage = std::dynamic_pointer_cast<FlashAttentionMetadata>(graph_metadata)->scheduler_metadata;
          if (spec) prepare(); else backend.init_forward_metadata_out_graph(batch, false);
          if (!spec) {
            const auto& metadata = static_cast<const FlashAttentionMetadata&>(*backend.forward_metadata);
            if (backend.forward_metadata != graph_metadata ||
                metadata.scheduler_metadata.data_ptr() != scheduler_storage.data_ptr() ||
                metadata.max_seq_len_k != pool.max_context_length() ||
                !at::equal(metadata.cache_seqlens_int32, batch.seq_lens.to(at::kInt)))
              throw std::runtime_error("FA3 replay replaced graph metadata storage or lost live lengths");
            // The fused builder writes only live pages. Compare those against
            // the eager gather after changing lengths and request order.
            auto expected = FlashAttentionBackend::build_metadata(pool, batch);
            if (!at::equal(metadata.cu_seqlens_k, expected->cu_seqlens_k))
              throw std::runtime_error("FA3 replay cumulative KV lengths differ from eager");
            for (std::size_t row = 0; row < lens.size(); ++row) {
              const auto live = (batch.seq_lens_cpu[row] + page - 1) / page;
              if (!at::equal(metadata.page_table[row].narrow(0, 0, live),
                             expected->page_table[row].narrow(0, 0, live)))
                throw std::runtime_error("FA3 replay page table differs from eager live pages");
            }
          }
          graph.replay();
          auto replayed = captured.clone();
          batch.can_run_decode_cuda_graph = false;
          prepare();
          auto eager = backend.forward(q, {}, {}, layer, batch, false);
          cuda_stream.synchronize();
          if (!at::equal(replayed, eager)) throw std::runtime_error("FA3 replay differs after changing query, lengths and request rows");
        }
        std::ofstream stream(j.at("output").string(), std::ios::binary);
        stream.write(static_cast<const char*>(result.const_data_ptr()), result.nbytes());
      }
      std::cout << out << std::endl;
    }
    return 0;
  } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
