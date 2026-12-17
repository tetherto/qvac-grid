#include "qvac_grid/layers/attention/paged_attention_backend.h"
#include "qvac_grid/layers/attention/gdn_attn_backend.h"
#include "qvac_grid/layers/attention/attention_registry.h"
#include "qvac_grid/model_executor/forward_context.h"
// End-to-end greedy decoding of one request against SGLang outputs (a
// recorded probe JSON): chunked prefill, then decode steps, each token the
// argmax of the fp32 logits.
//   MODEL MANIFEST PROBE CASE [MAX_NEW_TOKENS (0: the probe's)]
//     [DECODE_CUDA_GRAPH_PLAN=1] [DECODE_CUDA_GRAPH=0] [TP_SIZE=1]
// DECODE_CUDA_GRAPH=1 captures the decode forward once as the serving runtime
// does (static inputs, capture-time dummy row, GatedDeltaNet's alt-stream
// input projections) and replays it for every step.
#include "../common/upstream_reference.h"
#include "qvac_grid/utils/json.h"
#include "qvac_grid/models/qwen3_5/qwen3_5_model.h"
#include "qvac_grid/model_executor/multi_device_cuda_graph.h"

#include <ATen/cuda/CUDAGraph.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>

#include <chrono>
#include <fstream>
#include <iostream>
#include <optional>
#include <sstream>

namespace {
at::Tensor i32(const std::vector<std::int32_t>& values, const at::Device& device) {
  return at::tensor(values, at::kInt).to(device);
}
}  // namespace

int main(int argc, char** argv) {
  if (argc < 5) {
    std::cerr << "usage: " << argv[0]
              << " MODEL MANIFEST PROBE CASE [MAX_NEW] [GRAPH_PLAN] [DECODE_GRAPH] [TP_SIZE]\n";
    return 2;
  }
  try {
    const at::Device device(at::kCUDA, 0);
    cudaSetDevice(0);
    const std::filesystem::path manifest_path(argv[2]);
    auto package = std::make_shared<qvac_grid::AotKernelPackage>(
        qvac_grid::KernelManifest::from_file(manifest_path), manifest_path.parent_path());
    qvac_grid::PackageKernels kernels(package, 0);
    const auto tp_size = argc > 8 ? std::stoll(argv[8]) : 1;
    if (tp_size <= 0) throw std::invalid_argument("TP_SIZE must be positive");
    std::vector<int> devices;
    for (int rank = 0; rank < tp_size; ++rank) devices.push_back(rank);
    qvac_grid::AutotuneTable tuning(kernels.data("tuning"), devices);
    const auto reference = qvac_grid::test::upstream_reference(argv[3], "probe-greedy.json", tuning);
    if (reference.path.empty()) {
      std::cout << "QVAC_GRID_TEST_SKIPPED: " << reference.missing << '\n';
      return 0;
    }
    const auto started = std::chrono::steady_clock::now();
    qvac_grid::Qwen3_5Model model(argv[1], package, tuning,
        qvac_grid::ParallelConfig::local_tensor_parallel(devices));
    std::cout << "load_seconds="
              << std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count()
              << '\n';

    std::ifstream in(reference.path);
    if (!in) throw std::runtime_error("cannot read " + reference.path.string());
    std::stringstream text;
    text << in.rdbuf();
    const auto probe = qvac_grid::json::parse(text.str());
    qvac_grid::test::require_autotune_source(probe, tuning);
    const qvac_grid::json::Value::Object* found = nullptr;
    for (const auto& c : probe.object().at("cases").array())
      if (c.object().at("name").string() == argv[4]) found = &c.object();
    if (!found) throw std::runtime_error(std::string("no probe case ") + argv[4]);
    std::vector<std::int64_t> prompt, expected;
    std::vector<double> expected_logprobs;
    if (const auto lp = found->find("output_token_logprobs");
        lp != found->end() && lp->second.is_array())
      for (const auto& entry : lp->second.array())
        expected_logprobs.push_back(entry.array().front().number());
    std::vector<double> logprobs;
    auto record_logprob = [&](const at::Tensor& row, std::int64_t token) {
      // Sampler: logprobs = log_softmax(logits.float()).
      logprobs.push_back(at::log_softmax(row, -1).select(-1, token).item<double>());
    };
    for (const auto& v : found->at("input_ids").array()) prompt.push_back(v.integer());
    for (const auto& v : found->at("output_ids").array()) expected.push_back(v.integer());
    const std::int64_t max_new = argc > 5 && std::atoll(argv[5]) > 0
                                     ? std::atoll(argv[5])
                                     : static_cast<std::int64_t>(expected.size());
    const bool graph_plan = argc > 6 ? std::atoi(argv[6]) != 0 : true;
    const bool decode_graph = argc > 7 && std::atoi(argv[7]) != 0;
    if (decode_graph && !graph_plan)
      throw std::invalid_argument("a decode CUDA graph needs the CUDA-graph FlashInfer plan");

    const std::int64_t total = static_cast<std::int64_t>(prompt.size()) + max_new + 1;
    auto kv_pools = model.allocate_kv_pools(total + 1, /*state_slots=*/8,
                                             /*max_context_length=*/total);
    // A small recurrent-state pool; the Triton kernels specialized on its
    // slot count compile at run time.
    auto pools = model.allocate_state_pools(8);
    std::optional<std::vector<std::shared_ptr<qvac_grid::MambaStatePool>>> eager_pools;
    if (argc > 10 && std::stoll(argv[10]) > 0)
      eager_pools.emplace(model.allocate_state_pools(8));
    const auto& config = model.local_config();
    qvac_grid::FlashInferPagedAttention prefill_attention(
        kernels, config.full_attention_module(model.fp8_kv_cache()), device, config.num_attention_heads,
        config.num_key_value_heads, config.head_dim, 1, false);
    qvac_grid::FlashInferPagedAttention decode_attention(
        kernels, config.full_attention_module(model.fp8_kv_cache()), device, config.num_attention_heads,
        config.num_key_value_heads, config.head_dim, 1, graph_plan);
    std::unique_ptr<qvac_grid::TritonPagedAttention> triton_prefill, triton_decode;
    if (argc > 9 && std::string(argv[9]) == "triton") {
      triton_prefill = std::make_unique<qvac_grid::TritonPagedAttention>(kernels,
          config.num_attention_heads, config.num_key_value_heads, config.head_dim);
      triton_decode = std::make_unique<qvac_grid::TritonPagedAttention>(kernels,
          config.num_attention_heads, config.num_key_value_heads, config.head_dim);
    }
    const qvac_grid::PagedAttentionGeometry geometry{config.full_attention_module(model.fp8_kv_cache()), device,
        config.num_attention_heads, config.num_key_value_heads, config.head_dim, 1};
    std::unique_ptr<qvac_grid::AttentionBackend> full_backend;
    if (triton_prefill)
      full_backend = std::make_unique<qvac_grid::TritonAttnBackend>(kernels, geometry);
    else
      full_backend = std::make_unique<qvac_grid::FlashInferAttnBackend>(kernels, geometry);
    qvac_grid::HybridLinearAttnBackend backend(std::move(full_backend),
        std::make_unique<qvac_grid::GDNAttnBackend>(), config.full_attention_layer_ids());
    qvac_grid::ForwardContextScope context(qvac_grid::ForwardContext{backend});
    const auto i64 = at::TensorOptions().device(device).dtype(at::kLong);
    at::Tensor positions = at::zeros({3, 8192}, i64);
    const at::Tensor slot = i32({1}, device);
    std::vector<std::int64_t> generated;
    std::int64_t done = 0;
    const std::int64_t chunk = 8192;  // chunked_prefill_size
    at::Tensor logits;
    cudaDeviceSynchronize();
    const auto prefill_started = std::chrono::steady_clock::now();
    while (done < static_cast<std::int64_t>(prompt.size())) {
      const std::int64_t n = std::min<std::int64_t>(chunk, static_cast<std::int64_t>(prompt.size()) - done);
      qvac_grid::Qwen3_5Batch batch;
      batch.input_ids = at::tensor(std::vector<std::int64_t>(prompt.begin() + done, prompt.begin() + done + n), at::kLong).to(device);
      positions.narrow(1, 0, n).copy_(at::arange(done, done + n, i64).expand({3, n}));
      auto& a = batch.attention;
      a.backend = &backend;
      a.num_tokens = n;
      a.positions = positions;
      a.out_cache_loc = at::arange(done + 1, done + n + 1, i64);
      a.qo_indptr = i32({0, static_cast<std::int32_t>(n)}, device);
      a.kv_indptr = i32({0, static_cast<std::int32_t>(done + n)}, device);
      a.kv_indices = at::arange(1, done + n + 1, i64).to(triton_prefill ? at::kLong : at::kInt);
      a.kv_last_page_len = i32({1}, device);
      a.flashinfer = &prefill_attention;
      if (triton_prefill) { triton_prefill->plan(a.qo_indptr.cpu(), a.kv_indptr.cpu(), false); a.triton = triton_prefill.get(); }
      prefill_attention.plan(a.qo_indptr.cpu(), a.kv_indptr.cpu(), a.kv_last_page_len.cpu(), n);
      batch.linear_attention = qvac_grid::GatedDeltaBatch::extend({n}, {done}, slot);
      batch.last_token_rows = at::full({1}, n - 1, i64);
      const auto piecewise_bucket = argc > 10 ? std::stoll(argv[10]) : 0;
      if (piecewise_bucket > 0) {
        batch.padded_tokens = (n + piecewise_bucket - 1) / piecewise_bucket * piecewise_bucket;
        batch.piecewise_graph = true;
        batch.attention.piecewise_graph = true;
        batch.linear_attention.piecewise_graph = true;
        positions.narrow(1, n, batch.padded_tokens - n).zero_();
      }
      at::Tensor eager_logits;
      if (eager_pools) {
        auto eager = batch;
        eager.piecewise_graph = false;
        eager.attention.piecewise_graph = false;
        eager.linear_attention.piecewise_graph = false;
        eager_logits = model.forward(eager, kv_pools, *eager_pools);
      }
      logits = model.forward(batch, kv_pools, pools);
      if (eager_pools) {
        const auto difference = (logits - eager_logits).abs().max().item<float>();
        std::cout << "piecewise_vs_eager_max_logit_diff=" << difference << '\n';
        if (difference != 0) throw std::runtime_error("piecewise prefill differs from eager at identical padding");
      }
      done += n;
    }
    generated.push_back(logits.argmax(-1).item<std::int64_t>());
    record_logprob(logits.select(0, 0), generated.back());
    cudaDeviceSynchronize();
    const double prefill_seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - prefill_started).count();
    // Decode graph: static inputs, captured on a dummy row (KV slot 0, no
    // recurrent state), then filled and replayed every step.
    const at::Tensor graph_input_ids = at::zeros({1}, i64);
    const at::Tensor graph_out_cache_loc = at::zeros({1}, i64);
    const at::Tensor graph_kv_indptr = i32({0, 1}, device);
    const at::Tensor graph_kv_indices = at::zeros({total + 1}, i64.dtype(triton_decode ? at::kLong : at::kInt));
    const at::Tensor graph_slot = i32({-1}, device);
    std::unique_ptr<qvac_grid::MultiDeviceCudaGraph> graph;
    at::Tensor graph_logits;
    auto graph_batch = [&] {
      qvac_grid::Qwen3_5Batch batch;
      batch.decode = true;
      batch.input_ids = graph_input_ids;
      auto& a = batch.attention;
      a.backend = &backend;
      a.decode = true;
      a.num_tokens = 1;
      a.positions = positions;
      a.out_cache_loc = graph_out_cache_loc;
      a.qo_indptr = i32({0, 1}, device);
      a.kv_indptr = graph_kv_indptr;
      a.kv_indices = graph_kv_indices;
      a.kv_last_page_len = i32({1}, device);
      a.flashinfer = &decode_attention;
      a.triton = triton_decode.get();
      batch.linear_attention = qvac_grid::GatedDeltaBatch::decode_step(graph_slot);
      batch.last_token_rows = at::zeros({1}, i64);
      return batch;
    };
    // The graph keeps pointers to these tensors: keep the batch alive.
    std::optional<qvac_grid::Qwen3_5Batch> captured;
    if (decode_graph) {
      positions.narrow(1, 0, 1).zero_();
      const auto host = at::TensorOptions().dtype(at::kInt);
      decode_attention.plan(at::tensor(std::vector<std::int32_t>{0, 1}, host),
                            at::tensor(std::vector<std::int32_t>{0, 1}, host),
                            at::ones({1}, host), 1);
      captured = graph_batch();
      if (triton_decode) triton_decode->plan(captured->attention.qo_indptr.cpu(),
                                            captured->attention.kv_indptr.cpu(), true);
      captured->linear_attention.alt_stream = c10::cuda::getStreamFromPool(false, device.index());
      model.prepare_batch(*captured);
      graph = std::make_unique<qvac_grid::MultiDeviceCudaGraph>(devices);
      const qvac_grid::ModelCaptureMode capture_mode;
      graph->capture([&] { return model.forward(*captured, kv_pools, pools); }, true);
      graph_logits = graph->output();
      std::cout << "graph_nodes=" << graph->node_count() << '\n';
      graph_slot.fill_(1);
    }
    const auto decode_started = std::chrono::steady_clock::now();
    while (static_cast<std::int64_t>(generated.size()) < max_new) {
      const std::int64_t position = static_cast<std::int64_t>(prompt.size() + generated.size()) - 1;
      qvac_grid::Qwen3_5Batch batch;
      batch.decode = true;
      batch.input_ids = at::full({1}, generated.back(), i64);
      positions.narrow(1, 0, 1).fill_(position);
      auto& a = batch.attention;
      a.backend = &backend;
      a.decode = true;
      a.num_tokens = 1;
      a.positions = positions;
      a.out_cache_loc = at::full({1}, position + 1, i64);
      a.qo_indptr = i32({0, 1}, device);
      a.kv_indptr = i32({0, static_cast<std::int32_t>(position + 1)}, device);
      a.kv_indices = at::arange(1, position + 2, i64).to(triton_decode ? at::kLong : at::kInt);
      a.kv_last_page_len = i32({1}, device);
      a.flashinfer = &decode_attention;
      if (triton_decode) { triton_decode->plan(a.qo_indptr.cpu(), a.kv_indptr.cpu(), true); a.triton = triton_decode.get(); }
      decode_attention.plan(a.qo_indptr.cpu(), a.kv_indptr.cpu(), a.kv_last_page_len.cpu(), 1);
      batch.linear_attention = qvac_grid::GatedDeltaBatch::decode_step(slot);
      batch.last_token_rows = at::zeros({1}, i64);
      at::Tensor step_logits;
      at::Tensor eager_step;
      if (eager_pools) eager_step = model.forward(batch, kv_pools, *eager_pools);
      if (decode_graph) {
        graph_input_ids.fill_(generated.back());
        graph_out_cache_loc.fill_(position + 1);
        graph_kv_indptr.copy_(a.kv_indptr);
        graph_kv_indices.narrow(0, 0, position + 1).copy_(a.kv_indices);
        model.prepare_batch(*captured);
        graph->replay();
        step_logits = graph_logits;
      } else {
        step_logits = model.forward(batch, kv_pools, pools);
      }
      if (eager_pools && !at::equal(step_logits, eager_step))
        throw std::runtime_error("decode replay differs from eager after padded prefill");
      generated.push_back(step_logits.argmax(-1).item<std::int64_t>());
      record_logprob(step_logits.select(0, 0), generated.back());
    }
    cudaDeviceSynchronize();
    const double decode_seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - decode_started).count();
    std::int64_t first_mismatch = -1;
    for (std::size_t i = 0; i < generated.size() && i < expected.size(); ++i)
      if (generated[i] != expected[i]) { first_mismatch = static_cast<std::int64_t>(i); break; }
    double max_logprob_diff = 0.0;
    std::int64_t logprob_exact = 0;
    for (std::size_t i = 0; i < logprobs.size() && i < expected_logprobs.size(); ++i) {
      const double diff = std::abs(logprobs[i] - expected_logprobs[i]);
      max_logprob_diff = std::max(max_logprob_diff, diff);
      logprob_exact += diff == 0.0;
    }
    std::cout << "logprob_exact=" << logprob_exact << "/" << std::min(logprobs.size(), expected_logprobs.size())
              << " max_logprob_diff=" << max_logprob_diff << '\n';
    std::cout << "case=" << argv[4] << " prompt=" << prompt.size() << " generated=" << generated.size()
              << " prefill_s=" << prefill_seconds << " decode_tok_s="
              << (generated.size() > 1 ? (generated.size() - 1) / decode_seconds : 0.0)
              << "\nfirst_mismatch=" << first_mismatch << "\ntokens:";
    for (std::size_t i = 0; i < std::min<std::size_t>(generated.size(), 16); ++i) std::cout << ' ' << generated[i];
    std::cout << "\nexpect:";
    for (std::size_t i = 0; i < std::min<std::size_t>(expected.size(), 16); ++i) std::cout << ' ' << expected[i];
    std::cout << "\nstatus=" << (first_mismatch < 0 ? "match" : "diverged") << '\n';
    if (eager_pools) {
      // The stored reference was captured without prefill padding. It is not
      // a reference for this computational shape. This test checks exact
      // native graph/eager logits for the entire sequence at identical shapes;
      // parity with the reference run's optimized path is qualified separately.
      std::cout << "padded_graph_vs_eager=exact upstream_padded_reference=not_checked\n";
      return 0;
    }
    return first_mismatch < 0 ? 0 : 3;
  } catch (const std::exception& error) {
    std::cerr << "qwen3_5_greedy_smoke: FAIL: " << error.what() << '\n';
    return 1;
  }
}
