#include "qvac_grid/layers/attention/dsa_indexer.h"
#include "qvac_grid/layers/attention/dsa_attention_backend.h"
#include "qvac_grid/models/glm5_next/glm5_next_weight_loader.h"
#include "qvac_grid/kernels/topk_ops.h"
#include "qvac_grid/model_executor/breakable_cuda_graph.h"
#include <ATen/Context.h>
#include <ATen/cuda/CUDAGraph.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <algorithm>
#include <cstdlib>
#include <iostream>
#include <set>

using namespace qvac_grid;
namespace {
void exact(const at::Tensor& actual, const at::Tensor& expected, const std::string& what) {
  if (actual.sizes() != expected.sizes() || actual.scalar_type() != expected.scalar_type() ||
      !at::equal(actual.contiguous().reshape({-1}).view(at::kByte), expected.contiguous().reshape({-1}).view(at::kByte)))
    throw std::runtime_error("pinned integrated indexer differs: " + what);
}
std::set<std::int32_t> membership(const at::Tensor& row, std::int64_t count) {
  const auto* p = row.const_data_ptr<std::int32_t>();
  return {p, p + count};
}
std::int64_t distance(const auto& a, const auto& b) {
  std::int64_t n = 0;
  for (auto x : a) n += !b.contains(x);
  return n;
}
}
int main(int argc, char** argv) {
  try {
    const auto* manifest = std::getenv("QVAC_GRID_TEST_DSA_MANIFEST");
    const auto* library = std::getenv("QVAC_GRID_TEST_DSA_FA3_LIBRARY");
    bool short_fixture = false, prefill_graph = false, seed_capture = false;
    for (int i = 1; i < argc; ++i) {
      const std::string arg = argv[i];
      if (arg == "--short") short_fixture = true;
      else if (arg == "--prefill-graph") prefill_graph = true;
      else if (arg == "--seed-capture") seed_capture = true;
      else throw std::invalid_argument("unknown indexer replay argument: " + arg);
    }
    const auto* dir = std::getenv(short_fixture ? "QVAC_GRID_TEST_DSA_INDEXER_SHORT_FIXTURE" : "QVAC_GRID_TEST_DSA_INDEXER_FORWARD_FIXTURE");
    if (!manifest || !dir || !library) {
      std::cout << "QVAC_GRID_TEST_SKIPPED: DSA manifest, FA3 library and indexer-forward fixture required\n"; return 77;
    }
    const c10::cuda::CUDAGuard guard(0);
    const at::Device device(at::kCUDA, 0);
    at::globalContext().setAllowTF32CuBLAS(false);
    auto package = std::make_shared<AotKernelPackage>(KernelManifest::from_file(manifest),
        std::filesystem::path(manifest).parent_path());
    PackageKernels kernels(package, 0);
    auto topk = std::make_shared<TopkV2Ops>(*package, 0);
    auto attention_ops = std::make_shared<FlashAttentionOps>(library);
    TorchCheckpoint fixture(dir);
    std::int64_t exact_rows = 0, spread_rows = 0, graph_cases = 0;
    int cases = 0;
    for (; fixture.contains("case" + std::to_string(cases) + ".meta"); ++cases) {
      const auto p = "case" + std::to_string(cases) + ".";
      const auto get = [&](const std::string& name) { return fixture.load(p + name, device); };
      auto meta = fixture.load(p + "meta", at::kCPU);
      const auto* v = meta.const_data_ptr<std::int64_t>();
      const bool decode = v[0];
      if (seed_capture && decode) continue;
      if (prefill_graph && decode) continue;
      // Rounded fixtures exercise the serving constructor's default; retain
      // explicit unrounded coverage for the optional scale_fmt=None path.
      DsaIndexerOptions o{v[2], v[3], v[1], 128, v[4], 128};
      if (!v[5]) o.round_scale = false;
      o.index_topk = v[6];
      const auto batch_size = v[7], capacity = v[8];
      ModelWeights weights;
      LinearOptions linear; linear.device = device; linear.kernels = &kernels;
      const std::string prefix = "model.layers.3.self_attn.indexer";
      DsaIndexerKPool indexer(weights, prefix, o, linear, kernels);
      glm5_next_load_weights(weights, [&](auto&& visit) {
        for (const auto& [name, param] : weights.parameters) {
          const auto suffix = name.substr(prefix.size() + 1);
          visit("model.language_model.layers.3.self_attn.indexer." + suffix,
              [&] { return get("weight." + suffix); });
        }
      }, 4, false);
      DsaKvPoolDescriptor d;
      d.size = v[9]; d.page_size = 64 * o.pool_size; d.kv_lora_rank = 512;
      d.index_head_dim = 128; d.index_kpool = o.pool_size; d.index_kpool_compress = true;
      d.max_running_requests = batch_size; d.tail_extra_slots = 5; d.layer_ids = {3};
      DSATokenToKVPool pool(d, device);
      RequestToTokenPool requests(batch_size, capacity, device);
      requests.req_to_token().copy_(get("req_table"));
      DsaAttentionBackend backend(pool, requests, kernels, attention_ops, {o.index_topk, 16, false, false}, topk);
      const auto make_batch = [&](int step) {
        const auto s = "step" + std::to_string(step) + ".";
        ScheduleBatch sb;
        sb.forward_mode = decode ? ForwardMode::DECODE : ForwardMode::EXTEND;
        auto lens = get(s + "lengths").to(at::kCPU), rows = get(s + "rows").to(at::kCPU);
        auto qs = get(s + "queries").to(at::kCPU);
        for (std::int64_t i = 0; i < batch_size; ++i) {
          const auto n = lens[i].item<std::int32_t>(), q = qs[i].item<std::int32_t>();
          sb.seq_lens.push_back(n); sb.req_pool_indices.push_back(rows[i].item<std::int64_t>());
          if (!sb.extend_seq_lens) sb.extend_seq_lens = std::vector<std::int32_t>{};
          if (!sb.extend_prefix_lens) sb.extend_prefix_lens = std::vector<std::int32_t>{};
          sb.extend_seq_lens->push_back(q); sb.extend_prefix_lens->push_back(n - q);
        }
        const auto loc = get(s + "cache_loc").to(at::kCPU);
        for (std::int64_t i = 0; i < loc.numel(); ++i) {
          sb.input_ids.push_back(1); sb.out_cache_loc.push_back(loc[i].item<std::int64_t>());
        }
        return ForwardBatch::init_new(sb, device);
      };
      auto batch = make_batch(0);
      auto x = get("step0.x"), q = get("step0.q_lora");
      const auto reset = [&](int step) {
        const auto s = "step" + std::to_string(step) + ".";
        pool.get_index_k_with_scale_buffer(3).copy_(get(s + "initial_index"));
        pool.compress_tail_k(3).copy_(get(s + "initial_k"));
        pool.compress_tail_score(3).copy_(get(s + "initial_score"));
      };
      const auto check = [&](const at::Tensor& output, int step) {
        const auto s = "step" + std::to_string(step) + ".";
        for (const auto& [name, value] : std::vector<std::pair<std::string, at::Tensor>>{
            {"index", pool.get_index_k_with_scale_buffer(3)}, {"tail_k", pool.compress_tail_k(3)},
            {"tail_score", pool.compress_tail_score(3)}}) exact(value, get(s + name), p + s + name);
        auto* m = dynamic_cast<DsaIndexerMetadata*>(backend.get_indexer_metadata(3, batch));
        exact(m->expanded_seq_lens, get(s + "expanded"), p + s + "expanded");
        const auto check_pages = [&](const at::Tensor& actual, const at::Tensor& expected,
            std::int64_t span, const std::string& name) {
          if (!decode) { exact(actual, expected.narrow(1, 0, actual.size(1)), name); return; }
          // The bounded-scan graph refresh writes live prefixes only.
          // Poisoned inactive entries below must never affect cache or top-k
          // results.
          for (std::int64_t row = 0; row < actual.size(0); ++row) {
            const auto live = (batch.seq_lens_cpu[row] + span - 1) / span;
            exact(actual[row].narrow(0, 0, live), expected[row].narrow(0, 0, live), name);
          }
        };
        check_pages(m->real_page_table, get(s + "physical"), d.index_page_size(), p + s + "physical");
        check_pages(m->pooled_real_page_table, get(s + "pooled"), d.index_page_size() * o.pool_size, p + s + "pooled");
        exact(m->pooled_seq_lens, get(s + "pooled_lens"), p + s + "pooled lengths");
        if (decode) exact(m->pooled_schedule, get(s + "schedule"), p + s + "schedule");
        else if (fixture.contains(p + s + "ragged_key")) {
          exact(m->ragged_key, get(s + "ragged_key"), p + s + "ragged keys");
          exact(m->ragged_scale, get(s + "ragged_scale"), p + s + "ragged scales");
        }
        auto actual = output.cpu(), lengths = get(s + "expanded").cpu();
        std::vector<at::Tensor> references;
        for (int r = 0; fixture.contains(p + s + "ref" + std::to_string(r)); ++r)
          references.push_back(get(s + "ref" + std::to_string(r)).cpu());
        if (references.size() < 5 || actual.sizes() != references.front().sizes() || actual.scalar_type() != at::kInt)
          throw std::runtime_error("invalid integrated indexer reference/results");
        for (std::int64_t row = 0; row < actual.size(0); ++row) {
          const auto history = std::min(o.index_topk, lengths[row].item<std::int32_t>() / o.pool_size * o.pool_size);
          if ((!decode && *std::max_element(batch.seq_lens_cpu.begin(), batch.seq_lens_cpu.end()) <= o.index_topk) || history < o.index_topk || lengths[row].item<std::int32_t>() / o.pool_size == o.index_topk / o.pool_size) {
            exact(actual[row], references.front()[row], p + s + "deterministic row"); ++exact_rows; continue;
          }
          auto selected = membership(actual[row], history);
          if (selected.size() != history || selected.contains(-1))
            throw std::runtime_error("integrated indexer returned duplicate/invalid history tokens");
          std::vector<std::set<std::int32_t>> refs;
          for (const auto& ref : references) refs.push_back(membership(ref[row], history));
          std::int64_t bound = 0;
          for (const auto& a : refs) for (const auto& b : refs) bound = std::max(bound, distance(a, b));
          for (std::size_t r = 0; r < refs.size(); ++r) {
            if (distance(selected, refs[r]) > bound)
              throw std::runtime_error("integrated indexer membership exceeds upstream spread: " + p + s + "row=" + std::to_string(row));
            exact(actual[row].slice(0, history), references[r][row].slice(0, history), p + s + "tail/padding");
          }
          ++spread_rows;
        }
      };
      if (seed_capture) {
        for (int step = 0; step < 2; ++step) {
          batch = make_batch(step);
          backend.init_forward_metadata(batch); reset(step);
          auto spec = std::make_shared<DsaSpecInput>();
          spec->dsa_seed_topk_capture = at::empty(
              {batch.num_tokens(), o.index_topk + o.pool_size - 1}, x.options().dtype(at::kInt));
          batch.spec_info = spec;
          const auto s = "step" + std::to_string(step) + ".";
          // MHA consumes no top-k result, but the next MTP round needs it.
          if (indexer.forward(get(s + "q_lora"), get(s + "x"), 3,
                  batch, backend, pool, *topk, false).defined())
            throw std::runtime_error("seed-only indexer returned attention indices");
          check(spec->dsa_seed_topk_capture, step);
          spec->dsa_seed_topk_select = batch.extend_seq_lens.to(at::kLong).cumsum(0) - 1;
          spec->dsa_seed_topk_capture = at::empty(
              {batch_size, o.index_topk + o.pool_size - 1}, x.options().dtype(at::kInt));
          reset(step);
          auto output = indexer.forward(get(s + "q_lora"), get(s + "x"), 3,
              batch, backend, pool, *topk);
          exact(spec->dsa_seed_topk_capture,
              output.index_select(0, spec->dsa_seed_topk_select), "last-per-request MTP seeds");
          if (*std::max_element(batch.seq_lens_cpu.begin(), batch.seq_lens_cpu.end()) <= o.index_topk) {
            auto expected = spec->dsa_seed_topk_capture.clone();
            spec->dsa_seed_topk_capture.fill_(-1); reset(step);
            if (indexer.forward({}, get(s + "x"), 3, batch, backend, pool, *topk, false).defined())
              throw std::runtime_error("selected seed-only indexer returned attention indices");
            exact(spec->dsa_seed_topk_capture, expected, "selected MHA seeds without query projection");
          }
        }
        continue;
      }
      if (prefill_graph) {
        // One token bucket serves different live request rows, prefixes and
        // query counts. Retained callbacks must read batch, never captured
        // request plans. Padded inputs are deliberately nonzero.
        BreakableCudaGraph graph({0});
        const auto next = make_batch(1);
        const auto padded = std::max(batch.num_tokens(), next.num_tokens()) + 7;
        auto x_pad = at::full({padded, o.hidden_size}, 7, x.options());
        auto q_pad = at::full({padded, o.q_lora_rank}, 7, q.options());
        int dense_calls = 0, active_step = 0;
        for (int repeat = 0; repeat < 8; ++repeat) {
          const auto step = repeat % 2;
          active_step = step;
          batch = make_batch(step); batch.prefill_cuda_graph_num_tokens = padded;
          backend.init_forward_metadata(batch); reset(step);
          x_pad.narrow(0, 0, batch.num_tokens()).copy_(get("step" + std::to_string(step) + ".x"));
          q_pad.narrow(0, 0, batch.num_tokens()).copy_(get("step" + std::to_string(step) + ".q_lora"));
          if (repeat >= 4) {
            // DP MLP synchronization pads the physical extend count while
            // backend metadata and extend_seq_lens_cpu retain live rows.
            batch.extend_num_tokens = padded;
            batch.positions = at::cat({batch.positions,
                at::zeros({padded - batch.positions.numel()}, batch.positions.options())});
          }
          const auto before = dense_calls;
          auto output = graph.run({x_pad, q_pad}, [&](const auto& in) {
            ++dense_calls;
            (void)BreakableCudaGraph::eager({}, [&](const auto&) {
              reset(active_step); return BreakableCudaGraph::Tensors{};
            });
            auto selected = indexer.forward(in[1], in[0], 3, batch, backend, pool, *topk);
            return BreakableCudaGraph::Tensors{selected.clone()};
          })[0];
          if (repeat && dense_calls != before)
            throw std::runtime_error("prefill replay recaptured padded dense work");
          check(output.narrow(0, 0, batch.num_tokens()), step);
          exact(output.slice(0, batch.num_tokens()), at::full_like(output.slice(0, batch.num_tokens()), -1),
              "breakable top-k padding");
          // Cache-only forwards use the same eager bridge with a zero-row
          // output and must leave every recorded index/tail byte unchanged.
        }
        BreakableCudaGraph cache_only({0});
        for (int step = 0; step < 2; ++step) {
          active_step = step;
          batch = make_batch(step); batch.prefill_cuda_graph_num_tokens = padded;
          backend.init_forward_metadata(batch); reset(step);
          x_pad.narrow(0, 0, batch.num_tokens()).copy_(get("step" + std::to_string(step) + ".x"));
          q_pad.narrow(0, 0, batch.num_tokens()).copy_(get("step" + std::to_string(step) + ".q_lora"));
          (void)cache_only.run({x_pad, q_pad}, [&](const auto& in) {
            (void)BreakableCudaGraph::eager({}, [&](const auto&) {
              reset(active_step); return BreakableCudaGraph::Tensors{};
            });
            if (indexer.forward(in[1], in[0], 3, batch, backend, pool, *topk, false).defined())
              throw std::runtime_error("breakable cache-only indexer returned indices");
            return BreakableCudaGraph::Tensors{in[0] + 1};
          });
          const auto s = "step" + std::to_string(step) + ".";
          exact(pool.get_index_k_with_scale_buffer(3), get(s + "index"), "breakable cache-only index");
          exact(pool.compress_tail_k(3), get(s + "tail_k"), "breakable cache-only tail keys");
          exact(pool.compress_tail_score(3), get(s + "tail_score"), "breakable cache-only tail scores");
        }
        ++graph_cases;
        continue;
      }
      backend.init_forward_metadata(batch); reset(0);
      const bool short_extend = !decode && *std::max_element(batch.seq_lens_cpu.begin(), batch.seq_lens_cpu.end()) <= o.index_topk;
      // A short extend never reads q_lora. An absent query catches an
      // accidental query projection/quantization even if outputs would agree.
      check(indexer.forward(short_extend ? at::Tensor() : q, x, 3, batch, backend, pool, *topk), 0);
      if (short_extend) {
        reset(0);
        if (indexer.forward({}, x, 3, batch, backend, pool, *topk, false).defined())
          throw std::runtime_error("cache-only short indexer returned indices");
        exact(pool.get_index_k_with_scale_buffer(3), get("step0.index"), "cache-only index");
        exact(pool.compress_tail_k(3), get("step0.tail_k"), "cache-only tail keys");
        exact(pool.compress_tail_score(3), get("step0.tail_score"), "cache-only tail scores");
      }
      if (decode) {
        backend.init_cuda_graph_state(batch_size, batch_size);
        backend.init_forward_metadata_out_graph(batch, true);
        // Graph buckets use full-context tables, so warm that distinct
        // Triton specialization before capture as the runner does.
        reset(0); check(indexer.forward(q, x, 3, batch, backend, pool, *topk), 0);
        auto* m = static_cast<DsaIndexerMetadata*>(backend.get_indexer_metadata(3, batch));
        std::vector<const void*> addresses;
        for (const auto& t : {m->pooled_schedule, m->pooled_topk_plan, m->pooled_context_lens,
            m->page_table_1, m->real_page_table, m->pooled_real_page_table, m->expanded_seq_lens})
          addresses.push_back(t.const_data_ptr());
        const c10::cuda::CUDAStreamGuard stream(c10::cuda::getStreamFromPool(false, 0));
        cudaDeviceSynchronize();
        at::cuda::CUDAGraph graph;
        graph.capture_begin(at::cuda::graph_pool_handle(), cudaStreamCaptureModeThreadLocal);
        auto result = indexer.forward(q, x, 3, batch, backend, pool, *topk);
        graph.capture_end(); reset(0); graph.replay(); check(result, 0);
        auto next = make_batch(1);
        batch.seq_lens_cpu = next.seq_lens_cpu; batch.req_pool_indices_cpu = next.req_pool_indices_cpu;
        batch.seq_lens.copy_(next.seq_lens); batch.req_pool_indices.copy_(next.req_pool_indices);
        batch.positions.copy_(next.positions); batch.out_cache_loc.copy_(next.out_cache_loc);
        q.copy_(get("step1.q_lora")); x.copy_(get("step1.x"));
        batch.can_run_decode_cuda_graph = true;
        m->real_page_table.fill_(-1); m->pooled_real_page_table.fill_(-1);
        backend.init_forward_metadata_out_graph(batch);
        m = static_cast<DsaIndexerMetadata*>(backend.get_indexer_metadata(3, batch));
        std::size_t i = 0;
        for (const auto& t : {m->pooled_schedule, m->pooled_topk_plan, m->pooled_context_lens,
            m->page_table_1, m->real_page_table, m->pooled_real_page_table, m->expanded_seq_lens})
          if (t.const_data_ptr() != addresses[i++]) throw std::runtime_error("indexer graph metadata address changed");
        reset(1); graph.replay(); check(result, 1); ++graph_cases;
      } else {
        const auto* previous = static_cast<DsaIndexerMetadata*>(backend.get_indexer_metadata(3, batch));
        const auto* key_address = previous->ragged_key.const_data_ptr();
        const auto* scale_address = previous->ragged_scale.const_data_ptr();
        batch = make_batch(1); backend.init_forward_metadata(batch); reset(1);
        const auto* next = static_cast<DsaIndexerMetadata*>(backend.get_indexer_metadata(3, batch));
        if (next->ragged_key.const_data_ptr() != key_address || next->ragged_scale.const_data_ptr() != scale_address)
          throw std::runtime_error("DSA replaced reusable ragged scratch for a smaller/equal plan");
        check(indexer.forward(get("step1.q_lora"), get("step1.x"), 3, batch, backend, pool, *topk), 1);
      }
      std::cout << p << "exact index/tail/metadata; top-k within pinned spread\n";
    }
    if (!cases) throw std::runtime_error("empty integrated indexer fixture");
    std::cout << "PASS " << cases << " fixture cases; " << graph_cases
              << (prefill_graph ? " padded live-plan prefill graphs; " : " changed-length/request/input decode graphs; ") << exact_rows << " exact rows, "
              << spread_rows << " rows within upstream selection spread\n";
    return 0;
  } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
