// GLM-5 / DeepSeek-V3.2 DSA (unpooled index keys, RoPE MLA) at GLM-5.3 TP4
// shapes against ATen references: TRT-LLM sparse MLA decode on the raw FP8
// pool with fused RoPE quantization and the RoPE KV writer, and the V3.2
// indexer's fused K store / Q quantization / paged (decode) and ragged
// (prefill) MQA logits with their top-k transforms.
//
//   dsa_v32_kernels_test MANIFEST DEVICE
//
// MANIFEST is an sm10x package with the glm_moe_dsa kernels
// (kernels/specs packages "glm_moe_dsa"); the test skips without one.
#include "qvac_grid/layers/attention/dsa_attention_backend.h"
#include "qvac_grid/layers/attention/dsa_indexer.h"
#include "qvac_grid/layers/attention/dsa_indexer_kernels.h"
#include "qvac_grid/layers/attention/dsa_layer_pattern.h"
#include "qvac_grid/kernels/aot_kernel_package.h"
#include "qvac_grid/kernels/package_kernels.h"
#include "qvac_grid/layers/radix_attention.h"
#include "qvac_grid/kernels/topk_ops.h"
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <set>

using namespace qvac_grid;
namespace {
constexpr std::int64_t kPage = 64, kLatent = 512, kRope = 64, kHeads = 16;  // GLM-5.3 TP4
constexpr std::int64_t kIndexHeads = 32, kIndexDim = 128, kTopk = 2048;
constexpr double kRopeTheta = 8e6;

void require(bool ok, const std::string& what) {
  if (!ok) throw std::runtime_error(what);
}
// rotary_embedding cos_sin_cache: [positions, rotary_dim], cos then sin.
at::Tensor cos_sin_cache(std::int64_t positions, at::Device device) {
  auto inv = 1.0 / at::pow(at::full({kRope / 2}, kRopeTheta, at::kDouble),
      at::arange(0, kRope, 2, at::kDouble) / kRope);
  auto freqs = at::outer(at::arange(positions, at::kDouble), inv);
  return at::cat({freqs.cos(), freqs.sin()}, -1).to(at::kFloat).to(device);
}
// Interleaved (rope_interleave / not is_neox) rotation of the leading 64 dims.
at::Tensor rope_ref(const at::Tensor& x, const at::Tensor& positions, const at::Tensor& cache) {
  auto f = x.to(at::kFloat);
  auto cs = cache.index_select(0, positions.to(at::kLong));
  std::vector<std::int64_t> shape(f.dim(), 1);
  shape[0] = f.size(0); shape.back() = kRope / 2;
  auto cos = cs.narrow(1, 0, kRope / 2).reshape(shape), sin = cs.narrow(1, kRope / 2, kRope / 2).reshape(shape);
  auto r = f.narrow(-1, 0, kRope);
  auto even = r.slice(-1, 0, kRope, 2), odd = r.slice(-1, 1, kRope, 2);
  auto out = at::stack({even * cos - odd * sin, odd * cos + even * sin}, -1).flatten(-2);
  return f.size(-1) == kRope ? out : at::cat({out, f.narrow(-1, kRope, f.size(-1) - kRope)}, -1);
}
double rel_l2(const at::Tensor& a, const at::Tensor& b) {
  auto d = (a.to(at::kDouble) - b.to(at::kDouble)).norm().item<double>();
  return d / std::max(b.to(at::kDouble).norm().item<double>(), 1e-30);
}

// Requests laid out page-aligned after the padding page; page_table_1 rows.
struct Layout {
  std::vector<std::int64_t> lens, base;
  std::int64_t size = 0, max_len = 0;
  explicit Layout(std::vector<std::int64_t> l) : lens(std::move(l)) {
    std::int64_t next = kPage;
    for (auto n : lens) {
      base.push_back(next);
      next += (n + kPage - 1) / kPage * kPage;
      max_len = std::max(max_len, n);
    }
    size = next - kPage;
  }
  at::Tensor slots(std::size_t r, std::int64_t from, std::int64_t to, at::Device d) const {
    return at::arange(base[r] + from, base[r] + to, at::TensorOptions().dtype(at::kLong).device(d));
  }
};
DsaKvPoolDescriptor descriptor(const Layout& layout, at::ScalarType dtype, std::int64_t requests) {
  DsaKvPoolDescriptor d;
  d.size = layout.size; d.page_size = kPage; d.kv_lora_rank = kLatent; d.qk_rope_head_dim = kRope;
  d.index_head_dim = kIndexDim; d.index_kpool = 1; d.index_kpool_compress = false;
  d.max_running_requests = requests; d.dtype = dtype; d.layer_ids = {3};
  return d;
}
void fill_requests(RequestToTokenPool& requests, const Layout& layout, at::Device device) {
  for (std::size_t r = 0; r < layout.lens.size(); ++r)
    requests.req_to_token()[r + 1].narrow(0, 0, layout.lens[r]).copy_(
        layout.slots(r, 0, layout.lens[r], device).to(at::kInt));
}
ForwardBatch batch_for(const Layout& layout, at::Device device, const std::vector<std::int64_t>& q_lens) {
  ForwardBatch b;
  const auto n = static_cast<std::int64_t>(layout.lens.size());
  b.batch_size = n;
  b.seq_lens_cpu = layout.lens;
  b.req_pool_indices_cpu.resize(n);
  std::iota(b.req_pool_indices_cpu.begin(), b.req_pool_indices_cpu.end(), 1);
  b.seq_lens = at::tensor(layout.lens, at::kLong).to(device);
  b.req_pool_indices = at::tensor(b.req_pool_indices_cpu, at::kLong).to(device);
  b.seq_lens_sum = std::accumulate(layout.lens.begin(), layout.lens.end(), std::int64_t{0});
  std::vector<at::Tensor> loc, pos;
  for (std::int64_t r = 0; r < n; ++r) {
    loc.push_back(layout.slots(r, layout.lens[r] - q_lens[r], layout.lens[r], device));
    pos.push_back(at::arange(layout.lens[r] - q_lens[r], layout.lens[r],
        at::TensorOptions().dtype(at::kLong).device(device)));
  }
  b.out_cache_loc = at::cat(loc);
  b.positions = at::cat(pos);
  return b;
}

// ---- A: TRT-LLM sparse MLA decode on the raw FP8 RoPE pool ----
void decode_attention(const PackageKernels& kernels, at::Device device) {
  const Layout layout({37, 2048, 2049, 6000});
  const auto n = static_cast<std::int64_t>(layout.lens.size());
  DSATokenToKVPool pool(descriptor(layout, at::kFloat8_e4m3fn, n), device);
  RequestToTokenPool requests(n, 8192, device);
  fill_requests(requests, layout, device);
  auto cache = pool.get_key_buffer(3);
  // Prefix rows: random latent/RoPE values already in the pool's FP8 storage.
  cache.view({-1, kLatent + kRope}).copy_(
      (at::randn({cache.size(0), kLatent + kRope}, at::TensorOptions().device(device)) * 0.5)
          .to(at::kFloat8_e4m3fn));
  auto b = batch_for(layout, device, std::vector<std::int64_t>(n, 1));
  b.forward_mode = ForwardMode::DECODE;
  DsaAttentionOptions options;
  options.index_topk = kTopk; options.local_heads = kHeads; options.use_gdc = true;
  options.supports_mha_one_shot = false; options.sparse_backend = options.dense_backend = "trtllm";
  options.max_queries = n;
  DsaAttentionBackend backend(pool, requests, kernels, {}, options);
  backend.init_forward_metadata(b);
  // qk_nope 192 + qk_rope 64: MLA softmax scale (qk_head_dim)**-0.5.
  const double scale = std::pow(192.0 + kRope, -0.5);
  RadixAttention layer(kHeads, kLatent + kRope, scale, 1, 3, kLatent);
  auto bf16 = at::TensorOptions().device(device).dtype(at::kBFloat16);
  auto q_nope = at::randn({n, kHeads, kLatent}, bf16), q_rope = at::randn({n, kHeads, kRope}, bf16);
  auto k_nope = at::randn({n, 1, kLatent}, bf16), k_rope = at::randn({n, 1, kRope}, bf16);
  // Physical top-k: every token below 2048, else a random 2047 plus the new token.
  auto topk = at::full({n, kTopk}, -1, at::TensorOptions().dtype(at::kInt));
  for (std::int64_t r = 0; r < n; ++r) {
    const auto len = layout.lens[r];
    auto pos = len <= kTopk ? at::arange(len, at::kLong)
        : at::cat({at::randperm(len - 1, at::kLong).narrow(0, 0, kTopk - 1), at::full({1}, len - 1, at::kLong)});
    topk[r].narrow(0, 0, pos.numel()).copy_((pos + layout.base[r]).to(at::kInt));
  }
  topk = topk.to(device);
  DsaAttentionForwardArgs args;
  args.topk_indices = topk; args.q_rope = q_rope; args.k_rope = k_rope;
  args.cos_sin_cache = cos_sin_cache(8192, device); args.is_neox = false;
  auto out = backend.forward(q_nope, k_nope, k_nope, layer, b, true, &args);
  require(out.sizes() == at::IntArrayRef({n, kHeads, kLatent}) && out.scalar_type() == at::kBFloat16,
      "sparse MLA output shape");
  // Written rows: FP8 k_nope (exact cast) and roped FP8 k_rope.
  auto rows = cache.view({-1, kLatent + kRope}).index_select(0, b.out_cache_loc);
  auto expect_nope = k_nope.squeeze(1).to(at::kFloat8_e4m3fn);
  require(at::equal(rows.narrow(1, 0, kLatent).contiguous().view(at::kByte), expect_nope.view(at::kByte)),
      "RoPE KV writer: latent bytes differ from the FP8 cast");
  auto expect_rope = rope_ref(k_rope.squeeze(1), b.positions, args.cos_sin_cache);
  const auto rope_err = rel_l2(rows.narrow(1, kLatent, kRope).to(at::kFloat), expect_rope);
  require(rope_err < 0.05, "RoPE KV writer: roped key differs, rel L2 " + std::to_string(rope_err));
  // Reference attention over the stored (dequantized) rows at the top-k ids.
  auto q_ref = at::cat({q_nope.to(at::kFloat8_e4m3fn).to(at::kFloat),
      rope_ref(q_rope, b.positions, args.cos_sin_cache).to(at::kFloat8_e4m3fn).to(at::kFloat)}, -1);
  auto kv = cache.view({-1, kLatent + kRope}).to(at::kFloat);
  double worst = 0;
  for (std::int64_t r = 0; r < n; ++r) {
    auto ids = topk[r].masked_select(topk[r] >= 0).to(at::kLong);
    auto k = kv.index_select(0, ids);
    auto p = at::softmax(q_ref[r].matmul(k.t()) * scale, -1);
    auto ref = p.matmul(k.narrow(1, 0, kLatent));
    const auto err = rel_l2(out[r].to(at::kFloat), ref);
    worst = std::max(worst, err);
    std::cout << "  decode attention req " << r << " seq " << layout.lens[r] << " keys " << ids.numel()
              << ": rel L2 " << std::scientific << std::setprecision(3) << err
              << ", cosine " << std::fixed << std::setprecision(6)
              << at::cosine_similarity(out[r].to(at::kFloat).flatten(), ref.flatten(), 0).item<double>() << "\n";
  }
  std::cout << "  RoPE KV writer: latent bytes exact, roped key rel L2 " << std::scientific << rope_err << "\n";
  require(worst < 0.05, "TRT-LLM sparse MLA decode differs from the reference");
  std::cout << "PASS decode sparse attention (FP8 RoPE, 16 heads, top-k 2048)\n";
}

// ---- B/C: V3.2 indexer top-k ----
struct IndexerCase {
  at::Tensor keys;   // raw wk(x) for every token, [tokens(all requests), 128] by request
  at::Tensor offset; // first row of each request in keys
};
double compare_topk(const at::Tensor& selected_phys, const at::Tensor& logits_rows,
    const at::Tensor& lengths_rows, std::int64_t base, const std::string& label) {
  // selected_phys [rows, 2048] physical; logits_rows [rows, len] positions.
  std::int64_t total = 0, hit = 0, exact_rows = 0;
  auto sel_cpu = selected_phys.cpu();
  auto logits_cpu = logits_rows.cpu();
  for (std::int64_t i = 0; i < sel_cpu.size(0); ++i) {
    const auto len = lengths_rows[i].item<std::int64_t>();
    const auto k = std::min(len, kTopk);
    auto ref = std::get<1>(logits_cpu[i].narrow(0, 0, len).topk(k)).contiguous();
    std::set<std::int64_t> want(ref.data_ptr<std::int64_t>(), ref.data_ptr<std::int64_t>() + k);
    auto row = sel_cpu[i].contiguous();
    std::set<std::int64_t> got;
    for (std::int64_t j = 0; j < kTopk; ++j) {
      const auto v = row.data_ptr<std::int32_t>()[j];
      if (v >= 0) got.insert(v - base);
    }
    require(static_cast<std::int64_t>(got.size()) == k, label + ": row " + std::to_string(i) +
        " selected " + std::to_string(got.size()) + " ids, expected " + std::to_string(k));
    std::int64_t h = 0;
    for (auto v : got) h += want.count(v);
    hit += h; total += k; exact_rows += h == k;
    if (len <= kTopk) require(h == k, label + ": a row shorter than top-k must select every token");
  }
  const double overlap = static_cast<double>(hit) / total;
  std::cout << "  " << label << ": " << sel_cpu.size(0) << " rows, top-k overlap " << std::fixed
            << std::setprecision(5) << overlap << ", exact rows " << exact_rows << "/" << sel_cpu.size(0) << "\n";
  return overlap;
}

void indexer(const PackageKernels& kernels, const AotKernelPackage& package, at::Device device, bool decode) {
  // Decode: four requests across the top-k boundary. Prefill: a cached
  // 3840-token prefix plus 256 new tokens, and a 3000-token fresh request.
  const Layout layout = decode ? Layout({1500, 2048, 3000, 9000}) : Layout({4096, 3000});
  const std::vector<std::int64_t> q_lens = decode ? std::vector<std::int64_t>{1, 1, 1, 1}
                                                  : std::vector<std::int64_t>{256, 3000};
  const auto n = static_cast<std::int64_t>(layout.lens.size());
  DSATokenToKVPool pool(descriptor(layout, at::kFloat8_e4m3fn, n), device);
  RequestToTokenPool requests(n, 16384, device);
  fill_requests(requests, layout, device);
  auto f32 = at::TensorOptions().device(device).dtype(at::kFloat);
  auto bf16 = f32.dtype(at::kBFloat16);
  auto cs = cos_sin_cache(16384, device);
  auto norm_w = at::rand({kIndexDim}, f32) + 0.5, norm_b = at::randn({kIndexDim}, f32) * 0.1;
  const double eps = 1e-6;
  DsaIndexerConfig config;
  config.n_heads = kIndexHeads; config.index_topk = kTopk;
  DsaIndexer indexer(config, norm_w, norm_b, cs, kernels);
  auto topk_ops = std::make_shared<TopkV2Ops>(package, device.index());
  // Prefix keys go through the same fused writer the forward uses.
  std::vector<at::Tensor> keys;
  for (std::int64_t r = 0; r < n; ++r) {
    keys.push_back(at::randn({layout.lens[r], kIndexDim}, bf16));
    const auto prefix = layout.lens[r] - q_lens[r];
    if (prefix)
      dsa_indexer_fused_k_store(kernels, keys[r].narrow(0, 0, prefix), pool.get_index_k_with_scale_buffer(3),
          layout.slots(r, 0, prefix, device), norm_w, norm_b, eps, cs,
          at::arange(prefix, f32.dtype(at::kLong)), kPage, true);
  }
  auto b = batch_for(layout, device, q_lens);
  b.forward_mode = decode ? ForwardMode::DECODE : ForwardMode::EXTEND;
  const auto tokens = b.out_cache_loc.numel();
  if (!decode) {
    b.extend_seq_lens_cpu = std::vector<std::int32_t>(q_lens.begin(), q_lens.end());
    b.extend_seq_lens = at::tensor(q_lens, at::kLong).to(device);
    b.extend_num_tokens = tokens;
  }
  DsaAttentionOptions options;
  options.index_topk = kTopk; options.local_heads = kHeads; options.use_gdc = true;
  options.supports_mha_one_shot = false; options.sparse_backend = options.dense_backend = "trtllm";
  options.max_queries = tokens;
  DsaAttentionBackend backend(pool, requests, kernels, {}, options, topk_ops);
  backend.init_forward_metadata(b);
  std::vector<at::Tensor> new_keys;
  for (std::int64_t r = 0; r < n; ++r) new_keys.push_back(keys[r].narrow(0, layout.lens[r] - q_lens[r], q_lens[r]));
  DsaIndexerInputs in{at::randn({tokens, kIndexHeads, kIndexDim}, bf16), at::cat(new_keys),
                      at::randn({tokens, kIndexHeads}, bf16)};
  auto selected = indexer.forward(in, b.positions, 3, b, backend, pool, *topk_ops);
  require(selected.sizes() == at::IntArrayRef({tokens, kTopk}) && selected.scalar_type() == at::kInt,
      "indexer top-k shape");
  // K store: the cached FP8 key * scale against LayerNorm + interleaved RoPE.
  auto key_cache = pool.index_key_view(3).to(at::kFloat).view({-1, kIndexDim});
  auto key_scale = pool.index_scale_view(3).reshape({-1});
  auto stored = key_cache * key_scale.unsqueeze(1);
  double k_err = 0;
  for (std::int64_t r = 0; r < n; ++r) {
    auto x = keys[r].to(at::kFloat);
    auto mean = x.mean(-1, true), var = (x - mean).pow(2).mean(-1, true);
    auto normed = ((x - mean) / (var + eps).sqrt() * norm_w + norm_b).to(at::kBFloat16);
    auto ref = rope_ref(normed, at::arange(layout.lens[r], f32.dtype(at::kLong)), cs);
    k_err = std::max(k_err, rel_l2(stored.index_select(0, layout.slots(r, 0, layout.lens[r], device)), ref));
  }
  require(k_err < 0.05, "fused index-K store differs from LayerNorm+RoPE+FP8, rel L2 " + std::to_string(k_err));
  // Q: q_fp8 * q_scale (recovered from the gate) against interleaved RoPE.
  auto [q_fp8, gate] = dsa_indexer_fused_q(kernels, in.query, in.weights, indexer.head_gate_scale(), cs, b.positions, true);
  auto q_scale = gate.squeeze(-1) / (in.weights.to(at::kFloat) * indexer.head_gate_scale());
  auto q_deq = q_fp8.to(at::kFloat) * q_scale.unsqueeze(-1);
  const auto q_err = rel_l2(q_deq, rope_ref(in.query, b.positions, cs));
  require(q_err < 0.05, "fused indexer Q differs from RoPE+FP8, rel L2 " + std::to_string(q_err));
  std::cout << "  fused index-K store rel L2 " << std::scientific << std::setprecision(3) << k_err
            << ", fused Q rel L2 " << q_err << "\n";
  // Logits from the quantized operands, as DeepGEMM's weighted ReLU MQA:
  // sum_h relu(q_h . k) * k_scale * gate_h, then top-k per causal row.
  std::int64_t row = 0;
  double worst = 1;
  for (std::int64_t r = 0; r < n; ++r) {
    auto slots = layout.slots(r, 0, layout.lens[r], device);
    auto k = key_cache.index_select(0, slots), s = key_scale.index_select(0, slots);
    auto q = q_fp8.narrow(0, row, q_lens[r]).to(at::kFloat);
    auto logits = (at::relu(at::einsum("thd,kd->thk", {q, k})) *
        gate.narrow(0, row, q_lens[r])).sum(1) * s.unsqueeze(0);
    auto lengths = at::arange(layout.lens[r] - q_lens[r] + 1, layout.lens[r] + 1, at::kLong);
    worst = std::min(worst, compare_topk(selected.narrow(0, row, q_lens[r]), logits, lengths,
        layout.base[r], (decode ? "decode" : "prefill") + std::string(" req ") + std::to_string(r) +
        " seq " + std::to_string(layout.lens[r])));
    row += q_lens[r];
  }
  // Top-k over equal-valued FP32 logits accumulated in another order may swap
  // a few boundary entries; everything else must agree.
  require(worst > 0.99, "indexer top-k differs from the reference beyond boundary ties");
  std::cout << "PASS indexer " << (decode ? "decode (paged MQA, top-k v2)" : "prefill (ragged MQA, fast_topk_transform_fused)")
            << ", 32 heads, top-k 2048\n";
}

void layer_pattern() {
  // GLM-5.3: indexer_types alternates full/shared; precedence over the
  // index_topk_freq / offset keys it also carries.
  auto config = json::parse(R"({"indexer_types":["full","shared","full","full","shared","shared","shared","full"],
      "index_topk_freq":4,"index_skip_topk_offset":3})").object();
  const std::vector<std::int64_t> ids{0, 1, 2, 3, 4, 5, 6, 7};
  const std::vector<bool> want{false, true, false, false, true, true, true, false};
  require(dsa_skip_topk_layers(config, ids, false) == want, "indexer_types skip mask");
  require(dsa_skip_topk_layers(config, ids, true) == std::vector<bool>(8, false), "draft pool owns its index");
  auto freq = json::parse(R"({"index_topk_freq":4,"index_skip_topk_offset":3})").object();
  require(!dsa_layer_skips_topk(freq, 2) && dsa_layer_skips_topk(freq, 3) && !dsa_layer_skips_topk(freq, 6),
      "index_topk_freq/index_skip_topk_offset");
  std::cout << "PASS indexer sharing pattern\n";
}
}  // namespace

int main(int argc, char** argv) {
  try {
    layer_pattern();
    if (argc != 3) {
      std::cout << "QVAC_GRID_TEST_SKIPPED: usage dsa_v32_kernels_test MANIFEST DEVICE\n";
      return 0;
    }
    const at::Device device(at::kCUDA, std::stoi(argv[2]));
    const c10::cuda::CUDAGuard guard(device);
    at::manual_seed(20261123);
    auto package = std::make_shared<AotKernelPackage>(KernelManifest::from_file(argv[1]),
        std::filesystem::path(argv[1]).parent_path());
    PackageKernels kernels(package, device.index());
    decode_attention(kernels, device);
    indexer(kernels, *package, device, true);
    indexer(kernels, *package, device, false);
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
