#include "qvac_grid/layers/attention/paged_attention_backend.h"
#include "qvac_grid/layers/attention/gdn_attn_backend.h"
#include "qvac_grid/layers/attention/attention_registry.h"
#include "qvac_grid/model_executor/forward_context.h"
#include "qvac_grid/models/qwen3_5/qwen3_5_weight_loader.h"
// GatedFullAttention (layer 3) against SGLang: 64-token prefill into a
// fresh FP8 paged cache, then the first decode step reading it.
//   MODEL MANIFEST FIXTURES PREFILL_PASS DECODE_PASS
#include "qvac_grid/models/qwen3_5/qwen3_5_model.h"
#include "qvac_grid/layers/attention/gated_full_attention.h"
#include "qvac_grid/models/qwen3_5/qwen3_5_config.h"
#include "upstream_fixture.h"

#include <cuda_runtime.h>

namespace {
at::Tensor i32(std::vector<std::int32_t> values, const at::Device& device) {
  return at::tensor(values, at::kInt).to(device);
}
}  // namespace

int main(int argc, char** argv) {
  if (argc != 6 && argc != 7) {
    std::cerr << "usage: " << argv[0] << " MODEL MANIFEST FIXTURES PREFILL_PASS DECODE_PASS\n";
    return 2;
  }
  try {
    const at::Device device(at::kCUDA, 0);
    cudaSetDevice(0);
    const std::filesystem::path manifest_path(argv[2]);
    auto package = std::make_shared<qvac_grid::AotKernelPackage>(
        qvac_grid::KernelManifest::from_file(manifest_path), manifest_path.parent_path());
    qvac_grid::PackageKernels kernels(package, 0);
    qvac_grid::AutotuneTable tuning(kernels.data("tuning"));
    qvac_grid::TorchCheckpoint checkpoint(argv[1]);
    qvac_grid::ModelWeights weights;
    weights.name_mapper = [](std::string n) { return qvac_grid::qwen3_5_parameter_name(n); };
    const auto quantization = qvac_grid::get_quant_config(argv[1], qvac_grid::Qwen3_5Model::packed_modules_mapping());
    const auto config = qvac_grid::Qwen3_5TextConfig::from_model_directory(argv[1]);
    auto rope = qvac_grid::get_rope({.head_size = config.head_dim,
        .rotary_dim = config.head_dim, .max_position = config.max_position_embeddings,
        .base = config.rope_theta, .rope_scaling = config.rope_scaling,
        .partial_rotary_factor = config.partial_rotary_factor, .device = device});
    qvac_grid::FullAttentionConfig attention_config{config.num_attention_heads,
                                              config.num_key_value_heads, config.head_dim,
                                              config.rotary_dim(), config.rms_norm_eps,
                                              config.attn_output_gate, config.hidden_size};
    qvac_grid::GatedFullAttention attention(weights, quantization.get(),
                                      "model.language_model.layers.3.self_attn",
                                      attention_config, rope, kernels, tuning, device);
    qvac_grid::qwen3_5_load_checkpoint(weights, checkpoint);

    // Page size 1: [slots, 1, Hkv, D] e4m3; slot 0 is the reserved padding.
    const std::int64_t slots = 1024;
    const auto kv_options = at::TensorOptions().device(device).dtype(at::kFloat8_e4m3fn);
    at::Tensor k_cache = at::zeros({slots, 1, config.num_key_value_heads, config.head_dim}, kv_options);
    at::Tensor v_cache = at::zeros_like(k_cache);
    qvac_grid::FlashInferPagedAttention flashinfer(
        kernels, "batch_prefill_bf16_e4m3_hd256", device, config.num_attention_heads,
        config.num_key_value_heads, config.head_dim, 1, /*cuda_graph=*/false);
    std::unique_ptr<qvac_grid::TritonPagedAttention> triton;
    if (argc == 7 && std::string(argv[6]) == "triton")
      triton = std::make_unique<qvac_grid::TritonPagedAttention>(kernels,
          config.num_attention_heads, config.num_key_value_heads, config.head_dim);
    const qvac_grid::PagedAttentionGeometry geometry{"batch_prefill_bf16_e4m3_hd256", device,
        config.num_attention_heads, config.num_key_value_heads, config.head_dim, 1};
    std::unique_ptr<qvac_grid::AttentionBackend> full_backend;
    if (triton)
      full_backend = std::make_unique<qvac_grid::TritonAttnBackend>(kernels, geometry);
    else
      full_backend = std::make_unique<qvac_grid::FlashInferAttnBackend>(kernels, geometry);
    qvac_grid::ForwardContextScope context(qvac_grid::ForwardContext{*full_backend});
    const std::int64_t width = 8192;  // static positions buffer (graph-style stride)
    bool ok = true;

    // Prefill: tokens 0..63 in slots 1..64.
    qvac_grid::test::FixturePass prefill(argv[3], std::string(argv[4]));
    const at::Tensor hidden = prefill.get("model.layers.3.input_layernorm.0", device).contiguous();
    const std::int64_t tokens = hidden.size(0);
    at::Tensor positions = at::zeros({3, width}, at::TensorOptions().device(device).dtype(at::kLong));
    positions.narrow(1, 0, tokens).copy_(at::arange(tokens, positions.options()).expand({3, tokens}));
    qvac_grid::FullAttentionBatch batch;
    batch.num_tokens = tokens;
    batch.positions = config.is_mrope_enabled ? positions : positions.select(0, 0);
    batch.out_cache_loc = at::arange(1, tokens + 1, positions.options());
    batch.qo_indptr = i32({0, static_cast<std::int32_t>(tokens)}, device);
    batch.kv_indptr = batch.qo_indptr;
    batch.kv_indices = batch.out_cache_loc.to(triton ? at::kLong : at::kInt);
    batch.kv_last_page_len = i32({1}, device);
    batch.flashinfer = &flashinfer;
    if (triton) { triton->plan(batch.qo_indptr.cpu(), batch.kv_indptr.cpu(), false); batch.triton = triton.get(); }
    flashinfer.plan(batch.qo_indptr.cpu(), batch.kv_indptr.cpu(), batch.kv_last_page_len.cpu(), tokens);
    auto stages = attention.forward_stages(hidden, batch, k_cache, v_cache);
    cudaDeviceSynchronize();
    ok &= qvac_grid::test::report("prefill qkv_proj", qvac_grid::test::compare(stages.qkv, prefill.get("model.layers.3.qkv_proj", device)));
    ok &= qvac_grid::test::report("prefill attn (pre-gate)", qvac_grid::test::compare(stages.attention, prefill.get("model.layers.3.attn", device)));
    ok &= qvac_grid::test::report("prefill o_proj", qvac_grid::test::compare(stages.output, prefill.get("model.layers.3.o_proj", device)));

    ok &= qvac_grid::test::report("prefill serving without stage copy",
        qvac_grid::test::compare(attention.forward(hidden, batch, k_cache, v_cache), stages.output));

    // Decode: token 64 in slot 65 attends to slots 1..65.
    qvac_grid::test::FixturePass decode(argv[3], std::string(argv[5]));
    const at::Tensor next = decode.get("model.layers.3.input_layernorm.0", device).contiguous();
    positions.narrow(1, 0, 1).fill_(tokens);
    qvac_grid::FullAttentionBatch step;
    step.decode = true;
    step.num_tokens = 1;
    step.positions = config.is_mrope_enabled ? positions : positions.select(0, 0);
    step.out_cache_loc = at::full({1}, tokens + 1, positions.options());
    step.qo_indptr = i32({0, 1}, device);
    step.kv_indptr = i32({0, static_cast<std::int32_t>(tokens + 1)}, device);
    step.kv_indices = at::arange(1, tokens + 2, positions.options()).to(triton ? at::kLong : at::kInt);
    step.kv_last_page_len = i32({1}, device);
    step.flashinfer = &flashinfer;
    if (triton) { triton->plan(step.qo_indptr.cpu(), step.kv_indptr.cpu(), true); step.triton = triton.get(); }
    flashinfer.plan(step.qo_indptr.cpu(), step.kv_indptr.cpu(), step.kv_last_page_len.cpu(), 1);
    stages = attention.forward_stages(next, step, k_cache, v_cache);
    cudaDeviceSynchronize();
    ok &= qvac_grid::test::report("decode qkv_proj", qvac_grid::test::compare(stages.qkv, decode.get("model.layers.3.qkv_proj", device)));
    ok &= qvac_grid::test::report("decode attn (pre-gate)", qvac_grid::test::compare(stages.attention, decode.get("model.layers.3.attn", device)));
    ok &= qvac_grid::test::report("decode o_proj", qvac_grid::test::compare(stages.output, decode.get("model.layers.3.o_proj", device)));
    ok &= qvac_grid::test::report("decode serving without stage copy",
        qvac_grid::test::compare(attention.forward(next, step, k_cache, v_cache), stages.output));
    std::cout << "status=" << (ok ? "pass" : "diff") << '\n';
    return ok ? 0 : 3;
  } catch (const std::exception& error) {
    std::cerr << "gated_full_attention_fixture_smoke: FAIL: " << error.what() << '\n';
    return 1;
  }
}
