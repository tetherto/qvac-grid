#pragma once
#include "qvac_grid/layers/hyperconnection/mhc.h"

#include "qvac_grid/kernels/aot_kernel_package.h"
#include "qvac_grid/kernels/package_kernels.h"
#include "qvac_grid/layers/tiny_gemm.h"
#include "qvac_grid/layers/moe/marlin_runner.h"
#include "qvac_grid/kernels/triton_specialization.h"

#include <ATen/ATen.h>
#include <ATen/core/dispatch/Dispatcher.h>

#include <cstdint>
#include <functional>
#include <array>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <unordered_map>

namespace qvac_grid {

struct TilelangLoadedModule;


struct DeepseekCompressPrefillResult {
  at::Tensor compressed;
  at::Tensor plan;
  at::Tensor state;
};

// Compression prefill plan. The attention backend creates one instance per
// compression ratio and ForwardBatch; every decoder layer reuses the same
// planner outputs.
struct DeepseekCompressPrefillMetadata {
  at::Tensor plan;
  at::Tensor write_plan;
};

struct DeepseekCompressDecodeResult {
  at::Tensor compressed;
  at::Tensor plan;
};

// Compression decode plan: independent of head width and layer state.
// One forward's C4 plan can serve both attention and the indexer; C128 has
// its own plan. Keep the ratio with the tensor to reject incompatible reuse.
struct DeepseekCompressDecodeMetadata {
  std::int64_t compress_ratio{};
  at::Tensor plan;
};

struct DeepseekIndexerQuery {
  at::Tensor query_fp8;
  at::Tensor weights;
};

struct DeepseekMhcPreAotOutput {
  at::Tensor layer_input;
  at::Tensor post;
  at::Tensor combine;
};

// The DeepSeek V4 hyperconnection (mHC) parameters the TileLang and Triton
// mHC kernels are compiled at run time for: hc_mult, the hidden size,
// rms_norm_eps (rms_eps and the fused norm's eps), hc_eps (hc_pre_eps and
// hc_sinkhorn_eps), _MHC_POST_MULT_VALUE and hc_sinkhorn_iters.
using DeepseekHyperconnectionParams = MhcParams;

struct DeepseekDsparkVerifyAotOutput {
  at::Tensor target_predict;
  at::Tensor correct_len;
  at::Tensor bonus;
  at::Tensor cap_trim_lens;
  at::Tensor commit_lens;
  at::Tensor new_seq_lens;
  at::Tensor out_tokens;
};

// Small production adapters around the operators DeepSeek V4 requires. Each
// method wraps one kernel call boundary while the package owns selection,
// integrity checks, and native module loading.
// Launch arguments of the dequantize_k_cache_paged (KVLayout.V4) and
// sparse-prefill combine_topk_swa_indices kernels, and every key those
// launches can take: page sizes x token-count class x location alignment, and
// contiguous [tokens, top_k] selections for top_k in [min_topk, max_topk] with
// up to max_requests requests per launch. Exposed for coverage tests.
[[nodiscard]] TritonLaunchArgs dequantize_k_cache_paged_args(
    const at::Tensor& output, const at::Tensor& bytes, const at::Tensor& token_locations,
    std::int64_t page_bytes, std::int64_t page_size);
[[nodiscard]] std::vector<std::string> dequantize_k_cache_paged_warmup_keys(
    std::span<const std::int64_t> page_sizes);
[[nodiscard]] TritonLaunchArgs combine_topk_swa_args(
    const at::Tensor& combined_indices, const at::Tensor& combined_lens,
    const at::Tensor& topk_indices, const at::Tensor& query_start_loc,
    const at::Tensor& query_pos, const at::Tensor& seq_lens, const at::Tensor& gather_lens,
    const at::Tensor& compressed_base, const at::Tensor& swa_base, std::int64_t num_reqs,
    std::int64_t top_k, std::int64_t compress_ratio, std::int64_t window_size);
[[nodiscard]] std::vector<std::string> combine_topk_swa_warmup_keys(
    std::int64_t compress_ratio, std::int64_t window_size, std::int64_t min_topk,
    std::int64_t max_topk, std::int64_t max_requests);

class DeepseekAotOps final {
 public:
  DeepseekAotOps(const AotKernelPackage& package, int device_index);
  // This package's kernels on the device. Kernels with shared launchers
  // (RMSNorm, FP8 group quantization, the grammar bitmask, Marlin MoE) bind
  // through it, never through model-specific copies.
  [[nodiscard]] const PackageKernels& kernels() const noexcept { return *kernels_; }
  // The shared package mHC kernels (pre, post and the fused boundary), one
  // instance for every hyperconnection of the model, created on first use.
  [[nodiscard]] std::shared_ptr<const MhcKernels> mhc_kernels() const;

  // One Markov draft step (MarkovSampleStep): add the step bias to the base
  // logits and pick one global token id per row, the argmax at step
  // temperature 0 and a Philox Gumbel-max sample otherwise (lowest index
  // among equal maxima, NaN preferred).  `bias` covers the first
  // bias.size(1) columns of this rank's padded shard `base_logits`.
  // Sharded (`vocab_start` set), `gather_logits` all-gathers the kept step
  // logits along the vocabulary ([rows, local] -> [rows, world * local],
  // VocabGather::operator()) and the token is picked from the gathered row; a
  // whole vocabulary passes no gather.  Without `gather_logits`,
  // `gather_stacked` exchanges each shard's per-block candidates
  // ([rows, parts * 2] -> rank-major [world * rows, parts * 2],
  // VocabGather.gather_stacked) and the kept `logits_out` stays on the shard
  // (base shape).  The picked token is the same either way: values, Philox
  // noise (keyed by global token id) and the (max, lowest id) reduction do
  // not depend on the sharding.  `logits_out` receives the step logits in
  // `step_dtype`; `has_sampled_rows` false argmaxes every row (SAMPLE off),
  // for callers that keep no logits.
  struct MarkovSampleStepArgs {
    at::Tensor base_logits;   // [rows, padded], stride(1) == 1
    at::Tensor bias;          // [rows, width <= padded], stride(1) == 1
    at::Tensor temperatures;  // fp32 [rows], contiguous
    std::int64_t key{};       // DSparkDraftNoise::key
    at::Tensor offset;        // DSparkDraftNoise::offset, int64 [1]
    std::int64_t step{};
    at::ScalarType step_dtype{at::kFloat};
    std::int64_t vocab_start{};
    std::function<at::Tensor(const at::Tensor&)> gather_logits;
    std::function<at::Tensor(const at::Tensor&)> gather_stacked;
    at::Tensor logits_out;    // [rows, vocab] (gathered) or base shape
    bool has_sampled_rows{true};
  };
  [[nodiscard]] at::Tensor markov_sample_step(
      const MarkovSampleStepArgs& args) const;
  // Launches _markov_sample_partial_kernel over [rows, cdiv(padded, 1024)]
  // blocks and returns the per-block (value, index bits) candidates as fp32
  // [rows, parts * 2].  An undefined `bias` / `store` is passed to the kernel
  // as None.
  [[nodiscard]] at::Tensor markov_sample_partial(
      const at::Tensor& base_logits, const at::Tensor& bias,
      std::int64_t width, const at::Tensor& store,
      const at::Tensor& temperatures, std::int64_t key,
      const at::Tensor& offset, std::int64_t step,
      at::ScalarType step_dtype, bool has_sampled_rows,
      std::int64_t vocab_start, bool select) const;
  // _markov_sample_finish_kernel over `gathered` [world * rows, parts * 2].
  [[nodiscard]] at::Tensor markov_sample_finish(
      const at::Tensor& gathered, std::int64_t rows) const;
  // SoftmaxTemp Triton fallback. FlashInfer's equivalent
  // sampling extension is not required by the native serving runtime.
  [[nodiscard]] at::Tensor dspark_softmax_temp(
      const at::Tensor& logits, const at::Tensor& temperatures,
      std::int64_t rows_per_request);
  // DSparkVerifyEpilogue greedy path. Its Triton kernels are compiled at run
  // time; native code only owns their stable graph buffers.
  [[nodiscard]] DeepseekDsparkVerifyAotOutput dspark_verify_greedy(
      const at::Tensor& candidates, const at::Tensor& target_logits,
      const at::Tensor& prefix_lens,
      const std::function<void(at::Tensor&)>& sync_accept = {},
      const at::Tensor& target_predictions = {});
  // Sampled acceptance: probability construction is kept separate
  // (dspark_softmax_temp or top-k/top-p filtering), then the classic
  // rejection sampler and bonus gather (Triton, compiled at run time) run
  // entirely on the GPU.
  [[nodiscard]] DeepseekDsparkVerifyAotOutput dspark_verify_sampled_probs(
      const at::Tensor& candidates, const at::Tensor& target_probs,
      const at::Tensor& draft_probs, const at::Tensor& prefix_lens,
      const at::Tensor& uniform_samples,
      const at::Tensor& uniform_samples_final,
      const std::function<void(at::Tensor&)>& sync_accept = {});
  // Mixed-batch path: run both acceptors, select each row's result with
  // _mixed_accept_select_kernel, then synchronize the selected decision.
  [[nodiscard]] DeepseekDsparkVerifyAotOutput dspark_verify_mixed_probs(
      const at::Tensor& candidates, const at::Tensor& target_logits,
      const at::Tensor& target_probs, const at::Tensor& draft_probs,
      const at::Tensor& prefix_lens, const at::Tensor& greedy_mask,
      const at::Tensor& uniform_samples,
      const at::Tensor& uniform_samples_final,
      const std::function<void(at::Tensor&)>& sync_accept,
      const at::Tensor& target_predictions = {});
  // Ragged batching path: scatters compact scheduler rows into a fixed
  // verification stride before accepting drafts, then applies the
  // cutoff/bonus kernels to that layout.
  [[nodiscard]] DeepseekDsparkVerifyAotOutput dspark_verify_greedy_strided(
      const at::Tensor& compact_candidates,
      const at::Tensor& compact_target_logits,
      const at::Tensor& prefix_lens,
      const at::Tensor& verify_lens,
      std::int64_t stride);
  void scatter_compact_to_strided(
      const at::Tensor& compact, const at::Tensor& verify_lens,
      at::Tensor out, std::int64_t stride, double fill_value = 0.0);
  [[nodiscard]] at::Tensor silu_and_mul_clamp(
      const at::Tensor& gate_up, double swiglu_limit);
  // DSV4 main-path elementwise boundaries. freqs_real
  // is the real/imag-interleaved FP32 table [max_position, rope_dim].
  [[nodiscard]] at::Tensor q_norm_rope(
      const at::Tensor& q, const at::Tensor& freqs_real,
      const at::Tensor& positions, double eps);
  void q_norm_rope_out(
      const at::Tensor& q, at::Tensor output,
      const at::Tensor& freqs_real, const at::Tensor& positions, double eps);
  void rope_inplace(at::Tensor q_rope, const at::Tensor& freqs_real,
                    const at::Tensor& positions, bool inverse);
  void kv_norm_rope_store(
      const at::Tensor& kv, const at::Tensor& kv_weight,
      const at::Tensor& freqs_real, const at::Tensor& positions,
      const at::Tensor& out_locations, at::Tensor cache, double eps);
  // DSV4 v2 compressor. This overload constructs the exact compact prefill
  // plan for one contiguous, uncached request. Request-owned paged plans use
  // the same operator through the attention backend.
  [[nodiscard]] DeepseekCompressPrefillResult compress_prefill_contiguous(
      const at::Tensor& kv_score_input, const at::Tensor& ape,
      std::int64_t head_dim, std::int64_t compress_ratio);
  [[nodiscard]] DeepseekCompressPrefillResult compress_prefill_paged(
      const at::Tensor& kv_score_input, const at::Tensor& ape,
      at::Tensor state, const at::Tensor& request_indices,
      const at::Tensor& request_to_token, const at::Tensor& sequence_lengths,
      const at::Tensor& extend_lengths,       std::int64_t head_dim,
      std::int64_t compress_ratio, std::int64_t swa_page_size,
      std::int64_t ring_size, const at::Tensor& full_to_state,
      bool use_req_ring, bool use_cuda_graph);
  [[nodiscard]] DeepseekCompressPrefillMetadata
  prepare_compress_prefill_paged(
      const at::Tensor& request_indices,
      const at::Tensor& request_to_token,
      const at::Tensor& sequence_lengths,
      const at::Tensor& extend_lengths,
      std::int64_t num_query_tokens,
      std::int64_t compress_ratio,
      std::int64_t swa_page_size,
      std::int64_t ring_size,
      const at::Tensor& full_to_state,
      bool use_req_ring,
      bool use_cuda_graph);
  [[nodiscard]] DeepseekCompressPrefillResult compress_prefill_paged(
      const at::Tensor& kv_score_input, const at::Tensor& ape,
      at::Tensor state, const DeepseekCompressPrefillMetadata& metadata,
      std::int64_t head_dim, std::int64_t compress_ratio);
  // Legacy single-request decode planner followed by
  // FlashCompress{4,128}::run_decode. The state tensor is the same persistent
  // ring populated by compress_prefill_contiguous; no host-side plan or
  // compressor math is substituted.
  [[nodiscard]] DeepseekCompressDecodeResult compress_decode_contiguous(
      const at::Tensor& kv_score_input, const at::Tensor& ape,
      at::Tensor state, const at::Tensor& sequence_lengths,
      std::int64_t head_dim, std::int64_t compress_ratio);
  [[nodiscard]] DeepseekCompressDecodeResult compress_decode_paged(
      const at::Tensor& kv_score_input, const at::Tensor& ape,
      at::Tensor state, const at::Tensor& request_indices,
      const at::Tensor& request_to_token, const at::Tensor& sequence_lengths,
      std::int64_t head_dim, std::int64_t compress_ratio,
      std::int64_t swa_page_size, std::int64_t ring_size,
      const at::Tensor& full_to_state, bool use_req_ring);
  [[nodiscard]] DeepseekCompressDecodeMetadata prepare_compress_decode_paged(
      const at::Tensor& request_indices,
      const at::Tensor& request_to_token, const at::Tensor& sequence_lengths,
      std::int64_t compress_ratio, std::int64_t swa_page_size,
      std::int64_t ring_size, const at::Tensor& full_to_state,
      bool use_req_ring);
  [[nodiscard]] DeepseekCompressDecodeResult compress_decode_paged(
      const at::Tensor& kv_score_input, const at::Tensor& ape,
      at::Tensor state, const DeepseekCompressDecodeMetadata& metadata,
      std::int64_t head_dim, std::int64_t compress_ratio);
  void compress_norm_rope_store(
      const at::Tensor& compressed, const at::Tensor& plan,
      const at::Tensor& norm_weight, const at::Tensor& freqs_real,
      const at::Tensor& out_locations, at::Tensor cache,
      std::int64_t page_size, std::int64_t compress_ratio, double eps,
      bool decode = false);
  // Triton gather/dequant kernel for the DSV4 packed
  // FP8/BF16 paged-cache layout, compiled at run time for each page size
  // (FULL/SWA 256, C4 64 and C128 2 for DeepSeek V4).
  [[nodiscard]] at::Tensor dequantize_k_cache_paged(
      const at::Tensor& cache, const at::Tensor& token_locations,
      std::int64_t page_size, at::Tensor output = {});
  // Compiles every specialization dequantize_k_cache_paged can launch for
  // these page sizes before serving (no compile on the first request).
  void prepare_dequantize_k_cache_paged(std::span<const std::int64_t> page_sizes) const;
  // One fused gather for all requests, returning raw FP8 key bytes and FP32
  // scale bytes in logical token order.
  [[nodiscard]] std::pair<at::Tensor, at::Tensor> gather_index_k_scale(
      const at::Tensor& cache, const at::Tensor& page_indices,
      const at::Tensor& sequence_lengths, std::int64_t total_tokens,
      std::int64_t max_sequence_length, std::int64_t page_size,
      std::int64_t index_head_dim);
  [[nodiscard]] DeepseekIndexerQuery q_indexer_rope_hadamard_quant(
      const at::Tensor& query, const at::Tensor& weights,
      double weight_scale, const at::Tensor& freqs_real,
      const at::Tensor& positions);
  [[nodiscard]] at::Tensor topk_transform_c4(
      const at::Tensor& scores,
      const at::Tensor& seq_lens,
      const at::Tensor& page_table,
      std::int64_t page_size);
  void plan_topk_v2(const at::Tensor& seq_lens, at::Tensor metadata);
  // Paged-v2 top-k with page_table=None: returns raw positions. Width is
  // supplied by the model (V4.1 token and candidate-block selections differ).
  at::Tensor topk_raw_v2(const at::Tensor& scores, const at::Tensor& seq_lens,
                        const at::Tensor& metadata, std::int64_t topk);
  // Ragged top-k transform without row_starts. Row i selects from
  // seq_lens[i] columns and writes positions plus offsets[i], padded with -1.
  // FP32 score rows need a stride divisible by 4. The kernel may mask up to
  // three trailing columns in place.
  void topk_ragged_v2(const at::Tensor& scores, const at::Tensor& seq_lens,
                      const at::Tensor& offsets, at::Tensor out);
  [[nodiscard]] at::Tensor topk_transform_c4_v2(
      const at::Tensor& scores, const at::Tensor& seq_lens,
      const at::Tensor& page_table, const at::Tensor& metadata,
      std::int64_t page_size);
  // topk_transform_paged_v2 with out_raw_indices (dual-output mode): the
  // page-table-transformed indices and the selected raw (request-local)
  // indices, both [B, 512] with the same -1 padding and order. The C4 indexer
  // runs it for every extend/prefill.
  [[nodiscard]] std::pair<at::Tensor, at::Tensor> topk_transform_c4_v2_dual(
      const at::Tensor& scores, const at::Tensor& seq_lens,
      const at::Tensor& page_table, const at::Tensor& metadata,
      std::int64_t page_size);
  // get_paged_mqa_logits_metadata for the device's SM count:
  // [num_sms + 1, 2].
  [[nodiscard]] at::Tensor paged_mqa_metadata(
      const at::Tensor& context_lengths);
  // DSV4/DSpark raw-attention metadata kernels. The caller supplies stable
  // graph buffers; these methods only launch the Triton kernels, compiled at
  // run time.
  void build_block_seq_lens(const at::Tensor& prefix_lens,
                            std::int64_t block_size,
                            at::Tensor output);
  void build_page_table_positions(
      const at::Tensor& req_to_token, const at::Tensor& request_slots,
      at::Tensor seq_lens, at::Tensor positions, at::Tensor page_table,
      at::Tensor swa_topk_lengths, std::int64_t page_size,
      std::int64_t swa_window);
  void build_causal_swa_page_indices(
      const at::Tensor& req_to_token, const at::Tensor& full_to_swa,
      const at::Tensor& request_slots, const at::Tensor& seq_lens,
      at::Tensor output, std::int64_t swa_window);
  // Paged SWA page indices of a DSpark draft block (_window_gather_kernel,
  // then _swa_page_indices_kernel): every row of a request's draft block
  // reads the same keys, the last min(prefix, swa_window) context positions
  // before the block (oldest first) and then the block rows themselves, so
  // the draft attends to its whole block. seq_lens_causal
  // (int32) and request_slots (int64) are per draft row, block_size rows per
  // request; out_loc holds the rows' full-pool locations (int64);
  // valid_from (int64, per request slot) bounds the context as
  // swa_valid_from does. Writes output [rows, width] (width >= swa_window +
  // block_size) and lengths [rows] (context + block_size).
  void build_dspark_swa_page_indices(
      const at::Tensor& req_to_token, const at::Tensor& full_to_swa,
      const at::Tensor& request_slots, const at::Tensor& seq_lens_causal,
      const at::Tensor& out_loc, const at::Tensor& valid_from,
      std::int64_t block_size, std::int64_t swa_window, at::Tensor output,
      at::Tensor lengths);
  void init_compressed_attn_metadata(
      const at::Tensor& seq_lens, const at::Tensor& positions,
      const at::Tensor& raw_out_loc, const at::Tensor& page_table,
      at::Tensor c4_out_loc, at::Tensor c4_positions,
      at::Tensor c4_seq_lens_raw, at::Tensor c4_seq_lens_clamp1,
      at::Tensor c128_out_loc, at::Tensor c128_positions,
      at::Tensor c128_seq_lens_raw, at::Tensor c128_seq_lens_clamp1,
      at::Tensor c128_page_indices, std::int64_t page_size);
  // Sparse-prefill metadata combiner: the Triton kernel of
  // DSV4's C4 path, compiled at run time; native code only owns the tensors
  // and launch metadata.
  [[nodiscard]] std::pair<at::Tensor, at::Tensor>
  combine_topk_swa_indices(
      const at::Tensor& topk_indices,
      const at::Tensor& query_start_loc,
      const at::Tensor& query_pos,
      const at::Tensor& seq_lens,
      const at::Tensor& gather_lens,
      const at::Tensor& compressed_base,
      const at::Tensor& swa_base,
      std::int64_t compress_ratio, std::int64_t window_size = 128,
      std::optional<std::int64_t> topk = std::nullopt);
  // Compiles every combine_topk_swa_indices specialization for contiguous
  // [tokens, top_k] selections with top_k in [min_topk, max_topk] and up to
  // max_requests requests per call, before serving.
  void prepare_combine_topk_swa_indices(std::int64_t compress_ratio, std::int64_t window_size,
                                        std::int64_t min_topk, std::int64_t max_topk,
                                        std::int64_t max_requests) const;
  [[nodiscard]] at::Tensor tiny_router_gemm(
      const at::Tensor& input, const at::Tensor& weight);
  // linear_bf16_fp32 cuBLAS path used when the router/compressor
  // token count exceeds the tiny-GEMM specialization.
  [[nodiscard]] at::Tensor linear_bf16_fp32(
      const at::Tensor& input, const at::Tensor& weight);
  // TileLang MHC boundaries, compiled at run time for
  // the model's hyperconnection parameters. The prenorm DeepGEMM partials are
  // passed through unchanged; no eager ATen decomposition is permitted on the
  // production model path.
  // hc_split_sinkhorn: layer_input carries pre coefficients [T, hc_mult].
  [[nodiscard]] DeepseekMhcPreAotOutput hc_split_sinkhorn(
      const at::Tensor& mixes, const at::Tensor& scale, const at::Tensor& base,
      const DeepseekHyperconnectionParams& params);
  // Triton implementation used at the model boundary, compiled at run time.
  // The C++ runtime only supplies tensors, the launch grid and the
  // checkpoint's rms_norm_eps and hc_eps; hc_mult and the hidden size come
  // from the residual's shape.
  // The fused VocabParallelEmbedding lookup at TP > 1: rows of this rank's
  // shard [org_vocab_start, org_vocab_end) or added range, zero elsewhere.
  [[nodiscard]] at::Tensor vocab_parallel_embedding(
      const at::Tensor& input_ids, const at::Tensor& weight,
      std::int64_t org_vocab_start, std::int64_t org_vocab_end,
      std::int64_t num_org_vocab_padding, std::int64_t added_vocab_start,
      std::int64_t added_vocab_end);
  // Contiguous bf16/fp16 logits to a new fp32 tensor
  // (softcap_inplace_logits_kernel, CAST_TO_FP32, no softcap).
  [[nodiscard]] at::Tensor cast_to_float32_logits(const at::Tensor& logits);
  // out[m, h] = x[m, :, h].mean(), bitwise equal to x.mean(1), written into
  // `out` (a row-contiguous [m, h] view).
  void mhc_stream_mean(const at::Tensor& x, const at::Tensor& out);
  // [T, H] -> [T, hc_mult, H], every copy equal to x (the initial mHC
  // residual).
  [[nodiscard]] at::Tensor hc_broadcast(const at::Tensor& x, std::int64_t hc_mult);
  [[nodiscard]] at::Tensor hc_head(
      const at::Tensor& residual,
      const at::Tensor& hc_fn,
      const at::Tensor& hc_scale,
      const at::Tensor& hc_base,
      double norm_eps,
      double hc_eps);
  [[nodiscard]] std::pair<at::Tensor, at::Tensor> hash_topk(
      const at::Tensor& router_logits, const at::Tensor& input_ids,
      const at::Tensor& token_to_expert, double routed_scaling_factor);
  [[nodiscard]] std::pair<at::Tensor, at::Tensor> sqrtsoftplus_topk(
      const at::Tensor& router_logits, const at::Tensor& correction_bias,
      std::int64_t topk, double routed_scaling_factor,
      bool sqrtsoftplus_log1p = false,
      const at::Tensor& correction_bias_alt = {}, const at::Tensor& input_ids = {},
      std::optional<std::int64_t> bias_alt_token_id = std::nullopt,
      double renormalize_epsilon = 0.0,
      bool apply_routed_scaling_factor_on_output = true);

 private:
  [[nodiscard]] const KernelArtifactRecord& unique_artifact(
      const char* operation, const char* abi_kind) const;
  // Loads the top-k v2 module after checking the device reports the
  // max-active-cluster values the module was compiled for.
  void load_topk_v2();

  // Launches a Triton kernel through PackageKernels: the specialization key
  // comes from the launch arguments, and a runtime-compile package compiles
  // a missing key on first use (outside graph capture: every capture is
  // preceded by an eager warm-up of the same launches). options_repr is the
  // repr of the kernel's launch-option dict.
  void launch_triton(std::string_view kernel, TritonLaunchArgs& args,
                     std::array<std::uint32_t, 3> grid,
                     std::string_view options_repr =
                         "{'debug': False, 'instrumentation_mode': ''}") const;
  [[nodiscard]] static std::int64_t next_power_of_two(std::int64_t value);
  // A TileLang module compiled at run time from `entry_json` (a kernel
  // factory and its scalar arguments), opened for `function`.
  [[nodiscard]] std::shared_ptr<TilelangLoadedModule> load_tilelang(
      const std::string& entry_json, const char* function);
  // Shared DSpark verify epilogue launches (dflash_utils / dspark_accept /
  // dspark_verify_window).
  void fused_correct_drafts_and_bonus(const at::Tensor& candidates,
                                      const at::Tensor& target_predict, at::Tensor& correct_len,
                                      at::Tensor& bonus) const;
  void finalize_accept_lens(const at::Tensor& correct_len, const at::Tensor& cap_trim_lens,
                            const at::Tensor& prefix_lens, at::Tensor& commit_lens,
                            at::Tensor& new_seq_lens, at::Tensor& cap_trim_out) const;
  void build_out_tokens(const at::Tensor& candidates, const at::Tensor& correct_len,
                        const at::Tensor& bonus, at::Tensor& out_tokens) const;

  const AotKernelPackage* package_{};
  int device_index_{};
  std::int64_t num_sms_{};  // the device's SM count
  // is_arch_support_pdl(): compute capability major >= 9, queried once.
  // Gates the launch_pdl / USE_PDL launch options.
  bool pdl_supported_{};
  std::unique_ptr<PackageKernels> kernels_;
  mutable std::once_flag mhc_kernels_once_;
  mutable std::shared_ptr<const MhcKernels> mhc_kernels_;
  std::unique_ptr<AotLibrary> topk_sum_library_;
  std::unique_ptr<AotLibrary> per_token_group_quant_library_;
  std::unique_ptr<AotLibrary> silu_and_mul_clamp_library_;
  std::unique_ptr<AotLibrary> q_norm_rope_library_;
  std::unique_ptr<AotLibrary> rope_library_;
  std::unique_ptr<AotLibrary> kv_norm_rope_store_library_;
  std::unique_ptr<AotLibrary> compress_c4_512_library_;
  std::unique_ptr<AotLibrary> compress_c4_128_library_;
  std::unique_ptr<AotLibrary> compress_c128_512_library_;
  std::unique_ptr<AotLibrary> compress_plan_library_;
  std::unique_ptr<AotLibrary> compress_norm_c4_512_library_;
  std::unique_ptr<AotLibrary> compress_norm_c4_128_library_;
  std::unique_ptr<AotLibrary> compress_norm_c128_512_library_;
  std::unique_ptr<AotLibrary> q_indexer_library_;
  std::unique_ptr<AotLibrary> topk_v1_library_;
  std::map<std::string, std::unique_ptr<AotLibrary>> tiny_router_gemm_libraries_;
  std::map<std::pair<std::int64_t,std::int64_t>, std::unique_ptr<TinyGemm>> tiny_gemms_;
  // mhc_post_tilelang by num_h_blocks.
  std::map<std::string, std::shared_ptr<TilelangLoadedModule>> mhc_post_libraries_;
  std::map<std::string, std::shared_ptr<TilelangLoadedModule>> hc_split_libraries_;
  std::unique_ptr<AotLibrary> hash_topk_library_;
  std::unique_ptr<AotLibrary> marlin_repack_library_;
  std::unique_ptr<AotLibrary> moe_align_library_;
  std::unique_ptr<AotLibrary> paged_mqa_metadata_library_;
  std::unique_ptr<AotLibrary> topk_v2_library_;
  std::optional<c10::OperatorHandle> moe_align_operator_;
  std::unique_ptr<AotLibrary> marlin_moe_library_;
  std::unique_ptr<AotLibrary> marlin_moe_down_library_;
};

}  // namespace qvac_grid
