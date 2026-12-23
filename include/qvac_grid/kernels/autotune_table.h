#pragma once

#include "qvac_grid/utils/json.h"

#include <array>
#include <compare>
#include <cstdint>
#include <functional>
#include <map>
#include <string>
#include <string_view>
#include <tuple>
#include <vector>

namespace qvac_grid {

// The environment a table of autotuner choices was recorded in: the subset of
// FlashInfer's autotuner _metadata that decides what a recorded tactic means
// in this process. A FlashInfer tactic is an index into a list of candidate
// kernels that depends on the GPU (CUTLASS configs, cuBLASLt heuristics) and
// on the libraries, so a table whose stamp disagrees is rejected.
struct AutotuneEnvironment {
  std::string gpu;             // torch.cuda.get_device_name: cudaDeviceProp::name
  std::string cuda_version;    // torch.version.cuda: LibTorch's CUDART_VERSION, "13.0"
  std::string cublas_version;  // loaded cuBLASLt, "major.minor.patch"

  std::string flashinfer_version;  // FlashInfer release of the build's recipes

  // The environment of CUDA device `device` in this process.
  [[nodiscard]] static AutotuneEnvironment current(int device);
};

// Replays the autotuner choices recorded in a package's "tuning" data file.
//
// FlashInfer GEMMs: outside tuning mode the runtime M maps to its bucket
// (map_to_hybrid_bucket_uncapped for mm_fp4 and bmm_fp8), the lookup key
// is (op, bucketed shapes), and a miss uses the fallback: runners[0] with
// tactic -1.
class AutotuneTable final {
 public:
  // Unstamped Triton-only tables never probe CUDA. FlashInfer tables must
  // match the current device, or every explicitly supplied local device.
  explicit AutotuneTable(const json::Value& tuning);
  AutotuneTable(const json::Value& tuning, const std::vector<AutotuneEnvironment>& devices);
  AutotuneTable(const json::Value& tuning, const std::vector<int>& devices);

  [[nodiscard]] const json::Value& metadata() const noexcept { return metadata_; }
  [[nodiscard]] const json::Value& source() const noexcept { return source_; }

  // FlashInfer's map_to_hybrid_bucket_uncapped.
  [[nodiscard]] static std::int64_t hybrid_bucket(std::int64_t m);

  // Tactic of FlashInfer op ("fp4_gemm", "fp8_gemm") for an M x K @ K x N
  // problem, or -1 (the fallback) when no tuning was recorded for that bucket.
  [[nodiscard]] std::int64_t flashinfer_tactic(std::string_view op, std::int64_t m,
                                               std::int64_t n, std::int64_t k) const;

  // Structured tactic `runner` recorded for (op, bucket(M), N, K) (e.g. the
  // CuTe DSL mm_fp4 tuple), or nullptr for the fallback tactic -1.
  [[nodiscard]] const json::Value* flashinfer_tactic_value(std::string_view op,
      std::string_view runner, std::int64_t m, std::int64_t n, std::int64_t k) const;
  // M buckets with a tactic for (op, runner, N, K).
  [[nodiscard]] std::vector<std::int64_t> flashinfer_value_buckets(std::string_view op,
      std::string_view runner, std::int64_t n, std::int64_t k) const;

  // flashinfer::trtllm_fp4_block_scale_moe: [tile_N, config] for the routed
  // row count, or {-1, -1} on a miss. The tuning run passes
  // tune_max_num_tokens=next_power_of_2(rows), so its hybrid mapper never
  // clamps below hybrid_bucket(rows).
  struct TrtllmMoeShape {
    std::int64_t hidden_size, intermediate_size, num_experts, num_local_experts, top_k;
    auto operator<=>(const TrtllmMoeShape&) const = default;
  };
  // `output_width` is the output tensor's second dimension, part of the profile
  // key: hidden_size, or 0 for the do_finalize=False placeholder
  // (alloc_trtllm_moe_output), so a deferred-finalize call only hits entries
  // recorded with that placeholder.
  // `formats` are the runner's activation and weight formats (FlashInfer
  // DtypeTrtllmGen values), part of the profile key: one operation serves
  // several formats, and a config index recorded for one is not valid for
  // another. A row's `extras` (the runner's cache key options) record them;
  // a row normalized without `extras` serves every format of its operation.
  // `op` is the AutoTuner custom op, part of the cache key (rows normalized
  // without one are trtllm_fp4_block_scale_moe winners).
  struct TrtllmMoeFormats {
    std::int64_t activation, weights;
    auto operator<=>(const TrtllmMoeFormats&) const = default;
  };
  static constexpr TrtllmMoeFormats kTrtllmNvfp4MoeFormats{17826818, 17826818};  // E2m1, E2m1
  static constexpr TrtllmMoeFormats kTrtllmMxfp4MoeFormats{17827853, 17826828};  // MxE4m3, MxE2m1
  static constexpr TrtllmMoeFormats kTrtllmFp8MoeFormats{1050629, 1050629};      // E4m3, E4m3
  static constexpr TrtllmMoeFormats kTrtllmBf16MoeFormats{1052672, 1052672};     // Bfloat16, Bfloat16
  static constexpr std::string_view kTrtllmFp4MoeOp = "flashinfer::trtllm_fp4_block_scale_moe";
  static constexpr std::string_view kTrtllmBf16MoeOp = "flashinfer::trtllm_bf16_moe";
  [[nodiscard]] std::array<std::int64_t, 2> trtllm_moe_tactic(const TrtllmMoeShape& shape,
                                                             std::int64_t rows,
                                                             std::int64_t output_width,
                                                             const TrtllmMoeFormats& formats,
                                                             std::string_view op = kTrtllmFp4MoeOp) const;

  // The package module (a tvm_ffi_modules.json id) that runs an unquantized
  // BF16 linear y = x W^T for the exact (M, N, K), recorded by
  // tools/aot/tune_identical_tactics.py only where its output is
  // bit-identical to F.linear's (cuBLAS heuristic) on the stamped GPU and
  // cuBLAS release, and faster. nullptr when there is no entry.
  [[nodiscard]] const std::string* bf16_gemm_module(std::int64_t m, std::int64_t n,
                                                    std::int64_t k) const;
  [[nodiscard]] bool has_bf16_gemm_modules() const noexcept { return !bf16_gemm_modules_.empty(); }
  struct Bf16GemmModule {
    std::int64_t m = 0, n = 0, k = 0;
    std::string module;
  };
  // Every entry, for the bit-identity test.
  [[nodiscard]] std::vector<Bf16GemmModule> bf16_gemm_modules() const;

  // Winning config value `field` (e.g. "BK", "num_warps") Triton's autotuner
  // chose for `kernel`; throws if the package recorded none.
  [[nodiscard]] std::int64_t triton_config(std::string_view kernel,
                                           std::string_view field,
                                           const std::vector<std::int64_t>& key = {}) const;

 private:
  using Environments = std::function<std::vector<AutotuneEnvironment>()>;
  AutotuneTable(const json::Value& tuning, const Environments& devices);
  void load_triton(const json::Value& rows);
  // Throws missing_table_ when no per-GPU table matched this device.
  void require_table() const;
  json::Value metadata_;
  json::Value source_;
  std::map<std::tuple<std::string, std::int64_t, std::int64_t, std::int64_t>,
           std::int64_t>
      flashinfer_;
  std::map<std::tuple<std::string, std::string, std::int64_t, std::int64_t, std::int64_t>,
           json::Value>
      flashinfer_values_;
  // (op, shape, formats, output width, bucket) -> [tile_N, config].
  std::map<std::tuple<std::string, TrtllmMoeShape, TrtllmMoeFormats, std::int64_t, std::int64_t>,
           std::array<std::int64_t, 2>>
      trtllm_moe_;
  std::map<std::pair<std::string, std::vector<std::int64_t>>, json::Value::Object> triton_;
  // (m, n, k) -> module id.
  std::map<std::tuple<std::int64_t, std::int64_t, std::int64_t>, std::string> bf16_gemm_modules_;
  // Set when the tuning file has device-independent Triton rows but no per-GPU
  // table for this device: Triton lookups work, FlashInfer lookups throw it.
  std::string missing_table_;
};

}  // namespace qvac_grid
