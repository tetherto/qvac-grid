// Selection of a package's autotune table by the device it runs on
// (kernels/BUILD.md, "Per-GPU autotune tables"). No GPU: the environments are
// given explicitly.
#include "qvac_grid/kernels/autotune_table.h"

#include <functional>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {

using qvac_grid::AutotuneEnvironment;
using qvac_grid::AutotuneTable;
using qvac_grid::json::parse;

const AutotuneEnvironment kRtx5090{"NVIDIA GeForce RTX 5090", "13.0", "13.1.1", "0.6.18"};
const AutotuneEnvironment kRtxPro6000{"NVIDIA RTX PRO 6000 Blackwell Workstation Edition",
                                      "13.0", "13.1.1", "0.6.18"};

// Two SM120 GPUs, each with its own FlashInfer tactic for the same GEMM.
const char* kTwoTables = R"({"triton_attention":{"block":64},"tables":[
  {"_metadata":{"gpu":"NVIDIA GeForce RTX 5090"},
   "flashinfer":[{"op":"fp8_gemm","runner":"R","m_bucket":4,"n":256,"k":128,"tactic":2}],
   "triton":[{"kernel":"kkt","key":[48],"config":{"BK":64}}]},
  {"_metadata":{"flashinfer_version":"0.6.18","cuda_version":"13.0","cublas_version":"13.1.1",
                "cudnn_version":"92000","cudnn_frontend_version":"1.31.0",
                "gpu":"NVIDIA RTX PRO 6000 Blackwell Workstation Edition"},
   "_source":{"flashinfer_cache_sha256":"abc"},
   "flashinfer":[{"op":"fp8_gemm","runner":"R","m_bucket":4,"n":256,"k":128,"tactic":6}],
   "triton":[{"kernel":"kkt","key":[48],"config":{"BK":32}}]}]})";

void require(bool condition, const std::string& what) {
  if (!condition) throw std::runtime_error(what);
}

void require_rejected(const std::function<void()>& select, const std::string& message,
                      const std::string& what) {
  try {
    select();
  } catch (const std::runtime_error& error) {
    require(std::string(error.what()).find(message) != std::string::npos,
            what + ": unexpected message: " + error.what());
    return;
  }
  throw std::runtime_error(what + ": accepted");
}

}  // namespace

int main() {
  try {
    const auto tables = parse(kTwoTables);

    const AutotuneTable rtx5090(tables, std::vector<AutotuneEnvironment>{kRtx5090});
    require(rtx5090.flashinfer_tactic("fp8_gemm", 3, 256, 128) == 2, "5090 FlashInfer tactic");
    require(rtx5090.triton_config("kkt", "BK", {48}) == 64, "5090 Triton config");
    require(rtx5090.source().is_null(), "5090 table has no source");

    const AutotuneTable pro6000(tables, std::vector<AutotuneEnvironment>{kRtxPro6000});
    require(pro6000.flashinfer_tactic("fp8_gemm", 3, 256, 128) == 6, "PRO 6000 FlashInfer tactic");
    require(pro6000.triton_config("kkt", "BK", {48}) == 32, "PRO 6000 Triton config");
    require(pro6000.metadata().at("gpu").string() == kRtxPro6000.gpu, "PRO 6000 stamp");
    require(pro6000.source().at("flashinfer_cache_sha256").string() == "abc", "PRO 6000 source");

    // Another GPU of the same architecture has no table: refuse, naming it.
    require_rejected([&] {
      (void)AutotuneTable(tables, std::vector<AutotuneEnvironment>{
                                      {"NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition",
                                       "13.0", "13.1.1"}});
    }, "Max-Q", "GPU without a table");
    // A recorded library version that differs is a mismatch ...
    require_rejected([&] {
      (void)AutotuneTable(tables, std::vector<AutotuneEnvironment>{
                                      {kRtxPro6000.gpu, "13.0", "13.2.0"}});
    }, "cublas_version: table \"13.1.1\" vs device \"13.2.0\"", "cuBLAS mismatch");
    // ... while one the stamp does not record is not compared.
    (void)AutotuneTable(tables, std::vector<AutotuneEnvironment>{{kRtx5090.gpu, "13.2", "13.4.0"}});
    // "*" matches anything, as in FlashInfer's stamp check.
    (void)AutotuneTable(parse(R"({"_metadata":{"gpu":"*","cublas_version":"*"},
      "flashinfer":[{"op":"fp8_gemm","runner":"R","m_bucket":1,"n":1,"k":1,"tactic":0}]})"),
      std::vector<AutotuneEnvironment>{kRtx5090});
    // One table serves every local rank, so mixed GPUs are refused.
    require_rejected([&] {
      (void)AutotuneTable(tables, std::vector<AutotuneEnvironment>{kRtx5090, kRtxPro6000});
    }, "no autotune table for this GPU", "mixed GPUs");
    // Two tables for one GPU are ambiguous.
    require_rejected([&] {
      (void)AutotuneTable(parse(R"({"tables":[{"_metadata":{"gpu":"*"}},
                                              {"_metadata":{"gpu":"*"}}]})"),
                          std::vector<AutotuneEnvironment>{kRtx5090});
    }, "more than one", "ambiguous tables");
    // FlashInfer tactics without a stamp cannot be attributed to any GPU.
    require_rejected([&] {
      (void)AutotuneTable(parse(R"({"flashinfer":[
        {"op":"fp8_gemm","runner":"R","m_bucket":1,"n":1,"k":1,"tactic":0}]})"),
                          std::vector<AutotuneEnvironment>{kRtx5090});
    }, "without a \"_metadata\" stamp", "unstamped FlashInfer tactics");
    // An unstamped Triton-only table needs no device (CPU callers): explicit
    // launch parameters mean the same kernel on every GPU of the target.
    const AutotuneTable triton_only(parse(R"({"triton":[
      {"kernel":"kkt","key":[48],"config":{"BK":64}}]})"));
    require(triton_only.triton_config("kkt", "BK") == 64, "unstamped Triton-only table");
    require(triton_only.metadata().is_null(), "unstamped table has no stamp");

    // Triton rows beside per-GPU "tables" apply on every GPU of the target. A
    // GPU without a table keeps them, and only its FlashInfer lookups fail.
    const auto shared = parse(R"({"triton":[
      {"kernel":"kkt","key":[48],"config":{"BK":64}}],"tables":[
      {"_metadata":{"gpu":"NVIDIA GeForce RTX 5090"},
       "flashinfer":[{"op":"fp8_gemm","runner":"R","m_bucket":4,"n":256,"k":128,"tactic":2}],
       "triton":[{"kernel":"kkt","key":[48],"config":{"BK":64}},
                 {"kernel":"kkt","key":[96],"config":{"BK":32}}]}]})");
    const AutotuneTable shared_5090(shared, std::vector<AutotuneEnvironment>{kRtx5090});
    require(shared_5090.flashinfer_tactic("fp8_gemm", 3, 256, 128) == 2, "shared rows: tactic");
    require(shared_5090.triton_config("kkt", "BK", {48}) == 64, "shared rows: shared Triton");
    require(shared_5090.triton_config("kkt", "BK", {96}) == 32, "shared rows: per-GPU Triton");
    const AutotuneTable shared_other(shared, std::vector<AutotuneEnvironment>{kRtxPro6000});
    require(shared_other.triton_config("kkt", "BK", {48}) == 64, "shared rows on another GPU");
    require(shared_other.metadata().is_null(), "no table selected on another GPU");
    require_rejected([&] { (void)shared_other.flashinfer_tactic("fp8_gemm", 3, 256, 128); },
                     "no autotune table for this GPU", "FlashInfer lookup without a table");
    require_rejected([&] {
      (void)shared_other.trtllm_moe_tactic({1, 1, 1, 1, 1}, 8, 1,
                                           AutotuneTable::kTrtllmNvfp4MoeFormats);
    }, "no autotune table for this GPU", "MoE lookup without a table");
    // A per-GPU table may not contradict a shared row.
    require_rejected([&] {
      (void)AutotuneTable(parse(R"({"triton":[{"kernel":"kkt","key":[48],"config":{"BK":64}}],
        "tables":[{"_metadata":{"gpu":"*"},
                   "triton":[{"kernel":"kkt","key":[48],"config":{"BK":32}}]}]})"),
                          std::vector<AutotuneEnvironment>{kRtx5090});
    }, "conflicting Triton autotune results", "conflicting shared row");

    // CuTe tactics are keyed by runner, shape, and bucket.
    const AutotuneTable cute(parse(R"({"_metadata":{"gpu":"*"},"flashinfer":[
      {"op":"mxfp8_gemm","runner":"C","m_bucket":16,"n":256,"k":128,"tactic":[[128,64],1]},
      {"op":"mxfp8_gemm","runner":"C","m_bucket":512,"n":256,"k":128,"tactic":[[256,128],2]},
      {"op":"mxfp8_gemm","runner":"C","m_bucket":16,"n":512,"k":128,"tactic":[[128,64],1]},
      {"op":"mxfp8_gemm","runner":"D","m_bucket":32,"n":256,"k":128,"tactic":[[128,64],1]}]})"),
        std::vector<AutotuneEnvironment>{kRtx5090});
    require(cute.flashinfer_value_buckets("mxfp8_gemm", "C", 256, 128) ==
                std::vector<std::int64_t>({16, 512}), "structured tactic buckets");
    require(cute.flashinfer_value_buckets("mxfp8_gemm", "C", 1024, 128).empty(),
            "no buckets for an untuned shape");

    // Newer packages have MoE pairs or CuTe tuples even without integer GEMMs.
    require_rejected([&] {
      (void)AutotuneTable(parse(R"({"flashinfer_trtllm_moe":[
        {"m_bucket":8,"hidden_size":1,"intermediate_size":1,"num_experts":1,
         "num_local_experts":1,"top_k":1,"tactic":[32,20],
         "extras":["Module","1","1","1","0","17826818","17826818"]}]})"),
          std::vector<AutotuneEnvironment>{kRtx5090});
    }, "without a \"_metadata\" stamp", "unstamped MoE-only tactics");
    require_rejected([&] {
      (void)AutotuneTable(parse(R"({"_metadata":{"gpu":"*","flashinfer_version":"0.7.1"}})"),
          std::vector<AutotuneEnvironment>{{kRtx5090.gpu, "13.0", "13.1.1", "0.7.2"}});
    }, "flashinfer_version", "FlashInfer release mismatch");
    require_rejected([&] {
      (void)AutotuneTable(parse(R"({"_metadata":{"gpu":"*"}})"),
          std::vector<AutotuneEnvironment>{kRtx5090, kRtxPro6000});
    }, "mixed GPU models", "wildcard cannot admit mixed GPU ranks");
    std::cout << "status=pass\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "autotune_device_tables_smoke: FAIL: " << error.what() << '\n';
    return 1;
  }
}
