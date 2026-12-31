// Replay of FlashInfer autotune winners from package tuning data:
// integer GEMM tactics, structured CuTe DSL tuples and TRT-LLM FP4 MoE pairs.
#include "qvac_grid/kernels/autotune_table.h"
#include "qvac_grid/entrypoints/http_json.h"

#include <iostream>
#include <stdexcept>

int main() {
  try {
    using qvac_grid::AutotuneTable;
    const AutotuneTable table(qvac_grid::json::parse(R"({
      "_metadata":{"gpu":"test-device"},
      "flashinfer":[
        {"op":"fp4_gemm","runner":"CutlassFp4GemmRunner","m_bucket":8,"n":4096,"k":1024,"tactic":5},
        {"op":"fp4_gemm","runner":"CuteDSLFp4GemmRunner","m_bucket":8,"n":2048,"k":4096,
         "tactic":[[128,16],[1,1],true,false,"sm100",8]},
        {"op":"fp4_gemm","runner":"CuteDSLFp4GemmRunner","m_bucket":512,"n":2048,"k":4096,
         "tactic":[[128,128],[2,1],false,false,"sm100",null]}],
      "flashinfer_trtllm_moe":[
        {"m_bucket":8,"hidden_size":4096,"intermediate_size":1024,"num_experts":288,
         "num_local_experts":288,"top_k":8,"tactic":[32,20],
         "extras":["Module","8","288","288","0","17826818","17826818","0","4096","4096","1024","3",
                   "True","0","False","False"]},
        {"m_bucket":768,"hidden_size":4096,"intermediate_size":1024,"num_experts":288,
         "num_local_experts":288,"top_k":8,"tactic":[128,58],
         "extras":["Module","8","288","288","0","17826818","17826818","0","4096","4096","1024","3",
                   "True","0","False","False"]},
        {"m_bucket":16,"hidden_size":4096,"intermediate_size":1024,"num_experts":288,
         "num_local_experts":288,"top_k":8,"output_width":0,"tactic":[8,3],
         "extras":["Module","8","288","288","0","17826818","17826818","0","4096","4096","1024","3",
                   "True","0","False","False"]},
        {"op":"flashinfer::trtllm_bf16_moe","m_bucket":8,"hidden_size":4096,
         "intermediate_size":1024,"num_experts":288,"num_local_experts":288,"top_k":8,
         "output_width":4096,"tactic":[16,7],
         "extras":["Module","8","288","288","0","1052672","1052672","0","4096","4096","1024","3",
                   "True","0","False","False"]},
        {"m_bucket":8,"hidden_size":5120,"intermediate_size":2304,"num_experts":384,
         "num_local_experts":48,"top_k":6,"output_width":5120,"tactic":[128,25],
         "extras":["Module","6","48","384","0","17827853","17826828","0","5120","5120","2304","3",
                   "True","0","False","False"]},
        {"m_bucket":8,"hidden_size":5120,"intermediate_size":2304,"num_experts":384,
         "num_local_experts":48,"top_k":6,"output_width":5120,"tactic":[32,4],
         "extras":["Module","6","48","384","0","17826818","17826818","0","5120","5120","2304","3",
                   "True","0","False","False"]},
        {"m_bucket":16,"hidden_size":5120,"intermediate_size":2304,"num_experts":384,
         "num_local_experts":48,"top_k":6,"output_width":5120,"tactic":[64,9],
         "extras":["Module","6","48","384","0","17827853","17826828","0","5120","5120","2304","3",
                   "True","0","False","False"]}]})"),
        std::vector<qvac_grid::AutotuneEnvironment>{{"test-device", "13.0", "13.1.1"}});
    auto check = [](bool ok, const char* what) { if (!ok) throw std::runtime_error(what); };
    check(table.flashinfer_tactic("fp4_gemm", 5, 4096, 1024) == 5, "integer tactic bucket");
    check(table.flashinfer_tactic("fp4_gemm", 9, 4096, 1024) == -1, "integer tactic miss");
    // Structured winners are runner-scoped and never leak into the integer path.
    check(table.flashinfer_tactic("fp4_gemm", 8, 2048, 4096) == -1, "tuple read as integer");
    const auto* tuple = table.flashinfer_tactic_value("fp4_gemm", "CuteDSLFp4GemmRunner", 7, 2048, 4096);
    check(tuple && qvac_grid::http_json::serialize_json(*tuple) ==
          R"([[128,16],[1,1],true,false,"sm100",8])", "CuTe DSL tuple for bucket 8");
    check(!table.flashinfer_tactic_value("fp4_gemm", "CutlassFp4GemmRunner", 8, 2048, 4096),
          "runner mismatch must miss");
    // map_to_hybrid_bucket_uncapped: 300 -> 512; 257..512 share the bucket.
    check(table.flashinfer_tactic_value("fp4_gemm", "CuteDSLFp4GemmRunner", 300, 2048, 4096) != nullptr,
          "phase-2 hybrid bucket");
    check(!table.flashinfer_tactic_value("fp4_gemm", "CuteDSLFp4GemmRunner", 1024, 2048, 4096),
          "untuned bucket must fall back");
    const AutotuneTable::TrtllmMoeShape glm{4096, 1024, 288, 288, 8};
    const auto nvfp4 = AutotuneTable::kTrtllmNvfp4MoeFormats, mxfp4 = AutotuneTable::kTrtllmMxfp4MoeFormats;
    const auto bf16 = AutotuneTable::kTrtllmBf16MoeFormats;
    check(table.trtllm_moe_tactic(glm, 8, 4096, nvfp4) == std::array<std::int64_t, 2>{32, 20}, "MoE bucket 8");
    check(table.trtllm_moe_tactic(glm, 5, 4096, nvfp4) == std::array<std::int64_t, 2>{32, 20}, "MoE 5 -> bucket 8");
    check(table.trtllm_moe_tactic(glm, 600, 4096, nvfp4) == std::array<std::int64_t, 2>{128, 58}, "MoE 600 -> 768");
    // next_power_of_2(rows) is the tune ceiling, so no clamp to a lower bucket.
    check(table.trtllm_moe_tactic(glm, 9, 4096, nvfp4) == std::array<std::int64_t, 2>{-1, -1}, "MoE miss");
    // The do_finalize=False placeholder output [rows, 0] is a different key.
    check(table.trtllm_moe_tactic(glm, 8, 0, nvfp4) == std::array<std::int64_t, 2>{-1, -1},
          "deferred finalize misses finalized entries");
    check(table.trtllm_moe_tactic(glm, 16, 0, nvfp4) == std::array<std::int64_t, 2>{8, 3},
          "deferred finalize entry");
    check(table.trtllm_moe_tactic(glm, 16, 4096, nvfp4) == std::array<std::int64_t, 2>{-1, -1},
          "finalized call misses deferred entries");
    check(table.trtllm_moe_tactic({4096, 1024, 288, 288, 6}, 8, 4096, nvfp4) == std::array<std::int64_t, 2>{-1, -1},
          "MoE shape mismatch");
    // The AutoTuner custom op is part of the key: a BF16 draft layer with the
    // target's shape never replays the FP4 winner, nor the reverse.
    check(table.trtllm_moe_tactic(glm, 8, 4096, bf16, AutotuneTable::kTrtllmBf16MoeOp) ==
          std::array<std::int64_t, 2>{16, 7}, "BF16 MoE op entry");
    check(table.trtllm_moe_tactic(glm, 16, 0, bf16, AutotuneTable::kTrtllmBf16MoeOp) ==
          std::array<std::int64_t, 2>{-1, -1}, "BF16 MoE misses FP4 entries");
    check(table.trtllm_moe_tactic(glm, 8, 4096, nvfp4, AutotuneTable::kTrtllmFp4MoeOp) ==
          std::array<std::int64_t, 2>{32, 20}, "FP4 MoE ignores BF16 entries");
    // The runner's formats are part of the key: one operation serves NVFP4 and
    // MXFP4 experts of one shape, and their config indices differ.
    const AutotuneTable::TrtllmMoeShape v41{5120, 2304, 384, 48, 6};
    check(table.trtllm_moe_tactic(v41, 8, 5120, mxfp4) == std::array<std::int64_t, 2>{128, 25},
          "MXFP4 MoE entry");
    check(table.trtllm_moe_tactic(v41, 8, 5120, nvfp4) == std::array<std::int64_t, 2>{32, 4},
          "NVFP4 MoE entry");
    check(table.trtllm_moe_tactic(v41, 16, 5120, mxfp4) == std::array<std::int64_t, 2>{64, 9},
          "MXFP4 MoE bucket 16");
    check(table.trtllm_moe_tactic(v41, 16, 5120, nvfp4) == std::array<std::int64_t, 2>{-1, -1},
          "NVFP4 MoE misses MXFP4 entries");
    check(table.trtllm_moe_tactic(glm, 8, 4096, mxfp4) == std::array<std::int64_t, 2>{-1, -1},
          "MXFP4 MoE misses NVFP4 entries of another shape");
    bool rejected = false;
    try {
      AutotuneTable bad(qvac_grid::json::parse(R"({"_metadata":{"gpu":"test-device"},"flashinfer_trtllm_moe":[
        {"m_bucket":8,"hidden_size":1,"intermediate_size":1,"num_experts":1,
         "num_local_experts":1,"top_k":1,"tactic":[1],
         "extras":["Module","1","1","1","0","17826818","17826818"]}]})"),
          std::vector<qvac_grid::AutotuneEnvironment>{{"test-device", "13.0", "13.1.1"}});
    } catch (const std::runtime_error&) { rejected = true; }
    check(rejected, "malformed MoE tactic accepted");
    // A row without extras does not say which formats its config index is for.
    std::string reason;
    try {
      AutotuneTable bad(qvac_grid::json::parse(R"({"_metadata":{"gpu":"test-device"},"flashinfer_trtllm_moe":[
        {"m_bucket":8,"hidden_size":4096,"intermediate_size":1024,"num_experts":288,
         "num_local_experts":288,"top_k":8,"tactic":[32,20]}]})"),
          std::vector<qvac_grid::AutotuneEnvironment>{{"test-device", "13.0", "13.1.1"}});
    } catch (const std::runtime_error& error) { reason = error.what(); }
    check(reason.find("has no extras") != std::string::npos, "MoE row without extras accepted");

    // BF16 GEMM modules: exact (M, N, K) keys naming a package module.
    const AutotuneTable modules(qvac_grid::json::parse(R"({"_metadata":{"gpu":"test-device"},
      "bf16_gemm_modules":[
        {"m":4,"n":96,"k":5120,"module":"bf16_sequential_k_gemm_6_512"},
        {"m":2,"n":48,"k":5120,"module":"other_module"}]})"),
        std::vector<qvac_grid::AutotuneEnvironment>{{"test-device", "13.0", "13.1.1"}});
    check(modules.has_bf16_gemm_modules() && !table.has_bf16_gemm_modules(), "BF16 GEMM rows present");
    const auto* module = modules.bf16_gemm_module(4, 96, 5120);
    check(module && *module == "bf16_sequential_k_gemm_6_512", "BF16 GEMM row module");
    // Exact M: no bucketing, so an unrecorded M runs F.linear.
    check(!modules.bf16_gemm_module(3, 96, 5120) && !modules.bf16_gemm_module(4, 48, 5120),
          "BF16 GEMM miss");
    const auto rows = modules.bf16_gemm_modules();
    check(rows.size() == 2 && rows[0].m == 2 && rows[0].n == 48 && rows[0].module == "other_module",
          "BF16 GEMM rows listed");
    const auto rejects = [](const char* text) {
      try {
        AutotuneTable bad(qvac_grid::json::parse(text),
            std::vector<qvac_grid::AutotuneEnvironment>{{"test-device", "13.0", "13.1.1"}});
      } catch (const std::runtime_error&) { return true; }
      return false;
    };
    check(rejects(R"({"_metadata":{"gpu":"test-device"},"bf16_gemm_modules":[
      {"m":4,"n":96,"k":5120,"module":"a"},{"m":4,"n":96,"k":5120,"module":"b"}]})"),
          "duplicate BF16 GEMM row accepted");
    check(rejects(R"({"_metadata":{"gpu":"test-device"},"bf16_gemm_modules":[
      {"m":0,"n":96,"k":5120,"module":"a"}]})"), "non-positive M accepted");
    check(rejects(R"({"_metadata":{"gpu":"test-device"},"bf16_gemm_modules":[
      {"m":4,"n":96,"k":5120,"module":""}]})"), "empty module accepted");
    // Bit identity to F.linear holds for one GPU and cuBLAS release.
    check(rejects(R"({"bf16_gemm_modules":[{"m":4,"n":96,"k":5120,"module":"a"}]})"),
          "unstamped BF16 GEMM rows accepted");
    std::cout << "AutotuneTable integer/tuple/TRT-LLM MoE/BF16 GEMM module replay pass\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
