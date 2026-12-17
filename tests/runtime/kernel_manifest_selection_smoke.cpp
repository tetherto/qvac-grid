#include "qvac_grid/model_loader/kernel_manifest.h"

#include <functional>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {

void require(bool condition, const char* message) {
  if (!condition) throw std::runtime_error(message);
}

void rejected(const std::function<void()>& operation,
              const std::string& expected) {
  try {
    operation();
  } catch (const std::runtime_error& error) {
    require(std::string(error.what()).find(expected) != std::string::npos,
            "unexpected manifest rejection diagnostic");
    return;
  }
  throw std::runtime_error("incompatible AOT specialization was accepted");
}

}  // namespace

int main() {
  try {
    const std::string manifest = R"json({
      "format_version": 2,
      "manifest_id": "deepseek-v4-flash-sm90-tp4-v2",
      "target": "sm90",
      "architectures": ["DeepseekV4ForCausalLM"],
      "upstream_sglang_commit": ")json" + std::string(qvac_grid::KernelManifest::runtime_sglang_commit()) + R"json(",
      "kernels": [{
        "file": "dsv4_attention_decode_b8_tp4.cubin",
        "sha256": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
        "bytes": 4096,
        "symbol": "dsv4_attention_decode",
        "semantic_operation": "dsv4_attention",
        "architecture": "DeepseekV4ForCausalLM",
        "sm_target": "sm90",
        "dtype": "fp8_e4m3",
        "tensor_parallel_size": 4,
        "forward_mode": "decode",
        "selectors": {
          "batch_bucket": 8,
          "page_size": 256,
          "cache_family": "triton",
          "cache_key": "ABC123"
        },
        "num_warps": 4,
        "num_ctas": 1,
        "dynamic_shared_bytes": 16384,
        "launch_pdl": false
      }]
    })json";
    const auto parsed = qvac_grid::KernelManifest::from_json(manifest);
    require(parsed.format_version() == 2, "manifest v2 was not retained");

    qvac_grid::KernelSelection selection;
    selection.operation = "dsv4_attention";
    selection.architecture = "DeepseekV4ForCausalLM";
    selection.sm_target = "sm90";
    selection.dtype = "fp8_e4m3";
    selection.tensor_parallel_size = 4;
    selection.forward_mode = "decode";
    selection.selectors = {{"batch_bucket", "8"},
                           {"cache_family", "triton"},
                           {"cache_key", "ABC123"},
                           {"page_size", "256"}};
    require(parsed.resolve_exact(selection).file ==
                "dsv4_attention_decode_b8_tp4.cubin",
            "exact TP4 specialization did not resolve");
    const auto& upstream = parsed.resolve_cache_artifact(
        "DeepseekV4ForCausalLM", "sm90", 4, "triton", "ABC123");
    require(upstream.file == "dsv4_attention_decode_b8_tp4.cubin" &&
                upstream.artifact_id ==
                    "deepseek-v4-flash-sm90-tp4-v2/"
                    "dsv4_attention_decode_b8_tp4.cubin" &&
                upstream.num_warps == 4 && upstream.num_ctas == 1 &&
                upstream.dynamic_shared_bytes == 16384 &&
                !upstream.launch_pdl,
            "upstream cache identity or launch metadata was not preserved");

    auto independent = parsed.artifacts().front();
    require(!independent.supports_tensor_parallel_size(8), "TP-specialized artifact broadened");
    independent.selectors["tp_independent"] = "true";
    require(independent.supports_tensor_parallel_size(3) &&
                independent.supports_tensor_parallel_size(8) &&
                !independent.supports_tensor_parallel_size(0),
            "TP-independent artifact capability was ignored");

    auto capability_json = manifest;
    const auto selector_start = capability_json.find("\"batch_bucket\"");
    capability_json.insert(selector_start, "\"tp_independent\": \"true\", ");
    const auto capable = qvac_grid::KernelManifest::from_json(capability_json);
    auto generic = selection;
    generic.tensor_parallel_size = 3;
    require(capable.resolve_exact(generic).file == upstream.file,
            "TP capability incorrectly became a shape selector");

    auto wrong_tp = selection;
    wrong_tp.tensor_parallel_size = 2;
    rejected([&] { (void)parsed.resolve_exact(wrong_tp); }, "tp=2");
    auto wrong_architecture = selection;
    wrong_architecture.architecture = "Qwen4ExpForConditionalGeneration";
    rejected([&] { (void)parsed.resolve_exact(wrong_architecture); },
             "architecture=Qwen");
    auto wrong_bucket = selection;
    wrong_bucket.selectors["batch_bucket"] = "4";
    rejected([&] { (void)parsed.resolve_exact(wrong_bucket); },
             "No exact AOT");

    const std::string legacy = R"json({
      "format_version": 1,
      "manifest_id": "legacy",
      "target": "sm90",
      "architectures": ["Qwen4ExpForConditionalGeneration"],
      "upstream_sglang_commit": ")json" + std::string(qvac_grid::KernelManifest::runtime_sglang_commit()) + R"json(",
      "kernels": [{
        "file": "legacy.cubin",
        "sha256": "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",
        "bytes": 1
      }]
    })json";
    const auto legacy_parsed = qvac_grid::KernelManifest::from_json(legacy);
    require(legacy_parsed.resolve("legacy.cubin").bytes == 1,
            "legacy filename adapter stopped resolving");
    rejected([&] { (void)legacy_parsed.resolve_exact(selection); },
             "format-version-2");
    rejected(
        [&] {
          (void)legacy_parsed.resolve_cache_artifact(
              "Qwen4ExpForConditionalGeneration", "sm90", 2, "triton",
              "legacy");
        },
        "format-version-2");

    const std::string runtime_header = R"json(
      "triton_runtime_compile":true,
      "flashinfer_modules":[{"operation":"sampling","abi_kind":"tvm_ffi_safe_call",
        "recipe_sha256":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
        "entrypoints":["__tvm_ffi_sampling"]}],
    )json";
    auto runtime_json=manifest;
    runtime_json.insert(runtime_json.find('{')+1,runtime_header);
    const auto runtime=qvac_grid::KernelManifest::from_json(runtime_json);
    require(runtime.flashinfer_module("sampling").entrypoints.size()==1,"runtime recipe missing");
    rejected([&]{(void)runtime.flashinfer_module("absent");},"absent");
    auto without_sidecar=runtime_json;
    without_sidecar.replace(without_sidecar.find("true"),4,"false");
    rejected([&]{(void)qvac_grid::KernelManifest::from_json(without_sidecar);},"require the compile sidecar");
    auto bad_recipe=runtime_json;
    bad_recipe.replace(bad_recipe.find("aaaaaaaa"),1,"x");
    rejected([&]{(void)qvac_grid::KernelManifest::from_json(bad_recipe);},"invalid or duplicate");
    auto packaged=manifest;
    packaged.replace(packaged.find("dsv4_attention_decode_b8_tp4.cubin"),32,"libflashinfer_sampling.so");
    rejected([&]{(void)qvac_grid::KernelManifest::from_json(packaged);},"must not be packaged");

    std::cout << "kernel_manifest_selection_smoke: PASS\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "kernel_manifest_selection_smoke: FAIL: " << error.what()
              << '\n';
    return 1;
  }
}
