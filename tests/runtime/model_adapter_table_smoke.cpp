// Checkpoint-free checks of the architecture -> adapter tables
// (model_adapter.cpp, serving_model_adapter.h).
#include "qvac_grid/model_executor/model_adapter.h"
#include "qvac_grid/model_executor/generation_runtime.h"
#include "qvac_grid/models/qwen4_exp/qwen_model_adapter.h"
#include "qvac_grid/models/dflash/dflash_model.h"
#include "qvac_grid/model_executor/serving_model_adapter.h"
#include "qvac_grid/entrypoints/server_args.h"

#include <cstdlib>
#include <initializer_list>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

int failures = 0;

void expect(bool condition, const std::string& what) {
  if (!condition) {
    std::cerr << "model_adapter_table_smoke: FAIL: " << what << '\n';
    ++failures;
  }
}

template <typename Function>
bool throws(Function&& function) {
  try {
    function();
  } catch (const std::exception&) {
    return true;
  }
  return false;
}

}  // namespace

int main() {
  for (const auto* name : {"DFlashDraftModel", "DFlash2DraftModel"}) {
    const auto adapter = qvac_grid::make_model_adapter(name);
    expect(adapter->architecture() == name && adapter->draft_model_factory() != nullptr,
        std::string(name) + " resolves through the shared draft factory");
    expect(adapter->rank_worker_factory() == nullptr &&
        throws([&] { adapter->create_generation_runtime({}); }),
        std::string(name) + " is draft-only");
  }
  {
    auto config = qvac_grid::json::parse(R"({"hidden_size":128,"num_attention_heads":4,
        "num_hidden_layers":2,"intermediate_size":256})");
    expect(qvac_grid::DFlashModelConfig::from_json(config).vocab_size == 0,
        "vocab-less draft defers vocabulary to target");
    auto fields = config.object();
    fields["vocab_size"] = qvac_grid::json::Value();
    expect(qvac_grid::DFlashModelConfig::from_json(qvac_grid::json::Value(fields)).vocab_size == 0,
        "null draft vocabulary defers to target");
    fields["vocab_size"] = qvac_grid::json::Value(std::int64_t{257});
    expect(qvac_grid::DFlashModelConfig::from_json(qvac_grid::json::Value(fields)).vocab_size == 257,
        "explicit draft vocabulary is retained");
    const auto selected = qvac_grid::find_model_adapter({"UnknownDraft", "DFlash2DraftModel"});
    expect(selected && selected->architecture() == "DFlash2DraftModel",
        "draft architecture resolution skips unknown names in checkpoint order");
    expect(qvac_grid::make_model_adapter("Qwen3_5ForCausalLM")->draft_model_factory() == nullptr,
        "target adapters do not implicitly become external drafts");
  }
  {
    const auto adapter = qvac_grid::make_model_adapter("Glm5NextForConditionalGeneration");
    expect(adapter->runtime_factory_id() == "glm5_next" && !adapter->has_draft_model(),
           "GLM target config/loader adapter is registered without NEXTN");
    for (int n : {4, 8}) {
      qvac_grid::ParallelConfig parallel;
      parallel.tp_size = parallel.attn_dp_size = parallel.ep_size = n;
      for (int rank = 0; rank < n; ++rank) parallel.local_devices.push_back(rank);
      expect(!throws([&] { adapter->validate_parallel_config(parallel); }), "GLM accepts full attention DP and EP");
      parallel.ep_size = 1;
      expect(!throws([&] { adapter->validate_parallel_config(parallel); }), "GLM accepts the EP1 override");
      parallel.attn_dp_size = 1;
      parallel.ep_size = n;
      expect(throws([&] { adapter->validate_parallel_config(parallel); }), "GLM requires attention DP for EP");
    }
    expect(throws([&] { adapter->create_generation_runtime({}); }),
           "incomplete GLM serving fails before device or worker creation");
    expect(throws([] { (void)qvac_grid::make_model_adapter("Glm5NextForConditionalGenerationNextN"); }),
           "GLM NEXTN remains unavailable until G6");
  }
  struct Expected {
    const char* architecture;
    const char* adapter_architecture;
    const char* factory_id;
    std::int64_t default_tp;
  };
  const std::vector<Expected> expected{
      {"Qwen4ExpForConditionalGeneration", "Qwen4ExpForConditionalGeneration",
       "qwen4_exp", 2},
      {"DeepseekV4ForCausalLM", "DeepseekV4ForCausalLM", "deepseek_v4", 4},
      {"DeepseekV4ForCausalLMDSpark", "DeepseekV4ForCausalLM", "deepseek_v4",
       4},
  };
  for (const auto& row : expected) {
    const auto adapter = qvac_grid::make_model_adapter(row.architecture);
    expect(adapter->architecture() == row.adapter_architecture,
           std::string("architecture of ") + row.architecture);
    expect(adapter->runtime_factory_id() == row.factory_id,
           std::string("factory id of ") + row.architecture);
    expect(adapter->default_tensor_parallel_size() == row.default_tp,
           std::string("default tp of ") + row.architecture);
    expect(adapter->rank_worker_factory() != nullptr,
           std::string("rank worker of ") + row.architecture);
    const auto serving = qvac_grid::make_serving_model_adapter(row.architecture);
    expect(serving->architecture() == row.architecture,
           std::string("serving architecture of ") + row.architecture);
  }

  // Checkpoint-free model topology checks: explicit matched EP=TP for Qwen4Exp,
  // with other families retaining their named EP rejection.
  {
    auto parallel = qvac_grid::ParallelConfig::local_tensor_parallel({0, 1});
    const auto qwen = qvac_grid::make_model_adapter("Qwen4ExpForConditionalGeneration");
    expect(throws([&] { qwen->validate_parallel_config(parallel); }),
           "Qwen4Exp rejects mismatched TP2/EP1");
    parallel.ep_size = 2;
    expect(!throws([&] { qwen->validate_parallel_config(parallel); }),
           "Qwen4Exp accepts matched TP2/EP2");
    for (const char* name : {"Qwen3_5ForCausalLM", "Qwen3_5ForConditionalGeneration",
                             "DeepseekV4ForCausalLM", "DeepseekV4ForCausalLMDSpark"}) {
      const auto adapter = qvac_grid::make_model_adapter(name);
      expect(throws([&] { adapter->validate_parallel_config(parallel); }),
             std::string(name) + " rejects EP2");
      parallel.ep_size = 1;
      expect(!throws([&] { adapter->validate_parallel_config(parallel); }),
             std::string(name) + " retains EP1");
      parallel.ep_size = 2;
    }
  }

  {
    qvac_grid::ModelRuntimeContext context;
    expect(qvac_grid::qwen_speculative_steps(context, 4) == 0, "plain has no draft steps");
    context.speculative_algorithm = "EAGLE";  // HTTP resolves NEXTN to EAGLE.
    context.speculative_eagle_topk = 1;
    for (unsigned steps : {1u, 2u, 3u}) {
      context.speculative_num_steps = steps;
      context.speculative_num_draft_tokens = steps + 1;
      expect(qvac_grid::qwen_speculative_steps(context, 4) == steps,
             "upstream draft-token count includes the root");
    }
    expect(throws([&] { (void)qvac_grid::qwen_speculative_steps(context, 3); }),
           "draft width obeys checkpoint compression ratio");
    context.speculative_eagle_topk = 2;
    expect(throws([&] { (void)qvac_grid::qwen_speculative_steps(context, 4); }), "reject draft tree");
    context.speculative_eagle_topk = 1;
    context.speculative_num_draft_tokens = 3;
    expect(throws([&] { (void)qvac_grid::qwen_speculative_steps(context, 4); }), "reject missing root");
    context.speculative_algorithm = "dspark";
    expect(throws([&] { (void)qvac_grid::qwen_speculative_steps(context, 4); }), "reject dspark");
    context.speculative_algorithm = "DFLASH";  // external block draft
    context.speculative_num_draft_tokens = 4;
    expect(qvac_grid::qwen_speculative_steps(context, 4) == 0, "DFLASH has no MTP draft steps");
    context.speculative_num_draft_tokens = 8;
    expect(throws([&] { (void)qvac_grid::qwen_speculative_steps(context, 4); }),
           "DFLASH block obeys checkpoint compression ratio");
    expect(qvac_grid::make_model_adapter("Qwen4ExpForConditionalGeneration")->supports_eagle_draft(),
           "Qwen4Exp advertises EAGLE/NEXTN support");
    expect(qvac_grid::make_model_adapter("Qwen4ExpForConditionalGeneration")
               ->supports_language_model_only(),
           "Qwen4Exp serves --language-model-only without its vision tower");
  }

  // Attention DP with speculation (the TARGET_LAYOUT MTP draft): NEXTN only;
  // DFLASH under DP and DP HiCache are not qualified for this model.
  {
    const auto qwen = qvac_grid::make_model_adapter("Qwen4ExpForConditionalGeneration");
    qvac_grid::ServerArgs args;
    args.speculative_algorithm = "EAGLE";
    expect(qwen->supports_attention_data_parallel_speculation(args),
           "Qwen4Exp serves NEXTN with attention DP");
    args.enable_hierarchical_cache = true;
    expect(!qwen->supports_attention_data_parallel_speculation(args),
           "Qwen4Exp DP NEXTN with HiCache stays rejected");
    args.enable_hierarchical_cache = false;
    args.speculative_algorithm = "DFLASH";
    expect(!qwen->supports_attention_data_parallel_speculation(args),
           "Qwen4Exp DP DFLASH stays rejected");
  }

  // --enable-torch-symm-mem is a TP-group option every model takes; every
  // native family accepts it.
  for (const char* name :
       {"Qwen3_5ForCausalLM", "Qwen3_5ForConditionalGeneration",
        "Qwen4ExpForConditionalGeneration", "DeepseekV4ForCausalLM",
        "DeepseekV4ForCausalLMDSpark", "DeepseekV41ForCausalLM"})
    expect(qvac_grid::make_model_adapter(name)->supports_torch_symm_mem(),
           std::string(name) + " accepts --enable-torch-symm-mem");

  // Only targets with the DFLASH capture hook serve DFLASH, Qwen4Exp included.
  for (const char* name : {"Qwen3_5ForCausalLM", "Qwen3_5ForConditionalGeneration",
                           "Qwen4ExpForConditionalGeneration"}) {
    const auto adapter = qvac_grid::make_model_adapter(name);
    expect(adapter->supports_dflash_target() &&
               !throws([&] { adapter->validate_dflash_target(); }),
           std::string(name) + " accepts DFLASH");
  }
  const auto dflash_refusal = [](const char* name) {
    try {
      qvac_grid::make_model_adapter(name)->validate_dflash_target();
    } catch (const std::invalid_argument& error) {
      return std::string(error.what());
    }
    return std::string();
  };
  // The missing-hook error names the target class: V4.1 is served with
  // DeepseekV4ForCausalLM, and the DSpark class is used only for draft
  // configs, so its native alias is the V4 target.
  for (const auto& [name, t_class] :
       std::initializer_list<std::pair<const char*, const char*>>{
           {"DeepseekV4ForCausalLM", "DeepseekV4ForCausalLM"},
           {"DeepseekV4ForCausalLMDSpark", "DeepseekV4ForCausalLM"},
           {"DeepseekV41ForCausalLM", "DeepseekV4ForCausalLM"}})
    expect(dflash_refusal(name) ==
               "Model " + std::string(t_class) +
                   " implements neither set_dspark_layers_to_capture nor "
                   "set_dflash_layers_to_capture, one of which is required for "
                   "DFLASH/DSPARK.",
           std::string(name) + " refuses DFLASH as T does");

  // Checkpoint order decides; unknown names are skipped.
  const auto first = qvac_grid::find_model_adapter(
      {"UnknownForCausalLM", "DeepseekV4ForCausalLM",
       "Qwen4ExpForConditionalGeneration"});
  expect(first && first->runtime_factory_id() == "deepseek_v4",
         "find_model_adapter picks the first known architecture");
  expect(qvac_grid::find_model_adapter({"UnknownForCausalLM"}) == nullptr,
         "unknown architecture has no adapter");
  expect(throws([] { (void)qvac_grid::make_model_adapter("UnknownForCausalLM"); }),
         "make_model_adapter rejects an unknown architecture");
  expect(throws([] {
           (void)qvac_grid::make_serving_model_adapter("UnknownForCausalLM");
         }),
         "make_serving_model_adapter rejects an unknown architecture");

  const auto by_id = qvac_grid::find_model_adapter_by_factory_id("qwen4_exp");
  expect(by_id && by_id->architecture() == "Qwen4ExpForConditionalGeneration",
         "factory id lookup");
  expect(qvac_grid::find_model_adapter_by_factory_id("missing") == nullptr,
         "unknown factory id");

  // Target MHA split selection is validated before rank-worker launch.
  {
    const auto qwen = qvac_grid::make_model_adapter("Qwen3_5ForConditionalGeneration");
    expect(qwen->supports_attention_backend_split(), "Qwen3.5 supports target backend split");
    for (const auto* prefill : {"flashinfer", "triton", "fa3"}) {
      for (const auto* decode : {"flashinfer", "triton", "fa3"}) {
        qvac_grid::RuntimeBackendArgs args;
        args.attention_backend = "flashinfer";
        args.prefill_attention_backend = prefill;
        args.decode_attention_backend = decode;
        expect(!throws([&] { qwen->validate_backend_args(args); }),
               "Qwen3.5 validates both split backend names");
      }
    }
    for (const auto* backend : {"", "auto", "fa3"}) {
      qvac_grid::RuntimeBackendArgs args;
      args.attention_backend = backend;
      expect(!throws([&] { qwen->validate_backend_args(args); }),
             "Qwen3.5 admits platform defaults and FA3 before device discovery");
    }
    qvac_grid::RuntimeBackendArgs overridden;
    overridden.attention_backend = "fa3";
    overridden.prefill_attention_backend = "triton";
    overridden.decode_attention_backend = "flashinfer";
    expect(!throws([&] { qwen->validate_backend_args(overridden); }),
           "split backends override unused full-attention default");
    qvac_grid::RuntimeBackendArgs invalid;
    invalid.prefill_attention_backend = "fa4";
    expect(throws([&] { qwen->validate_backend_args(invalid); }), "unported prefill backend rejected");
    invalid.prefill_attention_backend.clear();
    invalid.decode_attention_backend = "fa4";
    expect(throws([&] { qwen->validate_backend_args(invalid); }), "unported decode backend rejected");
  }

  // Deterministic inference is supported by both Qwen families.
  {
    qvac_grid::RuntimeBackendArgs deterministic;
    deterministic.enable_deterministic_inference = true;
    deterministic.attention_backend = "fa3";
    const auto qwen =
        qvac_grid::make_model_adapter("Qwen4ExpForConditionalGeneration");
    expect(!throws([&] { qwen->validate_backend_args(deterministic); }),
           "Qwen4Exp accepts --enable-deterministic-inference");
    for (const auto* architecture : {"Qwen3_5ForCausalLM", "Qwen3_5ForConditionalGeneration"}) {
      const auto adapter = qvac_grid::make_model_adapter(architecture);
      for (const auto* backend : {"fa3", "flashinfer", "triton"}) {
        deterministic.attention_backend = backend;
        expect(!throws([&] { adapter->validate_backend_args(deterministic); }),
               "Qwen3.5 accepts deterministic inference with supported attention");
      }
    }
    qvac_grid::RuntimeBackendArgs other_backend;
    other_backend.attention_backend = "triton";
    expect(throws([&] { qwen->validate_backend_args(other_backend); }),
           "Qwen4Exp rejects an attention backend other than fa3");
    qvac_grid::RuntimeBackendArgs flag_only;
    flag_only.enable_deterministic_inference = true;
    const auto deepseek = qvac_grid::make_model_adapter("DeepseekV4ForCausalLM");
    expect(throws([&] { deepseek->validate_backend_args(flag_only); }),
           "DeepSeek V4 rejects --enable-deterministic-inference");
  }

  // --enforce-disable-flashinfer-allreduce-fusion: the Qwen3.5 runtime makes
  // the FlashInfer all-reduce fusion choice; the others reject it.
  {
    qvac_grid::RuntimeBackendArgs fusion_off;
    fusion_off.enforce_disable_flashinfer_allreduce_fusion = true;
    const auto qwen3_5 = qvac_grid::make_model_adapter("Qwen3_5ForCausalLM");
    expect(!throws([&] { qwen3_5->validate_backend_args(fusion_off); }),
           "Qwen3.5 accepts --enforce-disable-flashinfer-allreduce-fusion");
    for (const char* architecture :
         {"Qwen4ExpForConditionalGeneration", "DeepseekV4ForCausalLM"}) {
      const auto adapter = qvac_grid::make_model_adapter(architecture);
      expect(throws([&] { adapter->validate_backend_args(fusion_off); }),
             std::string(architecture) +
                 " rejects --enforce-disable-flashinfer-allreduce-fusion");
    }
  }

  // --fp8-gemm-backend: V4.1 resolves its block-FP8 linears; the others keep
  // rejecting any explicit value.
  {
    const auto v41 = qvac_grid::make_model_adapter("DeepseekV41ForCausalLM");
    for (const char* backend : {"auto", "deep_gemm", "flashinfer_cutedsl"}) {
      qvac_grid::RuntimeBackendArgs args;
      args.fp8_gemm_backend = backend;
      expect(!throws([&] { v41->validate_backend_args(args); }),
             std::string("V4.1 accepts --fp8-gemm-backend ") + backend);
    }
    qvac_grid::RuntimeBackendArgs kv;
    kv.kv_cache_dtype = "fp8_e4m3";
    expect(!throws([&] { v41->validate_backend_args(kv); }), "V4.1 accepts its compressed KV dtype");
    kv.kv_cache_dtype = "fp8_e5m2";
    expect(throws([&] { v41->validate_backend_args(kv); }), "V4.1 rejects E5M2 KV");
    qvac_grid::RuntimeBackendArgs unported;
    unported.fp8_gemm_backend = "triton";
    expect(throws([&] { v41->validate_backend_args(unported); }),
           "V4.1 rejects an unported --fp8-gemm-backend");
    qvac_grid::RuntimeBackendArgs explicit_backend;
    explicit_backend.fp8_gemm_backend = "deep_gemm";
    for (const char* architecture :
         {"DeepseekV4ForCausalLM", "Qwen3_5ForCausalLM", "Glm5NextForConditionalGeneration"}) {
      const auto adapter = qvac_grid::make_model_adapter(architecture);
      expect(throws([&] { adapter->validate_backend_args(explicit_backend); }),
             std::string(architecture) + " rejects --fp8-gemm-backend deep_gemm");
    }
  }

  // Per-mode GDN choices are runner-local; unmigrated families reject them.
  {
    for (const auto* architecture : {"Qwen3_5ForCausalLM", "Qwen4ExpForConditionalGeneration"}) {
      const auto adapter = qvac_grid::make_model_adapter(architecture);
      for (auto member : {&qvac_grid::RuntimeBackendArgs::linear_attn_backend,
                          &qvac_grid::RuntimeBackendArgs::linear_attn_decode_backend,
                          &qvac_grid::RuntimeBackendArgs::linear_attn_prefill_backend,
                          &qvac_grid::RuntimeBackendArgs::linear_attn_verify_backend}) {
        for (const auto* name : {"triton", "flashinfer"}) {
          qvac_grid::RuntimeBackendArgs args;
          args.*member = name;
          expect(!throws([&] { adapter->validate_backend_args(args); }),
                 std::string(architecture) + " accepts explicit GDN " + name);
        }
        qvac_grid::RuntimeBackendArgs args;
        args.*member = "unknown";
        expect(throws([&] { adapter->validate_backend_args(args); }),
               std::string(architecture) + " rejects unknown GDN backend");
      }
    }
    for (const auto* name : {"DeepseekV4ForCausalLM"}) {
      const auto other = qvac_grid::make_model_adapter(name);
      for (auto member : {&qvac_grid::RuntimeBackendArgs::linear_attn_decode_backend,
                          &qvac_grid::RuntimeBackendArgs::linear_attn_verify_backend}) {
        qvac_grid::RuntimeBackendArgs args;
        args.*member = "flashinfer";
        expect(throws([&] { other->validate_backend_args(args); }),
               std::string(name) + " rejects unconnected GDN override");
      }
    }
  }

  {
    const auto adapter = qvac_grid::make_model_adapter("Qwen4ExpForConditionalGeneration");
    qvac_grid::RuntimeBackendArgs args;
    args.enable_deterministic_inference = true;
    args.linear_attn_backend = "flashinfer";
    expect(throws([&] { adapter->validate_backend_args(args); }),
           "Qwen4Exp rejects deterministic FlashInfer prefill inherited from base");
    args.linear_attn_prefill_backend = "auto";
    expect(throws([&] { adapter->validate_backend_args(args); }),
           "Qwen4Exp auto prefill preserves deterministic base-backend validation");
    args.linear_attn_prefill_backend = "triton";
    expect(!throws([&] { adapter->validate_backend_args(args); }),
           "Qwen4Exp accepts deterministic FlashInfer decode with Triton prefill");
    args.linear_attn_prefill_backend = "flashinfer";
    expect(throws([&] { adapter->validate_backend_args(args); }),
           "Qwen4Exp rejects explicit deterministic FlashInfer prefill");
  }

  // --max-mamba-cache-size overrides the Qwen4Exp recurrent pool;
  // --mamba-full-memory-ratio controls the profiled automatic split.
  {
    const auto qwen =
        qvac_grid::make_model_adapter("Qwen4ExpForConditionalGeneration");
    qvac_grid::RuntimeBackendArgs pool;
    pool.max_mamba_cache_size = 40;
    expect(!throws([&] { qwen->validate_backend_args(pool); }),
           "Qwen4Exp accepts --max-mamba-cache-size");
    qvac_grid::RuntimeBackendArgs negative;
    negative.max_mamba_cache_size = -1;
    expect(throws([&] { qwen->validate_backend_args(negative); }),
           "Qwen4Exp rejects a negative --max-mamba-cache-size");
    qvac_grid::RuntimeBackendArgs ratio;
    ratio.mamba_full_memory_ratio = 0.9;
    expect(!throws([&] { qwen->validate_backend_args(ratio); }),
           "Qwen4Exp accepts --mamba-full-memory-ratio");
    qvac_grid::RuntimeBackendArgs negative_ratio;
    negative_ratio.mamba_full_memory_ratio = -0.1;
    expect(throws([&] { qwen->validate_backend_args(negative_ratio); }),
           "Qwen4Exp rejects a negative --mamba-full-memory-ratio");
    const auto deepseek = qvac_grid::make_model_adapter("DeepseekV4ForCausalLM");
    expect(throws([&] { deepseek->validate_backend_args(pool); }),
           "DeepSeek V4 rejects --max-mamba-cache-size");
  }

  // The 64-token unified radix cache: --page-size (forced to 64 for
  // Qwen4Exp), --mamba-track-interval and --mamba-radix-cache-strategy
  // (extra_buffer, auto's resolution).
  {
    const auto qwen =
        qvac_grid::make_model_adapter("Qwen4ExpForConditionalGeneration");
    qvac_grid::RuntimeBackendArgs radix;
    radix.page_size = 64;
    radix.mamba_track_interval = 512;
    radix.mamba_radix_cache_strategy = "extra_buffer";
    expect(!throws([&] { qwen->validate_backend_args(radix); }),
           "Qwen4Exp accepts --page-size 64, --mamba-track-interval, extra_buffer");
    qvac_grid::RuntimeBackendArgs page;
    page.page_size = 1;
    expect(throws([&] { qwen->validate_backend_args(page); }),
           "Qwen4Exp rejects --page-size 1");
    qvac_grid::RuntimeBackendArgs interval;
    interval.mamba_track_interval = 100;
    expect(throws([&] { qwen->validate_backend_args(interval); }),
           "Qwen4Exp rejects a --mamba-track-interval off the 64 grid");
    // validate_mamba_no_buffer: the shared resolution rejects no_buffer at
    // the 64-token pages the adapter reports.
    const auto mamba = qwen->mamba_radix_cache_model({}, radix);
    expect(mamba && mamba->supports_extra_buffer && mamba->page_size == 64 &&
               throws([&] {
                 (void)qvac_grid::resolve_mamba_radix_cache(
                     {.strategy = "no_buffer", .disable_overlap_schedule = true, .model = *mamba});
               }),
           "Qwen4Exp rejects --mamba-radix-cache-strategy no_buffer");
    const auto deepseek = qvac_grid::make_model_adapter("DeepseekV4ForCausalLM");
    qvac_grid::RuntimeBackendArgs other;
    other.mamba_radix_cache_strategy = "extra_buffer";
    expect(throws([&] { deepseek->validate_backend_args(other); }),
           "DeepSeek V4 rejects --mamba-radix-cache-strategy");
  }

  // Both DeepSeek entries accept the shared scheduler surface. Stop at the
  // next startup boundary so these checks need neither checkpoint nor GPU.
  const char* manifest = std::getenv("QVAC_GRID_KERNEL_MANIFEST");
  const std::string saved_manifest = manifest ? manifest : "";
  const bool had_manifest = manifest != nullptr;
  unsetenv("QVAC_GRID_KERNEL_MANIFEST");
  for (const auto* architecture : {"DeepseekV4ForCausalLM", "DeepseekV4ForCausalLMDSpark"}) {
    const auto adapter = qvac_grid::make_model_adapter(architecture);
    for (int option = 0; option < 6; ++option) {
      qvac_grid::ModelRuntimeContext context;
      if (std::string(architecture) == "DeepseekV4ForCausalLMDSpark") {
        context.speculative_algorithm = "dspark";
        context.speculative_num_draft_tokens = 1;
      }
      const char* flag = nullptr;
      switch (option) {
      case 0: context.schedule.schedule_policy = "lpm"; flag = "--schedule-policy"; break;
      case 1: context.schedule.retraction_policy = "priority"; flag = "--retraction-policy"; break;
      case 2: context.schedule.prefill_max_requests = 1; flag = "--prefill-max-requests"; break;
      case 3: context.schedule.default_priority_value = 0; flag = "--default-priority-value"; break;
      case 4: context.schedule.disable_overlap_schedule = true; flag = "--disable-overlap-schedule"; break;
      case 5: context.schedule.num_continuous_decode_steps = 2; flag = "--num-continuous-decode-steps"; break;
      }
      bool accepted = false;
      try { (void)adapter->create_generation_runtime(context); }
      catch (const std::runtime_error& error) {
        accepted = std::string(error.what()) == "DeepSeek runtime has no selected AOT manifest";
      }
      catch (const std::exception&) {}
      expect(accepted, std::string(architecture) + " accepts " + flag);
    }
  }
  if (had_manifest) setenv("QVAC_GRID_KERNEL_MANIFEST", saved_manifest.c_str(), 1);

  if (failures != 0) return 1;
  std::cout << "component=model_adapter_table\nstatus=pass\n";
  return 0;
}
