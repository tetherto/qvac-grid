// Production inputs of the decode-graph memory reserve: server flags parsed
// by server_args.cpp, its ModelRuntimeContext, and the shared function the
// model adapters call. The tier's decode width is capped only by an explicit
// --max-running-requests; the cap applies before EAGLE's default 48 is
// resolved, and the server's own serving default (256) is not a cap.
//
// Usage: qvac_grid_server_memory_args_smoke (no inputs; CPU only)
#include "qvac_grid/entrypoints/server_args.h"
#include <fstream>
#include <iostream>

#include "qvac_grid/managers/scheduler_options.h"
#include "qvac_grid/model_executor/memory_defaults.h"

#include <cmath>
#include <unistd.h>

namespace {

void require(bool condition, const std::string &message) {
  if (!condition)
    throw std::runtime_error(message);
}

qvac_grid::ModelRuntimeContext context_of(const std::filesystem::path &model,
                                          std::vector<std::string> flags) {
  std::vector<std::string> arguments{"qvac_grid_server", "--model", model.string(),
                                     "--artifacts", model.string()};
  arguments.insert(arguments.end(), flags.begin(), flags.end());
  std::vector<char *> argv;
  for (std::string &argument : arguments)
    argv.push_back(argument.data());
  auto args = qvac_grid::parse_server_args(static_cast<int>(argv.size()), argv.data());
  qvac_grid::resolve_server_args(args);
  return qvac_grid::make_runtime_context(args);
}

// The model adapters use this shared decode reserve calculation.
std::int64_t decode_reserve(const qvac_grid::ModelRuntimeContext &context,
                            double gpu_mem_mib) {
  return qvac_grid::decode_cuda_graph_reserve_bs(
      qvac_grid::resolved_rank_server_args(context, gpu_mem_mib));
}

} // namespace

int main() {
  const std::filesystem::path model =
      std::filesystem::current_path() /
      ("qvac_grid_server_memory_args_" + std::to_string(::getpid()));
  try {
    std::filesystem::create_directory(model);
    std::ofstream(model / "config.json") << R"({"model_type":"qwen3_5","architectures":["Qwen3_5ForConditionalGeneration"],"max_position_embeddings":131072})";
    // nvidia-smi memory.total of an H100 80GB HBM3.
    constexpr double h100 = 81559;

    const auto plain = context_of(model, {"--tp-size", "1"});
    // DFLASH-only policies must not silently change/ignore existing served
    // workers; DFLASH itself resolves through the speculative hook (draft
    // required).
    for (const auto& flags : std::vector<std::vector<std::string>>{
             {"--speculative-algorithm", "DFLASH"},
             {"--speculative-dflash-block-size", "16"},
             {"--speculative-draft-window-size", "64"},
             {"--speculative-draft-sink-size", "0"},
             {"--speculative-use-block-verification"},
             {"--speculative-use-rejection-sampling"},
             {"--speculative-draft-attention-backend", "fa3"},
             {"--speculative-draft-attention-backend", ""}}) {
      for (bool eagle : {false, true}) {
        auto input = flags;
        if (eagle) input.insert(input.begin(), {"--speculative-algorithm", "EAGLE"});
        bool rejected = false;
        try { (void)context_of(model, std::move(input)); }
        catch (const std::invalid_argument& e) {
          rejected = std::string(e.what()).find("requires setting --speculative-draft-model-path") != std::string::npos ||
                     std::string(e.what()).find("has no native serving attachment yet") != std::string::npos;
        }
        require(rejected, "unattached speculative CLI policy was silently accepted");
      }
    }
    // A KV capacity at or below the checkpoint context is permitted;
    // scheduler admission bounds requests by the smaller capacity.
    for (const auto budget : {65536, 131072}) {
      const auto limited = context_of(model, {"--max-total-tokens", std::to_string(budget)});
      require(limited.max_total_tokens == budget && limited.max_sequence_length == 131072,
              "explicit KV capacity below/equal context was rejected or changed context");
    }
    require(!plain.schedule.disable_overlap_schedule && plain.schedule.schedule_policy == "fcfs",
            "default scheduler context changed");
    // The model adapters reapply this projection before launching ranks.
    // Parser/wire checks alone miss a dropped ModelRuntimeContext::schedule.
    for (const std::string policy : {"lpm", "random", "fcfs", "dfs-weight", "lof",
                                     "priority", "routing-key", "hrrn"}) {
      const auto scheduled = context_of(model, {
          "--schedule-policy", policy, "--disable-overlap-schedule",
          "--retraction-policy", "priority", "--prefill-max-requests", "3",
          "--num-continuous-decode-steps", "2", "--default-priority-value", "-4",
          "--max-queued-requests", "2"});
      auto rank_args = *scheduled.server_args;
      qvac_grid::apply_schedule_arguments(rank_args, scheduled.schedule);
      require(qvac_grid::serialize_server_args(rank_args) ==
                  qvac_grid::serialize_server_args(*scheduled.server_args),
              "scheduler flags lost at runtime-context handoff for " + policy);
      require(scheduled.schedule.disable_overlap_schedule &&
                  scheduled.schedule.schedule_policy == policy &&
                  scheduled.schedule.retraction_policy == "priority" &&
                  scheduled.schedule.prefill_max_requests == 3 &&
                  scheduled.schedule.num_continuous_decode_steps == 2 &&
                  scheduled.schedule.default_priority_value == -4 &&
                  scheduled.schedule.max_queued_requests == 2,
              "A6 scheduler context differs from parsed flags for " + policy);
    }
    const auto attention = context_of(model, {
        "--attention-backend", "flashinfer", "--prefill-attention-backend", "triton",
        "--decode-attention-backend", "flashinfer"});
    require(attention.backend.attention_backend == "flashinfer" &&
            attention.backend.prefill_attention_backend == "triton" &&
            attention.backend.decode_attention_backend == "flashinfer",
            "per-mode attention flags did not reach the runtime context");
    require(plain.max_running_requests == 256 && !plain.requested_max_running_requests,
            "plain serving default changed");
    require(decode_reserve(plain, h100) == 256, "plain TP1 reserve is not the tier's 256");
    // Unresolved: /server_info reports null; 256 is a placeholder.
    require(qvac_grid::resolved_server_args(*plain.server_args).at("max_running_requests").is_null(),
            "unresolved max_running_requests is not reported as null");

    // EAGLE without the flag: the server resolves 48 running requests, but
    // the reserve keeps the full tier width (fraction 0.830, not 0.835).
    const auto eagle = context_of(model, {"--tp-size", "1", "--speculative-algorithm", "EAGLE"});
    require(eagle.max_running_requests == 48 && !eagle.requested_max_running_requests,
            "EAGLE default max_running_requests is not 48");
    require(qvac_grid::resolved_server_args(*eagle.server_args).at("max_running_requests").integer() == 48,
            "EAGLE's resolved max_running_requests is not reported");
    require(decode_reserve(eagle, h100) == 256, "EAGLE default capped the decode reserve");
    const double fraction = qvac_grid::default_mem_fraction_static(
        {.gpu_mem_mib = h100,
         .activation_tokens = 8192,
         .tp_size = 1,
         .pp_size = 1,
         .decode_graph_max_bs = decode_reserve(eagle, h100),
         .prefill_graph_buckets = static_cast<std::int64_t>(
             qvac_grid::generate_prefill_cuda_graph_batch_sizes(8192).size())});
    require(std::abs(fraction - 0.830) < 1e-12, "EAGLE TP1 H100 fraction is not 0.830");

    // The TP>=4 tier keeps 512 rather than the server's 256 default.
    require(decode_reserve(context_of(model, {"--tp-size", "4"}), h100) == 512,
            "TP4 default reserve is not the tier's 512");
    require(decode_reserve(context_of(model, {"--tp-size", "4", "--speculative-algorithm",
                                              "EAGLE"}),
                           h100) == 512,
            "TP4 EAGLE default reserve is not the tier's 512");

    // An explicit flag caps the default width, never raises it.
    const auto explicit8 = context_of(model, {"--tp-size", "1", "--max-running-requests", "8"});
    require(explicit8.requested_max_running_requests == 8u && decode_reserve(explicit8, h100) == 8,
            "explicit --max-running-requests 8 did not cap the reserve");
    require(decode_reserve(context_of(model, {"--tp-size", "1", "--speculative-algorithm",
                                              "EAGLE", "--max-running-requests", "8"}),
                           h100) == 8,
            "explicit EAGLE --max-running-requests 8 did not cap the reserve");
    require(decode_reserve(context_of(model, {"--tp-size", "1", "--max-running-requests",
                                              "512"}),
                           h100) == 256,
            "explicit --max-running-requests 512 raised the reserve");
    // Explicit bucket lists override the width; disabled graphs reserve none.
    require(decode_reserve(context_of(model, {"--tp-size", "1", "--max-running-requests", "8",
                                              "--cuda-graph-bs-decode", "1", "4", "16"}),
                           h100) == 16,
            "explicit decode buckets did not set the reserve");
    require(decode_reserve(context_of(model, {"--tp-size", "1", "--disable-cuda-graph"}),
                           h100) == 0,
            "disabled decode graphs reserved memory");
    require(decode_reserve(context_of(model, {"--tp-size", "1", "--disable-decode-cuda-graph"}),
                           h100) == 0 &&
                decode_reserve(context_of(model, {"--tp-size", "1",
                                                  "--disable-prefill-cuda-graph"}),
                               h100) == 256,
            "per-phase graph switches changed the wrong reserve");
    std::ofstream(model / "config.json") << R"({"model_type":"deepseek_v41","architectures":["DeepseekV41ForCausalLM"],"max_position_embeddings":131072})";
    const auto automatic = context_of(model, {"--tp-size", "8", "--mem-fraction-static", "0.75"});
    require(automatic.max_total_tokens == 0 && automatic.memory_fraction_static == 0.75,
            "V4.1 automatic sizing was replaced by context+64 or rejected");
    // The DeepSeek V4 model hook's 256 is a resolved limit (V4.1 maps to V4).
    require(automatic.max_running_requests == 256 &&
                qvac_grid::resolved_server_args(*automatic.server_args).at("max_running_requests").integer() == 256,
            "DeepSeek V4 model hook request limit is not resolved");
    // Compressed-KV attention keeps breakable prefill graphs off unless a
    // backend is chosen; `full` is rejected.
    require(automatic.server_args->disable_prefill_cuda_graph &&
                qvac_grid::prefill_cuda_graph_bs(*automatic.server_args, true).empty(),
            "V4.1 prefill CUDA graphs are not off by default");
    const auto breakable = context_of(model, {"--tp-size", "8", "--chunked-prefill-size", "4096",
                                              "--cuda-graph-backend-prefill", "breakable"});
    const auto breakable_bs = qvac_grid::prefill_cuda_graph_bs(*breakable.server_args, true);
    require(!breakable.server_args->disable_prefill_cuda_graph && !breakable_bs.empty() &&
                breakable_bs.back() == 4096,
            "explicit breakable prefill backend did not resolve its buckets");
    require(context_of(model, {"--tp-size", "8", "--cuda-graph-backend-prefill", "disabled"})
                .server_args->disable_prefill_cuda_graph,
            "--cuda-graph-backend-prefill disabled kept prefill graphs");
    bool full_rejected = false;
    try { (void)context_of(model, {"--tp-size", "8", "--cuda-graph-backend-prefill", "full"}); }
    catch (const std::invalid_argument&) { full_rejected = true; }
    require(full_rejected, "--cuda-graph-backend-prefill full was not rejected");
    auto explicit_prefill = *breakable.server_args;
    explicit_prefill.attn_dp_size = 2;
    explicit_prefill.cuda_graph_bs_prefill = {65, 31, 32, 63};
    require(qvac_grid::prefill_cuda_graph_bs(explicit_prefill, true) ==
                std::vector<std::int64_t>{32, 64, 68},
            "explicit prefill tiers did not align to attention TP or deduplicate");
    explicit_prefill.enable_two_batch_overlap = true;
    require(qvac_grid::prefill_cuda_graph_bs(explicit_prefill, true) ==
                std::vector<std::int64_t>{32, 64, 72},
            "explicit prefill tiers did not align to both sub-batches");
    explicit_prefill.disable_prefill_cuda_graph = true;
    require(qvac_grid::prefill_cuda_graph_bs(explicit_prefill, true).empty(),
            "a bucket list re-enabled disabled prefill graphs");
    require(!plain.server_args->disable_prefill_cuda_graph,
            "prefill CUDA graphs were turned off for a model without the compressed-KV rule");
    const auto explicit_v41 = context_of(model, {"--tp-size", "8", "--max-total-tokens", "65536"});
    require(explicit_v41.max_total_tokens == 65536,
            "V4.1 memory-sized worker rejected an explicit capacity below context");
    // DeepSeek V4 shares the compressed-KV rule and serves breakable
    // prefill graphs (attention TP) as V4.1 does.
    std::ofstream(model / "config.json") << R"({"model_type":"deepseek_v4","architectures":["DeepseekV4ForCausalLM"],"max_position_embeddings":131072})";
    require(context_of(model, {"--tp-size", "4"}).server_args->disable_prefill_cuda_graph,
            "V4 prefill CUDA graphs are not off by default");
    const auto v4_breakable = context_of(model, {"--tp-size", "4", "--chunked-prefill-size", "8192",
                                                 "--cuda-graph-backend-prefill", "breakable"});
    const auto v4_bs = qvac_grid::prefill_cuda_graph_bs(*v4_breakable.server_args, true);
    require(!v4_breakable.server_args->disable_prefill_cuda_graph && !v4_bs.empty() &&
                v4_bs.back() == 8192,
            "V4 breakable prefill backend was rejected or did not resolve its buckets");
    std::filesystem::remove_all(model);
    std::cout << "server_memory_args=pass\n";
    return 0;
  } catch (const std::exception &error) {
    std::filesystem::remove_all(model);
    std::cerr << "server_memory_args: " << error.what() << '\n';
    return 1;
  }
}
