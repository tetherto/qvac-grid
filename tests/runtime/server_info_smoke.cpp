#include "qvac_grid/entrypoints/serving_engine.h"
#include <iostream>

int main(int argc, char** argv) {
  try {
    qvac_grid::ServerArgs args;
    args.model_path = "checkpoint";
    args.context_length = 4096;
    args.context_length_explicit = true;
    args.served_model_name = "org/model";
    args.api_key = "user";
    args.admin_api_key = "admin";
    args.cuda_graph_batch_sizes = "1,2,4";
    args.cuda_graph_bs_prefill = {32, 256, 1024};
    args.manifest = "internal-package-path";
    args.applied_model_defaults = qvac_grid::json::parse(R"({"--context-length":{"entry":"fixture","file":"fixture.json","value":4096}})");
    args.launch_command = "server --model checkpoint";
    const auto info = qvac_grid::server_info_json(args,
        qvac_grid::json::Value(qvac_grid::json::Value::Array{qvac_grid::resolved_server_args(args)}));
    const auto value = qvac_grid::json::parse(info);
    if (!value.at("model_defaults").at("enabled").boolean() ||
        value.at("model_defaults").at("applied").at("--context-length").at("entry").string() != "fixture" ||
        value.at("context_length").integer() != 4096 ||
        value.at("api_key").string() != "user" || value.at("admin_api_key").string() != "admin" ||
        value.at("cuda_graph_bs_decode").array().size() != 3 ||
        value.at("cuda_graph_bs_prefill").array().back().integer() != 1024 ||
        !value.at("speculative_algorithm").is_null() || value.object().contains("manifest") ||
        value.at("launch_command").string() != args.launch_command)
      throw std::runtime_error("server-info configuration projection");
    // Publish resolved pools and the default cadence.
    qvac_grid::ServerArgs defaults;
    defaults.model_path = "checkpoint";
    defaults.context_length = 4096;
    defaults.max_running_requests = 256;
    defaults.max_running_requests_unresolved = true;
    qvac_grid::LoadSnapshot load;
    load.max_running_requests = 5;
    load.mamba_available_tokens = 20;
    load.mamba_evictable_tokens = 3;
    load.mamba_used_tokens = 5;
    load.decode_cuda_graph_bs = qvac_grid::json::parse("[1,2,4,5]");
    load.prefill_cuda_graph_bs = qvac_grid::json::parse("[4,8,16]");
    const auto state = qvac_grid::scheduler_internal_state(defaults, load);
    if (state.at("max_mamba_cache_size").integer() != 28 ||
        state.at("effective_max_running_requests_per_dp").integer() != 5 ||
        state.at("decode_cuda_graph_bs").array().back().integer() != 5 ||
        state.at("prefill_cuda_graph_bs").array().back().integer() != 16 ||
        state.at("prefill_decode_interval").integer() != 0)
      throw std::runtime_error("server-info must publish resolved pools and actual capture buckets");
    const auto resolved = qvac_grid::resolved_server_args(defaults);
    if (!resolved.at("context_length").is_null() || !resolved.at("max_running_requests").is_null() ||
        resolved.at("served_model_name").string() != "checkpoint" ||
        resolved.at("moe_runner_backend").string() != "auto" ||
        resolved.at("mamba_full_memory_ratio").number() != 0.9 ||
        resolved.at("swa_full_tokens_ratio").number() != 0.8 ||
        resolved.at("mm_feature_transport").string() != "cpu" ||
        !resolved.at("mm_process_config").object().empty() ||
        !resolved.at("mamba_ssm_dtype").is_null())
      throw std::runtime_error("server-info default resolution");
    const auto card = qvac_grid::json::parse(qvac_grid::model_card_json("org/model", 4096, 123));
    if (card.at("id").string() != "org/model" || card.at("created").integer() != 123 ||
        card.at("max_model_len").integer() != 4096 || !card.at("parent").is_null())
      throw std::runtime_error("model card projection");
    if (argc > 1 && std::string_view(argv[1]) == "--json") std::cout << info << '\n';
    else std::cout << "server_info=pass\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n'; return 1;
  }
}
