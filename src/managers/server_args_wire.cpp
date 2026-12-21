#include "qvac_grid/entrypoints/server_args.h"
#include "qvac_grid/utils/json.h"
#include <limits>
#include <sstream>
#include <iomanip>
#include <type_traits>

namespace qvac_grid {
namespace {
template<class Args, class F> void fields(Args& args, F&& field) {
  field("enable_hierarchical_cache", args.enable_hierarchical_cache);
  field("hicache_host_memory_mode", args.hicache_host_memory_mode);
  field("hicache_ratio", args.hicache_ratio);
  field("hicache_size", args.hicache_size);
  field("hicache_host_memory_fraction", args.hicache_host_memory_fraction);
  field("hicache_write_policy", args.hicache_write_policy);
  field("hicache_io_backend", args.hicache_io_backend);
  field("hicache_mem_layout", args.hicache_mem_layout);
  field("hicache_storage_backend", args.hicache_storage_backend);
  field("hicache_storage_prefetch_policy", args.hicache_storage_prefetch_policy);
  field("hicache_storage_backend_extra_config", args.hicache_storage_backend_extra_config);
  field("hicache_storage_prefetch_retry_poll_interval", args.hicache_storage_prefetch_retry_poll_interval);
  field("hicache_storage_prefetch_retry_max_attempts", args.hicache_storage_prefetch_retry_max_attempts);
  field("hicache_storage_key_scheme", args.hicache_storage_key_scheme);
  field("hicache_storage_head_partition", args.hicache_storage_head_partition);
  field("hicache_storage_layer_partition", args.hicache_storage_layer_partition);
  field("kv_cache_dtype", args.kv_cache_dtype);
  field("page_size", args.page_size);
  field("attention_backend", args.attention_backend);
  field("prefill_attention_backend", args.prefill_attention_backend);
  field("decode_attention_backend", args.decode_attention_backend);
  field("linear_attn_backend", args.linear_attn_backend);
  field("linear_attn_decode_backend", args.linear_attn_decode_backend);
  field("linear_attn_verify_backend", args.linear_attn_verify_backend);
  field("linear_attn_prefill_backend", args.linear_attn_prefill_backend);
  field("mamba_ssm_dtype", args.mamba_ssm_dtype);
  field("mamba_full_memory_ratio", args.mamba_full_memory_ratio);
  field("mamba_scheduler_strategy", args.mamba_scheduler_strategy);
  field("mamba_radix_cache_strategy", args.mamba_radix_cache_strategy);
  field("mamba_track_interval", args.mamba_track_interval);
  field("hybrid_cache_checkpoints_level", args.hybrid_cache_checkpoints_level);
  field("max_mamba_cache_size", args.max_mamba_cache_size);
  field("enable_linear_replayssm", args.enable_linear_replayssm);
  field("linear_replayssm_cache_len", args.linear_replayssm_cache_len);
  field("enable_linear_replayssm_spec", args.enable_linear_replayssm_spec);
  field("fp4_gemm_backend", args.fp4_gemm_backend);
  field("fp8_gemm_backend", args.fp8_gemm_backend);
  field("bf16_gemm_backend", args.bf16_gemm_backend);
  field("moe_runner_backend", args.moe_runner_backend);
  field("speculative_moe_runner_backend", args.speculative_moe_runner_backend);
  field("quantization", args.quantization);
  field("random_seed", args.random_seed);
  field("sampling_backend", args.sampling_backend);
  field("enable_deterministic_inference", args.enable_deterministic_inference);
  field("enforce_disable_flashinfer_allreduce_fusion", args.enforce_disable_flashinfer_allreduce_fusion);
  field("kernel_bundle", args.kernel_bundle);
  field("kernel_bundle_record_dir", args.kernel_bundle_record_dir);
  field("kernel_bundle_install_root", args.kernel_bundle_install_root);
  field("triton_compile_python", args.triton_compile_python);
  field("triton_compile_sglang_source", args.triton_compile_sglang_source);
  field("triton_compile_cache_dir", args.triton_compile_cache_dir);
  field("model_path", args.model_path);
  field("artifact_directory", args.artifact_directory);
  field("host", args.host);
  field("port", args.port);
  field("maximum_connections", args.maximum_connections);
  field("tp_size", args.tp_size);
  field("base_gpu_id", args.base_gpu_id);
  field("ep_size", args.ep_size);
  field("dp_size", args.dp_size);
  field("attn_dp_size", args.attn_dp_size);
  field("enable_dp_attention", args.enable_dp_attention);
  field("load_balance_method", args.load_balance_method);
  field("enable_dp_attention_local_control_broadcast", args.enable_dp_attention_local_control_broadcast);
  field("enable_dp_lm_head", args.enable_dp_lm_head);
  field("enable_fused_indexer_prefill", args.enable_fused_indexer_prefill);
  field("enable_fused_hc_up_mix", args.enable_fused_hc_up_mix);
  field("enable_fused_hc_combine_gate", args.enable_fused_hc_combine_gate);
  field("enable_split_k_qsa_decode", args.enable_split_k_qsa_decode);
  field("enable_tbo_fused_moe_finalize", args.enable_tbo_fused_moe_finalize);
  field("moe_layout_prefill_switch_tokens", args.moe_layout_prefill_switch_tokens);
  field("enable_two_batch_overlap", args.enable_two_batch_overlap);
  field("tbo_token_distribution_threshold", args.tbo_token_distribution_threshold);
  field("pp_size", args.pp_size);
  field("cp_size", args.cp_size);
  field("context_length", args.context_length);
  field("context_length_explicit", args.context_length_explicit);
  field("max_total_tokens", args.max_total_tokens);
  field("max_total_tokens_explicit", args.max_total_tokens_explicit);
  field("max_running_requests", args.max_running_requests);
  field("schedule_policy", args.schedule_policy);
  field("retraction_policy", args.retraction_policy);
  field("prefill_max_requests", args.prefill_max_requests);
  field("num_continuous_decode_steps", args.num_continuous_decode_steps);
  field("default_priority_value", args.default_priority_value);
  field("disable_overlap_schedule", args.disable_overlap_schedule);
  field("max_queued_requests", args.max_queued_requests);
  field("max_prefill_tokens", args.max_prefill_tokens);
  field("chunked_prefill_size", args.chunked_prefill_size);
  field("original_chunked_prefill_size", args.original_chunked_prefill_size);
  field("mem_fraction_static", args.mem_fraction_static);
  field("served_model_name", args.served_model_name);
  field("file_storage_path", args.file_storage_path);
  field("sampling_defaults", args.sampling_defaults);
  field("enable_cache_report", args.enable_cache_report);
  field("enable_metrics", args.enable_metrics);
  field("skip_server_warmup", args.skip_server_warmup);
  field("trust_remote_code", args.trust_remote_code);
  field("swa_full_tokens_ratio", args.swa_full_tokens_ratio);
  field("grammar_backend", args.grammar_backend);
  field("reasoning_parser", args.reasoning_parser);
  field("tool_call_parser", args.tool_call_parser);
  field("chat_template", args.chat_template);
  field("default_chat_template_kwargs", args.default_chat_template_kwargs);
  field("disable_cuda_graph", args.disable_cuda_graph);
  field("disable_decode_cuda_graph", args.disable_decode_cuda_graph);
  field("disable_prefill_cuda_graph", args.disable_prefill_cuda_graph);
  field("disable_cuda_graph_padding", args.disable_cuda_graph_padding);
  field("disable_custom_all_reduce", args.disable_custom_all_reduce);
  field("enable_torch_symm_mem", args.enable_torch_symm_mem);
  field("cuda_graph_batch_sizes", args.cuda_graph_batch_sizes);
  field("cuda_graph_bs_prefill", args.cuda_graph_bs_prefill);
  field("cuda_graph_max_bs_decode", args.cuda_graph_max_bs_decode);
  field("cuda_graph_max_bs_prefill", args.cuda_graph_max_bs_prefill);
  field("disable_radix_cache", args.disable_radix_cache);
  field("enable_priority_scheduling", args.enable_priority_scheduling);
  field("disable_priority_preemption", args.disable_priority_preemption);
  field("schedule_low_priority_values_first", args.schedule_low_priority_values_first);
  field("schedule_conservativeness", args.schedule_conservativeness);
  field("enable_mixed_chunk", args.enable_mixed_chunk);
  field("enable_exact_chunk_fill", args.enable_exact_chunk_fill);
  field("disable_overlap_after_prefill", args.disable_overlap_after_prefill);
  field("prefill_decode_interval", args.prefill_decode_interval);
  field("enable_prefill_delayer", args.enable_prefill_delayer);
  field("prefill_delayer_max_delay_passes", args.prefill_delayer_max_delay_passes);
  field("prefill_delayer_token_usage_low_watermark", args.prefill_delayer_token_usage_low_watermark);
  field("prefill_delayer_queue_min_ratio", args.prefill_delayer_queue_min_ratio);
  field("prefill_delayer_max_delay_ms", args.prefill_delayer_max_delay_ms);
  field("prefill_delayer_max_wait_ms", args.prefill_delayer_max_wait_ms);
  field("prefill_delayer_lone_wait_ms", args.prefill_delayer_lone_wait_ms);
  field("priority_scheduling_preemption_threshold", args.priority_scheduling_preemption_threshold);
  field("maximum_http_requests", args.maximum_http_requests);
  field("max_batch_reqs_per_http_req", args.max_batch_reqs_per_http_req);
  field("maximum_request_bytes", args.maximum_request_bytes);
  field("api_key", args.api_key);
  field("admin_api_key", args.admin_api_key);
  field("launch_command", args.launch_command);
  field("disable_model_defaults", args.disable_model_defaults);
  field("model_defaults_dir", args.model_defaults_dir);
  field("explicit_server_options", args.explicit_server_options);
  field("applied_model_defaults", args.applied_model_defaults);
  field("chat_parsers", args.chat_parsers);
  field("cors_allow_origin", args.cors_allow_origin);
  field("request_waiting_timeout_seconds", args.request_waiting_timeout_seconds);
  field("request_running_timeout_seconds", args.request_running_timeout_seconds);
  field("stream_idle_timeout_seconds", args.stream_idle_timeout_seconds);
  field("watchdog_timeout", args.watchdog_timeout);
  field("speculative_algorithm", args.speculative_algorithm);
  field("speculative_draft_model_path", args.speculative_draft_model_path);
  field("speculative_num_draft_tokens", args.speculative_num_draft_tokens);
  field("speculative_num_steps", args.speculative_num_steps);
  field("speculative_eagle_topk", args.speculative_eagle_topk);
  field("speculative_dflash_block_size", args.speculative_dflash_block_size);
  field("speculative_draft_window_size", args.speculative_draft_window_size);
  field("speculative_draft_sink_size", args.speculative_draft_sink_size);
  field("speculative_use_block_verification", args.speculative_use_block_verification);
  field("speculative_use_rejection_sampling", args.speculative_use_rejection_sampling);
  field("speculative_draft_attention_backend", args.speculative_draft_attention_backend);
  field("speculative_draft_kv_cache_dtype", args.speculative_draft_kv_cache_dtype);
  field("speculative_dflash_draft_kv_ring", args.speculative_dflash_draft_kv_ring);
  field("speculative_ngram_min_bfs_breadth", args.speculative_ngram_min_bfs_breadth);
  field("speculative_ngram_max_bfs_breadth", args.speculative_ngram_max_bfs_breadth);
  field("speculative_ngram_match_type", args.speculative_ngram_match_type);
  field("speculative_ngram_max_trie_depth", args.speculative_ngram_max_trie_depth);
  field("speculative_ngram_capacity", args.speculative_ngram_capacity);
  field("speculative_ngram_external_corpus_path", args.speculative_ngram_external_corpus_path);
  field("speculative_ngram_external_sam_budget", args.speculative_ngram_external_sam_budget);
  field("speculative_ngram_external_corpus_max_tokens", args.speculative_ngram_external_corpus_max_tokens);
  field("speculative_adaptive", args.speculative_adaptive);
  field("speculative_adaptive_config", args.speculative_adaptive_config);
  field("speculative_adaptive_policy", args.speculative_adaptive_policy);
  field("max_running_requests_explicit", args.max_running_requests_explicit);
  field("max_running_requests_unresolved", args.max_running_requests_unresolved);
  field("requested_max_running_requests", args.requested_max_running_requests);
  field("manifest", args.manifest);
  field("kernel_paths", args.kernel_paths);
  field("layer_limit", args.layer_limit);
  field("is_multimodal", args.is_multimodal);
  field("enable_multimodal", args.enable_multimodal);
  field("language_model_only", args.language_model_only);
  field("mm_attention_backend", args.mm_attention_backend);
  field("engram_config", args.engram_config);
  field("enable_decoder_swa_bounded_replay", args.enable_decoder_swa_bounded_replay);
  field("mm_process_config", args.mm_process_config);
  field("mm_processor_worker_num", args.mm_processor_worker_num);
  field("mm_io_worker_num", args.mm_io_worker_num);
  field("allowed_media_domains", args.allowed_media_domains);
  field("media_url_max_file_size_mb", args.media_url_max_file_size_mb);
  field("mm_preprocess_cache_size_mb", args.mm_preprocess_cache_size_mb);
  field("trust_mm_content_hashes", args.trust_mm_content_hashes);
  field("limit_mm_data_per_request", args.limit_mm_data_per_request);
  field("image_processor_backend", args.image_processor_backend);
  field("disable_fast_image_processor", args.disable_fast_image_processor);
  field("mm_feature_transport", args.mm_feature_transport);
  field("cuda_graph_max_bs", args.cuda_graph_max_bs);
  field("prefill_cuda_graph_bs", args.prefill_cuda_graph_bs);
}
template<class T> json::Value encode(const T& value) {
  if constexpr (std::is_same_v<T, bool>) return json::Value(value);
  else if constexpr (std::is_integral_v<T>) {
    if constexpr (std::is_unsigned_v<T>)
      if (value > static_cast<T>(std::numeric_limits<std::int64_t>::max()))
        throw std::invalid_argument("ServerArgs integer exceeds wire range");
    return json::Value(static_cast<std::int64_t>(value));
  } else if constexpr (std::is_floating_point_v<T>) return json::Value(value);
  else if constexpr (std::is_same_v<T, std::string>) return json::Value(value);
  else if constexpr (std::is_same_v<T, std::filesystem::path>) return json::Value(value.string());
  else if constexpr (std::is_same_v<T, json::Value>) return value;
  else if constexpr (std::is_same_v<T, std::optional<bool>> || std::is_same_v<T, std::optional<std::uint64_t>> ||
                     std::is_same_v<T, std::optional<std::int64_t>> || std::is_same_v<T, std::optional<double>> ||
                     std::is_same_v<T, std::optional<std::string>> ||
                     std::is_same_v<T, std::optional<std::filesystem::path>>)
    return value ? encode(*value) : json::Value();
  else if constexpr (std::is_same_v<T, std::vector<std::int64_t>> || std::is_same_v<T, std::vector<std::string>>) {
    json::Value::Array array;
    for (auto v : value) array.push_back(encode(v));
    return json::Value(std::move(array));
  } else {
    json::Value::Object object;
    for (const auto& [k, v] : value) object.emplace(k, encode(v));
    return json::Value(std::move(object));
  }
}
template<class T> void decode(const json::Value& value, T& out) {
  if constexpr (std::is_same_v<T, bool>) out = value.boolean();
  else if constexpr (std::is_integral_v<T>) {
    const auto n = value.integer();
    if constexpr (std::is_unsigned_v<T>) {
      if (n < 0 || static_cast<std::uint64_t>(n) > std::numeric_limits<T>::max())
        throw std::invalid_argument("ServerArgs integer out of range");
    } else if (n < std::numeric_limits<T>::min() || n > std::numeric_limits<T>::max())
      throw std::invalid_argument("ServerArgs integer out of range");
    out = static_cast<T>(n);
  } else if constexpr (std::is_floating_point_v<T>) out = value.number();
  else if constexpr (std::is_same_v<T, std::string> || std::is_same_v<T, std::filesystem::path>) out = value.string();
  else if constexpr (std::is_same_v<T, json::Value>) out=value;
  else if constexpr (std::is_same_v<T, std::optional<bool>> || std::is_same_v<T, std::optional<std::uint64_t>> ||
                     std::is_same_v<T, std::optional<std::int64_t>> || std::is_same_v<T, std::optional<double>> ||
                     std::is_same_v<T, std::optional<std::string>> ||
                     std::is_same_v<T, std::optional<std::filesystem::path>>) {
    if (value.is_null()) out.reset();
    else { typename T::value_type n; decode(value, n); out = n; }
  } else if constexpr (std::is_same_v<T, std::vector<std::int64_t>>) {
    out.clear(); for (const auto& v : value.array()) out.push_back(v.integer());
  } else if constexpr (std::is_same_v<T, std::vector<std::string>>) {
    out.clear(); for (const auto& v : value.array()) out.push_back(v.string());
  } else {
    out.clear(); for (const auto& [k,v] : value.object()) out.emplace(k,v.string());
  }
}
std::string dump(const json::Value& value) {
  if (value.is_null()) return "null";
  if (value.is_boolean()) return value.boolean() ? "true" : "false";
  if (value.is_string()) return json::quote_string(value.string());
  if (value.is_integer_literal()) return value.integer_literal();
  if (value.is_number()) {
    std::ostringstream out; out << std::setprecision(17) << value.number();
    auto result=out.str();
    if(result.find_first_of(".eE")==std::string::npos) result+=".0";
    return result;
  }
  std::string out = value.is_array() ? "[" : "{";
  bool first = true;
  auto comma = [&] { if (!first) out += ','; first = false; };
  if (value.is_array()) for (const auto& v : value.array()) { comma(); out += dump(v); }
  else for (const auto& [k,v] : value.object()) { comma(); out += json::quote_string(k) + ':' + dump(v); }
  return out + (value.is_array() ? "]" : "}");
}
} // namespace
std::string serialize_server_args(const ServerArgs& args) {
  json::Value::Object object;
  fields(args, [&](const char* key, const auto& value) { object.emplace(key, encode(value)); });
  return dump(json::Value(std::move(object)));
}
json::Value resolved_server_args(const ServerArgs& args) {
  json::Value::Object object;
  fields(args, [&](std::string_view key, const auto& value) {
    // Rank transport also carries package paths and parser bookkeeping.
    // Those are internal, not configuration fields or public server state.
    for (const auto internal : {
        "artifact_directory", "maximum_connections", "context_length_explicit",
        "max_total_tokens_explicit", "max_running_requests_explicit",
        "max_running_requests_unresolved", "maximum_http_requests", "maximum_request_bytes", "cors_allow_origin",
        "max_batch_reqs_per_http_req",
        "request_waiting_timeout_seconds", "request_running_timeout_seconds",
        "stream_idle_timeout_seconds", "requested_max_running_requests", "manifest",
        "disable_model_defaults", "model_defaults_dir", "explicit_server_options", "applied_model_defaults",
        "chat_parsers",
        "kernel_paths", "layer_limit", "mamba_scheduler_strategy", "cuda_graph_max_bs",
        "original_chunked_prefill_size",
        "prefill_cuda_graph_bs", "triton_compile_python", "triton_compile_sglang_source",
        "triton_compile_cache_dir", "kernel_bundle", "kernel_bundle_record_dir", "kernel_bundle_install_root", "launch_command",
        // Listed as omitted by runtime/server_info_schema.json.
        "speculative_moe_runner_backend"})
      if (key == internal) return;
    object.emplace(std::string(key), encode(value));
  });
  object["default_chat_template_kwargs"] = args.default_chat_template_kwargs.empty()
      ? json::Value() : json::parse(args.default_chat_template_kwargs);
  // The cuda_graph_batch_sizes CSV is reported as cuda_graph_bs_decode.
  object.erase("cuda_graph_batch_sizes");
  json::Value::Array buckets;
  std::istringstream input(args.cuda_graph_batch_sizes);
  std::string token;
  while (std::getline(input, token, ','))
    buckets.emplace_back(static_cast<std::int64_t>(std::stoll(token)));
  object.emplace("cuda_graph_bs_decode", buckets.empty() ? json::Value() : json::Value(std::move(buckets)));
  if (args.cuda_graph_bs_prefill.empty()) object["cuda_graph_bs_prefill"] = json::Value();
  // C++ uses empty strings / zero for optional fields before resolution.
  for (const auto key : {"api_key", "admin_api_key", "served_model_name", "reasoning_parser",
      "tool_call_parser", "chat_template", "prefill_attention_backend", "decode_attention_backend",
      "linear_attn_decode_backend", "linear_attn_prefill_backend", "linear_attn_verify_backend",
      "mm_attention_backend", "mm_feature_transport", "quantization", "speculative_draft_model_path",
      "speculative_adaptive_config", "speculative_draft_attention_backend", "mamba_ssm_dtype"}) {
    auto& value = object.at(key);
    if (value.is_string() && value.string().empty()) value = json::Value();
  }
  for (const auto key : {"max_total_tokens", "max_mamba_cache_size", "cuda_graph_max_bs_decode",
      "cuda_graph_max_bs_prefill"}) {
    auto& value = object.at(key);
    if (value.is_integer() && value.integer() == 0) value = json::Value();
  }
  if (args.max_running_requests_unresolved) object["max_running_requests"] = json::Value();
  // Resolved defaults for values left "auto" until the runtime uses them.
  // --context-length stays None unless given; the scheduler derives the
  // checkpoint length.
  if (!args.context_length_explicit) object["context_length"] = json::Value();
  if (args.served_model_name.empty()) object["served_model_name"] = json::Value(args.model_path.string());
  if (args.moe_runner_backend.empty()) object["moe_runner_backend"] = json::Value(std::string("auto"));
  if (args.mamba_full_memory_ratio == 0.) object["mamba_full_memory_ratio"] = json::Value(0.9);
  if (!args.swa_full_tokens_ratio) object["swa_full_tokens_ratio"] = json::Value(0.8);
  if (args.mm_feature_transport.empty()) object["mm_feature_transport"] = json::Value(std::string("cpu"));
  if (args.mm_process_config.is_null()) object["mm_process_config"] = json::Value(json::Value::Object{});
  // Deterministic inference and model-specific adjustments; the runtime context
  // and adapters apply the same rules.
  if (args.enable_deterministic_inference) {
    object["enforce_disable_flashinfer_allreduce_fusion"] = json::Value(true);
    if (args.tp_size > 1) {
      object["disable_custom_all_reduce"] = json::Value(true);
      object["enable_torch_symm_mem"] = json::Value(false);
    }
  }
  // The deprecated enable_dp_attention flag reports whether attention DP runs,
  // so a serialized config resolves the same layout.
  object["enable_dp_attention"] = json::Value(args.attn_dp_size > 1);
  if (args.speculative_algorithm.empty() || args.speculative_algorithm == "none") {
    object["speculative_algorithm"] = json::Value();
    for (const auto key : {"speculative_num_steps", "speculative_num_draft_tokens", "speculative_eagle_topk"})
      object[key] = json::Value();
  } else if (args.speculative_algorithm == "dspark")
    object["speculative_algorithm"] = json::Value(std::string("DSPARK"));
  // Internal launch qualification does not expose new feature-off API fields.
  if (args.speculative_algorithm != "DFLASH")
    for (const auto key : {"speculative_dflash_block_size", "speculative_draft_window_size",
                          "speculative_draft_sink_size", "speculative_use_block_verification",
                          "speculative_use_rejection_sampling",
                          "speculative_draft_attention_backend", "speculative_draft_kv_cache_dtype",
                          "speculative_dflash_draft_kv_ring"})
      object.erase(key);
  return json::Value(std::move(object));
}
ServerArgs deserialize_server_args(std::string_view payload) {
  const auto root = json::parse(payload);
  ServerArgs args;
  std::size_t count = 0;
  fields(args, [&](const char* key, auto& value) { decode(root.at(key), value); ++count; });
  if (root.object().size() != count) throw std::invalid_argument("unknown ServerArgs wire field");
  return args;
}
void apply_schedule_arguments(ServerArgs& args, const ScheduleArguments& schedule) {
  args.enable_metrics = schedule.enable_metrics;
  args.schedule_policy = schedule.schedule_policy;
  args.retraction_policy = schedule.retraction_policy;
  args.prefill_max_requests = schedule.prefill_max_requests;
  args.num_continuous_decode_steps = schedule.num_continuous_decode_steps;
  args.default_priority_value = schedule.default_priority_value;
  args.disable_overlap_schedule = schedule.disable_overlap_schedule;
  args.max_prefill_tokens = schedule.max_prefill_tokens;
  args.max_queued_requests = schedule.max_queued_requests;
  args.enable_priority_scheduling = schedule.enable_priority_scheduling;
  args.disable_priority_preemption = schedule.disable_priority_preemption;
  args.schedule_low_priority_values_first = schedule.schedule_low_priority_values_first;
  args.priority_scheduling_preemption_threshold = schedule.priority_scheduling_preemption_threshold;
  args.enable_mixed_chunk = schedule.enable_mixed_chunk;
  args.enable_exact_chunk_fill = schedule.exact_chunk_fill;
  args.disable_overlap_after_prefill = schedule.disable_overlap_after_prefill;
  args.prefill_decode_interval = schedule.prefill_decode_interval;
  args.enable_prefill_delayer = schedule.enable_prefill_delayer;
  args.prefill_delayer_max_delay_passes = schedule.prefill_delayer_max_delay_passes;
  args.prefill_delayer_token_usage_low_watermark = schedule.prefill_delayer_token_usage_low_watermark;
  args.prefill_delayer_queue_min_ratio = schedule.prefill_delayer_queue_min_ratio;
  args.prefill_delayer_max_delay_ms = schedule.prefill_delayer_max_delay_ms;
  args.prefill_delayer_max_wait_ms = schedule.prefill_delayer_max_wait_ms;
  args.prefill_delayer_lone_wait_ms = schedule.prefill_delayer_lone_wait_ms;
  args.schedule_conservativeness = schedule.schedule_conservativeness;
  args.disable_cuda_graph = schedule.disable_cuda_graph;
  args.disable_decode_cuda_graph = schedule.disable_decode_cuda_graph;
  args.disable_prefill_cuda_graph = schedule.disable_prefill_cuda_graph;
  args.mem_fraction_static = schedule.mem_fraction_static;
  args.grammar_backend = schedule.grammar_backend;
  args.reasoning_parser = schedule.reasoning_parser;
  args.watchdog_timeout = schedule.watchdog_timeout;
}
ScheduleArguments schedule_arguments(const ServerArgs& args) {
  ScheduleArguments schedule;
  schedule.enable_metrics = args.enable_metrics;
  schedule.schedule_policy = args.schedule_policy;
  schedule.retraction_policy = args.retraction_policy;
  schedule.prefill_max_requests = args.prefill_max_requests;
  schedule.num_continuous_decode_steps = args.num_continuous_decode_steps;
  schedule.default_priority_value = args.default_priority_value;
  schedule.disable_overlap_schedule = args.disable_overlap_schedule;
  schedule.max_prefill_tokens = args.max_prefill_tokens;
  schedule.max_queued_requests = args.max_queued_requests;
  schedule.enable_priority_scheduling = args.enable_priority_scheduling;
  schedule.disable_priority_preemption = args.disable_priority_preemption;
  schedule.schedule_low_priority_values_first = args.schedule_low_priority_values_first;
  schedule.priority_scheduling_preemption_threshold = args.priority_scheduling_preemption_threshold;
  schedule.enable_mixed_chunk = args.enable_mixed_chunk;
  schedule.exact_chunk_fill = args.enable_exact_chunk_fill;
  schedule.disable_overlap_after_prefill = args.disable_overlap_after_prefill;
  schedule.prefill_decode_interval = args.prefill_decode_interval;
  schedule.enable_prefill_delayer = args.enable_prefill_delayer;
  schedule.prefill_delayer_max_delay_passes = args.prefill_delayer_max_delay_passes;
  schedule.prefill_delayer_token_usage_low_watermark = args.prefill_delayer_token_usage_low_watermark;
  schedule.prefill_delayer_queue_min_ratio = args.prefill_delayer_queue_min_ratio;
  schedule.prefill_delayer_max_delay_ms = args.prefill_delayer_max_delay_ms;
  schedule.prefill_delayer_max_wait_ms = args.prefill_delayer_max_wait_ms;
  schedule.prefill_delayer_lone_wait_ms = args.prefill_delayer_lone_wait_ms;
  schedule.schedule_conservativeness = args.schedule_conservativeness;
  schedule.disable_cuda_graph = args.disable_cuda_graph;
  schedule.disable_decode_cuda_graph = args.disable_decode_cuda_graph;
  schedule.disable_prefill_cuda_graph = args.disable_prefill_cuda_graph;
  schedule.mem_fraction_static = args.mem_fraction_static;
  schedule.grammar_backend = args.grammar_backend;
  schedule.reasoning_parser = args.reasoning_parser;
  schedule.watchdog_timeout = args.watchdog_timeout;
  return schedule;
}
} // namespace qvac_grid
