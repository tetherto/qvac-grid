#pragma once

#include "qvac_grid/model_executor/model_adapter.h"
#include "qvac_grid/managers/schedule_arguments.h"
#include "qvac_grid/utils/json.h"
#include "qvac_grid/entrypoints/arg_groups/hicache.h"
#include <map>

namespace qvac_grid {

// Server arguments. Parse once in the frontend; resolve model defaults before
// handing the same value to every rank.
struct ServerArgs : RuntimeBackendArgs, HiCacheArguments {
  ServerArgs() {
    kv_cache_dtype = "auto";
    linear_attn_backend = "triton";
    mamba_radix_cache_strategy = "auto";
    mamba_track_interval = 256;
  }
  // Optional numeric arguments use zero for unset until resolution.
  std::filesystem::path model_path, artifact_directory;
  std::string host = "127.0.0.1";
  std::uint32_t port = 30000, maximum_connections = 0;
  // A single tensor-parallel rank by default.
  std::size_t tp_size = 1;
  std::int64_t base_gpu_id = 0;
  std::size_t ep_size = 1, dp_size = 1;
  std::size_t pp_size = 1, cp_size = 1;
  // Attention DP groups inside the TP group. --enable-dp-attention is a
  // deprecated spelling; resolution folds it into attn_dp_size
  // (handle_deprecated_dp_attention).
  std::size_t attn_dp_size = 1;
  bool enable_dp_attention = false;
  // "auto" until handle_load_balance_method resolves it.
  std::string load_balance_method = "auto";
  bool enable_dp_attention_local_control_broadcast = false;
  bool enable_dp_lm_head = false;
  bool enable_fused_indexer_prefill = false;
  // --enable-fused-hc-up-mix: the hyperconnection mix above 16 rows runs its
  // up projection, gate and stream mean as one kernel (bit-identical).
  bool enable_fused_hc_up_mix = false;
  // --enable-fused-hc-combine-gate: hyperconnection combines above 32 rows
  // also normalize the next mix's input in the same kernel, and above 512
  // rows reduce the next combine's gate there too (bit-identical).
  bool enable_fused_hc_combine_gate = false;
  // --enable-split-k-qsa-decode: QSA decode and verify rows attend to their
  // selected tokens in place with the split-K kernel pair instead of the
  // compacting gather and FlashAttention.
  bool enable_split_k_qsa_decode = false;
  bool enable_tbo_fused_moe_finalize = false;
  // --moe-layout-prefill-switch-tokens: with adaptive experts, an eager
  // prefill keeps the loaded expert layout until this many prompt tokens
  // have been prefilled since the last decode step. Zero moves the experts
  // whenever a prefill prefers the other layout.
  std::int64_t moe_layout_prefill_switch_tokens = 65536;
  bool enable_two_batch_overlap = false;
  double tbo_token_distribution_threshold = 0.48;
  std::uint32_t context_length = 0;
  bool context_length_explicit = false;
  std::uint32_t max_total_tokens = 0;
  bool max_total_tokens_explicit = false;
  // Resolution fills max_running_requests=256 for DeepseekV4; the worker still
  // caps it by its KV-pool capacity.
  std::uint32_t max_running_requests = 0;
  std::optional<std::size_t> max_queued_requests;
  std::uint32_t max_prefill_tokens = 16384;
  // --chunked-prefill-size: 0 = auto tier, -1 disables chunking. With attention
  // DP it holds the per-DP-rank value after resolution.
  std::int64_t chunked_prefill_size = 0;
  // handle_data_parallelism's original_chunked_prefill_size: the pre-split
  // value memory_hook sized mem_fraction_static from (0 without a split).
  std::int64_t original_chunked_prefill_size = 0;
  double mem_fraction_static = 0.0;
  // Kernel / cache selection flags (qvac_grid::RuntimeBackendArgs); the runtime
  // rejects values it does not implement.
  std::string served_model_name;
  // --file-storage-path: the file storage backend's directory when its extra
  // config names none.
  std::optional<std::string> file_storage_path;
  // --sampling-defaults: "model" applies generation_config.json to chat.
  std::string sampling_defaults = "model";
  bool enable_cache_report = false;
  // --hybrid-cache-checkpoints-level: 2,
  // recurrent checkpoints at branching points and request ends with a soft
  // cap of one state per path; 3, every chunk and tracking boundary.
  int hybrid_cache_checkpoints_level = 2;
  bool enable_metrics = false;
  bool skip_server_warmup = false;
  // Recorded compatibility flag: native loading never executes checkpoint code.
  bool trust_remote_code = false;
  std::optional<double> swa_full_tokens_ratio;
  json::Value engram_config;
  // --[no-]enable-decoder-swa-bounded-replay; unset until the model adapter
  // resolves it.
  std::optional<bool> enable_decoder_swa_bounded_replay;
  std::string grammar_backend;
  std::string reasoning_parser, tool_call_parser, chat_template;
  std::string default_chat_template_kwargs;
  // Legacy --disable-cuda-graph; resolution folds it into both phase flags.
  bool disable_cuda_graph = false;
  bool disable_decode_cuda_graph = false;   // --disable-decode-cuda-graph
  bool disable_prefill_cuda_graph = false;  // --disable-prefill-cuda-graph
  // --cuda-graph-backend-prefill {breakable,disabled}; empty until set by the
  // user or the model defaults. Resolution keeps prefill graphs off for models
  // whose adapter defaults them off (the compressed-KV rule) unless a backend
  // was chosen.
  std::string cuda_graph_backend_prefill;
  bool disable_cuda_graph_padding = false;  // --disable-cuda-graph-padding
  bool disable_custom_all_reduce = false;
  bool enable_torch_symm_mem = false;
  std::string cuda_graph_batch_sizes;
  std::vector<std::int64_t> cuda_graph_bs_prefill;
  std::int64_t cuda_graph_max_bs_decode = 0;
  std::int64_t cuda_graph_max_bs_prefill = 0;
  bool disable_radix_cache = false;
  std::string schedule_policy = "fcfs";
  std::string retraction_policy = "length";
  std::optional<std::int64_t> prefill_max_requests;
  std::int64_t num_continuous_decode_steps = 1;
  std::optional<std::int64_t> default_priority_value;
  bool disable_overlap_schedule = false;
  bool enable_priority_scheduling = false;
  bool disable_priority_preemption = false;
  bool schedule_low_priority_values_first = false;
  double schedule_conservativeness = 1.0;
  bool enable_mixed_chunk = false;
  // Charge the chunked-prefill and prefill-token budgets each extend's raw
  // length instead of its page-rounded length. Chunk cuts stay on the page
  // grid; KV reservations stay page-rounded.
  bool enable_exact_chunk_fill = false;
  // SGLANG_DISABLE_OVERLAP_AFTER_PREFILL: with overlap scheduling, return a
  // prefill batch's results (its first tokens) before scheduling and launching
  // the next batch instead of after that launch. Default off.
  bool disable_overlap_after_prefill = false;
  // Decode scheduling rounds between prefill batches; 0 disables deferral.
  // Zero by default; positive values opt in to prefill deferral.
  std::int64_t prefill_decode_interval = 0;
  // --enable-prefill-delayer / --disable-prefill-delayer: hold back a prefill
  // only some attention-DP ranks could run, for up to
  // --prefill-delayer-max-delay-passes scheduling passes, so the ranks
  // prefill together. A rank whose token usage is under
  // --prefill-delayer-token-usage-low-watermark releases it at once.
  // --prefill-delayer-queue-min-ratio opts in to the queue trigger, capped by
  // --prefill-delayer-max-delay-ms. --prefill-delayer-max-wait-ms caps every
  // other delay by wall clock, and --prefill-delayer-lone-wait-ms is a shorter
  // cap while only one rank is prefillable.
  bool enable_prefill_delayer = false;
  std::int64_t prefill_delayer_max_delay_passes = 30;
  std::optional<double> prefill_delayer_token_usage_low_watermark;
  std::optional<double> prefill_delayer_queue_min_ratio;
  std::optional<double> prefill_delayer_max_delay_ms;
  std::optional<double> prefill_delayer_max_wait_ms;
  std::optional<double> prefill_delayer_lone_wait_ms;
  std::int64_t priority_scheduling_preemption_threshold = 10;
  std::uint32_t maximum_http_requests = 0;
  // --max-batch-reqs-per-http-req: the cap on generation samples per HTTP
  // request. Negative disables the sample cap; zero rejects every generation.
  std::int64_t max_batch_reqs_per_http_req = 4096;
  std::uint32_t maximum_request_bytes = 16 * 1024 * 1024;
  std::string api_key, admin_api_key;
  bool disable_model_defaults = false;
  std::filesystem::path model_defaults_dir;
  std::vector<std::string> explicit_server_options;
  json::Value applied_model_defaults = json::Value(json::Value::Object{});
  // How the effective reasoning and tool-call parsers were chosen
  // (chat_parser_selection_json), reported as /server_info chat_parsers.
  json::Value chat_parsers = json::Value(json::Value::Object{});
  // Original launcher input, separate from the resolved configuration.
  std::string launch_command;
  std::string cors_allow_origin;
  double request_waiting_timeout_seconds = 0.0;
  double request_running_timeout_seconds = 0.0;
  double stream_idle_timeout_seconds = 0.0;
  // --watchdog-timeout, in seconds.
  double watchdog_timeout = 300.0;
  std::string speculative_algorithm;
  std::filesystem::path speculative_draft_model_path;
  std::int64_t speculative_num_draft_tokens = 0;
  std::int64_t speculative_num_steps = 0;
  std::int64_t speculative_eagle_topk = 0;
  // DFLASH launch fields.
  std::optional<std::int64_t> speculative_dflash_block_size;
  std::optional<std::int64_t> speculative_draft_window_size;
  std::optional<std::int64_t> speculative_draft_sink_size;
  bool speculative_use_block_verification = false;
  bool speculative_use_rejection_sampling = false;
  std::string speculative_draft_attention_backend;
  // None follows --kv-cache-dtype.
  std::optional<std::string> speculative_draft_kv_cache_dtype;
  bool speculative_dflash_draft_kv_ring = false;
  // Corpus limits are validated by the corpus constructor, not by the CLI
  // parser.
  std::int64_t speculative_ngram_min_bfs_breadth = 1;
  std::int64_t speculative_ngram_max_bfs_breadth = 10;
  std::string speculative_ngram_match_type = "BFS";
  std::int64_t speculative_ngram_max_trie_depth = 18;
  std::int64_t speculative_ngram_capacity = 10000000;
  std::optional<std::filesystem::path> speculative_ngram_external_corpus_path;
  std::int64_t speculative_ngram_external_sam_budget = 0;
  std::int64_t speculative_ngram_external_corpus_max_tokens = 10000000;
  // --speculative-adaptive / --speculative-adaptive-config; resolution may turn
  // it off.
  bool speculative_adaptive = false;
  std::filesystem::path speculative_adaptive_config;
  // "acceptance" (EMA slots) or "cost" (per-batch step from measured graph
  // costs and acceptance).
  std::string speculative_adaptive_policy = "acceptance";
  bool max_running_requests_explicit = false;
  // No flag, model hook or speculative default set max_running_requests: the
  // scheduler derives it and /server_info reports null. The value is then a
  // pre-sizing placeholder.
  bool max_running_requests_unresolved = false;
  // Resolved native package data, not user-facing flags.
  std::optional<std::uint64_t> requested_max_running_requests;
  std::filesystem::path manifest;
  std::map<std::string, std::string> kernel_paths;
  std::int64_t layer_limit = 0;
  bool is_multimodal = false;
  std::optional<bool> enable_multimodal;
  // --language-model-only skips the multimodal encoder; requests for it fail.
  bool language_model_only = false;
  std::string mm_attention_backend;
  json::Value mm_process_config;
  std::int64_t mm_processor_worker_num = 0, mm_io_worker_num = 0;
  std::vector<std::string> allowed_media_domains;
  std::int64_t media_url_max_file_size_mb = 64;
  std::optional<std::int64_t> mm_preprocess_cache_size_mb;
  bool trust_mm_content_hashes = false;
  json::Value limit_mm_data_per_request;
  std::string image_processor_backend = "auto";
  bool disable_fast_image_processor = false;
  std::string mm_feature_transport;
  std::int64_t cuda_graph_max_bs = 0;
  std::vector<std::int64_t> prefill_cuda_graph_bs;
};

// speculative_algorithm is not None (any spelling but empty/"none").
[[nodiscard]] bool speculative_decoding_enabled(const ServerArgs& args);
// Whether the algorithm is DFLASH or DSPARK, any spelling.
[[nodiscard]] bool speculative_dflash_family(const ServerArgs& args);

std::string canonical_server_option(std::string_view option);
ServerArgs parse_server_args(int argc, char** argv);
// Shared parser/validation for data defaults; preserves explicit CLI provenance.
void apply_server_arg_defaults(ServerArgs& args, const json::Value& values);
// CPU-only CLI normalization, before checkpoint/device-dependent resolution.
void resolve_server_arg_names(ServerArgs& args);
void resolve_server_args(ServerArgs& args);
// ReplaySSM guards (--enable-linear-replayssm[-spec]) on resolved
// speculative/cache arguments; sets --mamba-ssm-dtype float32 for the spec
// ring. Refuses the decode ring (not supported), models without the GDN ring
// and algorithms other than EAGLE/DFLASH.
void handle_linear_replayssm(ServerArgs& args, bool model_supports_spec);
// handle_data_parallelism's chunked_prefill_size // attn_dp_size, once:
// explicit sizes at resolve_server_args, tier sizes on the rank.
void split_chunked_prefill_size(ServerArgs& args);
ModelRuntimeContext make_runtime_context(const ServerArgs& args);
std::string serialize_server_args(const ServerArgs& args);
// Public startup configuration; excludes native transport bookkeeping.
json::Value resolved_server_args(const ServerArgs& args);
ServerArgs deserialize_server_args(std::string_view payload);
void apply_schedule_arguments(ServerArgs& args, const ScheduleArguments& schedule);
ScheduleArguments schedule_arguments(const ServerArgs& args);

} // namespace qvac_grid
