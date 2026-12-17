#include "qvac_grid/scheduler/scheduler_ipc.h"

#ifndef MSGPACK_NO_BOOST
#define MSGPACK_NO_BOOST
#endif
#include <msgpack.hpp>
#include <zmq.h>

#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstring>
#include <limits>
#include <string>
#include <system_error>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace qvac_grid::scheduler_ipc {
namespace {

constexpr std::size_t kMaximumStringBytes = 1024U * 1024U;

template<class T> bool has_multimodal(const T& value) {
  if constexpr(std::is_same_v<T,TokenizedGenerateReqInput>) return value.mm_inputs.has_value();
  else if constexpr(std::is_same_v<T,BatchTokenizedGenerateReqInput>) {
    return std::any_of(value.batch.begin(),value.batch.end(),[](const auto& row){return has_multimodal(row);});
  } else if constexpr(std::is_same_v<T,SchedulerStep>) {
    return std::any_of(value.inputs.begin(),value.inputs.end(),[](const auto& input){
      return std::visit([](const auto& v){return has_multimodal(v);},input);
    });
  } else return false;
}
bool has_multimodal(const Message& message) {
  return std::visit([](const auto& value){return has_multimodal(value);},message);
}

[[noreturn]] void throw_zmq(std::string_view operation) {
  const int error = zmq_errno();
  throw std::system_error(error, std::generic_category(),
                          std::string(operation) + ": " + zmq_strerror(error));
}

void require(bool condition, std::string_view message) {
  if (!condition) {
    throw std::invalid_argument(std::string(message));
  }
}

void require_finite_nonnegative(double value, std::string_view name) {
  require(std::isfinite(value) && value >= 0.0,
          std::string(name) + " must be finite and non-negative");
}

void validate_identifier(std::string_view value, std::string_view name,
                         bool allow_empty = false) {
  require(allow_empty || !value.empty(),
          std::string(name) + " must not be empty");
  require(value.size() <= kMaximumStringBytes,
          std::string(name) + " exceeds the protocol limit");
}

template <typename Packer> void pack_key(Packer &packer, std::string_view key) {
  packer.pack_str(static_cast<std::uint32_t>(key.size()));
  packer.pack_str_body(key.data(), static_cast<std::uint32_t>(key.size()));
}

template <typename Packer>
void pack_bytes(Packer &packer, const std::vector<std::byte> &bytes) {
  packer.pack_bin(static_cast<std::uint32_t>(bytes.size()));
  packer.pack_bin_body(reinterpret_cast<const char *>(bytes.data()),
                       static_cast<std::uint32_t>(bytes.size()));
}

template <typename Packer>
void pack_token_ids(Packer &packer,
                    const std::vector<std::uint32_t> &token_ids) {
  packer.pack_array(static_cast<std::uint32_t>(token_ids.size()));
  for (const std::uint32_t token_id : token_ids) {
    packer.pack(token_id);
  }
}

template <typename Packer>
void pack_token_logprob(Packer &packer,
                        const BatchTokenIDOutput::TokenLogprob &value) {
  packer.pack_map(4);
  pack_key(packer, "token_id");
  packer.pack(value.token_id);
  pack_key(packer, "logprob");
  packer.pack(value.logprob);
  pack_key(packer, "top_token_ids");
  pack_token_ids(packer, value.top_token_ids);
  pack_key(packer, "top_logprobs");
  packer.pack(value.top_logprobs);
}

template <typename Packer>
void pack_input_token_logprob(Packer &packer,
                              const BatchTokenIDOutput::InputTokenLogprob &value) {
  packer.pack_map(4);
  pack_key(packer, "token_id");
  packer.pack(value.token_id);
  pack_key(packer, "logprob");
  if (value.logprob)
    packer.pack(*value.logprob);
  else
    packer.pack_nil();
  pack_key(packer, "top_token_ids");
  pack_token_ids(packer, value.top_token_ids);
  pack_key(packer, "top_logprobs");
  packer.pack(value.top_logprobs);
}

template <typename Packer>
void pack_sampling(Packer &packer, const SamplingParameters &sampling) {
  packer.pack_map(23);
  pack_key(packer, "max_new_tokens");
  packer.pack(sampling.max_new_tokens);
  pack_key(packer, "min_new_tokens");
  packer.pack(sampling.min_new_tokens);
  pack_key(packer, "ignore_eos");
  packer.pack(sampling.ignore_eos);
  pack_key(packer, "temperature");
  packer.pack(sampling.temperature);
  pack_key(packer, "top_k");
  packer.pack(sampling.top_k);
  pack_key(packer, "top_p");
  packer.pack(sampling.top_p);
  pack_key(packer, "min_p");
  packer.pack(sampling.min_p);
  pack_key(packer, "repetition_penalty");
  packer.pack(sampling.repetition_penalty);
  pack_key(packer, "presence_penalty");
  packer.pack(sampling.presence_penalty);
  pack_key(packer, "frequency_penalty");
  packer.pack(sampling.frequency_penalty);
  pack_key(packer, "stop_token_ids");
  pack_token_ids(packer, sampling.stop_token_ids);
  pack_key(packer, "stop_strs");
  packer.pack(sampling.stop_strs);
  pack_key(packer, "stop_str_max_len");
  packer.pack(sampling.stop_str_max_len);
  pack_key(packer, "stop_regex_strs");
  packer.pack(sampling.stop_regex_strs);
  pack_key(packer, "stop_regex_max_len");
  packer.pack(sampling.stop_regex_max_len);
  pack_key(packer, "seed");
  if (sampling.seed)
    packer.pack(*sampling.seed);
  else
    packer.pack_nil();
  pack_key(packer, "return_logprobs");
  packer.pack(sampling.return_logprobs);
  pack_key(packer, "top_logprobs");
  packer.pack(sampling.top_logprobs);
  pack_key(packer, "constraint_kind");
  packer.pack(sampling.constraint_kind);
  pack_key(packer, "constraint");
  packer.pack(sampling.constraint);
  pack_key(packer, "require_reasoning");
  packer.pack(sampling.require_reasoning);
  pack_key(packer, "logit_bias_token_ids");
  pack_token_ids(packer, sampling.logit_bias_token_ids);
  pack_key(packer, "logit_bias_values");
  packer.pack(sampling.logit_bias_values);
}

template <typename Packer>
void pack_finish_reason(Packer &packer, const FinishReason &reason) {
  packer.pack_map(6);
  pack_key(packer, "kind");
  packer.pack(std::string(finish_reason_name(reason.kind)));
  pack_key(packer, "matched_token_id");
  if (reason.matched_token_id) {
    packer.pack(*reason.matched_token_id);
  } else {
    packer.pack_nil();
  }
  pack_key(packer, "message");
  packer.pack(reason.message);
  pack_key(packer, "matched_str");
  if (reason.matched_str) {
    packer.pack(*reason.matched_str);
  } else {
    packer.pack_nil();
  }
  pack_key(packer, "status_code");
  if (reason.status_code) {
    packer.pack(*reason.status_code);
  } else {
    packer.pack_nil();
  }
  pack_key(packer, "err_type");
  if (reason.err_type) packer.pack(*reason.err_type);
  else packer.pack_nil();
}

template <typename Packer>
void pack_metrics(Packer &packer, const RequestMetrics &metrics) {
  packer.pack_map(20);
  pack_key(packer, "retraction_count");
  packer.pack(metrics.retraction_count);
  pack_key(packer, "prompt_tokens");
  packer.pack(metrics.prompt_tokens);
  pack_key(packer, "completion_tokens");
  packer.pack(metrics.completion_tokens);
  pack_key(packer, "cached_tokens");
  packer.pack(metrics.cached_tokens);
  pack_key(packer, "cached_tokens_device");
  packer.pack(metrics.cached_tokens_device);
  pack_key(packer, "cached_tokens_host");
  packer.pack(metrics.cached_tokens_host);
  pack_key(packer, "cached_tokens_storage");
  packer.pack(metrics.cached_tokens_storage);
  pack_key(packer, "storage_backend");
  packer.pack(metrics.storage_backend);
  pack_key(packer, "queue_seconds");
  packer.pack(metrics.queue_seconds);
  pack_key(packer, "prefill_seconds");
  packer.pack(metrics.prefill_seconds);
  pack_key(packer, "decode_seconds");
  packer.pack(metrics.decode_seconds);
  pack_key(packer, "ttft_seconds");
  packer.pack(metrics.ttft_seconds);
  pack_key(packer, "makespan_seconds");
  packer.pack(metrics.makespan_seconds);
  pack_key(packer, "request_slot");
  packer.pack(metrics.request_slot);
  pack_key(packer, "request_generation");
  packer.pack(metrics.request_generation);
  pack_key(packer, "recurrent_state_slot");
  packer.pack(metrics.recurrent_state_slot);
  pack_key(packer, "spec_verify_ct");
  packer.pack(metrics.spec_verify_ct);
  pack_key(packer, "spec_num_correct_drafts");
  packer.pack(metrics.spec_num_correct_drafts);
  pack_key(packer, "spec_num_proposed_drafts");
  packer.pack(metrics.spec_num_proposed_drafts);
  pack_key(packer, "spec_correct_drafts_histogram");
  packer.pack(metrics.spec_correct_drafts_histogram);
}

template <typename Packer>
void pack_runtime_metrics(Packer &packer, const RuntimeMetrics &metrics) {
  packer.pack_map(53);
  pack_key(packer, "scheduler_epochs");
  packer.pack(metrics.scheduler_epochs);
  pack_key(packer, "max_batch_size");
  packer.pack(metrics.max_batch_size);
  pack_key(packer, "mixed_batch_size");
  packer.pack(metrics.mixed_batch_size);
  pack_key(packer, "batch_size_histogram");
  packer.pack(metrics.batch_size_histogram);
  pack_key(packer, "timed_decode_tokens");
  packer.pack(metrics.timed_decode_tokens);
  pack_key(packer, "decode_tokens_batch_ge_2");
  packer.pack(metrics.decode_tokens_batch_ge_2);
  pack_key(packer, "prefill_forward_calls");
  packer.pack(metrics.prefill_forward_calls);
  pack_key(packer, "prefill_rows");
  packer.pack(metrics.prefill_rows);
  pack_key(packer, "prefill_input_tokens");
  packer.pack(metrics.prefill_input_tokens);
  pack_key(packer, "prefill_rows_in_packed_calls");
  packer.pack(metrics.prefill_rows_in_packed_calls);
  pack_key(packer, "max_prefill_batch_size");
  packer.pack(metrics.max_prefill_batch_size);
  pack_key(packer, "mixed_epochs");
  packer.pack(metrics.mixed_epochs);
  pack_key(packer, "mixed_prefill_rows");
  packer.pack(metrics.mixed_prefill_rows);
  pack_key(packer, "mixed_decode_rows");
  packer.pack(metrics.mixed_decode_rows);
  pack_key(packer, "preemption_count");
  packer.pack(metrics.preemption_count);
  pack_key(packer, "forward_mode");
  packer.pack(std::string(runtime_forward_mode_name(metrics.forward_mode)));
  pack_key(packer, "request_pool_capacity");
  packer.pack(metrics.request_pool_capacity);
  pack_key(packer, "request_pool_available");
  packer.pack(metrics.request_pool_available);
  pack_key(packer, "request_mapping_entries");
  packer.pack(metrics.request_mapping_entries);
  pack_key(packer, "request_mapping_cleared");
  packer.pack(metrics.request_mapping_cleared);
  pack_key(packer, "kv_page_size");
  packer.pack(metrics.kv_page_size);
  pack_key(packer, "kv_page_count");
  packer.pack(metrics.kv_page_count);
  pack_key(packer, "kv_available_pages");
  packer.pack(metrics.kv_available_pages);
  pack_key(packer, "kv_page_table_entries");
  packer.pack(metrics.kv_page_table_entries);
  pack_key(packer, "kv_page_table_cleared");
  packer.pack(metrics.kv_page_table_cleared);
  pack_key(packer, "mamba_state_capacity");
  packer.pack(metrics.mamba_state_capacity);
  pack_key(packer, "mamba_state_available");
  packer.pack(metrics.mamba_state_available);
  pack_key(packer, "mamba_state_cleared");
  packer.pack(metrics.mamba_state_cleared);
  pack_key(packer, "prefix_cache_hits");
  packer.pack(metrics.prefix_cache_hits);
  pack_key(packer, "prefix_snapshots_inserted");
  packer.pack(metrics.prefix_snapshots_inserted);
  pack_key(packer, "radix_cached_tokens");
  packer.pack(metrics.radix_cached_tokens);
  pack_key(packer, "radix_snapshot_count");
  packer.pack(metrics.radix_snapshot_count);
  pack_key(packer, "radix_splits");
  packer.pack(metrics.radix_splits);
  pack_key(packer, "radix_evictions");
  packer.pack(metrics.radix_evictions);
  pack_key(packer, "radix_lock_count");
  packer.pack(metrics.radix_lock_count);
  pack_key(packer, "radix_locks_cleared");
  packer.pack(metrics.radix_locks_cleared);
  pack_key(packer, "request_slots_high_watermark");
  packer.pack(metrics.request_slots_high_watermark);
  pack_key(packer, "kv_pages_high_watermark");
  packer.pack(metrics.kv_pages_high_watermark);
  pack_key(packer, "kv_tokens_high_watermark");
  packer.pack(metrics.kv_tokens_high_watermark);
  pack_key(packer, "recurrent_slots_high_watermark");
  packer.pack(metrics.recurrent_slots_high_watermark);
  pack_key(packer, "radix_locks_high_watermark");
  packer.pack(metrics.radix_locks_high_watermark);
  pack_key(packer, "radix_snapshots_high_watermark");
  packer.pack(metrics.radix_snapshots_high_watermark);
  pack_key(packer, "scheduling_seconds");
  packer.pack(metrics.scheduling_seconds);
  pack_key(packer, "model_seconds");
  packer.pack(metrics.model_seconds);
  pack_key(packer, "cuda_graph_used");
  packer.pack(metrics.cuda_graph_used);
  pack_key(packer, "cuda_graph_used_this_epoch");
  packer.pack(metrics.cuda_graph_used_this_epoch);
  pack_key(packer, "cuda_graph_captured_this_epoch");
  packer.pack(metrics.cuda_graph_captured_this_epoch);
  pack_key(packer, "cuda_graph_nodes");
  packer.pack(metrics.cuda_graph_nodes);
  pack_key(packer, "cuda_graph_capture_count");
  packer.pack(metrics.cuda_graph_capture_count);
  pack_key(packer, "cuda_graph_replay_count");
  packer.pack(metrics.cuda_graph_replay_count);
  pack_key(packer, "concurrent_batch_cuda_graph_used");
  packer.pack(metrics.concurrent_batch_cuda_graph_used);
  pack_key(packer, "flashinfer_allreduce_enabled");
  packer.pack(metrics.flashinfer_allreduce_enabled);
  pack_key(packer, "flashinfer_allreduce_calls");
  packer.pack(metrics.flashinfer_allreduce_calls);
}

using ObjectMap = std::unordered_map<std::string, const msgpack::object *>;

ObjectMap read_map(const msgpack::object &object,
                   std::initializer_list<std::string_view> expected,
                   std::string_view where) {
  if (object.type != msgpack::type::MAP) {
    throw ProtocolError(std::string(where) + " must be a map");
  }
  if (object.via.map.size != expected.size()) {
    throw ProtocolError(std::string(where) + " has missing or unknown fields");
  }

  std::unordered_set<std::string_view> allowed(expected.begin(),
                                               expected.end());
  ObjectMap fields;
  fields.reserve(expected.size());
  for (std::uint32_t index = 0; index < object.via.map.size; ++index) {
    const auto &entry = object.via.map.ptr[index];
    if (entry.key.type != msgpack::type::STR) {
      throw ProtocolError(std::string(where) + " contains a non-string key");
    }
    const std::string key(entry.key.via.str.ptr, entry.key.via.str.size);
    if (!allowed.contains(key)) {
      throw ProtocolError(std::string(where) + " contains unknown field " +
                          key);
    }
    if (!fields.emplace(key, &entry.val).second) {
      throw ProtocolError(std::string(where) + " contains duplicate field " +
                          key);
    }
  }
  return fields;
}

const msgpack::object &field(const ObjectMap &fields, std::string_view name) {
  const auto found = fields.find(std::string(name));
  if (found == fields.end()) {
    throw ProtocolError("missing field " + std::string(name));
  }
  return *found->second;
}

std::string read_string(const msgpack::object &object, std::string_view name) {
  if (object.type != msgpack::type::STR) {
    throw ProtocolError(std::string(name) + " must be a string");
  }
  if (object.via.str.size > kMaximumStringBytes) {
    throw ProtocolError(std::string(name) + " exceeds the protocol limit");
  }
  return {object.via.str.ptr, object.via.str.size};
}

bool read_bool(const msgpack::object &object, std::string_view name) {
  if (object.type != msgpack::type::BOOLEAN) {
    throw ProtocolError(std::string(name) + " must be a boolean");
  }
  return object.via.boolean;
}

std::uint64_t read_u64(const msgpack::object &object, std::string_view name) {
  if (object.type != msgpack::type::POSITIVE_INTEGER) {
    throw ProtocolError(std::string(name) + " must be an unsigned integer");
  }
  return object.via.u64;
}

std::uint32_t read_u32(const msgpack::object &object, std::string_view name) {
  const std::uint64_t value = read_u64(object, name);
  if (value > std::numeric_limits<std::uint32_t>::max()) {
    throw ProtocolError(std::string(name) + " is out of range");
  }
  return static_cast<std::uint32_t>(value);
}

std::int64_t read_i64(const msgpack::object &object, std::string_view name) {
  if (object.type == msgpack::type::NEGATIVE_INTEGER) {
    return object.via.i64;
  }
  if (object.type == msgpack::type::POSITIVE_INTEGER &&
      object.via.u64 <= static_cast<std::uint64_t>(
                            std::numeric_limits<std::int64_t>::max())) {
    return static_cast<std::int64_t>(object.via.u64);
  }
  throw ProtocolError(std::string(name) + " must be a signed 64-bit integer");
}

double read_double(const msgpack::object &object, std::string_view name) {
  if (object.type == msgpack::type::FLOAT32 ||
      object.type == msgpack::type::FLOAT64) {
    return object.via.f64;
  }
  if (object.type == msgpack::type::POSITIVE_INTEGER) {
    return static_cast<double>(object.via.u64);
  }
  if (object.type == msgpack::type::NEGATIVE_INTEGER) {
    return static_cast<double>(object.via.i64);
  }
  throw ProtocolError(std::string(name) + " must be numeric");
}

std::vector<std::uint32_t> read_token_ids(const msgpack::object &object,
                                          std::string_view name) {
  if (object.type != msgpack::type::ARRAY) {
    throw ProtocolError(std::string(name) + " must be an array");
  }
  if (object.via.array.size > kMaximumTokensPerRequest) {
    throw ProtocolError(std::string(name) + " exceeds the token limit");
  }
  std::vector<std::uint32_t> result;
  result.reserve(object.via.array.size);
  for (std::uint32_t index = 0; index < object.via.array.size; ++index) {
    result.push_back(read_u32(object.via.array.ptr[index], name));
  }
  return result;
}

BatchTokenIDOutput::TokenLogprob
read_token_logprob(const msgpack::object &object) {
  const auto fields = read_map(
      object, {"token_id", "logprob", "top_token_ids", "top_logprobs"},
      "token_logprob");
  BatchTokenIDOutput::TokenLogprob result;
  result.token_id = read_u32(field(fields, "token_id"), "token_logprob.token_id");
  result.logprob = read_double(field(fields, "logprob"), "token_logprob.logprob");
  result.top_token_ids = read_token_ids(field(fields, "top_token_ids"),
                                        "token_logprob.top_token_ids");
  const auto &values = field(fields, "top_logprobs");
  if (values.type != msgpack::type::ARRAY || values.via.array.size > 20)
    throw ProtocolError("token_logprob.top_logprobs must be a bounded array");
  result.top_logprobs.reserve(values.via.array.size);
  for (std::uint32_t index = 0; index < values.via.array.size; ++index)
    result.top_logprobs.push_back(
        read_double(values.via.array.ptr[index], "token_logprob.top_logprobs"));
  if (result.top_token_ids.size() != result.top_logprobs.size())
    throw ProtocolError("token_logprob top arrays must have equal lengths");
  return result;
}

BatchTokenIDOutput::InputTokenLogprob
read_input_token_logprob(const msgpack::object &object) {
  const auto fields = read_map(
      object, {"token_id", "logprob", "top_token_ids", "top_logprobs"},
      "input_token_logprob");
  BatchTokenIDOutput::InputTokenLogprob result;
  result.token_id =
      read_u32(field(fields, "token_id"), "input_token_logprob.token_id");
  const auto &logprob = field(fields, "logprob");
  if (logprob.type != msgpack::type::NIL)
    result.logprob = read_double(logprob, "input_token_logprob.logprob");
  result.top_token_ids = read_token_ids(field(fields, "top_token_ids"),
                                        "input_token_logprob.top_token_ids");
  const auto &values = field(fields, "top_logprobs");
  if (values.type != msgpack::type::ARRAY || values.via.array.size > 20)
    throw ProtocolError("input_token_logprob.top_logprobs must be a bounded array");
  result.top_logprobs.reserve(values.via.array.size);
  for (std::uint32_t index = 0; index < values.via.array.size; ++index)
    result.top_logprobs.push_back(read_double(values.via.array.ptr[index],
                                              "input_token_logprob.top_logprobs"));
  if (result.top_token_ids.size() != result.top_logprobs.size())
    throw ProtocolError("input_token_logprob top arrays must have equal lengths");
  return result;
}

std::vector<std::uint64_t> read_u64_array(const msgpack::object &object,
                                          std::string_view name) {
  if (object.type != msgpack::type::ARRAY ||
      object.via.array.size > kMaximumBatchSize + 1) {
    throw ProtocolError(std::string(name) + " must be a bounded array");
  }
  std::vector<std::uint64_t> result;
  result.reserve(object.via.array.size);
  for (std::uint32_t index = 0; index < object.via.array.size; ++index) {
    result.push_back(read_u64(object.via.array.ptr[index], name));
  }
  return result;
}

std::vector<std::byte> read_bytes(const msgpack::object &object,
                                  std::string_view name) {
  if (object.type != msgpack::type::BIN ||
      object.via.bin.size != kCudaIpcMemHandleBytes) {
    throw ProtocolError(std::string(name) +
                        " must be one CUDA IPC handle binary blob");
  }
  const auto *begin = reinterpret_cast<const std::byte *>(object.via.bin.ptr);
  return {begin, begin + object.via.bin.size};
}

SamplingParameters read_sampling(const msgpack::object &object) {
  const auto fields = read_map(
      object,
      {"max_new_tokens", "min_new_tokens", "ignore_eos", "temperature", "top_k",
       "top_p", "min_p", "repetition_penalty", "presence_penalty",
       "frequency_penalty", "stop_token_ids", "stop_strs", "stop_str_max_len",
       "stop_regex_strs", "stop_regex_max_len",
       "seed", "return_logprobs",
       "top_logprobs", "constraint_kind", "constraint", "require_reasoning",
       "logit_bias_token_ids", "logit_bias_values"},
      "sampling");
  SamplingParameters sampling;
  sampling.max_new_tokens =
      read_u32(field(fields, "max_new_tokens"), "sampling.max_new_tokens");
  sampling.min_new_tokens =
      read_u32(field(fields, "min_new_tokens"), "sampling.min_new_tokens");
  sampling.ignore_eos =
      read_bool(field(fields, "ignore_eos"), "sampling.ignore_eos");
  sampling.temperature =
      read_double(field(fields, "temperature"), "sampling.temperature");
  sampling.top_k = read_i64(field(fields, "top_k"), "sampling.top_k");
  sampling.top_p = read_double(field(fields, "top_p"), "sampling.top_p");
  sampling.min_p = read_double(field(fields, "min_p"), "sampling.min_p");
  sampling.repetition_penalty = read_double(field(fields, "repetition_penalty"),
                                            "sampling.repetition_penalty");
  sampling.presence_penalty = read_double(field(fields, "presence_penalty"),
                                          "sampling.presence_penalty");
  sampling.frequency_penalty = read_double(field(fields, "frequency_penalty"),
                                           "sampling.frequency_penalty");
  sampling.stop_token_ids = read_token_ids(field(fields, "stop_token_ids"),
                                           "sampling.stop_token_ids");
  const auto &stops = field(fields, "stop_strs");
  if (stops.type != msgpack::type::ARRAY || stops.via.array.size > 32)
    throw ProtocolError("sampling.stop_strs must be an array of at most 32 strings");
  for (std::uint32_t index = 0; index < stops.via.array.size; ++index)
    sampling.stop_strs.push_back(
        read_string(stops.via.array.ptr[index], "sampling.stop_strs"));
  sampling.stop_str_max_len =
      read_u32(field(fields, "stop_str_max_len"), "sampling.stop_str_max_len");
  const auto& patterns = field(fields, "stop_regex_strs");
  if (patterns.type != msgpack::type::ARRAY || patterns.via.array.size > 32)
    throw ProtocolError("sampling.stop_regex_strs must be an array of at most 32 strings");
  for (std::uint32_t index = 0; index < patterns.via.array.size; ++index)
    sampling.stop_regex_strs.push_back(read_string(patterns.via.array.ptr[index], "sampling.stop_regex_strs"));
  sampling.stop_regex_max_len = read_i64(field(fields, "stop_regex_max_len"), "sampling.stop_regex_max_len");
  if (const msgpack::object &seed = field(fields, "seed"); seed.type != msgpack::type::NIL)
    sampling.seed = read_u64(seed, "sampling.seed");
  sampling.return_logprobs =
      read_bool(field(fields, "return_logprobs"), "sampling.return_logprobs");
  sampling.top_logprobs =
      read_u32(field(fields, "top_logprobs"), "sampling.top_logprobs");
  sampling.constraint_kind = read_string(field(fields, "constraint_kind"),
                                         "sampling.constraint_kind");
  sampling.constraint =
      read_string(field(fields, "constraint"), "sampling.constraint");
  sampling.require_reasoning = read_bool(field(fields, "require_reasoning"),
                                         "sampling.require_reasoning");
  sampling.logit_bias_token_ids = read_token_ids(
      field(fields, "logit_bias_token_ids"), "sampling.logit_bias_token_ids");
  const auto &biases = field(fields, "logit_bias_values");
  if (biases.type != msgpack::type::ARRAY || biases.via.array.size > 4096)
    throw ProtocolError("sampling.logit_bias_values must be a bounded array");
  sampling.logit_bias_values.reserve(biases.via.array.size);
  for (std::uint32_t index = 0; index < biases.via.array.size; ++index)
    sampling.logit_bias_values.push_back(read_double(
        biases.via.array.ptr[index], "sampling.logit_bias_values"));
  return sampling;
}

FinishReasonKind read_finish_reason_kind(const msgpack::object &object) {
  const std::string value = read_string(object, "finish_reason.kind");
  if (value == "stop")
    return FinishReasonKind::Stop;
  if (value == "length")
    return FinishReasonKind::Length;
  if (value == "abort")
    return FinishReasonKind::Abort;
  if (value == "error")
    return FinishReasonKind::Error;
  throw ProtocolError("unknown finish reason kind " + value);
}

AllreduceIpcPhase read_allreduce_ipc_phase(const msgpack::object &object) {
  const std::string value = read_string(object, "AllreduceIpcStatus.phase");
  if (value == "Mapped")
    return AllreduceIpcPhase::Mapped;
  if (value == "Quiesced")
    return AllreduceIpcPhase::Quiesced;
  if (value == "Closed")
    return AllreduceIpcPhase::Closed;
  throw ProtocolError("unknown all-reduce IPC phase " + value);
}

FinishReason read_finish_reason(const msgpack::object &object) {
  const auto fields = read_map(
      object, {"kind", "matched_token_id", "message", "matched_str", "status_code", "err_type"},
      "finish_reason");
  FinishReason reason;
  reason.kind = read_finish_reason_kind(field(fields, "kind"));
  const auto &matched = field(fields, "matched_token_id");
  if (matched.type != msgpack::type::NIL) {
    reason.matched_token_id =
        read_u32(matched, "finish_reason.matched_token_id");
  }
  reason.message =
      read_string(field(fields, "message"), "finish_reason.message");
  const auto &matched_str = field(fields, "matched_str");
  if (matched_str.type != msgpack::type::NIL)
    reason.matched_str = read_string(matched_str, "finish_reason.matched_str");
  const auto &status_code = field(fields, "status_code");
  if (status_code.type != msgpack::type::NIL)
    reason.status_code = read_u32(status_code, "finish_reason.status_code");
  const auto &err_type = field(fields, "err_type");
  if (err_type.type != msgpack::type::NIL)
    reason.err_type = read_string(err_type, "finish_reason.err_type");
  return reason;
}

RequestMetrics read_metrics(const msgpack::object &object) {
  const auto fields = read_map(
      object,
      {"retraction_count", "prompt_tokens", "completion_tokens", "cached_tokens", "cached_tokens_device",
       "cached_tokens_host", "cached_tokens_storage", "storage_backend", "queue_seconds",
       "prefill_seconds", "decode_seconds", "ttft_seconds", "makespan_seconds",
       "request_slot", "request_generation", "recurrent_state_slot",
       "spec_verify_ct", "spec_num_correct_drafts", "spec_num_proposed_drafts",
       "spec_correct_drafts_histogram"},
      "metrics");
  RequestMetrics metrics;
  metrics.retraction_count =
      read_u64(field(fields, "retraction_count"), "metrics.retraction_count");
  metrics.prompt_tokens =
      read_u64(field(fields, "prompt_tokens"), "metrics.prompt_tokens");
  metrics.completion_tokens =
      read_u64(field(fields, "completion_tokens"), "metrics.completion_tokens");
  metrics.cached_tokens =
      read_u64(field(fields, "cached_tokens"), "metrics.cached_tokens");
  metrics.cached_tokens_device = read_u64(field(fields, "cached_tokens_device"),
                                        "metrics.cached_tokens_device");
  metrics.cached_tokens_host = read_u64(field(fields, "cached_tokens_host"),
                                      "metrics.cached_tokens_host");
  metrics.cached_tokens_storage = read_u64(field(fields, "cached_tokens_storage"),
                                         "metrics.cached_tokens_storage");
  metrics.storage_backend =
      read_string(field(fields, "storage_backend"), "metrics.storage_backend");
  metrics.queue_seconds =
      read_double(field(fields, "queue_seconds"), "metrics.queue_seconds");
  metrics.prefill_seconds =
      read_double(field(fields, "prefill_seconds"), "metrics.prefill_seconds");
  metrics.decode_seconds =
      read_double(field(fields, "decode_seconds"), "metrics.decode_seconds");
  metrics.ttft_seconds =
      read_double(field(fields, "ttft_seconds"), "metrics.ttft_seconds");
  metrics.makespan_seconds = read_double(field(fields, "makespan_seconds"),
                                         "metrics.makespan_seconds");
  metrics.request_slot =
      read_i64(field(fields, "request_slot"), "metrics.request_slot");
  metrics.request_generation = read_u64(field(fields, "request_generation"),
                                        "metrics.request_generation");
  metrics.recurrent_state_slot = read_i64(field(fields, "recurrent_state_slot"),
                                          "metrics.recurrent_state_slot");
  metrics.spec_verify_ct =
      read_i64(field(fields, "spec_verify_ct"), "metrics.spec_verify_ct");
  metrics.spec_num_correct_drafts = read_i64(field(fields, "spec_num_correct_drafts"),
                                             "metrics.spec_num_correct_drafts");
  metrics.spec_num_proposed_drafts = read_i64(field(fields, "spec_num_proposed_drafts"),
                                              "metrics.spec_num_proposed_drafts");
  const auto &histogram = field(fields, "spec_correct_drafts_histogram");
  if (histogram.type != msgpack::type::ARRAY || histogram.via.array.size > 4096)
    throw ProtocolError("metrics.spec_correct_drafts_histogram must be a bounded array");
  for (std::uint32_t index = 0; index < histogram.via.array.size; ++index)
    metrics.spec_correct_drafts_histogram.push_back(read_i64(
        histogram.via.array.ptr[index], "metrics.spec_correct_drafts_histogram"));
  return metrics;
}

ForwardMode read_runtime_forward_mode(const msgpack::object &object) {
  const std::string value = read_string(object, "runtime_metrics.forward_mode");
  if (value == "idle")
    return ForwardMode::IDLE;
  if (value == "extend")
    return ForwardMode::EXTEND;
  if (value == "decode")
    return ForwardMode::DECODE;
  if (value == "mixed")
    return ForwardMode::MIXED;
  throw ProtocolError("unknown runtime forward mode " + value);
}

RuntimeMetrics read_runtime_metrics(const msgpack::object &object) {
  const auto fields = read_map(object,
                               {"scheduler_epochs",
                                "max_batch_size",
                                "mixed_batch_size",
                                "batch_size_histogram",
                                "timed_decode_tokens",
                                "decode_tokens_batch_ge_2",
                                "prefill_forward_calls",
                                "prefill_rows",
                                "prefill_input_tokens",
                                "prefill_rows_in_packed_calls",
                                "max_prefill_batch_size",
                                "mixed_epochs",
                                "mixed_prefill_rows",
                                "mixed_decode_rows",
                                "preemption_count",
                                "forward_mode",
                                "request_pool_capacity",
                                "request_pool_available",
                                "request_mapping_entries",
                                "request_mapping_cleared",
                                "kv_page_size",
                                "kv_page_count",
                                "kv_available_pages",
                                "kv_page_table_entries",
                                "kv_page_table_cleared",
                                "mamba_state_capacity",
                                "mamba_state_available",
                                "mamba_state_cleared",
                                "prefix_cache_hits",
                                "prefix_snapshots_inserted",
                                "radix_cached_tokens",
                                "radix_snapshot_count",
                                "radix_splits",
                                "radix_evictions",
                                "radix_lock_count",
                                "radix_locks_cleared",
                                "request_slots_high_watermark",
                                "kv_pages_high_watermark",
                                "kv_tokens_high_watermark",
                                "recurrent_slots_high_watermark",
                                "radix_locks_high_watermark",
                                "radix_snapshots_high_watermark",
                                "scheduling_seconds",
                                "model_seconds",
                                "cuda_graph_used",
                                "cuda_graph_used_this_epoch",
                                "cuda_graph_captured_this_epoch",
                                "cuda_graph_nodes",
                                "cuda_graph_capture_count",
                                "cuda_graph_replay_count",
                                "concurrent_batch_cuda_graph_used",
                                "flashinfer_allreduce_enabled",
                                "flashinfer_allreduce_calls"},
                               "runtime_metrics");
  RuntimeMetrics metrics;
  metrics.scheduler_epochs = read_u64(field(fields, "scheduler_epochs"),
                                      "runtime_metrics.scheduler_epochs");
  metrics.max_batch_size = read_u64(field(fields, "max_batch_size"),
                                    "runtime_metrics.max_batch_size");
  metrics.mixed_batch_size = read_u64(field(fields, "mixed_batch_size"),
                                      "runtime_metrics.mixed_batch_size");
  metrics.batch_size_histogram =
      read_u64_array(field(fields, "batch_size_histogram"),
                     "runtime_metrics.batch_size_histogram");
  metrics.timed_decode_tokens = read_u64(field(fields, "timed_decode_tokens"),
                                         "runtime_metrics.timed_decode_tokens");
  metrics.decode_tokens_batch_ge_2 =
      read_u64(field(fields, "decode_tokens_batch_ge_2"),
               "runtime_metrics.decode_tokens_batch_ge_2");
  metrics.prefill_forward_calls =
      read_u64(field(fields, "prefill_forward_calls"),
               "runtime_metrics.prefill_forward_calls");
  metrics.prefill_rows =
      read_u64(field(fields, "prefill_rows"), "runtime_metrics.prefill_rows");
  metrics.prefill_input_tokens =
      read_u64(field(fields, "prefill_input_tokens"),
               "runtime_metrics.prefill_input_tokens");
  metrics.prefill_rows_in_packed_calls =
      read_u64(field(fields, "prefill_rows_in_packed_calls"),
               "runtime_metrics.prefill_rows_in_packed_calls");
  metrics.max_prefill_batch_size =
      read_u64(field(fields, "max_prefill_batch_size"),
               "runtime_metrics.max_prefill_batch_size");
  metrics.mixed_epochs =
      read_u64(field(fields, "mixed_epochs"), "runtime_metrics.mixed_epochs");
  metrics.mixed_prefill_rows = read_u64(field(fields, "mixed_prefill_rows"),
                                        "runtime_metrics.mixed_prefill_rows");
  metrics.mixed_decode_rows = read_u64(field(fields, "mixed_decode_rows"),
                                       "runtime_metrics.mixed_decode_rows");
  metrics.preemption_count = read_u64(field(fields, "preemption_count"),
                                      "runtime_metrics.preemption_count");
  metrics.forward_mode =
      read_runtime_forward_mode(field(fields, "forward_mode"));
  metrics.request_pool_capacity =
      read_u64(field(fields, "request_pool_capacity"),
               "runtime_metrics.request_pool_capacity");
  metrics.request_pool_available =
      read_u64(field(fields, "request_pool_available"),
               "runtime_metrics.request_pool_available");
  metrics.request_mapping_entries =
      read_u64(field(fields, "request_mapping_entries"),
               "runtime_metrics.request_mapping_entries");
  metrics.request_mapping_cleared =
      read_bool(field(fields, "request_mapping_cleared"),
                "runtime_metrics.request_mapping_cleared");
  metrics.kv_page_size =
      read_i64(field(fields, "kv_page_size"), "runtime_metrics.kv_page_size");
  metrics.kv_page_count =
      read_i64(field(fields, "kv_page_count"), "runtime_metrics.kv_page_count");
  metrics.kv_available_pages = read_i64(field(fields, "kv_available_pages"),
                                        "runtime_metrics.kv_available_pages");
  metrics.kv_page_table_entries =
      read_u64(field(fields, "kv_page_table_entries"),
               "runtime_metrics.kv_page_table_entries");
  metrics.kv_page_table_cleared =
      read_bool(field(fields, "kv_page_table_cleared"),
                "runtime_metrics.kv_page_table_cleared");
  metrics.mamba_state_capacity =
      read_i64(field(fields, "mamba_state_capacity"),
               "runtime_metrics.mamba_state_capacity");
  metrics.mamba_state_available =
      read_i64(field(fields, "mamba_state_available"),
               "runtime_metrics.mamba_state_available");
  metrics.mamba_state_cleared =
      read_bool(field(fields, "mamba_state_cleared"),
                "runtime_metrics.mamba_state_cleared");
  metrics.prefix_cache_hits = read_u64(field(fields, "prefix_cache_hits"),
                                       "runtime_metrics.prefix_cache_hits");
  metrics.prefix_snapshots_inserted =
      read_u64(field(fields, "prefix_snapshots_inserted"),
               "runtime_metrics.prefix_snapshots_inserted");
  metrics.radix_cached_tokens = read_i64(field(fields, "radix_cached_tokens"),
                                         "runtime_metrics.radix_cached_tokens");
  metrics.radix_snapshot_count =
      read_u64(field(fields, "radix_snapshot_count"),
               "runtime_metrics.radix_snapshot_count");
  metrics.radix_splits =
      read_u64(field(fields, "radix_splits"), "runtime_metrics.radix_splits");
  metrics.radix_evictions = read_u64(field(fields, "radix_evictions"),
                                     "runtime_metrics.radix_evictions");
  metrics.radix_lock_count = read_u64(field(fields, "radix_lock_count"),
                                      "runtime_metrics.radix_lock_count");
  metrics.radix_locks_cleared =
      read_bool(field(fields, "radix_locks_cleared"),
                "runtime_metrics.radix_locks_cleared");
  metrics.request_slots_high_watermark =
      read_u64(field(fields, "request_slots_high_watermark"),
               "runtime_metrics.request_slots_high_watermark");
  metrics.kv_pages_high_watermark =
      read_u64(field(fields, "kv_pages_high_watermark"),
               "runtime_metrics.kv_pages_high_watermark");
  metrics.kv_tokens_high_watermark =
      read_u64(field(fields, "kv_tokens_high_watermark"),
               "runtime_metrics.kv_tokens_high_watermark");
  metrics.recurrent_slots_high_watermark =
      read_u64(field(fields, "recurrent_slots_high_watermark"),
               "runtime_metrics.recurrent_slots_high_watermark");
  metrics.radix_locks_high_watermark =
      read_u64(field(fields, "radix_locks_high_watermark"),
               "runtime_metrics.radix_locks_high_watermark");
  metrics.radix_snapshots_high_watermark =
      read_u64(field(fields, "radix_snapshots_high_watermark"),
               "runtime_metrics.radix_snapshots_high_watermark");
  metrics.scheduling_seconds =
      read_double(field(fields, "scheduling_seconds"),
                  "runtime_metrics.scheduling_seconds");
  metrics.model_seconds = read_double(field(fields, "model_seconds"),
                                      "runtime_metrics.model_seconds");
  metrics.cuda_graph_used = read_bool(field(fields, "cuda_graph_used"),
                                      "runtime_metrics.cuda_graph_used");
  metrics.cuda_graph_used_this_epoch =
      read_bool(field(fields, "cuda_graph_used_this_epoch"),
                "runtime_metrics.cuda_graph_used_this_epoch");
  metrics.cuda_graph_captured_this_epoch =
      read_bool(field(fields, "cuda_graph_captured_this_epoch"),
                "runtime_metrics.cuda_graph_captured_this_epoch");
  metrics.cuda_graph_nodes = read_u64(field(fields, "cuda_graph_nodes"),
                                      "runtime_metrics.cuda_graph_nodes");
  metrics.cuda_graph_capture_count =
      read_u64(field(fields, "cuda_graph_capture_count"),
               "runtime_metrics.cuda_graph_capture_count");
  metrics.cuda_graph_replay_count =
      read_u64(field(fields, "cuda_graph_replay_count"),
               "runtime_metrics.cuda_graph_replay_count");
  metrics.concurrent_batch_cuda_graph_used =
      read_bool(field(fields, "concurrent_batch_cuda_graph_used"),
                "runtime_metrics.concurrent_batch_cuda_graph_used");
  metrics.flashinfer_allreduce_enabled =
      read_bool(field(fields, "flashinfer_allreduce_enabled"),
                "runtime_metrics.flashinfer_allreduce_enabled");
  metrics.flashinfer_allreduce_calls =
      read_u64(field(fields, "flashinfer_allreduce_calls"),
               "runtime_metrics.flashinfer_allreduce_calls");
  return metrics;
}

template <typename Packer>
void pack_request(Packer& packer, const TokenizedGenerateReqInput& value) {
  packer.pack_map(11);
  pack_key(packer, "routed_dp_rank");
  if (value.routed_dp_rank) packer.pack(*value.routed_dp_rank); else packer.pack_nil();
  pack_key(packer, "bootstrap_room");
  if (value.bootstrap_room) packer.pack(*value.bootstrap_room); else packer.pack_nil();
  pack_key(packer, "routing_key");
  packer.pack(value.routing_key);
  pack_key(packer, "request_id");
  packer.pack(value.request_id);
  pack_key(packer, "prompt_token_ids");
  pack_token_ids(packer, value.prompt_token_ids);
  pack_key(packer, "sampling");
  pack_sampling(packer, value.sampling);
  pack_key(packer, "priority");
  if (value.priority) packer.pack(*value.priority);
  else packer.pack_nil();
  pack_key(packer, "cacheable");
  packer.pack(value.cacheable);
  pack_key(packer, "stream");
  packer.pack(value.stream);
  pack_key(packer, "logprob_start_len");
  packer.pack(value.logprob_start_len);
  pack_key(packer, "mm_inputs");
  if(value.mm_inputs) {
    const auto size = write_multimodal(*value.mm_inputs);
    if (size > std::numeric_limits<std::uint32_t>::max())
      throw std::length_error("multimodal input exceeds MessagePack binary size");
    packer.pack_bin(static_cast<std::uint32_t>(size));
    write_multimodal(*value.mm_inputs, [&](std::span<const std::byte> bytes) {
      packer.pack_bin_body(reinterpret_cast<const char*>(bytes.data()),
                           static_cast<std::uint32_t>(bytes.size()));
    });
  }
  else packer.pack_nil();
}

TokenizedGenerateReqInput read_request(const msgpack::object& payload) {
  const auto fields =
      read_map(payload,
               {"request_id", "prompt_token_ids", "sampling", "priority", "routing_key",
                "cacheable", "stream", "logprob_start_len", "mm_inputs", "routed_dp_rank", "bootstrap_room"},
               "TokenizedGenerateReqInput");
  TokenizedGenerateReqInput request;
  if (field(fields, "routed_dp_rank").type != msgpack::type::NIL)
    request.routed_dp_rank = read_i64(field(fields, "routed_dp_rank"), "request.routed_dp_rank");
  if (field(fields, "bootstrap_room").type != msgpack::type::NIL)
    request.bootstrap_room = read_i64(field(fields, "bootstrap_room"), "request.bootstrap_room");
  request.request_id = read_string(field(fields, "request_id"),
                                   "TokenizedGenerateReqInput.request_id");
  request.prompt_token_ids =
      read_token_ids(field(fields, "prompt_token_ids"),
                     "TokenizedGenerateReqInput.prompt_token_ids");
  request.sampling = read_sampling(field(fields, "sampling"));
  if (field(fields, "priority").type != msgpack::type::NIL)
    request.priority = read_i64(field(fields, "priority"),
                                "TokenizedGenerateReqInput.priority");
  request.routing_key = read_string(field(fields, "routing_key"), "TokenizedGenerateReqInput.routing_key");
  request.cacheable = read_bool(field(fields, "cacheable"),
                                "TokenizedGenerateReqInput.cacheable");
  request.stream = read_bool(field(fields, "stream"),
                             "TokenizedGenerateReqInput.stream");
  request.logprob_start_len =
      read_i64(field(fields, "logprob_start_len"),
               "TokenizedGenerateReqInput.logprob_start_len");
  const auto& mm=field(fields,"mm_inputs");
  if(mm.type!=msgpack::type::NIL) {
    if(mm.type!=msgpack::type::BIN) throw ProtocolError("mm_inputs must be a CPU feature blob");
    request.mm_inputs=deserialize_multimodal(std::span(
        reinterpret_cast<const std::byte*>(mm.via.bin.ptr),mm.via.bin.size));
  }
  return request;
}


MessageKind read_message_kind(const msgpack::object &object) {
  const std::string value = read_string(object, "kind");
  if (value == "Ready")
    return MessageKind::Ready;
  if (value == "TokenizedGenerateReqInput") {
    return MessageKind::TokenizedGenerateReqInput;
  }
  if (value == "BatchTokenizedGenerateReqInput")
    return MessageKind::BatchTokenizedGenerateReqInput;
  if (value == "AbortReq")
    return MessageKind::AbortReq;
  if (value == "SchedulerStep")
    return MessageKind::SchedulerStep;
  if (value == "AllreduceIpcHandles")
    return MessageKind::AllreduceIpcHandles;
  if (value == "AllreduceIpcStatus")
    return MessageKind::AllreduceIpcStatus;
  if (value == "RankConsensus")
    return MessageKind::RankConsensus;
  if (value == "BatchTokenIDOutput")
    return MessageKind::BatchTokenIDOutput;
  if (value == "WorkerError")
    return MessageKind::WorkerError;
  if (value == "Shutdown")
    return MessageKind::Shutdown;
  if (value == "FlushCacheReqInput")
    return MessageKind::FlushCacheReqInput;
  if (value == "FlushCacheReqOutput")
    return MessageKind::FlushCacheReqOutput;
  if (value == "ExternalCorpusReqInput") return MessageKind::ExternalCorpusReqInput;
  if (value == "ExternalCorpusReqOutput") return MessageKind::ExternalCorpusReqOutput;
  if (value == "HiCacheStorageReqInput") return MessageKind::HiCacheStorageReqInput;
  if (value == "HiCacheStorageReqOutput") return MessageKind::HiCacheStorageReqOutput;
  throw ProtocolError("unknown message kind " + value);
}

template <typename Function>
void visit_validation(const Message &message, Function &&function) {
  std::visit(
      [&](const auto &value) { std::forward<Function>(function)(value); },
      message);
}

std::string endpoint_path(std::string_view endpoint) {
  constexpr std::string_view prefix = "ipc://";
  if (!endpoint.starts_with(prefix) || endpoint.size() == prefix.size()) {
    throw std::invalid_argument("endpoint must be a non-empty ipc:// address");
  }
  return std::string(endpoint.substr(prefix.size()));
}

} // namespace

std::string_view message_kind_name(MessageKind kind) noexcept {
  switch (kind) {
  case MessageKind::Ready:
    return "Ready";
  case MessageKind::TokenizedGenerateReqInput:
    return "TokenizedGenerateReqInput";
  case MessageKind::BatchTokenizedGenerateReqInput:
    return "BatchTokenizedGenerateReqInput";
  case MessageKind::AbortReq:
    return "AbortReq";
  case MessageKind::SchedulerStep:
    return "SchedulerStep";
  case MessageKind::AllreduceIpcHandles:
    return "AllreduceIpcHandles";
  case MessageKind::AllreduceIpcStatus:
    return "AllreduceIpcStatus";
  case MessageKind::RankConsensus:
    return "RankConsensus";
  case MessageKind::BatchTokenIDOutput:
    return "BatchTokenIDOutput";
  case MessageKind::WorkerError:
    return "WorkerError";
  case MessageKind::Shutdown:
    return "Shutdown";
  case MessageKind::FlushCacheReqInput:
    return "FlushCacheReqInput";
  case MessageKind::FlushCacheReqOutput:
    return "FlushCacheReqOutput";
  case MessageKind::ExternalCorpusReqInput: return "ExternalCorpusReqInput";
  case MessageKind::ExternalCorpusReqOutput: return "ExternalCorpusReqOutput";
  case MessageKind::HiCacheStorageReqInput: return "HiCacheStorageReqInput";
  case MessageKind::HiCacheStorageReqOutput: return "HiCacheStorageReqOutput";
  }
  return "Unknown";
}

std::string_view allreduce_ipc_phase_name(AllreduceIpcPhase phase) noexcept {
  switch (phase) {
  case AllreduceIpcPhase::Mapped:
    return "Mapped";
  case AllreduceIpcPhase::Quiesced:
    return "Quiesced";
  case AllreduceIpcPhase::Closed:
    return "Closed";
  }
  return "Unknown";
}

std::string_view finish_reason_name(FinishReasonKind kind) noexcept {
  switch (kind) {
  case FinishReasonKind::Stop:
    return "stop";
  case FinishReasonKind::Length:
    return "length";
  case FinishReasonKind::Abort:
    return "abort";
  case FinishReasonKind::Error:
    return "error";
  }
  return "unknown";
}

std::string_view runtime_forward_mode_name(ForwardMode mode) noexcept {
  switch (mode) {
  case ForwardMode::IDLE:
    return "idle";
  case ForwardMode::EXTEND:
    return "extend";
  case ForwardMode::DECODE:
    return "decode";
  case ForwardMode::MIXED:
    return "mixed";
  }
  return "unknown";
}

MessageKind message_kind(const Message &message) noexcept {
  return std::visit(
      [](const auto &value) {
        using Type = std::decay_t<decltype(value)>;
        if constexpr (std::is_same_v<Type, Ready>) {
          return MessageKind::Ready;
        } else if constexpr (std::is_same_v<Type, TokenizedGenerateReqInput>) {
          return MessageKind::TokenizedGenerateReqInput;
        } else if constexpr (std::is_same_v<Type, BatchTokenizedGenerateReqInput>) {
          return MessageKind::BatchTokenizedGenerateReqInput;
        } else if constexpr (std::is_same_v<Type, AbortReq>) {
          return MessageKind::AbortReq;
        } else if constexpr (std::is_same_v<Type, SchedulerStep>) {
          return MessageKind::SchedulerStep;
        } else if constexpr (std::is_same_v<Type, AllreduceIpcHandles>) {
          return MessageKind::AllreduceIpcHandles;
        } else if constexpr (std::is_same_v<Type, AllreduceIpcStatus>) {
          return MessageKind::AllreduceIpcStatus;
        } else if constexpr (std::is_same_v<Type, RankConsensus>) {
          return MessageKind::RankConsensus;
        } else if constexpr (std::is_same_v<Type, BatchTokenIDOutput>) {
          return MessageKind::BatchTokenIDOutput;
        } else if constexpr (std::is_same_v<Type, WorkerError>) {
          return MessageKind::WorkerError;
        } else if constexpr (std::is_same_v<Type, Shutdown>) {
          return MessageKind::Shutdown;
        } else if constexpr (std::is_same_v<Type, FlushCacheReqInput>) {
          return MessageKind::FlushCacheReqInput;
        } else if constexpr (std::is_same_v<Type, FlushCacheReqOutput>) {
          return MessageKind::FlushCacheReqOutput;
        } else if constexpr (std::is_same_v<Type, ExternalCorpusReqInput>) {
          return MessageKind::ExternalCorpusReqInput;
        } else if constexpr (std::is_same_v<Type, ExternalCorpusReqOutput>) {
          return MessageKind::ExternalCorpusReqOutput;
        } else if constexpr (std::is_same_v<Type, HiCacheStorageReqInput>) {
          return MessageKind::HiCacheStorageReqInput;
        } else {
          static_assert(std::is_same_v<Type, HiCacheStorageReqOutput>);
          return MessageKind::HiCacheStorageReqOutput;
        }
      },
      message);
}

void validate(const SamplingParameters &parameters) {
  require(parameters.min_new_tokens <= parameters.max_new_tokens,
          "min_new_tokens must not exceed max_new_tokens");
  require(std::isfinite(parameters.temperature) &&
              parameters.temperature >= 0.0,
          "temperature must be finite and non-negative");
  require(parameters.top_k == -1 || parameters.top_k >= 1,
          "top_k must be -1 or at least one");
  require(std::isfinite(parameters.top_p) && parameters.top_p > 0.0 &&
              parameters.top_p <= 1.0,
          "top_p must be finite and in (0, 1]");
  require(std::isfinite(parameters.min_p) && parameters.min_p >= 0.0 &&
              parameters.min_p <= 1.0,
          "min_p must be finite and in [0, 1]");
  require(std::isfinite(parameters.repetition_penalty) &&
              parameters.repetition_penalty > 0.0 &&
              parameters.repetition_penalty <= 2.0,
          "repetition_penalty must be finite and in (0, 2]");
  require(std::isfinite(parameters.presence_penalty) &&
              parameters.presence_penalty >= -2.0 &&
              parameters.presence_penalty <= 2.0,
          "presence_penalty must be finite and in [-2, 2]");
  require(std::isfinite(parameters.frequency_penalty) &&
              parameters.frequency_penalty >= -2.0 &&
              parameters.frequency_penalty <= 2.0,
          "frequency_penalty must be finite and in [-2, 2]");
  require(parameters.stop_token_ids.size() <= kMaximumTokensPerRequest,
          "too many stop token IDs");
  require(parameters.stop_strs.size() <= 32, "at most 32 stop strings are allowed");
  require(parameters.stop_regex_strs.size() <= 32, "at most 32 stop_regex patterns are allowed");
  require(parameters.stop_regex_max_len >= 0, "stop_regex_max_len must be nonnegative");
  for (const auto& pattern : parameters.stop_regex_strs)
    require(pattern.size() <= 256, "stop_regex exceeds the 256-byte limit");
  require(parameters.top_logprobs <= 20,
          "top_logprobs must be no larger than 20");
  require(parameters.constraint_kind.empty() ||
              parameters.constraint_kind == "json_schema" ||
              parameters.constraint_kind == "regex" ||
              parameters.constraint_kind == "grammar" ||
              parameters.constraint_kind == "full_assistant_ebnf" ||
              parameters.constraint_kind == "structural_tag",
          "unknown constrained decoding kind");
  require(parameters.constraint_kind.empty() == parameters.constraint.empty(),
          "constraint kind and payload must be supplied together");
  require(parameters.constraint.size() <= kMaximumStringBytes,
          "constraint exceeds the protocol limit");
  require(parameters.logit_bias_token_ids.size() ==
              parameters.logit_bias_values.size() &&
              parameters.logit_bias_token_ids.size() <= 4096,
          "logit_bias arrays are invalid");
  for (const double bias : parameters.logit_bias_values)
    require(std::isfinite(bias) && bias >= -100.0 && bias <= 100.0,
            "logit_bias values must be in [-100,100]");
}

void validate(const Ready &ready) {
  validate_identifier(ready.worker_id, "worker_id");
  require(ready.process_id > 0, "process_id must be positive");
  require(ready.rank >= 0, "rank must be non-negative");
  require(ready.device >= 0, "device must be non-negative");
  require(ready.kv_page_size >= 0 && ready.kv_page_count >= 0 &&
              ready.recurrent_state_capacity >= 0,
          "Ready pool capacities must be non-negative");
  validate_identifier(ready.plan_digest, "plan_digest", true);
}

void validate(const TokenizedGenerateReqInput &request) {
  validate_identifier(request.request_id, "request_id");
  require(!request.prompt_token_ids.empty(),
          "prompt_token_ids must not be empty");
  require(request.prompt_token_ids.size() <= kMaximumTokensPerRequest,
          "prompt_token_ids exceeds the token limit");
  require(request.logprob_start_len >= -1,
          "logprob_start_len must be -1 or a prompt position");
  validate(request.sampling);
  if(request.mm_inputs) {
    request.mm_inputs->validate();
    require(request.mm_inputs->input_ids.size()==request.prompt_token_ids.size() &&
        std::equal(request.prompt_token_ids.begin(),request.prompt_token_ids.end(),request.mm_inputs->input_ids.begin()),
        "multimodal original IDs differ from prompt_token_ids");
  }
}

void validate(const BatchTokenizedGenerateReqInput &request) {
  require(!request.batch.empty() && request.batch.size() <= kMaximumBatchSize,
          "invalid tokenized batch size");
  std::unordered_set<std::string> ids;
  for (const auto& row : request.batch) {
    validate(row);
    require(ids.insert(row.request_id).second, "duplicate request ID in tokenized batch");
  }
}

void validate(const AbortReq &request) {
  validate_identifier(request.request_id, "request_id", request.abort_all);
  require(request.abort_all || !request.request_id.empty(),
          "a targeted abort requires a request_id");
  validate_identifier(request.abort_message, "abort_message", true);
}

void validate(const FlushCacheReqInput &request) {
  validate_identifier(request.request_id, "request_id");
  require(std::isfinite(request.timeout_s) && request.timeout_s >= 0.0,
          "flush_cache timeout_s must be a non-negative number");
}

void validate(const FlushCacheReqOutput &output) {
  validate_identifier(output.request_id, "request_id");
  validate_identifier(output.message, "flush_cache message", true);
}

void validate(const ExternalCorpusReqInput& input) {
  validate_identifier(external_corpus_request_id(input), "external_corpus.request_id");
  std::visit([](const auto& req) {
    using T = std::decay_t<decltype(req)>;
    if constexpr (!std::is_same_v<T, ListExternalCorporaReqInput>)
      validate_identifier(req.corpus_id, "external_corpus.corpus_id", true);
    if constexpr (std::is_same_v<T, AddExternalCorpusReqInput>) {
      require(!req.file_path && !req.documents && req.token_chunks.has_value(),
              "external corpus must be tokenized before scheduler transport");
    }
  }, input.request);
}
void validate(const ExternalCorpusReqOutput& output) {
  validate_identifier(external_corpus_request_id(output), "external_corpus.request_id");
  std::visit([](const auto& result) {
    validate_identifier(result.message, "external_corpus.message", true);
    using T = std::decay_t<decltype(result)>;
    if constexpr (std::is_same_v<T, AddExternalCorpusReqOutput>)
      validate_identifier(result.corpus_id, "external_corpus.corpus_id", true);
    if constexpr (std::is_same_v<T, ListExternalCorporaReqOutput>)
      for (const auto& [name, count] : result.corpus_token_counts) {
        validate_identifier(name, "external_corpus.corpus_id", true);
        require(count >= 0, "external corpus token count must be nonnegative");
      }
  }, output.result);
}

void validate(const HiCacheStorageReqInput& input) {
  validate_identifier(input.request_id, "hicache_storage.request_id");
  if (const auto* attach = std::get_if<AttachHiCacheStorageReqInput>(&input.request)) {
    validate_identifier(attach->hicache_storage_backend, "hicache_storage_backend");
    for (const auto* value : {&attach->hicache_storage_backend_extra_config_json,
                              &attach->hicache_storage_prefetch_policy, &attach->hicache_write_policy})
      if (*value) validate_identifier(**value, "hicache storage attach field", true);
  }
}
void validate(const HiCacheStorageReqOutput& output) {
  validate_identifier(output.request_id, "hicache_storage.request_id");
  validate_identifier(output.message, "hicache_storage.message", true);
}

void validate(const SchedulerStep &step) {
  require(step.inputs.size() <= kMaximumBatchSize,
          "scheduler step carries too many inputs");
  for (const SchedulerInput &input : step.inputs)
    std::visit([](const auto &value) { validate(value); }, input);
}

void validate(const AllreduceIpcHandles &handles) {
  require(handles.world_size > 0 &&
              handles.world_size <=
                  static_cast<std::int64_t>(kMaximumBatchSize) &&
              handles.rank >= 0 && handles.rank < handles.world_size,
          "all-reduce IPC rank is outside its world size");
  require(handles.max_tokens > 0 && handles.hidden_size > 0,
          "all-reduce IPC dimensions must be positive");
  const auto checked_product = [](std::uint64_t left, std::uint64_t right) {
    require(right == 0 ||
                left <= std::numeric_limits<std::uint64_t>::max() / right,
            "all-reduce IPC workspace size overflow");
    return left * right;
  };
  const auto round_16 = [](std::uint64_t value) {
    require(value <= std::numeric_limits<std::uint64_t>::max() - 15,
            "all-reduce IPC workspace round-up overflow");
    return (value + 15) & ~std::uint64_t{15};
  };
  const auto world = static_cast<std::uint64_t>(handles.world_size);
  const auto tokens = static_cast<std::uint64_t>(handles.max_tokens);
  const auto hidden = static_cast<std::uint64_t>(handles.hidden_size);
  const auto communication = checked_product(
      checked_product(checked_product(world, tokens), hidden), 2);
  const std::vector<std::uint64_t> expected_sizes = {
      round_16(communication), round_16(checked_product(world, 256 * 4)),
      round_16(checked_product(communication, 3))};
  const bool symmetric_vmm =
      handles.available &&
      (handles.handles.empty() ||
       (handles.handles.size() == 3 &&
        std::all_of(handles.handles.begin(), handles.handles.end(),
                    [](const auto& handle) { return handle.empty(); })));
  if (symmetric_vmm) {
    // FlashInfer's symmetric-memory path adds its signal pad and
    // rounds every rank-local allocation to the CUDA VMM granularity.  The
    // exact granularity is device/driver selected, so validate the bounded
    // padded representation rather than the legacy cudaIpc byte count.
    constexpr std::uint64_t kMinimumVmmGranularity = 64 * 1024;
    constexpr std::uint64_t kMaximumVmmPadding = 4 * 1024 * 1024;
    for (std::size_t family = 0; family < expected_sizes.size(); ++family) {
      const auto actual = handles.allocation_sizes[family];
      const auto expected = expected_sizes[family];
      require(actual >= expected && actual - expected <= kMaximumVmmPadding &&
                  actual % kMinimumVmmGranularity == 0,
              "symmetric all-reduce VMM allocation is invalid");
    }
  } else {
    require(handles.allocation_sizes == expected_sizes,
            "all-reduce IPC allocation sizes do not match the topology");
  }
  validate_identifier(handles.error, "all-reduce IPC error", true);
  require(handles.available == handles.error.empty(),
          "all-reduce IPC availability and error disagree");
  require((handles.available &&
           (handles.handles.size() == 3 || symmetric_vmm)) ||
              (!handles.available && handles.handles.empty()),
          "all-reduce IPC must provide all three handles or none");
  if (!symmetric_vmm)
    for (const auto &handle : handles.handles) {
      require(handle.size() == kCudaIpcMemHandleBytes,
              "all-reduce IPC handle has an invalid byte length");
    }
}

void validate(const AllreduceIpcStatus &status) {
  require(status.world_size > 0 && status.rank >= 0 &&
              status.rank < status.world_size,
          "all-reduce IPC status rank is outside its world size");
  validate_identifier(status.error, "all-reduce IPC status error", true);
  require(status.success == status.error.empty(),
          "all-reduce IPC status success and error disagree");
}

void validate(const RankConsensus &round) {
  require(round.rank >= 0, "rank consensus rank must be non-negative");
  validate_identifier(round.digest, "rank consensus digest", true);
}

void validate(const FinishReason &reason) {
  validate_identifier(reason.message, "finish reason message", true);
  require(!reason.matched_token_id || reason.kind == FinishReasonKind::Stop,
          "matched_token_id is valid only for a stop finish reason");
}

void validate(const RequestMetrics &metrics) {
  require(metrics.cached_tokens <= metrics.prompt_tokens,
          "cached_tokens must not exceed prompt_tokens");
  require(metrics.cached_tokens_host <= metrics.cached_tokens &&
              metrics.cached_tokens_storage <= metrics.cached_tokens - metrics.cached_tokens_host &&
              metrics.cached_tokens_device <= metrics.cached_tokens - metrics.cached_tokens_host -
                                                  metrics.cached_tokens_storage,
          "cached token tiers must not exceed cached_tokens");
  require_finite_nonnegative(metrics.queue_seconds, "queue_seconds");
  require_finite_nonnegative(metrics.prefill_seconds, "prefill_seconds");
  require_finite_nonnegative(metrics.decode_seconds, "decode_seconds");
  require_finite_nonnegative(metrics.ttft_seconds, "ttft_seconds");
  require_finite_nonnegative(metrics.makespan_seconds, "makespan_seconds");
  require(metrics.ttft_seconds >= metrics.queue_seconds,
          "ttft_seconds must include queue_seconds");
  require(metrics.makespan_seconds >= metrics.ttft_seconds,
          "makespan_seconds must not precede TTFT");
  require(metrics.request_slot >= -1,
          "request_slot must be -1 or non-negative");
  require(metrics.recurrent_state_slot >= -1,
          "recurrent_state_slot must be -1 or non-negative");
  require(metrics.spec_verify_ct >= 0 && metrics.spec_num_correct_drafts >= 0 &&
              metrics.spec_num_proposed_drafts >= 0 &&
              std::all_of(metrics.spec_correct_drafts_histogram.begin(),
                          metrics.spec_correct_drafts_histogram.end(),
                          [](std::int64_t count) { return count >= 0; }),
          "speculative metrics must be non-negative");
  require((metrics.request_slot == -1 && metrics.recurrent_state_slot == -1 &&
           metrics.request_generation == 0) ||
              (metrics.request_slot >= 0 && metrics.recurrent_state_slot >= 0 &&
               metrics.request_generation > 0),
          "request ownership metrics must be all absent or all populated");
}

void validate(const RuntimeMetrics &metrics) {
  require(metrics.max_batch_size <= kMaximumBatchSize &&
              metrics.mixed_batch_size <= metrics.max_batch_size,
          "batch-size runtime metrics are inconsistent");
  require(metrics.batch_size_histogram.size() <= kMaximumBatchSize + 1,
          "batch_size_histogram exceeds the protocol limit");
  std::uint64_t histogram_epochs = 0;
  std::uint64_t histogram_max_batch = 0;
  for (std::size_t batch_size = 0;
       batch_size < metrics.batch_size_histogram.size(); ++batch_size) {
    const std::uint64_t count = metrics.batch_size_histogram[batch_size];
    require(count <=
                std::numeric_limits<std::uint64_t>::max() - histogram_epochs,
            "batch_size_histogram count overflow");
    histogram_epochs += count;
    if (count != 0)
      histogram_max_batch = batch_size;
  }
  require(
      (metrics.scheduler_epochs == 0 && metrics.batch_size_histogram.empty()) ||
          (histogram_epochs == metrics.scheduler_epochs &&
           histogram_max_batch == metrics.max_batch_size),
      "batch_size_histogram does not match cumulative scheduler epochs");
  require(metrics.decode_tokens_batch_ge_2 <= metrics.timed_decode_tokens,
          "batched decode tokens must not exceed timed decode tokens");
  require(metrics.prefill_rows_in_packed_calls <= metrics.prefill_rows &&
              metrics.prefill_forward_calls <= metrics.prefill_rows &&
              metrics.max_prefill_batch_size <= metrics.max_batch_size,
          "packed-prefill runtime metrics are inconsistent");
  require(metrics.mixed_epochs <= metrics.scheduler_epochs,
          "mixed epoch count exceeds scheduler epochs");
  require(metrics.request_pool_available <= metrics.request_pool_capacity,
          "request_pool_available must not exceed capacity");
  require(metrics.request_slots_high_watermark <= metrics.request_pool_capacity,
          "request slot high-water mark exceeds capacity");
  require(metrics.request_mapping_cleared ==
              (metrics.request_mapping_entries == 0),
          "request mapping cleanup flag does not match observation");
  require(metrics.kv_page_size >= 0 && metrics.kv_page_count >= 0 &&
              metrics.kv_available_pages >= 0 &&
              metrics.kv_available_pages <= metrics.kv_page_count,
          "KV runtime metrics are inconsistent");
  require(metrics.kv_page_table_cleared == (metrics.kv_page_table_entries == 0),
          "KV page-table cleanup flag does not match observation");
  require(metrics.kv_pages_high_watermark <=
              static_cast<std::uint64_t>(metrics.kv_page_count),
          "KV page high-water mark exceeds capacity");
  require(metrics.kv_page_size == 0 ||
              metrics.kv_tokens_high_watermark ==
                  metrics.kv_pages_high_watermark *
                      static_cast<std::uint64_t>(metrics.kv_page_size),
          "KV token high-water mark does not match page usage");
  require(metrics.mamba_state_capacity >= 0 &&
              metrics.mamba_state_available >= 0 &&
              metrics.mamba_state_available <= metrics.mamba_state_capacity,
          "Mamba runtime metrics are inconsistent");
  require(metrics.recurrent_slots_high_watermark <=
              static_cast<std::uint64_t>(metrics.mamba_state_capacity),
          "recurrent slot high-water mark exceeds capacity");
  require(metrics.radix_cached_tokens >= 0,
          "radix_cached_tokens must be non-negative");
  require(metrics.radix_locks_cleared == (metrics.radix_lock_count == 0),
          "radix lock cleanup flag does not match observation");
  require(metrics.radix_locks_high_watermark >= metrics.radix_lock_count &&
              metrics.radix_snapshots_high_watermark >=
                  metrics.radix_snapshot_count,
          "radix high-water marks are below current usage");
  require_finite_nonnegative(metrics.scheduling_seconds, "scheduling_seconds");
  require_finite_nonnegative(metrics.model_seconds, "model_seconds");
  require(!metrics.cuda_graph_used || metrics.cuda_graph_nodes > 0,
          "CUDA graph use requires a nonzero node count");
  require(!metrics.cuda_graph_used_this_epoch || metrics.cuda_graph_used,
          "epoch CUDA graph use requires cumulative graph use");
  require(!metrics.cuda_graph_captured_this_epoch ||
              metrics.cuda_graph_used_this_epoch,
          "CUDA graph capture requires epoch graph use");
  // Graphs may be captured at startup (before their first replay) or at
  // first use; a replay or a node count needs a capture, and use needs a
  // replayed graph with nodes.
  require((metrics.cuda_graph_replay_count == 0 && metrics.cuda_graph_nodes == 0) ||
              metrics.cuda_graph_capture_count >= 1,
          "CUDA graph bucket counters are inconsistent");
  require(!metrics.cuda_graph_used ||
              (metrics.cuda_graph_capture_count >= 1 && metrics.cuda_graph_replay_count >= 1 &&
               metrics.cuda_graph_nodes > 0),
          "CUDA graph use requires a captured and replayed graph");
  require(!metrics.concurrent_batch_cuda_graph_used ||
              metrics.cuda_graph_used_this_epoch,
          "concurrent batch CUDA graph requires epoch graph use");
  require(metrics.flashinfer_allreduce_enabled ||
              metrics.flashinfer_allreduce_calls == 0,
          "custom all-reduce calls require an enabled workspace");
}

void validate(const BatchTokenIDOutput &output) {
  require(!output.dp_rank || *output.dp_rank >= 0, "output.dp_rank must be nonnegative");
  const std::size_t size = output.request_ids.size();
  require(size > 0 && size <= kMaximumBatchSize,
          "BatchTokenIDOutput batch size is invalid");
  require(output.output_token_ids.size() == size &&
              output.output_logprobs.size() == size &&
              output.finish_reasons.size() == size &&
              output.metrics.size() == size &&
              (output.input_logprobs.empty() || output.input_logprobs.size() == size),
          "BatchTokenIDOutput parallel arrays must have equal lengths");
  std::unordered_set<std::string> request_ids;
  request_ids.reserve(size);
  for (std::size_t index = 0; index < size; ++index) {
    validate_identifier(output.request_ids[index], "request_id");
    require(request_ids.insert(output.request_ids[index]).second,
            "BatchTokenIDOutput request IDs must be unique");
    require(output.output_token_ids[index].size() <= kMaximumTokensPerRequest,
            "output_token_ids exceeds the token limit");
    require(output.output_logprobs[index].empty() ||
                output.output_logprobs[index].size() ==
                    output.output_token_ids[index].size(),
            "output_logprobs must be empty or align with output_token_ids");
    for (const auto &entry : output.output_logprobs[index]) {
      require(std::isfinite(entry.logprob), "token logprob must be finite");
      require(entry.top_token_ids.size() == entry.top_logprobs.size() &&
                  entry.top_token_ids.size() <= 20,
              "top logprob arrays are invalid");
      for (const double value : entry.top_logprobs)
        require(std::isfinite(value), "top logprob must be finite");
    }
    if (!output.input_logprobs.empty()) {
      require(output.input_logprobs[index].size() <= kMaximumTokensPerRequest,
              "input_logprobs exceeds the token limit");
      for (const auto &entry : output.input_logprobs[index]) {
        require(!entry.logprob || std::isfinite(*entry.logprob),
                "input token logprob must be finite");
        require(entry.top_token_ids.size() == entry.top_logprobs.size() &&
                    entry.top_token_ids.size() <= 20,
                "input top logprob arrays are invalid");
        for (const double value : entry.top_logprobs)
          require(std::isfinite(value), "input top logprob must be finite");
      }
    }
    if (output.finish_reasons[index])
      validate(*output.finish_reasons[index]);
    validate(output.metrics[index]);
  }
  validate_identifier(output.plan_digest, "plan_digest", true);
  validate_identifier(output.result_digest, "result_digest", true);
  validate(output.runtime_metrics);
}

void validate(const WorkerError &error) {
  if (error.request_id)
    validate_identifier(*error.request_id, "request_id");
  validate_identifier(error.message, "worker error message");
  validate_identifier(error.plan_digest, "plan_digest", true);
}

void validate(const Shutdown &shutdown) {
  validate_identifier(shutdown.reason, "shutdown reason", true);
}

void validate(const Message &message) {
  visit_validation(message, [](const auto &value) { validate(value); });
}

namespace {
// A null destination measures the same wire format without copying features.
// Nested binary envelopes then write once into the final, reserved buffer.
struct MessageStream {
  std::vector<std::byte>* destination = nullptr;
  std::size_t size = 0;
  void write(const char* data, std::size_t count) {
    if (count == 0) return;
    if (count > std::numeric_limits<std::size_t>::max() - size)
      throw std::length_error("scheduler IPC size overflow");
    size += count;
    if (destination) {
      const auto* first = reinterpret_cast<const std::byte*>(data);
      destination->insert(destination->end(), first, first + count);
    }
  }
};
void pack_message(msgpack::packer<MessageStream>& packer, const Message& message);
std::size_t message_size(const Message& message) {
  MessageStream stream;
  msgpack::packer<MessageStream> packer(stream);
  pack_message(packer, message);
  return stream.size;
}
void pack_message(msgpack::packer<MessageStream>& packer, const Message& message) {
  packer.pack_map(3);
  pack_key(packer, "schema_version");
  packer.pack(kSchemaVersion);
  pack_key(packer, "kind");
  packer.pack(std::string(message_kind_name(message_kind(message))));
  pack_key(packer, "payload");

  std::visit(
      [&](const auto &value) {
        using Type = std::decay_t<decltype(value)>;
        if constexpr (std::is_same_v<Type, Ready>) {
          packer.pack_map(17);
          pack_key(packer, "worker_id");
          packer.pack(value.worker_id);
          pack_key(packer, "process_id");
          packer.pack(value.process_id);
          pack_key(packer, "rank");
          packer.pack(value.rank);
          pack_key(packer, "device");
          packer.pack(value.device);
          pack_key(packer, "python_runtime_mapped");
          packer.pack(value.python_runtime_mapped);
          pack_key(packer, "plan_epoch");
          packer.pack(value.plan_epoch);
          pack_key(packer, "plan_digest");
          packer.pack(value.plan_digest);
          pack_key(packer, "supports_input_logprobs");
          packer.pack(value.supports_input_logprobs);
          pack_key(packer, "request_pool_capacity");
          packer.pack(value.request_pool_capacity);
          pack_key(packer, "kv_page_size");
          packer.pack(value.kv_page_size);
          pack_key(packer, "kv_page_count");
          packer.pack(value.kv_page_count);
          pack_key(packer, "recurrent_state_capacity");
          packer.pack(value.recurrent_state_capacity);
          pack_key(packer, "mem_fraction_static");
          packer.pack(value.mem_fraction_static);
          pack_key(packer, "chunked_prefill_size");
          packer.pack(value.chunked_prefill_size);
          pack_key(packer, "attention_backend");
          packer.pack(value.attention_backend);
          pack_key(packer, "moe_runner_backend");
          packer.pack(value.moe_runner_backend);
          pack_key(packer, "kv_cache_dtype");
          packer.pack(value.kv_cache_dtype);
        } else if constexpr (std::is_same_v<Type, TokenizedGenerateReqInput>) {
          pack_request(packer, value);
        } else if constexpr (std::is_same_v<Type, BatchTokenizedGenerateReqInput>) {
          packer.pack_map(1);
          pack_key(packer, "batch");
          packer.pack_array(value.batch.size());
          for (const auto& row : value.batch) pack_request(packer, row);
        } else if constexpr (std::is_same_v<Type, AbortReq>) {
          packer.pack_map(3);
          pack_key(packer, "request_id");
          packer.pack(value.request_id);
          pack_key(packer, "abort_all");
          packer.pack(value.abort_all);
          pack_key(packer, "abort_message");
          packer.pack(value.abort_message);
        } else if constexpr (std::is_same_v<Type, SchedulerStep>) {
          packer.pack_map(2);
          pack_key(packer, "epoch");
          packer.pack(value.epoch);
          // Each input is one encoded message, as it arrived at rank 0.
          pack_key(packer, "inputs");
          packer.pack_array(static_cast<std::uint32_t>(value.inputs.size()));
          for (const SchedulerInput &input : value.inputs) {
            std::visit([&](const auto& request) {
              const Message nested{request};
              const auto size = message_size(nested);
              if (size > std::numeric_limits<std::uint32_t>::max())
                throw std::length_error("scheduler input exceeds MessagePack binary size");
              packer.pack_bin(static_cast<std::uint32_t>(size));
              pack_message(packer, nested);
            }, input);
          }
        } else if constexpr (std::is_same_v<Type, AllreduceIpcHandles>) {
          packer.pack_map(8);
          pack_key(packer, "rank");
          packer.pack(value.rank);
          pack_key(packer, "world_size");
          packer.pack(value.world_size);
          pack_key(packer, "max_tokens");
          packer.pack(value.max_tokens);
          pack_key(packer, "hidden_size");
          packer.pack(value.hidden_size);
          pack_key(packer, "allocation_sizes");
          packer.pack(value.allocation_sizes);
          pack_key(packer, "handles");
          packer.pack_array(static_cast<std::uint32_t>(value.handles.size()));
          for (const auto &handle : value.handles)
            pack_bytes(packer, handle);
          pack_key(packer, "available");
          packer.pack(value.available);
          pack_key(packer, "error");
          packer.pack(value.error);
        } else if constexpr (std::is_same_v<Type, AllreduceIpcStatus>) {
          packer.pack_map(5);
          pack_key(packer, "rank");
          packer.pack(value.rank);
          pack_key(packer, "world_size");
          packer.pack(value.world_size);
          pack_key(packer, "phase");
          packer.pack(std::string(allreduce_ipc_phase_name(value.phase)));
          pack_key(packer, "success");
          packer.pack(value.success);
          pack_key(packer, "error");
          packer.pack(value.error);
        } else if constexpr (std::is_same_v<Type, RankConsensus>) {
          packer.pack_map(5);
          pack_key(packer, "rank");
          packer.pack(value.rank);
          pack_key(packer, "round");
          packer.pack(value.round);
          pack_key(packer, "count");
          packer.pack(value.count);
          pack_key(packer, "digest");
          packer.pack(value.digest);
          pack_key(packer, "agreed");
          packer.pack(value.agreed);
        } else if constexpr (std::is_same_v<Type, BatchTokenIDOutput>) {
          packer.pack_map(11);
          pack_key(packer, "dp_rank");
          if (value.dp_rank) packer.pack(*value.dp_rank); else packer.pack_nil();
          pack_key(packer, "request_ids");
          packer.pack(value.request_ids);
          pack_key(packer, "output_token_ids");
          packer.pack_array(
              static_cast<std::uint32_t>(value.output_token_ids.size()));
          for (const auto &ids : value.output_token_ids) {
            pack_token_ids(packer, ids);
          }
          pack_key(packer, "output_logprobs");
          packer.pack_array(
              static_cast<std::uint32_t>(value.output_logprobs.size()));
          for (const auto &rows : value.output_logprobs) {
            packer.pack_array(static_cast<std::uint32_t>(rows.size()));
            for (const auto &row : rows)
              pack_token_logprob(packer, row);
          }
          pack_key(packer, "finish_reasons");
          packer.pack_array(
              static_cast<std::uint32_t>(value.finish_reasons.size()));
          for (const auto &reason : value.finish_reasons) {
            if (reason) {
              pack_finish_reason(packer, *reason);
            } else {
              packer.pack_nil();
            }
          }
          pack_key(packer, "metrics");
          packer.pack_array(static_cast<std::uint32_t>(value.metrics.size()));
          for (const auto &metrics : value.metrics)
            pack_metrics(packer, metrics);
          pack_key(packer, "plan_epoch");
          packer.pack(value.plan_epoch);
          pack_key(packer, "plan_digest");
          packer.pack(value.plan_digest);
          pack_key(packer, "result_digest");
          packer.pack(value.result_digest);
          pack_key(packer, "runtime_metrics");
          pack_runtime_metrics(packer, value.runtime_metrics);
          pack_key(packer, "input_logprobs");
          packer.pack_array(
              static_cast<std::uint32_t>(value.input_logprobs.size()));
          for (const auto &rows : value.input_logprobs) {
            packer.pack_array(static_cast<std::uint32_t>(rows.size()));
            for (const auto &row : rows)
              pack_input_token_logprob(packer, row);
          }
        } else if constexpr (std::is_same_v<Type, WorkerError>) {
          packer.pack_map(5);
          pack_key(packer, "request_id");
          if (value.request_id) {
            packer.pack(*value.request_id);
          } else {
            packer.pack_nil();
          }
          pack_key(packer, "message");
          packer.pack(value.message);
          pack_key(packer, "fatal");
          packer.pack(value.fatal);
          pack_key(packer, "plan_epoch");
          packer.pack(value.plan_epoch);
          pack_key(packer, "plan_digest");
          packer.pack(value.plan_digest);
        } else if constexpr (std::is_same_v<Type, Shutdown>) {
          packer.pack_map(1);
          pack_key(packer, "reason");
          packer.pack(value.reason);
        } else if constexpr (std::is_same_v<Type, FlushCacheReqInput>) {
          packer.pack_map(2);
          pack_key(packer, "request_id");
          packer.pack(value.request_id);
          pack_key(packer, "timeout_s");
          packer.pack(value.timeout_s);
        } else if constexpr (std::is_same_v<Type, FlushCacheReqOutput>) {
          packer.pack_map(3);
          pack_key(packer, "request_id");
          packer.pack(value.request_id);
          pack_key(packer, "success");
          packer.pack(value.success);
          pack_key(packer, "message");
          packer.pack(value.message);
        } else if constexpr (std::is_same_v<Type, ExternalCorpusReqInput>) {
          packer.pack_map(4);
          pack_key(packer, "operation"); packer.pack(value.request.index());
          pack_key(packer, "request_id"); packer.pack(external_corpus_request_id(value));
          std::visit([&](const auto& req) {
            using T = std::decay_t<decltype(req)>;
            pack_key(packer, "corpus_id");
            if constexpr (std::is_same_v<T, ListExternalCorporaReqInput>) packer.pack(std::string{});
            else packer.pack(req.corpus_id);
            pack_key(packer, "token_chunks");
            if constexpr (std::is_same_v<T, AddExternalCorpusReqInput>) packer.pack(req.token_chunks.value());
            else packer.pack_nil();
          }, value.request);
        } else if constexpr (std::is_same_v<Type, HiCacheStorageReqInput>) {
          // operation: 0 attach, 1 detach, 2 clear (the variant index).
          packer.pack_map(6);
          pack_key(packer, "operation"); packer.pack(value.request.index());
          pack_key(packer, "request_id"); packer.pack(value.request_id);
          const auto* attach = std::get_if<AttachHiCacheStorageReqInput>(&value.request);
          auto optional_string = [&](std::string_view key, const std::optional<std::string>* field) {
            pack_key(packer, key);
            if (field && *field) packer.pack(**field);
            else packer.pack_nil();
          };
          pack_key(packer, "hicache_storage_backend");
          packer.pack(attach ? attach->hicache_storage_backend : std::string{});
          optional_string("hicache_storage_backend_extra_config_json",
                          attach ? &attach->hicache_storage_backend_extra_config_json : nullptr);
          optional_string("hicache_storage_prefetch_policy",
                          attach ? &attach->hicache_storage_prefetch_policy : nullptr);
          optional_string("hicache_write_policy", attach ? &attach->hicache_write_policy : nullptr);
        } else if constexpr (std::is_same_v<Type, HiCacheStorageReqOutput>) {
          packer.pack_map(3);
          pack_key(packer, "request_id"); packer.pack(value.request_id);
          pack_key(packer, "success"); packer.pack(value.success);
          pack_key(packer, "message"); packer.pack(value.message);
        } else {
          static_assert(std::is_same_v<Type, ExternalCorpusReqOutput>);
          packer.pack_map(7);
          pack_key(packer, "operation"); packer.pack(value.result.index());
          pack_key(packer, "request_id"); packer.pack(external_corpus_request_id(value));
          std::visit([&](const auto& result) {
            using T = std::decay_t<decltype(result)>;
            pack_key(packer, "success"); packer.pack(result.success);
            pack_key(packer, "message"); packer.pack(result.message);
            pack_key(packer, "corpus_id");
            if constexpr (std::is_same_v<T, AddExternalCorpusReqOutput>) packer.pack(result.corpus_id);
            else packer.pack(std::string{});
            pack_key(packer, "loaded_token_count");
            if constexpr (std::is_same_v<T, AddExternalCorpusReqOutput>) packer.pack(result.loaded_token_count);
            else packer.pack(0);
            pack_key(packer, "corpus_token_counts");
            if constexpr (std::is_same_v<T, ListExternalCorporaReqOutput>) packer.pack(result.corpus_token_counts);
            else packer.pack_map(0);
          }, value.result);
        }
      },
      message);

  // Validation is performed once at the public boundary, including nested inputs.
}
} // namespace

std::vector<std::byte> encode(const Message &message) {
  validate(message);
  const auto size = message_size(message);
  if (size > kMaximumFrameBytes && !has_multimodal(message)) {
    throw std::length_error("encoded scheduler IPC frame exceeds the limit");
  }
  std::vector<std::byte> bytes;
  bytes.reserve(size);
  MessageStream stream{&bytes};
  msgpack::packer<MessageStream> packer(stream);
  pack_message(packer, message);
  return bytes;
}

Message decode(std::span<const std::byte> bytes) {
  if (bytes.empty())
    throw ProtocolError("scheduler IPC frame is empty");

  try {
    std::size_t offset = 0;
    msgpack::object_handle handle = msgpack::unpack(
        reinterpret_cast<const char *>(bytes.data()), bytes.size(), offset,
        [](msgpack::type::object_type, std::size_t, void*) { return true; });
    if (offset != bytes.size()) {
      throw ProtocolError("scheduler IPC frame contains trailing data");
    }
    const auto envelope = read_map(
        handle.get(), {"schema_version", "kind", "payload"}, "envelope");
    const std::uint64_t version =
        read_u64(field(envelope, "schema_version"), "schema_version");
    if (version != kSchemaVersion) {
      throw ProtocolError("unsupported scheduler IPC schema version " +
                          std::to_string(version));
    }
    const MessageKind kind = read_message_kind(field(envelope, "kind"));
    const auto &payload = field(envelope, "payload");
    Message result;

    switch (kind) {
    case MessageKind::Ready: {
      const auto fields =
          read_map(payload,
                   {"worker_id", "process_id", "rank", "device",
                    "python_runtime_mapped", "plan_epoch", "plan_digest",
                    "supports_input_logprobs", "request_pool_capacity",
                    "kv_page_size", "kv_page_count",
                    "recurrent_state_capacity", "mem_fraction_static",
                    "chunked_prefill_size", "attention_backend",
                    "moe_runner_backend", "kv_cache_dtype"},
                   "Ready");
      result =
          Ready{read_string(field(fields, "worker_id"), "Ready.worker_id"),
                read_i64(field(fields, "process_id"), "Ready.process_id"),
                read_i64(field(fields, "rank"), "Ready.rank"),
                read_i64(field(fields, "device"), "Ready.device"),
                read_bool(field(fields, "python_runtime_mapped"),
                          "Ready.python_runtime_mapped"),
                read_u64(field(fields, "plan_epoch"), "Ready.plan_epoch"),
                read_string(field(fields, "plan_digest"), "Ready.plan_digest"),
                read_bool(field(fields, "supports_input_logprobs"),
                          "Ready.supports_input_logprobs"),
                read_u64(field(fields, "request_pool_capacity"),
                         "Ready.request_pool_capacity"),
                read_i64(field(fields, "kv_page_size"),
                         "Ready.kv_page_size"),
                read_i64(field(fields, "kv_page_count"),
                         "Ready.kv_page_count"),
                read_i64(field(fields, "recurrent_state_capacity"),
                         "Ready.recurrent_state_capacity"),
                read_double(field(fields, "mem_fraction_static"),
                            "Ready.mem_fraction_static"),
                read_i64(field(fields, "chunked_prefill_size"),
                         "Ready.chunked_prefill_size"),
                read_string(field(fields, "attention_backend"),
                            "Ready.attention_backend"),
                read_string(field(fields, "moe_runner_backend"),
                            "Ready.moe_runner_backend"),
                read_string(field(fields, "kv_cache_dtype"),
                            "Ready.kv_cache_dtype")};
      break;
    }
    case MessageKind::TokenizedGenerateReqInput: {
      result = read_request(payload);
      break;
    }
    case MessageKind::BatchTokenizedGenerateReqInput: {
      const auto fields = read_map(payload, {"batch"}, "BatchTokenizedGenerateReqInput");
      const auto& rows = field(fields, "batch");
      if (rows.type != msgpack::type::ARRAY || rows.via.array.size > kMaximumBatchSize)
        throw ProtocolError("invalid tokenized batch array");
      BatchTokenizedGenerateReqInput request;
      request.batch.reserve(rows.via.array.size);
      for (std::uint32_t i = 0; i < rows.via.array.size; ++i)
        request.batch.push_back(read_request(rows.via.array.ptr[i]));
      result = std::move(request);
      break;
    }
    case MessageKind::AbortReq: {
      const auto fields = read_map(
          payload, {"request_id", "abort_all", "abort_message"}, "AbortReq");
      result = AbortReq{
          read_string(field(fields, "request_id"), "AbortReq.request_id"),
          read_bool(field(fields, "abort_all"), "AbortReq.abort_all"),
          read_string(field(fields, "abort_message"),
                      "AbortReq.abort_message")};
      break;
    }
    case MessageKind::SchedulerStep: {
      const auto fields =
          read_map(payload, {"epoch", "inputs"}, "SchedulerStep");
      SchedulerStep step{
          read_u64(field(fields, "epoch"), "SchedulerStep.epoch"), {}};
      const auto &inputs = field(fields, "inputs");
      if (inputs.type != msgpack::type::ARRAY ||
          inputs.via.array.size > kMaximumBatchSize) {
        throw ProtocolError("invalid scheduler step input array");
      }
      step.inputs.reserve(inputs.via.array.size);
      for (std::uint32_t index = 0; index < inputs.via.array.size; ++index) {
        const msgpack::object &input = inputs.via.array.ptr[index];
        if (input.type != msgpack::type::BIN) {
          throw ProtocolError("a scheduler step input must be an encoded "
                              "message");
        }
        Message message = decode(std::span<const std::byte>(
            reinterpret_cast<const std::byte *>(input.via.bin.ptr),
            input.via.bin.size));
        if (auto *request = std::get_if<TokenizedGenerateReqInput>(&message)) {
          step.inputs.emplace_back(std::move(*request));
        } else if (auto *batch =
                       std::get_if<BatchTokenizedGenerateReqInput>(&message)) {
          step.inputs.emplace_back(std::move(*batch));
        } else if (auto *abort = std::get_if<AbortReq>(&message)) {
          step.inputs.emplace_back(std::move(*abort));
        } else if (auto *shutdown = std::get_if<Shutdown>(&message)) {
          step.inputs.emplace_back(std::move(*shutdown));
        } else if (auto *flush = std::get_if<FlushCacheReqInput>(&message)) {
          step.inputs.emplace_back(std::move(*flush));
        } else if (auto *corpus = std::get_if<ExternalCorpusReqInput>(&message)) {
          step.inputs.emplace_back(std::move(*corpus));
        } else if (auto *storage = std::get_if<HiCacheStorageReqInput>(&message)) {
          step.inputs.emplace_back(std::move(*storage));
        } else {
          throw ProtocolError(
              "a scheduler step input cannot be " +
              std::string(message_kind_name(message_kind(message))));
        }
      }
      result = std::move(step);
      break;
    }
    case MessageKind::AllreduceIpcHandles: {
      const auto fields =
          read_map(payload,
                   {"rank", "world_size", "max_tokens", "hidden_size",
                    "allocation_sizes", "handles", "available", "error"},
                   "AllreduceIpcHandles");
      AllreduceIpcHandles handles;
      handles.rank =
          read_i64(field(fields, "rank"), "AllreduceIpcHandles.rank");
      handles.world_size = read_i64(field(fields, "world_size"),
                                    "AllreduceIpcHandles.world_size");
      handles.max_tokens = read_i64(field(fields, "max_tokens"),
                                    "AllreduceIpcHandles.max_tokens");
      handles.hidden_size = read_i64(field(fields, "hidden_size"),
                                     "AllreduceIpcHandles.hidden_size");
      handles.allocation_sizes =
          read_u64_array(field(fields, "allocation_sizes"),
                         "AllreduceIpcHandles.allocation_sizes");
      const auto &handle_array = field(fields, "handles");
      if (handle_array.type != msgpack::type::ARRAY ||
          handle_array.via.array.size > 3) {
        throw ProtocolError(
            "AllreduceIpcHandles.handles must be a bounded array");
      }
      handles.handles.reserve(handle_array.via.array.size);
      for (std::uint32_t index = 0; index < handle_array.via.array.size;
           ++index) {
        handles.handles.push_back(read_bytes(handle_array.via.array.ptr[index],
                                             "AllreduceIpcHandles.handle"));
      }
      handles.available = read_bool(field(fields, "available"),
                                    "AllreduceIpcHandles.available");
      handles.error =
          read_string(field(fields, "error"), "AllreduceIpcHandles.error");
      result = std::move(handles);
      break;
    }
    case MessageKind::AllreduceIpcStatus: {
      const auto fields = read_map(payload,
                                   {"rank", "world_size", "phase", "success",
                                    "error"},
                                   "AllreduceIpcStatus");
      result = AllreduceIpcStatus{
          read_i64(field(fields, "rank"), "AllreduceIpcStatus.rank"),
          read_i64(field(fields, "world_size"),
                   "AllreduceIpcStatus.world_size"),
          read_allreduce_ipc_phase(field(fields, "phase")),
          read_bool(field(fields, "success"), "AllreduceIpcStatus.success"),
          read_string(field(fields, "error"), "AllreduceIpcStatus.error")};
      break;
    }
    case MessageKind::RankConsensus: {
      const auto fields =
          read_map(payload, {"rank", "round", "count", "digest", "agreed"},
                   "RankConsensus");
      result = RankConsensus{
          read_i64(field(fields, "rank"), "RankConsensus.rank"),
          read_u64(field(fields, "round"), "RankConsensus.round"),
          read_u64(field(fields, "count"), "RankConsensus.count"),
          read_string(field(fields, "digest"), "RankConsensus.digest"),
          read_bool(field(fields, "agreed"), "RankConsensus.agreed")};
      break;
    }
    case MessageKind::BatchTokenIDOutput: {
      const auto fields = read_map(
          payload,
          {"request_ids", "output_token_ids", "output_logprobs",
           "finish_reasons", "metrics",
           "plan_epoch", "plan_digest", "result_digest", "runtime_metrics",
           "input_logprobs", "dp_rank"},
          "BatchTokenIDOutput");
      BatchTokenIDOutput output;
      if (field(fields, "dp_rank").type != msgpack::type::NIL)
        output.dp_rank = read_i64(field(fields, "dp_rank"), "BatchTokenIDOutput.dp_rank");

      const auto &request_ids = field(fields, "request_ids");
      if (request_ids.type != msgpack::type::ARRAY ||
          request_ids.via.array.size > kMaximumBatchSize) {
        throw ProtocolError(
            "BatchTokenIDOutput.request_ids must be a bounded array");
      }
      output.request_ids.reserve(request_ids.via.array.size);
      for (std::uint32_t index = 0; index < request_ids.via.array.size;
           ++index) {
        output.request_ids.push_back(read_string(
            request_ids.via.array.ptr[index], "BatchTokenIDOutput.request_id"));
      }

      const auto &token_batches = field(fields, "output_token_ids");
      if (token_batches.type != msgpack::type::ARRAY ||
          token_batches.via.array.size > kMaximumBatchSize) {
        throw ProtocolError(
            "BatchTokenIDOutput.output_token_ids must be a bounded array");
      }
      output.output_token_ids.reserve(token_batches.via.array.size);
      for (std::uint32_t index = 0; index < token_batches.via.array.size;
           ++index) {
        output.output_token_ids.push_back(
            read_token_ids(token_batches.via.array.ptr[index],
                           "BatchTokenIDOutput.output_token_ids"));
      }

      const auto &logprob_batches = field(fields, "output_logprobs");
      if (logprob_batches.type != msgpack::type::ARRAY ||
          logprob_batches.via.array.size > kMaximumBatchSize)
        throw ProtocolError(
            "BatchTokenIDOutput.output_logprobs must be a bounded array");
      output.output_logprobs.reserve(logprob_batches.via.array.size);
      for (std::uint32_t row = 0; row < logprob_batches.via.array.size; ++row) {
        const auto &batch = logprob_batches.via.array.ptr[row];
        if (batch.type != msgpack::type::ARRAY ||
            batch.via.array.size > kMaximumTokensPerRequest)
          throw ProtocolError("output logprobs row must be a bounded array");
        std::vector<BatchTokenIDOutput::TokenLogprob> values;
        values.reserve(batch.via.array.size);
        for (std::uint32_t index = 0; index < batch.via.array.size; ++index)
          values.push_back(read_token_logprob(batch.via.array.ptr[index]));
        output.output_logprobs.push_back(std::move(values));
      }

      const auto &reasons = field(fields, "finish_reasons");
      if (reasons.type != msgpack::type::ARRAY ||
          reasons.via.array.size > kMaximumBatchSize) {
        throw ProtocolError(
            "BatchTokenIDOutput.finish_reasons must be a bounded array");
      }
      output.finish_reasons.reserve(reasons.via.array.size);
      for (std::uint32_t index = 0; index < reasons.via.array.size; ++index) {
        const auto &reason = reasons.via.array.ptr[index];
        if (reason.type == msgpack::type::NIL) {
          output.finish_reasons.emplace_back();
        } else {
          output.finish_reasons.emplace_back(read_finish_reason(reason));
        }
      }

      const auto &metrics = field(fields, "metrics");
      if (metrics.type != msgpack::type::ARRAY ||
          metrics.via.array.size > kMaximumBatchSize) {
        throw ProtocolError(
            "BatchTokenIDOutput.metrics must be a bounded array");
      }
      output.metrics.reserve(metrics.via.array.size);
      for (std::uint32_t index = 0; index < metrics.via.array.size; ++index) {
        output.metrics.push_back(read_metrics(metrics.via.array.ptr[index]));
      }
      output.plan_epoch = read_u64(field(fields, "plan_epoch"),
                                   "BatchTokenIDOutput.plan_epoch");
      output.plan_digest = read_string(field(fields, "plan_digest"),
                                       "BatchTokenIDOutput.plan_digest");
      output.result_digest = read_string(field(fields, "result_digest"),
                                         "BatchTokenIDOutput.result_digest");
      output.runtime_metrics =
          read_runtime_metrics(field(fields, "runtime_metrics"));
      const auto &input_batches = field(fields, "input_logprobs");
      if (input_batches.type != msgpack::type::ARRAY ||
          input_batches.via.array.size > kMaximumBatchSize)
        throw ProtocolError(
            "BatchTokenIDOutput.input_logprobs must be a bounded array");
      output.input_logprobs.reserve(input_batches.via.array.size);
      for (std::uint32_t row = 0; row < input_batches.via.array.size; ++row) {
        const auto &batch = input_batches.via.array.ptr[row];
        if (batch.type != msgpack::type::ARRAY ||
            batch.via.array.size > kMaximumTokensPerRequest)
          throw ProtocolError("input logprobs row must be a bounded array");
        std::vector<BatchTokenIDOutput::InputTokenLogprob> values;
        values.reserve(batch.via.array.size);
        for (std::uint32_t index = 0; index < batch.via.array.size; ++index)
          values.push_back(read_input_token_logprob(batch.via.array.ptr[index]));
        output.input_logprobs.push_back(std::move(values));
      }
      result = std::move(output);
      break;
    }
    case MessageKind::WorkerError: {
      const auto fields = read_map(
          payload,
          {"request_id", "message", "fatal", "plan_epoch", "plan_digest"},
          "WorkerError");
      WorkerError error;
      const auto &request_id = field(fields, "request_id");
      if (request_id.type != msgpack::type::NIL) {
        error.request_id = read_string(request_id, "WorkerError.request_id");
      }
      error.message =
          read_string(field(fields, "message"), "WorkerError.message");
      error.fatal = read_bool(field(fields, "fatal"), "WorkerError.fatal");
      error.plan_epoch =
          read_u64(field(fields, "plan_epoch"), "WorkerError.plan_epoch");
      error.plan_digest =
          read_string(field(fields, "plan_digest"), "WorkerError.plan_digest");
      result = std::move(error);
      break;
    }
    case MessageKind::FlushCacheReqInput: {
      const auto fields =
          read_map(payload, {"request_id", "timeout_s"}, "FlushCacheReqInput");
      result = FlushCacheReqInput{
          read_string(field(fields, "request_id"), "FlushCacheReqInput.request_id"),
          read_double(field(fields, "timeout_s"), "FlushCacheReqInput.timeout_s")};
      break;
    }
    case MessageKind::FlushCacheReqOutput: {
      const auto fields = read_map(payload, {"request_id", "success", "message"},
                                   "FlushCacheReqOutput");
      result = FlushCacheReqOutput{
          read_string(field(fields, "request_id"), "FlushCacheReqOutput.request_id"),
          read_bool(field(fields, "success"), "FlushCacheReqOutput.success"),
          read_string(field(fields, "message"), "FlushCacheReqOutput.message")};
      break;
    }
    case MessageKind::ExternalCorpusReqInput: {
      const auto fields = read_map(payload, {"operation", "request_id", "corpus_id", "token_chunks"}, "ExternalCorpusReqInput");
      const auto operation = read_u32(field(fields, "operation"), "external_corpus.operation");
      const auto request_id = read_string(field(fields, "request_id"), "external_corpus.request_id");
      const auto corpus_id = read_string(field(fields, "corpus_id"), "external_corpus.corpus_id");
      const auto& chunks = field(fields, "token_chunks");
      if (operation == 0) {
        if (chunks.type != msgpack::type::ARRAY) throw ProtocolError("external corpus token_chunks must be an array");
        AddExternalCorpusReqInput req;
        req.request_id = request_id; req.corpus_id = corpus_id;
        req.token_chunks.emplace();
        for (std::uint32_t i = 0; i < chunks.via.array.size; ++i) {
          const auto& chunk = chunks.via.array.ptr[i];
          if (chunk.type != msgpack::type::ARRAY) throw ProtocolError("external corpus chunk must be an array");
          NgramTokens tokens;
          for (std::uint32_t j = 0; j < chunk.via.array.size; ++j) {
            const auto token = read_i64(chunk.via.array.ptr[j], "external corpus token");
            if (token < INT32_MIN || token > INT32_MAX) throw ProtocolError("external corpus token exceeds int32");
            tokens.push_back(static_cast<std::int32_t>(token));
          }
          req.token_chunks->push_back(std::move(tokens));
        }
        result = ExternalCorpusReqInput{std::move(req)};
      } else {
        if (chunks.type != msgpack::type::NIL) throw ProtocolError("unexpected external corpus token_chunks");
        if (operation == 1) result = ExternalCorpusReqInput{RemoveExternalCorpusReqInput{corpus_id, request_id}};
        else if (operation == 2 && corpus_id.empty()) result = ExternalCorpusReqInput{ListExternalCorporaReqInput{request_id}};
        else throw ProtocolError("invalid external corpus operation");
      }
      break;
    }
    case MessageKind::ExternalCorpusReqOutput: {
      const auto fields = read_map(payload, {"operation", "request_id", "success", "message", "corpus_id",
          "loaded_token_count", "corpus_token_counts"}, "ExternalCorpusReqOutput");
      const auto operation = read_u32(field(fields, "operation"), "external_corpus.operation");
      const auto request_id = read_string(field(fields, "request_id"), "external_corpus.request_id");
      const auto success = read_bool(field(fields, "success"), "external_corpus.success");
      const auto message = read_string(field(fields, "message"), "external_corpus.message");
      const auto corpus_id = read_string(field(fields, "corpus_id"), "external_corpus.corpus_id");
      const auto count = read_u64(field(fields, "loaded_token_count"), "external_corpus.loaded_token_count");
      const auto& entries = field(fields, "corpus_token_counts");
      if (entries.type != msgpack::type::MAP) throw ProtocolError("external corpus counts must be a map");
      std::map<std::string, std::int64_t> counts;
      for (std::uint32_t i = 0; i < entries.via.map.size; ++i) {
        const auto& entry = entries.via.map.ptr[i];
        if (!counts.emplace(read_string(entry.key, "external corpus name"), read_i64(entry.val, "external corpus count")).second)
          throw ProtocolError("duplicate external corpus name");
      }
      if (operation == 0 && counts.empty()) result = ExternalCorpusReqOutput{AddExternalCorpusReqOutput{success, corpus_id, message, count, request_id}};
      else if (operation == 1 && corpus_id.empty() && count == 0 && counts.empty()) result = ExternalCorpusReqOutput{RemoveExternalCorpusReqOutput{success, message, request_id}};
      else if (operation == 2 && corpus_id.empty() && count == 0) result = ExternalCorpusReqOutput{ListExternalCorporaReqOutput{success, std::move(counts), message, request_id}};
      else throw ProtocolError("invalid external corpus result");
      break;
    }
    case MessageKind::HiCacheStorageReqInput: {
      const auto fields = read_map(payload, {"operation", "request_id", "hicache_storage_backend",
          "hicache_storage_backend_extra_config_json", "hicache_storage_prefetch_policy",
          "hicache_write_policy"}, "HiCacheStorageReqInput");
      const auto operation = read_u32(field(fields, "operation"), "hicache_storage.operation");
      auto optional_string = [&](std::string_view key) -> std::optional<std::string> {
        const auto& object = field(fields, key);
        if (object.type == msgpack::type::NIL) return std::nullopt;
        return read_string(object, key);
      };
      HiCacheStorageReqInput req;
      req.request_id = read_string(field(fields, "request_id"), "hicache_storage.request_id");
      auto backend = read_string(field(fields, "hicache_storage_backend"), "hicache_storage_backend");
      auto extra = optional_string("hicache_storage_backend_extra_config_json");
      auto prefetch = optional_string("hicache_storage_prefetch_policy");
      auto write = optional_string("hicache_write_policy");
      if (operation == 0) {
        req.request = AttachHiCacheStorageReqInput{std::move(backend), std::move(extra), std::move(prefetch),
                                                   std::move(write)};
      } else {
        if (!backend.empty() || extra || prefetch || write)
          throw ProtocolError("unexpected HiCache storage attach fields");
        if (operation == 1) req.request = DetachHiCacheStorageReqInput{};
        else if (operation == 2) req.request = ClearHiCacheReqInput{};
        else throw ProtocolError("invalid HiCache storage operation");
      }
      result = std::move(req);
      break;
    }
    case MessageKind::HiCacheStorageReqOutput: {
      const auto fields = read_map(payload, {"request_id", "success", "message"}, "HiCacheStorageReqOutput");
      result = HiCacheStorageReqOutput{
          read_string(field(fields, "request_id"), "HiCacheStorageReqOutput.request_id"),
          read_bool(field(fields, "success"), "HiCacheStorageReqOutput.success"),
          read_string(field(fields, "message"), "HiCacheStorageReqOutput.message")};
      break;
    }
    case MessageKind::Shutdown: {
      const auto fields = read_map(payload, {"reason"}, "Shutdown");
      result =
          Shutdown{read_string(field(fields, "reason"), "Shutdown.reason")};
      break;
    }
    }

    try {
      validate(result);
    } catch (const std::invalid_argument &error) {
      throw ProtocolError(std::string("invalid scheduler IPC payload: ") +
                          error.what());
    }
    if(bytes.size()>kMaximumFrameBytes && !has_multimodal(result))
      throw ProtocolError("oversized scheduler IPC message has no multimodal features");
    return result;
  } catch (const ProtocolError &) {
    throw;
  } catch (const std::exception &error) {
    throw ProtocolError(std::string("malformed MessagePack frame: ") +
                        error.what());
  }
}

IpcEndpoint IpcEndpoint::unique(std::string_view prefix) {
  require(!prefix.empty(), "IPC endpoint prefix must not be empty");
  std::string safe_prefix(prefix);
  for (char &character : safe_prefix) {
    const bool safe = (character >= 'a' && character <= 'z') ||
                      (character >= 'A' && character <= 'Z') ||
                      (character >= '0' && character <= '9') ||
                      character == '-' || character == '_' || character == '.';
    if (!safe)
      character = '-';
  }

  std::filesystem::path directory = std::filesystem::temp_directory_path();
  std::string pattern = (directory / (safe_prefix + "-XXXXXX")).string();
  std::vector<char> mutable_pattern(pattern.begin(), pattern.end());
  mutable_pattern.push_back('\0');
  const int descriptor = ::mkstemp(mutable_pattern.data());
  if (descriptor < 0) {
    throw std::system_error(errno, std::generic_category(),
                            "failed to reserve IPC endpoint path");
  }
  const std::filesystem::path path(mutable_pattern.data());
  const int close_result = ::close(descriptor);
  const int close_error = errno;
  const int unlink_result = ::unlink(path.c_str());
  const int unlink_error = errno;
  if (close_result != 0) {
    if (unlink_result != 0 && unlink_error != ENOENT) {
      // The close failure remains the primary error.
    }
    throw std::system_error(close_error, std::generic_category(),
                            "failed to close IPC endpoint reservation");
  }
  if (unlink_result != 0 && unlink_error != ENOENT) {
    throw std::system_error(unlink_error, std::generic_category(),
                            "failed to prepare IPC endpoint path");
  }
  return IpcEndpoint(path);
}

IpcEndpoint::IpcEndpoint(std::filesystem::path path, bool cleanup)
    : path_(std::filesystem::absolute(std::move(path)).lexically_normal()),
      endpoint_("ipc://" + path_.string()),
      owner_process_id_(static_cast<std::int64_t>(::getpid())),
      cleanup_enabled_(cleanup) {
  require(!path_.empty(), "IPC endpoint path must not be empty");
}

IpcEndpoint::~IpcEndpoint() { cleanup(); }

IpcEndpoint::IpcEndpoint(IpcEndpoint &&other) noexcept
    : path_(std::move(other.path_)), endpoint_(std::move(other.endpoint_)),
      owner_process_id_(other.owner_process_id_),
      cleanup_enabled_(other.cleanup_enabled_) {
  other.cleanup_enabled_ = false;
}

IpcEndpoint &IpcEndpoint::operator=(IpcEndpoint &&other) noexcept {
  if (this == &other)
    return *this;
  cleanup();
  path_ = std::move(other.path_);
  endpoint_ = std::move(other.endpoint_);
  owner_process_id_ = other.owner_process_id_;
  cleanup_enabled_ = other.cleanup_enabled_;
  other.cleanup_enabled_ = false;
  return *this;
}

void IpcEndpoint::cleanup() noexcept {
  if (!cleanup_enabled_ ||
      owner_process_id_ != static_cast<std::int64_t>(::getpid())) {
    return;
  }
  cleanup_enabled_ = false;
  std::error_code error;
  std::filesystem::remove(path_, error);
}

Context::Context() : context_(zmq_ctx_new()) {
  if (!context_)
    throw_zmq("zmq_ctx_new");
#ifdef ZMQ_BLOCKY
  if (zmq_ctx_set(context_, ZMQ_BLOCKY, 0) != 0) {
    const int error = zmq_errno();
    zmq_ctx_term(context_);
    context_ = nullptr;
    throw std::system_error(error, std::generic_category(),
                            std::string("zmq_ctx_set(ZMQ_BLOCKY): ") +
                                zmq_strerror(error));
  }
#endif
}

Context::~Context() {
  if (!context_)
    return;
  (void)zmq_ctx_shutdown(context_);
  while (zmq_ctx_term(context_) != 0 && zmq_errno() == EINTR) {
  }
}

Socket::Socket(Context &context, SocketType type) : type_(type) {
  socket_ = zmq_socket(context.native_handle(),
                       type == SocketType::Push ? ZMQ_PUSH : ZMQ_PULL);
  if (!socket_)
    throw_zmq("zmq_socket");
  const int zero = 0;
  if (zmq_setsockopt(socket_, ZMQ_LINGER, &zero, sizeof(zero)) != 0) {
    const int error = zmq_errno();
    close();
    throw std::system_error(error, std::generic_category(),
                            "zmq_setsockopt(ZMQ_LINGER)");
  }
  const int option = type == SocketType::Push ? ZMQ_SNDHWM : ZMQ_RCVHWM;
  if (zmq_setsockopt(socket_, option, &zero, sizeof(zero)) != 0) {
    const int error = zmq_errno();
    close();
    throw std::system_error(error, std::generic_category(),
                            "zmq_setsockopt(HWM)");
  }
}

Socket::~Socket() { close(); }

Socket::Socket(Socket &&other) noexcept
    : socket_(std::exchange(other.socket_, nullptr)), type_(other.type_) {}

Socket &Socket::operator=(Socket &&other) noexcept {
  if (this == &other)
    return *this;
  close();
  socket_ = std::exchange(other.socket_, nullptr);
  type_ = other.type_;
  return *this;
}

void Socket::close() noexcept {
  if (!socket_)
    return;
  (void)zmq_close(socket_);
  socket_ = nullptr;
}

void Socket::bind(std::string_view endpoint) {
  (void)endpoint_path(endpoint);
  const std::string address(endpoint);
  if (zmq_bind(socket_, address.c_str()) != 0)
    throw_zmq("zmq_bind");
}

void Socket::connect(std::string_view endpoint) {
  (void)endpoint_path(endpoint);
  const std::string address(endpoint);
  if (zmq_connect(socket_, address.c_str()) != 0)
    throw_zmq("zmq_connect");
}

void Socket::send(const Message &message) {
  const auto bytes = encode(message);
  if (!send_encoded(bytes,false)) {
    throw std::runtime_error("blocking ZeroMQ send unexpectedly would block");
  }
}

bool Socket::try_send(const Message &message) {
  const auto bytes = encode(message);
  return try_send_encoded(bytes);
}

bool Socket::try_send_encoded(std::span<const std::byte> bytes) {
  return send_encoded(bytes, true);
}

bool Socket::send_encoded(std::span<const std::byte> bytes,bool nonblocking) {
  if(bytes.size()<=kMaximumFrameBytes) return send_bytes(bytes,nonblocking);
  if(type_!=SocketType::Push) throw std::logic_error("send is valid only on a PUSH socket");
  // Feature sizes come from the processor, not a model-specific IPC ceiling.
  // ZeroMQ delivers multipart messages atomically; HWM applies to the whole
  // message, so only its first frame may return EAGAIN.
  for(std::size_t offset=0;offset<bytes.size();) {
    const auto count=std::min(kMaximumFrameBytes,bytes.size()-offset);
    const bool more=offset+count<bytes.size();
    const int flags=(more?ZMQ_SNDMORE:0) | (nonblocking && offset==0?ZMQ_DONTWAIT:0);
    const int result=zmq_send(socket_,bytes.data()+offset,count,flags);
    if(result<0) {
      if(offset==0 && nonblocking && zmq_errno()==EAGAIN) return false;
      throw_zmq("zmq_send multimodal feature fragment");
    }
    if(static_cast<std::size_t>(result)!=count) throw std::runtime_error("partial multimodal feature fragment");
    offset+=count;
  }
  return true;
}

Message Socket::receive() {
  auto bytes = receive_bytes();
  if (!bytes) {
    throw std::runtime_error(
        "blocking ZeroMQ receive unexpectedly would block");
  }
  return decode(*bytes);
}

std::optional<Message> Socket::try_receive() {
  auto bytes = receive_bytes(true);
  if (!bytes)
    return std::nullopt;
  return decode(*bytes);
}

bool Socket::poll(std::chrono::milliseconds timeout) const {
  if (type_ != SocketType::Pull) {
    throw std::logic_error("input polling is valid only on a PULL socket");
  }
  require(timeout.count() >= -1, "poll timeout must be -1 or non-negative");
  zmq_pollitem_t item{};
  item.socket = socket_;
  item.events = ZMQ_POLLIN;
  const auto maximum = static_cast<std::chrono::milliseconds::rep>(
      std::numeric_limits<long>::max());
  const long milliseconds = timeout.count() > maximum
                                ? std::numeric_limits<long>::max()
                                : static_cast<long>(timeout.count());
  int result;
  do {
    result = zmq_poll(&item, 1, milliseconds);
  } while (result < 0 && zmq_errno() == EINTR);
  if (result < 0)
    throw_zmq("zmq_poll");
  return result > 0 && (item.revents & ZMQ_POLLIN) != 0;
}

bool Socket::send_bytes(std::span<const std::byte> bytes, bool nonblocking) {
  if (type_ != SocketType::Push) {
    throw std::logic_error("send is valid only on a PUSH socket");
  }
  if (bytes.size() > kMaximumFrameBytes) {
    throw std::length_error("scheduler IPC frame exceeds the limit");
  }
  static constexpr char kEmpty = '\0';
  const void *data = bytes.empty() ? static_cast<const void *>(&kEmpty)
                                   : static_cast<const void *>(bytes.data());
  const int result =
      zmq_send(socket_, data, bytes.size(), nonblocking ? ZMQ_DONTWAIT : 0);
  if (result < 0) {
    if (nonblocking && zmq_errno() == EAGAIN)
      return false;
    throw_zmq("zmq_send");
  }
  if (static_cast<std::size_t>(result) != bytes.size()) {
    throw std::runtime_error("ZeroMQ sent a partial message frame");
  }
  return true;
}

std::optional<std::vector<std::byte>> Socket::receive_bytes(bool nonblocking) {
  if (type_ != SocketType::Pull) {
    throw std::logic_error("receive is valid only on a PULL socket");
  }
  std::vector<std::byte> bytes;
  bool first=true;
  while(true) {
    zmq_msg_t message;
    if(zmq_msg_init(&message)!=0) throw_zmq("zmq_msg_init");
    const int result=zmq_msg_recv(&message,socket_,first && nonblocking?ZMQ_DONTWAIT:0);
    if(result<0) {
      const int error=zmq_errno(); (void)zmq_msg_close(&message);
      if(first && nonblocking && error==EAGAIN) return std::nullopt;
      throw std::system_error(error,std::generic_category(),std::string("zmq_msg_recv: ")+zmq_strerror(error));
    }
    const auto size=zmq_msg_size(&message);
    if(size>kMaximumFrameBytes || size>bytes.max_size()-bytes.size()) {
      (void)zmq_msg_close(&message);throw ProtocolError("received scheduler IPC frame exceeds the limit");
    }
    const bool more=zmq_msg_more(&message);
    try {
      if(size) {
        const auto* begin=reinterpret_cast<const std::byte*>(zmq_msg_data(&message));
        bytes.insert(bytes.end(),begin,begin+size);
      }
    } catch(...) { (void)zmq_msg_close(&message);throw; }
    if(zmq_msg_close(&message)!=0) throw_zmq("zmq_msg_close");
    if(!more) break;
    first=false;
  }
  return bytes;
}

} // namespace qvac_grid::scheduler_ipc
