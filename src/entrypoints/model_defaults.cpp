#include "qvac_grid/entrypoints/model_defaults.h"
#include "qvac_grid/entrypoints/http_json.h"
#include "qvac_grid/model_executor/decode_graph_schedule.h"
#include "qvac_grid/speculative/adaptive_spec_params.h"
#include <strings.h>
#include <algorithm>
#include <fstream>
#include <iostream>
#include <set>

namespace qvac_grid {
namespace {
void keys(const json::Value& value, std::initializer_list<std::string_view> allowed) {
  for (const auto& [key, _] : value.object())
    if (std::find(allowed.begin(), allowed.end(), key) == allowed.end())
      throw std::invalid_argument("unknown model defaults key: " + key);
}
std::int64_t positive(const json::Value& value) {
  if (!value.is_integer() || value.integer() <= 0)
    throw std::invalid_argument("model defaults requires a positive integer");
  return value.integer();
}
bool subset(const json::Value& selector, const json::Value& actual) {
  if (selector.is_object()) {
    if (!actual.is_object()) return false;
    for (const auto& [key, value] : selector.object()) {
      const auto it = actual.object().find(key);
      if (it == actual.object().end() || !subset(value, it->second)) return false;
    }
    return true;
  }
  return http_json::serialize_json(selector) == http_json::serialize_json(actual);
}
std::size_t selector_leaves(const json::Value& value) {
  if (!value.is_object()) return 1;
  std::size_t count = 0;
  for (const auto& [_, child] : value.object()) count += selector_leaves(child);
  return count;
}
bool model_matches(const ModelDefaultsEntry& entry, const ModelConfig& model, std::size_t tp) {
  return (entry.tp_sizes.empty() || std::find(entry.tp_sizes.begin(), entry.tp_sizes.end(), tp) != entry.tp_sizes.end()) &&
      std::find(model.architectures.begin(), model.architectures.end(), entry.architecture) != model.architectures.end() &&
      (entry.model_type.empty() || entry.model_type == model.model_type) &&
      (entry.quantization.is_null() || (entry.quantization.is_string()
          ? entry.quantization.string() == (model.quant_method.empty() ? "none" : model.quant_method)
          : subset(entry.quantization, model.quantization_config)));
}
bool gpu_matches(const json::Value& selector, const ModelDefaultsGpu& gpu) {
  const auto& fields = selector.object();
  if (fields.contains("compute_capability")) {
    const auto& cc = selector.at("compute_capability").array();
    if (gpu.compute_major != cc[0].integer() || gpu.compute_minor != cc[1].integer()) return false;
  }
  if (fields.contains("device_name") && selector.at("device_name").string() != gpu.device_name) return false;
  if (fields.contains("memory_min_bytes") && gpu.memory_bytes < static_cast<std::uint64_t>(selector.at("memory_min_bytes").integer())) return false;
  if (fields.contains("memory_max_bytes") && gpu.memory_bytes > static_cast<std::uint64_t>(selector.at("memory_max_bytes").integer())) return false;
  return true;
}
// Adaptive graph buckets and widths were qualified together. Keep the ordinary
// algorithm and graph defaults when an explicit launch selects a different mode.
bool use_adaptive_defaults(const ModelDefaultsEntry& entry, const ModelConfig& model,
                           const ServerArgs& args) {
  if (entry.adaptive_values.object().empty()) return false;
  const auto& algorithm = entry.values.at("--speculative-algorithm").string();
  if (strcasecmp(algorithm.c_str(), args.speculative_algorithm.c_str()) != 0 ||
      args.attn_dp_size > 1 || args.disable_cuda_graph || args.disable_decode_cuda_graph ||
      args.disable_cuda_graph_padding) return false;
  if (args.speculative_num_draft_tokens && !args.speculative_adaptive) return false;
  const auto& explicit_flags = args.explicit_server_options;
  if (std::find(explicit_flags.begin(), explicit_flags.end(), "--speculative-adaptive-policy")
          != explicit_flags.end() && args.speculative_adaptive_policy != "cost") return false;
  const auto& config = entry.adaptive_values.at("--speculative-adaptive-config").string();
  if (args.speculative_adaptive_config.empty()) {
    const auto candidates = resolve_candidate_steps_from_config(config);
    if (candidates.back() != model.dspark_block_size) return false;
  }
  if (!args.cuda_graph_batch_sizes.empty()) {
    const auto buckets = parse_cuda_graph_batch_sizes(args.cuda_graph_batch_sizes);
    return *std::max_element(buckets.begin(), buckets.end()) >= args.max_running_requests;
  }
  if (args.cuda_graph_max_bs_decode > 0)
    return args.cuda_graph_max_bs_decode >= args.max_running_requests;
  const auto& buckets = entry.adaptive_values.at("--cuda-graph-bs-decode").array();
  return std::any_of(buckets.begin(), buckets.end(), [&](const auto& bucket) {
    return bucket.integer() >= args.max_running_requests;
  });
}
} // namespace

std::vector<ModelDefaultsEntry> load_model_defaults(const std::filesystem::path& directory) {
  std::vector<std::filesystem::path> files;
  for (const auto& f : std::filesystem::directory_iterator(directory))
    if (f.is_regular_file() && f.path().extension() == ".json") files.push_back(f.path());
  std::sort(files.begin(), files.end());
  std::vector<ModelDefaultsEntry> entries;
  std::set<std::string> ids;
  for (const auto& file : files) {
    try {
      std::ifstream input(file);
      if (!input) throw std::invalid_argument("cannot read defaults file");
      const auto root = json::parse(std::string(std::istreambuf_iterator<char>(input), {}));
      keys(root, {"schema_version", "entries"});
      if (!root.at("schema_version").is_integer() || root.at("schema_version").integer() != 1)
        throw std::invalid_argument("unsupported model defaults schema_version");
      for (const auto& entry : root.at("entries").array()) {
        keys(entry, {"id", "architecture", "model_type", "quantization", "tp_size", "gpu", "values", "adaptive_values", "attn_dp_rank_values", "speculative_expert_layout", "launch_layout", "reason"});
        ModelDefaultsEntry e{.id = entry.at("id").string(),
          .architecture = entry.at("architecture").string(), .source = file.filename().string(),
          .values = entry.at("values")};
        const auto& fields = entry.object();
        if (fields.contains("tp_size")) {
          const auto& tp = entry.at("tp_size");
          if (tp.is_array()) {
            if (tp.array().empty()) throw std::invalid_argument("empty TP selector");
            for (const auto& n : tp.array()) e.tp_sizes.push_back(positive(n));
          } else e.tp_sizes.push_back(positive(tp));
          auto unique = e.tp_sizes;
          std::sort(unique.begin(), unique.end());
          if (std::adjacent_find(unique.begin(), unique.end()) != unique.end())
            throw std::invalid_argument("duplicate TP selector");
          ++e.specificity;
        }
        if (fields.contains("model_type")) {
          e.model_type = entry.at("model_type").string();
          if (e.model_type.empty()) throw std::invalid_argument("empty model_type selector");
          ++e.specificity;
        }
        if (fields.contains("quantization")) {
          e.quantization = entry.at("quantization");
          if ((!e.quantization.is_string() || e.quantization.string().empty()) &&
              (!e.quantization.is_object() || e.quantization.object().empty()))
            throw std::invalid_argument("quantization selector requires method string or nonempty config subset");
          e.specificity += selector_leaves(e.quantization);
        }
        if (fields.contains("gpu")) e.gpu = entry.at("gpu");
        if (e.id.empty() || e.architecture.empty() || !ids.insert(e.id).second ||
            entry.at("reason").string().empty() || e.values.object().empty())
          throw std::invalid_argument("model defaults needs unique id, architecture, values and reason");
        keys(e.gpu, {"compute_capability", "device_name", "memory_min_bytes", "memory_max_bytes"});
        const auto& gpu = e.gpu.object();
        e.specificity += gpu.size();
        if (gpu.contains("compute_capability")) {
          const auto& cc = e.gpu.at("compute_capability").array();
          if (cc.size() != 2 || !cc[0].is_integer() || !cc[1].is_integer() ||
              cc[0].integer() <= 0 || cc[1].integer() < 0 || cc[1].integer() > 9)
            throw std::invalid_argument("invalid GPU compute_capability");
        }
        if (gpu.contains("device_name") && e.gpu.at("device_name").string().empty())
          throw std::invalid_argument("empty GPU device_name");
        for (const auto key : {"memory_min_bytes", "memory_max_bytes"})
          if (gpu.contains(key)) positive(e.gpu.at(key));
        if (gpu.contains("memory_min_bytes") && gpu.contains("memory_max_bytes") &&
            e.gpu.at("memory_min_bytes").integer() > e.gpu.at("memory_max_bytes").integer())
          throw std::invalid_argument("reversed GPU memory range");
        if (fields.contains("launch_layout")) {
          // Layout defaults follow the hardware the entry was measured on.
          const auto& layout = entry.at("launch_layout");
          keys(layout, {"tp_size", "attn_dp_size", "ep_size", "enable_dp_lm_head", "exact_device_count"});
          const auto& layout_fields = layout.object();
          if (layout_fields.contains("exact_device_count") && !layout.at("exact_device_count").is_boolean())
            throw std::invalid_argument("launch_layout exact_device_count must be a boolean");
          if (!layout_fields.contains("tp_size")) throw std::invalid_argument("launch_layout needs tp_size");
          const auto tp = positive(layout.at("tp_size"));
          if (gpu.empty()) throw std::invalid_argument("launch_layout needs a gpu selector");
          if (!e.tp_sizes.empty() &&
              std::find(e.tp_sizes.begin(), e.tp_sizes.end(), static_cast<std::size_t>(tp)) == e.tp_sizes.end())
            throw std::invalid_argument("launch_layout tp_size is not one of the entry's tp_size");
          const auto dp = layout_fields.contains("attn_dp_size") ? positive(layout.at("attn_dp_size")) : 1;
          if (tp % dp != 0) throw std::invalid_argument("launch_layout attn_dp_size must divide tp_size");
          if (layout_fields.contains("ep_size") && tp % positive(layout.at("ep_size")) != 0)
            throw std::invalid_argument("launch_layout ep_size must divide tp_size");
          if (layout_fields.contains("enable_dp_lm_head") &&
              (!layout.at("enable_dp_lm_head").is_boolean() || !layout.at("enable_dp_lm_head").boolean() || dp == 1))
            throw std::invalid_argument("launch_layout enable_dp_lm_head must be true, with attn_dp_size above 1");
          e.launch_layout = layout;
        }
        ServerArgs check;
        check.model_path = "catalog-validation"; check.artifact_directory = "catalog-validation";
        apply_server_arg_defaults(check, e.values); // Validate even unmatched or explicitly overridden entries.
        const auto per_rank_values = [&](const json::Value& per_rank) {
          if (!per_rank.is_object() || per_rank.object().empty())
            throw std::invalid_argument("attn_dp_rank_values must be a nonempty object");
          keys(per_rank, {"--chunked-prefill-size"});
          positive(per_rank.at("--chunked-prefill-size"));
          apply_server_arg_defaults(check, per_rank);
        };
        if (fields.contains("speculative_expert_layout")) {
          const auto& layout = entry.at("speculative_expert_layout");
          keys(layout, {"algorithm", "attn_dp_size", "ep_size", "backend", "values", "attn_dp_rank_values",
                        "overlap_rank_chunks", "alternate_backends"});
          positive(layout.at("attn_dp_size"));
          positive(layout.at("ep_size"));
          keys(layout.at("values"), {"--context-length", "--max-running-requests", "--mem-fraction-static",
                                     "--max-total-tokens", "--enable-two-batch-overlap",
                                     "--enable-tbo-fused-moe-finalize"});
          if (layout.object().contains("attn_dp_rank_values")) per_rank_values(layout.at("attn_dp_rank_values"));
          const auto& values = layout.at("values").object();
          if (layout.object().contains("overlap_rank_chunks")) {
            std::set<std::int64_t> chunks;
            for (const auto& chunk : layout.at("overlap_rank_chunks").array())
              if (!chunks.insert(positive(chunk)).second) throw std::invalid_argument("duplicate overlap_rank_chunks");
            if (chunks.empty()) throw std::invalid_argument("empty overlap_rank_chunks");
          } else if (values.contains("--enable-two-batch-overlap") || values.contains("--enable-tbo-fused-moe-finalize")) {
            throw std::invalid_argument("layout two-batch overlap values need overlap_rank_chunks");
          }
          auto flags = values;
          if (layout.object().contains("alternate_backends")) {
            std::set<std::string> seen{layout.at("backend").string()};
            for (const auto& alternate : layout.at("alternate_backends").array()) {
              if (alternate.string().empty() || !seen.insert(alternate.string()).second)
                throw std::invalid_argument("duplicate or empty alternate MoE backend");
              apply_server_arg_defaults(check, json::Value(json::Value::Object{{"--moe-runner-backend", alternate}}));
            }
          }
          flags.emplace("--moe-runner-backend", layout.at("backend"));
          flags.emplace("--speculative-algorithm", layout.at("algorithm"));
          apply_server_arg_defaults(check, json::Value(flags));
          e.speculative_expert_layout = layout;
        }
        if (fields.contains("adaptive_values")) {
          const auto& adaptive = entry.at("adaptive_values");
          keys(adaptive, {"--speculative-adaptive", "--speculative-adaptive-policy",
                          "--speculative-adaptive-config", "--cuda-graph-bs-decode"});
          const auto name = std::filesystem::path(adaptive.at("--speculative-adaptive-config").string());
          if (name.has_parent_path() || name.extension() != ".json")
            throw std::invalid_argument("catalog adaptive config must name a JSON file in policies/");
          const auto path = std::filesystem::absolute(directory / "policies" / name);
          if (strcasecmp(e.values.at("--speculative-algorithm").string().c_str(), "DSPARK") != 0 ||
              !adaptive.at("--speculative-adaptive").boolean() ||
              adaptive.at("--speculative-adaptive-policy").string() != "cost" ||
              adaptive.at("--cuda-graph-bs-decode").array().empty() ||
              resolve_candidate_steps_from_config(path).front() <= 0)
            throw std::invalid_argument("catalog adaptive values require a positive-width DSpark cost policy");
          auto flags = adaptive.object();
          flags.erase("--speculative-adaptive-config");
          apply_server_arg_defaults(check, json::Value(flags));
          flags.emplace("--speculative-adaptive-config", json::Value(path.string()));
          e.adaptive_values = json::Value(std::move(flags));
        }
        if (fields.contains("attn_dp_rank_values")) {
          per_rank_values(entry.at("attn_dp_rank_values"));
          e.attn_dp_rank_values = entry.at("attn_dp_rank_values");
        }
        entries.push_back(std::move(e));
      }
    } catch (const std::exception& error) {
      throw std::invalid_argument("model defaults " + file.string() + ": " + error.what());
    }
  }
  return entries;
}

bool has_model_defaults(const std::vector<ModelDefaultsEntry>& entries,
                        const ModelConfig& model, std::size_t tp) {
  return std::any_of(entries.begin(), entries.end(), [&](const auto& e) { return model_matches(e, model, tp); });
}

bool has_launch_layout_defaults(const std::vector<ModelDefaultsEntry>& entries, const ModelConfig& model) {
  return std::any_of(entries.begin(), entries.end(), [&](const auto& e) {
    return !e.launch_layout.is_null() &&
           model_matches(e, model, static_cast<std::size_t>(e.launch_layout.at("tp_size").integer()));
  });
}

void apply_launch_layout_defaults(ServerArgs& args, const ModelConfig& model,
                                  const std::vector<ModelDefaultsGpu>& devices,
                                  const std::vector<ModelDefaultsEntry>& entries) {
  if (args.disable_model_defaults) return;
  const auto given = [&](std::string_view flag) {
    return std::find(args.explicit_server_options.begin(), args.explicit_server_options.end(), flag) !=
           args.explicit_server_options.end();
  };
  const auto group_size = given("--tp-size") ? args.tp_size : devices.size();
  const ModelDefaultsEntry* match = nullptr;
  const ModelDefaultsEntry* tied = nullptr;
  for (const auto& entry : entries) {
    if (entry.launch_layout.is_null()) continue;
    const auto tp = static_cast<std::size_t>(entry.launch_layout.at("tp_size").integer());
    if (entry.launch_layout.object().contains("exact_device_count") &&
        entry.launch_layout.at("exact_device_count").boolean() && group_size != tp)
      continue;
    if (!model_matches(entry, model, tp) || devices.size() < tp ||
        !std::all_of(devices.begin(), devices.begin() + static_cast<std::ptrdiff_t>(tp),
                     [&](const auto& d) { return gpu_matches(entry.gpu, d); }))
      continue;
    if (!match || entry.specificity > match->specificity) { match = &entry; tied = nullptr; }
    else if (entry.specificity == match->specificity) tied = &entry;
  }
  if (tied) throw std::invalid_argument("ambiguous model defaults launch layout: " + match->id + " and " + tied->id);
  if (!match) return;
  const auto& layout = match->launch_layout;
  const auto& fields = layout.object();
  const auto tp = static_cast<std::size_t>(layout.at("tp_size").integer());
  std::vector<std::pair<std::string, json::Value>> applied;
  if (!given("--tp-size")) {
    args.tp_size = tp;
    applied.emplace_back("--tp-size", layout.at("tp_size"));
  }
  // The attention-DP values were qualified at the entry's TP size. --dp-size
  // (replicas, or attention DP in the deprecated --enable-dp-attention
  // spelling) is an explicit DP choice as well.
  if (args.tp_size == tp && fields.contains("attn_dp_size") && !given("--attn-dp-size") &&
      !given("--dp-size") && !given("--enable-dp-attention")) {
    args.attn_dp_size = static_cast<std::size_t>(layout.at("attn_dp_size").integer());
    applied.emplace_back("--attn-dp-size", layout.at("attn_dp_size"));
  }
  // An explicit attention layout can select a different expert configuration.
  if (args.tp_size == tp && fields.contains("ep_size") && !given("--ep-size") &&
      (!fields.contains("attn_dp_size") || args.attn_dp_size == static_cast<std::size_t>(layout.at("attn_dp_size").integer()))) {
    args.ep_size = static_cast<std::size_t>(layout.at("ep_size").integer());
    applied.emplace_back("--ep-size", layout.at("ep_size"));
  }
  // Without attention DP the DP LM head is dropped anyway (handle_data_parallelism).
  if (args.tp_size == tp && fields.contains("enable_dp_lm_head") && !given("--enable-dp-lm-head") &&
      args.attn_dp_size > 1) {
    args.enable_dp_lm_head = true;
    applied.emplace_back("--enable-dp-lm-head", layout.at("enable_dp_lm_head"));
  }
  if (applied.empty()) return;
  auto record = args.applied_model_defaults.object();
  std::string line;
  for (const auto& [flag, value] : applied) {
    record[flag] = json::Value(json::Value::Object{
        {"entry", json::Value(match->id)}, {"file", json::Value(match->source)}, {"value", value}});
    line += ' ' + flag + '=' + http_json::serialize_json(value);
  }
  args.applied_model_defaults = json::Value(std::move(record));
  std::clog << "model defaults " << match->source << ':' << match->id << " launch layout:" << line << " ("
            << devices.size() << " visible GPUs from --base-gpu-id, the first " << tp << " match)\n";
}

void apply_model_defaults(ServerArgs& args, const ModelConfig& model,
                          const std::vector<ModelDefaultsGpu>& devices,
                          const std::vector<ModelDefaultsEntry>& entries,
                          const SpeculativeDefaultCheck& speculation_unsupported,
                          const LayoutDefaultCheck& layout_unsupported) {
  if (args.disable_model_defaults || !has_model_defaults(entries, model, args.tp_size)) return;
  const ModelDefaultsEntry* match = nullptr;
  const ModelDefaultsEntry* tied = nullptr;
  for (const auto& entry : entries) {
    if (!model_matches(entry, model, args.tp_size)) continue;
    if (!entry.gpu.object().empty()) {
      if (devices.size() != args.tp_size)
        throw std::invalid_argument("model defaults needs metadata for every TP device");
      if (!std::all_of(devices.begin(), devices.end(), [&](const auto& d) { return gpu_matches(entry.gpu, d); })) continue;
    }
    if (!match || entry.specificity > match->specificity) { match = &entry; tied = nullptr; }
    else if (entry.specificity == match->specificity) tied = &entry;
  }
  if (tied) throw std::invalid_argument("ambiguous model defaults: " + match->id + " and " + tied->id);
  if (!match) return;
  const auto given = [&](std::string_view option) {
    return std::find(args.explicit_server_options.begin(), args.explicit_server_options.end(), option) !=
           args.explicit_server_options.end();
  };
  // DFlash draft parameters belong to the external draft selected by this entry.
  const bool override_dflash = given("--speculative-algorithm") &&
      match->values.object().contains("--speculative-algorithm") &&
      strcasecmp(match->values.at("--speculative-algorithm").string().c_str(), "DFLASH") == 0 &&
      strcasecmp(args.speculative_algorithm.c_str(), "DFLASH") != 0;
  json::Value::Object values;
  for (const auto& [flag, value] : match->values.object()) {
    if (given(canonical_server_option(flag)) || (override_dflash && flag.starts_with("--speculative-"))) continue;
    if ((flag == "--cuda-graph-bs-decode" && given("--cuda-graph-max-bs-decode")) ||
        (flag == "--cuda-graph-bs-prefill" && given("--cuda-graph-max-bs-prefill"))) continue;
    values.emplace(flag, value);
  }
  // Per-rank values: each attention-DP rank gets the entry's value as its own
  // token budget; the DP split (handle_data_parallelism) divides the launch
  // value back per rank.
  if (args.attn_dp_size > 1)
    for (const auto& [flag, per_rank] : match->attn_dp_rank_values.object()) {
      if (std::find(args.explicit_server_options.begin(), args.explicit_server_options.end(),
                    canonical_server_option(flag)) != args.explicit_server_options.end()) continue;
      values.insert_or_assign(flag, json::Value(per_rank.integer() *
                                                static_cast<std::int64_t>(args.attn_dp_size)));
    }
  auto candidate = args;
  apply_server_arg_defaults(candidate, json::Value(values));
  // A catalog speculative algorithm that the explicit flags rule out is
  // dropped; an explicit algorithm is rejected.
  if (speculation_unsupported && values.contains("--speculative-algorithm")) {
    if (const auto reason = speculation_unsupported(candidate)) {
      std::erase_if(values, [](const auto& item) { return item.first.starts_with("--speculative-"); });
      candidate = args;
      apply_server_arg_defaults(candidate, json::Value(values));
      std::clog << "model defaults " << match->source << ':' << match->id
                << ": speculative decoding not applied (" << *reason << ")\n";
    }
  }
  // As for speculation: a catalog value the launch's layout or other flags
  // rule out is withdrawn; explicit flags never reach `values`.
  if (layout_unsupported) {
    std::vector<std::string> withdrawn;
    for (const auto& flag : layout_unsupported(candidate))
      if (values.erase(flag)) withdrawn.push_back(flag);
    if (!withdrawn.empty()) {
      candidate = args;
      apply_server_arg_defaults(candidate, json::Value(values));
      for (const auto& flag : withdrawn)
        std::clog << "model defaults " << match->source << ':' << match->id << ": " << flag
                  << " not applied (unsupported by this launch)\n";
    }
  }
  const auto& layout = match->speculative_expert_layout;
  if (!layout.is_null() && candidate.enable_dp_lm_head &&
      candidate.attn_dp_size == static_cast<std::size_t>(layout.at("attn_dp_size").integer()) &&
      strcasecmp(candidate.speculative_algorithm.c_str(), layout.at("algorithm").string().c_str()) == 0) {
    const auto ep = static_cast<std::size_t>(layout.at("ep_size").integer());
    const auto& backend = layout.at("backend").string();
    const auto explicit_flag = [&](std::string_view flag) {
      return std::find(args.explicit_server_options.begin(), args.explicit_server_options.end(), flag) !=
             args.explicit_server_options.end();
    };
    const auto& fields = layout.object();
    const bool alternate = fields.contains("alternate_backends") &&
        std::any_of(layout.at("alternate_backends").array().begin(), layout.at("alternate_backends").array().end(),
                    [&](const auto& value) { return value.string() == candidate.moe_runner_backend; });
    if ((!explicit_flag("--ep-size") || candidate.ep_size == ep) &&
        (!explicit_flag("--moe-runner-backend") || candidate.moe_runner_backend == backend || alternate)) {
      auto policy = layout.at("values").object();
      const auto dp = static_cast<std::int64_t>(candidate.attn_dp_size);
      // The layout's per-rank values replace the entry's on the launches it serves.
      if (layout.object().contains("attn_dp_rank_values"))
        for (const auto& [flag, per_rank] : layout.at("attn_dp_rank_values").object())
          policy.insert_or_assign(flag, json::Value(per_rank.integer() * dp));
      policy.emplace("--moe-runner-backend", layout.at("backend"));
      for (const auto& flag : args.explicit_server_options) policy.erase(flag);
      // A different local chunk changes the router and shared GEMM shapes.
      // Apply the schedule default only to the per-rank chunks it qualified.
      const auto chunk = policy.contains("--chunked-prefill-size")
                             ? policy.at("--chunked-prefill-size").integer() : candidate.chunked_prefill_size;
      const auto qualified = layout.object().contains("overlap_rank_chunks")
                                 ? layout.at("overlap_rank_chunks").array() : json::Value::Array{};
      if (std::none_of(qualified.begin(), qualified.end(), [&](const auto& c) { return chunk == c.integer() * dp; })) {
        policy.erase("--enable-two-batch-overlap");
        policy.erase("--enable-tbo-fused-moe-finalize");
      }
      apply_server_arg_defaults(candidate, json::Value(policy));
      for (const auto& [flag, value] : policy) values.insert_or_assign(flag, value);
      if (!explicit_flag("--ep-size")) {
        candidate.ep_size = ep;
        values.insert_or_assign("--ep-size", layout.at("ep_size"));
      }
    }
  }
  if (use_adaptive_defaults(*match, model, candidate)) {
    auto policy = match->adaptive_values.object();
    const auto config = policy.extract("--speculative-adaptive-config");
    for (const auto& flag : args.explicit_server_options) policy.erase(flag);
    if (args.cuda_graph_max_bs_decode > 0) policy.erase("--cuda-graph-bs-decode");
    apply_server_arg_defaults(candidate, json::Value(policy));
    values.insert(policy.begin(), policy.end());
    if (candidate.speculative_adaptive_config.empty()) {
      candidate.speculative_adaptive_config = config.mapped().string();
      values.emplace(config.key(), config.mapped());
    }
  }
  // Only catalog values are in this map. An explicit enable still reaches
  // the server's normal compatibility check.
  if ((!candidate.enable_two_batch_overlap || candidate.moe_runner_backend != "humming_adaptive") &&
      values.erase("--enable-tbo-fused-moe-finalize"))
    candidate.enable_tbo_fused_moe_finalize = false;
  auto applied = args.applied_model_defaults.object();
  for (const auto& [flag, value] : values)
    applied[flag] = json::Value(json::Value::Object{
        {"entry", json::Value(match->id)}, {"file", json::Value(match->source)}, {"value", value}});
  candidate.applied_model_defaults = json::Value(std::move(applied));
  args = std::move(candidate);
  for (const auto& [flag, value] : values)
    std::clog << "model defaults " << match->source << ':' << match->id << ' ' << flag
              << '=' << http_json::serialize_json(value) << '\n';
}
} // namespace qvac_grid
