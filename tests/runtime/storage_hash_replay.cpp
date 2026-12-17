// Storage page keys and tree node hashes, one JSON case per line.
#include "qvac_grid/utils/json.h"
#include "qvac_grid/mem_cache/storage_hash.h"
#include "qvac_grid/common/sha256.h"
#include "qvac_grid/mem_cache/unified_cache/full_component.h"
#include "qvac_grid/mem_cache/unified_cache/unified_tree_core.h"
#include "qvac_grid/mem_cache/unified_radix_cache.h"
#include <iostream>
#include <sstream>
#include <stdexcept>

using namespace qvac_grid;
using namespace qvac_grid::unified_cache;
using I = std::int64_t;

std::vector<I> tokens(const json::Value& value) {
  std::vector<I> out;
  for (const auto& token : value.array()) out.push_back(token.integer());
  return out;
}
std::optional<std::string> text(const json::Value& value) {
  if (value.is_null()) return std::nullopt;
  return value.string();
}
std::optional<std::string_view> view(const std::optional<std::string>& value) {
  return value ? std::optional<std::string_view>(*value) : std::nullopt;
}
void strings(std::ostream& out, const std::vector<std::string>& values) {
  out << '[';
  for (std::size_t i = 0; i < values.size(); ++i) out << (i ? "," : "") << json::quote_string(values[i]);
  out << ']';
}
void maybe_strings(std::ostream& out, const std::optional<std::vector<std::string>>& values) {
  if (values) strings(out, *values); else out << "null";
}
void maybe_string(std::ostream& out, const std::optional<std::string>& value) {
  if (value) out << json::quote_string(*value); else out << "null";
}

std::string tree(const json::Value& op) {
  CacheInitParams params;
  params.page_size = op.at("page").integer();
  params.tree_components = {ComponentType::FULL};
  UnifiedRadixCache::AllocatorPort port;
  port.translate_full_to_swa = [](const auto& x) { return x; };
  port.set_full_to_swa_mapping = [](const auto&, const auto&) {};
  port.clear_full_to_swa_mapping = [](const auto&) {};
  port.free_kv = port.free_swa_kv = port.free_full_kv = port.free_full_attn_kv = [](const auto&) {};
  UnifiedRadixCache context(port, params);
  FullComponent full(context, params);
  UnifiedTreeCore core(params, {&full});
  core.enable_storage = op.at("storage").boolean();
  I slot = 0;
  for (const auto& insert : op.at("inserts").array()) {
    if (insert.object().contains("enable")) {
      core.enable_storage = insert.at("enable").boolean();
      continue;
    }
    const auto key = tokens(insert.at("key"));
    const std::string extra = insert.at("extra").string();
    IndexTensor value(key.size());
    for (auto& v : value) v = static_cast<std::int32_t>(++slot);
    InsertParams p;
    p.key = key; p.value = value; p.extra_key = extra;
    auto step = core.begin_insert(p);
    while (!step.result) step = core.resume_insert();
    core.end_insert();
  }
  std::ostringstream out;
  out << "{\"filled\":" << (op.at("backfill").boolean() ? core.backfill_missing_hash_values() : -1)
      << ",\"nodes\":[";
  bool first = true;
  core.for_each_node([&](const UnifiedTreeNode& node) {
    out << (first ? "" : ",") << "{\"id\":" << node.id << ",\"parent\":";
    first = false;
    if (node.parent) out << node.parent->id; else out << "null";
    out << ",\"key\":[";
    for (std::size_t i = 0; i < node.key.size(); ++i) out << (i ? "," : "") << node.key[i];
    out << "],\"extra\":";
    if (node.has_extra) out << json::quote_string(node.extra); else out << "null";
    out << ",\"hash\":";
    maybe_strings(out, node.hash_value);
    out << ",\"last\":";
    maybe_string(out, core.get_last_hash_value(node.id));
    out << ",\"prefix\":";
    strings(out, core.get_prefix_hash_values(node.id));
    out << ",\"own\":";
    strings(out, core.get_hash_values(node.id));
    out << '}';
  });
  out << "]}";
  return out.str();
}

std::string run(const json::Value& op) {
  const std::string kind = op.at("op").string();
  std::ostringstream out;
  if (kind == "hash") {
    const auto key = tokens(op.at("tokens"));
    const auto prior = text(op.at("prior"));
    if (op.at("page").is_null()) out << json::quote_string(mem_cache::get_hash_str(key, view(prior)));
    else strings(out, mem_cache::get_hash_str(key, view(prior), op.at("page").integer()));
  } else if (kind == "seed") {
    const auto extra = text(op.at("extra"));
    const auto salt = text(op.at("salt"));
    maybe_string(out, mem_cache::storage_namespace_seed(view(extra), view(salt)));
  } else if (kind == "storage") {
    const auto extra = text(op.at("extra"));
    const auto salt = text(op.at("salt"));
    const auto prior = text(op.at("prior"));
    strings(out, mem_cache::get_storage_hash_str(tokens(op.at("tokens")), view(extra), view(salt),
                                                 view(prior), op.at("page").integer()));
  } else if (kind == "split") {
    mem_cache::NodeHashValue hash;
    if (!op.at("hash").is_null()) {
      hash.emplace();
      for (const auto& h : op.at("hash").array()) hash->push_back(h.string());
    }
    const auto [left, right] = mem_cache::split_node_hash_value(hash, op.at("len").integer(),
                                                                op.at("page").integer());
    out << '[';
    maybe_strings(out, left);
    out << ',';
    maybe_strings(out, right);
    out << ']';
  } else if (kind == "tree") {
    return tree(op);
  } else {
    throw std::runtime_error("unknown op " + kind);
  }
  return out.str();
}

// T-independent checks: SHA-256 vectors, the u32/u64 page encodings and chaining.
int smoke() {
  const auto require = [](bool ok, const char* what) {
    if (!ok) throw std::runtime_error(std::string("storage hash smoke: ") + what);
  };
  using mem_cache::get_hash_str;
  require(get_hash_str({}) == sha256_hex(""), "empty");
  const std::vector<I> small{1, 2};
  require(get_hash_str(small) == sha256_hex(std::string("\1\0\0\0\2\0\0\0", 8)), "u32 page");
  const std::vector<I> wide{1, I{1} << 32};
  require(get_hash_str(wide) ==
              sha256_hex(std::string("\xff\1\0\0\0\0\0\0\0\0\0\0\0\1\0\0\0", 17)),
          "u64 page");
  const std::vector<I> key{5, 6, 7, 8, 9};
  const auto pages = get_hash_str(key, std::nullopt, 2);
  require(pages.size() == 3 && pages[0] == get_hash_str(std::span(key).first(2)), "first page");
  require(pages[1] == get_hash_str(std::span(key).subspan(2, 2), pages[0]), "chained page");
  require(pages[2] == get_hash_str(std::span(key).subspan(4), pages[1]), "partial page");
  const auto seed = mem_cache::storage_namespace_seed("ns", std::nullopt);
  require(seed && mem_cache::get_storage_hash_str(key, "ns", std::nullopt, std::nullopt, 2) ==
                      get_hash_str(key, *seed, 2), "namespace seed");
  require(!mem_cache::storage_namespace_seed(std::nullopt, std::nullopt), "no namespace");
  const auto [left, right] = mem_cache::split_node_hash_value(pages, 2, 2);
  require(left && right && left->size() == 1 && right->size() == 2, "split");
  bool rejected = false;
  try { (void)get_hash_str(std::vector<I>{-1}); } catch (const std::out_of_range&) { rejected = true; }
  require(rejected, "negative token");
  std::cout << "HiCache storage key smoke passed\n";
  return 0;
}

int main(int argc, char** argv) {
  if (argc > 1 && std::string_view(argv[1]) == "--smoke") return smoke();
  std::string line;
  while (std::getline(std::cin, line)) {
    const auto op = json::parse(line);
    try {
      std::cout << run(op) << '\n';
    } catch (const std::out_of_range& error) {
      std::cout << "{\"error\":\"out_of_range\"}\n";
    } catch (const std::invalid_argument& error) {
      std::cout << "{\"error\":\"invalid_argument\"}\n";
    }
  }
  return 0;
}
