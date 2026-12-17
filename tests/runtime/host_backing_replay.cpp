#include "qvac_grid/mem_cache/host_backing.h"
#include "qvac_grid/utils/json.h"
#include <algorithm>
#include <iostream>
#include <sstream>

using namespace qvac_grid;
using Backing = SharedPageEnvelopeHostBacking;
using I = std::int64_t;
using J = json::Value;
std::vector<Backing::Request> requests(const J& values) {
  std::vector<Backing::Request> result;
  for (auto& value : values.array())
    result.push_back({value.array()[0].string(), value.array()[1].integer()});
  return result;
}
Backing::Indices indices(const J& values) {
  Backing::Indices result;
  for (auto& value : values.array()) result.push_back(value.integer());
  return result;
}
void array(std::ostream& out, const Backing::Indices& values) {
  out << '[';
  bool first = true;
  for (auto value : values) { if (!first) out << ','; first = false; out << value; }
  out << ']';
}
int main() {
  try {
    std::string line;
    std::getline(std::cin, line);
    auto config = json::parse(line);
    auto storage = std::make_shared<std::vector<std::byte>>(config.at("capacity").integer());
    std::vector<HostPageEnvelope> pools;
    for (auto& p : config.at("pools").array())
      pools.push_back({p.at("name").string(), p.at("page_size").integer(), p.at("page_bytes").integer(),
        p.at("down").boolean() ? HostPageEnvelope::Grow::Down : HostPageEnvelope::Grow::Up});
    Backing backing(storage, *storage, pools);
    bool quiescent = true;
    backing.set_peer_write_gate([&] { return quiescent; });
    while (std::getline(std::cin, line)) {
      auto op = json::parse(line);
      const auto kind = op.at("op").string();
      std::ostringstream result;
      try {
        if (kind == "alloc") {
          auto value = backing.alloc_many(requests(op.at("requests")));
          if (!value) result << "null";
          else {
            result << '[';
            for (std::size_t i = 0; i < value->size(); ++i) {
              if (i) result << ',';
              array(result, (*value)[i]);
            }
            result << ']';
          }
        } else if (kind == "free") {
          result << backing.free(op.at("name").string(), indices(op.at("indices")));
        } else if (kind == "clear") {
          backing.clear(op.at("name").string()); result << "null";
        } else if (kind == "gate") {
          quiescent = op.at("value").boolean(); result << "null";
        } else if (kind == "fit") {
          result << (backing.can_fit_many_then(requests(op.at("requests")), requests(op.at("following")),
                     op.at("empty").boolean()) ? "true" : "false");
        } else if (kind == "write") {
          const auto name = op.at("name").string();
          auto pool = std::find_if(pools.begin(), pools.end(), [&](auto& p) { return p.name == name; });
          backing.acquire_layout();
          auto translated = backing.translate_indices(name, indices(op.at("indices")));
          auto buffer = backing.page_buffer(name);
          for (std::size_t i = 0; i < translated.size(); i += pool->page_size) {
            auto start = translated[i] / pool->page_size * pool->page_bytes;
            std::fill_n(buffer.begin() + start, pool->page_bytes, std::byte(op.at("value").integer()));
          }
          backing.release_layout(); result << "null";
        } else throw std::runtime_error("unknown replay operation");
      } catch (const std::exception&) { result.str(""); result << "\"error\""; }
      std::cout << "{\"result\":" << result.str() << ",\"free\":" << backing.free_bytes() << ",\"available\":[";
      for (std::size_t i = 0; i < pools.size(); ++i) {
        if (i) std::cout << ',';
        std::cout << backing.available_size(pools[i].name);
      }
      std::cout << "],\"mapping\":[";
      for (std::size_t i = 0; i < pools.size(); ++i) {
        if (i) std::cout << ',';
        Backing::Indices mapping;
        const auto& p = pools[i];
        for (I j = 0; j < static_cast<I>(storage->size()) / p.page_bytes * p.page_size; ++j) {
          try { mapping.push_back(backing.translate_index(p.name, j)); }
          catch (const std::out_of_range&) { mapping.push_back(-1); }
        }
        array(std::cout, mapping);
      }
      std::cout << "],\"raw\":[";
      for (std::size_t i = 0; i < storage->size(); ++i) {
        if (i) std::cout << ',';
        std::cout << std::to_integer<int>((*storage)[i]);
      }
      std::cout << "]}\n";
    }
  } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
