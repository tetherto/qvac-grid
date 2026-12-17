// Replays tools/upstream_reference/quant_method_selection_differential.py:
// each case's checkpoint directory resolves through get_quant_config with
// the recorded packed_modules_mapping, and every prefix must get the linear
// method SGLang chose. Where it raises, native must raise; where it picks a
// method native does not implement, native must refuse with that method's
// name.
//
//   quant_method_selection_replay <harness output directory>

#include "qvac_grid/utils/json.h"
#include "qvac_grid/layers/linear/linear.h"
#include "qvac_grid/layers/quantization/modelopt_quant.h"

#include <filesystem>
#include <fstream>
#include <iostream>
#include <set>
#include <sstream>

namespace {

using namespace qvac_grid;

const std::set<std::string, std::less<>> kPorted{
    "UnquantizedLinearMethod", "ModelOptFp8LinearMethod", "ModelOptFp4LinearMethod"};

// "" when native matches the recorded outcome, else the mismatch.
std::string compare(const json::Value& expected, const std::string& actual, bool raised) {
  if (expected.is_object()) {
    return raised ? "" : "returned " + actual + ", upstream raised " +
                             expected.at("error").string();
  }
  const auto name = expected.is_null() ? std::string("None") : expected.string();
  // A refusal that names the recorded method as "is not ported" (a method, or a
  // variant such as NVFP4_AWQ, that native rejects) is the contract for what
  // native does not support.
  if (raised && actual.find(name + " is not ported") != std::string::npos) return "";
  if (kPorted.contains(name))
    return !raised && actual == name ? "" : (raised ? "raised: " : "returned ") + actual +
                                                ", upstream " + name;
  return (raised ? "raised: " : "returned ") + actual + ", upstream " + name +
         " (unported methods must be refused by name)";
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) {
    std::cerr << "usage: quant_method_selection_replay <harness output directory>\n";
    return 2;
  }
  try {
    const std::filesystem::path directory = argv[1];
    std::ifstream file(directory / "cases.json");
    std::stringstream text;
    text << file.rdbuf();
    const auto recorded = json::parse(text.str());
    PackedModulesMapping mapping;
    for (const auto& [name, shards] : recorded.at("packed_modules_mapping").object())
      for (const auto& shard : shards.array()) mapping[name].push_back(shard.string());
    ReplicatedLinear probe(1, 1, LinearOptions{.bias = false, .params_dtype = at::kFloat});
    std::vector<std::string> failures;
    std::size_t checked = 0;
    for (const auto& c : recorded.at("cases").array()) {
      const auto& name = c.at("name").string();
      std::unique_ptr<QuantizationConfig> config;
      std::string config_error;
      try {
        WeightsMapper mapper;
        const auto it = c.object().find("mapper");
        if (it != c.object().end()) {
          const auto read = [&](const char* kind, WeightsMapper::Mapping& rules) {
            for (const auto& row : it->second.at(kind).array()) {
              const auto& replacement = row.array().at(1);
              rules.emplace_back(row.array().at(0).string(), replacement.is_null()
                  ? std::nullopt : std::optional<std::string>(replacement.string()));
            }
          };
          read("orig_to_new_substr", mapper.orig_to_new_substr);
          read("orig_to_new_prefix", mapper.orig_to_new_prefix);
          read("orig_to_new_suffix", mapper.orig_to_new_suffix);
        }
        config = get_quant_config(directory / name, mapping,
                                  it == c.object().end() ? nullptr : &mapper);
        if (const auto names = c.object().find("mapped_names"); names != c.object().end())
          for (const auto& row : names->second.array()) {
            const auto actual = mapper.map_name(row.array().at(0).string());
            const auto& expected = row.array().at(1);
            if ((expected.is_null() && actual) ||
                (!expected.is_null() && actual != expected.string()))
              failures.push_back(name + ": weight name mapping mismatch");
          }
        if (const auto excludes = c.object().find("exclude_modules"); excludes != c.object().end()) {
          const auto* modelopt = dynamic_cast<const ModelOptQuantConfig*>(config.get());
          std::vector<std::string> expected;
          for (const auto& item : excludes->second.array()) expected.push_back(item.string());
          if (!modelopt || modelopt->exclude_modules() != expected)
            failures.push_back(name + ": exclusion mapping mismatch");
        }
      } catch (const std::exception& error) {
        config_error = error.what();
      }
      const auto& expected_config = c.at("config");
      if (expected_config.is_object() || !config_error.empty()) {
        // The reference rejected the config, or native refused it.
        if (expected_config.is_object() != !config_error.empty())
          failures.push_back(name + ": config " +
                             (config_error.empty() ? "resolved, upstream raised"
                                                   : "raised: " + config_error));
        // A config the reference resolves but native refuses must be rejected
        // by method name.
        if (!expected_config.is_object() && !config_error.empty() &&
            config_error.find("is not ported") == std::string::npos)
          failures.push_back(name + ": config refused without naming an unported method");
        continue;
      }
      const auto native_name = config ? config->get_name() : std::string("None");
      const auto upstream_name =
          expected_config.is_null() ? std::string("None") : expected_config.string();
      if (native_name != upstream_name)
        failures.push_back(name + ": config " + native_name + ", upstream " + upstream_name);
      for (const auto& [prefix, expected] : c.at("methods").object()) {
        std::string actual;
        bool raised = false;
        try {
          actual = config ? std::string(config->get_quant_method(probe, prefix)->name())
                          : "UnquantizedLinearMethod";
        } catch (const std::exception& error) {
          actual = error.what();
          raised = true;
        }
        ++checked;
        if (const auto mismatch = compare(expected, actual, raised); !mismatch.empty())
          failures.push_back(name + " " + prefix + ": " + mismatch);
      }
    }
    for (const auto& failure : failures) std::cout << "FAIL " << failure << '\n';
    std::cout << recorded.at("cases").array().size() << " configs, " << checked
              << " layer selections, " << failures.size() << " failures\n";
    return failures.empty() ? 0 : 1;
  } catch (const std::exception& error) {
    std::cerr << "quant_method_selection_replay: " << error.what() << '\n';
    return 1;
  }
}
