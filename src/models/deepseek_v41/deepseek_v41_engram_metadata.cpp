#include "qvac_grid/models/deepseek_v41/deepseek_v41_engram_metadata.h"
#include "qvac_grid/models/deepseek_v41/deepseek_v41_config.h"
#include <fstream>
#include <sstream>
namespace qvac_grid {
namespace {
json::Value read_json(const std::filesystem::path& path) {
  std::ifstream f(path);if(!f)throw std::runtime_error("cannot open Engram metadata input: "+path.string());
  std::ostringstream s;s<<f.rdbuf();return json::parse(s.str());
}
void flatten(const json::Value& v,std::vector<std::int64_t>& out) {
  if(v.is_array())for(const auto& child:v.array())flatten(child,out);
  else out.push_back(v.integer());
}
}
std::unique_ptr<DeepseekV41EngramHistory> deepseek_v41_load_engram_history(
    const PackageKernels& kernels,const std::filesystem::path& checkpoint,std::int64_t slots) {
  const auto& package=*kernels.package();
  const auto& record=package.manifest().data_file("engram_metadata");
  const auto path=package.artifact_path_for_data(record);
  if(sha256_file(path)!=record.sha256)throw std::runtime_error("V4.1 Engram metadata SHA-256 mismatch");
  const auto m=read_json(path);
  if(m.at("format_version").integer()!=1 || m.at("upstream_commit").string()!=package.manifest().upstream_commit())
    throw std::invalid_argument("V4.1 Engram metadata format or source commit mismatch");
  for(const auto* name:{"config.json","tokenizer.json","tokenizer_config.json","special_tokens_map.json","added_tokens.json"}) {
    const auto& expected=m.at("input_sha256").at(name);
    const auto input=checkpoint/name;
    if (std::string_view(name) == "config.json" && std::filesystem::is_regular_file(input)) {
      const auto digest = sha256_file(input);
      if (digest == expected.string()) continue;
      bool config_matches = false;
      for (const auto& file : package.manifest().data_files()) {
        if (file.name != "engram_config_bindings") continue;
        const auto bindings_path = package.artifact_path_for_data(file);
        if (sha256_file(bindings_path) != file.sha256)
          throw std::invalid_argument("Engram config bindings SHA-256 mismatch");
        const auto bindings = read_json(bindings_path);
        if (bindings.at("metadata_sha256").string() != record.sha256)
          throw std::invalid_argument("Engram config bindings refer to different metadata");
        for (const auto& value : bindings.at("config_sha256").array())
          if (value.string() == digest) config_matches = true;
      }
      if (config_matches) continue;
    }
    if(expected.is_null()?std::filesystem::exists(input):!std::filesystem::is_regular_file(input) || sha256_file(input)!=expected.string())
      throw std::invalid_argument(std::string("V4.1 Engram metadata does not match ")+name+"; regenerate package data from this checkpoint");
  }
  const auto c=deepseek_v41_config_defaults(normalize_deepseek_v41_config(read_json(checkpoint/"config.json")));
  const auto layers=c.at("engram_layer_ids").array().size();
  const auto n=c.at("engram_max_ngram_size").integer(),h=c.at("engram_n_heads").integer();
  std::vector<std::int64_t> expected_layers,actual_layers;
  flatten(c.at("engram_layer_ids"),expected_layers);flatten(m.at("layer_ids"),actual_layers);
  if(expected_layers!=actual_layers || n!=m.at("max_ngram_size").integer() || h!=m.at("n_heads").integer() ||
     c.at("engram_compressed_vocab_size").integer()!=m.at("compressed_vocab_size").integer())
    throw std::invalid_argument("V4.1 Engram metadata geometry mismatch");
  auto tensor=[&](const char* name,std::vector<std::int64_t> shape) {
    std::vector<std::int64_t> data;flatten(m.at(name),data);
    auto t=at::tensor(data,at::TensorOptions().dtype(at::kLong));
    if(!shape.empty())t=t.reshape(shape);
    return t.to(at::Device(at::kCUDA,kernels.device_index()));
  };
  return std::make_unique<DeepseekV41EngramHistory>(kernels,tensor("token_map",{}),
      tensor("multipliers",{static_cast<std::int64_t>(layers),n}),
      tensor("primes",{static_cast<std::int64_t>(layers),n-1,h}),
      tensor("offsets",{static_cast<std::int64_t>(layers),(n-1)*h}),m.at("pad_id").integer(),slots);
}
}  // namespace qvac_grid
