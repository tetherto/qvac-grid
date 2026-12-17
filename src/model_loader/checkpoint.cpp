#include "qvac_grid/model_loader/checkpoint.h"

#include "qvac_grid/utils/json.h"

#include <fstream>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>

namespace qvac_grid {
namespace {

std::string read_file(const std::filesystem::path& path) {
  std::ifstream input(path, std::ios::binary | std::ios::ate);
  if (!input) {
    throw std::runtime_error("Could not open " + path.string());
  }
  const std::streamsize size = input.tellg();
  if (size < 0) {
    throw std::runtime_error("Could not determine the size of " + path.string());
  }
  std::string result(static_cast<std::size_t>(size), '\0');
  input.seekg(0);
  if (size != 0 && !input.read(result.data(), size)) {
    throw std::runtime_error("Could not read " + path.string());
  }
  return result;
}

}  // namespace

struct Checkpoint::Impl {
  explicit Impl(std::filesystem::path directory)
      : model_directory(std::move(directory)) {
    const auto index_path = model_directory / "model.safetensors.index.json";
    if (std::filesystem::exists(index_path)) {
      index = json::parse(read_file(index_path));
      return;
    }
    // Without an index, every *.safetensors file in the directory is used.
    // Header enumeration touches no weight pages; the same mmap-backed files
    // stay owned here while TorchCheckpoint borrows their tensor views.
    json::Value::Object weight_map;
    for (const auto& entry : std::filesystem::directory_iterator(model_directory)) {
      const auto filename = entry.path().filename().string();
      if (filename.starts_with('.') || entry.path().extension() != ".safetensors" || !entry.is_regular_file()) continue;
      auto file = std::make_unique<SafetensorsFile>(entry.path());
      for (const auto& [name, info] : file->tensors()) weight_map.insert_or_assign(name, json::Value(filename));
      shards.emplace(filename, std::move(file));
    }
    if (shards.empty()) throw std::runtime_error("Cannot find any safetensors model weights in " + model_directory.string());
    index = json::Value(json::Value::Object{{"weight_map", json::Value(std::move(weight_map))}});
  }

  std::filesystem::path model_directory;
  json::Value index;
  std::map<std::string, std::unique_ptr<SafetensorsFile>, std::less<>> shards;
};

Checkpoint::Checkpoint(const std::filesystem::path& model_directory)
    : impl_(std::make_unique<Impl>(model_directory)) {}

Checkpoint::~Checkpoint() = default;
Checkpoint::Checkpoint(Checkpoint&&) noexcept = default;
Checkpoint& Checkpoint::operator=(Checkpoint&&) noexcept = default;

std::vector<std::string> Checkpoint::tensor_names() const {
  std::vector<std::string> names;
  for (const auto& [name, shard] : impl_->index.at("weight_map").object()) names.push_back(name);
  return names;
}

bool Checkpoint::contains(std::string_view name) const {
  const auto& map = impl_->index.at("weight_map").object();
  return map.find(name) != map.end();
}

CheckpointTensor Checkpoint::tensor(std::string_view name) {
  const std::string& shard_name =
      impl_->index.at("weight_map").at(name).string();
  auto iterator = impl_->shards.find(shard_name);
  if (iterator == impl_->shards.end()) {
    iterator =
        impl_->shards
            .emplace(shard_name,
                     std::make_unique<SafetensorsFile>(impl_->model_directory /
                                                       shard_name))
            .first;
  }
  return {iterator->second->tensor(name), iterator->second->data(name)};
}

std::size_t Checkpoint::mapped_shard_count() const {
  return impl_->shards.size();
}

}  // namespace qvac_grid
