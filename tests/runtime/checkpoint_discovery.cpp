#include "qvac_grid/model_loader/checkpoint.h"
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <unistd.h>

using namespace qvac_grid;
namespace {
void check(bool ok, const char* message) { if (!ok) throw std::runtime_error(message); }
void write(const std::filesystem::path& path, const std::string& data) {
  std::ofstream out(path, std::ios::binary); out << data;
  check(bool(out), "fixture write failed");
}
void tensor_file(const std::filesystem::path& path, const std::string& name, float value) {
  auto header = "{\"" + name + "\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]},\"__metadata__\":{\"format\":\"pt\"}}";
  while (header.size() % 8) header += ' ';
  std::ofstream out(path, std::ios::binary);
  const std::uint64_t size = header.size();
  out.write(reinterpret_cast<const char*>(&size), sizeof(size)); out << header;
  out.write(reinterpret_cast<const char*>(&value), sizeof(value));
  check(bool(out), "safetensors fixture write failed");
}
void value(Checkpoint& c, const char* name, float expected) {
  auto tensor = c.tensor(name); float actual;
  check(tensor.info.dtype == "F32" && tensor.info.shape == std::vector<std::int64_t>{1} && tensor.data.size() == 4, "tensor metadata");
  std::memcpy(&actual, tensor.data.data(), sizeof(actual)); check(actual == expected, "tensor value");
}
}
int main() {
  const char* scratch = std::getenv("TMPDIR");
  if (!scratch || !*scratch) { std::cout << "QVAC_GRID_TEST_SKIPPED: workspace TMPDIR required\n"; return 77; }
  const auto directory = std::filesystem::path(scratch) / ("qvac-grid-checkpoint-" + std::to_string(getpid()));
  if (!std::filesystem::create_directory(directory)) return 1;
  struct Cleanup { std::filesystem::path p; ~Cleanup() { std::filesystem::remove_all(p); } } cleanup{directory};
  try {
    bool missing = false;
    try { Checkpoint c(directory); } catch (const std::runtime_error&) { missing = true; }
    check(missing, "missing weights must reject");
    tensor_file(directory / "model.safetensors", "alpha", 1.25f);
    {
      Checkpoint c(directory);
      check(c.tensor_names() == std::vector<std::string>{"alpha"}, "single file discovery");
      check(c.mapped_shard_count() == 1 && c.contains("alpha") && !c.contains("beta"), "single file map ownership");
      value(c, "alpha", 1.25f);
    }
    tensor_file(directory / "other.safetensors", "beta", -2.0f);
    write(directory / ".ignored.safetensors", "invalid hidden file");
    write(directory / "optimizer.bin", "unrelated format");
    {
      Checkpoint c(directory);
      check(c.tensor_names() == std::vector<std::string>({"alpha", "beta"}), "unindexed shard discovery");
      value(c, "alpha", 1.25f); value(c, "beta", -2.0f);
      check(c.mapped_shard_count() == 2, "unindexed shard ownership");
    }
    write(directory / "model.safetensors.index.json", "{\"weight_map\":{\"beta\":\"other.safetensors\"}}");
    write(directory / "unused.safetensors", "index must exclude this invalid file");
    {
      Checkpoint c(directory);
      check(c.mapped_shard_count() == 0 && !c.contains("alpha") && c.contains("beta"), "indexed path must remain lazy and authoritative");
      value(c, "beta", -2.0f); check(c.mapped_shard_count() == 1, "indexed lazy mapping");
    }
    write(directory / "model.safetensors.index.json", "malformed index");
    bool invalid = false;
    try { Checkpoint c(directory); } catch (const std::exception&) { invalid = true; }
    check(invalid, "malformed index must not use no-index discovery");
    std::filesystem::remove(directory / "model.safetensors.index.json");
    invalid = false;
    try { Checkpoint c(directory); } catch (const std::exception&) { invalid = true; }
    check(invalid, "malformed discovered safetensors must reject");
    std::cout << "single/unindexed/indexed checkpoint discovery PASS\n";
  } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
  return 0;
}
