#include <unistd.h>

#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>

#include "qvac_grid/layers/linear/linear_partition.h"

namespace {
struct Fixture {
  std::filesystem::path directory;
  Fixture() {
    std::string pattern =
        (std::filesystem::temp_directory_path() / "qvac-grid-tp-XXXXXX")
            .string();
    char* result = mkdtemp(pattern.data());
    if (!result) throw std::runtime_error("mkdtemp failed");
    directory = result;
    std::ofstream(directory / "model.safetensors.index.json")
        << R"({"weight_map":{
      "projection.weight":"part.safetensors","packed.weight":"part.safetensors",
      "packed.weight_scale":"part.safetensors","embed.weight":"part.safetensors"}})";
    std::string header = R"({
      "projection.weight":{"dtype":"F32","shape":[12,8],"data_offsets":[0,384]},
      "packed.weight":{"dtype":"U8","shape":[16,16],"data_offsets":[384,640]},
      "packed.weight_scale":{"dtype":"F8_E4M3","shape":[16,2],"data_offsets":[640,672]},
      "embed.weight":{"dtype":"F32","shape":[5,4],"data_offsets":[672,752]}})";
    while (header.size() % 8) header.push_back(' ');
    const std::uint64_t length = header.size();
    std::ofstream file(directory / "part.safetensors", std::ios::binary);
    file.write(reinterpret_cast<const char*>(&length), sizeof(length));
    file << header;
    for (int i = 0; i < 96; ++i) {
      const float value = i;
      file.write(reinterpret_cast<const char*>(&value), 4);
    }
    for (int i = 0; i < 288; ++i) {
      const unsigned char value = i % 127;
      file.write(reinterpret_cast<const char*>(&value), 1);
    }
    for (int i = 0; i < 20; ++i) {
      const float value = i;
      file.write(reinterpret_cast<const char*>(&value), 4);
    }
  }
  ~Fixture() { std::filesystem::remove_all(directory); }
};
void equal(const at::Tensor& actual, const at::Tensor& expected,
           const char* operation) {
  if (!at::equal(actual.view(at::kByte), expected.contiguous().view(at::kByte)))
    throw std::runtime_error(std::string(operation) +
                             " checkpoint slicing mismatch");
}
}  // namespace

int main() {
  try {
    Fixture fixture;
    qvac_grid::TorchCheckpoint checkpoint(fixture.directory);
    const at::Device cpu(at::kCPU);
    using P = qvac_grid::LinearPartition;
    const auto full = checkpoint.load("projection.weight");
    // One fused Q/K/V checkpoint tensor: rank 1 receives the second half
    // of each logical projection, rather than the second half of the file.
    P packed_column{P::Kind::Column, 1, 2, {{4, 4, 4}}};
    equal(packed_column.load(checkpoint, "projection.weight", cpu),
          at::cat({full.narrow(0, 2, 2), full.narrow(0, 6, 2),
                   full.narrow(0, 10, 2)}),
          "packed QKV");
    P replicated_kv{P::Kind::Column, 3, 4, {}, {2}};
    equal(replicated_kv.load(checkpoint, "projection.weight", cpu),
          full.narrow(0, 6, 6), "KV replication");
    P row{P::Kind::Row, 1, 2};
    equal(row.load(checkpoint, "projection.weight", cpu), full.narrow(1, 4, 4),
          "row projection");
    // Packed NVFP4 bytes and block scales partition at the same logical K
    // boundary: eight packed bytes represent sixteen values / one scale.
    equal(row.load(checkpoint, "packed.weight", cpu),
          checkpoint.load("packed.weight").narrow(1, 8, 8), "NVFP4 bytes");
    equal(row.load(checkpoint, "packed.weight_scale", cpu),
          checkpoint.load("packed.weight_scale").narrow(1, 1, 1),
          "NVFP4 block scales");
    P vocabulary{P::Kind::Column, 1, 2, {}, {}, 8};
    auto expected = at::zeros({4, 4});
    expected.select(0, 0).copy_(checkpoint.load("embed.weight").select(0, 4));
    equal(vocabulary.load(checkpoint, "embed.weight", cpu), expected,
          "padded vocabulary");
    std::cout << "status=pass\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
