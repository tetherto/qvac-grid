#include "qvac_grid/speculative/dflash_embedding.h"
#include "qvac_grid/layers/vocab_parallel_embedding.h"
#include "qvac_grid/entrypoints/http_json.h"
#include <ATen/Parallel.h>
#include <c10/cuda/CUDAGuard.h>
#include <iostream>

using namespace qvac_grid;
using V = json::Value;
int main(int argc, char**) {
  at::set_num_threads(1);
  const auto device = at::Device(argc > 1 ? at::kCUDA : at::kCPU);
  std::optional<c10::cuda::CUDAGuard> guard;
  if (device.is_cuda()) guard.emplace(0);
  for (std::string line; std::getline(std::cin, line);) {
    const auto c = json::parse(line);
    VocabParallelOptions options;
    options.device = device;
    const auto dt = c.at("dtype").string();
    options.params_dtype = dt == "float32" ? at::kFloat : dt == "float16" ? at::kHalf : at::kBFloat16;
    options.tp_group.world_size = c.at("tp").integer();
    options.tp_group.rank_in_group = c.at("rank").integer();
    options.org_num_embeddings = c.at("org_vocab").integer();
    options.padding_size = 8;
    VocabParallelEmbedding target(c.at("vocab").integer(), c.at("hidden").integer(), options);
    auto& weight = target.param("weight").data;
    weight.fill_(-3.25);
    V::Object result;
    try {
      merge_dflash_trained_mask_embedding(c.at("path").is_null() ? std::nullopt :
          std::optional(std::filesystem::path(c.at("path").string())),
          c.at("mask_id").integer(), target);
      result["ok"] = V(true);
    } catch (const std::exception& error) {
      result["ok"] = V(false);
      result["error"] = V(std::string(error.what()).substr(0, std::string(error.what()).find('\n')));
    }
    auto host = weight.to(at::kCPU).contiguous();
    const auto* data = static_cast<const unsigned char*>(host.const_data_ptr());
    std::string bytes;
    constexpr auto digits = "0123456789abcdef";
    for (std::size_t i = 0; i < host.nbytes(); ++i) {
      bytes += digits[data[i] >> 4]; bytes += digits[data[i] & 15];
    }
    result["bytes"] = V(bytes);
    const auto& shard = target.shard_indices();
    result["start"] = V(shard.org_vocab_start_index);
    result["end"] = V(shard.org_vocab_end_index);
    result["rows"] = V(weight.size(0));
    std::cout << http_json::serialize_json(V(std::move(result))) << '\n';
  }
}
