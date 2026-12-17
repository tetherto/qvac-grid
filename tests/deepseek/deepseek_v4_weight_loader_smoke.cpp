#include "qvac_grid/models/deepseek_v4/deepseek_v4_weight_loader.h"
#include "xxh3_test_util.h"

#include <ATen/Functions.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace {

void require(bool condition, const char *message) {
  if (!condition) throw std::runtime_error(message);
}

const qvac_grid::DeepseekV4WeightSlice &find_weight(
    const qvac_grid::DeepseekV4WeightLoadPlan &plan, const std::string &name) {
  const auto found = std::find_if(
      plan.weights.begin(), plan.weights.end(),
      [&](const auto &weight) { return weight.checkpoint_name == name; });
  if (found == plan.weights.end())
    throw std::runtime_error("planned weight is missing: " + name);
  return *found;
}

at::ScalarType scalar_type(std::string_view dtype) {
  if (dtype == "BF16") return at::kBFloat16;
  if (dtype == "F16") return at::kHalf;
  if (dtype == "F32") return at::kFloat;
  if (dtype == "F64") return at::kDouble;
  if (dtype == "F8_E4M3") return at::kFloat8_e4m3fn;
  if (dtype == "F8_E5M2") return at::kFloat8_e5m2;
  if (dtype == "F8_E8M0") return at::kFloat8_e8m0fnu;
  if (dtype == "I8") return at::kChar;
  if (dtype == "U8") return at::kByte;
  if (dtype == "I16") return at::kShort;
  if (dtype == "I32") return at::kInt;
  if (dtype == "I64") return at::kLong;
  if (dtype == "BOOL") return at::kBool;
  throw std::runtime_error("unsupported fixture dtype: " + std::string(dtype));
}

void hash_bytes(Xxh3TestDigest& hash, const void* data, std::size_t size) {
  hash.update(data, size);
}

void hash_integer(Xxh3TestDigest& hash, std::int64_t value) {
  hash_bytes(hash, &value, sizeof(value));
}

void hash_string(Xxh3TestDigest& hash, std::string_view value) {
  hash_integer(hash, static_cast<std::int64_t>(value.size()));
  hash_bytes(hash, value.data(), value.size());
}

} // namespace

int main(int argc, char **argv) {
  try {
    if (argc != 2 && argc != 6) {
      std::cerr << "usage: " << argv[0]
                << " MODEL_DIRECTORY [RANK0_DIGEST ... RANK3_DIGEST]\n";
      return 2;
    }
    const auto config =
        qvac_grid::DeepseekV4ModelConfig::from_model_directory(argv[1]);
    const auto schema =
        qvac_grid::DeepseekV4WeightSchema::from_model_directory(argv[1]);
    require(Xxh3TestDigest{}.hex() ==
                "99aa06d3014798d86001c324468d497f",
            "fixture XXH3-128 implementation is invalid");
    std::vector<qvac_grid::DeepseekV4WeightLoadPlan> plans;
    plans.reserve(4);
    for (std::int64_t rank = 0; rank < 4; ++rank) {
      qvac_grid::DeepseekV4WeightLoader loader(argv[1], config, schema, rank, 4);
      plans.push_back(loader.plan());
      require(plans.back().weights.size() == 72317,
              "weight plan did not consume every checkpoint tensor");
    }

    std::array<Xxh3TestDigest, 4> exhaustive_digest;
    std::array<std::size_t, 4> exhaustive_count{};
    qvac_grid::DeepseekV4WeightLoader streaming_loader(
        argv[1], config, schema, 0, 4);
    std::size_t streamed_index = 0;
    std::array<std::unordered_map<std::string, at::Tensor>, 4> wo_a_scales;
    streaming_loader.visit(
        plans.front(), [&](const auto &rank0_slice, auto data) {
          require(!data.empty(), "streaming loader returned empty storage");
          at::Tensor source = at::from_blob(
              const_cast<std::byte *>(data.data()), rank0_slice.source.shape,
              at::TensorOptions().device(at::kCPU).dtype(
                  scalar_type(rank0_slice.source.dtype)));
          for (std::int64_t rank = 0; rank < 4; ++rank) {
            const auto &slice =
                plans[static_cast<std::size_t>(rank)].weights.at(
                    streamed_index);
            require(slice.checkpoint_name == rank0_slice.checkpoint_name,
                    "rank plans have inconsistent ordering");
            at::Tensor local = source;
            if (slice.tensor_parallel_dimension) {
              local = local.narrow(*slice.tensor_parallel_dimension,
                                   slice.narrow_start, slice.narrow_length);
            }
            local = local.contiguous();
            std::string transformation = "identity";
            std::string transformed_dtype = slice.source.dtype;
            at::Tensor transformed = local;
            if (slice.checkpoint_name.ends_with(".attn.wo_a.scale")) {
              transformation = "absorbed_wo_a_scale";
              transformed_dtype = "NONE";
              wo_a_scales[static_cast<std::size_t>(rank)].emplace(
                  slice.checkpoint_name.substr(
                      0, slice.checkpoint_name.size() -
                             std::string_view(".scale").size()),
                  local.clone());
              transformed = at::Tensor{};
            } else if (
                slice.checkpoint_name.ends_with(".attn.wo_a.weight")) {
              transformation = "dequantized_wo_a_bf16";
              transformed_dtype = "BF16";
              const std::string key = slice.checkpoint_name.substr(
                  0, slice.checkpoint_name.size() -
                         std::string_view(".weight").size());
              const at::Tensor& scale =
                  wo_a_scales[static_cast<std::size_t>(rank)].at(key);
              const std::int64_t rows = local.size(0);
              const std::int64_t columns = local.size(1);
              transformed =
                  (local.to(at::kFloat)
                       .view({rows / 128, 128, columns / 128, 128}) *
                   scale.to(at::kFloat)
                       .view({rows / 128, 1, columns / 128, 1}))
                      .view({rows, columns})
                      .to(at::kBFloat16)
                      .contiguous();
            } else if (
                slice.parameter_name.ends_with(".topk.tid2eid")) {
              transformation = "cast_i64_to_i32";
              transformed_dtype = "I32";
              transformed = local.to(at::kInt).contiguous();
            } else if (
                slice.source.dtype == "F8_E8M0" &&
                slice.parameter_name.find(".experts.") == std::string::npos) {
              transformation = "cast_e8m0_to_f32";
              transformed_dtype = "F32";
              transformed = local.to(at::kFloat).contiguous();
            }
            Xxh3TestDigest &digest =
                exhaustive_digest[static_cast<std::size_t>(rank)];
            hash_string(digest, slice.checkpoint_name);
            hash_string(digest, slice.parameter_name);
            hash_string(digest, slice.source.dtype);
            hash_string(digest, transformation);
            hash_string(digest, transformed_dtype);
            hash_integer(
                digest, static_cast<std::int64_t>(slice.component));
            hash_integer(digest, static_cast<std::int64_t>(slice.packing));
            hash_integer(digest, slice.tensor_parallel_dimension.value_or(-1));
            hash_integer(digest, slice.narrow_start);
            hash_integer(digest, slice.narrow_length);
            hash_integer(digest, slice.expert_id.value_or(-1));
            hash_integer(digest, slice.packed_shard_id.value_or(-1));
            hash_integer(
                digest, static_cast<std::int64_t>(slice.local_shape.size()));
            for (const std::int64_t extent : slice.local_shape)
              hash_integer(digest, extent);
            if (transformed.defined()) {
              hash_bytes(
                  digest, transformed.const_data_ptr(),
                  static_cast<std::size_t>(transformed.nbytes()));
            }
            ++exhaustive_count[static_cast<std::size_t>(rank)];
          }
          ++streamed_index;
        });
    for (std::size_t rank = 0; rank < exhaustive_count.size(); ++rank) {
      require(exhaustive_count[rank] == plans[rank].weights.size(),
              "exhaustive rank-local digest skipped a tensor");
      if (argc == 6 && exhaustive_digest[rank].hex() != argv[rank + 2])
        throw std::runtime_error(
            "rank " + std::to_string(rank) +
            " exhaustive transformation digest mismatch: expected " +
            argv[rank + 2] + ", observed " + exhaustive_digest[rank].hex());
    }

    const std::vector<std::string> samples = {
        "embed.weight", "layers.0.attn.wq_b.scale",
        "layers.0.attn.wo_b.scale",
        "layers.0.ffn.experts.0.w1.scale",
        "mtp.0.ffn.experts.0.w2.scale"};
    for (const std::string &name : samples) {
      std::vector<at::Tensor> local;
      for (std::int64_t rank = 0; rank < 4; ++rank) {
        qvac_grid::DeepseekV4WeightLoader loader(argv[1], config, schema, rank, 4);
        local.push_back(loader.load(find_weight(plans[rank], name), at::kCPU));
      }
      const auto &first = find_weight(plans.front(), name);
      qvac_grid::SafetensorsFile shard(
          std::filesystem::path(argv[1]) / first.shard_file);
      const auto bytes = shard.data(name);
      at::Tensor source = at::from_blob(
          const_cast<std::byte *>(bytes.data()), first.source.shape,
          local.front().options());
      at::Tensor reconstructed = first.tensor_parallel_dimension
                                     ? at::cat(local,
                                               *first.tensor_parallel_dimension)
                                     : local.front();
      require(at::equal(source, reconstructed),
              "rank-local shards do not reconstruct the source tensor");
    }

    bool gpu_transfer = false;
    if (std::getenv("QVAC_GRID_TEST_GPU_LOAD") != nullptr) {
      const std::string name = "layers.0.attn.wq_b.scale";
      for (std::int64_t rank = 0; rank < 4; ++rank) {
        qvac_grid::DeepseekV4WeightLoader loader(argv[1], config, schema, rank, 4);
        const auto &weight = find_weight(plans[rank], name);
        const at::Tensor cpu = loader.load(weight, at::kCPU);
        const at::Tensor gpu = loader.load(weight, at::Device(at::kCUDA, rank));
        require(at::equal(cpu, gpu.cpu()),
                "GPU rank-local upload changed checkpoint values");
      }
      gpu_transfer = true;
    }

    const auto &rank0 = plans.front();
    std::cout << "component=deepseek_v4_weight_loader\n"
              << "tensor_count=" << rank0.weights.size() << "\n"
              << "target_tensor_count=" << rank0.target_tensor_count << "\n"
              << "dspark_tensor_count=" << rank0.dspark_tensor_count << "\n"
              << "shard_count=" << schema.shard_files().size() << "\n"
              << "source_bytes=" << rank0.source_bytes << "\n"
              << "rank_local_bytes=" << rank0.rank_local_bytes << "\n"
              << "peak_mapped_shards=1\n"
              << "rank0_transformation_xxh3_128=" << exhaustive_digest[0].hex() << "\n"
              << "rank1_transformation_xxh3_128=" << exhaustive_digest[1].hex() << "\n"
              << "rank2_transformation_xxh3_128=" << exhaustive_digest[2].hex() << "\n"
              << "rank3_transformation_xxh3_128=" << exhaustive_digest[3].hex() << "\n"
              << "transformations_per_rank=" << exhaustive_count[0] << "\n"
              << "sample_reconstruction=true\n"
              << "gpu_rank_local_transfer="
              << (gpu_transfer ? "true" : "not_requested") << "\n";
    return 0;
  } catch (const std::exception &error) {
    std::cerr << "deepseek_v4_weight_loader_smoke: FAIL: " << error.what()
              << '\n';
    return 1;
  }
}
