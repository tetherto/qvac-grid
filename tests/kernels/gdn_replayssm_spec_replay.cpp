// --enable-linear-replayssm-spec against SGLang's own kernels
// (gdn_replayssm_spec_fixture.py): every verify round's outputs and, after
// each commit, the checkpoint, ring records, request cursors and convolution
// state must be bitwise equal. The verify is also replayed from a CUDA graph.
#include "qvac_grid/layers/attention/gdn_replayssm_spec.h"
#include "qvac_grid/utils/json.h"
#include "qvac_grid/mem_cache/mamba_state_pool.h"
#include "qvac_grid/models/qwen4_exp/qwen_package_kernels.h"
#include "qvac_grid/model_loader/safetensors.h"

#include <ATen/cuda/CUDAGraph.h>
#include <c10/cuda/CUDAGuard.h>

#include <cstring>
#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <string>

using namespace qvac_grid;
namespace {
at::Tensor load(const SafetensorsFile& file, const std::string& name, const at::Device& device) {
  const auto& info = file.tensor(name);
  at::ScalarType type;
  if (info.dtype == "BF16") type = at::kBFloat16;
  else if (info.dtype == "F32") type = at::kFloat;
  else if (info.dtype == "I32") type = at::kInt;
  else if (info.dtype == "I64") type = at::kLong;
  else if (info.dtype == "I8") type = at::kChar;
  else throw std::runtime_error("unexpected fixture dtype " + info.dtype);
  at::Tensor host = at::empty(info.shape, at::TensorOptions().dtype(type));
  const auto bytes = file.data(name);
  if (bytes.size() != static_cast<std::size_t>(host.nbytes()))
    throw std::runtime_error("fixture size mismatch for " + name);
  std::memcpy(host.data_ptr(), bytes.data(), bytes.size());
  return host.to(device);
}
void exact(const at::Tensor& actual, const at::Tensor& expected, const std::string& what) {
  if (actual.sizes() != expected.sizes() || !at::equal(actual, expected)) {
    std::string detail;
    if (actual.sizes() == expected.sizes()) {
      const auto diff = (actual.to(at::kFloat) - expected.to(at::kFloat)).abs();
      detail = " max=" + std::to_string(diff.max().item<double>()) +
               " count=" + std::to_string((actual != expected).sum().item<std::int64_t>());
    }
    throw std::runtime_error(what + " differs from T" + detail);
  }
}
}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc != 4)
      throw std::invalid_argument("usage: gdn_replayssm_spec_replay MANIFEST DEVICE FIXTURE_DIR");
    const at::Device device(at::kCUDA, std::stoi(argv[2]));
    c10::cuda::CUDAGuard guard(device);
    const auto& kernels = qwen_package_kernels(device.index(), argv[1]);
    const std::string root = argv[3];
    std::ifstream input(root + "/cases.json");
    if (!input) throw std::runtime_error("missing " + root + "/cases.json");
    const auto cases = json::parse(std::string(std::istreambuf_iterator<char>(input), {}));
    std::size_t index = 0, checks = 0;
    for (const auto& value : cases.array()) {
      const auto& c = value.object();
      const auto get = [&](const char* key) { return c.at(key).integer(); };
      const std::int64_t layers = get("layers"), H = get("heads"), HV = get("value_heads");
      const std::int64_t K = get("key"), V = get("value"), C = get("conv_channels");
      const std::int64_t W = get("conv_window"), L = get("cache_len"), slots = get("slots");
      const std::int64_t rows = get("rows"), D = get("draft"), real = get("real");
      const std::int64_t rounds = get("rounds");
      const bool fold = c.at("fold").boolean();
      const std::string label = "case" + std::to_string(index);
      const SafetensorsFile fixture(root + "/" + label + ".safetensors");
      const auto t = [&](const std::string& name) { return load(fixture, name, device); };
      const auto has = [&](const std::string& name) { return fixture.tensors().contains(name); };

      MambaStatePool pool(slots - 1, device);
      pool.reserve_gdn_layers(layers, C, W, HV, V, K, at::kBFloat16, at::kFloat);
      for (std::int64_t layer = 0; layer < layers; ++layer)
        (void)pool.register_gdn_layer(C, W, HV, V, K, at::kBFloat16, at::kFloat);
      pool.reserve_speculative(rows, D, 1, /*intermediate_temporal=*/false);
      pool.reserve_replayssm_spec(rows, L, H, D);
      pool.packed_gdn_temporal().copy_(t("temporal"));
      pool.packed_gdn_convolution().copy_(t("conv"));
      const auto a_log = t("a_log"), dt_bias = t("dt_bias");
      const auto windows = pool.packed_gdn_intermediate_convolution_windows();
      auto phys = windows.as_strided({layers, rows, C, D + W - 1},
          {windows.stride(0), windows.stride(1), windows.stride(3), windows.stride(4)},
          windows.storage_offset());
      for (std::int64_t round = 0; round < rounds; ++round) {
        const std::string p = "r" + std::to_string(round) + ".";
        if (has(p + "reset_row"))
          pool.reset_replayssm_spec_row(t(p + "reset_row").cpu().item<int>());
        const auto state = t(p + "state"), ring_rows = t(p + "ring"), qsl = t(p + "query_start");
        for (std::int64_t layer = 0; layer < layers; ++layer) {
          const std::string lp = p + "l" + std::to_string(layer) + ".";
          const auto mixed = t(lp + "mixed"), a = t(lp + "a"), b = t(lp + "b");
          const auto tokens = mixed.size(0);
          const auto q = mixed.narrow(1, 0, H * K).view({tokens, H, K});
          const auto k = mixed.narrow(1, H * K, H * K).view({tokens, H, K});
          const auto v = mixed.narrow(1, 2 * H * K, HV * V).view({tokens, HV, V});
          const auto ring = pool.replayssm_spec_ring(static_cast<std::size_t>(layer));
          const auto& temporal = pool.gdn_temporal_state(static_cast<std::size_t>(layer));
          const auto run = [&] {
            return gdn_replayssm_spec_verify(kernels, q, k, v, a, b, a_log[layer],
                dt_bias[layer], temporal, ring, qsl, state, ring_rows, D);
          };
          const auto out = run();
          exact(out.narrow(0, 0, real * D), t(lp + "out"), label + " " + lp + "out");
          ++checks;
          if (round == 0 && layer == 0) {
            // CUDA graph: the captured verify reads device indices and
            // cursors; replay rewrites the same ring records.
            c10::cuda::getCurrentCUDAStream(device.index()).synchronize();
            const auto stream = c10::cuda::getStreamFromPool(false, device.index());
            c10::cuda::CUDAStreamGuard stream_guard(stream);
            at::cuda::CUDAGraph graph;
            graph.capture_begin();
            const auto captured = run();
            graph.capture_end();
            graph.replay();
            stream.synchronize();
            exact(captured.narrow(0, 0, real * D), t(lp + "out"), label + " graph verify");
            ++checks;
          }
        }
        phys.copy_(t(p + "windows"));
        at::Tensor track_slots, track_steps;
        if (has(p + "track_slots")) {
          track_slots = t(p + "track_slots");
          track_steps = t(p + "track_steps");
        }
        commit_gdn_replayssm_after_verify(kernels, pool, state.narrow(0, 0, real),
            ring_rows.narrow(0, 0, real), t(p + "accept"), t(p + "last"), fold, D,
            track_slots, track_steps);
        const auto ring = pool.replayssm_spec_ring();
        exact(pool.packed_gdn_temporal(), t(p + "after.temporal"), label + " " + p + "checkpoint");
        exact(pool.packed_gdn_convolution(), t(p + "after.conv"), label + " " + p + "conv");
        exact(ring.d, t(p + "after.d"), label + " " + p + "ring d");
        exact(ring.k, t(p + "after.k"), label + " " + p + "ring k");
        exact(ring.g, t(p + "after.g"), label + " " + p + "ring g");
        exact(ring.d_low, t(p + "after.d_low"), label + " " + p + "ring d low");
        exact(ring.k_low, t(p + "after.k_low"), label + " " + p + "ring k low");
        exact(ring.write_pos, t(p + "after.write_pos"), label + " " + p + "write_pos");
        exact(ring.cache_base, t(p + "after.cache_base"), label + " " + p + "cache_base");
        exact(ring.is_flush, t(p + "after.is_flush"), label + " " + p + "is_flush");
        checks += 10;
      }
      ++index;
    }
    std::cout << "gdn_replayssm_spec_replay=pass cases=" << index << " checks=" << checks << '\n';
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
