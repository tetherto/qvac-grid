#include "qvac_grid/models/dflash/dflash_components.h"
#include "qvac_grid/kernels/dflash_ops.h"
#include "qvac_grid/sampling/topk.h"
#include "qvac_grid/kernels/table_qk_norm_rope.h"
#include "qvac_grid/layers/rotary_embedding.h"
#include "qvac_grid/kernels/package_kernels.h"
#include "qvac_grid/model_loader/safetensors.h"
#include <ATen/cuda/CUDAGraph.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAFunctions.h>
#include <cstring>
#include <iostream>

using namespace qvac_grid;
namespace {
void equal(const at::Tensor& actual, const at::Tensor& expected, const std::string& label) {
  if (!at::allclose(actual, expected, 0, 0, true))
    throw std::runtime_error(label + " differs from T; max=" +
        std::to_string((actual.to(at::kFloat) - expected.to(at::kFloat)).abs().max().item<double>()));
}
}

int main(int argc, char** argv) {
  if (argc != 3) return 2;
  if (c10::cuda::device_count() == 0) return 77;
  try {
    c10::cuda::CUDAGuard guard(0);
    const at::Device device(at::kCUDA, 0);
    const std::filesystem::path manifest(argv[1]);
    auto package = std::make_shared<AotKernelPackage>(KernelManifest::from_file(manifest), manifest.parent_path());
    PackageKernels kernels(package, 0);
    for (const auto& entry : std::filesystem::directory_iterator(argv[2])) {
      if (entry.path().extension() != ".safetensors") continue;
      const SafetensorsFile file(entry.path());
      std::cout << entry.path().filename().string() << " starting" << std::endl;
      const auto get = [&](const std::string& name) {
        const auto& info = file.tensor(name);
        const auto dtype = info.dtype == "BF16" ? at::kBFloat16 : info.dtype == "F16" ? at::kHalf : info.dtype == "F32" ? at::kFloat :
            info.dtype == "I64" ? at::kLong : info.dtype == "BOOL" ? at::kBool : at::kInt;
        auto host = at::empty(info.shape, at::TensorOptions().dtype(dtype));
        auto bytes = file.data(name);
        if (bytes.size() != host.nbytes()) throw std::runtime_error("fixture byte count mismatch");
        std::memcpy(host.data_ptr(), bytes.data(), bytes.size());
        return host.to(device);
      };
      auto metadata = get("metadata").cpu();
      auto* meta = metadata.data_ptr<std::int64_t>();
      if (meta[0] == 0) {
        auto hidden = get("v0.hidden");
        auto delta_value = get("v0.delta"), base = get("v0.base");
        // Preserve the strided side-1 slice used by prepare/finish.
        auto delta_storage = at::zeros({hidden.size(0), 2, meta[2], delta_value.size(2)}, delta_value.options());
        auto delta = delta_storage.select(1, 1);
        delta.copy_(delta_value);
        auto run = [&] { return dflash_grouped_conv(kernels, hidden, delta, base, meta[1], meta[3], meta[2]); };
        auto output = run();
        equal(output, get("v0.output"), "convolution eager");
        C10_CUDA_CHECK(cudaDeviceSynchronize());
        auto stream = c10::cuda::getStreamFromPool();
        c10::cuda::CUDAStreamGuard sg(stream);
        at::cuda::CUDAGraph graph;
        graph.capture_begin(); output = run(); graph.capture_end();
        for (int v = 0; v < 2; ++v) {
          const auto p = "v" + std::to_string(v) + ".";
          hidden.copy_(get(p + "hidden")); delta.copy_(get(p + "delta")); base.copy_(get(p + "base"));
          graph.replay(); equal(output, get(p + "output"), "convolution replay");
        }
      } else if (meta[0] == 1) {
        auto ids = get("v0.ids"), scores = get("v0.scores"), uniforms = get("v0.uniforms");
        auto temperatures = get("v0.temperatures"), greedy = get("v0.greedy");
        auto run = [&] { return selector_walk_triton(kernels, ids, scores, uniforms, temperatures, greedy); };
        auto output = run();
        equal(output.first, get("v0.tokens"), "walk eager tokens");
        equal(output.second, get("v0.q"), "walk eager q");
        C10_CUDA_CHECK(cudaDeviceSynchronize());
        auto stream = c10::cuda::getStreamFromPool();
        c10::cuda::CUDAStreamGuard sg(stream);
        at::cuda::CUDAGraph graph;
        graph.capture_begin(); output = run(); graph.capture_end();
        for (int v = 0; v < 2; ++v) {
          const auto p = "v" + std::to_string(v) + ".";
          ids.copy_(get(p + "ids")); scores.copy_(get(p + "scores")); uniforms.copy_(get(p + "uniforms"));
          temperatures.copy_(get(p + "temperatures")); greedy.copy_(get(p + "greedy"));
          graph.replay(); equal(output.first, get(p + "tokens"), "walk replay tokens");
          equal(output.second, get(p + "q"), "walk replay q");
        }
      } else if (meta[0] == 2) {
        auto hidden = get("v0.hidden"), ids = get("v0.ids"), unary = get("v0.unary"), anchors = get("v0.anchors");
        ModelWeights weights;
        CandidateSelector selector(weights, "selector", hidden.size(2), meta[1], meta[2], ids.size(2), hidden.options(), &kernels);
        auto load = [&](int v) {
          const auto p = "v" + std::to_string(v) + ".";
          for (const auto& [name, param] : weights.parameters)
            param->weight_loader(*param, get(p + name), {});
          hidden.copy_(get(p + "hidden")); ids.copy_(get(p + "ids"));
          unary.copy_(get(p + "unary")); anchors.copy_(get(p + "anchors"));
        };
        load(0);
        auto output = selector.build_lattice(ids, unary, hidden, anchors);
        equal(output, get("v0.scores"), "lattice eager");
        C10_CUDA_CHECK(cudaDeviceSynchronize());
        auto stream = c10::cuda::getStreamFromPool();
        c10::cuda::CUDAStreamGuard sg(stream);
        // Warm the matmul/linear handles on the capture stream.
        output = selector.build_lattice(ids, unary, hidden, anchors);
        at::cuda::CUDAGraph graph;
        graph.capture_begin(); output = selector.build_lattice(ids, unary, hidden, anchors); graph.capture_end();
        for (int v = 0; v < 2; ++v) {
          load(v); graph.replay(); equal(output, get("v" + std::to_string(v) + ".scores"), "lattice replay/reload");
        }
      } else if (meta[0] == 3) {
        auto hidden = get("v0.hidden");
        ModelWeights weights;
        DFlashGroupedConv conv(weights, "conv", hidden.size(1), meta[1], meta[2], meta[3], hidden.options(), &kernels);
        auto load = [&](int v) {
          const auto p = "v" + std::to_string(v) + ".";
          for (const auto& [name, param] : weights.parameters)
            param->weight_loader(*param, get(p + name), {});
          hidden.copy_(get(p + "hidden"));
        };
        load(0);
        auto prepared = conv.prepare(hidden);
        auto output = conv.finish(prepared.first, prepared.second);
        equal(prepared.first, get("v0.prepared"), "model conv prepare");
        equal(output, get("v0.output"), "model conv finish");
        C10_CUDA_CHECK(cudaDeviceSynchronize());
        auto stream = c10::cuda::getStreamFromPool();
        c10::cuda::CUDAStreamGuard sg(stream);
        prepared = conv.prepare(hidden); output = conv.finish(prepared.first, prepared.second);
        at::cuda::CUDAGraph graph;
        graph.capture_begin(); prepared = conv.prepare(hidden);
        output = conv.finish(prepared.first, prepared.second); graph.capture_end();
        for (int v = 0; v < 2; ++v) {
          load(v); graph.replay();
          equal(prepared.first, get("v" + std::to_string(v) + ".prepared"), "model conv prepare replay");
          equal(output, get("v" + std::to_string(v) + ".output"), "model conv finish replay");
        }
      } else if (meta[0] == 4) {
        auto scores = get("v0.scores");
        RadixTopK topk(kernels);
        auto output = topk(scores, meta[1]);
        equal(output.first, get("v0.values"), "radix eager values");
        equal(output.second, get("v0.ids"), "radix eager ids");
        C10_CUDA_CHECK(cudaDeviceSynchronize());
        auto stream = c10::cuda::getStreamFromPool();
        c10::cuda::CUDAStreamGuard sg(stream);
        output = topk(scores, meta[1]);
        at::cuda::CUDAGraph graph;
        graph.capture_begin(); output = topk(scores, meta[1]); graph.capture_end();
        for (int v = 0; v < 2; ++v) {
          scores.copy_(get("v" + std::to_string(v) + ".scores"));
          graph.replay();
          equal(output.first, get("v" + std::to_string(v) + ".values"), "radix replay values");
          equal(output.second, get("v" + std::to_string(v) + ".ids"), "radix replay ids");
        }
      } else if (meta[0] == 5) {
        for (std::int64_t rank = 0; rank < meta[3]; ++rank) {
          const auto suffix = ".r" + std::to_string(rank) + ".";
          auto hidden = get("v0" + suffix + "hidden");
          auto head_weight = get("v0" + suffix + "weight");
          ParallelLMHead head(meta[2], hidden.size(1), VocabParallelOptions{
              .params_dtype = head_weight.scalar_type(), .device = device,
              .tp_group = {rank, meta[3]}, .kernels = &kernels}, true);
          // The candidate path ignores LM-head bias in BOTH projection paths.
          head.param("bias").data.fill_(1000);
          auto gathered_values = get("v0" + suffix + "gathered_values");
          auto gathered_ids = get("v0" + suffix + "gathered_ids");
          auto gather = [&](const at::Tensor& local) {
            auto buffer = local.scalar_type() == at::kLong ? gathered_ids : gathered_values;
            buffer.narrow(-1, rank * meta[1], meta[1]).copy_(local);
            return buffer;
          };
          auto load = [&](int v) {
            const auto p = "v" + std::to_string(v) + suffix;
            hidden.copy_(get(p + "hidden"));
            head.param("weight").data.copy_(get(p + "weight"));
            gathered_values.copy_(get(p + "gathered_values"));
            gathered_ids.copy_(get(p + "gathered_ids"));
            // Remove the local reference shard, so the merge must consume the
            // native projection/top-k output on each invocation and replay.
            gathered_values.narrow(-1, rank * meta[1], meta[1]).zero_();
            gathered_ids.narrow(-1, rank * meta[1], meta[1]).fill_(-1);
          };
          RadixTopK topk(kernels);
          auto run = [&] { return candidate_topk(hidden, head, meta[1], topk,
              meta[3], gather, meta[4]); };
          auto check = [&](int v, const auto& output) {
            const auto p = "v" + std::to_string(v) + suffix;
            equal(output.first, get(p + "ids"), "candidate ids");
            equal(transform_dflash_unary_logits(output.second.clone(), v ? -.75 : 1.,
                v ? std::optional<double>(1.25) : std::nullopt), get(p + "unary"), "candidate unary");
            if (meta[3] > 1) {
              equal(gathered_values, get(p + "gathered_values"), "candidate gather values");
              equal(gathered_ids, get(p + "gathered_ids"), "candidate gather ids");
            }
          };
          load(0);
          equal(project_candidate_logits(hidden, head, meta[4]), get("v0" + suffix + "logits"), "candidate projection");
          auto output = run(); check(0, output);
          if (meta[3] > 1) {
            bool rejected = false;
            try { (void)candidate_topk(hidden, head, meta[1], topk, 1, gather, meta[4]); }
            catch (const std::runtime_error&) { rejected = true; }
            if (!rejected) throw std::runtime_error("candidate mismatched TP group accepted");
          }
          C10_CUDA_CHECK(cudaDeviceSynchronize());
          auto stream = c10::cuda::getStreamFromPool();
          c10::cuda::CUDAStreamGuard sg(stream);
          output = run();
          at::cuda::CUDAGraph graph;
          graph.capture_begin(); output = run(); graph.capture_end();
          for (int v = 0; v < 2; ++v) {
            load(v); graph.replay(); check(v, output);
          }
        }
      } else if (meta[0] == 6) {
        auto input = get("v0.input");
        auto storage = at::empty({input.size(0), input.size(1) + meta[4]}, input.options());
        auto qkv = storage.narrow(1, 0, input.size(1));
        auto positions = get("v0.positions"), table = get("v0.table");
        auto qw = get("v0.qw"), kw = get("v0.kw"), axes = get("v0.axes");
        auto load = [&](int v) {
          const auto p = "v" + std::to_string(v) + ".";
          qkv.copy_(get(p + "input")); positions.copy_(get(p + "positions"));
          table.copy_(get(p + "table")); qw.copy_(get(p + "qw"));
          kw.copy_(get(p + "kw")); axes.copy_(get(p + "axes"));
        };
        auto run = [&] { table_qk_norm_rope_(kernels, qkv, positions, qw, kw, table,
            meta[1], meta[2], meta[3], 1e-6, meta[5], meta[6] ? axes : at::Tensor{}); };
        load(0); run(); equal(qkv, get("v0.output"), "table QK norm/RoPE eager");
        C10_CUDA_CHECK(cudaDeviceSynchronize());
        auto stream = c10::cuda::getStreamFromPool();
        c10::cuda::CUDAStreamGuard sg(stream);
        at::cuda::CUDAGraph graph;
        graph.capture_begin(); run(); graph.capture_end();
        for (int v = 0; v < 2; ++v) {
          load(v); graph.replay(); equal(qkv, get("v" + std::to_string(v) + ".output"), "table QK norm/RoPE replay");
        }
      } else if (meta[0] == 7) {
        auto q = get("v0.q"), k = get("v0.k"), table = get("v0.table"), positions = get("v0.positions");
        const auto load = [&](int v) {
          const auto p = "v" + std::to_string(v) + ".";
          q.copy_(get(p + "q")); k.copy_(get(p + "k"));
          table.copy_(get(p + "table")); positions.copy_(get(p + "positions"));
        };
        const auto run = [&] { table_rope_inplace(kernels, q.slice(-1, 0, meta[1]),
            k.slice(-1, 0, meta[1]), table, positions, meta[2]); };
        const auto check = [&](int v) {
          equal(q, get("v" + std::to_string(v) + ".qo"), "table RoPE query");
          equal(k, get("v" + std::to_string(v) + ".ko"), "table RoPE key");
        };
        run(); check(0);
        C10_CUDA_CHECK(cudaDeviceSynchronize());
        auto stream = c10::cuda::getStreamFromPool(); c10::cuda::CUDAStreamGuard sg(stream);
        at::cuda::CUDAGraph graph;
        graph.capture_begin(); run(); graph.capture_end();
        for (int v = 0; v < 2; ++v) { load(v); graph.replay(); check(v); }
      } else {
        throw std::runtime_error("unknown DFlash fixture kind");
      }
      std::cout << entry.path().filename().string() << " exact eager/replay PASS\n";
    }
  } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
