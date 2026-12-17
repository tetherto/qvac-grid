#include "qvac_grid/kernels/package_kernels.h"
#include "qvac_grid/kernels/deep_gemm_aot.h"
#include "qvac_grid/models/deepseek_v41/deepseek_v41_paged_indexer.h"
#include <limits>
#include "qvac_grid/model_loader/torch_checkpoint.h"
#include <ATen/cuda/CUDAGraph.h>
#include <c10/cuda/CUDAGuard.h>
#include <iostream>
using namespace qvac_grid;
namespace {
void exact(const at::Tensor& got, const at::Tensor& want, const std::string& name) {
  if (got.sizes() != want.sizes() || got.scalar_type() != want.scalar_type() ||
      !at::equal(got.contiguous().view(at::kByte), want.contiguous().view(at::kByte)))
    throw std::runtime_error("MQA logits mismatch: " + name);
}

void check_paired_queries(DeepGemmAot& gemm, DeepseekV41PagedIndexer& indexer,
                          const at::Tensor& query,
                          const at::Tensor& other_query, const at::Tensor& key,
                          const at::Tensor& weights, const at::Tensor& lengths,
                          const at::Tensor& table, std::int64_t width) {
  if (gemm.paged_mqa_query_group(2) != 2) return;
  const auto pairs = at::stack({query, other_query}, 1).contiguous();
  const auto row_weights = at::stack({weights, weights.flip({1})}, 1).flatten(0, 1);
  const auto paired_lengths = at::cat({(lengths - 1).clamp_min(0), lengths}, 1);
  const auto doubled_table = at::repeat_interleave(table, 2, 0);
  const auto singles = pairs.flatten(0, 1).unsqueeze(1);
  const auto flat_lengths = paired_lengths.reshape({-1, 1});
  const auto columns = at::arange(width, lengths.options());
  const auto grouped_forward = [&] {
    auto schedule = gemm.get_paged_mqa_logits_metadata(paired_lengths);
    auto score = [&](at::ScalarType dtype) {
      return gemm.fp8_paged_mqa_logits(pairs, key, row_weights, paired_lengths, table, schedule, width, dtype);
    };
    return std::make_pair(score(at::kFloat),
                          indexer.upcast_scores(score(at::kBFloat16), flat_lengths.flatten()));
  };
  auto check = [&](const auto& outputs) {
    auto metadata = gemm.get_paged_mqa_logits_metadata(flat_lengths);
    auto baseline = gemm.fp8_paged_mqa_logits(singles, key, row_weights, flat_lengths, doubled_table, metadata, width);
    auto unused = columns >= flat_lengths;
    baseline.masked_fill_(unused, 0);
    exact(outputs.first.masked_fill(unused, 0), baseline, "paired paged queries");
    exact(outputs.second.masked_fill(unused, 0), baseline.to(at::kBFloat16).to(at::kFloat),
          "paired rounded paged queries");
  };
  check(grouped_forward());
  at::cuda::CUDAGraph graph;
  graph.capture_begin();
  auto outputs = grouped_forward();
  graph.capture_end();
  pairs.select(1, 1).copy_(query);
  paired_lengths.sub_(1).clamp_min_(0);
  graph.replay();
  check(outputs);
}

void check_rounded_scores(DeepGemmAot& gemm, DeepseekV41PagedIndexer& indexer,
                          const at::Tensor& query, const at::Tensor& key,
                          const at::Tensor& weights, const at::Tensor& lengths,
                          const at::Tensor& table, const at::Tensor& metadata,
                          const at::Tensor& reference, const at::Tensor& valid) {
  const auto width = valid.size(1);
  // A wider mask is shared by layers at different compression ratios.
  auto columns = at::arange(width + 17, lengths.options());
  auto keep = at::remainder(columns + lengths, 3) != 0;
  auto invisible = valid.logical_not();
  auto expected = reference.to(at::kBFloat16).to(at::kFloat).masked_fill(invisible, 0);
  auto run = [&] {
    auto rounded = gemm.fp8_paged_mqa_logits(query.unsqueeze(1), key, weights,
        lengths, table, metadata, width, at::kBFloat16);
    return std::make_pair(indexer.upcast_scores(rounded, lengths.flatten()),
                          indexer.upcast_scores(rounded, lengths.flatten(), keep));
  };
  auto check = [&](const auto& outputs) {
    exact(outputs.first.masked_fill(invisible, 0), expected, "visible rounded logits");
    auto masked = expected.masked_fill(keep.narrow(1, 0, width).logical_not(),
                                       -std::numeric_limits<float>::infinity());
    exact(outputs.second.masked_fill(invisible, 0), masked.masked_fill(invisible, 0), "masked rounded logits");
  };
  check(run());
  at::cuda::CUDAGraph graph;
  graph.capture_begin();
  auto outputs = run();
  graph.capture_end();
  keep.logical_not_();
  graph.replay();
  check(outputs);
}

}
int main(int argc, char** argv) {
  try {
    if (argc != 4) throw std::invalid_argument("usage: mqa_logits_replay MANIFEST DEVICE FIXTURE");
    const at::Device device(at::kCUDA, std::stoi(argv[2]));
    c10::cuda::CUDAGuard guard(device);
    c10::cuda::CUDAStreamGuard stream(c10::cuda::getStreamFromPool(false, device.index()));
    auto package = std::make_shared<AotKernelPackage>(KernelManifest::from_file(argv[1]),
        std::filesystem::path(argv[1]).parent_path());
    PackageKernels kernels(package, device.index());
    DeepGemmAot gemm(kernels);
    TorchCheckpoint fixture(argv[3]);
    int cases = 0;
    for (; fixture.contains("case" + std::to_string(cases) + ".query"); ++cases) {
      const auto prefix = "case" + std::to_string(cases) + ".";
      const auto get = [&](const std::string& name) { return fixture.load(prefix + name, device); };
      const auto layout = fixture.load(prefix + "layout", at::kCPU).item<std::int64_t>();
      auto query = get("query"), key = get("key"), weights = get("weights");
      auto scale = layout == 3 ? at::Tensor() : get("scale");
      auto start = layout == 3 ? at::Tensor() : get("start");
      auto end = layout == 3 ? at::Tensor() : get("end");
      auto lengths = layout == 3 ? get("lengths") : at::Tensor();
      auto table = layout == 3 ? get("table") : at::Tensor();
      auto metadata = layout == 3 ? gemm.get_paged_mqa_logits_metadata(lengths) : at::Tensor();
      if (layout == 3) {
        exact(metadata, get("metadata"), prefix + "metadata");
        DeepseekAotOps ops(*package, device.index());
        DeepseekV41PagedIndexer indexer(kernels, ops);
        check_paired_queries(gemm, indexer, query, get("query2"), key, weights, lengths, table, get("valid").size(1));
        check_rounded_scores(gemm, indexer, query, key, weights, lengths, table,
                             metadata, get("output"), get("valid").to(at::kBool));
      }
      const auto width = get("valid").size(1);
      const auto forward = [&] {
        if (layout == 3) {
          gemm.get_paged_mqa_logits_metadata(lengths, metadata);
          return gemm.fp8_paged_mqa_logits(query.unsqueeze(1), key, weights, lengths, table, metadata, width);
        }
        return gemm.fp8_mqa_logits(query, key, scale, weights, start, end, layout == 2 ? 640 : 0, layout == 1);
      };
      const auto valid = get("valid").to(at::kBool);
      const auto check = [&](const at::Tensor& output, const std::string& suffix) {
        exact(output.masked_fill(valid.logical_not(), 0), get("output" + suffix), prefix + suffix);
        if (layout == 3) exact(metadata, get("metadata"), prefix + "graph metadata");
      };
      check(forward(), "");
      at::cuda::CUDAGraph graph;
      graph.capture_begin(); auto output = forward(); graph.capture_end();
      for (const auto& suffix : {std::string("2"), std::string("")}) {
        query.copy_(get("query" + suffix)); graph.replay(); check(output, suffix);
      }
      std::cout << "PASS " << prefix << "eager/changed/restored graph\n" << std::flush;
    }
    if (!cases) throw std::runtime_error("empty MQA logits fixture");
    std::cout << "PASS " << cases << " MQA logits cases\n";
    return 0;
  } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
