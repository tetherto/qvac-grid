// Replays sampler cases through the shared penaltylib, SamplingBatchInfo and
// Sampler for tools/upstream_reference/sampler_differential.py, which
// compares the results with upstream's.
//
//   qvac_grid_sampler_replay <manifest.json> <cases.json> <output dir>
//
// cases.json: {"vocab": V, "cases": [{"name", "logits" (fp32 [B, V] file next
// to cases.json), "backend": "flashinfer" | "pytorch", "deterministic",
// "generator_seed", "rows": [{temperature, top_k, top_p, min_p,
// frequency_penalty, presence_penalty, repetition_penalty, min_new_tokens,
// stop_token_ids, logit_bias: [[token, value]...], sampling_seed, position,
// return_logprobs}], "history": [[one output token per row] per decode
// step]}]}.
// Writes <name>.logits (the logits after sampling: the processed logits of an
// all-greedy case) and results.json ({name: {"tokens", "logprobs"}}).
#include "qvac_grid/kernels/aot_kernel_package.h"
#include "qvac_grid/utils/json.h"
#include "qvac_grid/model_loader/kernel_manifest.h"
#include "qvac_grid/kernels/package_kernels.h"
#include "qvac_grid/model_executor/runtime_options.h"
#include "qvac_grid/sampling/penaltylib.h"
#include "qvac_grid/sampling/sampler.h"
#include "qvac_grid/sampling/sampling_batch_info.h"

#include <c10/cuda/CUDAGuard.h>

#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace {

using qvac_grid::json::Value;

qvac_grid::ResolvedSamplingParameters parameters_of(const Value& row) {
  qvac_grid::ResolvedSamplingParameters p;
  p.temperature = static_cast<float>(row.at("temperature").number());
  p.top_k = row.at("top_k").integer();
  p.top_p = static_cast<float>(row.at("top_p").number());
  p.min_p = static_cast<float>(row.at("min_p").number());
  p.frequency_penalty = static_cast<float>(row.at("frequency_penalty").number());
  p.presence_penalty = static_cast<float>(row.at("presence_penalty").number());
  p.repetition_penalty = static_cast<float>(row.at("repetition_penalty").number());
  p.min_new_tokens = static_cast<std::uint32_t>(row.at("min_new_tokens").integer());
  for (const auto& token : row.at("stop_token_ids").array())
    p.stop_token_ids.push_back(token.integer());
  for (const auto& pair : row.at("logit_bias").array())
    p.logit_bias.emplace_back(pair.array().at(0).integer(),
                              static_cast<float>(pair.array().at(1).number()));
  p.return_logprobs = row.at("return_logprobs").boolean();
  p.validate();
  return p;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 4) {
    std::cerr << "usage: qvac_grid_sampler_replay MANIFEST CASES_JSON OUTPUT_DIR\n";
    return 2;
  }
  try {
    const std::filesystem::path cases_path = argv[2], output = argv[3];
    std::filesystem::create_directories(output);
    auto package = std::make_shared<qvac_grid::AotKernelPackage>(
        qvac_grid::KernelManifest::from_file(argv[1]),
        std::filesystem::path(argv[1]).parent_path());
    qvac_grid::PackageKernels kernels(package, 0);
    const at::Device device(at::kCUDA, 0);
    const c10::cuda::CUDAGuard guard(device);

    std::ifstream input(cases_path);
    const std::string text((std::istreambuf_iterator<char>(input)), {});
    const Value fixture = qvac_grid::json::parse(text);
    const std::int64_t vocab = fixture.at("vocab").integer();

    std::ostringstream results;
    results << std::setprecision(9) << '{';
    bool first_case = true;
    for (const auto& test : fixture.at("cases").array()) {
      const std::string name = test.at("name").string();
      std::vector<qvac_grid::ResolvedSamplingParameters> params;
      for (const auto& row : test.at("rows").array()) params.push_back(parameters_of(row));
      const auto batch = static_cast<std::int64_t>(params.size());

      at::Tensor host = at::empty({batch, vocab}, at::TensorOptions().dtype(at::kFloat));
      std::ifstream logits_file(cases_path.parent_path() / test.at("logits").string(),
                                std::ios::binary);
      logits_file.read(static_cast<char*>(host.data_ptr()),
                       static_cast<std::streamsize>(host.nbytes()));
      if (!logits_file) throw std::runtime_error(name + ": short logits file");
      at::Tensor logits = host.to(device);

      // Each request joins with fresh penalizer rows and is fed one output
      // token per decode step.
      qvac_grid::BatchedPenalizerOrchestrator penalizers(vocab, device);
      std::vector<std::int64_t> penalty_rows;
      for (const auto& p : params) penalty_rows.push_back(penalizers.prepare(p, p.stop_token_ids));
      // As decode does: each step feeds one token per row, then samples
      // (gather() caches the batch rows, which later steps update).
      for (const auto& step : test.at("history").array()) {
        std::vector<std::int64_t> tokens;
        for (const auto& token : step.array()) tokens.push_back(token.integer());
        penalizers.cumulate_output_tokens(penalty_rows, tokens);
        (void)penalizers.gather(penalty_rows);
      }

      std::vector<qvac_grid::SamplingRow> rows;
      const auto& row_values = test.at("rows").array();
      for (std::int64_t row = 0; row < batch; ++row) {
        qvac_grid::SamplingRow r{&params[static_cast<std::size_t>(row)],
                                 penalty_rows[static_cast<std::size_t>(row)]};
        const Value& values = row_values[static_cast<std::size_t>(row)];
        r.sampling_seed = static_cast<std::uint64_t>(values.at("sampling_seed").integer());
        r.position = values.at("position").integer();
        rows.push_back(r);
      }
      const bool deterministic = test.at("deterministic").boolean();
      qvac_grid::set_deterministic_inference(deterministic);
      const qvac_grid::SamplingBatchInfo info(rows, vocab, device, &penalizers, deterministic);
      std::function<void(at::Tensor&)> sync;
      if (const auto it = test.object().find("tp_size");
          it != test.object().end() && it->second.integer() > 1)
        sync = [](at::Tensor&) {};  // Policy test, tokens already computed on one rank.
      qvac_grid::Sampler sampler(
          kernels, device, static_cast<std::uint64_t>(test.at("generator_seed").integer()),
          qvac_grid::resolve_sampling_backend(test.at("backend").string(), deterministic), std::move(sync));
      if (const auto it = test.object().find("uniform_numels"); it != test.object().end())
        (void)sampler.uniform({it->second.integer()});
      auto sampled = sampler.sample(logits, info);
      const auto draws = test.object().find("draws");
      for (std::int64_t i = 1; draws != test.object().end() && i < draws->second.integer(); ++i) {
        logits = host.to(device);
        const auto next = sampler.sample(logits, info);
        sampled.insert(sampled.end(), next.begin(), next.end());
      }

      const at::Tensor processed = logits.to(at::kCPU).contiguous();
      std::ofstream out(output / (name + ".logits"), std::ios::binary);
      out.write(static_cast<const char*>(processed.data_ptr()),
                static_cast<std::streamsize>(processed.nbytes()));

      results << (first_case ? "" : ",") << qvac_grid::json::quote_string(name)
              << ":{\"tokens\":[";
      for (std::size_t row = 0; row < sampled.size(); ++row)
        results << (row ? "," : "") << sampled[row].token_id;
      results << "],\"logprobs\":[";
      for (std::size_t row = 0; row < sampled.size(); ++row) {
        results << (row ? "," : "");
        if (sampled[row].logprob)
          results << *sampled[row].logprob;
        else
          results << "null";
      }
      results << "]}";
      first_case = false;
    }
    results << "}\n";
    std::ofstream(output / "results.json") << results.str();
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
