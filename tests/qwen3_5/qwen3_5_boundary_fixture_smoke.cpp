// Embedding and NVFP4 lm_head against SGLang: embed_tokens(input_ids) and
// logits = float(lm_head(norm(h)[last token])).
//   MODEL MANIFEST FIXTURES REQUEST_JSON PREFILL_PASS
#include "qvac_grid/models/qwen3_5/qwen3_5_model.h"
#include "qvac_grid/utils/json.h"
#include "qvac_grid/layers/vocab_parallel_embedding.h"
#include "upstream_fixture.h"

#include <cuda_runtime.h>

#include <fstream>
#include <sstream>

int main(int argc, char** argv) {
  if (argc != 6) {
    std::cerr << "usage: " << argv[0] << " MODEL MANIFEST FIXTURES REQUEST_JSON PREFILL_PASS\n";
    return 2;
  }
  try {
    const at::Device device(at::kCUDA, 0);
    cudaSetDevice(0);
    const std::filesystem::path manifest_path(argv[2]);
    auto package = std::make_shared<qvac_grid::AotKernelPackage>(
        qvac_grid::KernelManifest::from_file(manifest_path), manifest_path.parent_path());
    qvac_grid::PackageKernels kernels(package, 0);
    qvac_grid::AutotuneTable tuning(kernels.data("tuning"));
    qvac_grid::TorchCheckpoint checkpoint(argv[1]);
    const auto quantization = qvac_grid::get_quant_config(argv[1], qvac_grid::Qwen3_5Model::packed_modules_mapping());
    std::ifstream in(argv[4]);
    std::stringstream text;
    text << in.rdbuf();
    const auto request = qvac_grid::json::parse(text.str());
    std::vector<std::int64_t> ids;
    for (const auto& id : request.object().at("input_ids").array()) ids.push_back(id.integer());
    qvac_grid::test::FixturePass f(argv[3], std::string(argv[5]));
    bool ok = true;
    const at::Tensor embedding =
        checkpoint.load("model.language_model.embed_tokens.weight", device);
    const at::Tensor token_ids = at::tensor(ids, at::kLong).to(device);
    ok &= qvac_grid::test::report("embed_tokens",
                            qvac_grid::test::compare(at::embedding(embedding, token_ids),
                                               f.get("model.embed_tokens", device)));
    const auto config = qvac_grid::Qwen3_5TextConfig::from_model_directory(argv[1]);
    qvac_grid::ParallelLMHead lm_head(
        config.vocab_size, config.hidden_size,
        qvac_grid::VocabParallelOptions{.params_dtype = at::kBFloat16,
                                        .quant_config = quantization.get(),
                                        .prefix = "lm_head",
                                        .device = device,
                                        .kernels = &kernels,
                                        .tuning = &tuning});
    qvac_grid::load_weights(lm_head, checkpoint, {{"lm_head", {}}});
    // The fixture records the outer model and logits processor in this pass.
    const at::Tensor hidden = f.get("model", device);
    ok &= qvac_grid::test::report("model output == model.norm (dump alignment)",
                            qvac_grid::test::compare(hidden, f.get("model.norm.0", device)));
    const at::Tensor last = hidden.narrow(0, hidden.size(0) - 1, 1).contiguous();
    const at::Tensor logits =
        lm_head.logits(last).narrow(1, 0, config.vocab_size).to(at::kFloat);
    cudaDeviceSynchronize();
    ok &= qvac_grid::test::report("lm_head logits",
                            qvac_grid::test::compare(logits, f.get("logits_processor", device)));
    std::cout << "argmax=" << logits.argmax(-1).item<std::int64_t>() << "\nstatus="
              << (ok ? "pass" : "diff") << '\n';
    return ok ? 0 : 3;
  } catch (const std::exception& error) {
    std::cerr << "qwen3_5_boundary_fixture_smoke: FAIL: " << error.what() << '\n';
    return 1;
  }
}
