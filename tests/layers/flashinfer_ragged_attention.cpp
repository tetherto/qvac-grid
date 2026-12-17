#include "qvac_grid/layers/attention/paged_attention_backend.h"
#include "qvac_grid/layers/attention/gated_full_attention.h"
#include "qvac_grid/layers/radix_attention.h"
#include "qvac_grid/model_loader/torch_checkpoint.h"
#include <c10/cuda/CUDAGuard.h>
#include <c10/core/InferenceMode.h>
#include <fstream>
#include <iostream>
#include <cmath>

using namespace qvac_grid;
int main(int argc, char** argv) {
  try {
    if (argc != 3) throw std::invalid_argument("expected FIXTURE MANIFEST");
    c10::InferenceMode inference;
    const c10::cuda::CUDAGuard guard(0);
    const at::Device device(at::kCUDA, 0);
    const std::filesystem::path manifest(argv[2]), root(argv[1]);
    auto package = std::make_shared<AotKernelPackage>(KernelManifest::from_file(manifest), manifest.parent_path());
    PackageKernels kernels(package, 0);
    std::ifstream file(root / "cases.json");
    const auto cases = json::parse(std::string(std::istreambuf_iterator<char>(file), {}));
    for (const auto& c : cases.array()) {
      TorchCheckpoint fixture(root / c.at("name").string());
      const auto load = [&](const char* n) { return fixture.load(n, device); };
      auto q = load("q"), k = load("k"), v = load("v");
      // The reference ran the ragged backend FlashInfer resolved on this GPU.
      const auto backend_name = c.at("ragged_backend").string();
      const FlashInferRaggedAttention ragged(kernels, device, q.size(1), k.size(1), q.size(2),
                                             at::kBFloat16);
      if (ragged.backend() != backend_name)
        throw std::runtime_error("ragged backend " + ragged.backend() + " differs from pin's " +
                                 backend_name);
      const bool fp8 = c.at("kv_dtype").string() == "e4m3";
      FlashInferAttnBackend backend(kernels,
          {flashinfer_batch_prefill_module(fp8 ? at::kFloat8_e4m3fn : at::kBFloat16, q.size(2), false),
           device, q.size(1), k.size(1), q.size(2), 1, false, at::kBFloat16});
      ForwardBatch forward;
      forward.forward_mode = ForwardMode::EXTEND;
      forward.extend_seq_lens_cpu.emplace();
      std::vector<std::int32_t> qo{0}, kv{0};
      for (std::size_t i = 0; i < c.at("extend").array().size(); ++i) {
        const auto extend = c.at("extend").array()[i].integer();
        const auto length = extend + c.at("prefix").array()[i].integer();
        forward.extend_seq_lens_cpu->push_back(extend);
        forward.seq_lens_cpu.push_back(length);
        qo.push_back(qo.back() + extend); kv.push_back(kv.back() + length);
      }
      forward.batch_size = forward.seq_lens_cpu.size();
      backend.init_forward_metadata(forward);
      FullAttentionBatch batch;
      batch.num_tokens = q.size(0);
      batch.qo_indptr = at::tensor(qo, at::kInt).to(device);
      batch.kv_indptr = at::tensor(kv, at::kInt).to(device);
      batch.kv_indices = at::arange(kv.back(), q.options().dtype(at::kInt));
      batch.kv_last_page_len = at::ones({forward.batch_size}, q.options().dtype(at::kInt));
      backend.active_plan().bind(batch);
      auto output = at::empty_like(q);
      PagedAttentionForwardArgs args;
      args.batch = &batch; args.kernels = &kernels;
      args.key_cache = load("key_cache"); args.value_cache = load("value_cache");
      args.output = output;
      args.k_scale_value = fp8 ? .5 : 1.0; args.v_scale_value = fp8 ? .25 : 1.0;
      args.sm_scale = args.k_scale_value / std::sqrt(double(q.size(2)));
      RadixAttention layer(q.size(1), q.size(2), 1.0 / std::sqrt(double(q.size(2))), k.size(1), 0);
      // Fresh tokens come from BF16 K/V; poisoned fresh-cache rows catch any
      // accidental read through the paged KV. Prefix rows keep the cache dtype.
      backend.forward_extend(q, k, v, layer, forward, false, &args);
      const auto expected = load("output");
      if (!at::equal(output, expected))
        throw std::runtime_error("ragged/prefix differs from pin: " + c.at("name").string() +
            " max_abs=" + std::to_string((output.to(at::kFloat) - expected.to(at::kFloat)).abs().max().item<double>()));
      std::cout << "EXACT " << c.at("name").string() << " ragged=" << backend_name
                << " kv=" << c.at("kv_dtype").string() << '\n';
    }
  } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
