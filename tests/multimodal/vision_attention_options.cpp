#include "qvac_grid/layers/attention/vision_attention.h"
#include "qvac_grid/kernels/package_kernels.h"
#include <ATen/Parallel.h>
#include <c10/cuda/CUDAGuard.h>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <limits>

using namespace qvac_grid;
namespace {
void require(bool ok, const std::string& message) {
  if (!ok) throw std::runtime_error(message);
}
template<class F> void rejects(F f) {
  try { f(); } catch (const std::invalid_argument&) { return; }
  throw std::runtime_error("missing VisionAttention refusal");
}
void cpu() {
  for (int rank : {0, 1}) for (bool qkv : {false, true}) for (bool proj : {false, true}) {
    ModelWeights w;
    VisionAttention a(w, 24, 4, 2, 8, LinearOptions{.tp_group = {rank, 2}}, "attn",
        {.qkv_bias = qkv, .proj_bias = proj});
    require(w.parameters.size() == 2 + std::size_t(qkv) + std::size_t(proj), "bias ownership");
    require(w.parameters.contains("attn.qkv_proj.bias") == qkv &&
        w.parameters.contains("attn.proj.bias") == proj, "independent biases");
    require(w.parameters.at("attn.qkv_proj.weight")->data.sizes() == at::IntArrayRef({32, 24}), "TP2 QKV shape");
    require(w.parameters.at("attn.proj.weight")->data.sizes() == at::IntArrayRef({24, 16}), "TP2 projection shape");
    require(!w.parameters.contains("attn.q_norm.weight"), "default norm disabled");
  }
  ModelWeights defaults;
  VisionAttention a(defaults, 24, 4, 2, 8, {}, "attn");
  require(defaults.parameters.size() == 4, "existing Qwen bias defaults");
  for (int tp : {1, 2}) for (int rank = 0; rank < tp; ++rank)
    for (bool qkv : {false, true}) for (bool proj : {false, true}) {
      ModelWeights w;
      VisionAttention normalized(w, 24, 4, 2, 8,
          LinearOptions{.tp_group = {rank, tp}}, "attn",
          {.qkv_bias = qkv, .proj_bias = proj, .qk_normalization_by_head_size = true});
      require(w.parameters.size() == 4 + std::size_t(qkv) + std::size_t(proj), "normalized ownership");
      for (const auto* name : {"attn.q_norm.weight", "attn.k_norm.weight"}) {
        auto& p = *w.parameters.at(name);
        require(p.data.device().is_cpu() && p.data.scalar_type() == at::kBFloat16 &&
            p.data.sizes() == at::IntArrayRef({8}) && p.data.nbytes() == 16,
            "replicated BF16 CPU norm storage");
        auto source = at::arange(8, p.data.options()) + (name[5] == 'q' ? 1 : 2);
        const auto storage = p.data.data_ptr();
        p.weight_loader(p, source, {});
        source.zero_();
        require(p.data.data_ptr() == storage &&
            at::equal(p.data, at::arange(8, p.data.options()) + (name[5] == 'q' ? 1 : 2)),
            "ModelWeights owns copied norm storage");
        rejects([&] { p.weight_loader(p, at::zeros({7}, p.data.options()), {}); });
      }
      require(w.parameters.at("attn.q_norm.weight")->data.data_ptr() !=
          w.parameters.at("attn.k_norm.weight")->data.data_ptr(), "independent Q/K norm storage");
    }
  const auto construct = [](LinearOptions o, VisionAttentionOptions v = {}, int dim = 8) {
    ModelWeights w; VisionAttention a(w, 24, 4, 2, dim, o, "attn", v);
  };
  rejects([&] { construct(LinearOptions{.tp_group = {0, 0}}); });
  rejects([&] { construct(LinearOptions{.tp_group = {2, 2}}); });
  rejects([&] { construct(LinearOptions{.tp_group = {0, 3}}); });
  rejects([&] { construct({}, {}, 7); });
  rejects([&] { construct({}, {.layer_norm_eps = 0}); });
  rejects([&] { construct({}, {.layer_norm_eps = std::numeric_limits<double>::quiet_NaN()}); });
  rejects([&] { construct(LinearOptions{.params_dtype = at::kFloat}, {.qk_normalization_by_head_size = true}); });
  rejects([&] { construct(LinearOptions{.device = at::Device(at::kCUDA, 0)}, {.qk_normalization_by_head_size = true}); });
  rejects([&] { prepare_vision_attention_metadata({0, 2, 2}, at::kCPU); });
  auto m = prepare_vision_attention_metadata({0, 2, 7}, at::kCPU);
  require(m.max_seqlen == 5 && at::equal(m.seq_lens, at::tensor({2, 5}, at::kInt)), "sequence metadata");
  std::cout << "PASS independent/default biases, TP1/TP2 CPU norm ownership/storage/loaders, metadata and 9 option refusals\n";
}
void gpu(const std::filesystem::path& root, const std::filesystem::path& manifest) {
  const c10::cuda::CUDAGuard guard(0);
  const at::Device device(at::kCUDA, 0);
  auto package = std::make_shared<AotKernelPackage>(KernelManifest::from_file(manifest), manifest.parent_path());
  PackageKernels kernels(package, 0);
  const KernelSelection selection{.architecture = "Qwen3_5ForConditionalGeneration",
      .sm_target = package->manifest().target(), .tensor_parallel_size = 1};
  // The package's FA3 dispatcher library, found as the vision backend finds it.
  auto library = package->load_c10_dispatcher(resolve_fa3_artifact(package->manifest(), selection));
  FlashAttentionOps ops(std::move(library));
  for (bool norm : {false, true}) {
    ModelWeights weights;
    VisionAttention cpu_attention(weights, 24, 4, 2, 8, {}, "attn",
        {.qk_normalization_by_head_size = norm});
    const auto x = at::zeros({2, 24}, at::TensorOptions().dtype(at::kBFloat16));
    const auto table = at::zeros({2, 8});
    const auto metadata = prepare_vision_attention_metadata({0, 2}, at::kCPU);
    rejects([&] { cpu_attention.forward(x, metadata, table, table, ops, [](at::Tensor t) { return t; }); });
  }
  std::cout << "PASS CPU weight-only forward refusals with/without normalization\n";
  std::ifstream f(root / "cases.json");
  const auto cases = json::parse(std::string(std::istreambuf_iterator<char>(f), {}));
  for (const auto& c : cases.array()) {
    const auto name = c.at("name").string();
    TorchCheckpoint fixture(root / name);
    ModelWeights weights;
    const auto dim = c.at("head_dim").integer(), heads = c.at("heads").integer();
    const auto kv = c.at("kv_heads").integer(), embed = c.at("embed").integer();
    VisionAttention attention(weights, embed, heads, kv, dim,
        LinearOptions{.device = device, .kernels = &kernels}, "attn",
        {.qkv_bias = c.at("qkv_bias").boolean(), .proj_bias = c.at("proj_bias").boolean(),
         .qk_normalization_by_head_size = c.at("norm").boolean(), .layer_norm_eps = c.at("eps").number()});
    for (const auto& [n, p] : weights.parameters) {
      const auto source = fixture.load(n, device);
      require(source.sizes() == p->data.sizes(), name + " parameter shape: " + n);
      p->data.copy_(source);
    }
    if (c.at("norm").boolean()) for (const auto* n : {"attn.q_norm.weight", "attn.k_norm.weight"})
      require(weights.parameters.at(n)->data.sizes() == at::IntArrayRef({dim}), "per-head norm weight shape");
    const auto get = [&](const char* n) { return fixture.load(n, device); };
    auto x = get("input"), cos = get("cos"), sin = get("sin");
    const auto metadata = prepare_vision_attention_metadata({0, 5, 17}, device);
    const VisionReduce reduce = [](at::Tensor t) { return t; };
    const auto actual = attention.forward(x, metadata, cos, sin, ops, reduce);
    const auto expected = get("output");
    require(actual.sizes() == expected.sizes() && at::equal(actual, expected), name + " upstream output mismatch");
    rejects([&] { attention.forward(x.slice(-1, 0, embed - 1), metadata, cos, sin, ops, reduce); });
    rejects([&] { attention.forward(x, metadata, cos.slice(0, 0, 16), sin, ops, reduce); });
    rejects([&] { attention.forward(x, metadata, cos, sin, ops, {}); });
    rejects([&] { attention.forward(x.to(at::kFloat), metadata, cos, sin, ops, reduce); });
    std::cout << "EXACT " << name << " and 4 input refusals\n";
  }
}
}  // namespace
int main(int argc, char** argv) {
  try {
    at::set_num_threads(1);
    if (argc == 2 && std::string_view(argv[1]) == "--self-test") cpu();
    else if (argc == 4 && std::string_view(argv[1]) == "--gpu") gpu(argv[2], argv[3]);
    else throw std::invalid_argument("expected --self-test | --gpu FIXTURE MANIFEST");
  } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
