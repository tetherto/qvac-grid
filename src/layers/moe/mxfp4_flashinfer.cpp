#include "qvac_grid/layers/moe/mxfp4_flashinfer.h"
#include "qvac_grid/layers/moe/flashinfer_moe_tactics.h"
#include "qvac_grid/kernels/package_kernels.h"
#include "qvac_grid/kernels/tvm_ffi_bridge.h"
#include <c10/cuda/CUDAGuard.h>
#include <tvm/ffi/container/array.h>
#include <tvm/ffi/extra/module.h>
#include <stdexcept>

namespace qvac_grid {
void validate_mxfp4_flashinfer_dimensions(int64_t hidden, int64_t intermediate) {
  if (hidden <= 0 || intermediate <= 0 || hidden % 128 || intermediate % 128)
    throw std::invalid_argument(
        "Mxfp4FlashinferCutlassMoEMethod requires hidden_size and "
        "intermediate_size_per_partition to be multiples of 128 "
        "(got hidden=" + std::to_string(hidden) +
        ", intermediate=" + std::to_string(intermediate) + ").");
}

at::Tensor interleave_mxfp4_scales(const at::Tensor& source) {
  if (source.dim() != 3 || source.scalar_type() != at::kFloat8_e8m0fnu ||
      source.size(1) % 64 || source.size(2) % 4)
    throw std::invalid_argument("FlashInfer MXFP4: expected E8M0 [E,N,K/32], N%64=K%128=0");
  const auto e = source.size(0), n = source.size(1), k = source.size(2);
  return source.view(at::kByte).reshape({e, n / 64, 4, 16, k / 4, 4})
      .permute({0, 1, 4, 3, 2, 5}).contiguous()
      .reshape({e, n / 64, k / 4, 16, 16});
}

struct Mxfp4FlashinferCutlassMoEMethod::Impl {
  struct QuantInfo : MoeQuantInfo {
    at::Tensor w13, w2, s13, s2;
  };
  Mxfp4MoeWeights weights;
  const PackageKernels& kernels;
  int64_t tp_size, tp_rank;
  std::optional<tvm::ffi::Module> module;
  tvm::ffi::Function run, workspace_size;
  std::unique_ptr<MoeRunner> runner;
  std::unique_ptr<FlashinferMoeTactics> tactics;
  at::Tensor limit;
  bool pdl = false;

  Impl(Mxfp4MoeWeights w, const PackageKernels& k, int64_t size, int64_t rank)
      : weights(std::move(w)), kernels(k), tp_size(size), tp_rank(rank) {
    // Checkpoints may store packed E2M1 bytes as signed int8. Viewing them as
    // uint8 keeps those bits; this is a storage reinterpretation, not a
    // conversion of the packed FP4 values.
    if (weights.w13.scalar_type() == at::kChar)
      weights.w13 = weights.w13.view(at::kByte);
    if (weights.w2.scalar_type() == at::kChar)
      weights.w2 = weights.w2.view(at::kByte);
  }

  StandardCombineInput forward(const StandardDispatchOutput& input,
                               const QuantInfo& q, const MoeRunnerConfig& c) {
    const auto& x = input.hidden_states;
    if (x.scalar_type() != at::kBFloat16 || x.device() != q.w13.device() ||
        !x.is_contiguous())
      throw std::invalid_argument("FlashInfer MXFP4: expected contiguous device BF16 input");
    if (!x.size(0)) return {x};
    c10::cuda::CUDAGuard guard(x.device());
    tvm_bridge::StreamScope stream(x.device());
    const auto rows = x.size(0);
    // FlashInfer's default allocates scratch per call. Capture must allocate
    // in its graph pool: retaining and later growing an eager buffer leaves
    // existing graphs with freed pointers and also pins scratch per layer.
    const auto bytes = workspace_size(rows, c.hidden_size,
        c.intermediate_size_per_partition, c.num_experts, c.top_k,
        tp_size, tp_rank, int64_t{1}, int64_t{0}, false, int64_t{3})
        .cast<int64_t>();
    auto workspace = at::empty({bytes}, x.options().dtype(at::kByte));
    auto output = at::empty_like(x);
    const auto& topk = std::get<StandardTopKOutput>(input.topk_output);
    auto ids = topk.topk_ids.to(at::kInt).contiguous();
    auto scores = topk.topk_weights.to(at::kFloat).contiguous();
    tvm::ffi::Array<tvm::ffi::Tensor> scales{
        tvm_bridge::owning_tensor(q.s13.view(at::kInt)),
        tvm_bridge::owning_tensor(q.s2.view(at::kInt))};
    tvm_bridge::DlView out(output), in(x), id(ids), score(scores),
        w13(q.w13), w2(q.w2), scratch(workspace);
    tvm::ffi::Optional<tvm::ffi::Tensor> clamp;
    if (limit.defined()) clamp = tvm_bridge::owning_tensor(limit);
    const auto selected = (*tactics)(rows);
    tvm::ffi::Array<int64_t> profiles{selected[0], selected[1]};
    // The nvfp4_4over6_v1 run_moe ABI ends with FlashInfer's NVFP4 recipe
    // selector: its default sentinel, since W4A16 MXFP4 does not quantize
    // NVFP4 input.
    run(out.view(), in.view(), id.view(), score.view(), w13.view(), nullptr,
        w2.view(), nullptr, scales, nullptr, nullptr, nullptr, clamp,
        nullptr, nullptr, nullptr, true, tp_size, tp_rank, int64_t{1},
        int64_t{0}, int64_t{1}, int64_t{0}, false, false, profiles, pdl,
        int64_t{3}, scratch.view(), int64_t{-1});
    return {output};
  }
};

Mxfp4FlashinferCutlassMoEMethod::Mxfp4FlashinferCutlassMoEMethod(
    Mxfp4MoeWeights weights, const PackageKernels& kernels, int64_t size, int64_t rank)
    : impl_(std::make_unique<Impl>(std::move(weights), kernels, size, rank)) {}
Mxfp4FlashinferCutlassMoEMethod::Mxfp4FlashinferCutlassMoEMethod() = default;
Mxfp4FlashinferCutlassMoEMethod::~Mxfp4FlashinferCutlassMoEMethod() = default;

void Mxfp4FlashinferCutlassMoEMethod::create_weights(FusedMoE& layer) {
  if (!impl_) {
    const auto& b = layer.method_config();
    if (!b.kernels) throw std::invalid_argument("FlashInfer MXFP4: kernel package is missing");
    impl_ = std::make_unique<Impl>(b.mxfp4, *b.kernels, b.tp_size, b.tp_rank);
  }
  const auto& c = layer.config();
  validate_mxfp4_flashinfer_dimensions(c.hidden_size, c.intermediate_size_per_partition);
  if (c.num_local_experts != c.num_experts || c.activation != "silu" ||
      !c.is_gated || c.apply_router_weight_on_input || c.silu_mul_keep_fp32 ||
      c.num_fused_shared_experts || c.routed_scaling_factor ||
      impl_->tp_size <= 0 || impl_->tp_rank < 0 || impl_->tp_rank >= impl_->tp_size)
    throw std::invalid_argument("FlashInfer MXFP4: unsupported dimensions, routing or placement");
  const auto& w = impl_->weights;
  const auto e = c.num_experts, h = c.hidden_size, i = c.intermediate_size_per_partition;
  if (!w.w13.is_cuda() || w.w13.scalar_type() != at::kByte ||
      w.w2.scalar_type() != at::kByte ||
      w.s13.scalar_type() != at::kFloat8_e8m0fnu ||
      w.s2.scalar_type() != at::kFloat8_e8m0fnu ||
      w.w13.sizes() != at::IntArrayRef({e, 2*i, h/2}) ||
      w.w2.sizes() != at::IntArrayRef({e, h, i/2}) ||
      w.s13.sizes() != at::IntArrayRef({e, 2*i, h/32}) ||
      w.s2.sizes() != at::IntArrayRef({e, h, i/32}) ||
      w.w2.device() != w.w13.device() || w.s13.device() != w.w13.device() ||
      w.s2.device() != w.w13.device())
    throw std::invalid_argument("FlashInfer MXFP4: invalid packed expert tensors");
}

void Mxfp4FlashinferCutlassMoEMethod::create_moe_runner(
    FusedMoE&, const MoeRunnerConfig& c) {
  auto& p = *impl_;
  const auto& selectors = p.kernels.manifest().flashinfer_module("fused_moe_mxfp4").selectors;
  const auto abi = selectors.find("run_moe_abi");
  if (abi == selectors.end())
    throw std::invalid_argument("FlashInfer MXFP4: package recipe does not declare run_moe_abi");
  if (abi->second != "nvfp4_4over6_v1")
    throw std::invalid_argument("FlashInfer MXFP4: unsupported run_moe_abi " + abi->second);
  c10::cuda::CUDAGuard guard(p.weights.w13.device());
  tvm_bridge::StreamScope stream(p.weights.w13.device());
  // Package recipe selects SM90; no architecture branch in serving code.
  auto init = p.kernels.tvm_function("fused_moe_mxfp4", "init");
  p.module.emplace(tvm::ffi::Function::InvokeExternC(nullptr, init,
      DLDataType{kDLBfloat,16,1}, DLDataType{kDLUInt,8,1},
      DLDataType{kDLBfloat,16,1}, false, true, false, false,
      /*fused_finalize=*/false,
      /*Humming=*/false).cast<tvm::ffi::Module>());
  p.run = p.module.value()->GetFunction("run_moe").value();
  p.workspace_size = p.module.value()->GetFunction("get_workspace_size").value();
  int major = 0;
  C10_CUDA_CHECK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor,
                                       p.weights.w13.get_device()));
  p.pdl = major >= 9;
  // Same full shape/option signature as FlashInfer MoERunner's persisted
  // cache. The row dimension is selected separately through hybrid buckets.
  p.tactics = std::make_unique<FlashinferMoeTactics>(
      p.kernels.data("mxfp4_tuning"), FlashinferMoeTactics::Shapes{
          {c.hidden_size}, {c.num_experts, 2*c.intermediate_size_per_partition, c.hidden_size/2},
          {0}, {c.num_experts, c.hidden_size, c.intermediate_size_per_partition/2}, {0}},
      std::vector<std::string>{"torch.bfloat16", "torch.uint8", "torch.bfloat16",
          std::to_string(c.top_k), std::to_string(p.tp_size), "1", "1",
          "False", "False", "True", "False", "False", "False",
          p.pdl ? "True" : "False", "3", "False", "False"});
  if (c.swiglu_limit)
    p.limit = at::full({c.num_experts}, *c.swiglu_limit,
                      p.weights.w13.options().dtype(at::kFloat));
  MoeRunnerFunctions f;
  f.fused = [&p](const StandardDispatchOutput& in, const MoeQuantInfo& q,
                 const MoeRunnerConfig& config) {
    return p.forward(in, dynamic_cast<const Impl::QuantInfo&>(q), config);
  };
  p.runner = std::make_unique<MoeRunner>("flashinfer_mxfp4", c, std::move(f));
}

void Mxfp4FlashinferCutlassMoEMethod::process_weights_after_loading(FusedMoE& layer) {
  auto& p = *impl_;
  c10::cuda::CUDAGuard guard(p.weights.w13.device());
  tvm_bridge::StreamScope stream(p.weights.w13.device());
  auto interleave = p.kernels.tvm_function(
      "fused_moe_mxfp4", "interleave_moe_weights_for_sm90_mixed_gemm");
  auto pack = [&](const at::Tensor& source) {
    auto in = source.contiguous(), out = at::empty_like(in);
    tvm_bridge::DlView a(in), b(out);
    tvm::ffi::Function::InvokeExternC(nullptr, interleave, a.view(), b.view(), int64_t{1});
    return out;
  };
  auto swap = [](const at::Tensor& x) {
    auto halves = x.chunk(2, 1);
    return at::cat({halves[1], halves[0]}, 1);
  };
  layer.w13_weight = pack(swap(p.weights.w13));
  layer.w2_weight = pack(p.weights.w2);
  layer.w13_weight_scale = interleave_mxfp4_scales(swap(p.weights.s13.view(at::kByte))
                                                   .view(at::kFloat8_e8m0fnu));
  layer.w2_weight_scale = interleave_mxfp4_scales(p.weights.s2);
  p.weights = {};
}
StandardCombineInput Mxfp4FlashinferCutlassMoEMethod::apply(
    FusedMoE& layer, const StandardDispatchOutput& input) {
  Impl::QuantInfo q;
  q.w13 = layer.w13_weight;
  q.w2 = layer.w2_weight;
  q.s13 = layer.w13_weight_scale;
  q.s2 = layer.w2_weight_scale;
  return impl_->runner->run(input, q);
}
} // namespace qvac_grid
