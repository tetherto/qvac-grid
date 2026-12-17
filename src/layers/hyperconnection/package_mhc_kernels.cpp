#include "qvac_grid/layers/hyperconnection/package_mhc_kernels.h"
#include "qvac_grid/kernels/deep_gemm_aot.h"
#include "qvac_grid/entrypoints/http_json.h"
#include "qvac_grid/layers/norm/rms_norm.h"
#include "qvac_grid/kernels/tilelang_runtime.h"
#include "qvac_grid/kernels/tvm_ffi_bridge.h"
#include <tvm/ffi/extra/module.h>
#include <map>

namespace qvac_grid {
namespace {
struct Module {
  tvm::ffi::Module library;
  tvm::ffi::Function function;
  static tvm::ffi::Module load(const CompiledTileLangModule& compiled) {
    (void)load_tilelang_tvm_runtime(compiled.tvm_runtime);
    return tvm::ffi::Module::LoadFromFile(compiled.library);
  }
  Module(const CompiledTileLangModule& compiled, const std::string& name)
      : library(load(compiled)), function(library->GetFunction(name,true).value()) {}
};
class Kernels final : public MhcKernels {
 public:
  explicit Kernels(const PackageKernels& package) : package_(package), gemm_(package) {}
  MhcPreOutput pre(const at::Tensor& r, const at::Tensor& fn, const at::Tensor& scale,
      const at::Tensor& base, const at::Tensor& norm, int64_t splits,
      const MhcParams& p) const override {
    if (!r.size(0)) return {at::empty({0,p.hidden_size},r.options()),
        at::empty({0,p.hc_mult},scale.options()), at::empty({0,p.hc_mult,p.hc_mult},scale.options())};
    auto partials = gemm_.hc_prenorm(r.flatten(1), fn, splits);
    return mix(partials.dot, partials.square_sum, r, scale, base, norm, splits, p);
  }
  // RMSNorm after the mix without a fused norm (boundaries without mHC
  // fusions, e.g. the DSpark draft stages).
  at::Tensor norm(const at::Tensor& x, const at::Tensor& w, double eps) const override {
    return rms_norm(package_, x, w, eps);
  }
  at::Tensor post(const at::Tensor& x, const at::Tensor& r, const at::Tensor& post,
      const at::Tensor& combine, const MhcParams& p, int64_t blocks) const override {
    auto out = at::empty_like(r);
    post_into(x, r, post, combine, p, blocks, out);
    return out;
  }
  void post_into(const at::Tensor& x, const at::Tensor& r, const at::Tensor& post,
      const at::Tensor& combine, const MhcParams& p, int64_t blocks,
      const at::Tensor& out) const override {
    if (out.sizes() != r.sizes() || !out.is_contiguous() || out.scalar_type() != r.scalar_type() ||
        out.device() != r.device())
      throw std::invalid_argument("mHC post output must be a contiguous tensor shaped like the residual");
    if (!r.size(0)) return;
    auto& op = module("mhc_post_tilelang", 5, {integer(p.hc_mult),integer(p.hidden_size)},
        {{"n_thr",integer(128)},{"h_blk",integer(1024)},{"num_h_blocks",integer(blocks)}});
    tvm_bridge::StreamScope stream(r.device());
    tvm_bridge::DlView c(combine), residual(r), s(post), branch(x), output(out);
    op.function(c.view(),residual.view(),s.view(),branch.view(),output.view());
  }
  MhcBoundaryOutput fused(const at::Tensor& x, const at::Tensor& r,
      const at::Tensor& post, const at::Tensor& combine, const at::Tensor& fn,
      const at::Tensor& scale, const at::Tensor& base, const at::Tensor& norm,
      const MhcParams& p) const override {
    if (r.size(0) < 1 || r.size(0) > 32)
      throw std::invalid_argument("package mHC FMA boundary requires 1..32 tokens");
    // mhc_fused_post_pre: wider hidden states use four splits even at M<8.
    const int64_t tile = r.size(0) < 8 ? 2 : 3;
    const int64_t splits = r.size(0) < 8 && p.hidden_size <= 4096 ? 8 : 4;
    const int64_t width = (2+p.hc_mult)*p.hc_mult;
    auto partial = at::empty({splits,r.size(0),width},scale.options());
    auto square = at::empty({splits,r.size(0)},scale.options());
    auto current = at::empty_like(r);
    auto& op = module("mhc_fused_post_pre_fma_tilelang", 8,
        {integer(p.hc_mult),integer(p.hidden_size),integer(width)},
        {{"tile_mix_outputs",integer(tile)},{"split_k",integer(splits)}});
    tvm_bridge::StreamScope stream(r.device());
    tvm_bridge::DlView c(combine), residual(r), s(post), branch(x),
        f(fn.view({width,p.hc_mult,p.hidden_size})), mul(partial), sq(square), out(current);
    op.function(c.view(),residual.view(),s.view(),branch.view(),f.view(),mul.view(),sq.view(),out.view());
    return {current,mix(partial,square,current,scale,base,norm,splits,p)};
  }
 private:
  static json::Value integer(int64_t i) { return json::Value(i); }
  Module& module(const std::string& name, int64_t tensors, json::Value::Array args,
      json::Value::Object kwargs) const {
    auto key = http_json::serialize_json(json::Value(json::Value::Object{
        {"module",json::Value(std::string("qvac_grid_triton_kernels.kernels.ops.layernorm.mhc"))},
        {"function",json::Value(name)},{"tensor_args",integer(tensors)},
        {"args",json::Value(std::move(args))},{"kwargs",json::Value(std::move(kwargs))}}));
    auto it = modules_.find(key);
    if (it == modules_.end())
      it = modules_.emplace(key,std::make_unique<Module>(package_.tilelang_module(key),name)).first;
    return *it->second;
  }
  MhcPreOutput mix(const at::Tensor& mul, const at::Tensor& sq, const at::Tensor& r,
      const at::Tensor& scale, const at::Tensor& base, const at::Tensor& norm,
      int64_t splits, const MhcParams& p) const {
    // mhc_pre_big_fuse_with_norm_tilelang with the fused output norm, else
    // mhc_pre_big_fuse_tilelang (same arguments less the norm weight and its
    // eps).
    const bool with_norm = norm.defined();
    json::Value::Array args{integer(p.hidden_size),json::Value(p.rms_norm_eps),json::Value(p.hc_eps),
        json::Value(p.hc_eps),json::Value(p.post_mult_value),integer(p.sinkhorn_iters)};
    if (with_norm) args.push_back(json::Value(p.rms_norm_eps));
    auto& op = module(with_norm ? "mhc_pre_big_fuse_with_norm_tilelang" : "mhc_pre_big_fuse_tilelang",
        with_norm ? 9 : 8, std::move(args),
        {{"n_splits",integer(splits)},{"hc_mult",integer(p.hc_mult)},
         {"gemm_last_dim",integer((2+p.hc_mult)*p.hc_mult)}});
    auto post = at::empty({r.size(0),p.hc_mult},scale.options());
    auto combine = at::empty({r.size(0),p.hc_mult*p.hc_mult},scale.options());
    auto input = at::empty({r.size(0),p.hidden_size},r.options());
    tvm_bridge::StreamScope stream(r.device());
    tvm_bridge::DlView a(mul), b(sq), c(scale), d(base), e(r), f(post), g(combine), h(input);
    if (with_norm) {
      tvm_bridge::DlView n(norm);
      op.function(a.view(),b.view(),c.view(),d.view(),e.view(),f.view(),g.view(),h.view(),n.view());
    } else {
      op.function(a.view(),b.view(),c.view(),d.view(),e.view(),f.view(),g.view(),h.view());
    }
    return {input,post,combine.view({r.size(0),p.hc_mult,p.hc_mult})};
  }
  const PackageKernels& package_;
  mutable DeepGemmAot gemm_;
  mutable std::map<std::string,std::unique_ptr<Module>> modules_;
};
}  // namespace
std::shared_ptr<const MhcKernels> make_package_mhc_kernels(const PackageKernels& package) {
  return std::make_shared<Kernels>(package);
}
}  // namespace qvac_grid
