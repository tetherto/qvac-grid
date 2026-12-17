#include "qvac_grid/layers/hyperconnection/mhc.h"
#include <iostream>
#include <stdexcept>
using namespace qvac_grid;
namespace {
void check(bool value) { if (!value) throw std::runtime_error("mHC dispatch mismatch"); }
class Trace final : public MhcKernels {
 public:
  mutable std::string calls;
  mutable std::int64_t blocks{}, splits{};
  mutable at::Tensor seen_fn, seen_scale, seen_base, seen_norm;
  MhcPreOutput pre(const at::Tensor& r, const at::Tensor& fn,
      const at::Tensor& scale, const at::Tensor& base, const at::Tensor& norm,
      std::int64_t n, const MhcParams& p) const override {
    calls += norm.defined() ? "P" : "p"; splits = n;
    seen_fn = fn; seen_scale = scale; seen_base = base; seen_norm = norm;
    check(p.hc_eps == 1e-6 && p.post_mult_value == 2 && p.sinkhorn_iters == 20);
    return {r.select(1, 0), at::ones({r.size(0), p.hc_mult}),
            at::ones({r.size(0), p.hc_mult, p.hc_mult})};
  }
  at::Tensor norm(const at::Tensor& x, const at::Tensor& w, double e) const override {
    calls += "N"; seen_norm = w; check(e == 1e-6); return x;
  }
  at::Tensor post(const at::Tensor& x, const at::Tensor& r, const at::Tensor& s,
      const at::Tensor& c, const MhcParams& p, std::int64_t b) const override {
    calls += "O"; blocks = b;
    check(x.sizes() == at::IntArrayRef({r.size(0), p.hidden_size}));
    check(s.size(1) == p.hc_mult && c.size(2) == p.hc_mult);
    return r;
  }
  MhcBoundaryOutput fused(const at::Tensor& x, const at::Tensor& r,
      const at::Tensor& post, const at::Tensor& combine, const at::Tensor& fn,
      const at::Tensor& scale, const at::Tensor& base, const at::Tensor& norm,
      const MhcParams& p) const override {
    calls += "F"; seen_fn = fn; seen_scale = scale; seen_base = base; seen_norm = norm;
    check(p.hidden_size == x.size(1));
    return {r, {x, post, combine}};
  }
};
}
int main(int argc, char** argv) {
  try {
    // Machine-readable replay for the Python split-count differential.
    if (argc == 4) {
      auto n=std::stoll(argv[1]), h=std::stoll(argv[2]), sm=std::stoll(argv[3]);
      for (auto t : mhc_pre_token_count_representatives(n,h,sm))
        std::cout << t << ':' << mhc_pre_num_splits(t,h,sm) << '\n';
      return 0;
    }
    int cases = 0;
    for (auto h : {64, 1536, 4096}) for (auto hc : {2,4}) {
      auto backend = std::make_shared<Trace>();
      auto fn = at::zeros({(2+hc)*hc, hc*h});
      auto scale = at::ones({3}), base = at::zeros({(2+hc)*hc});
      auto norm = at::ones({h}, at::kBFloat16);
      MHC module(fn, scale, base, {hc,h,1e-6,1e-6,2,20},78,backend);
      for (auto n : {1,2,32,33,64,256,257}) {
        auto r = at::ones({n,hc,h},at::kBFloat16);
        backend->calls.clear(); auto out = module.pre(r,norm);
        check(backend->calls == "P" && backend->seen_fn.is_same(fn) &&
              backend->seen_scale.is_same(scale) && backend->seen_base.is_same(base) &&
              backend->seen_norm.is_same(norm));
        check(at::equal(out.layer_input,r.select(1,0)));
        backend->calls.clear(); auto unfused = module.pre_then_norm(r,norm);
        check(backend->calls == "pN" && at::equal(out.layer_input,unfused.layer_input));
        // The boundary post and the standalone hc_post share mhc_post's
        // hidden split (bit-identical to one CTA per token).
        auto expected = n > 256 ? 1 : (h == 4096 ? 4 : h == 1536 ? 3 : 1);
        backend->calls.clear(); backend->blocks = -1;
        auto boundary = module.fused_post_pre(out.layer_input,r,out.post,out.combine,norm);
        check(backend->calls == (n <= 32 ? "F" : "OP") && at::equal(boundary.residual,r));
        check(n <= 32 || backend->blocks == expected);
        backend->calls.clear(); (void)module.post(out.layer_input,r,out.post,out.combine);
        check(backend->calls == "O" && backend->blocks == expected);
        backend->calls.clear(); (void)module.hc_post(out.layer_input,r,out.post,out.combine);
        check(backend->calls == "O" && backend->blocks == expected);
        ++cases;
      }
      backend->calls.clear(); module.prewarm_post();
      check(backend->calls == "OO" && backend->blocks == 1);
      backend->calls.clear(); auto count = module.prewarm_pre(129,norm);
      check(backend->calls == std::string(count,'P'));
      bool rejected=false;
      try { (void)module.pre(at::ones({1,hc,h}),norm); } catch(const std::invalid_argument&) {rejected=true;}
      check(rejected);
    }
    std::cout << "PASS " << cases << " mHC dispatch cases; CPU kernel doubles, not GPU numerics\n";
    return 0;
  } catch(const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
