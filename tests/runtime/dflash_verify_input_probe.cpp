#include "qvac_grid/speculative/dflash_info.h"
#include "qvac_grid/utils/json.h"
#include <ATen/Parallel.h>
#include <iostream>
using namespace qvac_grid;
using V = json::Value;
namespace {
struct Backend : AttentionBackend {};
struct Plan : PagedAttentionPlan {
  using PagedAttentionPlan::PagedAttentionPlan;
  void plan(const at::Tensor&, const at::Tensor&, const at::Tensor&, std::int64_t, ForwardMode,
            std::optional<std::int64_t>) override {}
  void bind_wrapper(FullAttentionBatch&) const override {}
};
V vector(const std::vector<std::int64_t>& xs) { V::Array a; for(auto x:xs)a.emplace_back(x);return V(a); }
V tensor(const at::Tensor& t) {
  if (!t.defined()) return {};
  const auto h = t.to(at::kCPU, at::kLong).contiguous().flatten();
  V::Array a; for(std::int64_t i=0;i<h.numel();++i)a.emplace_back(h.const_data_ptr<std::int64_t>()[i]);
  return V(a);
}
void write(const V& v) {
  if(v.is_null())std::cout<<"null";
  else if(v.is_boolean())std::cout<<(v.boolean()?"true":"false");
  else if(v.is_number())std::cout<<v.integer();
  else if(v.is_string())std::cout<<json::quote_string(v.string());
  else { std::cout<<'[';bool comma=false;for(const auto& x:v.array()){if(comma)std::cout<<',';comma=true;write(x);}std::cout<<']'; }
}
}
int main() {
  at::set_num_threads(1);
  for(std::string line;std::getline(std::cin,line);) try {
    auto c=json::parse(line); const at::Device device(c.at("device").string());
    auto n=c.at("n").integer(), width=c.at("width").integer(), host=c.at("host").integer();
    const bool idle=c.at("idle").boolean(), tracking=c.at("tracking").boolean();
    const auto opts=at::TensorOptions().device(device).dtype(at::kLong);
    ForwardBatch original; original.batch_size=n;original.device=device;
    original.forward_mode=idle?ForwardMode::IDLE:ForwardMode::DECODE;
    original.seq_lens=at::arange(n,opts)+3; original.req_pool_indices=at::arange(n,opts)*2;
    original.input_ids=at::full({n},-1,opts);original.out_cache_loc=at::arange(n*width,opts)+7;
    original.seq_lens_sum=1234;original.return_hidden_states_before_norm=true;
    original.capture_hidden_mode=CaptureHiddenMode::LAST;
    original.forward_metadata_ready=true;
    original.mamba_track_mask=at::ones({n},opts.dtype(at::kBool));
    original.mamba_track_seqlens=at::full({n},64,opts);
    for(std::int64_t i=0;host==0 && i<n;++i)original.seq_lens_cpu.push_back(i+3);
    at::Tensor reserved;
    std::optional<std::int64_t> sum;
    if(host!=2) { reserved=at::arange(n,at::kInt)+100;sum=reserved.sum().item<std::int64_t>(); }
    auto bounded=dflash_verify_host_bounds(original,width,reserved,sum);
    auto ids=at::arange(n*width,opts)+11, positions=at::arange(n*width,opts)+3;
    if(c.at("strided").boolean()) { ids=at::stack({ids,ids},1).select(1,0); positions=at::stack({positions,positions},1).select(1,0); }
    DFlashVerifyInput input(ids,positions,width);
    input.capture_hidden_mode=c.at("full").boolean()?CaptureHiddenMode::FULL:CaptureHiddenMode::LAST;
    Backend backend;backend.needs_cpu_seq_lens=c.at("host_backend").boolean();
    auto plan=std::make_shared<Plan>(backend);
    std::int64_t calls=0;
    auto result=input.prepare_forward_batch(bounded,plan,[&](ForwardBatch& b) {
      ++calls;if(tracking) { b.mamba_track_indices=b.req_pool_indices+9;
        b.mamba_track_mask=at::Tensor{};b.mamba_track_seqlens=at::Tensor{}; }
    });
    auto spec=std::dynamic_pointer_cast<DFlashVerifyInput>(result.spec_info);
    TORCH_CHECK(spec && spec->plan==plan && !result.forward_metadata_ready &&
        result.seq_lens.is_same(original.seq_lens) && result.input_ids.is_same(ids) &&
        result.positions.is_same(positions) && result.out_cache_loc.is_same(original.out_cache_loc),"ownership changed");
    V::Array output{V(is_idle(result.forward_mode)),V(result.capture_hidden_mode==CaptureHiddenMode::FULL),
      V(result.return_hidden_states_before_norm),V(calls),V(spec->num_tokens_per_req),
      V(spec->num_tokens_for_logprob_per_req),V(spec->topk),tensor(result.input_ids),tensor(result.positions),
      tensor(result.seq_lens),vector(result.seq_lens_cpu),V(result.seq_lens_sum),
      tensor(result.mamba_track_indices),tensor(result.mamba_track_mask),tensor(result.mamba_track_seqlens),
      vector(original.seq_lens_cpu),V(original.seq_lens_sum),tensor(spec->qo),tensor(spec->kv_lens),tensor(spec->kv)};
    write(V(output));std::cout<<'\n';
  } catch(const std::exception& e) {std::cerr<<e.what()<<'\n';return 1;}
}
