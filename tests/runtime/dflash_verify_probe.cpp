#include "qvac_grid/speculative/dflash_verify.h"
#include "qvac_grid/sampling/sampling_batch_info.h"
#include "qvac_grid/model_executor/constrained_decoding.h"
#include "qvac_grid/utils/json.h"
#include <ATen/Parallel.h>
#include <ATen/cuda/CUDAGraph.h>
#include <c10/cuda/CUDAGuard.h>
#include <iostream>

using namespace qvac_grid;
using V = json::Value;
namespace {
void write(const V& v) {
  if (v.is_null()) std::cout << "null";
  else if (v.is_boolean()) std::cout << (v.boolean() ? "true" : "false");
  else if (v.is_number()) std::cout << v.integer();
  else if (v.is_string()) std::cout << json::quote_string(v.string());
  else { std::cout << '['; bool comma = false; for (const auto& x : v.array()) {
    if (comma) std::cout << ','; comma = true; write(x); } std::cout << ']'; }
}
V snapshot(const at::Tensor& t) {
  auto host = t.to(at::kCPU).contiguous();
  const auto* bytes = static_cast<const unsigned char*>(host.const_data_ptr());
  std::string hex; const char* digits = "0123456789abcdef";
  for (std::size_t i = 0; i < host.nbytes(); ++i) { hex += digits[bytes[i] >> 4]; hex += digits[bytes[i] & 15]; }
  V::Array shape; for (auto n : t.sizes()) shape.emplace_back(n);
  return V(V::Array{V(shape), V(hex)});
}
std::vector<at::Tensor> tensors(const DFlashChainVerifyBuffers& b) {
  return {b.retrieve_index,b.retrieve_next_token,b.retrieve_next_sibling,b.predicts,b.accept_index,b.accept_token_num};
}
at::ScalarType dtype(const std::string& s) {
  return s == "float32" ? at::kFloat : s == "float16" ? at::kHalf : at::kBFloat16;
}
V grammar_masks(const V& c, at::Device device) {
  struct Grammar final : TokenConstraint {
    std::int64_t next = 0, end = 0, reject = -1;
    bool completed() const override { return next >= end; }
    bool terminated() const override { return completed(); }
    void accept(std::uint32_t token) override {
      if (!accept_speculative(token)) throw std::runtime_error("rejected");
    }
    bool accept_speculative(std::uint32_t token) override {
      if (token == reject) return false;
      ++next; return true;
    }
    void rollback_speculative(std::uint32_t count) override { next -= count; }
    void fill_bitmask_cpu(at::Tensor& row) override {
      row.zero_();
      for (const auto token : {next, next + 1})
        row.data_ptr<std::int32_t>()[token / 32] |=
            static_cast<std::int32_t>(1U << (token % 32));
    }
  };
  const auto bs = c.at("bs").integer(), width = c.at("width").integer();
  std::vector<std::int64_t> tokens;
  for (const auto& value : c.at("tokens").array()) tokens.push_back(value.integer());
  auto candidates = at::tensor(tokens, at::kLong).view({bs, width});
  std::vector<Grammar> owned(bs);
  std::vector<TokenConstraint*> rows(bs);
  for (std::int64_t row = 0; row < bs; ++row) {
    auto& g = owned[row]; g.next = 30 + row % 3; g.end = g.next + 3;
    const auto kind = c.at("grammars").array()[row].integer();
    if (kind == 2) g.end = g.next;
    if (kind == 3) g.reject = g.next + 1;
    rows[row] = kind == 0 ? nullptr : &g;
  }
  auto mask = build_speculative_chain_grammar_mask(candidates, rows, 65, device);
  V::Array states;
  for (const auto& g : owned) states.emplace_back(g.next);
  return V(V::Array{mask.defined() ? snapshot(mask) : V(), V(states)});
}
V adjustments(const V& c, at::Device device) {
  const auto bs=c.at("bs").integer(), width=c.at("width").integer(), vocab=c.at("vocab").integer();
  const auto rows=c.at("rows").integer();
  const auto options=at::TensorOptions().device(device).dtype(at::kFloat);
  auto storage=(at::arange(rows*vocab,options).remainder(19)-9).div(7).to(dtype(c.at("dtype").string()));
  auto logits=storage.reshape({rows,vocab});
  if(c.at("strided").boolean()) logits=at::stack({logits,logits},-1).select(-1,0);
  if(c.at("dim").integer()!=2) logits=logits.flatten();
  auto before=logits.clone();
  const auto field_device=c.at("host_fields").boolean()?at::Device(at::kCPU):device;
  auto fields=(at::arange(bs*vocab,options.device(field_device)).remainder(7)-3).reshape({bs,vocab})/13;
  fields=fields.to(dtype(c.at("field_dtype").string()));
  DFlashVerifySamplingInfo info;
  info.batch_size=bs;
  if(c.at("linear").boolean()) info.acc_linear_penalties=fields;
  if(c.at("bias").boolean()) info.logit_bias=fields+0.7;
  info.penalizer_required=c.at("penalizer").boolean();
  info.has_grammar_mask=c.at("grammar").boolean();
  V::Array calls;
  if(c.at("custom").boolean()) info.custom_logit_processor=[&](at::Tensor& x,std::int64_t repeat) {
    calls.emplace_back(repeat); x.mul_(0.75).add_(0.3);
    if(c.at("throw_custom").boolean()) throw std::runtime_error("processor failure");
  };
  info.apply_logits_bias=[&](at::Tensor& x, bool has_grammar_mask) {
    calls.emplace_back(std::int64_t{-1});
    // Record the sampling boundary separately; its output combines the
    // snapshot's additive/scaling penalties, optional mask, then logit bias.
    if(c.at("additive").boolean()) x.add_(fields.to(device,at::kFloat));
    if(c.at("scaling").boolean()) x.copy_(at::where(x<0,x*1.75,x/1.75));
    if(c.at("penalizer").boolean()) x.sub_(0.25);
    if(has_grammar_mask && vocab) x.select(1,vocab-1).fill_(-INFINITY);
    if(info.logit_bias.defined()) x.add_(info.logit_bias.to(device,at::kFloat));
  };
  bool ok=true;
  std::optional<SamplingBatchInfo> sampling_snapshot;
  ResolvedSamplingParameters snapshot_params; snapshot_params.top_k = 1;
  if (c.at("kind").string() == "snapshot") {
    std::vector<SamplingRow> sampling_rows(bs);
    for (auto& row : sampling_rows) row.params = &snapshot_params;
    sampling_snapshot.emplace(sampling_rows, vocab, device, nullptr, false);
    sampling_snapshot->logit_bias = info.logit_bias;
    if (c.at("additive").boolean()) sampling_snapshot->penalties.frequency = fields;
    if (c.at("scaling").boolean()) sampling_snapshot->penalties.scaling = fields;
    info = dflash_verify_sampling_snapshot(*sampling_snapshot);
    TORCH_CHECK(!info.acc_linear_penalties.defined() && !info.penalizer_required &&
        !info.has_grammar_mask && !info.apply_logits_bias,
        "scheduler snapshot reintroduced live penalties or a stale grammar mask");
    if (info.logit_bias.defined()) TORCH_CHECK(info.logit_bias.is_same(sampling_snapshot->logit_bias),
        "sampling snapshot copied logit bias");
  }
  const auto run=[&] { apply_dflash_verify_logits_adjustments(logits,c.at("none").boolean()?nullptr:&info,width); };
  try {run();} catch(const std::exception&) {ok=false;}
  const auto expected=logits.clone();
  const auto eager_calls=calls;
  if(ok && c.at("graph").boolean()) {
    C10_CUDA_CHECK(cudaDeviceSynchronize());
    auto stream=c10::cuda::getStreamFromPool(); c10::cuda::CUDAStreamGuard guard(stream);
    logits.copy_(before); run(); logits.copy_(before);
    at::cuda::CUDAGraph graph;
    graph.capture_begin(); run(); graph.capture_end();
    for(int i=0;i<2;++i) {
      logits.copy_(before); graph.replay();
      TORCH_CHECK(at::equal(logits,expected),"verify graph differs from eager");
    }
  }
  return V(V::Array{V(ok),snapshot(logits),V(eager_calls)});
}
V chains(const V& c,at::Device device) {
  V::Array result;
  std::map<std::int64_t,std::vector<at::Tensor>> previous;
  for(const auto& op:c.at("ops").array()) {
    const auto bs=op.at("bs").integer(), width=op.at("width").integer();
    try {
      auto values=tensors(get_or_create_dflash_chain_verify_buffers(bs,width,device));
      V::Array snapshots,aliases;
      for(std::size_t i=0;i<values.size();++i) {
        snapshots.push_back(snapshot(values[i]));
        const auto& old=previous[width];
        aliases.emplace_back(!old.empty() && old[i].storage().is_alias_of(values[i].storage()));
      }
      // Accept kernels may overwrite these; cache reuse must preserve them.
      for(std::size_t i=3;i<values.size();++i) values[i].fill_(op.at("fill").integer()+i);
      previous[width]=values;
      result.emplace_back(V::Array{V(true),V(snapshots),V(aliases)});
    } catch(const std::exception&) {result.emplace_back(V::Array{V(false)});}
  }
  return V(result);
}
V selector_accept(const V& c, at::Device device) {
  V::Array results;
  at::Tensor buffer;
  for (const auto& op : c.at("ops").array()) {
    const auto bs=op.at("bs").integer(), block=op.at("block").integer();
    const auto vocab=op.at("vocab").integer(), k=op.at("k").integer();
    const auto offset=op.at("offset").integer();
    auto opts=at::TensorOptions().device(device);
    auto ids=(at::arange(bs*(block-1)*k,opts.dtype(at::kLong))+offset)
        .remainder(vocab).view({bs,block-1,k});
    auto q=(at::arange(ids.numel(),opts.dtype(at::kFloat)).remainder(13)/16)
        .view(ids.sizes()).to(dtype(op.at("dtype").string()));
    if(op.at("strided").boolean()) {
      ids=at::stack({ids,ids},-1).select(-1,0);
      q=at::stack({q,q},-1).select(-1,0);
    }
    auto candidates=at::zeros({bs,block},opts.dtype(at::kLong));
    auto logits=at::zeros({bs*block,vocab},opts.dtype(at::kFloat));
    auto previous=buffer;
    at::Tensor seen,lengths,bonus;
    int calls=0;
    const auto callback=[&](const at::Tensor& x,const at::Tensor& l,const at::Tensor& dense) {
      TORCH_CHECK(x.is_same(candidates) && l.is_same(logits),"acceptance inputs changed");
      ++calls; seen=dense.clone();
      if(op.at("throw").boolean()) throw std::runtime_error("acceptance failure");
      return std::pair{at::arange(bs,opts.dtype(at::kLong)).remainder(block),
                       at::arange(bs,opts.dtype(at::kInt))+offset};
    };
    const auto run=[&] {
      std::tie(lengths,bonus)=dflash_selector_sampling_accept(buffer,candidates,logits,ids,q,callback);
    };
    bool ok=true;
    try {run();} catch(const std::exception&) {ok=false;}
    const auto eager_calls=calls;
    const auto eager_seen=seen.clone();
    const auto eager_lengths=lengths, eager_bonus=bonus;
    if(ok && c.at("graph").boolean()) {
      C10_CUDA_CHECK(cudaDeviceSynchronize());
      auto stream=c10::cuda::getStreamFromPool(); c10::cuda::CUDAStreamGuard guard(stream);
      run(); at::cuda::CUDAGraph graph; graph.capture_begin(); run(); graph.capture_end();
      const auto captured_seen=seen;
      for(int i=0;i<2;++i) {
        graph.replay();
        TORCH_CHECK(at::equal(captured_seen,eager_seen) && at::equal(lengths,eager_lengths) &&
            at::equal(bonus,eager_bonus) && buffer.count_nonzero().item<std::int64_t>()==0,
            "selector acceptance graph differs");
      }
    }
    V::Array row{V(ok),V(static_cast<std::int64_t>(eager_calls)),snapshot(eager_seen),snapshot(buffer),
      V(previous.defined() && previous.storage().is_alias_of(buffer.storage()))};
    if(ok) {row.push_back(snapshot(eager_lengths));row.push_back(snapshot(eager_bonus));}
    results.emplace_back(row);
    // Graph sampler outputs are overwritten by the next proposal. Cleanup
    // must have used the old IDs already, not retained them for a later call.
    ids.fill_((offset+7)%vocab);
  }
  return V(results);
}
}
int main() {
  at::set_num_threads(1);
  try {
    std::string line;
    while(std::getline(std::cin,line)) {
      auto c=json::parse(line); at::Device device(c.at("device").string());
      const auto kind=c.at("kind").string();
      write(kind=="grammar"?grammar_masks(c,device):kind=="chain"?chains(c,device):kind=="selector"?selector_accept(c,device):adjustments(c,device));
      std::cout << '\n';
    }
  } catch(const std::exception& e) {std::cerr<<e.what()<<'\n';return 1;}
}
