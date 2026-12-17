#include "qvac_grid/speculative/dflash_info_v2.h"
#include "qvac_grid/utils/json.h"
#include "qvac_grid/scheduler/scheduler.h"
#include "qvac_grid/mem_cache/hybrid_prefix_cache.h"
#include <ATen/Parallel.h>
#include <iostream>
using namespace qvac_grid;
using V = json::Value;
namespace {
V value(std::int64_t x) { return V(x); }
V value(std::optional<std::int64_t> x) { return x ? V(*x) : V(); }
V values(at::IntArrayRef xs) { V::Array out; for (auto x : xs) out.emplace_back(x); return V(out); }
std::vector<std::int64_t> vector(const V& v) {
  std::vector<std::int64_t> out; for (const auto& x : v.array()) out.push_back(x.integer()); return out;
}
at::Tensor tensor(const V& v, at::Device device, at::ScalarType dtype = at::kLong) {
  return v.is_null() ? at::Tensor{} : at::tensor(vector(v), at::kLong).to(device, dtype);
}
std::string dtype_name(at::ScalarType t) {
  if (t == at::kFloat) return "float32";
  if (t == at::kHalf) return "float16";
  if (t == at::kInt) return "int32";
  if (t == at::kLong) return "int64";
  throw std::logic_error("unexpected dtype");
}
V descriptor(const at::Tensor& t) {
  if (!t.defined()) return V();
  return V(V::Array{V(dtype_name(t.scalar_type())), values(t.sizes()), V(t.device().str()), V(t.is_pinned())});
}
V snapshot(const at::Tensor& t) {
  if (!t.defined()) return V();
  const auto cpu = t.flatten().to(at::kCPU, at::kLong).contiguous();
  V::Array data; for (int64_t i = 0; i < cpu.numel(); ++i) data.emplace_back(cpu.data_ptr<int64_t>()[i]);
  return V(V::Array{descriptor(t), V(data)});
}
std::vector<at::Tensor> buffers(const DFlashDraftInputV2& s) {
  return {s.prepare_batch_seq_lens_cpu_buf, s.prepare_cur_kv_lens_cpu_buf,
    s.prepare_nxt_kv_lens_cpu_buf, s.prepare_cur_kv_lens_gpu_buf, s.prepare_nxt_kv_lens_gpu_buf};
}
V snapshot(const DFlashDraftInputV2& s) {
  V::Array fields, scratch;
  for (const auto& t : {s.topk_p, s.topk_index, s.bonus_tokens, s.new_seq_lens, s.hidden_states,
                       s.nxt_kv_lens_cpu, s.future_indices}) fields.push_back(snapshot(t));
  for (const auto& t : buffers(s)) scratch.push_back(descriptor(t));
  return V(V::Array{V(fields), V(V::Array{value(s.max_top_k),value(s.uniform_top_k_value),value(s.nxt_kv_lens_sum),
    value(s.verify_token_budget),value(s.num_tokens_per_req),value(s.num_tokens_for_logprob_per_req)}),V(scratch)});
}
V preparation_snapshot(const ScheduleBatch& b) {
  V::Array cleared;
  for (bool absent : {!b.mamba_track_seqlens, !b.input_embeds, !b.replace_embeds,
      !b.replace_positions, !b.mamba_cow_src_indices, !b.mamba_cow_dst_indices,
      !b.mamba_clear_indices, !b.mamba_track_mask}) cleared.emplace_back(absent);
  return V(V::Array{V(b.forward_mode == ForwardMode::DECODE), V(cleared),
      values(b.input_ids), values(b.seq_lens), value(b.seq_lens_sum),
      values(*b.mamba_track_indices), values(*b.positions),
      value(static_cast<std::int64_t>(b.reqs.size()))});
}
struct RecordingPrepareInput : SpecInput {
  V::Array calls;
  bool fail = false;
  SpecDecodePreparedLengths prepare_for_decode(ScheduleBatch& b,
      const SpecDecodePreparation&) override {
    calls.push_back(preparation_snapshot(b));
    if (fail) throw std::runtime_error("prepare failure");
    b.seq_lens = {101}; b.seq_lens_sum = 101;
    return {};
  }
};
V schedule_prepare(const V& op) {
  HybridPrefixCacheConfig config;
  config.kv_slots = 16; config.enable_radix = false;
  HybridPrefixCache cache(config, {[](auto, auto) {}, [](auto) {}});
  const std::vector<HybridCacheRequest*> rows;
  SpecDecodePreparation services{cache, rows, {}, {}};
  auto input = std::make_shared<RecordingPrepareInput>();
  input->fail = op.at("fail").boolean();
  ScheduleBatch b;
  b.spec_info = op.at("has_input").boolean() ? input : nullptr;
  b.forward_mode = ForwardMode::EXTEND;
  b.input_ids = {17}; b.seq_lens = {19}; b.seq_lens_sum = 19;
  b.mamba_track_indices = std::vector<std::int64_t>{23};
  b.positions = std::vector<std::int64_t>{29};
  for (std::int64_t i = 0; i < op.at("n").integer(); ++i)
    b.reqs.push_back(std::make_shared<Req>());
  V::Array results;
  for (int iteration = 0; iteration < 2; ++iteration) {
    const auto bits = op.at("bits").integer();
    const auto set = [&](int bit) { return (bits & (1 << bit)) != 0; };
    if (set(0)) b.mamba_track_seqlens = std::vector<std::int64_t>{31};
    if (set(1)) b.input_embeds = std::make_shared<at::Tensor>();
    if (set(2)) b.replace_embeds = std::make_shared<at::Tensor>();
    if (set(3)) b.replace_positions = std::make_shared<at::Tensor>();
    if (set(4)) b.mamba_cow_src_indices = std::vector<std::int64_t>{37};
    if (set(5)) b.mamba_cow_dst_indices = std::vector<std::int64_t>{41};
    if (set(6)) b.mamba_clear_indices = std::vector<std::int64_t>{43};
    if (set(7)) b.mamba_track_mask = std::vector<bool>{true};
    bool failed = false;
    try { b.prepare_for_spec_decode(services); }
    catch (const std::exception&) { failed = true; }
    results.emplace_back(V::Array{V(failed), preparation_snapshot(b),
        V(b.spec_info == (op.at("has_input").boolean() ? input : nullptr))});
  }
  return V(V::Array{V(input->calls), V(results)});
}
void write(const V& v) {
  if (v.is_null()) std::cout << "null";
  else if (v.is_boolean()) std::cout << (v.boolean() ? "true" : "false");
  else if (v.is_number()) std::cout << v.integer();
  else if (v.is_string()) std::cout << json::quote_string(v.string());
  else { std::cout << '['; bool comma=false; for (const auto& x : v.array()) {
    if(comma)std::cout<<','; comma=true; write(x); } std::cout<<']'; }
}
DFlashDraftInputV2 make(const V& c, at::Device device) {
  auto s = DFlashDraftInputV2::create_idle_input(device);
  const auto n=c.at("n").integer(), width=c.at("width").integer(), offset=c.at("offset").integer();
  const auto options=at::TensorOptions().device(device);
  s.topk_p=(at::arange(n*width,options.dtype(at::kFloat))+offset).reshape({n,width});
  s.topk_index=(at::arange(n*width,options.dtype(at::kLong))+offset+10).reshape({n,width});
  s.hidden_states=(at::arange(n*width,options.dtype(at::kHalf))+offset+20).reshape({n,width});
  s.bonus_tokens=at::arange(n,options.dtype(at::kLong))+offset+30;
  s.new_seq_lens=at::arange(n,options.dtype(at::kLong))+offset+40;
  s.future_indices=tensor(c.at("future"),device);
  s.nxt_kv_lens_cpu=tensor(c.at("nxt"),at::Device(at::kCPU),at::kInt);
  if(s.nxt_kv_lens_cpu.defined())s.nxt_kv_lens_sum=s.nxt_kv_lens_cpu.sum().item<int64_t>();
  s.max_top_k=c.at("max_top_k").integer();
  if(!c.at("uniform").is_null())s.uniform_top_k_value=c.at("uniform").integer();
  s.verify_token_budget=17;
  return s;
}
}
int main() {
  at::set_num_threads(1);
  for(std::string line;std::getline(std::cin,line);) {
    try {
      const auto c=json::parse(line); const at::Device device(c.at("device").string());
      std::vector<DFlashDraftInputV2> states;
      for(const auto& s:c.at("states").array())states.push_back(make(s,device));
      V::Array result;
      for(const auto& op:c.at("ops").array()) {
        auto& s=states.at(op.at("state").integer()); const auto before=buffers(s);
        V extra; std::string status="ok";
        try {
          const auto name=op.at("op").string();
          if(name=="schedule_prepare")extra=schedule_prepare(op);
          else if(name=="idle")s=DFlashDraftInputV2::create_idle_input(device);
          else if(name=="schedule_filter" || name=="schedule_merge") {
            auto batch_for = [&](std::size_t index, std::int64_t n) {
              ScheduleBatch batch;
              // Borrow probe states only; production batches own shared inputs.
              batch.spec_info = std::shared_ptr<SpecInput>(&states.at(index), [](SpecInput*){});
              for (std::int64_t i = 0; i < n; ++i) {
                auto req = std::make_shared<Req>();
                req->rid = std::to_string(i);
                batch.reqs.push_back(std::move(req));
              }
              return batch;
            };
            auto batch = batch_for(op.at("state").integer(), op.at("n").integer());
            auto queued = batch;
            if(name=="schedule_filter") {
              const auto ids=vector(op.at("ids"));
              if (op.at("explicit").boolean()) batch.filter_batch(ids);
              else {
                std::vector<ReqPtr> excluded;
                for (auto id : vector(op.at("excluded"))) excluded.push_back(batch.reqs.at(id));
                for (auto id : vector(op.at("finished")))
                  batch.reqs.at(id)->finished_reason = FinishReason{FinishReason::Kind::kLength, "done"};
                if (op.at("single").boolean()) batch.filter_finished(excluded.empty() ? ReqPtr{} : excluded.front());
                else batch.filter_finished(excluded);
              }
            } else {
              auto other = batch_for(op.at("other").integer(), op.at("other_n").integer());
              batch.merge_batch(other);
            }
            V::Array ids;
            for (const auto& req : batch.reqs) ids.emplace_back(static_cast<std::int64_t>(std::stoll(req->rid)));
            extra=V(V::Array{V(ids), value(static_cast<std::int64_t>(queued.reqs.size())),
                V(batch.spec_info == queued.spec_info)});
          }
          else if(name=="filter") {
            auto ids=tensor(op.at("ids"),device);
            if(op.at("strided").boolean())ids=at::stack({ids,ids},1).select(1,0);
            if(op.at("cpu_ids").is_null())s.filter_batch(ids);
            else { const auto cpu=vector(op.at("cpu_ids")); s.filter_batch(ids,std::span<const int64_t>(cpu)); }
          } else if(name=="merge")s.merge_batch(states.at(op.at("other").integer()));
          else if(name=="ensure")s.ensure_prepare_length_buffers(op.at("n").integer(),at::Device(op.at("device").string()));
          else if(name=="allocation") {
            const auto committed=vector(op.at("committed")),allocated=vector(op.at("allocated")),top=vector(op.at("top"));
            V::Array demands;
            auto fit=[&](std::int64_t demand) {
              demands.emplace_back(demand);
              return demand <= op.at("capacity").integer();
            };
            auto p=s.prepare_allocation_lengths(allocated,committed,top,op.at("block").integer(),
                op.at("page").integer(),op.at("row_cap").integer(),op.at("pages").integer(),
                op.at("hisparse").boolean(),fit,at::Device(op.at("device").string()));
            if(!committed.empty())extra=V(V::Array{snapshot(p.batch_seq_lens_cpu),snapshot(p.cur_kv_lens_cpu),snapshot(p.nxt_kv_lens_cpu),
              snapshot(p.cur_kv_lens),snapshot(p.nxt_kv_lens),value(p.committed_seq_lens_sum),value(p.nxt_kv_lens_sum),
              value(p.num_needed_tokens),V(demands)});
          }
          else if(name=="prepare") {
            const auto committed=vector(op.at("committed")),cur=vector(op.at("cur")),nxt=vector(op.at("nxt")),top=vector(op.at("top"));
            auto p=s.prepare_length_metadata(committed,cur,nxt,top,at::Device(op.at("device").string()));
            if(!committed.empty())extra=V(V::Array{snapshot(p.batch_seq_lens_cpu),snapshot(p.cur_kv_lens_cpu),snapshot(p.nxt_kv_lens_cpu),
              snapshot(p.cur_kv_lens),snapshot(p.nxt_kv_lens),value(p.committed_seq_lens_sum),value(p.nxt_kv_lens_sum)});
          } else if(name=="mutate_nxt")s.nxt_kv_lens_cpu.add_(op.at("delta").integer());
          else if(name!="snapshot")throw std::logic_error("unknown operation");
        }catch(const std::exception&){status="error";}
        V::Array after,reused; for(const auto& state:states)after.push_back(snapshot(state));
        const auto scratch=buffers(s);
        for(size_t i=0;i<scratch.size();++i)reused.emplace_back(before[i].defined() && scratch[i].defined() && before[i].is_same(scratch[i]));
        result.emplace_back(V::Array{V(status),V(after),extra,V(reused)});
      }
      write(V(result)); std::cout<<'\n';
    } catch(const std::exception& e){std::cerr<<e.what()<<'\n'; return 1;}
  }
}
