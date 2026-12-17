#include "qvac_grid/mem_cache/kv/router.h"
#include "qvac_grid/model_executor/forward_batch.h"
#include "qvac_grid/layers/radix_attention.h"
#include "qvac_grid/utils/json.h"
#include "qvac_grid/mem_cache/paged_attention_kv_pool.h"
#include <ATen/Parallel.h>
#include <iostream>
#include <memory>
using namespace qvac_grid;
using V = json::Value;
namespace {
V val(std::int64_t i) { return V(i); }
V val(const std::string& s) { return V(s); }
V val(bool b) { return V(b); }
V val(const std::vector<std::int64_t>& v) {
  V::Array a; for (auto i : v) a.push_back(val(i)); return V(a);
}
V val(std::optional<std::int64_t> v) { return v ? val(*v) : V(); }
V tensor(const at::Tensor& t) {
  if (!t.defined()) return V();
  const auto f = t.reshape({-1}).to(at::kLong).contiguous();
  V::Array a; for (int64_t i = 0; i < f.numel(); ++i) a.push_back(val(f.data_ptr<int64_t>()[i])); return V(a);
}
void write(const V& v) {
  if (v.is_null()) std::cout << "null";
  else if (v.is_boolean()) std::cout << (v.boolean() ? "true" : "false");
  else if (v.is_number()) std::cout << v.integer();
  else if (v.is_string()) std::cout << json::quote_string(v.string());
  else if (v.is_array()) { std::cout << '['; bool sep=false; for (const auto& x:v.array()) { if(sep) std::cout<<','; sep=true; write(x); } std::cout << ']'; }
  else { std::cout << '{'; bool sep=false; for(const auto& [k,x]:v.object()) { if(sep) std::cout<<','; sep=true; std::cout<<json::quote_string(k)<<':'; write(x); } std::cout << '}'; }
}
at::Tensor ids(const V& v) {
  if (v.is_null()) return {};
  std::vector<int64_t> a; for (const auto& x:v.array()) a.push_back(x.integer());
  return at::tensor(a, at::kLong);
}
KVLayerIndices indices(const V& v) {
  KVLayerIndices out; for(const auto& x:v.array()) out.emplace_back(x.array()[0].integer(),x.array()[1].integer()); return out;
}
V route(const KVLayer& k) {
  return V(V::Array{val(k.route.sub_pool),val(k.route.part),val(k.route.index),val(k.route.window),
    val(k.view_layer_id),val(k.owner),val(k.plain)});
}
struct View : KVLayerView {
  int64_t start=0, count=0;
  bool physical=false;
  std::string name;
  V last;
  std::int64_t start_layer() const override {return start;}
  std::int64_t layer_num() const override {return count;}
  bool requires_physical_write_loc() const override {return physical;}
  std::string sub_pool_name() const override {return name+"_backing";}
  at::Tensor key(int64_t id, std::optional<double>) const override {return at::tensor({id},at::kLong);}
  void store(const RadixAttention& layer,const KVWriteLoc& loc,at::Tensor,at::Tensor,
      const KVCacheScale&,const KVCacheScale&,std::optional<int64_t> over) override {
    V::Object w;
    if(loc.window_locs) for(const auto& [n,t]:*loc.window_locs) w.emplace(n,tensor(t));
    last=V(V::Array{val(name),val(layer.layer_id),val(over),tensor(loc.loc),tensor(loc.full_loc),val(loc.physical),loc.window_locs?V(w):V()});
  }
};
}
int main() {
  at::set_num_threads(1);
  for(std::string line;std::getline(std::cin,line);) {
    try {
      const auto c=json::parse(line);
      View pool; pool.start=c.at("start").integer();pool.count=c.at("count").integer();pool.name="pool";pool.physical=c.at("physical").boolean();
      std::vector<int64_t> waits;
      if(c.at("counter").boolean()) pool.layer_transfer_wait=[&](int64_t i){waits.push_back(i);};
      std::map<std::string,std::unique_ptr<View>> views;
      views["pool"]=nullptr;
      auto get_view=[&](const std::string& name)->View& {
        if(name=="pool")return pool;
        if(!views.contains(name)) {views[name]=std::make_unique<View>();views[name]->name=name;}
        return *views.at(name);
      };
      std::unique_ptr<KVLayerRouter> router;
      if(c.at("plain").boolean()) router=std::make_unique<PlainPoolRouter>(pool,"full");
      else {
        std::vector<KVLayerMap> maps;
        for(const auto& m:c.at("maps").array()) maps.push_back({m.at("name").string(),&get_view(m.at("view").string()),indices(m.at("indices"))});
        std::map<std::string,std::string> roles;for(const auto& [k,v]:c.at("roles").object())roles[k]=v.string();
        std::map<std::string,std::optional<int64_t>> windows;for(const auto& [k,v]:c.at("windows").object())windows[k]=v.is_null()?std::nullopt:std::optional(v.integer());
        router=std::make_unique<KVLayerRouter>(pool,maps,c.at("owner").is_null()?std::nullopt:std::optional(c.at("owner").string()),roles,windows);
      }
      V::Array out;
      for(const auto& op:c.at("ops").array()) {
        try {
          const auto name=op.at("op").string();
          V result;
          if(name=="mha") {
            const auto dtype = [](int64_t i) {return i == 0 ? at::kFloat : i == 1 ? at::kBFloat16 : at::kFloat8_e4m3fn;};
            const auto n=op.at("n").integer();
            auto k=(at::arange(n*8,at::kFloat)*79-500).reshape({n,1,8}).to(dtype(op.at("input").integer()));
            auto v=-k.clone();
            PagedAttentionKvPool target(1,16,1,16,8,at::Device(at::kCPU),dtype(op.at("output").integer()));
            target.register_mha_layer(1);
            const auto mode=op.at("scale").integer();KVCacheScale ks,vs;
            if(mode==1){ks=2.;vs=3.;}else if(mode==2){ks=at::scalar_tensor(2.);vs=at::scalar_tensor(3.);}
            RadixAttention attn(1,8,1.,1,0);
            target.layer_router().layer(0).store(attn,KVWriteLoc(at::arange(n,at::kLong)+2,{},true),k,v,ks,vs);
            result=V(V::Array{tensor(target.key_cache(0).view(at::kByte)),tensor(target.value_cache(0).view(at::kByte)),tensor(k.contiguous().view(at::kByte)),tensor(v.contiguous().view(at::kByte))});
          } else if(name=="snapshot") {
            V::Array subs;for(const auto& s:router->sub_pools())subs.emplace_back(V::Array{val(s.name),val(s.layer_ids),val(s.window)});
            auto* wrapped=router->wrapped_view();
            result=V(V::Array{V(subs),val(router->layer_ids()),wrapped?val(static_cast<View*>(wrapped)->name):V()});
          } else if(name=="enable") router->load_parts_layer_wise();
          else if(name=="wait") router->wait_for_part(op.at("part").string());
          else if(name=="bind") {
            std::optional<std::map<int64_t,int64_t>> v;
            if(!op.at("view_ids").is_null()) {v.emplace();for(const auto& [id,index]:indices(op.at("view_ids")))v->emplace(id,index);}
            router->bind_part(op.at("sub").string(),op.at("part").string(),get_view("state"),indices(op.at("indices")),v);
          } else if(name=="part") {
            V::Object values;for(const auto& [id,index]:router->part_indices(op.at("part").string()))values.emplace(std::to_string(id),val(index));
            const auto* p=router->part_view(op.at("part").string());
            result=V(V::Array{V(values),p?val(static_cast<const View*>(p)->name):V()});
          } else if(name=="sub") {
            const auto n=op.at("name").string();const auto s=router->sub_pool(n);
            result=V(V::Array{s?V(V::Array{val(s->name),val(s->layer_ids),val(s->window)}):V(),val(router->routes_to(n)),val(router->storage_name(n))});
          } else if(name=="route"||name=="read") {
            const auto id=op.at("id").integer();const auto p=op.at("part").string();
            result=route(name=="read"?router->read(id,p):router->layer(id,p));
          } else if(name=="plays") result=val(router->plays(op.at("id").integer(),op.at("role").string()));
          else if(name=="write"||name=="loc") {
            auto loc=ids(op.at("loc"));
            if(op.at("strided").boolean())loc=at::stack({loc,loc},-1).select(-1,0);
            std::optional<WindowWriteLocs> w;
            if(!op.at("windows").is_null()){w.emplace();for(const auto& [n,v]:op.at("windows").object())w->emplace(n,ids(v));}
            KVWriteLoc bundle(loc,ids(op.at("full")),op.at("physical").boolean(),w);
            if(name=="loc") {V::Object windows;if(bundle.window_locs)for(const auto& [n,t]:*bundle.window_locs)windows.emplace(n,tensor(t));result=V(V::Array{tensor(bundle.loc),tensor(bundle.full_loc),val(bundle.physical),bundle.window_locs?V(windows):V()});}
            else {
              const auto id=op.at("id").integer();RadixAttention attn(1,8,1.,1,id);
              auto layer=router->layer(id);layer.store(attn,bundle,{},{});result=static_cast<View*>(layer.view)->last;
            }
          } else if(name=="batch") {
            ForwardBatch b;b.out_cache_loc=ids(op.at("loc"));b.encoder_out_cache_loc=ids(op.at("encoder"));b.out_cache_loc_is_physical=op.at("physical").boolean();
            RadixAttention a(1,8,1.,1,0);a.is_cross_attention=op.at("cross").boolean();
            auto bundle=KVWriteLoc::for_layer(b,a);result=V(V::Array{tensor(bundle.loc),val(bundle.physical)});
          } else throw std::invalid_argument("unknown op");
          out.push_back(std::move(result));
        } catch(const std::exception&) {out.emplace_back(std::string("error"));}
      }
      write(V(V::Array{V(out),val(waits)}));std::cout<<'\n';
    }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
  }
}
