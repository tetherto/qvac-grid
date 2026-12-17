#include "qvac_grid/mem_cache/kv/router.h"
#include "qvac_grid/model_executor/forward_batch.h"
#include "qvac_grid/layers/radix_attention.h"
#include <algorithm>
#include <stdexcept>

namespace qvac_grid {
namespace {
void dense(const at::Tensor& t, const std::string& name) {
  if (t.defined() && !t.is_contiguous())
    throw std::invalid_argument("KV write " + name + " must be contiguous");
}
[[noreturn]] void unsupported(const char* op) {
  throw std::logic_error(std::string("KV view does not implement ") + op);
}
}
KVWriteLoc::KVWriteLoc(at::Tensor ids, at::Tensor full, bool mark,
    std::optional<WindowWriteLocs> windows)
    : loc(std::move(ids)), full_loc(std::move(full)), physical(mark), window_locs(std::move(windows)) {
  const auto trim = [&](at::Tensor& t) {
    if (t.defined() && t.size(0) != loc.size(0)) t = t.slice(0, 0, loc.size(0));
  };
  trim(full_loc);
  if (window_locs) for (auto& [_, t] : *window_locs) trim(t);
  dense(loc, "loc"); dense(full_loc, "full_loc");
  if (window_locs) for (const auto& [name, t] : *window_locs) dense(t, "window_locs[" + name + "]");
}
const at::Tensor& KVWriteLoc::window_loc(const std::string& name) const {
  if (!window_locs || !window_locs->contains(name))
    throw std::out_of_range("the write loc carries no ids for window sub-pool " + name);
  return window_locs->at(name);
}
KVWriteLoc KVWriteLoc::for_batch(const ForwardBatch& batch, at::Tensor full,
    std::optional<WindowWriteLocs> windows) {
  return {batch.out_cache_loc, std::move(full), batch.out_cache_loc_is_physical, std::move(windows)};
}
KVWriteLoc KVWriteLoc::for_layer(const ForwardBatch& batch, const RadixAttention& layer,
    at::Tensor full, std::optional<WindowWriteLocs> windows) {
  if (layer.is_cross_attention) return {batch.encoder_out_cache_loc, std::move(full), false, std::move(windows)};
  return for_batch(batch, std::move(full), std::move(windows));
}
at::Tensor KVLayerView::key(std::int64_t, std::optional<double>) const { unsupported("key"); }
at::Tensor KVLayerView::value(std::int64_t, std::optional<double>) const { unsupported("value"); }
std::pair<at::Tensor, at::Tensor> KVLayerView::kv(std::int64_t i) const { return {key(i), value(i)}; }
std::pair<at::Tensor, at::Tensor> KVLayerView::kv_scales(std::int64_t) const { unsupported("kv_scales"); }
void KVLayerView::store(const RadixAttention&, const KVWriteLoc&, at::Tensor, at::Tensor,
    const KVCacheScale&, const KVCacheScale&, std::optional<std::int64_t>) { unsupported("store"); }
void KVLayerView::store_prefix(const PackageKernels&, const RadixAttention&, at::Tensor,
    at::Tensor, at::Tensor, at::Tensor, const KVCacheScale&, const KVCacheScale&,
    std::optional<std::int64_t>) { unsupported("store_prefix"); }
at::Tensor KVLayer::key(std::optional<double> s) const { return view->key(view_layer_id, s); }
at::Tensor KVLayer::value(std::optional<double> s) const { return view->value(view_layer_id, s); }
std::pair<at::Tensor, at::Tensor> KVLayer::kv() const { return view->kv(view_layer_id); }
std::pair<at::Tensor, at::Tensor> KVLayer::kv_scales() const { return view->kv_scales(view_layer_id); }
KVWriteLoc KVLayer::write_loc(const RadixAttention& layer, const KVWriteLoc& input) const {
  if (owner) return {input.full_loc.defined() ? input.full_loc : input.loc, {}, input.physical};
  if (!input.window_locs || !input.window_locs->contains(route.sub_pool))
    throw std::invalid_argument("layer " + std::to_string(layer.layer_id) +
        " writes window sub-pool " + route.sub_pool + ", but the attention backend bundled no write ids for it");
  return {input.window_locs->at(route.sub_pool), {}, input.physical};
}
void KVLayer::store(const RadixAttention& layer, const KVWriteLoc& input,
    at::Tensor k, at::Tensor v, const KVCacheScale& ks, const KVCacheScale& vs) const {
  view->store(layer, plain ? input : write_loc(layer, input), k, v, ks, vs,
      plain ? std::nullopt : std::optional(view_layer_id));
}
void KVLayer::store_prefix(const PackageKernels& kernels, const RadixAttention& layer,
    const KVWriteLoc& input, at::Tensor commit, at::Tensor k, at::Tensor v,
    const KVCacheScale& ks, const KVCacheScale& vs) const {
  // Even a plain location is unwrapped here: physical marking is not
  // forwarded to the prefix writer, which already takes physical ids.
  view->store_prefix(kernels, layer, (plain ? input : write_loc(layer, input)).loc,
      commit, k, v, ks, vs, plain ? std::nullopt : std::optional(view_layer_id));
}
KVLayerRouter::KVLayerRouter(KVLayerView& pool, std::vector<KVLayerMap> maps,
    std::optional<std::string> owner, std::map<std::string, std::string> roles,
    std::map<std::string, std::optional<std::int64_t>> windows)
    : pool_(pool), roles_(std::move(roles)) {
  if (!owner && !maps.empty()) owner = maps.front().name;
  for (const auto& map : maps) {
    if (!map.view) throw std::invalid_argument("KV layer map requires a view");
    const auto w = windows.contains(map.name) ? windows.at(map.name) : std::nullopt;
    PublicSubPool sub{map.name, {}, w};
    for (const auto& [id, index] : map.indices) {
      layers_[id] = {{map.name, "kv", index, w}, map.view, index, owner && map.name == *owner, false};
      sub.layer_ids.push_back(id);
    }
    sub_pools_.push_back(std::move(sub)); views_[map.name] = map.view;
  }
}
void KVLayerRouter::bind_part(const std::string& sub, const std::string& part,
    KVLayerView& view, const KVLayerIndices& indices,
    const std::optional<std::map<std::int64_t, std::int64_t>>& view_ids) {
  if (part == "kv" || part_layer_ids_.contains(part)) throw std::invalid_argument("KV part already bound: " + part);
  std::vector<std::int64_t> ids;
  for (const auto& [id, index] : indices) {
    part_layers_[{id, part}] = {{sub, part, index, {}}, &view, view_ids ? view_ids->at(id) : index};
    ids.push_back(id);
  }
  std::sort(ids.begin(), ids.end()); part_layer_ids_[part] = std::move(ids); part_views_[part] = &view;
}
std::map<std::int64_t, std::int64_t> KVLayerRouter::part_indices(const std::string& part) const {
  std::map<std::int64_t, std::int64_t> result;
  if (const auto it = part_layer_ids_.find(part); it != part_layer_ids_.end())
    for (const auto id : it->second) result[id] = part_layers_.at({id, part}).route.index;
  return result;
}
KVLayerView* KVLayerRouter::part_view(const std::string& part) const {
  const auto it = part_views_.find(part); return it == part_views_.end() ? nullptr : it->second;
}
PartRoute KVLayerRouter::route(std::int64_t id, const std::string& part) { return layer(id, part).route; }
KVLayer KVLayerRouter::layer(std::int64_t id, const std::string& part) {
  return part == "kv" ? layers_.at(id) : part_layers_.at({id, part});
}
KVLayer KVLayerRouter::read(std::int64_t id, const std::string& part) { wait(id, part); return layer(id, part); }
void KVLayerRouter::wait(std::int64_t id, const std::string& part) {
  if (pool_.layer_transfer_wait && (part == "kv" || parts_load_layer_wise_))
    pool_.layer_transfer_wait(id - pool_.start_layer());
}
void KVLayerRouter::wait_for_part(const std::string& part) {
  const auto& ids = part_layer_ids_.at(part); if (!ids.empty()) wait(ids.back(), part);
}
std::vector<PublicSubPool> KVLayerRouter::sub_pools() const { return sub_pools_; }
std::string KVLayerRouter::resolve_role(const std::string& name) const {
  const auto it = roles_.find(name); return it == roles_.end() ? name : it->second;
}
std::optional<PublicSubPool> KVLayerRouter::sub_pool(const std::string& name) const {
  const auto resolved = resolve_role(name);
  // Duplicate names resolve to the last declared entry.
  for (auto it = sub_pools_.rbegin(); it != sub_pools_.rend(); ++it) if (it->name == resolved) return *it;
  return {};
}
bool KVLayerRouter::routes_to(const std::string& name) const {
  const auto sub = sub_pool(name); return sub && !sub->layer_ids.empty();
}
bool KVLayerRouter::plays(std::int64_t id, const std::string& role) {
  const auto sub = sub_pool(role); return sub && route(id).sub_pool == sub->name;
}
std::string KVLayerRouter::storage_name(const std::string& name) const {
  return pool_.requires_physical_write_loc() ? view(name).sub_pool_name() : resolve_role(name);
}
KVLayerView& KVLayerRouter::view(const std::string& name) const { return *views_.at(resolve_role(name)); }
KVLayerView* KVLayerRouter::wrapped_view() const {
  const auto subs = sub_pools();
  if (subs.size() != 1) return nullptr;
  auto* v = &view(subs.front().name); return v == &pool_ ? nullptr : v;
}
std::vector<std::int64_t> KVLayerRouter::layer_ids() const {
  std::vector<std::int64_t> ids;
  for (const auto& sub : sub_pools()) ids.insert(ids.end(), sub.layer_ids.begin(), sub.layer_ids.end());
  std::sort(ids.begin(), ids.end()); return ids;
}
PlainPoolRouter::PlainPoolRouter(KVLayerView& pool, std::string name)
    : KVLayerRouter(pool, {}), name_(std::move(name)) { views_[name_] = &pool; }
KVLayer PlainPoolRouter::layer(std::int64_t id, const std::string& part) {
  if (part != "kv") return KVLayerRouter::layer(id, part);
  if (!layers_.contains(id)) layers_[id] = {{name_, "kv", id - pool_.start_layer(), {}}, &pool_, id, true, true};
  return layers_.at(id);
}
std::vector<PublicSubPool> PlainPoolRouter::sub_pools() const {
  PublicSubPool sub{name_, {}, {}};
  for (auto i = pool_.start_layer(); i < pool_.start_layer() + pool_.layer_num(); ++i) sub.layer_ids.push_back(i);
  return {std::move(sub)};
}
std::optional<PublicSubPool> PlainPoolRouter::sub_pool(const std::string& name) const {
  return name == name_ ? std::optional(sub_pools().front()) : std::nullopt;
}
std::optional<WindowWriteLocs> layer_window_locs(KVLayerRouter& router, std::int64_t id, at::Tensor ids) {
  if (!ids.defined()) return {};
  return WindowWriteLocs{{router.route(id).sub_pool, std::move(ids)}};
}
}  // namespace qvac_grid
