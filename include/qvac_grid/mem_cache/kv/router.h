#pragma once

#include "qvac_grid/kernels/kv_cache_prefix.h"
#include <functional>
#include <map>
#include <optional>
#include <string>
#include <vector>

namespace qvac_grid {
class PackageKernels;
class RadixAttention;
struct ForwardBatch;

using WindowWriteLocs = std::map<std::string, at::Tensor>;

// Metadata owns tensor handles, never allocation lifetimes. Construction
// narrows pre-resolved locations to the token prefix.
struct KVWriteLoc {
  at::Tensor loc, full_loc;
  bool physical = false;
  std::optional<WindowWriteLocs> window_locs;
  KVWriteLoc(at::Tensor, at::Tensor full = {}, bool physical = false,
      std::optional<WindowWriteLocs> windows = std::nullopt);
  const at::Tensor& window_loc(const std::string&) const;
  static KVWriteLoc for_batch(const ForwardBatch&, at::Tensor full = {},
      std::optional<WindowWriteLocs> windows = std::nullopt);
  static KVWriteLoc for_layer(const ForwardBatch&, const RadixAttention&,
      at::Tensor full = {}, std::optional<WindowWriteLocs> windows = std::nullopt);
};

// Typed pool/view protocol. Views borrow storage; the pool owns the view and
// router. A transfer owner may install its existing wait counter after
// construction. No token/request lifetime belongs here.
class KVLayerView {
 public:
  virtual ~KVLayerView() = default;
  virtual std::int64_t start_layer() const { return 0; }
  virtual std::int64_t layer_num() const { return 0; }
  virtual bool requires_physical_write_loc() const { return false; }
  virtual std::string sub_pool_name() const { return {}; }
  std::function<void(std::int64_t)> layer_transfer_wait;
  virtual at::Tensor key(std::int64_t, std::optional<double> = {}) const;
  virtual at::Tensor value(std::int64_t, std::optional<double> = {}) const;
  virtual std::pair<at::Tensor, at::Tensor> kv(std::int64_t) const;
  virtual std::pair<at::Tensor, at::Tensor> kv_scales(std::int64_t) const;
  virtual void store(const RadixAttention&, const KVWriteLoc&, at::Tensor,
      at::Tensor, const KVCacheScale&, const KVCacheScale&,
      std::optional<std::int64_t> layer_override);
  virtual void store_prefix(const PackageKernels&, const RadixAttention&,
      at::Tensor loc, at::Tensor commit, at::Tensor key, at::Tensor value,
      const KVCacheScale&, const KVCacheScale&,
      std::optional<std::int64_t> layer_override);
};

struct PartRoute {
  std::string sub_pool, part = "kv";
  std::int64_t index = 0;
  std::optional<std::int64_t> window;
};
struct KVLayer {
  PartRoute route;
  KVLayerView* view = nullptr;
  std::int64_t view_layer_id = 0;
  bool owner = true, plain = false;
  at::Tensor key(std::optional<double> scale = {}) const;
  at::Tensor value(std::optional<double> scale = {}) const;
  std::pair<at::Tensor, at::Tensor> kv() const;
  std::pair<at::Tensor, at::Tensor> kv_scales() const;
  KVWriteLoc write_loc(const RadixAttention&, const KVWriteLoc&) const;
  void store(const RadixAttention&, const KVWriteLoc&, at::Tensor key,
      at::Tensor value, const KVCacheScale& ks = {}, const KVCacheScale& vs = {}) const;
  void store_prefix(const PackageKernels&, const RadixAttention&, const KVWriteLoc&,
      at::Tensor commit, at::Tensor key, at::Tensor value,
      const KVCacheScale& ks = {}, const KVCacheScale& vs = {}) const;
};
struct PublicSubPool {
  std::string name;
  std::vector<std::int64_t> layer_ids;
  std::optional<std::int64_t> window;
};
// Vector preserves plan insertion order, including layer_ids.
using KVLayerIndices = std::vector<std::pair<std::int64_t, std::int64_t>>;
struct KVLayerMap {
  std::string name;
  KVLayerView* view;
  KVLayerIndices indices;
};

class KVLayerRouter {
 public:
  KVLayerRouter(KVLayerView& pool, std::vector<KVLayerMap> layer_maps,
      std::optional<std::string> owner = {},
      std::map<std::string, std::string> roles = {},
      std::map<std::string, std::optional<std::int64_t>> windows = {});
  virtual ~KVLayerRouter() = default;
  void bind_part(const std::string& sub_pool, const std::string& part,
      KVLayerView&, const KVLayerIndices& indices,
      const std::optional<std::map<std::int64_t, std::int64_t>>& view_ids = {});
  std::map<std::int64_t, std::int64_t> part_indices(const std::string&) const;
  KVLayerView* part_view(const std::string&) const;
  void load_parts_layer_wise() { parts_load_layer_wise_ = true; }
  PartRoute route(std::int64_t, const std::string& part = "kv");
  virtual KVLayer layer(std::int64_t, const std::string& part = "kv");
  KVLayer read(std::int64_t, const std::string& part = "kv");
  void wait_for_part(const std::string&);
  virtual std::vector<PublicSubPool> sub_pools() const;
  virtual std::optional<PublicSubPool> sub_pool(const std::string&) const;
  bool routes_to(const std::string&) const;
  bool plays(std::int64_t, const std::string& role);
  std::string storage_name(const std::string&) const;
  KVLayerView& view(const std::string&) const;
  KVLayerView* wrapped_view() const;
  std::vector<std::int64_t> layer_ids() const;
 protected:
  void wait(std::int64_t, const std::string&);
  std::string resolve_role(const std::string&) const;
  KVLayerView& pool_;
  std::vector<PublicSubPool> sub_pools_;
  std::map<std::string, std::string> roles_;
  std::map<std::string, KVLayerView*> views_;
  std::map<std::int64_t, KVLayer> layers_;
  std::map<std::pair<std::int64_t, std::string>, KVLayer> part_layers_;
  std::map<std::string, std::vector<std::int64_t>> part_layer_ids_;
  std::map<std::string, KVLayerView*> part_views_;
  bool parts_load_layer_wise_ = false;
};
class PlainPoolRouter final : public KVLayerRouter {
 public:
  PlainPoolRouter(KVLayerView&, std::string name);
  KVLayer layer(std::int64_t, const std::string& part = "kv") override;
  std::vector<PublicSubPool> sub_pools() const override;
  std::optional<PublicSubPool> sub_pool(const std::string&) const override;
 private:
  std::string name_;
};
std::optional<WindowWriteLocs> layer_window_locs(KVLayerRouter&, std::int64_t,
    at::Tensor ids);
}  // namespace qvac_grid
