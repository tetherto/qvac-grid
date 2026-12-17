// Hierarchical-cache KV transfers. The CUDA kernels are prebuilt; this adapter
// selects their manifest identities and preserves their call ABI.
#include "qvac_grid/mem_cache/host_pool_transfer.h"
#include "qvac_grid/kernels/package_kernels.h"
#include "qvac_grid/kernels/tvm_ffi_call.h"

namespace qvac_grid {
namespace {
std::string operation(const PackageKernels& kernels, const std::string& family,
                      std::int64_t bytes = 0) {
  for (const auto& r : kernels.manifest().artifacts()) {
    auto f = r.selectors.find("hicache_transfer");
    if (f == r.selectors.end() || f->second != family) continue;
    auto b = r.selectors.find("element_bytes");
    if (!bytes || (b != r.selectors.end() && b->second == std::to_string(bytes)))
      return r.operation;
  }
  return {};
}
std::string require_operation(const PackageKernels& kernels, const std::string& family,
                              std::int64_t bytes) {
  auto op = operation(kernels, family, bytes);
  if (op.empty()) throw std::invalid_argument("Missing HiCache " + family +
      " package specialization for " + std::to_string(bytes) + " byte rows");
  return op;
}
}  // namespace

// Paged token copy. Its row addressing is compiled in, so the package records
// the page geometry it serves; other geometries get no callback.
PagedTokenCopy make_paged_token_copy(std::shared_ptr<const PackageKernels> kernels,
    std::int64_t page_slots, std::int64_t page_bytes) {
  if (!kernels) return {};
  const auto match = [](const auto& selectors, const char* key, std::int64_t value) {
    const auto it = selectors.find(key);
    return it != selectors.end() && it->second == std::to_string(value);
  };
  for (const auto& r : kernels->manifest().artifacts()) {
    const auto family = r.selectors.find("hicache_transfer");
    if (family == r.selectors.end() || family->second != "compressed_token" ||
        !match(r.selectors, "page_slots", page_slots) ||
        !match(r.selectors, "page_bytes", page_bytes)) continue;
    auto launch = kernels->tvm_function(r.operation, "launch");
    return [kernels, launch](const at::Tensor& src_ptrs, const at::Tensor& dst_ptrs,
                             const at::Tensor& src_indices, const at::Tensor& dst_indices) {
      tvm_ffi_call(launch, src_indices.device(), src_ptrs, dst_ptrs, src_indices, dst_indices);
    };
  }
  return {};
}
MHATransferKernels make_mha_transfer_kernels(std::shared_ptr<const PackageKernels> kernels,
    std::int64_t bytes, std::int64_t page, const std::string& layout, bool packed) {
  if (!kernels || bytes <= 0 || page <= 0)
    throw std::invalid_argument("MHA transfers require a verified package and positive geometry");
  MHATransferKernels result;
  if (layout == "page_head") return result;  // Always C10 copies here.
  const at::Device device(at::kCUDA, kernels->device_index());
  if (layout == "page_unified") {
    if (!packed || bytes % 16)
      throw std::invalid_argument("page_unified requires packed device rows and 16-byte head-group rows");
    std::string op;
    // Unlike the legacy layouts, TMA chunks are capped to a page divisor; even
    // a one-token page can select TMA here.
    if (bytes <= 32768) {
      auto tma = require_operation(*kernels, "tma", 0);
      if (tvm_ffi_call(kernels->tvm_function(tma, "fits_device"), device,
                       std::int64_t{kernels->device_index()}).cast<bool>()) op = tma;
    }
    if (op.empty()) op = require_operation(*kernels, "page_unified_register", bytes);
    auto load = kernels->tvm_function(op, "launch_one_page_unified");
    auto backup = kernels->tvm_function(
        require_operation(*kernels, "page_unified_write_back", bytes), "launch");
    result.unified_load = [kernels, device, load](const auto& dk, const auto& dv,
        const auto& src, const auto& si, const auto& di, auto layer) {
      tvm_ffi_call(load, device, dk.view({dk.size(0), -1}), dv.view({dv.size(0), -1}),
          src.view({src.size(0), -1}), si, di, layer, src.size(2), src.size(1), src.size(4));
    };
    result.unified_backup = [kernels, device, backup](const auto& sk, const auto& sv,
        const auto& si, const auto& di, const auto& staging, const auto& dst) {
      const auto capacity = staging.size(0);
      auto flat = staging.view({capacity, -1});
      auto host = dst.view({dst.size(0), -1});
      for (std::int64_t begin = 0; begin < si.numel(); begin += capacity) {
        const auto end = std::min(begin + capacity, si.numel());
        tvm_ffi_call(backup, device, host, flat.slice(0, 0, end - begin), sk, sv,
            si.slice(0, begin, end), di.slice(0, begin, end), dst.size(1), dst.size(4));
      }
    };
    return result;
  }
  if (layout != "layer_first" && layout != "page_first")
    throw std::invalid_argument("MHA kernel resolution does not cover layout " + layout);
  std::string tma_op;
  bool tma = false;
  // TMA rows per chunk and TMA kernel eligibility; supported SMs are declared
  // by the package rather than branched on in shared runtime.
  std::int64_t rows = 1;
  while (rows * 2 <= 32768 / bytes && rows * 2 <= 128) rows *= 2;
  if (bytes % 16 == 0 && page % rows == 0) {
    tma_op = require_operation(*kernels, "tma", 0);
    auto fits = kernels->tvm_function(tma_op, "fits_device");
    tma = tvm_ffi_call(fits, device, std::int64_t{kernels->device_index()}).cast<bool>();
  }
  if (tma || bytes % 128 == 0) {
    const auto op = tma ? tma_op : require_operation(*kernels, "register", bytes);
    auto load = kernels->tvm_function(op, "launch_one");
    result.load = [kernels, load, device](const auto& dk, const auto& dv, const auto& di,
                                        const auto& sk, const auto& sv, const auto& si) {
      tvm_ffi_call(load, device, dk, dv, di, sk, sv, si);
    };
    if (layout == "layer_first" || !packed) {
      auto backup = kernels->tvm_function(op, "launch_all");
      result.backup = [kernels, backup, device, bytes, tma](const auto& dk, const auto& dv,
          const auto& di, const auto& sk, const auto& sv, const auto& si, auto ss, auto ds) {
        if (tma) tvm_ffi_call(backup, device, dk, dv, di, sk, sv, si, ss, ds, bytes);
        else tvm_ffi_call(backup, device, dk, dv, di, sk, sv, si, ss, ds);
      };
    }
  }
  if (layout == "page_first" && packed && bytes % 16 == 0) {
    const auto op = require_operation(*kernels, "staged", bytes);
    auto staged = kernels->tvm_function(op, "launch_all_lf_pf_staged");
    result.staged = [kernels, staged, device](const auto& dk, const auto& dv, const auto& di,
        const auto& tk, const auto& tv, const auto& si, const auto& sk, const auto& sv, auto page) {
      tvm_ffi_call(staged, device, dk, dv, di, tk, tv, si, sk, sv, page);
    };
  }
  return result;
}
MLATransferKernels make_mla_transfer_kernels(std::shared_ptr<const PackageKernels> kernels,
    std::int64_t bytes, std::int64_t page, const std::string& layout,
    bool packed, bool sharded, bool index) {
  if (!kernels || bytes <= 0 || page <= 0)
    throw std::invalid_argument("MLA/index transfers require a verified package and positive geometry");
  MLATransferKernels result;
  const at::Device device(at::kCUDA, kernels->device_index());
  if (layout == "page_unified" && !index) {
    if (!packed || bytes % 16)
      throw std::invalid_argument("page_unified MLA requires packed device rows and 16-byte token rows");
    std::string op;
    if (bytes <= 32768) {
      auto tma = require_operation(*kernels, "tma", 0);
      if (tvm_ffi_call(kernels->tvm_function(tma, "fits_device"), device,
                       std::int64_t{kernels->device_index()}).cast<bool>()) op = tma;
    }
    if (op.empty()) op = require_operation(*kernels, "page_unified_register", bytes);
    auto load = kernels->tvm_function(op, "launch_one_mla_page_unified");
    auto backup = kernels->tvm_function(
        require_operation(*kernels, "page_unified_mla_write_back", bytes), "launch");
    result.unified_load = [kernels, device, load](const auto& dst, const auto& src,
        const auto& si, const auto& di, auto layer) {
      auto flat = dst.view({dst.size(0), -1});
      tvm_ffi_call(load, device, flat, flat, src.view({src.size(0), -1}),
          si, di, layer, src.size(1), std::int64_t{1}, src.size(2));
    };
    result.unified_backup = [kernels, device, backup](const auto& ptrs,
        const auto& si, const auto& di, const auto& staging, const auto& dst) {
      const auto capacity = staging.size(0);
      auto flat = staging.view({capacity, -1});
      auto host = dst.view({dst.size(0), -1});
      for (std::int64_t begin = 0; begin < si.numel(); begin += capacity) {
        const auto end = std::min(begin + capacity, si.numel());
        tvm_ffi_call(backup, device, host, flat.slice(0, 0, end - begin), ptrs, ptrs,
            si.slice(0, begin, end), di.slice(0, begin, end), std::int64_t{1}, dst.size(2));
      }
    };
    return result;
  }
  if (layout != "layer_first" && layout != "page_first")
    throw std::invalid_argument("MLA/index kernel resolution does not cover layout " + layout);
  // Index pools never select one/all-layer JIT: their rows are entire packed
  // index pages. Only the page-first backup can use staging.
  if (!index) {
    std::int64_t rows = 1;
    while (rows * 2 <= 32768 / bytes && rows * 2 <= 128) rows *= 2;
    std::string op;
    bool tma = false;
    if (bytes % 16 == 0 && page % rows == 0) {
      op = require_operation(*kernels, "tma", 0);
      tma = tvm_ffi_call(kernels->tvm_function(op, "fits_device"), device,
                        std::int64_t{kernels->device_index()}).cast<bool>();
    }
    if (tma || bytes % 128 == 0) {
      if (!tma) op = require_operation(*kernels, "register", bytes);
      auto one = kernels->tvm_function(op, "launch_one_mla");
      result.one = [kernels, one, device](const auto& dst, const auto& di,
                                        const auto& src, const auto& si) {
        tvm_ffi_call(one, device, dst, di, src, si);
      };
      if (!sharded && (layout == "layer_first" || !packed)) {
        auto all = kernels->tvm_function(op, "launch_all_mla");
        result.all = [kernels, all, device, bytes, tma](const auto& dst, const auto& di,
            const auto& src, const auto& si, auto ss, auto ds) {
          if (tma) tvm_ffi_call(all, device, dst, di, src, si, ss, ds, bytes);
          else tvm_ffi_call(all, device, dst, di, src, si, ss, ds);
        };
      }
    }
  }
  // DSA index pools get staging even on shards, though their per-layer dispatch
  // never uses it. MLA suppresses staging for shards or padded device rows.
  if (layout == "page_first" && (index || (packed && !sharded)) && bytes % 16 == 0) {
    auto staged = kernels->tvm_function(require_operation(*kernels, "staged", bytes),
                                        "launch_all_mla_lf_pf_staged");
    result.staged = [kernels, staged, device](const auto& dst, const auto& di,
        const auto& scratch, const auto& si, const auto& src, auto physical_page) {
      tvm_ffi_call(staged, device, dst, di, scratch, si, src, physical_page);
    };
  }
  return result;
}
}  // namespace qvac_grid
