// Host pool transfer paths (MHA, MLA, DSA, Mamba). Direct operators and
// recurrent kernel callbacks are resolved before attachment.
#include "qvac_grid/mem_cache/host_pool_transfer.h"
#include <ATen/core/dispatch/Dispatcher.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime_api.h>
#include <stdexcept>

namespace qvac_grid {
namespace {
using Tensors = std::vector<at::Tensor>;

struct DirectOps {
  c10::OperatorHandle same = c10::Dispatcher::singleton().findSchemaOrThrow(
      "sgl_kernel::transfer_kv_direct", "");
  c10::OperatorHandle load = c10::Dispatcher::singleton().findSchemaOrThrow(
      "sgl_kernel::transfer_kv_per_layer_direct_pf_lf", "");
  c10::OperatorHandle backup = c10::Dispatcher::singleton().findSchemaOrThrow(
      "sgl_kernel::transfer_kv_all_layer_direct_lf_pf", "");

  void copy(const c10::OperatorHandle& op, const Tensors& src, const Tensors& dst,
            const at::Tensor& si, const at::Tensor& di, std::int64_t page,
            std::optional<std::int64_t> layer = {}) const {
    std::vector<c10::IValue> args{src, dst, si, di};
    if (layer) args.emplace_back(*layer);
    args.emplace_back(page);
    op.callBoxed(&args);
  }
};

void direct_only(const std::string& backend) {
  if (backend != "direct")
    throw std::invalid_argument("HiCache direct binding requires the direct IO backend");
}

void pinned_payloads(const Tensors& tensors) {
  for (const auto& tensor : tensors)
    if (tensor.numel() && !tensor.is_pinned())
      throw std::invalid_argument("HiCache DMA requires registered host payload storage");
}

std::shared_ptr<L2PoolBinding> binding(const std::shared_ptr<HostKVCache>& host,
                                      at::Device device, int layers, std::string layout) {
  auto result = std::make_shared<L2PoolBinding>();
  result->host_pool = host;
  result->device = device;
  result->layer_num = layers;
  result->layout = std::move(layout);
  result->prepare_transfer_indices = [](const auto& h, const auto& d, const auto& backend) {
    direct_only(backend);
    return std::make_pair(h, d);  // Non-compacting physical host pool
  };
  return result;
}

// The MLA and index pools share the direct operators, while index geometry is
// page-based and MLA geometry is token-based. No copy kernel lives here.
at::Tensor pointer_table(const Tensors& tensors, at::Device device);

// sgl_kernel.kvcacheio non-JIT MLA/index branches. Callers select C10
// explicitly; production must first resolve JIT/staged eligibility.
struct MLAOps {
  c10::OperatorHandle per_layer, load, backup;
  explicit MLAOps(const std::string& layout)
      : per_layer(c10::Dispatcher::singleton().findSchemaOrThrow(
            "sgl_kernel::transfer_kv_per_layer_mla", "")),
        load(c10::Dispatcher::singleton().findSchemaOrThrow(
            layout == "layer_first" ? "sgl_kernel::transfer_kv_per_layer_mla" :
                                      "sgl_kernel::transfer_kv_per_layer_mla_pf_lf", "")),
        backup(c10::Dispatcher::singleton().findSchemaOrThrow(
            layout == "layer_first" ? "sgl_kernel::transfer_kv_all_layer_mla" :
                                      "sgl_kernel::transfer_kv_all_layer_mla_lf_pf", "")) {}
  static void call(const c10::OperatorHandle& op, std::vector<c10::IValue> args) {
    // The kernel's default CUDA launch quotas, not model geometry.
    args.emplace_back(std::int64_t{2});
    args.emplace_back(std::int64_t{32});
    op.callBoxed(&args);
  }
};

struct LayerTransfer {
  LayerTransferBufferInfo device;
  at::Tensor host;
  Tensors host_layers;
  std::string layout;
  std::int64_t logical_page, copy_page;
  bool index_pages, kernel_backend;
  std::optional<DirectOps> direct;
  std::optional<MLAOps> kernel;
  MLATransferKernels jit;
  at::Tensor device_ptrs, host_ptrs, staging;
  std::int64_t row_bytes;
  // Paged/State host pools: rows convert in each transfer call.
  std::optional<PagedTransferPolicy> paged;

  // layer_hosts: per-layer host tensors of a layer_first pool that allocates
  // each layer separately; h is the first layer.
  LayerTransfer(LayerTransferBufferInfo d, at::Tensor h, std::string l,
      std::int64_t page, std::int64_t layers, std::int64_t width,
      at::ScalarType dtype, bool index, bool c10_kernel, MLATransferKernels j = {},
      Tensors layer_hosts = {}, std::optional<PagedTransferPolicy> paged_policy = {})
      : device(std::move(d)), host(std::move(h)), layout(std::move(l)),
        logical_page(page), index_pages(index), kernel_backend(c10_kernel), jit(std::move(j)),
        paged(std::move(paged_policy)) {
    if (!layer_hosts.empty() &&
        (layout != "layer_first" || layer_hosts.size() != std::size_t(layers) ||
         !host.is_same(layer_hosts.front())))
      throw std::invalid_argument("Per-layer host tensors require the layer_first layout");
    if (device.dcp_size < 1 || device.dcp_rank < 0 || device.dcp_rank >= device.dcp_size ||
        page <= 0 || page % device.dcp_size)
      throw std::invalid_argument("HiCache single-payload DCP geometry mismatch");
    copy_page = index ? 1 : page / device.dcp_size;
    if (layout != "layer_first" && layout != (c10_kernel ? "page_first" : "page_first_direct") &&
        !(c10_kernel && !index && layout == "page_unified"))
      throw std::invalid_argument("Unsupported single-payload host layout: " + layout);
    if (index && c10_kernel && width % 8)
      throw std::invalid_argument("Unsupported IO backend: kernel (index page stride must be divisible by 8)");
    if (c10_kernel) {
      if (layout == "page_unified") {
        if (!jit.unified_load || !jit.unified_backup)
          throw std::invalid_argument("page_unified MLA requires both packaged transfer entrypoints");
      } else if (!jit.one || (device.layer_sharded ? index : (!jit.all && !jit.staged)))
        kernel.emplace(layout);
    } else direct.emplace();
    if (device.target_layer_num < 1 || device.buffers.size() != std::size_t(layers) ||
        device.layer_mapping.size() != device.buffers.size() || device.buffers.empty())
      throw std::invalid_argument("HiCache single-payload layer count mismatch");
    std::vector<bool> seen(device.buffers.size());
    for (const auto& [layer, slot] : device.layer_mapping) {
      if (layer < 0 || slot < 0 || slot >= layers || seen[slot])
        throw std::invalid_argument("HiCache layer mapping must cover each physical buffer once");
      seen[slot] = true;
    }
    const auto& first = device.buffers.front();
    for (const auto& t : device.buffers) {
      if (!t.defined() || !t.is_cuda() || t.device() != first.device() ||
          t.dim() < 2 || t.size(0) < 1 || t.numel() / t.size(0) != width ||
          t.scalar_type() != dtype || !t[0].is_contiguous() ||
          (((c10_kernel && bool(kernel)) || layout == "page_first_direct" ||
            layout == "page_unified" || bool(jit.staged)) &&
           !t.is_contiguous()) || t.stride(0) != first.stride(0))
        throw std::invalid_argument("HiCache single-payload tensor geometry/device mismatch");
    }
    pinned_payloads(layer_hosts.empty() ? Tensors{host} : layer_hosts);
    row_bytes = width * host.element_size();
    if (!layer_hosts.empty()) host_layers = std::move(layer_hosts);
    else if (layout == "layer_first" || (kernel_backend && layout == "page_first"))
      for (std::int64_t slot = 0; slot < layers; ++slot)
        host_layers.push_back(layout == "layer_first" ? host[slot] : host.select(1, slot));
    // The token copy reads device/host pointer tables even under direct IO
    // (host table only for layer_first).
    if (!c10_kernel && paged && paged->token_copy) {
      c10::cuda::CUDAGuard guard(first.device());
      device_ptrs = pointer_table(device.buffers, first.device());
      if (layout == "layer_first") host_ptrs = pointer_table(host_layers, first.device());
    }
    if (c10_kernel) {
      c10::cuda::CUDAGuard guard(first.device());
      device_ptrs = pointer_table(device.buffers, first.device());
      if (layout == "layer_first" || jit.all) host_ptrs = pointer_table(host_layers, first.device());
      if (jit.staged) {
        const auto tokens = std::min<std::int64_t>(host.size(0) / copy_page, 64) * copy_page;
        staging = at::empty({tokens, layers, width}, first.options());
      }
      if (jit.unified_backup)
        staging = at::empty({std::min<std::int64_t>(host.size(0), 64), layers, copy_page, width},
                            first.options());
    }
  }

  void require_backend(const std::string& backend) const {
    if (backend != (kernel_backend ? "kernel" : "direct"))
      throw std::invalid_argument("Single-payload transfer backend differs from its resolved binding");
  }

  // Converts to page indices, per call. False selects the token-granular copy
  // for an unaligned transfer.
  bool page_rows(at::Tensor& h, at::Tensor& d) const {
    if (h.numel() != d.numel())
      throw std::invalid_argument(paged->name + " transfer index size mismatch: host=" +
          std::to_string(h.numel()) + ", device=" + std::to_string(d.numel()));
    if (h.numel() % logical_page || d.numel() % logical_page) {
      if (paged->page_aligned_only)
        throw std::invalid_argument(paged->name + " expects page-aligned indices: got " +
            std::to_string(h.numel()) + " host and " + std::to_string(d.numel()) +
            " device indices for page size " + std::to_string(logical_page) + ".");
      if (!paged->token_copy)
        throw std::invalid_argument(paged->name +
            " has no packaged token-granular transfer for its page geometry");
      if (layout != "layer_first")
        throw std::invalid_argument(paged->name +
            " token-granular transfers require the layer_first host layout");
      return false;
    }
    h = at::floor_divide(h.reshape({-1, logical_page}).select(1, 0), logical_page);
    d = at::floor_divide(d.reshape({-1, logical_page}).select(1, 0), logical_page);
    return true;
  }

  std::pair<at::Tensor, at::Tensor> indices(const at::Tensor& h, const at::Tensor& d,
                                          const std::string& backend) const {
    require_backend(backend);
    if (paged) return {h, d};
    if (index_pages) {
      // Index pages use the FULL logical page, including DCP.
      if (!h.numel()) return {h, d};
      if (h.numel() % logical_page)
        throw std::invalid_argument("Index buffer transfer expects page-aligned indices for DSA.");
      return {at::floor_divide(h.reshape({-1, logical_page}).select(1, 0), logical_page),
              at::floor_divide(d.reshape({-1, logical_page}).select(1, 0), logical_page)};
    }
    if (device.dcp_size == 1) return {h, d};
    return {at::floor_divide(h.slice(0, device.dcp_rank, h.numel(), device.dcp_size), device.dcp_size),
            at::floor_divide(d.slice(0, device.dcp_rank, d.numel(), device.dcp_size), device.dcp_size)};
  }

  void backup(const at::Tensor& host_indices, const at::Tensor& device_indices,
              const std::string& backend) const {
    require_backend(backend);
    auto h = host_indices, d = device_indices;
    if (paged) {
      if (!h.numel() && !d.numel()) return;
      if (!page_rows(h, d)) {
        const auto device_type = device_ptrs.device();
        paged->token_copy(device_ptrs, host_ptrs, d.to(device_type, at::kLong),
                          h.to(device_type, at::kLong));
        return;
      }
    }
    if (kernel_backend) {
      if (jit.unified_backup) {
        if (device.layer_sharded)
          throw std::invalid_argument("Layer-sharded HiCache backup does not support layout: " + layout);
        jit.unified_backup(device_ptrs,
            at::floor_divide(d.slice(0, 0, d.numel(), copy_page), copy_page),
            at::floor_divide(h.slice(0, 0, h.numel(), copy_page), copy_page), staging, host);
        return;
      }
      if (!device.layer_sharded && jit.staged) {
        const auto pages = d.slice(0, 0, d.numel(), copy_page).contiguous();
        const auto capacity = staging.size(0) / copy_page;
        for (std::int64_t begin = 0; begin < pages.numel(); begin += capacity) {
          const auto count = std::min(capacity, pages.numel() - begin);
          jit.staged(host.view({host.size(0), std::int64_t(device.buffers.size()), -1}),
              h.slice(0, begin * copy_page, (begin + count) * copy_page),
              staging.slice(0, 0, count * copy_page), pages.slice(0, begin, begin + count),
              device_ptrs, copy_page);
        }
        return;
      }
      const auto hi = h.to(device_ptrs.device(), at::kLong, true);
      if (device.layer_sharded) {
        if (layout != "layer_first" && !jit.one)
          throw std::invalid_argument(index_pages ?
              "Layer-sharded DSA indexer HiCache backup with page_first layout is not supported without a per-layer LF->PF kernel." :
              "Layer-sharded MLA HiCache backup with page_first layout requires the JIT one-layer kernel.");
        for (const auto& [layer, slot] : device.layer_mapping) {
          if (jit.one) {
            const auto width = row_bytes / host.element_size();
            jit.one(host_layers[slot].view({-1, width}), hi,
                    device.buffers[slot].view({-1, width}), d);
          } else MLAOps::call(kernel->per_layer, {device.buffers[slot], host_layers[slot], d, hi, row_bytes});
        }
      } else if (jit.all) {
        jit.all(host_ptrs, hi, device_ptrs, d,
            device.buffers.front().stride(0) * device.buffers.front().element_size(),
            row_bytes * (layout == "layer_first" ? 1 : std::int64_t(device.buffers.size())));
      } else {
        std::vector<c10::IValue> args{device_ptrs, layout == "layer_first" ? host_ptrs : host, d, hi, row_bytes};
        if (layout != "layer_first") args.emplace_back(row_bytes * std::int64_t(device.buffers.size()));
        args.emplace_back(std::int64_t(device.buffers.size()));
        MLAOps::call(kernel->backup, std::move(args));
      }
      return;
    }
    if (device.layer_sharded) {
      if (layout != "layer_first")
        throw std::invalid_argument("Layer-sharded direct HiCache backup only supports layer_first layout, got " + layout);
      for (const auto& [layer, slot] : device.layer_mapping)
        direct->copy(direct->same, {device.buffers[slot]}, {host_layers[slot]}, d, h, copy_page);
    } else if (layout == "layer_first") {
      direct->copy(direct->same, device.buffers, host_layers, d, h, copy_page);
    } else {
      direct->copy(direct->backup, device.buffers, {host}, d, h, copy_page);
    }
  }

  void load(const at::Tensor& host_indices, const at::Tensor& device_indices, int layer,
            const std::string& backend, bool draft) const {
    require_backend(backend);
    const auto it = device.layer_mapping.find(layer);
    if (!draft && (layer >= device.target_layer_num || it == device.layer_mapping.end())) return;
    if (it == device.layer_mapping.end())
      throw std::invalid_argument("HiCache packed draft has no physical layer");
    const auto slot = it->second;
    auto h = host_indices, d = device_indices;
    if (paged) {
      if (!h.numel() && !d.numel()) return;
      if (!page_rows(h, d)) {
        const auto device_type = device_ptrs.device();
        paged->token_copy(host_ptrs.slice(0, slot, slot + 1), device_ptrs.slice(0, slot, slot + 1),
                          h.to(device_type, at::kLong), d.to(device_type, at::kLong));
        return;
      }
    }
    if (kernel_backend) {
      const auto hi = h.to(device_ptrs.device(), at::kLong, true);
      if (jit.unified_load) {
        jit.unified_load(device.buffers[slot], host, hi, d, slot);
        return;
      }
      if (jit.one) {
        const auto width = row_bytes / host.element_size();
        jit.one(device.buffers[slot].view({-1, width}), d,
                host_layers[slot].view({-1, width}), hi);
        return;
      }
      std::vector<c10::IValue> args{layout == "layer_first" ? host_layers[slot] : host,
                                  device.buffers[slot], hi, d};
      if (layout != "layer_first") args.emplace_back(std::int64_t{slot});
      args.emplace_back(row_bytes);
      if (layout != "layer_first") args.emplace_back(row_bytes * std::int64_t(device.buffers.size()));
      MLAOps::call(kernel->load, std::move(args));
    } else if (layout == "layer_first")
      direct->copy(direct->same, {host_layers[slot]}, {device.buffers[slot]}, h, d, copy_page);
    else
      direct->copy(direct->load, {host}, {device.buffers[slot]}, h, d, copy_page, slot);
  }
};

std::shared_ptr<const L2PoolBinding> make_layer_binding(
    std::shared_ptr<HostKVCache> host, std::shared_ptr<LayerTransfer> transfer) {
  auto result = binding(host, transfer->device.buffers.front().device(),
                        transfer->device.target_layer_num, transfer->layout);
  result->dcp_size = transfer->device.dcp_size;
  result->can_use_write_back_jit = bool(transfer->jit.staged) || bool(transfer->jit.unified_backup);
  result->prepare_transfer_indices = [transfer](const auto& h, const auto& d, const auto& b) {
    return transfer->indices(h, d, b);
  };
  result->backup_from_device_all_layer_physical = [transfer](const auto& h, const auto& d, const auto& b) {
    transfer->backup(h, d, b);
  };
  result->load_to_device_per_layer_physical = [transfer](const auto& h, const auto& d, int l,
                                                       const auto& b, bool draft) {
    transfer->load(h, d, l, b, draft);
  };
  return result;
}

// C10 branch: resolve only the selected layout's two operators.
struct MHAOps {
  c10::OperatorHandle load, backup;
  explicit MHAOps(const std::string& layout)
      : load(c10::Dispatcher::singleton().findSchemaOrThrow(
          ("sgl_kernel::transfer_kv_per_layer" +
           std::string(layout == "layer_first" ? "" : layout == "page_first" ? "_pf_lf" : "_ph_lf")).c_str(), "")),
        backup(c10::Dispatcher::singleton().findSchemaOrThrow(
          ("sgl_kernel::transfer_kv_all_layer" +
           std::string(layout == "layer_first" ? "" : layout == "page_first" ? "_lf_pf" : "_lf_ph")).c_str(), "")) {}
  void call(bool to_device, std::vector<c10::IValue> args) const {
    // The kvcacheio kernels' default CUDA launch quotas.
    args.emplace_back(std::int64_t{2});
    args.emplace_back(std::int64_t{32});
    (to_device ? load : backup).callBoxed(&args);
  }
};

at::Tensor pointer_table(const Tensors& tensors, at::Device device) {
  std::vector<std::int64_t> pointers;
  for (const auto& t : tensors) {
    void* pointer = t.data_ptr();
    if (t.device().is_cpu()) {
      // Registered host storage may have a distinct device-visible address; do
      // not assume unified virtual addressing.
      C10_CUDA_CHECK(cudaHostGetDevicePointer(&pointer, pointer, 0));
    }
    pointers.push_back(reinterpret_cast<std::uintptr_t>(pointer));
  }
  return at::tensor(pointers, at::TensorOptions().dtype(at::kLong)).to(device, at::kUInt64);
}

struct MHATransfer {
  std::shared_ptr<MHATokenToKVPoolHost> host;
  MHATransferBufferInfo device;
  std::optional<DirectOps> direct;
  std::optional<MHAOps> kernel;
  bool kernel_backend;
  MHATransferKernels jit;
  at::Tensor staging_k, staging_v, staging_unified;
  Tensors host_buffers, device_buffers, host_layers;
  at::Tensor device_k_ptrs, device_v_ptrs, host_k_ptrs, host_v_ptrs;

  MHATransfer(std::shared_ptr<MHATokenToKVPoolHost> h, MHATransferBufferInfo d,
              bool c10_kernel, MHATransferKernels j = {})
      : host(std::move(h)), device(std::move(d)), kernel_backend(c10_kernel),
        jit(std::move(j)), host_buffers(host->get_hybrid_pool_buffer()) {
    const auto& g = host->geometry();
    const auto& layout = host->layout();
    if (c10_kernel) {
      if (layout == "page_unified") {
        if (!jit.unified_load || !jit.unified_backup)
          throw std::invalid_argument("page_unified requires both packaged transfer entrypoints");
      } else if (layout != "layer_first" && layout != "page_first" && layout != "page_head")
        throw std::invalid_argument("Unsupported C10 MHA host layout: " + layout);
      if (layout != "page_unified" && (!jit.load || (!jit.backup && !jit.staged))) kernel.emplace(layout);
    } else {
      if (layout != "layer_first" && layout != "page_first_direct")
        throw std::invalid_argument("Unsupported direct MHA host layout: " + layout);
      direct.emplace();
    }
    if (device.k_buffers.size() != static_cast<std::size_t>(g.layers) ||
        device.v_buffers.size() != device.k_buffers.size() ||
        device.target_layer_num < 1 || device.target_layer_num > g.layers)
      throw std::invalid_argument("MHA transfer target/packed layer count mismatch");
    const auto first = device.k_buffers.front();
    for (const auto& group : {device.k_buffers, device.v_buffers})
      for (const auto& t : group) {
        if (!t.defined() || !t.is_cuda() || t.device() != first.device() ||
            t.dim() != 3 || t.size(0) != first.size(0) || t.size(1) != g.heads ||
            t.size(2) != g.head_dim || t.scalar_type() != g.dtype ||
            t.stride(2) != 1 || t.stride(1) != g.head_dim ||
            (((c10_kernel && (!jit.load || (!jit.backup && !jit.staged))) ||
              layout == "page_first_direct" || bool(jit.staged)) && !t.is_contiguous()) ||
            t.stride(0) != first.stride(0))
          throw std::invalid_argument("MHA transfer tensor geometry/device/row stride mismatch");
        device_buffers.push_back(t);
      }
    pinned_payloads(host_buffers);
    if (layout == "layer_first" || (kernel_backend && layout == "page_first"))
      for (const auto& t : host_buffers)
        for (std::int64_t l = 0; l < g.layers; ++l)
          host_layers.push_back(layout == "layer_first" ? t[l] : t.select(1, l));
    if (kernel_backend) {
      c10::cuda::CUDAGuard guard(first.device());
      device_k_ptrs = pointer_table(device.k_buffers, first.device());
      device_v_ptrs = pointer_table(device.v_buffers, first.device());
      if (layout == "layer_first" || bool(jit.backup)) {
        host_k_ptrs = pointer_table(Tensors(host_layers.begin(), host_layers.begin() + g.layers), first.device());
        host_v_ptrs = pointer_table(Tensors(host_layers.begin() + g.layers, host_layers.end()), first.device());
      }
    }
    if (jit.staged) {
      const auto tokens = std::min<std::int64_t>(host->logical_size() / host->logical_page_size(), 64) * host->logical_page_size();
      staging_k = at::empty({tokens, g.layers, g.heads * g.head_dim}, first.options());
      staging_v = at::empty_like(staging_k);
    }
    if (layout == "page_unified") {
      auto shape = host_buffers[0].sizes().vec();
      shape[0] = std::min<std::int64_t>(shape[0], 64);
      staging_unified = at::empty(shape, first.options());
    }
  }
  void require_backend(const std::string& backend) const {
    if (backend != (kernel_backend ? "kernel" : "direct"))
      throw std::invalid_argument("MHA transfer backend differs from its resolved binding");
  }
  void geometry_args(std::vector<c10::IValue>& args, bool to_device, int layer) const {
    const auto& g = host->geometry();
    const auto bytes = g.heads * g.head_dim * static_cast<std::int64_t>(host_buffers.front().element_size());
    if (to_device && host->layout() != "layer_first") args.emplace_back(std::int64_t{layer});
    args.emplace_back(bytes);
    if (host->layout() != "layer_first") args.emplace_back(bytes * g.layers);
    if (!to_device) args.emplace_back(g.layers);
    if (host->layout() == "page_head") {
      args.emplace_back(host->logical_page_size());
      args.emplace_back(g.heads);
    }
  }
  void backup(const at::Tensor& h, const at::Tensor& d, const std::string& backend) const {
    require_backend(backend);
    if (kernel_backend) {
      const auto& g = host->geometry();
      if (jit.unified_backup) {
        const auto page = host->logical_page_size();
        jit.unified_backup(device_k_ptrs, device_v_ptrs,
            at::floor_divide(d.slice(0, 0, d.numel(), page), page),
            at::floor_divide(h.slice(0, 0, h.numel(), page), page),
            staging_unified, host_buffers[0]);
        return;
      }
      if (jit.staged) {
        const auto page = host->logical_page_size();
        auto pages = d.slice(0, 0, d.numel(), page).contiguous();
        const auto capacity = staging_k.size(0) / page;
        for (std::int64_t begin = 0; begin < pages.numel(); begin += capacity) {
          const auto count = std::min(capacity, pages.numel() - begin);
          jit.staged(host_buffers[0].view({host->logical_size(), g.layers, -1}),
              host_buffers[1].view({host->logical_size(), g.layers, -1}),
              h.slice(0, begin * page, (begin + count) * page),
              staging_k.slice(0, 0, count * page), staging_v.slice(0, 0, count * page),
              pages.slice(0, begin, begin + count), device_k_ptrs, device_v_ptrs, page);
        }
        return;
      }
      auto hi = h.to(device_k_ptrs.device(), at::kLong, true);
      if (jit.backup) {
        const auto bytes = g.heads * g.head_dim * host_buffers[0].element_size();
        jit.backup(host_k_ptrs, host_v_ptrs, hi, device_k_ptrs, device_v_ptrs, d,
            device.k_buffers[0].stride(0) * device.k_buffers[0].element_size(),
            bytes * (host->layout() == "layer_first" ? 1 : g.layers));
        return;
      }
      std::vector<c10::IValue> args{device_k_ptrs,
          host->layout() == "layer_first" ? host_k_ptrs : host_buffers[0], device_v_ptrs,
          host->layout() == "layer_first" ? host_v_ptrs : host_buffers[1], d, hi};
      geometry_args(args, false, 0);
      kernel->call(false, std::move(args));
    } else if (host->layout() == "layer_first")
      direct->copy(direct->same, device_buffers, host_layers, d, h, host->logical_page_size());
    else
      direct->copy(direct->backup, device_buffers, host_buffers, d, h, host->logical_page_size());
  }
  void load(const at::Tensor& h, const at::Tensor& d, int layer,
            const std::string& backend, bool draft) const {
    require_backend(backend);
    if (!draft && (layer < 0 || layer >= device.target_layer_num)) return;
    Tensors dst{device.k_buffers.at(layer), device.v_buffers.at(layer)};
    if (kernel_backend) {
      auto hi = h.to(dst[0].device(), at::kLong, true);
      if (jit.unified_load) {
        jit.unified_load(dst[0], dst[1], host_buffers[0], hi, d, layer);
        return;
      }
      if (jit.load) {
        const auto& g = host->geometry();
        const auto width = g.heads * g.head_dim;
        jit.load(dst[0].view({-1, width}), dst[1].view({-1, width}), d,
            host_layers.at(layer).view({-1, width}),
            host_layers.at(g.layers + layer).view({-1, width}), hi);
        return;
      }
      std::vector<c10::IValue> args{
          host->layout() == "layer_first" ? host_buffers[0][layer] : host_buffers[0], dst[0],
          host->layout() == "layer_first" ? host_buffers[1][layer] : host_buffers[1], dst[1], hi, d};
      geometry_args(args, true, layer);
      kernel->call(true, std::move(args));
    } else if (host->layout() == "layer_first")
      direct->copy(direct->same, {host_buffers[0][layer], host_buffers[1][layer]}, dst,
                   h, d, host->logical_page_size());
    else
      direct->copy(direct->load, host_buffers, dst, h, d, host->logical_page_size(), layer);
  }
};

// Per-layer tensors keep the owning target/draft storage alive. Slot state
// lacks a layer axis and is copied before layer zero's completion event.
struct MambaTransfer {
  std::shared_ptr<MambaPoolHost> host;
  std::optional<DirectOps> ops;
  MambaTransferKernels kernels;
  Tensors device_ptrs;
  Tensors host_buffers, slot_device;
  std::vector<Tensors> layers;  // temporal, conv_0, ...; target then drafts

  explicit MambaTransfer(std::shared_ptr<MambaPoolHost> h, MambaTransferKernels k = {})
      : host(std::move(h)), kernels(std::move(k)), host_buffers(host->get_hybrid_pool_buffer()) {
    if (bool(kernels.load) != bool(kernels.backup))
      throw std::invalid_argument("Mamba kernel binding requires both transfer entrypoints");
    if (!kernels.load) ops.emplace();
    const auto& infos = host->buffer_infos();
    const auto device = infos.front().temporal.device();
    if (!device.is_cuda()) throw std::invalid_argument("Mamba DMA requires CUDA device state");
    pinned_payloads(host_buffers);
    layers.resize(1 + infos.front().conv.size());
    for (const auto& info : infos) {
      Tensors components{info.temporal};
      components.insert(components.end(), info.conv.begin(), info.conv.end());
      for (std::size_t c = 0; c < components.size(); ++c)
        for (std::int64_t l = 0; l < components[c].size(0); ++l)
          layers[c].push_back(components[c][l]);
      slot_device.insert(slot_device.end(), info.extra_checkpoint_buffers.begin(),
                         info.extra_checkpoint_buffers.end());
    }
    if (kernels.load)
      for (const auto& component : layers) device_ptrs.push_back(pointer_table(component));
  }

  static at::Tensor pointer_table(const Tensors& tensors) {
    std::vector<std::int64_t> pointers;
    for (const auto& t : tensors)
      pointers.push_back(reinterpret_cast<std::uintptr_t>(t.data_ptr()));
    return at::tensor(pointers, at::TensorOptions().dtype(at::kLong))
        .to(tensors.front().device(), at::kUInt64);
  }
  void require_backend(const std::string& backend) const {
    if (backend != (kernels.load ? "kernel" : "direct"))
      throw std::invalid_argument("Mamba transfer backend differs from its resolved binding");
  }
  void copy_backup(const Tensors& source, const at::Tensor& destination,
      const at::Tensor& d, const at::Tensor& h, const at::Tensor& ptrs) const {
    if (kernels.backup) {
      const auto bytes = source.front()[0].numel() * source.front().element_size();
      kernels.backup(ptrs, destination, d, h.to(d.device(), at::kLong, true),
                     bytes, bytes * source.size(), source.size());
    } else {
      ops->copy(ops->backup, source, {destination}, d, h, 1);
    }
  }
  void copy_load(const at::Tensor& source, const at::Tensor& destination,
      const at::Tensor& h, const at::Tensor& d, int layer) const {
    if (kernels.load) {
      const auto bytes = destination[0].numel() * destination.element_size();
      kernels.load(source, destination, h.to(d.device(), at::kLong, true), d,
                   layer, bytes, bytes * layers.front().size());
    } else {
      ops->copy(ops->load, {source}, {destination}, h, d, 1, layer);
    }
  }

  static bool slots_are_strided(const at::Tensor& t) {
    return t.size(0) > 0 && t.stride(0) != t[0].numel();
  }
  void slots(const at::Tensor& h, const at::Tensor& d, bool to_device) const {
    for (std::size_t s = 0; s < slot_device.size(); ++s) {
      auto state = slot_device[s], host_state = host_buffers[layers.size() + s];
      auto di = d.reshape({-1}).to(state.device(), at::kLong);
      auto hi = h.reshape({-1}).to(at::kCPU, at::kLong);
      if (to_device)
        state.index_copy_(0, di, host_state.index_select(0, hi).to(state.device()));
      else
        host_state.index_copy_(0, hi, state.index_select(0, di).to(at::kCPU));
    }
  }
  void backup(const at::Tensor& h, const at::Tensor& d, const std::string& backend) const {
    require_backend(backend);
    const auto hi = kernels.backup ? h.to(d.device(), at::kLong, true) : h;
    if (d.numel())
      for (std::size_t c = 0; c < layers.size(); ++c) {
        if (!host_buffers[c].numel()) continue;
        const auto& source = layers[c];
        if (slots_are_strided(source.front())) {
          Tensors gathered;
          for (const auto& t : source) gathered.push_back(t.index_select(0, d.to(t.device())));
          auto staged = at::stack(gathered);
          Tensors refs;
          for (std::int64_t l = 0; l < staged.size(0); ++l) refs.push_back(staged[l]);
          // The direct operator accepts GPU indices, copying them to CPU.
          copy_backup(refs, host_buffers[c],
              at::arange(staged.size(1), d.options().device(staged.device())), hi,
              kernels.backup ? pointer_table(refs) : at::Tensor{});
        } else {
          copy_backup(source, host_buffers[c], d, hi,
                      kernels.backup ? device_ptrs[c] : at::Tensor{});
        }
      }
    slots(hi, d, false);
  }
  void load(const at::Tensor& h, const at::Tensor& d, int layer,
            const std::string& backend) const {
    require_backend(backend);
    if (layer == 0) slots(h, d, true);
    if (!h.numel()) return;
    for (std::size_t c = 0; c < layers.size(); ++c) {
      if (!host_buffers[c].numel()) continue;
      auto dst = layers[c].at(layer);
      if (slots_are_strided(dst)) {
        auto shape = dst.sizes().vec();
        shape[0] = d.numel();
        auto staged = at::empty(shape, dst.options());
        copy_load(host_buffers[c], staged, h,
                  at::arange(d.numel(), d.options().device(dst.device())), layer);
        dst.index_copy_(0, d.to(dst.device()), staged);
      } else {
        copy_load(host_buffers[c], dst, h, d, layer);
      }
    }
  }
};
}  // namespace

namespace {
std::shared_ptr<const L2PoolBinding> make_mha_binding(
    std::shared_ptr<MHATokenToKVPoolHost> host, MHATransferBufferInfo device, bool kernel,
    MHATransferKernels jit = {}) {
  if (!host) throw std::invalid_argument("Missing MHA host pool");
  auto transfer = std::make_shared<MHATransfer>(host, std::move(device), kernel, std::move(jit));
  auto result = binding(host, transfer->device.k_buffers.front().device(),
                        transfer->device.target_layer_num, host->layout());
  result->can_use_write_back_jit = bool(transfer->jit.staged) || bool(transfer->jit.unified_backup);
  result->prepare_transfer_indices = [transfer](const auto& h, const auto& d, const auto& b) {
    transfer->require_backend(b);
    return std::make_pair(h, d);
  };
  result->backup_from_device_all_layer_physical = [transfer](const auto& h, const auto& d, const auto& b) {
    transfer->backup(h, d, b);
  };
  result->load_to_device_per_layer_physical = [transfer](const auto& h, const auto& d, int l,
                                                        const auto& b, bool draft) {
    transfer->load(h, d, l, b, draft);
  };
  return result;
}

// namespace retained for both typed factory helpers.
std::shared_ptr<const L2PoolBinding> make_mamba_binding(
    std::shared_ptr<MambaPoolHost> host, MambaTransferKernels kernels) {
  if (!host) throw std::invalid_argument("Missing Mamba host pool");
  auto transfer = std::make_shared<MambaTransfer>(host, std::move(kernels));
  const auto& target = host->buffer_infos().front().temporal;
  auto result = binding(host, target.device(), target.size(0), host->layout());
  result->prepare_transfer_indices = [transfer](const auto& h, const auto& d, const auto& b) {
    transfer->require_backend(b);
    return std::make_pair(h, d);
  };
  // Kernel backup consumes CUDA indices even for a page-first host pool.
  // Upload them with the other indices before entering the write stream.
  result->backup_from_device_all_layer_physical = [transfer](const auto& h, const auto& d, const auto& b) {
    transfer->backup(h, d, b);
  };
  result->load_to_device_per_layer_physical = [transfer](const auto& h, const auto& d, int l,
                                                        const auto& b, bool) {
    transfer->load(h, d, l, b);
  };
  return result;
}
}  // namespace

std::shared_ptr<const L2PoolBinding> make_mha_direct_l2_binding(
    std::shared_ptr<MHATokenToKVPoolHost> host, MHATransferBufferInfo device) {
  return make_mha_binding(std::move(host), std::move(device), false);
}
namespace {
std::shared_ptr<const L2PoolBinding> make_mla_binding(
    std::shared_ptr<MLATokenToKVPoolHost> host, LayerTransferBufferInfo device, bool kernel,
    MLATransferKernels kernels = {}) {
  if (!host) throw std::invalid_argument("Missing MLA host pool");
  const auto& g = host->geometry();
  auto transfer = std::make_shared<LayerTransfer>(std::move(device), host->kv_buffer(),
      host->layout(), host->logical_page_size(), g.layers, g.kv_cache_dim, g.dtype, false, kernel,
      std::move(kernels));
  return make_layer_binding(std::move(host), std::move(transfer));
}
std::shared_ptr<const L2PoolBinding> make_index_binding(
    std::shared_ptr<DSAIndexerPoolHost> host, LayerTransferBufferInfo device, bool kernel,
    MLATransferKernels kernels = {}) {
  if (!host) throw std::invalid_argument("Missing index host pool");
  const auto& g = host->geometry();
  auto transfer = std::make_shared<LayerTransfer>(std::move(device), host->index_k_with_scale_buffer(),
      host->layout(), host->logical_page_size(), g.layers, g.page_stride_bytes, at::kByte, true, kernel,
      std::move(kernels));
  return make_layer_binding(std::move(host), std::move(transfer));
}
}  // namespace
std::shared_ptr<const L2PoolBinding> make_mla_kernel_l2_binding(
    std::shared_ptr<MLATokenToKVPoolHost> host, LayerTransferBufferInfo device,
    MLATransferKernels kernels) {
  return make_mla_binding(std::move(host), std::move(device), true, std::move(kernels));
}
std::shared_ptr<const L2PoolBinding> make_index_kernel_l2_binding(
    std::shared_ptr<DSAIndexerPoolHost> host, LayerTransferBufferInfo device,
    MLATransferKernels kernels) {
  return make_index_binding(std::move(host), std::move(device), true, std::move(kernels));
}
std::shared_ptr<const L2PoolBinding> make_mla_direct_l2_binding(
    std::shared_ptr<MLATokenToKVPoolHost> host, LayerTransferBufferInfo device) {
  return make_mla_binding(std::move(host), std::move(device), false);
}
std::shared_ptr<const L2PoolBinding> make_mla_c10_l2_binding(
    std::shared_ptr<MLATokenToKVPoolHost> host, LayerTransferBufferInfo device) {
  return make_mla_binding(std::move(host), std::move(device), true);
}
std::shared_ptr<const L2PoolBinding> make_index_direct_l2_binding(
    std::shared_ptr<DSAIndexerPoolHost> host, LayerTransferBufferInfo device) {
  return make_index_binding(std::move(host), std::move(device), false);
}
std::shared_ptr<const L2PoolBinding> make_index_c10_l2_binding(
    std::shared_ptr<DSAIndexerPoolHost> host, LayerTransferBufferInfo device) {
  return make_index_binding(std::move(host), std::move(device), true);
}
std::shared_ptr<const L2PoolBinding> make_mha_c10_l2_binding(
    std::shared_ptr<MHATokenToKVPoolHost> host, MHATransferBufferInfo device) {
  return make_mha_binding(std::move(host), std::move(device), true);
}
std::shared_ptr<const L2PoolBinding> make_mha_kernel_l2_binding(
    std::shared_ptr<MHATokenToKVPoolHost> host, MHATransferBufferInfo device,
    MHATransferKernels kernels) {
  return make_mha_binding(std::move(host), std::move(device), true, std::move(kernels));
}
std::shared_ptr<const L2PoolBinding> make_mamba_direct_l2_binding(std::shared_ptr<MambaPoolHost> host) {
  return make_mamba_binding(std::move(host), {});
}
namespace {
std::shared_ptr<const L2PoolBinding> make_paged_binding(std::shared_ptr<PagedHostPool> host,
    LayerTransferBufferInfo device, bool kernel, MLATransferKernels kernels,
    PagedTransferPolicy policy) {
  if (!host) throw std::invalid_argument("Missing paged host pool");
  if (policy.slot_page_size != host->logical_page_size())
    throw std::invalid_argument(policy.name + " transfer page differs from its host pool");
  const auto& g = host->geometry();
  auto buffers = host->get_hybrid_pool_buffer();
  const bool per_layer = host->layout() == "layer_first";
  auto transfer = std::make_shared<LayerTransfer>(std::move(device), buffers.front(),
      host->layout(), host->logical_page_size(), g.layers, g.item_bytes, at::kByte, true, kernel,
      std::move(kernels), per_layer ? buffers : Tensors{}, std::move(policy));
  return make_layer_binding(std::move(host), std::move(transfer));
}
}  // namespace
std::shared_ptr<const L2PoolBinding> make_paged_kernel_l2_binding(
    std::shared_ptr<PagedHostPool> host, LayerTransferBufferInfo device,
    MLATransferKernels kernels, PagedTransferPolicy policy) {
  return make_paged_binding(std::move(host), std::move(device), true,
                            std::move(kernels), std::move(policy));
}
std::shared_ptr<const L2PoolBinding> make_paged_direct_l2_binding(
    std::shared_ptr<PagedHostPool> host, LayerTransferBufferInfo device,
    PagedTransferPolicy policy) {
  return make_paged_binding(std::move(host), std::move(device), false, {}, std::move(policy));
}
std::shared_ptr<const L2PoolBinding> make_logical_l2_binding(
    std::shared_ptr<HostKVCache> host, at::Device device) {
  auto* logical = dynamic_cast<LogicalHostPool*>(host.get());
  if (!logical || !device.is_cuda())
    throw std::invalid_argument("Logical HiCache binding requires a logical anchor on CUDA");
  auto result = std::make_shared<L2PoolBinding>();
  result->host_pool = std::move(host);
  result->device = device;
  result->layer_num = 1;
  result->layout = logical->layout();
  result->can_use_write_back_jit = true;
  result->prepare_transfer_indices = [](const auto& h, const auto& d, const auto&) {
    return std::make_pair(h, d);
  };
  result->backup_from_device_all_layer_physical = [](const auto&, const auto&, const auto&) {};
  result->load_to_device_per_layer_physical = [](const auto&, const auto&, int, const auto&, bool) {};
  return result;
}
std::shared_ptr<const L2PoolBinding> make_mamba_kernel_l2_binding(
    std::shared_ptr<MambaPoolHost> host, MambaTransferKernels kernels) {
  if (!kernels.load || !kernels.backup)
    throw std::invalid_argument("Missing packaged Mamba transfer kernels");
  return make_mamba_binding(std::move(host), std::move(kernels));
}
}  // namespace qvac_grid
