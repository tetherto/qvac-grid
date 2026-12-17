#pragma once

#include "qvac_grid/layers/attention/attention_backend.h"
#include "qvac_grid/layers/attention/flashinfer_paged_attention.h"
#include "qvac_grid/layers/attention/triton_paged_attention.h"

#include <map>
#include <optional>

namespace qvac_grid {
class AttentionBackendRegistry;
struct FullAttentionBatch;
// Host query/KV indptrs and last-page lengths of a forward batch. The
// request-to-token indexing runs on the device (create_flashinfer_kv_indices);
// no model-specific shapes live here.
struct PagedAttentionIndptr {
  at::Tensor qo, kv, last;
  std::int64_t tokens;
};
PagedAttentionIndptr paged_attention_indptr(const ForwardBatch& batch, std::int64_t page_size = 1);
// Target model's view of an already planned generic speculative verify.
// Plans and CSR/masks remain owned by the target backend and TreeSpecInput.
FullAttentionBatch speculative_full_attention_batch(
    const ForwardBatch&, AttentionBackend& backend);
// Existing EAGLE plans have equal query rows per request. Keep the verify
// tile hint identical during warmup, capture and replay; other modes use 0.
std::int64_t paged_attention_verify_q_len(const at::Tensor& qo, ForwardMode mode);
struct PagedAttentionGeometry {
  std::string module;
  at::Device device;
  std::int64_t heads, kv_heads, head_dim, page_size;
  bool is_multimodal = true;
  // Q/K/V dtype of text prefill through FlashInfer's ragged wrapper; unset when
  // the model does not run ragged prefill.
  std::optional<at::ScalarType> ragged_dtype;
  at::Tensor req_to_token;
  // Window of the sliding-window layers; unset without them. Window layers
  // read window_read() and run the SWA module `swa_module`.
  std::optional<std::int64_t> sliding_window_size;
  std::string swa_module;
  // A full-attention layer beside the window layers, which needs a second,
  // full-attention wrapper.
  bool has_full_attention_layers = true;
};
class PagedAttentionKvPool;
struct PagedAttentionBackendParameters {
  const PackageKernels& kernels;
  PagedAttentionGeometry geometry;
  // Backend-owned KV access for layers that pass no forward arguments, as
  // draft models do; layer id -> pool layer slot.
  PagedAttentionKvPool* kv_pool = nullptr;
  std::map<std::int64_t, std::size_t> layer_slots;
};
void register_paged_attention_backends(AttentionBackendRegistry&);

// Device CSR of a planned forward (int32 indptrs, backend index dtype). A
// uniform verify's CSR is built by the backend's metadata init, outside any
// captured graph.
struct PagedAttentionCsr {
  at::Tensor qo_indptr, kv_indptr, kv_indices, kv_last_page_len;
};

// Stable per-forward/per-graph wrapper storage. The backend selects its
// representation once, when the runner creates the plan.
class PagedAttentionPlan : public AttentionMetadata {
 public:
  explicit PagedAttentionPlan(AttentionBackend& backend) : backend_(backend) {}
  virtual ~PagedAttentionPlan() = default;
  virtual void set_custom_mask(const at::Tensor&, const at::Tensor&) {
    throw std::invalid_argument("attention backend does not support a custom verify mask");
  }
  AttentionBackend& backend() const { return backend_; }
  // uniform_q_len: the verify query-tile hint. Unset derives it from a
  // TARGET_VERIFY's uniform query rows (EAGLE); zero plans without the hint.
  virtual void plan(const at::Tensor& qo, const at::Tensor& kv,
                    const at::Tensor& last, std::int64_t tokens,
                    ForwardMode mode = ForwardMode::EXTEND,
                    std::optional<std::int64_t> uniform_q_len = std::nullopt) = 0;
  // plan() under a window read: window_left selects the sliding-window
  // module. Backends without one reject it.
  virtual void plan_window(const at::Tensor&, const at::Tensor&, const at::Tensor&,
                           std::int64_t, ForwardMode, std::optional<std::int64_t>,
                           std::int64_t) {
    throw std::invalid_argument("attention backend does not support sliding-window plans");
  }
  // window_left of the last plan (-1 without a window).
  [[nodiscard]] virtual std::int64_t window_left() const { return -1; }
  void bind(FullAttentionBatch&) const;
  // Filled by PagedAttentionBackend for uniform verify inputs; a graph plan
  // keeps the same storage for every replay of its bucket.
  PagedAttentionCsr csr;
 protected:
  virtual void bind_wrapper(FullAttentionBatch&) const = 0;
 private:
  AttentionBackend& backend_;
};

// Speculative host indptrs and a stable per-step/per-bucket plan. The model
// supplies tree geometry; backend hooks own the wrapper planning lifecycle.
// Sync-free backends (needs_cpu_seq_lens false) take device per-row KV
// lengths instead of host KV indptrs; query indptrs stay host-known.
struct PagedAttentionSpecInput : AttentionSpecInput {
  std::shared_ptr<PagedAttentionPlan> plan;
  at::Tensor qo, kv, last;
  at::Tensor req_pool_indices;
  at::Tensor kv_lens;  // device int64 [rows]; replaces kv on sync-free paths
  std::int64_t tokens = 0;
  // Only EAGLE verify passes the query-tile hint. Unset derives it (EAGLE);
  // DFLASH inputs set 0.
  std::optional<std::int64_t> plan_uniform_q_len;
  // The first rows known to hold at least a full sliding window before the
  // query block: each reads exactly window + width tokens, so planning needs no
  // device length. Rows past them are graph padding.
  std::int64_t full_window_rows = 0;
};
// What a sliding-window layer reads of each request (`lens` tokens from
// position `start`) and the window the kernel is planned with (-1 when the read
// is a prefix the caller masks).
struct WindowRead {
  at::Tensor start, lens;
  std::int64_t window = -1, window_left = -1;
};
WindowRead window_read(const at::Tensor& seq_lens, const at::Tensor& prefix_lens,
                       std::int64_t window, bool prefix_only);
// CudaGraphRunner replay padding of a uniform verify's host KV bounds: the live
// rows' lengths from `kv` (host int32 indptr [live + 1]), every padded row the
// graph's fill value.
at::Tensor padded_uniform_verify_host_indptr(const at::Tensor& kv,
    std::int64_t rows, std::int64_t fill);
// Bind a runner-prepared uniform verify to the existing full-attention layer
// contract. Backends keep ownership of plans and device page tables.
FullAttentionBatch prepared_paged_verify_attention(const ForwardBatch&,
    AttentionBackend&, const at::Tensor& req_to_token, const PackageKernels&);
void init_speculative_attention_metadata(const std::shared_ptr<PagedAttentionPlan>&,
    const at::Tensor& qo, const at::Tensor& kv, const at::Tensor& last,
    std::int64_t tokens, ForwardMode mode, const at::Tensor& req_pool_indices = {});
void init_speculative_device_attention_metadata(const std::shared_ptr<PagedAttentionPlan>&,
    const at::Tensor& qo, const at::Tensor& kv_lens, std::int64_t tokens,
    ForwardMode mode, const at::Tensor& req_pool_indices);

struct PagedAttentionForwardArgs final : AttentionForwardArgs {
  const FullAttentionBatch* batch = nullptr;
  const PackageKernels* kernels = nullptr;
  at::Tensor key_cache, value_cache, output, k_scale, v_scale;
  double k_scale_value = 1.0, v_scale_value = 1.0, sm_scale = 1.0;
};

class PagedAttentionBackend : public AttentionBackend {
 public:
  PagedAttentionBackend(const PackageKernels& kernels, PagedAttentionGeometry geometry,
                        PagedAttentionKvPool* kv_pool = nullptr,
                        std::map<std::int64_t, std::size_t> layer_slots = {});
  void init_forward_metadata_out_graph(ForwardBatch&, bool = false) override;
  void init_cuda_graph_state(std::int64_t max_bs, std::int64_t max_tokens) override;
  std::int64_t get_cuda_graph_seq_len_fill_value() const override { return 1; }
  const PagedAttentionPlan& active_plan() const;
  virtual at::ScalarType index_dtype() const = 0;
  std::unique_ptr<PagedAttentionPlan> create_plan(bool cuda_graph) override = 0;
  bool creates_paged_plans() const override { return true; }
  std::optional<std::int64_t> uniform_verify_window() const override {
    return geometry_.sliding_window_size;
  }
  at::Tensor forward_decode(const at::Tensor&, const at::Tensor&, const at::Tensor&,
      const RadixAttention&, ForwardBatch&, bool, const AttentionForwardArgs*) override;
  at::Tensor forward_extend(const at::Tensor&, const at::Tensor&, const at::Tensor&,
      const RadixAttention&, ForwardBatch&, bool, const AttentionForwardArgs*) override;
 protected:
  virtual void run(const at::Tensor&, const at::Tensor&, const at::Tensor&,
                   const RadixAttention&, const PagedAttentionForwardArgs&) const = 0;
  void plan_uniform_verify(const ForwardBatch&, const PagedAttentionSpecInput&);
  std::shared_ptr<PagedAttentionPlan> eager_prefill_, eager_decode_, eager_verify_;
  std::map<std::int64_t, std::shared_ptr<PagedAttentionPlan>> graph_plans_;
  std::map<std::int64_t, std::shared_ptr<PagedAttentionPlan>> verify_graph_plans_;
  struct VerifyGraphBuffers {
    at::Tensor kv_indices, kv_indptr, qo_indptr, packed_mask, mask_indptr;
    std::int64_t width = 0;
  };
  std::map<std::int64_t, VerifyGraphBuffers> verify_graph_buffers_;
  std::int64_t max_graph_batch_ = 0;
  const PackageKernels& kernels_;
  PagedAttentionGeometry geometry_;
  PagedAttentionKvPool* kv_pool_ = nullptr;
  std::map<std::int64_t, std::size_t> layer_slots_;
};

class FlashInferAttnBackend final : public PagedAttentionBackend {
 public:
  // Text-only geometries with a ragged dtype build the ragged wrapper at
  // construction; it refuses a package lacking its module.
  FlashInferAttnBackend(const PackageKernels& kernels, PagedAttentionGeometry geometry,
                        PagedAttentionKvPool* kv_pool = nullptr,
                        std::map<std::int64_t, std::size_t> layer_slots = {});
  at::ScalarType index_dtype() const override { return at::kInt; }
  std::unique_ptr<PagedAttentionPlan> create_plan(bool) override;
  void init_forward_metadata_out_graph(ForwardBatch&, bool = false) override;
 private:
  void run(const at::Tensor&, const at::Tensor&, const at::Tensor&,
           const RadixAttention&, const PagedAttentionForwardArgs&) const override;
  std::unique_ptr<FlashInferRaggedAttention> ragged_;
  std::unique_ptr<FlashInferPagedAttention> prefix_;
  bool use_ragged_ = false, extend_no_prefix_ = true;
  at::Tensor prefix_indptr_, prefix_last_, prefix_gather_;
  mutable at::Tensor prefix_indices_;
};
class TritonAttnBackend final : public PagedAttentionBackend {
 public:
  using PagedAttentionBackend::PagedAttentionBackend;
  at::ScalarType index_dtype() const override { return at::kLong; }
  std::unique_ptr<PagedAttentionPlan> create_plan(bool) override;
 private:
  void run(const at::Tensor&, const at::Tensor&, const at::Tensor&,
           const RadixAttention&, const PagedAttentionForwardArgs&) const override;
};
}  // namespace qvac_grid
