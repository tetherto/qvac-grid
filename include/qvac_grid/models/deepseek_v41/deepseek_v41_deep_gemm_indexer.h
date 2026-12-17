#pragma once
// V4.1 indexer for SM100-family GPUs: DeepGEMM FP4 index logits for prefill
// and decode, with sparse candidate tables. The package selects it through
// kernel_dispatch "dsv41_indexer".
#include "qvac_grid/kernels/aot_library.h"
#include "qvac_grid/kernels/package_kernels.h"

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAEvent.h>

#include <array>
#include <cstdint>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

namespace qvac_grid {

class DeepseekAotOps;
class DeepseekV41CacheOps;
class DeepseekV41Indexer;
struct DSV4LowRatioMetadata;

// kernel_dispatch.json "dsv41_indexer": {"scoring": "deep_gemm_fp4",
// "index_page_size": N}. Absent: the Hopper indexer and 64-slot index pages.
struct DeepseekV41IndexerPolicy {
  bool deep_gemm{false};
  std::int64_t index_page_size{64};
};
[[nodiscard]] DeepseekV41IndexerPolicy deepseek_v41_indexer_policy(const PackageKernels& kernels);

// Per-ratio batch inputs. The first index layer rebuilds them each forward,
// including during graph capture; later layers share them.
struct DeepseekV41DeepGemmIndexPlan {
  // Expanded page table: [rows, pages * blocks_per_page] int32.
  at::Tensor index_page_table;
  // PagedIndexerMetadata: clamped lengths, DeepGEMM schedule and request IDs.
  at::Tensor seq_lens, schedule, request_ids;
  std::int64_t rows_per_request{1};
  std::int64_t max_len{};
  // Prefill inputs.
  at::Tensor k_slots;         // [columns] int64 index-K pool slots
  at::Tensor request_starts;  // [rows] int32
  at::Tensor compress_lens;   // [rows] int32
  at::Tensor zero_offsets;    // [rows] int32
  at::Tensor row_pair_ids;    // [rows] int32
  std::vector<std::int64_t> lens_per_request;
};

// The candidate source's published sparse table.
struct DeepseekV41CandidateTable {
  at::Tensor blocks, schedule, phys_blocks, valid_lens;
  // Built on a side stream during capture: the logits it reads, and whether
  // consumers wait for it.
  at::Tensor logits;
  bool alt_stream{};
};

struct DeepseekV41DeepGemmIndexState {
  std::array<std::optional<DeepseekV41DeepGemmIndexPlan>, 3> plans;
  std::optional<DeepseekV41CandidateTable> candidates;
};

class DeepseekV41DeepGemmIndexer {
 public:
  DeepseekV41DeepGemmIndexer(const PackageKernels& kernels, DeepseekAotOps& ops,
                             const DeepseekV41CacheOps& cache, std::int64_t topk,
                             std::int64_t candidate_topk_blocks,
                             std::int64_t candidate_block_size, std::int64_t page_size,
                             std::int64_t index_heads);
  // _low_ratio_index_topk for one layer. first_of_ratio rebuilds the plan;
  // publish/consume identify the sparse table's producer and consumers.
  // selected holds pool slots; raw_selected holds request-local positions
  // during extend. Both are unordered and padded with -1.
  void index(const DeepseekV41Indexer& indexer, std::int64_t ratio, bool first_of_ratio,
             bool publish, bool consume, const at::Tensor& x, const at::Tensor& q_lora,
             const at::Tensor& freqs_real, const at::Tensor& index_cache,
             DSV4LowRatioMetadata& m) const;

 private:
  struct PackedQuery {
    at::Tensor q, q_sf, weights;  // [rows,H,64] int8, [rows,H] int32, [rows,H] bf16
  };
  PackedQuery pack_query(const DeepseekV41Indexer& indexer, const at::Tensor& x,
                         const at::Tensor& q_lora, const at::Tensor& freqs_real,
                         const at::Tensor& positions) const;
  DeepseekV41DeepGemmIndexPlan decode_plan(std::int64_t ratio, const DSV4LowRatioMetadata& m,
                                           std::int64_t index_page) const;
  DeepseekV41DeepGemmIndexPlan prefill_plan(std::int64_t ratio, const DSV4LowRatioMetadata& m,
                                            std::int64_t index_page) const;
  void decode(const PackedQuery& q, const DeepseekV41DeepGemmIndexPlan& plan,
              const at::Tensor& index_cache, std::int64_t index_page, bool publish,
              bool consume, DeepseekV41DeepGemmIndexState& state, at::Tensor out) const;
  void prefill(const PackedQuery& q, const DeepseekV41DeepGemmIndexPlan& plan,
               const at::Tensor& index_cache, std::int64_t index_page, bool publish,
               bool consume, DeepseekV41DeepGemmIndexState& state, at::Tensor out_pages,
               at::Tensor out_raw) const;
  // Package kernels.
  void deep_select(const at::Tensor& logits, std::int64_t k, const at::Tensor& end,
                   const at::Tensor& offsets, const at::Tensor& page_table,
                   std::int64_t page_size, at::Tensor out) const;
  void amax8(const at::Tensor& logits, const at::Tensor& lens, at::Tensor keys) const;
  at::Tensor sort_candidate_blocks(at::Tensor blocks, const at::Tensor& lens,
                                   const at::Tensor& page_table, std::int64_t page_size) const;
  void topk_bf16_small(const at::Tensor& logits, const at::Tensor& lens,
                       const at::Tensor& page_table, at::Tensor out,
                       std::int64_t page_size) const;
  std::pair<at::Tensor, at::Tensor> candidate_row_lens(const at::Tensor& lens) const;
  mutable at::cuda::CUDAEvent logits_ready_, candidates_ready_;

  const PackageKernels* kernels_;
  DeepseekAotOps* ops_;
  const DeepseekV41CacheOps* cache_;
  std::int64_t topk_, topk_blocks_, block_size_, page_size_;
  // DeepSelect cluster tiers, widest first, from cudaOccupancyMaxActiveClusters.
  std::vector<std::pair<std::int64_t, std::int64_t>> cluster_tiers_;
};

}  // namespace qvac_grid
