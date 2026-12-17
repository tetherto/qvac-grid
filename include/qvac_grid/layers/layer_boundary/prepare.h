#pragma once

#include "qvac_grid/layers/layer_boundary/residual.h"
#include <string>
#include <vector>

namespace qvac_grid::layer_boundary {
// A read may return a quantized tuple. The boundary must not dequantize it or
// assume its representation; the consumer projection owns that contract.
using ComputeInput = std::variant<at::Tensor, std::vector<at::Tensor>>;
struct ReadResult {
  ComputeInput input;
  at::Tensor residual;
  // Gathered-input marker: the next input move passes this through.
  bool gathered = false;
};
struct ReadOptions {
  std::string quant_format;
  at::Tensor post_residual_addition;
};
// Adapter to the model's existing norm/quant kernel, including its fused add.
// An undefined residual requests a unary norm. Never round the sum separately.
using ReadNorm = std::function<ReadResult(at::Tensor, at::Tensor, const ReadOptions&)>;
struct ReadoutFusion {
  SumGroup completes;
  bool scatters = false, reads = false, carried = false;
  std::function<bool(Update)> accepts_update;
  using Result = std::variant<at::Tensor, ReadResult>;
  std::function<std::optional<Result>(const ProducerOutput&, at::Tensor,
      ForwardBatch&, const ReadNorm&, Update)> run;
};
using Fusion = std::shared_ptr<const ReadoutFusion>;
struct ResidualReadout;
using Read = std::shared_ptr<const ResidualReadout>;
struct ResidualReadout {
  bool is_plain_norm = false, reads_before_dp_gather = false,
       reads_after_attn_tp_gather = false;
  std::vector<Fusion> completing_fusions;
  using GatheringRead = std::function<std::optional<ReadResult>(at::Tensor, at::Tensor, const ReadNorm&)>;
  std::vector<GatheringRead> gathering_reads;
  TensorTransform init_residual;
  std::function<ReadResult(at::Tensor, const ReadNorm&, const ReadOptions&)> read;
  std::function<ReadResult(Update, at::Tensor, at::Tensor, const ReadNorm&, const ReadOptions&)> update_and_read;
  std::function<Read(ForwardBatch&, const std::any&)> bind;
};
Read bind_read(Read, ForwardBatch&, const std::any& context = {});
Read norm_readout(bool reads_before_dp_gather = false);
Read norm_quant_readout(bool reads_before_dp_gather = false);
Read unfused_norm_readout(bool reads_before_dp_gather = false);

// Immutable bound entry plus per-call producer/read state. Resolved
// communicators replace a runtime-context group lookup.
using SumGroupResolver = std::function<std::shared_ptr<NcclGroup>(SumGroup)>;
struct PrepareCall {
  Update update = plain_add();
  std::shared_ptr<Contribution> pending;
  bool written = false;
  std::any read_context;
  ReadOptions options;
};
using ReadStep = std::function<ReadResult(at::Tensor, at::Tensor, ForwardBatch&,
    const ReadNorm&, Read, const PrepareCall&)>;
using CarriedFusion = std::function<std::optional<ReadResult>(const ProducerOutput&,
    at::Tensor, ForwardBatch&, at::Tensor)>;
struct EntryPreparation {
  Read read = norm_readout();
  bool is_plain_add = true;
  std::optional<SumGroup> expected_sum;
  ReadStep step, completed_step, written_step;
  std::vector<CarriedFusion> carried_fusions;
  std::vector<Fusion> carried_read_fusions;
  SumGroupResolver resolve;
};
ReadResult run_entry(const EntryPreparation&, ProducerOutput, at::Tensor residual,
                     ForwardBatch&, const ReadNorm&, const PrepareCall& = {});
std::optional<ReadResult> run_read_fusions(const std::vector<Fusion>&,
    const ProducerOutput&, at::Tensor, ForwardBatch&, const ReadNorm&, Read,
    const PrepareCall&, const std::vector<std::size_t>& indices = {});

struct UpdateRead {
  bool enters_stack = false;
  std::function<std::pair<at::Tensor, at::Tensor>(at::Tensor, at::Tensor)> pre_move;
  std::vector<ResidualReadout::GatheringRead> read_gathers;
  std::vector<std::size_t> read_gather_indices;
};
ReadResult update_read(const UpdateRead&, at::Tensor, at::Tensor,
                       const ReadNorm&, Read, const PrepareCall&);
struct ReduceUpdateRead {
  bool gathers_residual = false;
  std::vector<Fusion> read_fusions;
  std::vector<std::size_t> read_fusion_indices;
  using FusedNorm = std::function<std::optional<ReadResult>(at::Tensor, at::Tensor, ForwardBatch&)>;
  std::vector<FusedNorm> fusions;
  // Bound sum implementation: receives the producer's quantized-sum policy.
  std::function<at::Tensor(at::Tensor, ForwardBatch&, bool)> sum;
};
ReadResult reduce_update_read(const ReduceUpdateRead&, at::Tensor, at::Tensor,
    ForwardBatch&, const ReadNorm&, Read, const PrepareCall&);

// DP reads retain local residual rows. The worker binds the existing
// collectives; the entry selects one ordering at construction.
struct DpReadRuntime {
  int attn_tp_rank = 0;
  std::function<at::Tensor(at::Tensor, SumGroup, ForwardBatch&, bool)> sum;
  std::function<at::Tensor(at::Tensor, ForwardBatch&)> attn_gather;
  std::function<at::Tensor(at::Tensor, ForwardBatch&)> dp_gather, dp_gather_sum;
  std::function<void(at::Tensor, at::Tensor, ForwardBatch&)> dp_scatter;
};
ReadResult dp_gather_sum_read(bool gathers_residual, const DpReadRuntime&,
    at::Tensor, at::Tensor, ForwardBatch&, const ReadNorm&, Read, const PrepareCall&);
ReadResult reduce_update_read_dp_gather(bool gathers_residual, std::optional<SumGroup>,
    const DpReadRuntime&, at::Tensor, at::Tensor, ForwardBatch&, const ReadNorm&, Read, const PrepareCall&);
}  // namespace qvac_grid::layer_boundary
