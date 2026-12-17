#include "qvac_grid/scheduler/scheduler.h"
#include "qvac_grid/speculative/decode_preparation.h"

namespace qvac_grid {
SpecDecodePreparedLengths ScheduleBatch::prepare_for_spec_decode(
    const SpecDecodePreparation& services) {
  forward_mode = ForwardMode::DECODE;
  mamba_track_seqlens.reset();
  input_embeds.reset();
  replace_embeds.reset();
  replace_positions.reset();
  mamba_cow_src_indices.reset();
  mamba_cow_dst_indices.reset();
  mamba_clear_indices.reset();
  mamba_track_mask.reset();
  // Keep tracking indices and ordinary input/length bindings intact before
  // handing allocation and length publication to spec_info.
  if (!spec_info)
    throw std::logic_error("stateful speculative decode requires batch spec_info");
  return spec_info->prepare_for_decode(*this, services);
}

}  // namespace qvac_grid
