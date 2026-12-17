// SpecInput batch-lifecycle defaults. Kept apart from spec_info.cpp's worker
// factory so every SpecInput subclass, including minimal-link probes, carries
// no serving-runtime dependency.
#include "qvac_grid/speculative/spec_info.h"
#include "qvac_grid/speculative/decode_preparation.h"

namespace qvac_grid {
SpecDecodePreparedLengths SpecInput::prepare_for_decode(
    ScheduleBatch&, const SpecDecodePreparation&) {
  throw std::logic_error("speculative input does not support stateful decode preparation");
}
}  // namespace qvac_grid
