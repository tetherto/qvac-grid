#pragma once

namespace qvac_grid::layer_boundary {
enum class ProducerReduction { ALWAYS_PARTIAL, EXIT_SCOPED };
enum class ExitRows { ATTENTION, TBO_SPLIT, SLICE };
// Declaring a variant does not enable serving it; the stage construction
// selects the variants the worker's execution paths support.
enum class BatchVariant { ORDINARY, CONTEXT_PARALLEL, INPUT_SCATTERED,
                          SEQUENCE_PARALLEL, UNPADDED };
}  // namespace qvac_grid::layer_boundary
