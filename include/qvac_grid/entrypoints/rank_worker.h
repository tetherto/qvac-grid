#pragma once

namespace qvac_grid {

// One GPU process for every architecture. --architecture, required, names
// the registry architecture whose adapter constructs the worker.
// HTTP, tokenization, and detokenization stay in the coordinator; this
// process accepts token ids and returns token ids.
int rank_worker_main(int argc, char** argv) noexcept;

}  // namespace qvac_grid
