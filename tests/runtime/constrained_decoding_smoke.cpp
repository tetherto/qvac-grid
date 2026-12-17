// Exercises wrap_reasoning_constraint: a grammar wrapped for a
// thinking-mode request applies no mask until the think-end sequence has been
// generated, and speculative accept/rollback keep the wrapper and the inner
// grammar consistent across that boundary.
#include "qvac_grid/model_executor/constrained_decoding.h"

#include <ATen/ATen.h>

#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void require(bool condition, const char* message) {
  if (!condition) throw std::runtime_error(message);
}

bool all_allowed(const at::Tensor& bitmask) {
  return bitmask.eq(-1).all().item<bool>();
}

}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc != 2) {
      std::cerr << "usage: " << argv[0] << " MODEL_DIRECTORY\n";
      return 2;
    }
    if (!qvac_grid::ConstraintCompiler::available()) {
      std::cout << "component=constrained_decoding\nskipped=xgrammar_unavailable\n";
      return 0;
    }
    constexpr std::int64_t kVocabulary = 129280;
    qvac_grid::ConstraintCompiler compiler(argv[1], {1}, kVocabulary);
    const std::vector<std::int32_t> think_end = compiler.encode("</think>");
    require(think_end.size() == 1, "</think> must be a single token");
    const std::vector<std::int32_t> yes = compiler.encode("yes");
    require(!yes.empty(), "'yes' must tokenize");
    const auto mask_words = compiler.compile("regex", "(yes|no)");
    at::Tensor probe = at::empty(
        {(kVocabulary + 31) / 32},
        at::TensorOptions().dtype(at::kInt).device(at::kCPU));
    mask_words->fill_bitmask_cpu(probe);
    require(!all_allowed(probe), "regex grammar must restrict tokens");

    // Thinking-mode request: unconstrained until </think> is generated.
    auto reasoning = qvac_grid::wrap_reasoning_constraint(
        compiler.compile("regex", "(yes|no)"), think_end, true);
    reasoning->fill_bitmask_cpu(probe);
    require(all_allowed(probe), "thinking phase must not be masked");
    require(!reasoning->completed() && !reasoning->terminated(),
            "thinking phase reports no grammar state");
    reasoning->accept(100);
    reasoning->fill_bitmask_cpu(probe);
    require(all_allowed(probe), "arbitrary thinking tokens stay unmasked");
    reasoning->accept(static_cast<std::uint32_t>(think_end.front()));
    reasoning->fill_bitmask_cpu(probe);
    require(!all_allowed(probe), "grammar engages right after </think>");
    reasoning->accept(static_cast<std::uint32_t>(yes.front()));

    // Non-thinking request: the grammar applies from the first token.
    auto direct = qvac_grid::wrap_reasoning_constraint(
        compiler.compile("regex", "(yes|no)"), think_end, false);
    direct->fill_bitmask_cpu(probe);
    require(!all_allowed(probe), "non-thinking request is masked immediately");

    // Speculative walk across the boundary, then roll everything back.
    auto speculative = qvac_grid::wrap_reasoning_constraint(
        compiler.compile("regex", "(yes|no)"), think_end, true);
    require(speculative->accept_speculative(100), "thinking token accepted");
    require(speculative->accept_speculative(
                static_cast<std::uint32_t>(think_end.front())),
            "</think> accepted speculatively");
    require(speculative->accept_speculative(
                static_cast<std::uint32_t>(yes.front())),
            "grammar-valid token accepted after </think>");
    require(!speculative->accept_speculative(100),
            "grammar rejects an invalid token after </think>");
    speculative->rollback_speculative(3);
    speculative->fill_bitmask_cpu(probe);
    require(all_allowed(probe), "rollback returns to the thinking phase");
    require(speculative->accept_speculative(
                static_cast<std::uint32_t>(think_end.front())),
            "</think> accepted again after rollback");
    speculative->fill_bitmask_cpu(probe);
    require(!all_allowed(probe), "grammar re-engages after the second </think>");
    speculative->rollback_speculative(1);
    speculative->fill_bitmask_cpu(probe);
    require(all_allowed(probe), "rolling back </think> re-enters thinking");

    std::cout << "component=constrained_decoding\nthink_end_id="
              << think_end.front() << "\nreasoner_wrapper=pass\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "constrained_decoding_smoke: FAIL: " << error.what() << '\n';
    return 1;
  }
}
