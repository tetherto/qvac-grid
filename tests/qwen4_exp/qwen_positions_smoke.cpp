// Qwen4Exp layer position layouts: the [3, T] text layout, the [4, T] layout
// with M-RoPE axes and a sequence row, and the per-request delta shift used by
// the generated, verified and drafted rows of image requests.
#include "qvac_grid/models/qwen4_exp/qwen_positions.h"

#include <iostream>
#include <stdexcept>

using namespace qvac_grid;

namespace {

void check(bool condition, const char *message) {
  if (!condition) throw std::runtime_error(message);
}

at::Tensor longs(std::initializer_list<std::int64_t> values) {
  return at::tensor(std::vector<std::int64_t>(values), at::kLong);
}

void run() {
  const at::Tensor sequence = longs({5, 6, 7});

  // Text layout: every row is the sequence position.
  const at::Tensor text = qwen_text_positions(sequence);
  check(text.sizes() == at::IntArrayRef({kQwenPositionRows, 3}) && text.is_contiguous(),
        "text positions must be a contiguous [4, T] tensor");
  for (std::int64_t row = 0; row < kQwenPositionRows; ++row)
    check(at::equal(text[row], sequence), "text rows must hold the sequence position");
  check(at::equal(qwen_sequence_positions(text), sequence), "sequence row of the text layout");
  check(at::equal(qwen_rope_positions(text), sequence.unsqueeze(0).expand({3, 3})),
        "M-RoPE axes of the text layout");

  // [3, T]: row 0 doubles as the sequence position.
  const at::Tensor three = sequence.unsqueeze(0).repeat({3, 1});
  check(qwen_valid_positions(three) && qwen_valid_positions(three, 3) &&
            !qwen_valid_positions(three, 4),
        "[3, T] validation");
  check(at::equal(qwen_sequence_positions(three), sequence), "sequence row of the [3, T] layout");
  check(qwen_rope_positions(three).is_same(three), "[3, T] rope rows are the tensor itself");

  // Image rows: M-RoPE axes from the processor, the sequence row separate.
  const at::Tensor rope = longs({0, 1, 1, 0, 1, 2, 0, 2, 1}).view({3, 3});
  const at::Tensor merged = qwen_multimodal_positions(rope, sequence);
  check(merged.sizes() == at::IntArrayRef({4, 3}), "merged layout shape");
  check(at::equal(qwen_rope_positions(merged), rope), "merged M-RoPE axes");
  check(at::equal(qwen_sequence_positions(merged), sequence), "merged sequence row");
  check(qwen_rope_positions(merged).stride(0) == 3 && qwen_rope_positions(merged).stride(1) == 1,
        "rope view keeps unit token stride");

  // Delta shift: rows 0-2 = sequence + delta, row 3 = sequence.
  const at::Tensor shifted = qwen_shifted_positions(sequence, longs({-2, 0, 4}));
  check(at::equal(shifted, longs({3, 6, 11, 3, 6, 11, 3, 6, 11, 5, 6, 7}).view({4, 3})),
        "shifted positions");

  // Rejections.
  check(!qwen_valid_positions(at::Tensor()), "undefined positions accepted");
  check(!qwen_valid_positions(sequence), "one-dimensional positions accepted");
  check(!qwen_valid_positions(sequence.unsqueeze(0).repeat({2, 1})), "two rows accepted");
  check(!qwen_valid_positions(sequence.unsqueeze(0).repeat({5, 1})), "five rows accepted");
  std::cout << "Qwen4Exp position layouts: PASS\n";
}

}  // namespace

int main() {
  try {
    run();
    return 0;
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
