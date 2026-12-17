// GraphSharedOutput and the logits processor's next_token_logits_buffer:
// captured graphs of every shape write their FP32 logits into the leading
// rows of one per-device buffer instead of keeping their own output.
#include "qvac_grid/layers/logits_processor.h"
#include "qvac_grid/model_executor/graph_shared_output.h"

#include <stdexcept>
#include <string>

namespace {
void check(bool value, const char* what) {
  if (!value) throw std::runtime_error(std::string("graph shared output: ") + what);
}
}  // namespace

int main() {
  using namespace qvac_grid;
  const at::Device cpu(at::kCPU);

  // get_logits_buffer: leading rows of one (max_rows, vocab) FP32 buffer.
  GraphSharedOutput output(cpu, 8);
  const auto three = output.get_logits_buffer(10, 3);
  const auto eight = output.get_logits_buffer(10, 8);
  check(three.sizes() == at::IntArrayRef({3, 10}) && three.scalar_type() == at::kFloat,
        "buffer shape");
  check(three.data_ptr() == eight.data_ptr() && three.is_contiguous(), "rows share storage");
  check(output.get_logits_buffer(12, 1).data_ptr() != eight.data_ptr(), "one buffer per vocab");
  bool rejected = false;
  try { (void)output.get_logits_buffer(10, 9); }
  catch (const std::invalid_argument&) { rejected = true; }
  check(rejected, "rows beyond max_rows are rejected");

  // for_device: one instance per device while it holds enough rows.
  const auto shared = GraphSharedOutput::for_device(cpu, 16);
  check(GraphSharedOutput::for_device(cpu, 4) == shared, "smaller request shares");
  const auto larger = GraphSharedOutput::for_device(cpu, 32);
  check(larger != shared && larger->max_rows() == 32, "larger request replaces");
  check(GraphSharedOutput::for_device(cpu, 0) == nullptr, "no rows, no buffer");

  // The logits processor writes into a matching buffer, trimming the padded
  // vocabulary, and allocates its own output otherwise.
  const std::int64_t vocab = 10, padded_vocab = 12, hidden_size = 6;
  const auto weight = at::randn({hidden_size, padded_vocab}).to(at::kBFloat16);
  LogitsProcessor processor({vocab, std::nullopt, std::nullopt});
  const LogitsProcessor::LMHeads heads{
      [&](const at::Tensor& rows) { return rows.matmul(weight); }};
  const auto hidden = at::randn({5, hidden_size}).to(at::kBFloat16);
  LogitsMetadata metadata;
  metadata.forward_mode = ForwardMode::TARGET_VERIFY;
  metadata.select_index = at::tensor({4, 1, 2}, at::kLong);
  const auto expected = processor.forward(hidden, metadata, heads).next_token_logits;
  check(expected.sizes() == at::IntArrayRef({3, vocab}), "unbuffered shape");

  metadata.next_token_logits_buffer = larger->get_logits_buffer(vocab, 3);
  const auto written = processor.forward(hidden, metadata, heads).next_token_logits;
  check(written.data_ptr() == metadata.next_token_logits_buffer.data_ptr(), "buffer written");
  check(at::equal(written, expected), "buffered logits equal unbuffered logits");

  // A mismatched buffer is left untouched.
  metadata.next_token_logits_buffer = larger->get_logits_buffer(vocab, 4);
  const auto before = metadata.next_token_logits_buffer.clone();
  const auto separate = processor.forward(hidden, metadata, heads).next_token_logits;
  check(separate.data_ptr() != metadata.next_token_logits_buffer.data_ptr(),
        "mismatched rows allocate");
  check(at::equal(separate, expected) && at::equal(metadata.next_token_logits_buffer, before),
        "mismatched buffer untouched");
}
