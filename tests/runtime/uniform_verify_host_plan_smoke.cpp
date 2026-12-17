// Uniform verify host planning on CSR backends: graph replay pads the live
// rows' host KV bounds with the fill value, as fast_prefill_plan's
// kv_lens_host does, and only EAGLE verify carries the uniform_q_len hint.
#include "qvac_grid/layers/attention/paged_attention_backend.h"
#include "qvac_grid/speculative/dflash_info.h"
#include <iostream>
#include <stdexcept>
#include <vector>

using namespace qvac_grid;

namespace {
void require(bool ok, const char* what) {
  if (!ok) throw std::runtime_error(what);
}
std::vector<std::int32_t> values(const at::Tensor& t) {
  const auto c = t.to(at::kInt).contiguous();
  return {c.const_data_ptr<std::int32_t>(), c.const_data_ptr<std::int32_t>() + c.numel()};
}
}  // namespace

int main() {
  try {
    const auto i32 = at::TensorOptions().dtype(at::kInt);
    // Two live rows of 40 and 23 host-bound tokens (prefix + block 8) in a
    // 4-row bucket: padded rows plan with the fill value, not fill + block.
    const auto padded = padded_uniform_verify_host_indptr(at::tensor({0, 40, 63}, i32), 4, 1);
    require(values(padded) == std::vector<std::int32_t>({0, 40, 63, 64, 65}), "padded host indptr");
    require(padded.scalar_type() == at::kInt && padded.device().is_cpu(), "host int32 indptr");
    // A full bucket keeps the live bounds unchanged.
    require(values(padded_uniform_verify_host_indptr(at::tensor({0, 9, 18}, i32), 2, 1)) ==
            std::vector<std::int32_t>({0, 9, 18}), "full bucket");
    bool rejected = false;
    try { (void)padded_uniform_verify_host_indptr(at::tensor({0, 9, 18, 27}, i32), 2, 1); }
    catch (const std::invalid_argument&) { rejected = true; }
    require(rejected, "more live rows than graph rows is rejected");
    rejected = false;
    try { (void)padded_uniform_verify_host_indptr(at::Tensor{}, 2, 1); }
    catch (const std::invalid_argument&) { rejected = true; }
    require(rejected, "missing host bounds are rejected");

    // DFLASH verify plans without the hint; other uniform inputs derive it.
    const DFlashVerifyInput verify(at::zeros({16}, at::kLong), at::zeros({16}, at::kLong), 8);
    require(verify.plan_uniform_q_len.has_value() && *verify.plan_uniform_q_len == 0,
            "DFLASH verify carries no uniform_q_len hint");
    require(!PagedAttentionSpecInput{}.plan_uniform_q_len.has_value(), "EAGLE inputs derive the hint");
    require(paged_attention_verify_q_len(at::tensor({0, 8, 16}, i32), ForwardMode::TARGET_VERIFY) == 8,
            "EAGLE verify hint is the uniform query width");
  } catch (const std::exception& error) {
    std::cerr << "FAIL: " << error.what() << '\n';
    return 1;
  }
  std::cout << "uniform verify host plan smoke passed\n";
  return 0;
}
