// Eager MLP-padded extend attention runs only real rows and zero-fills
// padding.
#include "qvac_grid/layers/attention/attention_backend.h"
#include "qvac_grid/layers/attention/dsa_attention_backend.h"
#include "qvac_grid/model_executor/forward_context.h"
#include "qvac_grid/layers/radix_attention.h"
#include <iostream>
#include <stdexcept>

using namespace qvac_grid;
namespace {
void require(bool value, const char* message) {
  if (!value) throw std::runtime_error(message);
}
struct Seen { std::int64_t q = -1, k = -1, locations = -1, positions = -1, topk = -1; };
class Recorder final : public AttentionBackend {
 public:
  Seen seen;
  bool fail = false;
  at::Tensor forward_extend(const at::Tensor& q, const at::Tensor& k, const at::Tensor&,
      const RadixAttention&, ForwardBatch& b, bool, const AttentionForwardArgs* args) override {
    seen = {q.size(0), k.defined() ? k.size(0) : -1, b.out_cache_loc.numel(), b.positions.numel(), -1};
    if (const auto* dsa = dynamic_cast<const DsaAttentionForwardArgs*>(args))
      seen.topk = dsa->topk_indices.size(0);
    if (fail) throw std::runtime_error("backend failure");
    return q + 1;
  }
};
struct Trimming final : AttentionForwardArgs {
  bool trims_padded_rows() const override { return true; }
};
struct Opaque final : AttentionForwardArgs {};
ForwardBatch batch(ForwardMode mode, std::int32_t real) {
  ForwardBatch b;
  b.forward_mode = mode;
  b.out_cache_loc = at::arange(4, at::kLong);
  b.positions = at::arange(4, at::kLong);
  b.global_num_token_non_padded_cpu = real;
  return b;
}
}  // namespace

int main() {
  Recorder backend;
  ForwardContextScope scope({backend});
  const RadixAttention layer(2, 3, 1.0, 2, 0);
  const auto q = at::ones({4, 2, 3});
  const auto k = at::ones({4, 6});
  auto padded = batch(ForwardMode::EXTEND, 3);
  const auto locations = padded.out_cache_loc;
  DsaAttentionForwardArgs dsa;
  dsa.topk_indices = at::zeros({4, 5}, at::kInt);
  auto out = layer.forward(q, k, k, padded, true, &dsa);
  require(backend.seen.q == 3 && backend.seen.k == 3 && backend.seen.locations == 3 &&
          backend.seen.positions == 3 && backend.seen.topk == 3, "real rows are narrowed");
  require(out.size(0) == 4 && out.narrow(0, 0, 3).eq(2).all().item<bool>() &&
          out.narrow(0, 3, 1).eq(0).all().item<bool>(), "padded output rows are zero");
  require(padded.out_cache_loc.is_same(locations) && padded.positions.numel() == 4,
          "cache locations and positions are restored");
  // K/V that own their rows (one-shot MHA prefix) keep every row.
  (void)layer.forward(q, k, k, padded, false, nullptr, 4);
  require(backend.seen.q == 3 && backend.seen.k == 4, "key_value_num_tokens keeps K/V");
  // Linear-attention backends trim padding themselves.
  Trimming trimming;
  (void)layer.forward(q, {}, {}, padded, false, &trimming);
  require(backend.seen.q == 4 && backend.seen.locations == 4, "linear attention stays physical");
  Opaque opaque;
  bool rejected = false;
  try { (void)layer.forward(q, k, k, padded, true, &opaque); } catch (const std::invalid_argument&) { rejected = true; }
  require(rejected, "per-row arguments without narrowing are rejected");
  backend.fail = true;
  try { (void)layer.forward(q, k, k, padded, true, &dsa); } catch (const std::runtime_error&) {}
  require(padded.out_cache_loc.is_same(locations), "failure restores cache locations");
  backend.fail = false;
  // Unpadded, idle-converted (0) and target-verify batches are unchanged.
  for (const auto& [mode, real] : {std::pair{ForwardMode::EXTEND, 4},
       std::pair{ForwardMode::EXTEND, 0}, std::pair{ForwardMode::TARGET_VERIFY, 3}}) {
    auto b = batch(mode, real);
    out = layer.forward(q, k, k, b, true, &dsa);
    require(backend.seen.q == 4 && backend.seen.topk == 4 && out.eq(2).all().item<bool>(),
            "unpadded batches keep physical rows");
  }
  std::cout << "PASS RadixAttention MLP-padded real rows\n";
}
