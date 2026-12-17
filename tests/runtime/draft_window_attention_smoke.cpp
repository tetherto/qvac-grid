// DFLASH draft attention on FlashInfer with sliding-window dispatch: window_read
// returns each row's window, the window wrapper runs the packaged
// use_sliding_window module, and make_draft_block_spec_info builds the draft
// block's spec input (uniform width, no EAGLE query-tile hint).
#include "qvac_grid/layers/attention/flashinfer_paged_attention.h"
#include "qvac_grid/layers/attention/paged_attention_backend.h"
#include "qvac_grid/speculative/dflash_info.h"
#include "qvac_grid/speculative/draft_worker_common.h"
#include <iostream>
#include <stdexcept>
#include <vector>

using namespace qvac_grid;

namespace {
void require(bool ok, const char* what) {
  if (!ok) throw std::runtime_error(what);
}
std::vector<std::int64_t> values(const at::Tensor& t) {
  const auto c = t.to(at::kLong).contiguous();
  return {c.const_data_ptr<std::int64_t>(), c.const_data_ptr<std::int64_t>() + c.numel()};
}
}  // namespace

int main() {
  try {
    const auto i64 = at::TensorOptions().dtype(at::kLong);
    // Target verify / draft block: KV lengths include the block (width 8).
    // Window 16: short rows read everything, long rows the last 16 + 8.
    const auto seq = at::tensor({5, 24, 100}, i64);
    const auto read = window_read(seq, seq - 8, 16, false);
    require(values(read.lens) == std::vector<std::int64_t>({5, 24, 24}), "window read lengths");
    require(values(read.start) == std::vector<std::int64_t>({0, 0, 76}), "window read starts");
    require(read.window == 16 && read.window_left == 16, "window read plans the window");
    // Ragged extend's paged pass reads the prefix's last window, unmasked.
    const auto prefix = window_read(seq, at::tensor({3, 20, 90}, i64), 16, true);
    require(values(prefix.lens) == std::vector<std::int64_t>({3, 16, 16}), "prefix read lengths");
    require(values(prefix.start) == std::vector<std::int64_t>({0, 4, 74}), "prefix read starts");
    require(prefix.window_left == -1, "a prefix read plans no window");
    bool rejected = false;
    try { (void)window_read(seq, at::tensor({1, 2}, i64), 16, false); }
    catch (const std::invalid_argument&) { rejected = true; }
    require(rejected, "mismatched prefix lengths are rejected");

    // Package operations: get_batch_prefill_module(..., use_sliding_window).
    require(flashinfer_batch_prefill_module(at::kBFloat16, 128, true) ==
            "batch_prefill_bf16_bf16_hd128_swa", "SWA module name");
    require(flashinfer_batch_prefill_module(at::kBFloat16, 256, false) ==
            "batch_prefill_bf16_bf16_hd256", "full module name");
    require(flashinfer_batch_prefill_module(at::kFloat8_e4m3fn, 256, false) ==
            "batch_prefill_bf16_e4m3_hd256", "FP8 KV module name");
    require(flashinfer_batch_prefill_module(at::kBFloat16, 256, false, "fa3") ==
            "batch_prefill_bf16_bf16_hd256_fa3", "FA3 module name");

    // FlashInfer determine_attention_backend, which resolves the ragged
    // wrapper's "auto": fa3 only on SM90 with a CUDA >= 12.3 build, without a
    // custom mask, for 16-bit KV with a 16-bit query and FA3 head dims.
    const CudaBackendDomain hopper{9, 0, 12080};
    const auto bf16 = at::kBFloat16;
    require(flashinfer_determine_attention_backend(hopper, false, bf16, bf16, 256, 256) == "fa3",
            "SM90 BF16 head dim 256 resolves fa3");
    require(flashinfer_determine_attention_backend(hopper, false, bf16, bf16, 192, 128) == "fa3",
            "SM90 192/128 head dims resolve fa3");
    require(flashinfer_determine_attention_backend(CudaBackendDomain{9, 0, 12020}, false, bf16,
                bf16, 256, 256) == "fa2", "CUDA before 12.3 keeps fa2");
    require(flashinfer_determine_attention_backend(CudaBackendDomain{12, 0, 12080}, false, bf16,
                bf16, 256, 256) == "fa2", "SM120 keeps fa2");
    require(flashinfer_determine_attention_backend(CudaBackendDomain{10, 0, 12080}, false, bf16,
                bf16, 256, 256) == "fa2", "SM100 keeps fa2");
    require(flashinfer_determine_attention_backend(hopper, true, bf16, bf16, 256, 256) == "fa2",
            "a custom mask keeps fa2");
    require(flashinfer_determine_attention_backend(hopper, false, bf16, at::kFloat8_e4m3fn, 256,
                256) == "fa2", "FP8 KV with a BF16 query keeps fa2");
    require(flashinfer_determine_attention_backend(hopper, false, bf16, bf16, 96, 96) == "fa2",
            "head dim 96 keeps fa2");

    // make_draft_block_spec_info: DFlashVerifyInput, NULL capture, no hint.
    const auto spec = make_draft_block_spec_info(8, at::Device(at::kCPU));
    require(spec->uniform_verify_tokens() == 8 && spec->num_tokens_per_req == 8, "draft block width");
    require(spec->plan_uniform_q_len && *spec->plan_uniform_q_len == 0, "draft block has no uniform_q_len hint");
    require(spec->capture_hidden_mode == CaptureHiddenMode::NULL_MODE, "draft block captures no hidden");
    require(spec->draft_token.numel() == 0 && spec->positions.numel() == 0 && !spec->custom_mask.defined(),
            "draft block carries no tokens, positions or mask");
  } catch (const std::exception& error) {
    std::cerr << "FAIL: " << error.what() << '\n';
    return 1;
  }
  std::cout << "draft window attention smoke passed\n";
  return 0;
}
