#include "qvac_grid/models/glm5_next/glm5_next_forward_metadata.h"
#include <iostream>
#include <limits>
#include <stdexcept>

using namespace qvac_grid;
namespace {
void check(bool value, const char* message) { if (!value) throw std::runtime_error(message); }
void equal(const at::Tensor& t, std::initializer_list<std::int64_t> expected, const char* what) {
  check(at::equal(t.flatten().to(at::kLong), at::tensor(std::vector<std::int64_t>(expected), at::kLong)), what);
}
template<class F> void rejects(F f) {
  try { f(); } catch (const std::invalid_argument&) { return; }
  throw std::runtime_error("invalid recurrent mapping was accepted");
}
}
int main() {
  try {
    // Request rows and recurrent slots intentionally have different orders.
    std::vector<std::int64_t> slots{0, 7, 3, 9, 2};
    ForwardBatch b;
    b.forward_mode = ForwardMode::EXTEND; b.batch_size = 3;
    b.req_pool_indices_cpu = {3, 1, 4};
    b.extend_seq_lens_cpu = {{65, 128, 17}};
    b.extend_prefix_lens_cpu = {{0, 256, 512}};
    b.input_ids = at::zeros({210}, at::kLong);
    b.mamba_track_seqlens_cpu = {{65, 384, -1}};
    b.mamba_track_indices_cpu = {{10, 11, 0}};
    auto metadata = make_glm5_next_forward_metadata(b, slots, 12, 3);
    equal(metadata.linear.cache_indices, {9, 7, 2}, "request row to working state");
    equal(metadata.linear.query_start_loc, {0, 65, 193, 210}, "packed request starts");
    equal(metadata.linear.has_initial_state, {0, 1, 1}, "cached prefix state flags");
    equal(metadata.track.chunk_indices, {1, -1, -1}, "unaligned FP32 snapshot chunks");
    equal(metadata.track.batch_rows, {0}, "unaligned sequence row");
    equal(metadata.track.destinations, {10}, "unaligned destination slot");
    equal(metadata.linear.track_conv_indices, {61, 62, 63, 190, 191, 192}, "prefix convolution windows");
    equal(metadata.linear.track_conv_dst, {10, 11}, "prefix convolution destinations");
    equal(metadata.linear.track_ssm_final_src, {7}, "aligned final source");
    equal(metadata.linear.track_ssm_final_dst, {11}, "aligned final destination");
    b.input_ids = at::zeros({217}, at::kLong);
    auto padded = make_glm5_next_forward_metadata(b, slots, 12, 3);
    equal(padded.linear.query_start_loc, {0, 65, 193, 210}, "MLP padding is outside recurrent sequences");
    check(padded.linear.num_tokens == 210, "physical padding changed logical token count");
    equal(padded.linear.track_ssm_final_src, {7}, "padding changed tracked source");
    b.input_ids = at::zeros({210}, at::kLong);
    auto flashinfer = make_glm5_next_forward_metadata(b, slots, 12, 3, 0, true);
    equal(flashinfer.track.checkpoint_cu_starts, {0, 1, 3, 3}, "FlashInfer per-sequence checkpoint offsets");
    equal(flashinfer.track.checkpoint_indices, {0, -1, -1}, "FlashInfer mapped FP32 snapshot rows");
    equal(flashinfer.track.destinations, {10}, "FlashInfer snapshot destination is a pool slot");
    // Reusing a request with no track plan must not retain the previous plan.
    b.mamba_track_seqlens_cpu.reset(); b.mamba_track_indices_cpu.reset();
    metadata = make_glm5_next_forward_metadata(b, slots, 12, 3);
    check(!metadata.linear.track_conv_indices.defined() && metadata.track.batch_rows.numel() == 0,
        "untracked forward retained a previous snapshot plan");
    b.forward_mode = ForwardMode::DECODE; b.input_ids = at::zeros({3}, at::kLong);
    b.mamba_track_mask_cpu = {{true, false, true}};
    b.mamba_track_indices_cpu = {{10, 0, 11}};
    metadata = make_glm5_next_forward_metadata(b, slots, 12, 3);
    equal(metadata.linear.cache_indices, {9, 7, 2}, "decode recurrent indices");
    equal(metadata.linear.query_start_loc, {0, 1, 2, 3}, "decode packed-token starts");
    equal(metadata.linear.track_ssm_final_src, {9, 2}, "decode masked working slots");
    equal(metadata.linear.track_ssm_final_dst, {10, 11}, "decode masked destination slots");
    check(metadata.linear.decode && metadata.linear.num_tokens == 3, "decode shape");
    // DP MLP synchronization relabels real decode rows as one-token extends.
    // Recurrent state updates and tracking must retain decode semantics.
    b.original_forward_mode = ForwardMode::DECODE;
    b.forward_mode = ForwardMode::EXTEND;
    auto relabeled = make_glm5_next_forward_metadata(b, slots, 12, 3);
    check(relabeled.linear.decode && relabeled.linear.num_tokens == 3,
        "DP relabel selected recurrent prefill metadata");
    equal(relabeled.linear.query_start_loc, {0, 1, 2, 3}, "relabeled decode query starts");
    equal(relabeled.linear.track_ssm_final_src, {9, 2}, "relabeled decode tracked source");
    equal(relabeled.linear.track_ssm_final_dst, {10, 11}, "relabeled decode tracked destination");
    check(b.forward_mode == ForwardMode::EXTEND, "linear metadata changed full attention mode");
    b.original_forward_mode.reset(); b.forward_mode = ForwardMode::DECODE;
    b.mamba_track_indices_cpu = {{13, 0, 11}};
    rejects([&] { make_glm5_next_forward_metadata(b, slots, 12, 3); });
    b.mamba_track_mask_cpu.reset(); b.mamba_track_indices_cpu.reset();
    b.req_pool_indices_cpu[1] = 0;
    rejects([&] { make_glm5_next_forward_metadata(b, slots, 12, 3); });
    b.req_pool_indices_cpu[1] = 1; slots[1] = 0;
    rejects([&] { make_glm5_next_forward_metadata(b, slots, 12, 3); });
    slots[1] = 7; b.forward_mode = ForwardMode::EXTEND;
    rejects([&] { make_glm5_next_forward_metadata(b, slots, 12, 3); });
    b.input_ids = at::zeros({210}, at::kLong); b.extend_prefix_lens_cpu = {{0}};
    rejects([&] { make_glm5_next_forward_metadata(b, slots, 12, 3); });
    b.extend_prefix_lens_cpu = {{0, 256, 512}};
    b.mamba_track_seqlens_cpu = {{66, -1, -1}}; b.mamba_track_indices_cpu = {{10, 0, 0}};
    rejects([&] { make_glm5_next_forward_metadata(b, slots, 12, 3); });
    b = ForwardBatch{}; b.forward_mode = ForwardMode::TARGET_VERIFY; b.batch_size = 6;
    b.req_pool_indices_cpu = {3, 1, 4, 0, 0, 0}; b.input_ids = at::zeros({24}, at::kLong);
    auto spec = std::make_shared<Glm5NextVerifyInput>();
    spec->draft_token_num = 4; spec->real_batch_size = 3; b.spec_info = spec;
    metadata = make_glm5_next_forward_metadata(b, slots, 12, 3, 4);
    equal(metadata.linear.cache_indices, {9, 7, 2, -1, -1, -1}, "verify working slots and padding");
    equal(metadata.linear.intermediate_indices, {0, 1, 2, 3, 4, 4}, "verify positional/discard scratch rows");
    check(metadata.linear.positional_scratch_rows == 5, "six physical rows fit five scratch rows");
    equal(metadata.linear.query_start_loc, {0, 4, 8, 12, 12, 12, 12}, "verify empty padded query ranges");
    auto smaller = GatedDeltaBatch::positional_target_verify(at::zeros({2}, at::kInt), 4, 4, 2);
    check(smaller.positional_scratch_rows == 2, "short verify uses its two live rows");
    rejects([&] { (void)GatedDeltaBatch::positional_target_verify(at::zeros({6}, at::kInt), 4, 4, 5); });
    check(metadata.linear.target_verify && metadata.linear.draft_tokens == 4 &&
        !metadata.linear.track_ssm_final_dst.defined(), "verify defers accepted-state commit");
    spec->retrieve_next_token = at::full({6, 4}, -1, at::kInt);
    rejects([&] { make_glm5_next_forward_metadata(b, slots, 12, 3, 4); });
    spec->retrieve_next_sibling = at::full({6, 4}, -1, at::kInt);
    metadata = make_glm5_next_forward_metadata(b, slots, 12, 3, 4);
    check(metadata.linear.retrieve_parent_token.sizes() == spec->retrieve_next_token.sizes(), "verify tree parent scratch");
    spec->retrieve_next_token = at::zeros({6, 4}, at::kLong);
    rejects([&] { make_glm5_next_forward_metadata(b, slots, 12, 3, 4); });
    spec->retrieve_next_token = at::Tensor(); spec->retrieve_next_sibling = at::Tensor();
    spec->real_batch_size = 5;
    rejects([&] { make_glm5_next_forward_metadata(b, slots, 12, 3, 4); });
    spec->real_batch_size = 3; spec->draft_token_num = 3;
    rejects([&] { make_glm5_next_forward_metadata(b, slots, 12, 3, 4); });
    spec->draft_token_num = 4; b.spec_info.reset();
    rejects([&] { make_glm5_next_forward_metadata(b, slots, 12, 3, 4); });
    // Real DP preparation, not hand-built padding: empty/unequal decode and
    // an idle shard relabeled as a dummy extend beside another shard's prefill.
    for (bool idle : {false, true}) for (bool extend_peer : {false, true}) {
      b = ForwardBatch{};
      b.forward_mode = idle ? ForwardMode::IDLE : ForwardMode::DECODE;
      b.batch_size = idle ? 0 : 2;
      const auto rows = b.batch_size;
      b.input_ids = at::zeros({rows}, at::kLong);
      b.positions = at::zeros({rows}, at::kLong);
      b.req_pool_indices = at::arange(1, rows + 1, at::kLong);
      b.req_pool_indices_cpu = idle ? std::vector<std::int64_t>{} : std::vector<std::int64_t>{1, 2};
      b.seq_lens = at::full({rows}, 5, at::kLong);
      b.seq_lens_cpu.assign(rows, 5); b.seq_lens_sum = rows * 5;
      b.out_cache_loc = at::zeros({rows}, at::kLong);
      b.global_num_tokens_cpu = std::vector<std::int64_t>{rows, 4};
      b.global_num_tokens_for_logprob_cpu = *b.global_num_tokens_cpu;
      b.global_num_tokens_gpu = at::tensor(*b.global_num_tokens_cpu, at::kLong);
      b.is_extend_in_batch = extend_peer;
      b.mamba_track_indices_cpu = std::vector<std::int64_t>(rows, 10);
      b.mamba_track_mask_cpu = std::vector<bool>(rows, true);
      if (idle) {
        auto empty = make_glm5_next_forward_metadata(b, slots, 12, 3);
        equal(empty.linear.query_start_loc, {0}, "empty idle indptr");
        check(empty.linear.cache_indices.numel() == 0, "idle retained prior recurrent slots");
      }
      DpAttentionConfig dp{ParallelTopology(4, 2), 0, 128, at::kBFloat16, true};
      b.prepare_mlp_sync_batch(dp, 1);
      auto mapped = make_glm5_next_forward_metadata(b, slots, 12, 3);
      if (idle && extend_peer) {
        equal(mapped.linear.cache_indices, {0}, "idle dummy extend reserved slot");
        equal(mapped.linear.query_start_loc, {0, 4}, "idle dummy extend packed rows");
        check(!mapped.linear.decode, "idle relabel lost physical extend mode");
      } else if (!idle && extend_peer) {
        equal(mapped.linear.cache_indices, {7,3}, "relabeled decode real slots");
        equal(mapped.linear.query_start_loc, {0,1,2}, "relabeled decode logical rows");
        equal(mapped.linear.track_ssm_final_src, {7,3}, "relabeled decode tracked slots");
      } else {
        equal(mapped.linear.cache_indices, idle ? std::initializer_list<std::int64_t>{0,0,0,0}
            : std::initializer_list<std::int64_t>{7,3,0,0}, "padded decode reserved slots");
        equal(mapped.linear.query_start_loc, {0,1,2,3,4}, "padded decode indptr");
        if (!idle) equal(mapped.linear.track_ssm_final_src, {7,3}, "padding entered tracking");
      }
    }
    rejects([&] { resolve_mamba_cache_indices({1, 0}, slots, 12, 2); });
    rejects([&] { resolve_mamba_cache_indices({1, 2}, slots, 12, 1); });
    rejects([&] { resolve_mamba_cache_indices({}, slots, 12, 1); });
    // Speculative windows can close more than one pooled-index group. Keep
    // their destination/scratch capacity independent of recurrent slots.
    auto plan = make_kpool_write_plan(3, 8, 4, at::kCPU, true);
    check(plan.write_loc.sizes() == at::IntArrayRef({3, 2}) &&
        plan.seqlens_per_q.numel() == 24 && plan.effective_n_per_batch.numel() == 3,
        "multi-pool speculative capacity");
    check(!make_kpool_write_plan(1, 2, 4, at::kCPU, false).effective_n_per_batch.defined(),
        "verify must write every candidate");
    rejects([&] { make_kpool_write_plan(0, 4, 4, at::kCPU, false); });
    rejects([&] { make_kpool_write_plan(2, 0, 4, at::kCPU, false); });
    rejects([&] { make_kpool_write_plan(2, 4, 3, at::kCPU, false); });
    rejects([&] { make_kpool_write_plan(2, std::numeric_limits<std::int32_t>::max(), 4, at::kCPU, false); });
    std::cout << "PASS GLM packed extend, prefix snapshots, masked decode and invalid mappings\n";
  } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
