#include "qvac_grid/speculative/spec_utils.h"
#include "qvac_grid/model_executor/forward_batch.h"
#include "qvac_grid/mem_cache/paged_attention_kv_pool.h"
#include <iostream>

using namespace qvac_grid;
int main() {
  try {
    ForwardBatch f;
    const auto stale = at::tensor({1, 0}, at::kInt).to(at::kBool);
    f.mamba_track_mask = stale;
    f.mamba_track_mask_cpu = {true, false};
    f.mamba_track_seqlens = at::tensor({64, 128}, at::kLong);
    f.mamba_track_seqlens_cpu = {64, 128};
    const auto tracks = at::tensor({5, -1}, at::kLong);
    prepare_mamba_track_for_verify(f, tracks, false);
    TORCH_CHECK(f.mamba_track_mask.is_same(stale) && !f.mamba_track_indices.defined());
    prepare_mamba_track_for_verify(f, tracks, true);
    TORCH_CHECK(f.mamba_track_indices.is_same(tracks) &&
        !f.mamba_track_mask.defined() && !f.mamba_track_seqlens.defined() &&
        !f.mamba_track_mask_cpu && !f.mamba_track_seqlens_cpu);
    prepare_mamba_track_for_verify(f, {}, true);
    TORCH_CHECK(!f.mamba_track_indices.defined());
    // Real pool storage and a recording kernel boundary. Retaining
    // the plan in the pool must retain all layers and warm exactly once.
    PagedAttentionKvPool pool(4, 64, 1, 64, 8, at::kCPU, at::kFloat);
    for (int i=0; i<3; ++i) (void)pool.register_mha_layer(2);
    std::vector<at::Tensor> buffers, original;
    for (const bool key : {true, false})
      for (std::size_t i=0; i<pool.layer_count(); ++i) {
        auto b = key ? pool.key_cache(i) : pool.value_cache(i);
        b.copy_(at::arange(b.numel(), b.options()).reshape(b.sizes()) + buffers.size()*10000);
        buffers.push_back(b); original.push_back(b.clone());
      }
    int calls = 0;
    const KvCacheCopyKernel kernel = [&](const auto& pointers, const auto&, const auto& dst,
        const auto& src, auto count, auto, const auto&) {
      TORCH_CHECK(pointers.numel() == static_cast<std::int64_t>(buffers.size()));
      for (std::size_t i=0; i<buffers.size(); ++i) {
        TORCH_CHECK(pointers.template data_ptr<std::uint64_t>()[i] ==
            reinterpret_cast<std::uintptr_t>(buffers[i].data_ptr()));
        buffers[i].index_copy_(0, dst.narrow(0, 0, count),
            buffers[i].index_select(0, src.narrow(0, 0, count)));
      }
      ++calls;
    };
    pool.init_kv_copy_and_warmup(kernel);
    pool.init_kv_copy_and_warmup(kernel);
    TORCH_CHECK(calls == 1);
    const auto index = at::tensor({0, 3, -1, 4, 7, 6}, at::kInt).reshape({2,3});
    const auto verify_loc = at::arange(11, 19, at::kLong);
    // The current request row no longer identifies this verify window.
    pool.state_to_token().fill_(61);
    move_accept_tokens_to_target_kvcache(pool, index, verify_loc, 4);
    const auto dst = at::tensor({11, 12, 15, 16, 17, 0}, at::kLong);
    const auto src = at::tensor({11, 14, 15, 18, 17, 0}, at::kLong);
    for (std::size_t i=0; i<buffers.size(); ++i)
      TORCH_CHECK(at::equal(buffers[i].index_select(0, dst), original[i].index_select(0, src)));
    TORCH_CHECK(calls == 2);
    bool rejected = false;
    try { (void)pool.register_mha_layer(2); }
    catch (const std::logic_error&) { rejected = true; }
    TORCH_CHECK(rejected);
    PagedAttentionKvPool empty(1, 1, 1, 1, 1, at::kCPU);
    empty.init_kv_copy_and_warmup(KvCacheCopyKernel{});
    empty.move_kv_cache({}, {});
    std::cout << "target-owned KV copy, recycled rows, tracking reset and empty pools pass\n";
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n'; return 1;
  }
}
