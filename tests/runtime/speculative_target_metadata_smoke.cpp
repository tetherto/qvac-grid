#include "qvac_grid/speculative/ngram_info.h"
#include "qvac_grid/speculative/ngram_worker.h"
#include "qvac_grid/layers/attention/gdn_attention_metadata.h"
#include "qvac_grid/layers/attention/gated_full_attention.h"
#include "qvac_grid/layers/attention/paged_attention_backend.h"
#include "qvac_grid/scheduler/scheduler.h"
#include "qvac_grid/multimodal/multimodal.h"

#include <iostream>

using namespace qvac_grid;
namespace {
void require(bool condition, const char* message) {
  if (!condition) throw std::runtime_error(message);
}
template<class F> void rejects(F&& f) {
  try { f(); } catch (const std::invalid_argument&) { return; }
  throw std::runtime_error("malformed target metadata was accepted");
}
}
int main() {
  try {
    // The request envelope owns the unpadded text; the serving prompt may
    // contain wide multimodal cache identities that must never hit corpus.
    Req request("request", {1, 0x100000002LL, 3}, 8);
    auto mm = std::make_shared<MultimodalProcessorOutput>();
    mm->input_ids = {1, 2, 3};
    mm->padded_input_ids = request.origin_input_ids;
    request.mm_inputs = mm;
    request.output_ids = {4, 5};
    const auto row = speculative_request_view(request, 7, 2);
    require(row.state_slot == 7 && row.inflight_steps == 2 && row.rid == "request" &&
        row.rid.data() == request.rid.data() &&
        row.origin_input_ids_unpadded.data() == mm->input_ids.data() &&
        row.output_ids.data() == request.output_ids.data(), "scheduler context must borrow unpadded histories");
    NgramCorpusOptions options;
    options.capacity = 128;
    options.max_trie_depth = 4;
    options.draft_token_num = 4;
    options.max_bfs_breadth = 2;
    NgramDraftState worker(options);
    std::vector<std::int32_t> accepted{6, 7, 0, 0};
    std::vector<std::size_t> lengths{2};
    const auto proposal = worker.prepare_draft_tokens(std::span(&row, 1), {accepted, lengths});
    require(proposal.tails == std::vector<NgramTokens>{{4, 5, 6, 7}} &&
        proposal.total_lengths == std::vector<std::size_t>{7}, "scheduler context lost pending outputs or unpadded lengths");
    worker.update_ngram_corpus();
    worker.corpus().synchronize();
    request.mm_inputs.reset();
    require(speculative_request_view(request, 4, 1).origin_input_ids_unpadded.data() ==
        request.origin_input_ids.data(), "text request context must borrow its prompt");

    AttentionBackend backend;
    std::size_t cases = 0;
    for (const auto width : {1, 4, 12, 33, 129}) {
      for (const auto bs : {1, 3}) {
        ForwardBatch f;
        f.forward_mode = ForwardMode::TARGET_VERIFY;
        f.batch_size = bs;
        f.input_ids = at::arange(bs * width, at::kLong);
        f.positions = f.input_ids.clone();
        f.out_cache_loc = f.input_ids + 10;
        f.seq_lens = at::arange(bs, at::kLong) + 7;
        f.forward_metadata_ready = true;
        // Stale extend tracking must not become in-forward verify tracking.
        f.mamba_track_mask = at::ones({bs}, at::kBool);
        auto spec = std::make_shared<NgramVerifyInput>();
        spec->draft_token_num = width;
        spec->retrieve_next_token = at::full({bs, width}, -1, at::kLong);
        spec->retrieve_next_sibling = at::full({bs, width}, -1, at::kLong);
        spec->attn_args.kv_indices = at::arange(bs * width + 10, at::kInt);
        spec->attn_args.kv_indptr = at::arange(bs + 1, at::kInt) * width;
        spec->attn_args.qo_indptr = spec->attn_args.kv_indptr;
        f.spec_info = spec;
        const auto slots = at::arange(bs, at::kInt) * 3 + 1;
        const auto scratch = at::arange(bs, at::kInt);
        const auto gdn = GatedDeltaBatch::target_verify_batch(f, slots, scratch);
        require(gdn.target_verify && !gdn.decode && gdn.num_sequences == bs &&
            gdn.num_tokens == bs * width && gdn.draft_tokens == width &&
            gdn.cache_indices.is_same(slots) && gdn.intermediate_indices.is_same(scratch) &&
            gdn.retrieve_next_token.is_same(spec->retrieve_next_token) &&
            gdn.retrieve_next_sibling.is_same(spec->retrieve_next_sibling) &&
            !gdn.retrieve_parent_token.is_same(spec->retrieve_next_token) &&
            !gdn.track_ssm_final_dst.defined() &&
            at::equal(gdn.query_start_loc, spec->attn_args.qo_indptr), "generic target recurrent metadata differs");
        const auto full = speculative_full_attention_batch(f, backend);
        require(full.backend == &backend && full.extend_mode == ForwardMode::TARGET_VERIFY &&
            full.num_tokens == bs * width && full.positions.is_same(f.positions) &&
            full.out_cache_loc.is_same(f.out_cache_loc) &&
            full.kv_indices.is_same(spec->attn_args.kv_indices) &&
            full.qo_indptr.is_same(spec->attn_args.qo_indptr), "generic target full-attention metadata differs");
        spec->retrieve_next_sibling = at::Tensor();
        rejects([&] { (void)GatedDeltaBatch::target_verify_batch(f, slots, scratch); });
        spec->retrieve_next_token = at::Tensor();
        require(!GatedDeltaBatch::target_verify_batch(f, slots, scratch).retrieve_parent_token.defined(),
            "linear verify unexpectedly allocated tree metadata");
        f.forward_mode = ForwardMode::DECODE;
        rejects([&] { (void)GatedDeltaBatch::target_verify_batch(f, slots, scratch); });
        rejects([&] { (void)speculative_full_attention_batch(f, backend); });
        f.forward_mode = ForwardMode::TARGET_VERIFY;
        f.forward_metadata_ready = false;
        rejects([&] { (void)speculative_full_attention_batch(f, backend); });
        spec->draft_token_num = 0;
        rejects([&] { (void)GatedDeltaBatch::target_verify_batch(f, slots, scratch); });
        ++cases;
      }
    }
    std::cout << cases << " target metadata cases; scheduler unpadded/pending context passes\n";
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
