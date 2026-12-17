#include <torch/torch.h>

#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <vector>

#include "qvac_grid/mem_cache/request_to_token_pool.h"

namespace {

void require(bool condition, const char* message) {
  if (!condition) throw std::runtime_error(message);
}

template <typename Exception, typename Function>
void require_throws(Function&& function, const char* message) {
  try {
    function();
  } catch (const Exception&) {
    return;
  }
  throw std::runtime_error(message);
}

}  // namespace

int main() {
  try {
    require_throws<std::invalid_argument>(
        []() { qvac_grid::RequestToTokenPool invalid(0, 4, at::Device(at::kCPU)); },
        "zero-sized request pools must be rejected");

    qvac_grid::RequestToTokenPool pool(3, 4, at::Device(at::kCPU));
    require(pool.req_to_token().dim() == 2 &&
                pool.req_to_token().size(0) == 4 &&
                pool.req_to_token().size(1) == 4,
            "pool must include the upstream-compatible padding row");
    require(pool.req_to_token().scalar_type() == at::kInt,
            "request-to-token mappings must use int32");
    require(pool.req_to_token().select(0, 0).count_nonzero().item<int>() == 0,
            "padding row must start empty");
    require(pool.available_size() == 3 && pool.used_size() == 0 &&
                pool.mapping_capacity() == 12 && pool.mapped_token_count() == 0,
            "initial capacity accounting is wrong");

    auto none = pool.allocate_rows(0);
    require(none && none->empty() && pool.available_size() == 3,
            "zero-row allocation must be a no-op");

    auto first = pool.allocate_rows(2);
    require(first && *first == std::vector<qvac_grid::RequestSlotAllocation>(
                                   {{2, 1}, {3, 1}}),
            "allocation must deterministically consume the free-list suffix");
    require(pool.available_size() == 1 && pool.used_size() == 2,
            "allocation accounting is wrong");

    pool.write((*first)[0], 1, {7, 8});
    pool.write((*first)[0], 2, {9});
    require(pool.mapped_token_count() == 2,
            "overwriting a mapping must not double-count capacity");
    require(torch::equal(pool.req_to_token().select(0, 2),
                         torch::tensor({0, 7, 9, 0}, torch::kInt32)),
            "mapping write produced the wrong row");
    require(!pool.allocate_rows(2),
            "allocation beyond available request rows must fail cleanly");

    auto last = pool.allocate_rows(1);
    require(last && last->front() == qvac_grid::RequestSlotAllocation{1, 1} &&
                pool.available_size() == 0,
            "final request row was not allocated");

    const qvac_grid::RequestSlotAllocation stale = (*first)[0];
    pool.release_rows({stale});
    require(pool.available_size() == 1 && pool.mapped_token_count() == 0,
            "release must return capacity and clear mappings");
    auto reused = pool.allocate_rows(1);
    require(reused && reused->front() == qvac_grid::RequestSlotAllocation{2, 2},
            "released request row must be reused with a new generation");
    require_throws<std::logic_error>(
        [&]() { pool.release_rows({stale}); },
        "stale allocation must not release a reused request row");
    require(pool.used_size() == 3,
            "failed stale release must leave accounting unchanged");

    require_throws<std::out_of_range>(
        [&]() { pool.write(reused->front(), 3, {10, 11}); },
        "mapping writes beyond context capacity must fail");
    require_throws<std::invalid_argument>(
        [&]() { pool.release_rows({reused->front(), reused->front()}); },
        "duplicate release must fail atomically");
    require(pool.used_size() == 3,
            "failed duplicate release must leave accounting unchanged");

    pool.release_rows({(*first)[1], last->front(), reused->front()});
    require(pool.available_size() == 3 && pool.used_size() == 0,
            "all request rows must be reusable after release");

    std::int64_t cancelled_slot = -1;
    {
      auto lease = pool.allocate();
      require(lease && lease->valid(), "lease allocation failed");
      cancelled_slot = lease->slot();
      lease->write(0, {41, 42, 43});
      require(pool.used_size() == 1 && pool.mapped_token_count() == 3,
              "lease accounting is wrong");
    }
    require(pool.available_size() == 3 && pool.mapped_token_count() == 0,
            "lease destruction must clean up a cancelled request");
    require(pool.req_to_token()
                    .select(0, cancelled_slot)
                    .count_nonzero()
                    .item<int>() == 0,
            "cancelled request mappings must be cleared");

    pool.clear();
    auto after_clear = pool.allocate();
    require(after_clear && after_clear->slot() == 3 &&
                after_clear->generation() == 2,
            "clear must restore deterministic slots without reusing generations");
    after_clear->cancel();
    require(!after_clear->valid() && pool.available_size() == 3,
            "explicit cancellation must release the request row");

    qvac_grid::RequestToTokenPool flush_pool(1, 2, at::Device(at::kCPU));
    const auto before_flush = flush_pool.allocate_rows(1);
    require(before_flush && before_flush->front().generation == 1,
            "flush generation setup failed");
    const qvac_grid::RequestSlotAllocation pre_flush_handle = before_flush->front();
    flush_pool.clear();
    const auto after_flush = flush_pool.allocate_rows(1);
    require(after_flush && after_flush->front().generation == 2 &&
                !flush_pool.active(pre_flush_handle),
            "clear reused a pre-flush request generation");
    require_throws<std::logic_error>(
        [&]() { flush_pool.release_rows({pre_flush_handle}); },
        "pre-flush handles must remain stale after row reuse");
    flush_pool.release_rows(*after_flush);

    // allocate_row: a row leased elsewhere, claimed by its slot.
    qvac_grid::RequestToTokenPool mirror(3, 2, at::Device(at::kCPU));
    const auto claimed = mirror.allocate_row(2);
    require(claimed && claimed->slot == 2 && claimed->generation == 1 &&
                mirror.active(*claimed) && mirror.available_size() == 2,
            "allocate_row must claim the named free row");
    require(!mirror.allocate_row(2).has_value() && !mirror.allocate_row(0).has_value() &&
                !mirror.allocate_row(4).has_value(),
            "allocate_row must refuse taken, padding and out-of-range rows");
    const auto next = mirror.allocate_rows(1);
    require(next && next->front().slot == 3,
            "allocate_row must leave the other free rows in order");
    mirror.release_rows({*claimed});
    const auto reclaimed = mirror.allocate_row(2);
    require(reclaimed && reclaimed->generation == 2,
            "allocate_row must advance the row's generation");

    // Sparse writes and rejected speculative suffixes must remain correct
    // when capacity is much larger than the request's actual mapping span.
    qvac_grid::RequestToTokenPool sparse(2, 1 << 20, at::Device(at::kCPU));
    const auto rows = *sparse.allocate_rows(2);
    sparse.write(rows[0], 32, std::vector<std::int32_t>{7, 8});
    sparse.write(rows[0], 128, torch::tensor({9, 10}, torch::kInt32));
    sparse.write(rows[1], 512, std::vector<std::int32_t>{11});
    sparse.truncate(rows[0], 129);
    require(sparse.mapped_token_count() == 4 &&
                sparse.req_to_token()[rows[0].slot][128].item<int>() == 9 &&
                sparse.req_to_token()[rows[0].slot][129].item<int>() == 0,
            "truncation must retain sparse prefixes and clear only the suffix");
    sparse.truncate(rows[0], 1000);  // No extension of the mapped span.
    sparse.truncate(rows[0], 32);
    require(sparse.mapped_token_count() == 1 &&
                sparse.req_to_token().select(0, rows[0].slot).count_nonzero().item<int>() == 0,
            "repeated truncation must clear the previous sparse span");
    sparse.write(rows[0], 64, std::vector<std::int32_t>{12, 13});
    sparse.release_rows({rows[0]});
    require(sparse.mapped_token_count() == 1 &&
                sparse.req_to_token().select(0, rows[0].slot).count_nonzero().item<int>() == 0 &&
                sparse.req_to_token()[rows[1].slot][512].item<int>() == 11,
            "release must clear rewritten mappings without touching other rows");
    const auto again = *sparse.allocate_row(rows[0].slot);
    sparse.write(again, 3, torch::tensor({14, 15}, torch::kInt32));
    sparse.truncate(again, 4);
    require(sparse.mapped_token_count() == 2,
            "tensor writes after row reuse must track rejected suffixes");
    sparse.clear();
    const auto cleared = *sparse.allocate_row(rows[0].slot);
    sparse.write(cleared, 1, std::vector<std::int32_t>{16});
    sparse.release_rows({cleared});
    require(sparse.mapped_token_count() == 0 && sparse.req_to_token().count_nonzero().item<int>() == 0,
            "clear must reset mapping spans before row reuse");

    std::cout << "component=request_to_token_pool\n"
              << "padding_row_reserved=true\n"
              << "deterministic_allocation=true\n"
              << "exhaustion_safe=true\n"
              << "generation_guarded_reuse=true\n"
              << "flush_generation_safe=true\n"
              << "cancellation_cleanup=true\n"
              << "capacity_accounting=true\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
