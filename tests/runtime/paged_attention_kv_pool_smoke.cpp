#include <torch/torch.h>

#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <vector>

#include "qvac_grid/mem_cache/paged_sequence_allocator.h"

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

at::Tensor locations(const std::vector<std::int32_t>& values) {
  return at::tensor(values, at::TensorOptions().dtype(at::kInt));
}

}  // namespace

int main() {
  try {
    require_throws<std::invalid_argument>(
        []() {
          qvac_grid::PagedAttentionKvPool invalid(
              2, 10, 0, 4, 2, at::Device(at::kCPU), at::kFloat);
        },
        "zero page sizes must be rejected");
    // No fixed QSA context stride (qsa_sequence_capacity_smoke covers wide
    // rows); a misaligned compression ratio is still rejected.
    qvac_grid::PagedAttentionKvPool invalid_qsa(
        2, 64, 8, 1, 2, at::Device(at::kCPU), at::kFloat, true);
    require_throws<std::invalid_argument>(
        [&]() {
          (void)invalid_qsa.register_layer(qvac_grid::AttentionKvKind::Qsa, 3);
        },
        "QSA pages misaligned to the compression ratio must be rejected");
    require(invalid_qsa.layer_count() == 0,
            "failed QSA registration retained a layer descriptor");

    qvac_grid::PagedAttentionKvPool pool(
        4, 18, 8, 4, 2, at::Device(at::kCPU), at::kFloat);
    qvac_grid::PagedSequenceAllocator pool_allocator(pool);
    const std::size_t mha = pool.register_layer(qvac_grid::AttentionKvKind::Mha);
    const std::size_t qsa = pool.register_layer(qvac_grid::AttentionKvKind::Qsa);
    require(mha == 0 && qsa == 1 && pool.layer_count() == 2,
            "MHA and QSA layers were not registered");
    require(pool.key_cache(mha).dim() == 2 &&
                pool.key_cache(mha).size(0) == 40 &&
                pool.key_cache(mha).size(1) == 2,
            "page zero must reserve one padded physical page");
    require(pool.key_cache(mha).narrow(0, 0, 8).count_nonzero().item<int>() == 0,
            "padding page must start empty");

    auto source = pool_allocator.allocate_sequence(0);
    require(source.has_value(), "source sequence allocation failed");
    auto source_locations = pool_allocator.reserve(*source, 3);
    require(source_locations &&
                *source_locations == std::vector<std::int32_t>({8, 9, 10}),
            "first sequence did not receive page one");
    require(pool_allocator.sequence_length(0) == 0 && pool_allocator.reserved_length(0) == 3,
            "reserve must not commit tokens");
    const at::Tensor stable_first_page =
        at::arange(8, 16, at::TensorOptions().dtype(at::kInt));
    require(torch::equal(pool.state_to_token().select(0, 0).narrow(0, 0, 8),
                         stable_first_page),
            "allocated page locations were not pre-mapped");
    pool_allocator.truncate(*source, 2);
    require(pool_allocator.sequence_length(0) == 2 &&
                torch::equal(pool.state_to_token()
                                 .select(0, 0)
                                 .narrow(0, 0, 8),
                             stable_first_page),
            "partial-page truncation discarded stable page mappings");
    require_throws<std::invalid_argument>(
        [&]() { (void)pool_allocator.fork_sequence(*source, 1); },
        "QSA forks must reject incomplete compression groups");
    source_locations = pool_allocator.reserve(*source, 4);
    pool_allocator.commit(*source, 4);
    require(source_locations &&
                *source_locations ==
                    std::vector<std::int32_t>({8, 9, 10, 11}),
            "compression-aligned source extension failed");
    require(pool_allocator.available_pages() == 3 && pool_allocator.used_pages() == 1,
            "initial page accounting is wrong");
    require(pool.page_table().index({0, 0}).item<std::int32_t>() == 1,
            "page table did not record the physical page");

    const at::Tensor source_key =
        at::tensor(std::vector<float>{
                       1.0F, 10.0F, 2.0F, 20.0F,
                       3.0F, 30.0F, 4.0F, 40.0F})
            .view({4, 2});
    const at::Tensor source_value = source_key + 100.0F;
    pool.store(mha, locations(*source_locations), source_key, source_value);
    pool.store(qsa, locations(*source_locations), source_key + 1000.0F,
               source_value + 1000.0F);
    pool.qsa_compressed_key_cache(qsa).index({2}).fill_(77.0F);

    auto child = pool_allocator.fork_sequence(*source, 1);
    require(child && pool_allocator.available_pages() == 3,
            "fork must share prefix pages without allocating");
    auto child_locations = pool_allocator.reserve(*child, 5);
    require(child_locations &&
                *child_locations ==
                    std::vector<std::int32_t>({16, 17, 18, 19, 20}) &&
                pool_allocator.copy_on_write_count() == 1,
            "partial shared page was not copied before extension");
    const at::Tensor dynamic_states =
        at::tensor(std::vector<std::int32_t>{1},
                   at::TensorOptions().dtype(at::kInt));
    const at::Tensor dynamic_positions =
        at::tensor(std::vector<std::int64_t>{0, 3, 4},
                   at::TensorOptions().dtype(at::kLong))
            .view({1, 3});
    require(
        torch::equal(
            pool.locations_for_positions(dynamic_states, dynamic_positions),
            at::tensor(std::vector<std::int64_t>{16, 19, 20})
                .view({1, 3})),
        "tensor-indexed locations selected the padding state row");
    require(
        torch::equal(
            pool.page_table_for_states(dynamic_states),
            pool.page_table().narrow(0, 1, 1)),
        "tensor-indexed page table selected the padding state row");
    require(
        torch::equal(
            pool.locations_for_positions(
                at::tensor(
                    std::vector<std::int32_t>{0, 1},
                    at::TensorOptions().dtype(at::kInt)),
                at::tensor(
                    std::vector<std::int64_t>{0, 4},
                    at::TensorOptions().dtype(at::kLong))),
            at::tensor(std::vector<std::int64_t>{8, 20})),
        "pairwise tensor-indexed locations did not preserve row identity");
    const auto i64 = at::TensorOptions().dtype(at::kLong);
    const auto repeated_states = at::tensor({1, 0, 1}, i64);
    require(torch::equal(
                pool.locations_for_positions(
                    repeated_states, at::tensor({4, 0, 3}, i64)),
                at::tensor({20, 8, 19}, i64)),
            "duplicate state slots changed pairwise locations");
    const auto matrix_positions =
        at::tensor({0, 4, 0, 3, 3, 4}, i64).view({3, 2});
    require(torch::equal(
                pool.locations_for_positions(repeated_states, matrix_positions),
                pool.state_to_token().index_select(0, repeated_states)
                    .gather(1, matrix_positions).to(at::kLong)),
            "matrix locations differ from row-gather reference");
    for (const auto& shape : std::vector<std::vector<std::int64_t>>{
             {0}, {0, 3}, {0, 0}}) {
      const auto empty = pool.locations_for_positions(
          at::empty({0}, i64), at::empty(shape, i64));
      require(empty.sizes().vec() == shape && empty.scalar_type() == at::kLong,
              "empty location shape or dtype changed");
    }
    require(pool.locations_for_positions(repeated_states, at::empty({3, 0}, i64))
                    .sizes().vec() == std::vector<std::int64_t>({3, 0}),
            "zero-column location shape changed");
    for (const auto bad_state : {-1, 4}) {
      require_throws<c10::Error>(
          [&]() {
            (void)pool.locations_for_positions(
                at::tensor({bad_state}, i64), at::tensor({0}, i64));
          }, "out-of-bounds state must not wrap");
      require_throws<c10::Error>(
          [&]() {
            (void)pool.locations_for_positions(
                at::tensor({bad_state}, i64), at::empty({1, 0}, i64));
          }, "zero-column lookup must still validate states");
    }
    for (const auto bad_position : {-1, 18}) {
      for (const bool matrix : {false, true}) {
        require_throws<c10::Error>(
            [&]() {
              auto positions = at::tensor({bad_position}, i64);
              if (matrix) positions = positions.view({1, 1});
              (void)pool.locations_for_positions(
                  at::tensor({0}, i64), positions);
            }, "out-of-bounds position must not wrap");
      }
    }
    require(torch::equal(
                pool.gather_key(
                    mha, locations(std::vector<std::int32_t>{16, 17, 18, 19})),
                source_key),
            "copy-on-write did not preserve MHA data");
    require(torch::equal(
                pool.gather_key(
                    qsa, locations(std::vector<std::int32_t>{16, 17, 18, 19})),
                source_key + 1000.0F),
            "copy-on-write did not preserve QSA data");
    require(
        pool.qsa_compressed_key_cache(qsa).index({4}).eq(77.0F).all().item<bool>(),
        "copy-on-write did not preserve QSA compressed index state");
    pool.store(
        mha, locations({20}),
        at::tensor(std::vector<float>{5.0F, 50.0F}).view({1, 2}),
        at::tensor(std::vector<float>{105.0F, 150.0F}).view({1, 2}));
    require(torch::equal(
                pool.gather_key(mha, locations({8, 9, 10, 11})), source_key),
            "child extension mutated the shared source prefix");

    source_locations = pool_allocator.reserve(*source, 9);
    pool_allocator.commit(*source, 9);
    require(source_locations &&
                *source_locations ==
                    std::vector<std::int32_t>(
                        {8, 9, 10, 11, 12, 13, 14, 15, 24}),
            "extension across a page boundary produced wrong locations");
    require(pool_allocator.available_pages() == 1,
            "chunk-boundary growth consumed the wrong number of pages");

    auto third = pool_allocator.allocate_sequence(2);
    require(third.has_value(), "third sequence row allocation failed");
    const auto before_oom_pages = pool_allocator.page_ids(*third);
    require(!pool_allocator.reserve(*third, 16) &&
                pool_allocator.page_ids(*third) == before_oom_pages &&
                pool_allocator.sequence_length(2) == 0 &&
                pool_allocator.out_of_memory_count() == 1,
            "OOM must fail atomically without consuming pages");
    require(pool_allocator.reserve(*third, 8).has_value(),
            "remaining page was not reusable after OOM");

    const auto source_pages_before_oom = pool_allocator.page_ids(*source);
    require(!pool_allocator.reserve(*source, 17) &&
                pool_allocator.page_ids(*source) == source_pages_before_oom &&
                pool_allocator.sequence_length(0) == 9,
            "extension OOM corrupted existing ownership");
    auto prefix_snapshot = pool_allocator.retain_prefix(*source, 8);
    require(prefix_snapshot && pool_allocator.active(*prefix_snapshot) &&
                pool_allocator.active_prefixes() == 1 &&
                pool_allocator.prefix_length(*prefix_snapshot) == 8 &&
                pool_allocator.page_ids(*prefix_snapshot) ==
                    std::vector<std::int32_t>({1}),
            "detached prefix retention failed from an unaligned source");
    auto resumed_prefix = pool_allocator.fork_prefix(*prefix_snapshot, 3);
    require(resumed_prefix && pool_allocator.sequence_length(3) == 8 &&
                pool_allocator.page_ids(*resumed_prefix) ==
                    std::vector<std::int32_t>({1}),
            "detached prefix did not restore into an active row");
    pool_allocator.release(*resumed_prefix);
    const qvac_grid::PagedPrefixAllocation stale_prefix = *prefix_snapshot;
    pool_allocator.release_prefix(*prefix_snapshot);
    require(!pool_allocator.active(stale_prefix) && pool_allocator.active_prefixes() == 0,
            "detached prefix release retained ownership");
    require_throws<std::logic_error>(
        [&]() { (void)pool_allocator.fork_prefix(stale_prefix, 3); },
        "stale detached prefix must not restore");

    pool_allocator.truncate(*source, 8);
    require(pool_allocator.sequence_length(0) == 8 && pool_allocator.available_pages() == 1,
            "page-aligned truncation did not release the tail page");

    const qvac_grid::PagedSequenceAllocation stale = *source;
    pool_allocator.release(*source);
    pool_allocator.release(*child);
    pool_allocator.release(*third);
    require(pool_allocator.available_pages() == 4 && pool_allocator.used_pages() == 0 &&
                pool_allocator.active_sequences() == 0 &&
                pool.page_table().count_nonzero().item<int>() == 0 &&
                pool.state_to_token().count_nonzero().item<int>() == 0,
            "sequence cleanup did not restore all page capacity");
    require(pool.key_cache(mha).count_nonzero().item<int>() == 0 &&
                pool.value_cache(qsa).count_nonzero().item<int>() == 0 &&
                pool.qsa_compressed_key_cache(qsa)
                        .count_nonzero()
                        .item<int>() == 0,
            "released pages retained KV data");

    auto reused = pool_allocator.allocate_sequence(0);
    require(reused && reused->generation > stale.generation,
            "reused state slots need a new generation");
    require_throws<std::logic_error>(
        [&]() { pool_allocator.release(stale); },
        "stale ownership must not release a reused sequence");
    pool_allocator.release(*reused);

    // External placement (req_to_token written by the request allocator):
    // whole pages mapped, prefix pages shared between slots, remapping,
    // page alignment, and no page returned to this pool.
    {
      const std::int64_t free_before = pool_allocator.available_pages();
      auto first = pool_allocator.allocate_external_sequence(2);
      auto second = pool_allocator.allocate_external_sequence(3);
      require(first && second && pool_allocator.external(2) && pool_allocator.external(3),
              "external sequences must be allocatable");
      std::vector<std::int32_t> placed;
      for (std::int32_t location = 24; location < 32; ++location) placed.push_back(location);
      placed.push_back(8);
      placed.push_back(9);
      pool_allocator.assign_locations(*first, 0, placed);
      const auto row = [&](std::int64_t slot, std::int64_t length) {
        return pool.state_to_token().select(0, slot).narrow(0, 0, length).to(at::kLong);
      };
      require(pool.page_table().select(0, 2).narrow(0, 0, 2).equal(
                  at::tensor({3, 1}, at::TensorOptions().dtype(at::kInt))) &&
                  row(2, 16).equal(at::cat({at::arange(24, 32), at::arange(8, 16)})) &&
                  pool_allocator.reserved_length(2) == 10 && pool_allocator.sequence_length(2) == 0,
              "assigned locations must map their pages whole");
      require(pool_allocator.reserve(*first, 10, false).has_value(),
              "reserve inside the placed positions must succeed");
      pool_allocator.commit(*first, 10);
      require_throws<std::logic_error>([&]() { (void)pool_allocator.reserve(*first, 11, false); },
                                       "reserve past the placed positions must fail");
      const std::vector<std::int32_t> prefix(placed.begin(), placed.begin() + 8);
      pool_allocator.assign_locations(*second, 0, prefix);
      require(row(3, 8).equal(at::arange(24, 32)), "two slots may map the same prefix page");
      const std::vector<std::int32_t> remap{16, 17};
      pool_allocator.assign_locations(*first, 8, remap);
      require(row(2, 16).equal(at::cat({at::arange(24, 32), at::arange(16, 24)})) &&
                  pool.page_table().select(0, 2).narrow(0, 0, 2).equal(
                      at::tensor({3, 2}, at::TensorOptions().dtype(at::kInt))),
              "reassigned positions must take the new page");
      const std::vector<std::int32_t> misaligned{17};
      require_throws<std::invalid_argument>(
          [&]() { pool_allocator.assign_locations(*first, 10, misaligned); },
          "a location off the position's page offset must be rejected");
      pool_allocator.truncate(*first, 9);
      require(pool_allocator.sequence_length(2) == 9 && pool_allocator.reserved_length(2) == 10 &&
                  row(2, 16).equal(at::cat({at::arange(24, 32), at::arange(16, 24)})),
              "truncating an external sequence keeps its placed positions");
      auto owned = pool_allocator.allocate_sequence(1);
      require_throws<std::logic_error>(
          [&]() { pool_allocator.assign_locations(*owned, 0, prefix); },
          "placement must not take over a sequence the pool allocates");
      pool_allocator.release(*owned);
      pool_allocator.release(*first);
      pool_allocator.release(*second);
      require(pool.state_to_token().select(0, 2).count_nonzero().item<int>() == 0 &&
                  pool.page_table().select(0, 3).count_nonzero().item<int>() == 0 &&
                  !pool_allocator.external(2) && pool_allocator.available_pages() == free_before,
              "releasing external sequences must drop their mapping and keep the free list");
    }

    std::cout << "component=paged_attention_kv_pool\n"
              << "external_placement=true\n"
              << "padding_page_reserved=true\n"
              << "mha_qsa_storage=true\n"
              << "page_table_metadata=true\n"
              << "dynamic_state_metadata=true\n"
              << "chunk_boundaries=true\n"
              << "copy_on_write=true\n"
              << "detached_prefix_snapshot=true\n"
              << "oom_atomic=true\n"
              << "cleanup_reuse=true\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
