// DeepseekV4TokenToKvPool, the device side of the token-to-KV pool: rows
// addressed by the locations an SWATokenToKVPoolAllocator hands out (here
// through HybridPrefixCache, as the serving runtime's scheduler side does), the
// device mapping copy, SWA and compressed addressing, padding rows and stale
// handles.

#include "qvac_grid/models/deepseek_v4/deepseek_v4_model_config.h"
#include "qvac_grid/models/deepseek_v4/deepseek_v4_request_cache.h"
#include "qvac_grid/mem_cache/swa_token_to_kv_pool_allocator.h"
#include "deepseek_test_kv_allocator.h"

#include <ATen/ATen.h>

#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void require(bool condition, const char* message) {
  if (!condition) throw std::runtime_error(message);
}

template <class Function>
void require_stale(Function&& function) {
  bool rejected = false;
  try {
    function();
  } catch (const std::logic_error&) {
    rejected = true;
  }
  require(rejected, "stale DeepSeek cache handle was accepted");
}

std::vector<std::int64_t> as_vector(const at::Tensor& tensor) {
  const at::Tensor values = tensor.to(at::kLong).contiguous();
  return {values.data_ptr<std::int64_t>(),
          values.data_ptr<std::int64_t>() + values.numel()};
}

}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc != 2) {
      throw std::invalid_argument(
          "usage: qvac_grid_deepseek_v4_request_cache_smoke MODEL_DIR");
    }
    const auto config =
        qvac_grid::DeepseekV4ModelConfig::from_model_directory(argv[1]);
    qvac_grid::DeepseekV4TokenToKvPool pool(
        config, 8, 1024, 8, 0, at::Device(at::kCPU), 8);
    require(pool.layout().page_size == 256, "wrong FULL page size");
    require(pool.layout().c4_layer_count == 21, "wrong C4 layer count");
    require(pool.layout().c128_layer_count == 20, "wrong C128 layer count");
    require(pool.layout().full_layer_count == 2, "wrong FULL layer count");
    require(pool.layout().kv_bytes_per_token == 584,
            "wrong packed bytes per token");
    require(pool.page_count() == 8 && pool.swa_page_count() == 8,
            "small pools keep one SWA page per full page");

    // Without an allocator a real row has no locations to reserve.
    auto lone = pool.allocate_request();
    require(lone && !pool.reserve(*lone, 1).has_value(),
            "a row without locations reserved positions");
    pool.release(*lone);

    // A row the scheduler side leased (TpModelWorker begin_external_sequence):
    // claimed by its slot with its matched prefix already written.
    auto claimed = pool.claim_request(2, 0);
    require(claimed && claimed->request.slot == 2 && !pool.claim_request(2, 0) &&
                pool.sequence_length(*claimed) == 0,
            "claim_request did not claim the named row");
    pool.release(*claimed);

    qvac_grid::test::DeepseekTestKvAllocator allocator(pool);
    auto source_value = pool.allocate_request();
    require(source_value.has_value(), "source allocation failed");
    const auto source = *source_value;
    auto locations = pool.reserve(source, 300);
    require(locations && locations->size() == 300, "reserve failed");
    require(pool.reserved_length(source) == 300 && pool.sequence_length(source) == 0,
            "reserve committed tokens");
    pool.commit(source, 300);
    require(pool.sequence_length(source) == 300, "commit did not record the length");
    const std::vector<std::int32_t> pages = pool.page_ids(source);
    require(pages.size() == 2 && (*locations)[0] == pages[0] * 256 &&
                (*locations)[256] == pages[1] * 256,
            "page ids disagree with the row's locations");
    const std::vector<std::int64_t> row = as_vector(
        pool.request_pool().req_to_token().select(0, source.request.slot).narrow(0, 0, 300));
    for (std::size_t index = 0; index < row.size(); ++index)
      require(row[index] == (*locations)[index], "req_to_token differs from the locations");

    // The device mapping is the allocator's.
    const auto positions = at::arange(300, at::TensorOptions().dtype(at::kLong));
    const std::vector<std::int64_t> swa = as_vector(pool.swa_locations(source, positions));
    const std::vector<std::int64_t> mapping = as_vector(pool.full_to_swa_index_mapping());
    for (std::int64_t position = 0; position < 300; ++position) {
      const auto full = static_cast<std::size_t>((*locations)[static_cast<std::size_t>(position)]);
      require(swa[static_cast<std::size_t>(position)] == mapping[full] && mapping[full] > 0,
              "SWA location is not the mapped peer");
      require(pool.swa_location(source, position) == mapping[full],
              "host SWA location disagrees with the device mapping");
    }
    require(mapping.back() == -1, "mapping lost its trailing -1");

    // Compressed locations: full location / ratio at a ratio boundary.
    const std::vector<std::int64_t> c4 =
        as_vector(pool.compressed_locations(source, positions, 4));
    for (std::int64_t position = 0; position < 300; ++position) {
      const std::int64_t expected =
          (position + 1) % 4 == 0 ? (*locations)[static_cast<std::size_t>(position)] / 4 : 0;
      require(c4[static_cast<std::size_t>(position)] == expected &&
                  pool.compressed_location(source, position, 4) == expected,
              "wrong C4 location");
    }
    const std::vector<std::int64_t> table = as_vector(pool.compressed_page_table(source));
    require(table.size() == 2 && table[0] == pages[0] && table[1] == pages[1],
            "wrong compressed page table");

    // Rejected speculative positions keep their locations.
    pool.truncate(source, 280);
    require(pool.sequence_length(source) == 280 && pool.reserved_length(source) == 300,
            "truncate dropped locations");
    pool.discard_speculative_suffix(source, 280, 300);

    // A padding row maps every position to the sink.
    auto padding = pool.allocate_padding_request();
    require(padding.has_value(), "padding row allocation failed");
    auto sink = pool.reserve(*padding, 64);
    require(sink && sink->size() == 64, "padding reserve failed");
    for (const std::int32_t location : *sink)
      require(location == 0, "padding row is not mapped to the sink");
    require(!pool.active({qvac_grid::RequestSlotAllocation{0, 1}}),
            "a fabricated sink generation was accepted");
    // C128 state uses the same reserved row zero, never a live request ring.
    for (std::size_t layer = 0; layer < pool.layout().target_layers.size(); ++layer) {
      if (pool.layout().target_layers[layer].compression_ratio != 128) continue;
      auto live_state = pool.attention_state(layer, source);
      live_state.fill_(7);
      auto sink_state = pool.attention_state(layer, *padding);
      sink_state.zero_();
      require(live_state.eq(7).all().item<bool>(), "sink overwrote live C128 state");
      break;
    }
    pool.release(*padding);

    // Rows run out; release gives the row back.
    auto second = pool.allocate_request();
    auto third = pool.allocate_request();
    std::vector<qvac_grid::DeepseekV4RequestAllocation> occupied;
    for (int index = 0; index < 5; ++index) {
      auto request = pool.allocate_request();
      require(request.has_value(), "cannot fill live request capacity");
      occupied.push_back(*request);
    }
    require(second && third && !pool.allocate_request().has_value(),
            "request rows are not bounded");
    // Full live capacity must still admit any number of graph padding rows.
    const auto live_rows = pool.request_pool().req_to_token().clone();
    for (int repeat = 0; repeat < 3; ++repeat) {
      std::vector<qvac_grid::DeepseekV4RequestAllocation> dummies;
      for (int extra = 0; extra < 3; ++extra) {
        auto dummy = pool.allocate_padding_request();
        require(dummy && dummy->request.slot == 0, "padding consumed a live slot");
        require(pool.reserve(*dummy, 256).has_value(), "full-capacity padding failed");
        require(pool.swa_location(*dummy, 0) == 0, "padding SWA is not zero");
        dummies.push_back(*dummy);
      }
      require(pool.request_pool().available_size() == 0,
              "padding changed live request capacity");
      for (const auto& dummy : dummies) pool.release(dummy);
      require(at::equal(live_rows, pool.request_pool().req_to_token()),
              "padding changed request locations");
      require(pool.active(source) && pool.active(*second) && pool.active(*third),
              "padding cleanup released a live lease");
    }
    for (const auto& request : occupied) allocator.release(request);
    allocator.release(*second);
    allocator.release(*third);
    allocator.release(source);
    require_stale([&] { (void)pool.sequence_length(source); });
    require_stale([&] { (void)pool.swa_locations(source, positions); });
    std::cout << "component=deepseek_v4_request_cache\nstatus=pass\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "deepseek_v4_request_cache_smoke: FAIL: " << error.what() << '\n';
    return 1;
  }
}
