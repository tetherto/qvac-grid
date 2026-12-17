// QwenQsaGraphMetadataBuilder::decode (launch_graph_metadata, MODE=0): for
// each decode row (request slot, position), the row metadata the QSA layers
// read must be the expected arithmetic over req_to_token. Rows cover a
// compression boundary inside a page, one at a page boundary, one between
// boundaries, and a graph padding row (request slot 0, position 0). Args:
// the Qwen4Exp package manifest (the layout and row kernels are compiled at
// run time).
#include "qvac_grid/mem_cache/paged_sequence_allocator.h"
#include "qvac_grid/models/qwen4_exp/qwen_package_kernels.h"
#include "qvac_grid/models/qwen4_exp/qwen_qsa_indexer.h"
#include "qvac_grid/models/qwen4_exp/qwen_qsa_attn_backend.h"
#include "qvac_grid/model_executor/multi_device_cuda_graph.h"

#include <ATen/ATen.h>
#include <torch/cuda.h>

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr std::int64_t kRatio = 4;
constexpr std::int64_t kPage = 64;  // full-KV page: 16 compressed slots x ratio

int failures = 0;

void expect(bool ok, const std::string &what) {
  if (!ok) {
    std::cerr << "FAIL: " << what << '\n';
    ++failures;
  }
}

std::vector<std::int64_t> host(const at::Tensor &tensor) {
  const at::Tensor cpu = tensor.to(at::kCPU, at::kLong).contiguous().view({-1});
  return {cpu.data_ptr<std::int64_t>(), cpu.data_ptr<std::int64_t>() + cpu.numel()};
}

}  // namespace

int main(int argc, char **argv) {
  if (argc < 2 || argc > 3) {
    std::cerr << "usage: " << argv[0] << " QWEN_PACKAGE_MANIFEST [VERIFY_WIDTH=1]\n";
    return 2;
  }
  if (!torch::cuda::is_available()) {
    std::cout << "QVAC_GRID_TEST_SKIPPED: CUDA is unavailable\n";
    return 0;
  }
  try {
    const auto width = argc == 3 ? std::stoll(argv[2]) : 1;
    if (width < 1) throw std::invalid_argument("verify width must be positive");
    const at::Device device(at::kCUDA, 0);
    (void)qvac_grid::qwen_package_kernels(device.index(), argv[1]);
    constexpr std::int64_t max_context = 1024;
    auto pool = std::make_shared<qvac_grid::PagedAttentionKvPool>(
        /*state_slots=*/4, max_context, kPage, /*page_count=*/64,
        /*head_dimension=*/256, device);
    qvac_grid::PagedSequenceAllocator pool_allocator(*pool);
    (void)pool->register_layer(qvac_grid::AttentionKvKind::Qsa);

    // Request slot -> sequence length including the token being decoded.
    const std::vector<std::pair<std::int64_t, std::int64_t>> requests{
        {1, 200}, {2, 64}, {3, 131}};
    std::vector<qvac_grid::PagedSequenceAllocation> allocations;
    for (const auto &[slot, length] : requests) {
      auto allocation = pool_allocator.allocate_sequence(slot);
      if (!allocation || !pool_allocator.reserve(*allocation, length + width - 1))
        throw std::runtime_error("KV pool could not hold the test sequences");
      allocations.push_back(*allocation);
    }

    // Rows: the three requests, then a padding row as the decode graph
    // runner stages it (position 0, request slot 0).
    std::vector<std::int64_t> slots;
    std::vector<std::int64_t> positions;
    for (const auto &[slot, length] : requests) {
      for (std::int64_t step = 0; step < width; ++step) {
        slots.push_back(slot);
        positions.push_back(length - 1 + step);
      }
    }
    slots.push_back(0);
    positions.push_back(0);
    const auto rows = static_cast<std::int64_t>(slots.size());
    const at::Tensor position_tensor =
        at::tensor(positions, at::TensorOptions().dtype(at::kLong))
            .view({1, rows})
            .repeat({3, 1})
            .to(device);
    const at::Tensor request_tensor =
        at::tensor(slots, at::TensorOptions().dtype(at::kLong)).to(device, at::kInt);

    qvac_grid::QsaAttnBackend backend;
    const std::vector<std::shared_ptr<qvac_grid::PagedAttentionKvPool>> pools{pool};
    const std::vector<int> devices{0};
    backend.bind_pools(pools, devices);
    qvac_grid::ForwardBatch batch;
    batch.forward_mode = qvac_grid::ForwardMode::DECODE;
    auto input = std::make_shared<qvac_grid::QsaMetadataInput>();
    input->positions = {position_tensor};
    input->request_indices = {request_tensor};
    batch.spec_info = input;
    backend.init_forward_metadata_out_graph(batch, true);
    backend.init_forward_metadata_in_graph(batch);
    const auto& metadata = dynamic_cast<qvac_grid::QsaIndexerMetadata&>(
        *backend.get_indexer_metadata(0, batch)).ranks.at(0);

    expect(metadata.logical_positions.scalar_type() == at::kInt,
           "upstream QSA logical positions use int32");
    expect(metadata.base_sequence_lengths.scalar_type() == at::kLong,
           "upstream QSA base sequence lengths use int64");
    const auto table = host(pool->state_to_token());
    const std::int64_t table_stride = pool->state_to_token().stride(0);
    const auto sequence_lengths = host(metadata.sequence_lengths);
    const auto row_requests = host(metadata.row_request_indices);
    const auto completed = host(metadata.completed_groups);
    const auto writes = host(metadata.compressed_write_locations);
    const auto logical = host(metadata.logical_positions);
    const auto pending_state = host(metadata.pending_state_slots);
    const auto pending_ring = host(metadata.pending_ring_locations);
    const auto raw_cache = host(metadata.raw_cache_locations);
    const auto page_table = host(metadata.compressed_page_table);
    const std::int64_t max_pages = metadata.compressed_page_table.size(1);
    const std::int64_t row_width_pages = table_stride / kPage;

    expect(!metadata.group_indices.defined() &&
               !metadata.group_locations.defined() &&
               !metadata.group_eligible.defined() &&
               !metadata.valid_tokens.defined() &&
               !metadata.cu_seqlens_q.defined() &&
               !metadata.cu_seqlens_k.defined(),
           "builder path omits fallback-only graph metadata");
    for (std::int64_t row = 0; row < rows; ++row) {
      const std::string at = " (row " + std::to_string(row) + ")";
      const std::int64_t slot = slots[row];
      const std::int64_t length = positions[row] + 1;
      const std::int64_t current = length - 1;
      expect(sequence_lengths[row] == length, "sequence length" + at);
      expect(row_requests[row] == slot, "row request slot" + at);
      expect(logical[row] == current, "logical position" + at);
      expect(completed[row] == length / kRatio, "completed groups" + at);
      // The group's compressed slot is its last raw slot / ratio, written
      // only by the step that completes the group; otherwise slot 0.
      const std::int64_t last_location = table[slot * table_stride + current];
      expect(writes[row] == (length % kRatio == 0 ? last_location / kRatio : 0),
             "compressed write location" + at);
      const std::int64_t current_raw_slot =
          slot * kRatio + current % kRatio;
      expect(pending_state[row] == current_raw_slot,
             "upstream pending state slot" + at);
      expect(raw_cache[row] == current_raw_slot,
             "raw key cache location" + at);
      for (std::int64_t member = 0; member < kRatio; ++member) {
        const std::int64_t logical_member =
            std::max<std::int64_t>(current - (kRatio - 1 - member), 0);
        const std::int64_t expected =
            slot * kRatio + logical_member % kRatio;
        expect(pending_ring[row * kRatio + member] == expected,
               "raw ring member " + std::to_string(member) + at);
      }
      for (std::int64_t page = 0; page < std::min(max_pages, row_width_pages); ++page) {
        const std::int64_t location = table[slot * table_stride + page * kPage];
        expect(page_table[row * max_pages + page] == std::max<std::int64_t>(location / kPage, 0),
               "compressed page table page " + std::to_string(page) + at);
      }
    }
    // The KV store locations are the pool's, the padding row's included.
    expect(at::equal(metadata.kv_cache_locations.cpu(),
                     pool->locations_for_positions(request_tensor,
                                                   position_tensor.select(0, 0))
                         .cpu()),
           "KV cache locations");
    // TARGET_VERIFY records metadata updates in the graph and reselects the
    // bucket on replay, even after another eager forward changes the backend.
    for (auto mode : {qvac_grid::ForwardMode::TARGET_VERIFY,
                      qvac_grid::ForwardMode::DRAFT_EXTEND_V2}) {
    qvac_grid::ForwardBatch verify;
    verify.forward_mode = mode;
    auto verify_input = std::make_shared<qvac_grid::QsaMetadataInput>();
    verify_input->graph_owned = true;
    const auto verify_width = std::max<std::int64_t>(2, width);
    std::vector<std::int64_t> verify_rows;
    for (const auto length : {200, 64})
      for (std::int64_t step = 0; step < verify_width; ++step)
        verify_rows.push_back(length - verify_width + step);
    auto verify_positions = at::tensor(verify_rows, at::kLong)
                                .view({1, 2 * verify_width}).repeat({3, 1}).to(device);
    auto verify_requests = at::tensor({1, 2}, at::kInt).to(device);
    verify_input->positions = {verify_positions};
    verify_input->request_indices = {verify_requests};
    verify.spec_info = verify_input;
    qvac_grid::MultiDeviceCudaGraph graph({device.index()});
    graph.activate_streams();
    backend.init_forward_metadata_out_graph(verify, true);
    backend.init_forward_metadata_in_graph(verify);
    std::weak_ptr<qvac_grid::QsaIndexerMetadata> warmup = verify_input->captured_metadata;
    graph.synchronize();
    backend.on_after_cuda_graph_warmup();
    expect(warmup.expired(), "verify warmup metadata released before capture");
    graph.capture([&] {
      backend.init_forward_metadata_in_graph(verify);
      return mode == qvac_grid::ForwardMode::TARGET_VERIFY
          ? verify_input->captured_metadata->ranks.front().sequence_lengths
          : verify_input->captured_metadata->row_request_indices.front();
    });
    auto captured = verify_input->captured_metadata;
    for (int iteration = 0; iteration < 2; ++iteration) {
      backend.init_forward_metadata(batch);
      graph.activate_streams();
      verify_positions.sub_(1);
      backend.init_forward_metadata_out_graph(verify);
      expect(backend.forward_metadata == captured, "verify replay restores its bucket");
      graph.replay();
      graph.synchronize();
      const auto actual = graph.output().cpu();
      qvac_grid::ForwardBatch eager;
      eager.forward_mode = mode;
      auto eager_input = std::make_shared<qvac_grid::QsaMetadataInput>();
      eager_input->positions = {verify_positions};
      eager_input->request_indices = {verify_requests};
      eager.spec_info = eager_input;
      backend.init_forward_metadata(eager);
      auto expected = std::dynamic_pointer_cast<qvac_grid::QsaIndexerMetadata>(
          backend.forward_metadata);
      expect(at::equal(actual, mode == qvac_grid::ForwardMode::TARGET_VERIFY
          ? expected->ranks.front().sequence_lengths.cpu()
          : expected->row_request_indices.front().cpu()),
             "verify graph metadata follows changed positions");
      expect(at::equal(captured->row_request_indices.front().cpu(),
                       expected->row_request_indices.front().cpu()),
             "verify request expansion matches eager");
    }
    }
    // Draft decode uses independent fallback-metadata children, reused across
    // buckets. Capture two bucket sizes, then replay the first after the second.
    auto children = qvac_grid::make_qsa_draft_decode_backends(4);
    std::vector<std::vector<qvac_grid::ForwardBatch>> draft_batches(2);
    std::vector<std::unique_ptr<qvac_grid::MultiDeviceCudaGraph>> draft_graphs;
    for (int bucket = 0; bucket < 2; ++bucket) {
      auto& batches = draft_batches[bucket];
      batches.resize(children.size());
      draft_graphs.push_back(std::make_unique<qvac_grid::MultiDeviceCudaGraph>(
          std::vector<int>{device.index()}));
      auto& draft_graph = *draft_graphs.back();
      draft_graph.activate_streams();
      for (std::size_t step = 0; step < children.size(); ++step) {
        auto input = std::make_shared<qvac_grid::QsaMetadataInput>();
        input->graph_owned = true;
        input->positions = {at::full({3, bucket + 1}, 63 + step,
                                    at::TensorOptions().device(device).dtype(at::kLong))};
        input->request_indices = {at::ones({bucket + 1},
                                    at::TensorOptions().device(device).dtype(at::kInt))};
        batches[step].forward_mode = qvac_grid::ForwardMode::DECODE;
        batches[step].spec_info = input;
        children[step]->init_forward_metadata_out_graph(batches[step], true);
        children[step]->init_forward_metadata_in_graph(batches[step]);
        draft_graph.synchronize();
        std::weak_ptr<qvac_grid::QsaIndexerMetadata> warm = input->captured_metadata;
        children[step]->on_after_cuda_graph_warmup();
        expect(warm.expired(), "draft step warmup released");
      }
      draft_graph.capture([&] {
        std::vector<at::Tensor> lengths;
        for (std::size_t step = 0; step < children.size(); ++step) {
          children[step]->init_forward_metadata_in_graph(batches[step]);
          lengths.push_back(std::dynamic_pointer_cast<qvac_grid::QsaIndexerMetadata>(
              children[step]->forward_metadata)->ranks.front().sequence_lengths);
        }
        return at::cat(lengths);
      });
    }
    for (int bucket : {1, 0, 1, 0}) {
      auto& draft_graph = *draft_graphs[bucket];
      draft_graph.activate_streams();
      std::vector<at::Tensor> expected;
      for (std::size_t step = 0; step < children.size(); ++step) {
        auto& batch = draft_batches[bucket][step];
        auto input = std::dynamic_pointer_cast<qvac_grid::QsaMetadataInput>(batch.spec_info);
        input->positions.front().add_(1);
        children[step]->init_forward_metadata_out_graph(batch);
        expect(children[step]->forward_metadata == input->captured_metadata,
               "draft replay restores the correct bucket and step");
        expected.push_back((input->positions.front().select(0, 0) + 1).to(at::kInt));
      }
      draft_graph.replay();
      draft_graph.synchronize();
      expect(at::equal(draft_graph.output().cpu(), at::cat(expected).cpu()),
             "draft steps replay changed positions after switching buckets");
    }
    for (const auto &allocation : allocations) pool_allocator.release(allocation);
  } catch (const std::exception &error) {
    std::cerr << "error: " << error.what() << '\n';
    return 1;
  }
  if (failures != 0) return 1;
  std::cout << "component=qsa_decode_graph_metadata\nstatus=pass\n";
  return 0;
}
