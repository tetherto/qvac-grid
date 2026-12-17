// Production pool views -> host assembler -> controller -> pool consumers.
#include "qvac_grid/mem_cache/paged_attention_kv_pool.h"
#include "qvac_grid/mem_cache/mamba_state_pool.h"
#include "qvac_grid/mem_cache/dsa_kv_pool.h"
#include "qvac_grid/mem_cache/hybrid_pool_stack.h"
#include "qvac_grid/mem_cache/host_allocator.h"
#include <ATen/Parallel.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime_api.h>
#include <dlfcn.h>
#include <filesystem>
#include <iostream>

using namespace qvac_grid;
namespace {
using I = std::int64_t;
void check(bool condition, const char* message) {
  if (!condition) throw std::runtime_error(message);
}
template<class F> void rejects(F&& f) {
  bool rejected = false;
  try { f(); } catch (const std::logic_error&) { rejected = true; }
  check(rejected, "incomplete persistent pool descriptor accepted");
}
HostIndices ids(std::initializer_list<I> values) {
  return std::make_shared<const std::vector<I>>(values);
}
at::Tensor indices(const HostIndices& values, at::Device device) {
  return at::tensor(*values, at::TensorOptions().dtype(at::kLong)).to(device);
}
struct UnexpectedWait : CacheEvent {
  void record() override {}
  void wait() override { throw std::runtime_error("descriptor waited on its own load"); }
  bool query() override { return true; }
  void synchronize() override {}
};
void cpu() {
  LayerDoneCounter counter(4, [] { return std::make_shared<UnexpectedWait>(); });
  counter.set_consumer(0);
  MHATransferBufferInfo retained_kv;
  MambaStateBufferInfo retained_state;
  {
    PagedAttentionKvPool kv(3, 16, 2, 4, 8, at::kCPU, at::kFloat, true);
    rejects([&] { (void)kv.get_device_buffer_info(); });
    kv.register_mha_layer(2); kv.register_mha_layer(2);
    rejects([&] { (void)kv.get_device_buffer_info(); });
    kv.allocate_storage();
    kv.register_layer_transfer_counter(&counter, {0, 2});
    retained_kv = kv.get_device_buffer_info();
    check(retained_kv.target_layer_num == 2 &&
          retained_kv.k_buffers[1].data_ptr() == kv.raw_key_cache(1).data_ptr(),
          "KV descriptor copied storage or lost layer order");
    retained_kv.v_buffers[0].fill_(7);
    check(kv.raw_value_cache(0).sum().item<float>() == 7 * kv.raw_value_cache(0).numel(),
          "KV descriptor mutation is not visible to pool");
    MambaStatePool state(4, at::kCPU);
    state.reserve_gdn_layers(2, 4, 3, 1, 2, 3, at::kFloat, at::kFloat);
    state.register_gdn_layer(4, 3, 1, 2, 3, at::kFloat, at::kFloat);
    rejects([&] { (void)state.get_device_buffer_info(); });
    state.register_gdn_layer(4, 3, 1, 2, 3, at::kFloat, at::kFloat);
    state.reserve_speculative(2, 3);
    state.register_layer_transfer_counter(&counter, {1, 3});
    retained_state = state.get_device_buffer_info();
    retained_state.validate();
    check(retained_state.temporal.data_ptr() == state.packed_gdn_temporal().data_ptr() &&
          retained_state.conv.at(0).data_ptr() == state.packed_gdn_convolution().data_ptr() &&
          retained_state.extra_checkpoint_buffers.empty() && retained_state.temporal.size(1) == 5,
          "state descriptor lost padding, aliases or included speculative scratch");
    retained_state.temporal.fill_(13);
    check(state.packed_gdn_intermediate_temporal().count_nonzero().item<I>() == 0,
          "descriptor overwrote speculative workspace");
  }
  check(retained_kv.v_buffers[0].flatten()[0].item<float>() == 7 &&
        retained_state.temporal.flatten()[0].item<float>() == 13,
        "descriptor did not retain storage after pool destruction");
  PagedAttentionKvPool single(2, 16, 4, 4, 8, at::kCPU);
  single.register_layer(AttentionKvKind::Mha);
  const auto single_info = single.get_device_buffer_info();
  check(single_info.k_buffers[0].size(1) == 1 &&
        single_info.k_buffers[0].data_ptr() == single.raw_key_cache(0).data_ptr(),
        "single-head view changed physical storage");
  check(single.get_device_pool_infos().empty(), "MHA-only pool declared a sidecar");
  single.register_layer(AttentionKvKind::Qsa);
  // A pool mixing MHA and QSA layers has no complete indexer description.
  rejects([&] { (void)single.get_device_pool_infos(); });
  // A QSA pool: K/V on the full KV view plus a KEY_ROWS indexer
  // that takes FULL indices and aliases every layer's compressed keys.
  PagedAttentionKvPool qsa(2, 16, 4, 4, 8, at::kCPU);
  qsa.register_layer(AttentionKvKind::Qsa);
  qsa.register_layer(AttentionKvKind::Qsa);
  const auto qsa_kv = qsa.get_device_buffer_info();
  const auto qsa_infos = qsa.get_device_pool_infos();
  check(qsa_kv.target_layer_num == 2 && qsa_kv.k_buffers[1].dim() == 3 &&
        qsa_kv.k_buffers[1].data_ptr() == qsa.raw_key_cache(1).data_ptr(),
        "QSA K/V descriptor lost layers or copied storage");
  check(qsa_infos.size() == 1 && qsa_infos[0].pool_name == "indexer" &&
        qsa_infos[0].indices_from_pool == "kv" && qsa_infos[0].layer_ids == std::vector<I>({0, 1}),
        "QSA indexer descriptor lost its anchor or layers");
  const auto& rows = std::get<IndexKeyBufferInfo>(qsa_infos[0].buffer_info);
  const auto row_bytes = qsa.qsa_compressed_key_cache(1)[0].nbytes();
  check(rows.key_layout == IndexKeyLayout::KEY_ROWS && rows.page_size == 4 &&
        rows.compress_ratio == 4 && !rows.kernel_page_size &&
        rows.page_bytes() == static_cast<I>(row_bytes) &&
        rows.page_views()[1].data_ptr() == qsa.qsa_compressed_key_cache(1).data_ptr() &&
        rows.page_views()[1].size(0) == qsa.qsa_compressed_key_cache(1).size(0),
        "QSA indexer pages do not alias whole compressed-key pages");
  MambaStatePool unpacked(4, at::kCPU);
  unpacked.register_gdn_layer(4, 3, 1, 2, 3);
  const auto unpacked_info = unpacked.get_device_buffer_info();
  check(unpacked_info.temporal.data_ptr() == unpacked.gdn_temporal_state(0).data_ptr(),
        "single state layer was copied");
  unpacked.register_gdn_layer(4, 3, 1, 2, 3);
  rejects([&] { (void)unpacked.get_device_buffer_info(); });
  MambaStatePool sibling(4, at::kCPU);
  sibling.register_gdn_layer(4, 3, 1, 2, 3);
  sibling.reserve_ple_layers(1, 4, 3);
  rejects([&] { (void)sibling.get_device_buffer_info(); });
  // Recurrent-state slot siblings: per-layer short convolution, then the
  // n-gram context. The n-gram context is host-resident, aliased in place.
  sibling.register_ple_layer(4, 3, 7);
  const auto sibling_info = sibling.get_device_buffer_info();
  sibling_info.validate();
  const auto& extra = sibling_info.extra_checkpoint_buffers;
  check(extra.size() == 2 && extra[0].data_ptr() == sibling.ple_convolution_state(0).data_ptr() &&
        extra[1].is_cpu() && extra[1].scalar_type() == at::kLong &&
        extra[1].sizes() == at::IntArrayRef({5, 2}) && extra[1].eq(7).all().item<bool>(),
        "PLE siblings are missing, copied or out of T order");
  sibling.ple_histories(0)[2] = {11, 12};
  sibling.copy_slot(2, 3);
  check(extra[1][3][0].item<I>() == 11 && extra[1][3][1].item<I>() == 12,
        "n-gram descriptor does not alias slot history");
  sibling.clear_slot(3);
  check(extra[1][3].eq(7).all().item<bool>(), "cleared n-gram slot did not reset to EOS");
  // MLA and index descriptions retain independent physical layer axes. A
  // transfer producer must never consume the layer event it is producing.
  std::vector<DevicePoolInfo> retained_dsa;
  for (bool compressed : {false, true}) for (bool skip_all : {false, true}) {
    DsaKvPoolDescriptor d;
    d.index_kpool = compressed ? 4 : 1;
    d.index_kpool_compress = compressed;
    d.page_size = 64 * d.index_kpool;
    d.size = 2 * d.page_size;
    d.kv_lora_rank = 32; d.index_head_dim = 128;
    d.max_running_requests = 3; d.tail_extra_slots = 2;
    d.layer_ids = {1, 3}; d.skip_topk_layers = {true, skip_all};
    DSATokenToKVPool pool(d, at::kCPU);
    pool.register_layer_transfer_counter(&counter, {1, 3});
    retained_dsa = pool.get_device_pool_infos();
    check(retained_dsa.size() == (skip_all ? 1 : 2), "DSA emitted skipped index payloads");
    const auto& full = std::get<MLABufferInfo>(retained_dsa[0].buffer_info);
    check(retained_dsa[0].layer_ids == d.layer_ids &&
          full.layer_indices == std::vector<I>({0, 1}) && !full.data_ptrs.defined() &&
          !full.packed_fp8 && !full.scales,
          "MLA descriptor lost physical slots or fabricated a pointer table");
    const auto& rows = std::get<std::vector<at::Tensor>>(full.buffers);
    check(rows[1].data_ptr() == pool.raw_key_buffer(3).data_ptr(), "MLA descriptor copied device storage");
    rows[1].fill_(9);
    if (!skip_all) {
      const auto& index = std::get<IndexKeyBufferInfo>(retained_dsa[1].buffer_info);
      check(retained_dsa[1].pool_name == "indexer" && retained_dsa[1].indices_from_pool == "kv" &&
            retained_dsa[1].layer_ids == std::vector<I>({3}) && index.page_size == d.page_size &&
            index.compress_ratio == d.index_kpool && index.kernel_page_size == 64 &&
            index.buffers[0].data_ptr() == pool.raw_index_k_with_scale_buffer(3).data_ptr(),
            "Index descriptor lost anchor, compression geometry or skipped-layer routing");
      index.page_views()[0].fill_(23);
      check(pool.raw_index_k_with_scale_buffer(3)[0][0].item<int>() == 23,
            "Index page view copied storage");
    }
    if (compressed)
      check(pool.compress_tail_k(3).count_nonzero().item<I>() == 0 &&
            pool.compress_tail_score(3).count_nonzero().item<I>() == 0,
            "Page descriptors changed request-local compression tails");
  }
  check(std::get<std::vector<at::Tensor>>(
            std::get<MLABufferInfo>(retained_dsa[0].buffer_info).buffers)[1][0][0][0].item<float>() == 9,
        "MLA descriptor did not retain storage after pool destruction");
  std::cout << "production descriptor aliases, lifetime, no-wait and incomplete-state checks pass\n";
}

void gpu() {
  c10::cuda::CUDAGuard guard(0);
  const at::Device device(at::kCUDA, 0);
  for (bool kda : {false, true}) for (I page : {1, 2})
      for (const std::string layout : {"page_first_direct"}) {
    PagedAttentionKvPool kv(3, 16, page, 8 / page, 8, device, at::kFloat);
    kv.register_mha_layer(2); kv.register_mha_layer(2);
    MambaStatePool state(8, device);
    if (kda) {
      const KDAStateDescriptor d{4, 3, 1, 2, 3, at::kFloat, at::kFloat};
      state.reserve_kda_layers(2, d);
      state.register_kda_layer(d); state.register_kda_layer(d);
    } else {
      state.reserve_gdn_layers(2, 4, 3, 1, 2, 3, at::kFloat, at::kFloat);
      for (int i = 0; i < 2; ++i) state.register_gdn_layer(4, 3, 1, 2, 3, at::kFloat, at::kFloat);
    }
    state.reserve_speculative(2, 3);
    MHAHostStackPool full;
    full.buffers = kv.get_device_buffer_info();
    full.device_capacity = kv.physical_token_capacity();
    full.layer_mapping = {{0, 0}, {2, 1}};
    full.make_transfer = make_mha_direct_l2_binding;
    MambaHostStackPool recurrent;
    recurrent.buffers = state.get_device_buffer_info();
    recurrent.device_capacity = state.capacity();
    recurrent.layer_ids = {1, 3};
    recurrent.make_transfer = make_mamba_direct_l2_binding;
    HostMemoryBudgetScope budget(1LL << 30);
    HostStackParams params;
    params.page_size = page; params.layout = layout; params.io_backend = "direct";
    params.construction.sizing.host_to_device_ratio = 2;
    params.construction.allocate = make_mmap_host_allocator();
    auto stack = build_hybrid_mamba_stack(params, full, recurrent);
    auto& controller = *stack.cache_controller;
    kv.register_layer_transfer_counter(&controller.layer_done_counter(), {0, 2});
    state.register_layer_transfer_counter(&controller.layer_done_counter(), {1, 3});
    struct Payload { at::Tensor data; int axis; bool state; };
    std::vector<Payload> payloads;
    for (const auto& t : full.buffers.k_buffers) payloads.push_back({t, 0, false});
    for (const auto& t : full.buffers.v_buffers) payloads.push_back({t, 0, false});
    payloads.push_back({recurrent.buffers.temporal, 1, true});
    for (const auto& t : recurrent.buffers.conv) payloads.push_back({t, 1, true});
    const auto source = ids({2, 3, 4, 5}), destination = ids({4, 5, 6, 7});
    const auto state_source = ids({1, 2}), state_destination = ids({3, 4});
    for (int cycle = 0; cycle < 24; ++cycle) {
      std::vector<at::Tensor> saved;
      for (auto& p : payloads) {
        p.data.copy_((at::arange(p.data.numel(), p.data.options()) + cycle * 1000).reshape(p.data.sizes()));
        saved.push_back(p.data.index_select(p.axis, indices(p.state ? state_source : source, device)).cpu());
      }
      std::vector<PoolTransfer> writes{{"mamba", {}, state_source, {}}};
      const auto host = controller.write(source, {}, cycle, writes, false);
      check(bool(host) && bool(writes[0].host_indices), "production backup allocation failed");
      controller.start_writing();
      controller.ack_write_queue().front().finish_event->synchronize();
      controller.ack_write_queue().pop_front();
      for (auto& p : payloads) p.data.fill_(-1);
      std::vector<PoolTransfer> loads{{"mamba", writes[0].host_indices, state_destination, {}}};
      check(bool(controller.load(host, {}, cycle, loads, destination)), "production restore failed");
      controller.layer_done_counter().set_consumer(controller.start_loading());
      // Read through the production accessor boundary, which consumes mapped
      // per-layer readiness. The final state layer is the last transfer layer.
      (void)kv.key_cache(0); (void)state.gdn_convolution_state(0);
      (void)kv.value_cache(1); (void)state.gdn_temporal_state(1);
      c10::cuda::getCurrentCUDAStream().synchronize();
      controller.ack_load_queue().front().finish_event->synchronize();
      controller.ack_load_queue().pop_front();
      for (std::size_t i = 0; i < payloads.size(); ++i) {
        const auto& p = payloads[i];
        auto expected = at::full(p.data.sizes(), -1, p.data.options().device(at::kCPU));
        expected.index_copy_(p.axis, indices(p.state ? state_destination : destination, at::kCPU), saved[i]);
        check(at::equal(p.data.cpu(), expected), "production pool spill/reload corrupted payload or unselected rows");
      }
      check(state.packed_gdn_intermediate_temporal().count_nonzero().item<I>() == 0,
            "spill/reload changed speculative workspace");
      stack.host_pool_group->free(host, "kv");
      stack.host_pool_group->free(writes[0].host_indices, "mamba");
    }
    kv.register_layer_transfer_counter(nullptr, {});
    state.register_layer_transfer_counter(nullptr, {});
  }
  std::cout << "96 production MHA/GDN/KDA spill/reload cycles pass\n";
}
}  // namespace
int main(int argc, char**) {
  try {
    at::set_num_threads(1);
    if (argc == 1) { cpu(); return 0; }
    const char* library = std::getenv("QVAC_GRID_TEST_HICACHE_C10_LIBRARY");
    int count = 0;
    if (!library || !std::filesystem::is_regular_file(library) ||
        cudaGetDeviceCount(&count) != cudaSuccess || count == 0) {
      std::cout << "QVAC_GRID_TEST_SKIPPED: CUDA and pinned HiCache C10 library required\n";
      return 77;
    }
    if (!dlopen(library, RTLD_NOW | RTLD_GLOBAL)) throw std::runtime_error(dlerror());
    gpu();
  } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
