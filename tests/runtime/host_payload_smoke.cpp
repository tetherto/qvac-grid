#include "qvac_grid/mem_cache/host_pool_payload.h"
#include "qvac_grid/mem_cache/host_pool_group.h"
#include <iostream>

using namespace qvac_grid;
using I = std::int64_t;
void check(bool ok) { if (!ok) throw std::runtime_error("host payload check failed"); }
template<class F> void rejects(F f) {
  bool rejected = false;
  try { f(); } catch (const std::exception&) { rejected = true; }
  check(rejected);
}
int main() {
  try {
    std::int64_t live = 0;
    HostTensorAllocator allocator = [&](at::IntArrayRef dims, at::ScalarType dtype, std::optional<I>) {
      I count = 1;
      for (auto d : dims) count *= d;
      auto* raw = new std::byte[count * c10::elementSize(dtype)];
      ++live;
      return at::from_blob(raw, dims, [&](void* p) {
        delete[] static_cast<std::byte*>(p); --live;
      }, at::TensorOptions().dtype(dtype));
    };
    at::Tensor retained;
    {
      auto full = std::make_shared<MHATokenToKVPoolHost>(8, 2,
          MHAHostGeometry{3, 2, 8, at::kBFloat16}, "page_first_direct", allocator);
      MambaStateBufferInfo info{at::zeros({2, 5, 0}), {at::zeros({2, 5, 3}, at::kByte)},
          {at::zeros({5, 1}, at::kByte), at::zeros({5, 2}, at::kLong)}};
      auto recurrent = std::make_shared<MambaPoolHost>(4, info, "page_first", allocator);
      HostPoolGroup group({{"full", full, true, {}}, {"mamba", recurrent, false, {}}});
      check(live == 4);  // empty temporal skips registration
      check(recurrent->get_size_per_token() == 23);
      auto slot = group.alloc(1, "mamba");
      auto page = at::arange(23, at::kByte);
      recurrent->set_from_flat_data_page(slot->at(0), page);
      check(at::equal(recurrent->get_data_page(slot->at(0)), page));
      auto before = recurrent->get_data_page(slot->at(0));
      rejects([&] { recurrent->set_from_flat_data_page(slot->at(0), page.slice(0, 0, 22)); });
      check(at::equal(recurrent->get_data_page(slot->at(0)), before));
      rejects([&] { recurrent->get_page_buffer_meta(*slot); });
      check(!recurrent->is_stride_page_aligned(1));
      group.free(slot, "mamba");
      auto next = group.alloc(3, "mamba");
      auto reused = group.alloc(1, "mamba");
      check(*slot == *reused); // FIFO + side state overwrite at reused checkpoint
      page.fill_(91);
      recurrent->set_from_flat_data_page(reused->at(0), page);
      check(at::equal(recurrent->get_data_page(reused->at(0)), page));
      group.free(next, "mamba"); group.free(reused, "mamba");
      retained = full->get_data_page(0, false);
      rejects([&] { full->get_data_page(-1); });
      rejects([&] { full->get_data_page(8); });
      rejects([&] { full->is_stride_page_aligned(0); });
      auto bad = info; bad.extra_checkpoint_buffers = {at::zeros({4, 1})};
      rejects([&] { bad.validate(); });
      bad = info; bad.conv.push_back(at::zeros({2, 5, 3}, at::kFloat));
      rejects([&] { bad.validate(); });
      auto draft = info; draft.temporal = at::zeros({1, 5, 0});
      draft.conv = {at::zeros({1, 5, 3}, at::kByte)};
      MambaPoolHost packed(2, info, "page_first_direct", allocator, {draft});
      check(packed.get_size_per_token() == 43); // three layers plus two side sets
      rejects([&] { MambaPoolHost bad_pool(2, info, "layer_first", allocator); });
      auto count = live;
      HostTensorAllocator broken = [](at::IntArrayRef, at::ScalarType, std::optional<I>) { return at::Tensor(); };
      rejects([&] { MambaPoolHost p(2, info, "page_first", broken); });
      check(live == count);
    }
    check(live == 1); retained.reset(); check(live == 0);
    for (const auto& layout : {"layer_first", "page_first", "page_first_direct", "page_unified"}) {
      {
        MLATokenToKVPoolHost pool(8, 2, {2, 16, at::kByte}, layout, allocator, 2);
        auto data = at::arange(64, at::kByte);
        pool.set_from_flat_data_page(4, data);
        check(at::equal(pool.get_data_page(4), data));
        check(pool.get_mapping_lengths() == std::vector<I>{256});
        rejects([&] { pool.get_data_page(1); });
        rejects([&] { pool.get_data_page(16); });
        retained = pool.get_data_page(4, false);
      }
      check(live == 1); retained.reset(); check(live == 0);
    }
    for (const auto& layout : {"layer_first", "page_first", "page_first_direct"}) {
      {
        PagedHostPool pool(3, 4, {2, 17}, layout, allocator);
        auto page = at::arange(34, at::kByte);
        auto indices = pool.alloc(4);
        pool.set_from_flat_data_page(indices->front(), page);
        check(at::equal(pool.get_data_page(indices->front()), page));
        auto meta = pool.get_page_buffer_meta(*indices);
        check(meta.lengths == (pool.layout() == "layer_first" ? std::vector<I>{17, 17} : std::vector<I>{34}));
        auto mappings = pool.get_mapping_lengths();
        check(mappings == (pool.layout() == "layer_first" ? std::vector<I>{51, 51} : std::vector<I>{102}));
        pool.free(indices);
        auto rest = pool.alloc(8);
        auto reused = pool.alloc(4);
        check(*indices == *reused);
        pool.set_from_flat_data_page(reused->front(), page + 1);
        check(at::equal(pool.get_data_page(reused->front()), page + 1));
        rejects([&] { pool.set_from_flat_data_page(0, page.slice(0, 0, 33)); });
        check(at::equal(pool.get_data_page(0), page + 1));
        retained = pool.get_hybrid_pool_buffer().front();
      }
      check(live == 1); retained.reset(); check(live == 0);
    }
    rejects([&] { PagedHostPool pool(3, 4, {2, 17}, "page_unified", allocator); });
    check(live == 0);
    for (const auto& layout : {"layer_first", "page_first", "page_first_direct"}) {
      {
        std::vector<StateBufferInfo> states{{at::zeros({3, 32}, at::kByte), 2, at::kFloat},
                                            {at::zeros({5, 32}, at::kByte), 2, at::kHalf}};
        auto source = states.front().pages.data_ptr();
        StateHostPool pool(3, 4, std::move(states), layout, allocator);
        check(pool.state_infos().front().pages.data_ptr() == source && pool.ring_size() == 2);
        auto page = at::arange(64, at::kByte);
        pool.set_from_flat_data_page(4, page);
        HostKVCache& base = pool;
        rejects([&] { base.available_size(); });
        rejects([&] { base.alloc(0); });
        rejects([&] { base.alloc(4); });
        rejects([&] { base.free(std::make_shared<const std::vector<I>>()); });
        base.clear();
        check(at::equal(pool.get_data_page(4), page));
        auto mappings = pool.get_mapping_lengths();
        check(mappings == (pool.layout() == "layer_first" ? std::vector<I>{96, 96} : std::vector<I>{192}));
        retained = pool.get_hybrid_pool_buffer().front();
      }
      check(live == 1); retained.reset(); check(live == 0);
      // Incompatible descriptors reject before any registration is attempted.
      int calls = 0;
      HostTensorAllocator counted = [&](at::IntArrayRef dims, at::ScalarType dtype, std::optional<I> gran) {
        ++calls;
        return allocator(dims, dtype, gran);
      };
      for (const auto& bad : std::vector<StateBufferInfo>{{at::zeros({3, 64}, at::kByte), 2, at::kFloat},
                                                          {at::zeros({3, 32}, at::kByte), 4, at::kFloat}})
        rejects([&] {
          StateHostPool pool(3, 4, {{at::zeros({3, 32}, at::kByte), 2, at::kFloat}, bad}, layout, counted);
        });
      check(calls == 0 && live == 0);
    }
    int state_allocations = 0;
    rejects([&] {
      StateHostPool pool(3, 4, {{at::zeros({3, 32}, at::kByte), 2, at::kFloat},
                               {at::zeros({3, 32}, at::kByte), 2, at::kFloat}}, "layer_first",
          [&](at::IntArrayRef dims, at::ScalarType dtype, std::optional<I> gran) {
            if (++state_allocations == 2) throw std::bad_alloc();
            return allocator(dims, dtype, gran);
          });
    });
    check(state_allocations == 2 && live == 0);
    int allocations = 0;
    rejects([&] {
      PagedHostPool pool(3, 4, {3, 17}, "layer_first",
          [&](at::IntArrayRef dims, at::ScalarType dtype, std::optional<I> gran) {
            if (++allocations == 2) throw std::bad_alloc();
            return allocator(dims, dtype, gran);
          });
    });
    check(live == 0);
    IndexKeyBufferInfo index;
    index.page_size = 8; index.compress_ratio = 2; index.kernel_page_size = 2;
    index.buffers = {at::empty({3, 528}, at::kByte), at::empty({3, 528}, at::kByte)};
    for (const auto& layout : {"layer_first", "page_first", "page_first_direct"}) {
      for (I page : {1, 4}) {
        {
          auto geometry = index_host_geometry(index, page);
          check(geometry.page_stride_bytes == 33 * page);
          DSAIndexerPoolHost pool(3 * page, page, geometry, layout, allocator, 2);
          check(pool.available_size() == 6 * page);
          auto mapping = (page == 1 ? 5 : 4) * 2 * 33 * page;
          check(pool.get_mapping_lengths() == std::vector<I>{mapping});
          auto data = at::arange(2 * 33 * page, at::kLong).to(at::kByte);
          pool.set_from_flat_data_page(2 * page, data);
          check(at::equal(pool.get_data_page(2 * page), data));
          auto all = pool.alloc(6 * page);
          check(all && !pool.alloc(2 * page)); // Padding is not allocatable.
          pool.free(all);
          rejects([&] { pool.get_data_page(1); });
          rejects([&] { pool.get_data_page(6 * page); });
          retained = pool.get_data_page(2 * page, false);
        }
        check(live == 1); retained.reset(); check(live == 0);
      }
    }
    auto count = live;
    rejects([&] { DSAIndexerPoolHost p(8, 4, {2, 33}, "page_first", allocator); });
    rejects([&] { DSAIndexerPoolHost p(8, 4, {2, 132}, "page_unified", allocator); });
    rejects([&] { MLATokenToKVPoolHost p(8, 4, {2, 3, at::kByte}, "page_unified", allocator); });
    check(live == count);
    // Failure on a later mapping must release earlier allocations.
    int calls = 0;
    HostTensorAllocator fail = [&](at::IntArrayRef dims, at::ScalarType dtype, std::optional<I> gran) {
      if (++calls == 2) throw std::runtime_error("registration failed");
      return allocator(dims, dtype, gran);
    };
    rejects([&] { MambaPoolHost p(2, {at::zeros({1, 3, 2}), {at::zeros({1, 3, 2})}, {}}, "page_first", fail); });
    check(live == 0);
    std::cout << "host payload smoke passed\n";
  } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
