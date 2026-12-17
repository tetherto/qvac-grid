#include <torch/torch.h>

#include <array>
#include <iostream>
#include <stdexcept>

#include "qvac_grid/mem_cache/mamba_state_pool.h"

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
        []() { qvac_grid::MambaStatePool invalid(0, at::Device(at::kCPU)); },
        "zero-capacity pools must be rejected");

    qvac_grid::MambaStatePool pool(3, at::Device(at::kCPU));
    const std::size_t gdn =
        pool.register_gdn_layer(2, 2, 1, 2, 2, at::kFloat, at::kFloat);
    const std::size_t ple =
        pool.register_ple_layer(3, 2, 9, at::kFloat);
    require(pool.capacity() == 3 && pool.slot_count() == 4 &&
                pool.available() == 3 && pool.used() == 0,
            "initial slot accounting is wrong");
    require(pool.gdn_layer_count() == 1 && pool.ple_layer_count() == 1,
            "state layers were not registered");
    require(pool.gdn_convolution_state(gdn).sizes() ==
                    at::IntArrayRef({4, 2, 2}) &&
                pool.gdn_temporal_state(gdn).sizes() ==
                    at::IntArrayRef({4, 1, 2, 2}) &&
                pool.ple_convolution_state(ple).sizes() ==
                    at::IntArrayRef({4, 3, 2}),
            "registered state shapes are wrong");
    require(pool.gdn_temporal_state(gdn).select(0, 0).count_nonzero().item<int>() ==
                    0 &&
                pool.ple_histories(ple)[static_cast<std::size_t>(0)] ==
                    std::array<std::int64_t, 2>{9, 9},
            "padding slot zero must be inert");
    qvac_grid::MambaStatePool speculative_pool(3, at::Device(at::kCPU));
    speculative_pool.reserve_gdn_layers(1, 2, 2, 1, 2, 2,
                                        at::kFloat, at::kFloat);
    const std::size_t speculative_gdn =
        speculative_pool.register_gdn_layer(2, 2, 1, 2, 2,
                                            at::kFloat, at::kFloat);
    speculative_pool.reserve_speculative(2, 3, 2);
    require(speculative_pool.gdn_intermediate_temporal(speculative_gdn).sizes() ==
                    at::IntArrayRef({2, 3, 1, 2, 2}) &&
                speculative_pool.gdn_intermediate_convolution_windows(speculative_gdn).sizes() ==
                    at::IntArrayRef({2, 3, 2, 2}),
            "tree speculative state does not use dense per-node windows");
    speculative_pool.reserve_speculative(2, 3, 2);
    require_throws<std::logic_error>(
        [&]() { speculative_pool.reserve_speculative(2, 3, 1); },
        "speculative state must reject a conflicting tree shape");
    // NGRAM's tree_topk=-1 is independent of the BFS breadth. Even breadth
    // one uses the irregular-tree convolution kernel's dense node windows.
    qvac_grid::MambaStatePool irregular_pool(3, at::Device(at::kCPU));
    irregular_pool.reserve_gdn_layers(1, 2, 2, 1, 2, 2, at::kFloat, at::kFloat);
    irregular_pool.register_gdn_layer(2, 2, 1, 2, 2, at::kFloat, at::kFloat);
    irregular_pool.reserve_speculative(2, 3, -1);
    require(irregular_pool.packed_gdn_intermediate_convolution_windows().is_contiguous() &&
        irregular_pool.gdn_intermediate_convolution_windows(0).sizes() == at::IntArrayRef({2, 3, 2, 2}),
        "irregular tree sentinel selected learned-draft chain storage");
    irregular_pool.reserve_speculative(2, 3, -1);
    require_throws<std::invalid_argument>(
        [&]() { irregular_pool.reserve_speculative(2, 3, -2); },
        "only the upstream irregular-tree sentinel is accepted");
    // Chain windows are strided aliases of deduplicated storage; the cached
    // scatter descriptor must describe that view, not dense scratch.
    qvac_grid::MambaStatePool chain_pool(3, at::Device(at::kCPU));
    chain_pool.reserve_gdn_layers(2, 7, 3, 1, 2, 2);
    chain_pool.register_gdn_layer(7, 3, 1, 2, 2);
    chain_pool.register_gdn_layer(7, 3, 1, 2, 2);
    chain_pool.reserve_speculative(2, 4);
    const auto windows = chain_pool.packed_gdn_intermediate_convolution_windows();
    const auto& conv = chain_pool.packed_gdn_convolution();
    const auto descriptor = chain_pool.speculative_convolution_scatter_metadata();
    require(!windows.is_contiguous() &&
                at::equal(descriptor, at::tensor(std::vector<std::int64_t>{
                    reinterpret_cast<std::int64_t>(windows.data_ptr()),
                    reinterpret_cast<std::int64_t>(conv.data_ptr()), 21,
                    windows.stride(0), windows.stride(1), windows.stride(2),
                    windows.stride(3), windows.stride(4), conv.stride(0), conv.stride(1), 0, 3},
                    at::kLong)),
            "cached chain scatter descriptor lost its deduplicated strides");
    chain_pool.clear();
    chain_pool.reserve_speculative(2, 4);
    require(descriptor.data_ptr() == chain_pool.speculative_convolution_scatter_metadata().data_ptr(),
            "cache reset replaced the persistent scatter descriptor");
    // The lossless GDN tuple verify: FP32 (u, k, g) rows replace the per-step
    // snapshots of a linear chain; the convolution windows stay.
    qvac_grid::MambaStatePool tuple_pool(3, at::Device(at::kCPU));
    tuple_pool.reserve_gdn_layers(2, 7, 3, 3, 4, 2, at::kBFloat16, at::kBFloat16);
    tuple_pool.register_gdn_layer(7, 3, 3, 4, 2, at::kBFloat16, at::kBFloat16);
    tuple_pool.register_gdn_layer(7, 3, 3, 4, 2, at::kBFloat16, at::kBFloat16);
    require_throws<std::logic_error>([&]() { tuple_pool.reserve_verify_tuples(); },
                                     "verify tuples need the speculative reservation");
    tuple_pool.reserve_speculative(2, 4, 1, /*intermediate_temporal=*/false);
    tuple_pool.reserve_verify_tuples();
    const auto& tuples = tuple_pool.packed_gdn_verify_tuples();
    require(tuple_pool.verify_tuples_reserved() &&
                !tuple_pool.packed_gdn_intermediate_temporal().defined() &&
                tuples.u.sizes() == at::IntArrayRef({2, 2, 4, 3, 4}) &&
                tuples.k.sizes() == at::IntArrayRef({2, 2, 4, 3, 2}) &&
                tuples.g.sizes() == at::IntArrayRef({2, 2, 4, 3}) &&
                tuples.u.scalar_type() == at::kFloat && tuples.k.scalar_type() == at::kFloat &&
                tuples.g.scalar_type() == at::kFloat &&
                tuple_pool.gdn_verify_tuples(1).u.sizes() == at::IntArrayRef({2, 4, 3, 4}) &&
                tuple_pool.gdn_verify_tuples(1).u.data_ptr() == tuples.u.select(0, 1).data_ptr() &&
                tuple_pool.gdn_intermediate_convolution_windows(0).sizes() ==
                    at::IntArrayRef({2, 4, 7, 3}),
            "verify tuples must be FP32 [layers, rows, steps, heads, value|key|-] rows");
    require_throws<std::logic_error>([&]() { (void)tuple_pool.gdn_intermediate_temporal(0); },
                                     "the tuple verify keeps no per-step snapshots");
    require_throws<std::logic_error>([&]() { tuple_pool.reserve_verify_tuples(); },
                                     "verify tuples are reserved once");
    require_throws<std::invalid_argument>(
        [&]() { tuple_pool.reserve_replayssm_spec(3, 16, 3, 4); },
        "the tuple verify and the ReplaySSM spec ring are mutually exclusive");
    qvac_grid::MambaStatePool tuple_tree(3, at::Device(at::kCPU));
    tuple_tree.reserve_gdn_layers(1, 7, 3, 1, 2, 2);
    tuple_tree.register_gdn_layer(7, 3, 1, 2, 2);
    tuple_tree.reserve_speculative(2, 4, 2, false);
    require_throws<std::invalid_argument>([&]() { tuple_tree.reserve_verify_tuples(); },
                                          "the tuple verify needs a linear draft chain");
    qvac_grid::MambaStatePool tuple_snapshots(3, at::Device(at::kCPU));
    tuple_snapshots.reserve_gdn_layers(1, 7, 3, 1, 2, 2);
    tuple_snapshots.register_gdn_layer(7, 3, 1, 2, 2);
    tuple_snapshots.reserve_speculative(2, 4);
    require_throws<std::logic_error>([&]() { tuple_snapshots.reserve_verify_tuples(); },
                                     "the tuples replace the snapshots, never add to them");
    // commit_ple_states_after_verify: the PLE short-convolution
    // windows get their own scatter descriptor; the n-gram context binds only
    // to the reserved [rows, steps] verify shape.
    qvac_grid::MambaStatePool ple_pool(3, at::Device(at::kCPU));
    ple_pool.reserve_gdn_layers(1, 7, 3, 1, 2, 2);
    ple_pool.register_gdn_layer(7, 3, 1, 2, 2);
    ple_pool.reserve_ple_layers(1, 5, 2, at::kFloat);
    const auto long_cpu = at::TensorOptions().dtype(at::kLong);
    require_throws<std::invalid_argument>(
        [&]() { ple_pool.bind_ngram_context(at::zeros({4, 2}, long_cpu), at::zeros({2, 4, 2}, long_cpu)); },
        "n-gram context must follow the speculative reservation");
    ple_pool.reserve_speculative(2, 4);
    const auto ple_windows = ple_pool.packed_ple_intermediate_convolution_windows();
    const auto& ple_conv = ple_pool.packed_ple_convolution();
    require(at::equal(ple_pool.speculative_ple_convolution_scatter_metadata(),
                      at::tensor(std::vector<std::int64_t>{
                          reinterpret_cast<std::int64_t>(ple_windows.data_ptr()),
                          reinterpret_cast<std::int64_t>(ple_conv.data_ptr()), 10,
                          ple_windows.stride(0), ple_windows.stride(1), ple_windows.stride(2),
                          ple_windows.stride(3), ple_windows.stride(4), ple_conv.stride(0),
                          ple_conv.stride(1), 0, 2}, at::kLong)),
            "PLE scatter descriptor does not describe its window view");
    require_throws<std::invalid_argument>(
        [&]() { ple_pool.bind_ngram_context(at::zeros({4, 2}, long_cpu), at::zeros({2, 3, 2}, long_cpu)); },
        "n-gram verify context must hold every reserved step");
    require_throws<std::invalid_argument>(
        [&]() { ple_pool.bind_ngram_context(at::zeros({4, 2}), at::zeros({2, 4, 2})); },
        "n-gram context must be int64 token ids");
    const auto context = at::zeros({4, 2}, long_cpu);
    const auto steps = at::zeros({2, 4, 2}, long_cpu);
    ple_pool.bind_ngram_context(context, steps);
    require(ple_pool.ngram_context().data_ptr() == context.data_ptr() &&
                ple_pool.ngram_intermediate_context().data_ptr() == steps.data_ptr(),
            "bound n-gram context is not the PLE layer's storage");
    pool.gdn_convolution_state(gdn).select(0, 0).fill_(1.0F);
    pool.gdn_temporal_state(gdn).select(0, 0).fill_(1.0F);
    pool.ple_convolution_state(ple).select(0, 0).fill_(1.0F);
    pool.ple_histories(ple)[static_cast<std::size_t>(0)] = {1, 2};
    pool.reset_padding_slot();
    require(pool.gdn_convolution_state(gdn).select(0, 0).count_nonzero().item<int>() == 0 &&
                pool.gdn_temporal_state(gdn).select(0, 0).count_nonzero().item<int>() == 0 &&
                pool.ple_convolution_state(ple).select(0, 0).count_nonzero().item<int>() == 0 &&
                pool.ple_histories(ple)[static_cast<std::size_t>(0)] == std::array<std::int64_t, 2>{9, 9},
            "padding reset retained captured state");

    auto source = pool.allocate();
    require(source && source->slot == 1 && source->generation == 1 &&
                pool.available() == 2,
            "first allocation must use slot one");
    pool.gdn_convolution_state(gdn).select(0, source->slot).fill_(11.0F);
    pool.gdn_temporal_state(gdn).select(0, source->slot).fill_(22.0F);
    pool.ple_convolution_state(ple).select(0, source->slot).fill_(33.0F);
    pool.ple_histories(ple)[static_cast<std::size_t>(source->slot)] = {4, 5};

    auto child = pool.fork(*source);
    require(child && child->slot == 2 && pool.available() == 1,
            "fork did not allocate the next slot");
    require(
        pool.gdn_convolution_state(gdn)
                .select(0, child->slot)
                .eq(11.0F)
                .all()
                .item<bool>() &&
            pool.gdn_temporal_state(gdn)
                .select(0, child->slot)
                .eq(22.0F)
                .all()
                .item<bool>() &&
            pool.ple_convolution_state(ple)
                .select(0, child->slot)
                .eq(33.0F)
                .all()
                .item<bool>() &&
            pool.ple_histories(ple)[static_cast<std::size_t>(child->slot)] ==
                std::array<std::int64_t, 2>{4, 5},
        "fork did not copy GDN and PLE state");
    pool.gdn_temporal_state(gdn).select(0, child->slot).fill_(44.0F);
    require(
        pool.gdn_temporal_state(gdn)
            .select(0, source->slot)
            .eq(22.0F)
            .all()
            .item<bool>(),
        "child mutation changed the source state");

    const auto int_options = at::TensorOptions().dtype(at::kInt);
    const at::Tensor swap_sources =
        at::tensor({source->slot, child->slot}, int_options);
    const at::Tensor swap_targets =
        at::tensor({child->slot, source->slot}, int_options);
    pool.copy_device_slots(swap_sources, swap_targets);
    require(pool.gdn_temporal_state(gdn)
                    .select(0, source->slot)
                    .eq(44.0F)
                    .all()
                    .item<bool>() &&
                pool.gdn_temporal_state(gdn)
                    .select(0, child->slot)
                    .eq(22.0F)
                    .all()
                    .item<bool>(),
            "batched device-slot copy did not preserve source ordering");
    pool.copy_device_slots(swap_sources, swap_targets);

    auto third = pool.allocate();
    require(third && third->slot == 3 && !pool.allocate(),
            "pool exhaustion accounting is wrong");
    const qvac_grid::MambaStateAllocation stale = *source;
    pool.release(*source);
    auto reused = pool.allocate();
    require(reused && reused->slot == 1 &&
                reused->generation > stale.generation,
            "released slots must be deterministically generation-tagged");
    require(
        pool.gdn_convolution_state(gdn)
                    .select(0, reused->slot)
                    .count_nonzero()
                    .item<int>() == 0 &&
            pool.gdn_temporal_state(gdn)
                    .select(0, reused->slot)
                    .count_nonzero()
                    .item<int>() == 0 &&
            pool.ple_convolution_state(ple)
                    .select(0, reused->slot)
                    .count_nonzero()
                    .item<int>() == 0 &&
            pool.ple_histories(ple)[static_cast<std::size_t>(reused->slot)] ==
                std::array<std::int64_t, 2>{9, 9},
        "slot reuse retained prior request state");
    require_throws<std::logic_error>(
        [&]() { pool.release(stale); },
        "stale allocation must not release a reused slot");

    pool.release(*child);
    pool.release(*third);
    pool.release(*reused);
    require(pool.available() == pool.capacity() && pool.used() == 0,
            "release did not restore capacity");

    // Slots owned by the prefix cache: copy_from / clear_slots by index.
    pool.gdn_convolution_state(gdn).select(0, 2).fill_(5.0F);
    pool.gdn_temporal_state(gdn).select(0, 2).fill_(6.0F);
    pool.ple_convolution_state(ple).select(0, 2).fill_(7.0F);
    pool.ple_histories(ple)[static_cast<std::size_t>(2)] = {3, 4};
    pool.copy_slot(2, 3);
    require(pool.gdn_convolution_state(gdn).select(0, 3).eq(5.0F).all().item<bool>() &&
                pool.gdn_temporal_state(gdn).select(0, 3).eq(6.0F).all().item<bool>() &&
                pool.ple_convolution_state(ple).select(0, 3).eq(7.0F).all().item<bool>() &&
                pool.ple_histories(ple)[static_cast<std::size_t>(3)] == std::array<std::int64_t, 2>{3, 4},
            "copy_slot must copy every state and the n-gram history");
    pool.clear_slot(2);
    require(pool.gdn_convolution_state(gdn).select(0, 2).count_nonzero().item<int>() == 0 &&
                pool.gdn_temporal_state(gdn).select(0, 2).count_nonzero().item<int>() == 0 &&
                pool.ple_convolution_state(ple).select(0, 2).count_nonzero().item<int>() == 0 &&
                pool.ple_histories(ple)[static_cast<std::size_t>(2)] == std::array<std::int64_t, 2>{9, 9} &&
                pool.ple_histories(ple)[static_cast<std::size_t>(3)] == std::array<std::int64_t, 2>{3, 4},
            "clear_slot must zero the state and reset the history to EOS");
    require_throws<std::out_of_range>([&]() { pool.copy_slot(0, 1); },
                                      "copy_slot must reject the padding slot");
    pool.clear_slot(3);

    std::cout << "component=mamba_state_pool\n"
              << "padding_slot_reserved=true\n"
              << "gdn_state_storage=true\n"
              << "ple_sibling_state=true\n"
              << "copy_on_write=true\n"
              << "batched_device_copy=true\n"
              << "oom_atomic=true\n"
              << "generation_guard=true\n"
              << "cleanup_reuse=true\n"
              << "slot_copy_clear=true\n"
              << "tree_speculative_state=true\n"
              << "padding_reset=true\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
