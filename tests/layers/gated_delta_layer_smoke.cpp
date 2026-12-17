#include "qvac_grid/kernels/package_kernels.h"
#include "qvac_grid/layers/attention/gated_delta_layer.h"
#include "qvac_grid/layers/attention/gdn_attention_metadata.h"
#include "qvac_grid/layers/attention/gdn_kernel_dispatcher.h"
#include "qvac_grid/layers/attention/gdn_convolution.h"
#include "qvac_grid/utils/host_tensor.h"
#include <iostream>

namespace {
void close(const at::Tensor& actual, const at::Tensor& expected, const char* what) {
  if (!at::allclose(actual.to(at::kFloat), expected.to(at::kFloat), 0.01, 0.008))
    throw std::runtime_error(std::string(what) + " max_error=" +
        std::to_string((actual.to(at::kFloat) - expected.to(at::kFloat)).abs().max().item<float>()));
}
void exact(const at::Tensor& actual, const at::Tensor& expected, const char* what) {
  if (!at::equal(actual, expected)) throw std::runtime_error(what);
}
}
int main(int argc, char** argv) {
  if (argc != 2) return 2;
  try {
    const std::filesystem::path manifest(argv[1]);
    auto package = std::make_shared<qvac_grid::AotKernelPackage>(
        qvac_grid::KernelManifest::from_file(manifest), manifest.parent_path());
    const at::Device device(at::kCUDA, 0);
    qvac_grid::PackageKernels kernels(package, 0);
    const auto bf16 = at::TensorOptions().device(device).dtype(at::kBFloat16);
    at::manual_seed(37);
    int cases = 0;
    for (std::int64_t dim : {64, 128, 256}) for (std::int64_t ratio : {1, 3})
      for (std::int64_t count : {1, 4, 8}) {
        qvac_grid::ModelWeights weights;
        const qvac_grid::GatedDeltaConfig config{1, ratio, dim, dim, 4, 1e-6, "sigmoid", 64};
        qvac_grid::GatedDeltaLayer layer(weights, nullptr, "layer", config,
                                         &kernels, nullptr, device);
        const qvac_grid::GDNBackendCore backend_core(kernels, layer.config_,
            layer.conv_weight_, layer.a_log_, layer.dt_bias_);
        auto& qw = layer.in_proj_qkvz_.param("weight").data;
        auto& bw = layer.in_proj_ba_.param("weight").data;
        qw.normal_(0, 0.1); bw.normal_(0, 0.1);
        layer.out_proj_.param("weight").data.normal_(0, 0.1);
        layer.norm_weight_.uniform_(0.5, 1.5);
        layer.conv_weight_.normal_(0, 0.1);
        const auto hidden = at::randn({count, 64}, bf16);
        auto projected = layer.input_projections(hidden, {});
        exact(projected.first, at::linear(hidden, qw), "separate qkvz projection");
        exact(projected.second, at::linear(hidden, bw), "separate ba projection");
        layer.finalize_fused_in_proj();
        projected = layer.input_projections(hidden, {});
        const auto fused = at::linear(hidden, layer.fused_in_proj_weight_);
        exact(projected.first, fused.narrow(1, 0, qw.size(0)), "packed qkvz projection");
        exact(projected.second, fused.narrow(1, qw.size(0), bw.size(0)), "packed ba projection");
        const auto channels = (2 + ratio) * dim;
        const auto unpacked = backend_core.unpack_projections(projected.first, projected.second);
        exact(unpacked.mixed_qkv, projected.first.narrow(1, 0, channels), "unpack qkv");
        exact(unpacked.z.flatten(1), projected.first.narrow(1, channels, ratio * dim), "unpack z");
        exact(unpacked.b, projected.second.narrow(1, 0, ratio), "unpack b");
        exact(unpacked.a, projected.second.narrow(1, ratio, ratio), "unpack a");
        auto state = at::randn({count + 2, channels, 3}, bf16);
        const auto before = state.clone();
        std::vector<std::int32_t> slots;
        for (int i = 0; i < count; ++i) slots.push_back(count - i);
        const auto indices = qvac_grid::host_tensor(slots, at::kInt, device);
        const auto result = qvac_grid::gdn_convolution_decode(kernels, config,
            layer.conv_weight_, state, projected.first, projected.second,
            qvac_grid::GatedDeltaBatch::decode_step(indices));
        for (int row = 0; row < count; ++row) {
          const auto x = projected.first[row].narrow(0, 0, channels);
          const auto window = at::cat({before[slots[row]], x.unsqueeze(1)}, 1);
          const auto accum = (window.to(at::kFloat) * layer.conv_weight_.to(at::kFloat)).sum(1);
          close(result.mixed_qkv[row], at::silu(accum).to(at::kBFloat16), "decode convolution");
          exact(state[slots[row]], window.narrow(1, 1, 3), "decode state");
        }
        exact(state[0], before[0], "unused state");
        exact(result.z.flatten(1), projected.first.narrow(1, channels, ratio * dim), "decode z");
        exact(result.b, projected.second.narrow(1, 0, ratio), "decode b");
        exact(result.a, projected.second.narrow(1, ratio, ratio), "decode a");
        qvac_grid::GDNKernelDispatcher dispatcher(kernels);
        layer.a_log_.zero_(); layer.dt_bias_.zero_();
        auto recurrent = at::randn({count + 2, ratio, dim, dim}, bf16.dtype(at::kFloat));
        const auto initial_recurrent = recurrent.clone();
        auto expected_recurrent = recurrent.clone();
        const auto expected_core = dispatcher.packed_decode(result.mixed_qkv, result.a, result.b,
            layer.a_log_, layer.dt_bias_, expected_recurrent, indices, 1, dim, dim);
        state.copy_(before);
        const auto shared = layer.forward_core(dispatcher, nullptr, projected.first, projected.second,
            qvac_grid::GatedDeltaBatch::decode_step(indices), {state, recurrent});
        exact(shared.core, expected_core, "shared decode core");
        exact(recurrent, expected_recurrent, "shared decode recurrent state");
        exact(shared.z, result.z, "shared decode z");
        // Compare the complete shared forward against independently composed
        // projections, convolution, dispatcher, norm and output linear.
        const auto expected_normed = layer.gated_norm(expected_core, result.z, 4);
        const auto expected_output = layer.out_proj_.forward(expected_normed.view({count, ratio * dim}));
        auto output_storage = at::empty_like(expected_normed);
        auto rstd_storage = at::empty({count * ratio}, bf16.dtype(at::kFloat));
        for (bool flatten_gate : {false, true}) {
          state.copy_(before); recurrent.copy_(initial_recurrent);
          const auto full = layer.forward_stages(hidden,
              qvac_grid::GatedDeltaBatch::decode_step(indices), {state, recurrent},
              dispatcher, nullptr,
              {.projection = qvac_grid::GDNInputProjection::Packed,
               .output = {.rows_per_block = 4, .output = output_storage, .rstd = rstd_storage},
               .flatten_decode_gate = flatten_gate});
          exact(full.output, expected_output, "shared complete forward output");
          exact(full.normed, expected_normed, "shared complete forward norm");
          exact(recurrent, expected_recurrent, "shared complete forward state");
          if (full.normed.data_ptr() != output_storage.data_ptr())
            throw std::runtime_error("shared forward lost caller-owned norm storage");
        }
        const auto core = at::randn({count, ratio, dim}, bf16);
        const auto fp = core.flatten(0, 1).to(at::kFloat);
        const auto norm = fp * at::rsqrt(fp.square().mean(-1, true) + 1e-6) * layer.norm_weight_.to(at::kFloat);
        for (const std::string activation : {"sigmoid", "swish"}) {
          layer.config_.activation = activation;
          const auto z = result.z.flatten(0, 1).to(at::kFloat);
          const auto gate = activation == "sigmoid" ? at::sigmoid(z) : at::silu(z);
          close(layer.gated_norm(core, result.z, 4), (norm * gate).to(at::kBFloat16), "gated norm");
        }
        // Convolution verify advances the rolling window and stores each
        // candidate's window for post-verify commit. Only the recurrent
        // kernel uses DISABLE_STATE_UPDATE; convolution does not.
        const auto persistent = state.clone();
        for (std::int64_t width : {2, 4}) {
          state.copy_(persistent);
          auto mixed = at::randn({count * width, channels}, bf16);
          auto windows = at::zeros({count + 2, width, channels, 3}, bf16);
          auto batch = qvac_grid::GatedDeltaBatch::target_verify_step(indices, width, indices);
          const auto output = qvac_grid::gdn_convolution_verify(kernels, layer.conv_weight_,
              state, windows, mixed, batch, true);
          for (int row = 0; row < count; ++row) {
            auto history = persistent[slots[row]].clone();
            for (int step = 0; step < width; ++step) {
              auto window = at::cat({history, mixed[row * width + step].unsqueeze(1)}, 1);
              auto accum = (window.to(at::kFloat) * layer.conv_weight_.to(at::kFloat)).sum(1);
              close(output[row * width + step], at::silu(accum).to(at::kBFloat16), "verify convolution");
              history = window.narrow(1, 1, 3);
              exact(windows[slots[row]][step], history, "verify intermediate");
            }
            exact(state[slots[row]], history, "verify rolling state");
          }
          exact(state[0], persistent[0], "verify unused state");
          const auto dense_state = state.clone();
          auto chain_storage = at::full({count + 2, channels, width + 2}, -1, bf16);
          auto chain_windows = chain_storage.as_strided(windows.sizes(),
              {chain_storage.stride(0), chain_storage.stride(2),
               chain_storage.stride(1), chain_storage.stride(2)});
          state.copy_(persistent);
          const auto chain_output = qvac_grid::gdn_convolution_verify(kernels,
              layer.conv_weight_, state, chain_windows, mixed, batch, true);
          exact(chain_output, output, "deduplicated chain verify convolution");
          exact(state, dense_state, "deduplicated chain rolling state");
          for (const auto slot : slots) {
            exact(chain_windows[slot], windows[slot], "deduplicated chain windows");
          }
          exact(chain_storage[0], at::full_like(chain_storage[0], -1),
              "deduplicated chain unused window");
          // Compare shared verify with separately composed convolution and
          // dispatcher, including fused and strided QKV layouts.
          const auto verify_hidden = at::randn({count * width, 64}, bf16);
          const auto [vqkvz, vba] = layer.input_projections(verify_hidden, {});
          const auto unpacked_verify = backend_core.unpack_projections(vqkvz, vba);
          state.copy_(persistent);
          const auto reference_mixed = qvac_grid::gdn_convolution_verify(kernels,
              layer.conv_weight_, state, windows, unpacked_verify.mixed_qkv, batch, true);
          const auto expected_conv = state.clone(), expected_windows = windows.clone();
          auto intermediate = at::zeros({count + 2, width, ratio, dim, dim}, recurrent.options());
          const auto expected_verify = dispatcher.target_verify(
              reference_mixed.narrow(1, 0, dim).view({1, count * width, 1, dim}),
              reference_mixed.narrow(1, dim, dim).view({1, count * width, 1, dim}),
              reference_mixed.narrow(1, 2 * dim, ratio * dim).view({1, count * width, ratio, dim}),
              unpacked_verify.a, unpacked_verify.b, layer.a_log_, layer.dt_bias_,
              recurrent, intermediate, batch, true);
          const auto expected_intermediate = intermediate.clone(), unchanged_recurrent = recurrent.clone();
          for (bool strided : {false, true}) {
            state.copy_(persistent); windows.zero_(); intermediate.zero_();
            const auto verify = layer.forward_core(dispatcher, nullptr, vqkvz, vba, batch,
                {state, recurrent, windows, intermediate}, {.strided_verify_qkv = strided});
            exact(verify.core, expected_verify, "shared verify core");
            exact(verify.z, unpacked_verify.z, "shared verify z");
            exact(state, expected_conv, "shared verify convolution state");
            exact(windows, expected_windows, "shared verify convolution intermediates");
            exact(intermediate, expected_intermediate, "shared verify recurrent intermediates");
            exact(recurrent, unchanged_recurrent, "verify preserves recurrent state");
          }
        }
        // Ragged extend, including fresh rows and resumed prefixes. Pass
        // strided projection views exactly as the serving layer does.
        std::vector<std::int64_t> lengths, prefixes;
        std::int64_t total = 0;
        for (int row = 0; row < count; ++row) {
          lengths.push_back(1 + row % 5); prefixes.push_back(row % 2 ? 17 : 0);
          total += lengths.back();
        }
        auto packed = at::randn({total, channels + ratio * dim}, bf16);
        auto x = packed.narrow(1, 0, channels).transpose(0, 1);
        auto output = at::empty_like(x);
        state.copy_(before);
        auto batch = qvac_grid::GatedDeltaBatch::extend(lengths, prefixes, indices);
        qvac_grid::gdn_convolution_extend(kernels, layer.conv_weight_, state, x, output, batch);
        std::int64_t offset = 0;
        for (int row = 0; row < count; ++row) {
          auto history = prefixes[row] ? before[slots[row]].clone() : at::zeros_like(before[slots[row]]);
          for (int step = 0; step < lengths[row]; ++step) {
            auto window = at::cat({history, x.select(1, offset + step).unsqueeze(1)}, 1);
            auto accum = (window.to(at::kFloat) * layer.conv_weight_.to(at::kFloat)).sum(1);
            close(output.select(1, offset + step), at::silu(accum).to(at::kBFloat16), "extend convolution");
            history = window.narrow(1, 1, 3);
          }
          exact(state[slots[row]], history, "extend final state");
          offset += lengths[row];
        }
        const auto expected_state = state.clone();
        const auto ba = at::randn({total, 2 * ratio}, bf16);
        for (bool contiguous_input : {false, true}) {
          state.copy_(before);
          auto mixed = packed.narrow(1, 0, channels);
          if (contiguous_input) mixed = mixed.contiguous();
          const auto shared_conv = backend_core.extend_convolution(mixed, batch, state);
          exact(shared_conv, output.transpose(0, 1), "shared extend convolution");
          exact(state, expected_state, "shared extend convolution state");
          if (shared_conv.storage().nbytes() != shared_conv.numel() * shared_conv.element_size())
            throw std::runtime_error("convolution output retained projection padding");
          for (bool fused : {false, true}) {
            const auto prepared = backend_core.prepare_extend(shared_conv,
                ba.narrow(1, ratio, ratio), ba.narrow(1, 0, ratio), fused);
            exact(prepared.q.flatten(1, 3), shared_conv.narrow(1, 0, dim).reshape({1, -1}), "extend q");
            exact(prepared.k.flatten(1, 3), shared_conv.narrow(1, dim, dim).reshape({1, -1}), "extend k");
            exact(prepared.v.flatten(1, 3), shared_conv.narrow(1, 2 * dim, ratio * dim).reshape({1, -1}), "extend v");
            if (!fused && (!prepared.q.is_alias_of(shared_conv) ||
                !prepared.k.is_alias_of(shared_conv) || !prepared.v.is_alias_of(shared_conv)))
              throw std::runtime_error("unfused GDN split materialized backend inputs");
            const auto q = prepared.q.squeeze(0), k = prepared.k.squeeze(0), v = prepared.v.squeeze(0);
            const auto dense_q = q.contiguous(), dense_k = k.contiguous(), dense_v = v.contiguous();
            const auto reference = qvac_grid::prepare_flashinfer_gdn_qkv(kernels, dense_q, dense_k, dense_v);
            const auto actual = qvac_grid::prepare_flashinfer_gdn_qkv(kernels, q, k, v);
            exact(actual.q, reference.q, "FlashInfer strided Q normalization");
            exact(actual.k, reference.k, "FlashInfer strided K normalization");
            exact(actual.v, dense_v, "FlashInfer strided V materialization");
            if (!actual.q.is_contiguous() || !actual.k.is_contiguous() || !actual.v.is_contiguous())
              throw std::runtime_error("FlashInfer prepared Q/K/V must be contiguous");
            if (fused && !actual.v.is_alias_of(v))
              throw std::runtime_error("FlashInfer copied an already contiguous V");
            close(prepared.g.squeeze(0), -at::exp(layer.a_log_) *
                at::softplus(ba.narrow(1, ratio, ratio).to(at::kFloat) + layer.dt_bias_), "extend gating");
            close(prepared.beta.squeeze(0), at::sigmoid(ba.narrow(1, 0, ratio).to(at::kFloat)), "extend beta");
          }
        }
        // Tracking destinations are separate from working slots; the raw
        // inputs must be saved from the strided projection view.
        auto tracking = batch;
        tracking.track_conv_indices = qvac_grid::host_tensor(
            std::vector<std::int64_t>{0, 0, total - 1}, at::kLong, device).view({1, 3});
        tracking.track_conv_dst = qvac_grid::host_tensor(std::vector<std::int64_t>{0}, at::kLong, device);
        {
          state.copy_(before);
          const auto tracked = backend_core.extend_convolution(packed.narrow(1, 0, channels), tracking, state);
          exact(tracked, output.transpose(0, 1), "tracking preserves convolution output");
          exact(state[0], x.index_select(1, tracking.track_conv_indices.flatten()), "raw convolution checkpoint");
        }
        ++cases;
      }
    std::cout << "status=pass cases=" << cases << " widths=64,128,256 batches=1,4,8 verify=2,4\n";
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n'; return 1;
  }
}
