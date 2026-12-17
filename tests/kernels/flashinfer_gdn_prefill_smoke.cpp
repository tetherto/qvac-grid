#include "qvac_grid/kernels/autotune_table.h"
#include "qvac_grid/layers/attention/gated_delta_layer.h"
// FlashInfer's SM90 GDN prefill through FlashInferGDNPrefill against
// FlashInfer itself: tools/upstream_reference/gdn_prefill_fixture.py runs
// chunk_gated_delta_rule(use_cp="auto") and saves inputs and outputs; every
// case must match bit for bit (output, final state, state checkpoints), on
// the context-parallel path FlashInfer picks for few sequences and the non-CP
// path it picks for more sequences, with and without state checkpoints
// (FlashInfer 0.7.4 writes them on both paths). The per-rank head layout is
// the fixture's (generator --heads).
#include "qvac_grid/layers/attention/flashinfer_gdn_prefill.h"
#include "qvac_grid/layers/attention/flashinfer_workspace.h"
#include "qvac_grid/models/qwen4_exp/qwen_package_kernels.h"
#include "qvac_grid/model_loader/safetensors.h"
#include "qvac_grid/layers/attention/gdn_attention_metadata.h"
#include "qvac_grid/layers/attention/gdn_kernel_dispatcher.h"
#include <ATen/cuda/CUDAGraph.h>

#include <ATen/ATen.h>
#include <c10/cuda/CUDAGuard.h>

#include <cstdint>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

at::Tensor load(const qvac_grid::SafetensorsFile& file, const std::string& name,
                const at::Device& device) {
  const qvac_grid::TensorInfo& info = file.tensor(name);
  at::ScalarType type;
  if (info.dtype == "BF16") type = at::kBFloat16;
  else if (info.dtype == "F32") type = at::kFloat;
  else if (info.dtype == "I64") type = at::kLong;
  else throw std::runtime_error("unexpected fixture dtype " + info.dtype);
  at::Tensor host = at::empty(info.shape, at::TensorOptions().dtype(type));
  const auto bytes = file.data(name);
  if (bytes.size() != static_cast<std::size_t>(host.nbytes()))
    throw std::runtime_error("fixture size mismatch for " + name);
  std::memcpy(host.data_ptr(), bytes.data(), bytes.size());
  return host.to(device);
}

}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc != 4 && argc != 5)
      throw std::invalid_argument("usage: flashinfer_gdn_prefill_smoke MANIFEST DEVICE FIXTURE");
    const at::Device device(at::kCUDA, std::stoi(argv[2]));
    c10::cuda::CUDAGuard guard(device);
    // Named cache reuse, growth and old-address lifetime under graph replay.
    auto buffer = qvac_grid::flashinfer_cache_buffer("gdn_test", 128, device, true);
    if (buffer.count_nonzero().item<std::int64_t>() != 0 ||
        qvac_grid::flashinfer_cache_buffer("gdn_test", 64, device).data_ptr() != buffer.data_ptr() ||
        qvac_grid::flashinfer_cache_buffer("gdn_test_other", 128, device).data_ptr() == buffer.data_ptr())
      throw std::runtime_error("FlashInfer named cache isolation/reuse mismatch");
    c10::cuda::getCurrentCUDAStream(device.index()).synchronize();
    {
      const auto stream = c10::cuda::getStreamFromPool(false, device.index());
      c10::cuda::CUDAStreamGuard stream_guard(stream);
      at::cuda::CUDAGraph graph;
      graph.capture_begin(); buffer.fill_(7); graph.capture_end();
      const auto address = buffer.data_ptr();
      auto grown = qvac_grid::flashinfer_cache_buffer("gdn_test", 256, device, true);
      buffer = at::Tensor();
      grown.fill_(11);
      graph.replay(); stream.synchronize();
      const auto old = at::from_blob(address, {128}, grown.options());
      if (!old.eq(7).all().item<bool>() || !grown.eq(11).all().item<bool>())
        throw std::runtime_error("FlashInfer cache growth invalidated a captured workspace");
    }
    const qvac_grid::SafetensorsFile fixture(argv[3]);
    const auto& q_info = fixture.tensor("case0.q");
    const auto& v_info = fixture.tensor("case0.v");
    if (q_info.shape.size() != 3 || v_info.shape.size() != 3)
      throw std::runtime_error("fixture case0 q/v must be [tokens, heads, dim]");
    const std::int64_t key_heads = q_info.shape[1];
    const std::int64_t value_heads = v_info.shape[1];
    std::cout << "heads key=" << key_heads << " value=" << value_heads << '\n';
    auto& kernels = qvac_grid::qwen_package_kernels(device.index(), argv[1]);
    qvac_grid::FlashInferGDNPrefill op(kernels, device, key_heads, value_heads);
    const bool test_dispatcher = argc == 5;
    std::unique_ptr<qvac_grid::GDNKernelDispatcher> dispatcher;
    if (test_dispatcher)
      dispatcher = std::make_unique<qvac_grid::GDNKernelDispatcher>(kernels,
          qvac_grid::LinearAttnBackends{"triton", "flashinfer", "flashinfer"},
          qvac_grid::GDNKernelConfig{device, key_heads, value_heads, 128, 128});
    const qvac_grid::AutotuneTable tuning(kernels.data("tuning"));
    int failures = 0;
    for (int index = 0; fixture.tensors().contains("case" + std::to_string(index) + ".q");
         ++index) {
      const std::string prefix = "case" + std::to_string(index) + ".";
      const auto get = [&](const char* name) { return load(fixture, prefix + name, device); };
      const at::Tensor lens = get("lens").cpu();
      std::vector<std::int32_t> sequence_lens;
      for (std::int64_t i = 0; i < lens.numel(); ++i)
        sequence_lens.push_back(static_cast<std::int32_t>(lens[i].item<std::int64_t>()));
      at::Tensor final_state = at::empty_like(get("initial_state"));
      qvac_grid::FlashInferGDNPrefill::StateCheckpoints checkpoints;
      const bool checkpointed = fixture.tensors().contains(prefix + "checkpoints");
      if (checkpointed) {
        checkpoints.states = at::empty_like(get("checkpoints"));
        checkpoints.cu_starts = get("checkpoint_cu_starts");
        checkpoints.every_n_tokens = get("every").cpu().item<std::int64_t>();
      }
      const at::Tensor output = op.forward_packed(
          get("q"), get("k"), get("v"), get("alpha"), get("beta"), get("initial_state"),
          sequence_lens, final_state, checkpointed ? &checkpoints : nullptr);
      const bool same = at::equal(output, get("output")) &&
                        at::equal(final_state, get("final_state")) &&
                        (!checkpointed || at::equal(checkpoints.states, get("checkpoints")));
      const bool context_parallel =
          op.uses_context_parallel(static_cast<std::int64_t>(sequence_lens.size()));
      std::cout << "case" << index << " sequences=" << sequence_lens.size()
                << " checkpoints=" << (checkpointed ? "true" : "false")
                << " path=" << (context_parallel ? "cp" : "non_cp")
                << " bit_identical=" << (same ? "true" : "false") << '\n';
      if (!same) ++failures;
      if (test_dispatcher) {
        const auto count = static_cast<std::int64_t>(sequence_lens.size());
        auto slots = at::arange(count, at::TensorOptions().device(device).dtype(at::kInt)).flip(0).contiguous();
        auto state_shape = get("initial_state").sizes().vec(); state_shape[0] += 2;
        auto state = at::full(state_shape, -17., get("initial_state").options());
        state.index_copy_(0, slots.to(at::kLong), get("initial_state"));
        auto expected_state = state.clone();
        expected_state.index_copy_(0, slots.to(at::kLong), get("dispatcher_state"));
        auto batch = qvac_grid::GatedDeltaBatch::extend(
            std::vector<std::int64_t>(sequence_lens.begin(), sequence_lens.end()),
            std::vector<std::int64_t>(count, 1), slots);
        if (checkpointed) {
          batch.checkpoint_cu_starts = checkpoints.cu_starts;
          batch.num_checkpoints = checkpoints.states.size(0);
          batch.checkpoint_every_n_tokens = checkpoints.every_n_tokens;
        }
        const auto q = get("q").unsqueeze(0), k = get("k").unsqueeze(0), v = get("v").unsqueeze(0);
        const auto g = get("g").unsqueeze(0), beta = get("beta").unsqueeze(0);
        const auto before = state.clone();
        auto run = [&] { return dispatcher->extend(tuning,q,k,v,g,beta,state,batch); };
        auto result = run();
        const auto check = [&] {
          return at::equal(result.output.squeeze(0),get("dispatcher_output")) &&
              at::equal(state,expected_state) && (!checkpointed ||
              at::equal(result.chunk_states.squeeze(0),get("dispatcher_checkpoints")));
        };
        if (!check()) throw std::runtime_error(prefix + "dispatcher extend mismatch");
        const auto strided = [](const at::Tensor& input) {
          auto shape = input.sizes().vec(); shape.back() *= 2;
          auto storage = at::empty(shape, input.options());
          auto view = storage.slice(-1, 1, shape.back(), 2);
          view.copy_(input); return view;
        };
        state.copy_(before);
        result = dispatcher->extend(tuning,strided(q),strided(k),strided(v),
                                   strided(g),strided(beta),state,batch);
        if (!check()) throw std::runtime_error(prefix + "dispatcher strided extend mismatch");
        c10::cuda::getCurrentCUDAStream(device.index()).synchronize();
        const auto stream = c10::cuda::getStreamFromPool(false, device.index());
        c10::cuda::CUDAStreamGuard stream_guard(stream);
        at::cuda::CUDAGraph graph;
        graph.capture_begin(); state.copy_(before); result = run(); graph.capture_end();
        graph.replay(); stream.synchronize();
        if (!check()) throw std::runtime_error(prefix + "dispatcher graph mismatch");
        // The shared backend applies the same checkpoint/final-state scatter
        // for both model adapters, including reordered working rows.
        qvac_grid::ModelWeights weights;
        qvac_grid::GatedDeltaLayer layer(weights, nullptr, "layer",
            qvac_grid::GatedDeltaConfig{key_heads, value_heads, 128, 128, 4, 1e-6, "sigmoid", 64},
            &kernels, &tuning, device);
        auto tracked_batch = batch;
        tracked_batch.track_ssm_final_src = slots.narrow(0, 0, 1).to(at::kLong);
        tracked_batch.track_ssm_final_dst = at::full({1}, count, slots.options().dtype(at::kLong));
        auto tracked_expected = expected_state.clone();
        tracked_expected[count].copy_(get("dispatcher_state")[0]);
        if (checkpointed) {
          tracked_batch.track_ssm_h_src = at::zeros({1}, slots.options().dtype(at::kLong));
          tracked_batch.track_ssm_h_dst = at::full({1}, count + 1, slots.options().dtype(at::kLong));
          tracked_expected[count + 1].copy_(get("dispatcher_checkpoints")[0]);
        }
        state.copy_(before);
        const qvac_grid::GDNBackendCore core(kernels, layer.config_,
            layer.conv_weight_, layer.a_log_, layer.dt_bias_);
        const auto shared = core.extend_recurrence(*dispatcher, tuning,
            {q, k, v, g, beta}, tracked_batch, state);
        if (!at::equal(shared.squeeze(0), get("dispatcher_output")) || !at::equal(state, tracked_expected))
          throw std::runtime_error(prefix + "shared extend checkpoint/final-state mismatch");
        std::cout << prefix << "dispatcher output/state/checkpoints/graph bit-identical\n";
      }
    }
    if (failures != 0) return 1;
    std::cout << "component=flashinfer_gdn_prefill\nstatus=pass\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
