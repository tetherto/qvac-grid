#include "qvac_grid/speculative/dflash_worker_v2.h"
#include "qvac_grid/layers/attention/attention_registry.h"
#include "qvac_grid/mem_cache/mamba_state_pool.h"
#include "qvac_grid/kernels/package_kernels.h"
#include "qvac_grid/model_loader/safetensors.h"
#include <ATen/cuda/CUDAGraph.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAFunctions.h>
#include <cstring>
#include <iostream>

using namespace qvac_grid;
namespace {
struct Fixture {
  SafetensorsFile file;
  explicit Fixture(const std::filesystem::path& p) : file(p) {}
  at::Tensor get(const std::string& name, bool host = false) const {
    const auto& info = file.tensor(name);
    const auto dtype = info.dtype == "F32" ? at::kFloat : info.dtype == "BF16" ? at::kBFloat16
        : info.dtype == "I32" ? at::kInt : at::kLong;
    auto t = at::empty(info.shape, at::TensorOptions().dtype(dtype));
    const auto bytes = file.data(name);
    TORCH_CHECK(bytes.size() == t.nbytes(), "fixture dtype mismatch");
    std::memcpy(t.data_ptr(), bytes.data(), bytes.size());
    return host ? t : t.to(at::Device(at::kCUDA, 0));
  }
};
void check_equal(const at::Tensor& a, const at::Tensor& b, const std::string& label) {
  TORCH_CHECK(a.scalar_type() == b.scalar_type() && a.sizes() == b.sizes() && at::equal(a,b),
      label, " differs from T");
}
struct Model final : DFlashModelHooks {
  std::size_t context_layer_count() const override { return 0; }
  const DFlashContextAttention& context_attention(std::size_t) const override { throw std::logic_error("unused"); }
  at::Tensor project_target_hidden(const at::Tensor&) const override { throw std::logic_error("unused"); }
};
struct RecordingBackend final : AttentionBackend {
  HybridLinearAttnBackend& hybrid;
  at::Tensor last, track, reqs;
  int calls = 0;
  explicit RecordingBackend(HybridLinearAttnBackend& h) : hybrid(h) {}
  void update_mamba_state_after_mtp_verify(const at::Tensor& l, const at::Tensor& ids,
      const at::Tensor& t, const at::Tensor& r, const ForwardStateSlots* slots) override {
    ++calls; last = l; track = t; reqs = r;
    hybrid.update_mamba_state_after_mtp_verify(l, ids, t, r, slots);
  }
};
}
int main(int argc, char** argv) {
  if (argc != 3) return 2;
  if (!c10::cuda::device_count()) return 77;
  try {
    c10::cuda::CUDAGuard guard(0);
    const at::Device device(at::kCUDA, 0);
    const std::filesystem::path manifest(argv[1]);
    auto package = std::make_shared<AotKernelPackage>(KernelManifest::from_file(manifest), manifest.parent_path());
    PackageKernels kernels(package, 0);
    Model model; KVLayerView view; KVLayerRouter router(view, {});
    int comparisons = 0;
    for (const auto& entry : std::filesystem::directory_iterator(argv[2])) {
      Fixture first(entry.path() / "0.safetensors");
      const auto cfg = first.get("config", true);
      const auto kda = cfg[0].item<bool>(), tracking = cfg[3].item<bool>();
      const auto bs = cfg[1].item<std::int64_t>(), block = cfg[2].item<std::int64_t>();
      const auto capacity = cfg[5].item<std::int64_t>(), rows = cfg[6].item<std::int64_t>();
      MambaStatePool pool(capacity, device);
      if (kda) pool.reserve_kda_layers(3, KDAStateDescriptor{19,3,2,5,7});
      else pool.reserve_gdn_layers(3,19,3,2,5,7);
      pool.reserve_speculative(rows, block);
      auto temporal = pool.packed_gdn_temporal(), conv = pool.packed_gdn_convolution();
      auto scratch = pool.packed_gdn_intermediate_temporal();
      auto windows = pool.packed_gdn_intermediate_convolution_windows();
      auto conv_scratch = kda ? windows : windows.as_strided({3,rows,19,block+2},
          {windows.stride(0),windows.stride(1),windows.stride(3),windows.stride(4)});
      auto linear_owner = std::make_unique<MambaAttnBackendBase>();
      auto& linear = *linear_owner;
      linear.bind_state_pool(kernels, pool);
      HybridLinearAttnBackend hybrid(std::make_unique<AttentionBackend>(), std::move(linear_owner), {});
      RecordingBackend recording(hybrid);
      DFlashWorkerV2 worker(kernels, model, router, device, 0, std::nullopt, 1, block);
      auto working = first.get("working"), track = first.get("track");
      auto before = first.get("before"), after = first.get("after"), commit = first.get("commit");
      auto reqs = first.get("reqs");
      auto track_ids = tracking ? at::full({bs}, 9999, reqs.options()) : at::Tensor{};
      linear.set_forward_state_slots({working, track, {}});
      auto load = [&](const Fixture& f) {
        temporal.copy_(f.get("initial_temporal")); conv.copy_(f.get("initial_conv"));
        scratch.copy_(f.get("scratch")); conv_scratch.copy_(f.get("conv_scratch"));
        working.copy_(f.get("working")); track.copy_(f.get("track"));
        before.copy_(f.get("before")); after.copy_(f.get("after")); commit.copy_(f.get("commit"));
        reqs.copy_(f.get("reqs"));
      };
      auto check = [&](const Fixture& f) {
        check_equal(temporal, f.get("expected_temporal"), "whole temporal pool");
        check_equal(conv, f.get("expected_conv"), "whole convolution pool");
        check_equal(recording.last, f.get("last"), "last correct step");
        check_equal(recording.reqs, f.get("req_slice"), "request rows");
        TORCH_CHECK(recording.track.defined() == tracking, "tracking enabled incorrectly");
        if (tracking) check_equal(recording.track, f.get("track_steps"), "track step");
        ++comparisons;
      };
      // Metadata views alias the caller; zero rows and disabled tracking
      // must preserve the optional-field distinctions.
      auto resolved = linear.forward_state_slots(bs, track_ids);
      TORCH_CHECK(resolved.working.storage().is_alias_of(working.storage()) &&
          resolved.working.numel() == bs && resolved.track.defined() == tracking,
          "state slot metadata ownership differs from T");
      worker.update_target_mamba_state_after_verify(recording, false, {}, {}, {}, {}, 0, {});
      TORCH_CHECK(recording.calls == 0, "disabled commit called backend");
      const auto interval = cfg[7].item<std::int64_t>();
      auto run = [&] { worker.update_target_mamba_state_after_verify(recording, true,
          before, after, commit, track_ids, interval, reqs); };
      for (int version = 0; version < 3; ++version) {
        Fixture f(entry.path() / (std::to_string(version) + ".safetensors"));
        load(f); run(); check(f);
        // Explicit state slots override even an unset metadata plan.
        load(f);
        ForwardStateSlots explicit_slots{working,track,{}};
        hybrid.update_mamba_state_after_mtp_verify(recording.last, track_ids, recording.track, reqs, &explicit_slots);
        check(f);
      }
      C10_CUDA_CHECK(cudaDeviceSynchronize());
      {
        auto stream = c10::cuda::getStreamFromPool(); c10::cuda::CUDAStreamGuard sg(stream);
        load(first); run();
        at::cuda::CUDAGraph graph;
        graph.capture_begin(); run(); graph.capture_end();
        // Same capture, changed destination slots, snapshots and acceptance.
        for (int version = 0; version < 3; ++version) {
          Fixture f(entry.path() / (std::to_string(version) + ".safetensors"));
          load(f); graph.replay(); check(f);
        }
      }
      // The caller's sentinel does not supply actual destination slots.
      linear.set_forward_state_slots({working, {}, {}});
      bool rejected = false;
      try { (void)linear.forward_state_slots(bs, reqs); } catch (const c10::Error&) { rejected = true; }
      TORCH_CHECK(rejected, "missing checkpoint slots accepted");
      std::cout << entry.path().filename() << " recurrent commit exact" << std::endl;
    }
    std::cout << comparisons << " recurrent commit comparisons PASS\n";
  } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
  return 0;
}
