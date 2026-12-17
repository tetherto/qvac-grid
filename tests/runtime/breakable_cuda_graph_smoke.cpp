#include "qvac_grid/model_executor/breakable_cuda_graph.h"
#include <ATen/cuda/CUDAEvent.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cstdint>
#include <iostream>
#include <torch/torch.h>

int main(int argc, char **argv) {
  try {
    const int count = argc > 1 ? std::stoi(argv[1]) : 1;
    if (count <= 0)
      throw std::invalid_argument("positive device count required");
    if (torch::cuda::device_count() < static_cast<std::size_t>(count)) {
      std::cout << "QVAC_GRID_TEST_SKIPPED: insufficient CUDA devices\n";
      return 0;
    }
    std::vector<int> devices;
    for (int i = 0; i < count; ++i)
      devices.push_back(i);
    using Graph = qvac_grid::BreakableCudaGraph;
    // Captured DP offsets can live outside the graph allocator. Replacing
    // the live batch must not release them or substitute a replay's owner.
    {
      std::vector<std::weak_ptr<Graph::Tensors>> owners;
      {
        Graph retained_inputs(devices);
        for (int rows : {32, 16}) {
          auto metadata = std::make_shared<Graph::Tensors>();
          Graph::Tensors inputs;
          for (int device : devices) {
            auto options = at::TensorOptions().device(at::kCUDA, device).dtype(at::kFloat);
            metadata->push_back(at::full({1}, rows, options));
            inputs.push_back(at::ones({rows}, options));
          }
          owners.push_back(metadata);
          auto out = retained_inputs.run(inputs, [&](const auto& in) {
            Graph::Tensors result;
            for (std::size_t i = 0; i < in.size(); ++i)
              result.push_back(in[i] + metadata->at(i));
            return result;
          }, {}, true, metadata);
          metadata.reset();
          if (owners.back().expired())
            throw std::runtime_error("capture-only input owner was released");
        }
        for (int rows : {32, 16, 32}) {
          Graph::Tensors inputs, churn;
          for (int device : devices) {
            auto options = at::TensorOptions().device(at::kCUDA, device).dtype(at::kFloat);
            inputs.push_back(at::ones({rows}, options));
            for (int i = 0; i < 32; ++i) churn.push_back(at::full({1}, -99, options));
          }
          auto out = retained_inputs.run(inputs, [](const auto&) -> Graph::Tensors {
            throw std::runtime_error("replay unexpectedly recaptured inputs");
          }, {}, false);
          for (const auto& tensor : out)
            if (!at::equal(tensor, at::full_like(tensor, rows + 1)))
              throw std::runtime_error("capture-only input changed during allocator churn");
        }
      }
      for (const auto& owner : owners)
        if (!owner.expired()) throw std::runtime_error("graph destruction leaked capture inputs");
    }
    // Largest-first prefill buckets must reuse input storage, including the
    // MTP hidden-state side channel. Otherwise long eager breaks can OOM
    // after startup despite each captured shape fitting independently.
    {
      Graph shared_inputs(devices);
      std::vector<void *> addresses(devices.size(), nullptr);
      const auto work = [&](const Graph::Tensors &in) {
        Graph::Tensors out;
        for (std::size_t i = 0; i < in.size(); ++i) {
          if (addresses[i] && addresses[i] != in[i].data_ptr())
            throw std::runtime_error("prefill buckets retained separate inputs");
          addresses[i] = in[i].data_ptr();
          out.push_back(in[i] * 3);
        }
        return out;
      };
      Graph::Tensors retained;
      for (int rows : {64, 32, 16, 64, 16, 32}) {
        Graph::Tensors inputs;
        for (int device : devices)
          inputs.push_back(at::full({rows, 8}, rows, at::TensorOptions()
              .device(at::kCUDA, device).dtype(at::kFloat)));
        auto outputs = shared_inputs.run(inputs, work);
        for (std::size_t i = 0; i < inputs.size(); ++i) {
          if (!at::equal(outputs[i], inputs[i] * 3))
            throw std::runtime_error("shared prefill input replay is stale");
          if (!retained.empty() && !at::equal(retained[i], at::full_like(retained[i], 192)))
            throw std::runtime_error("shared inputs corrupted retained output");
        }
        if (retained.empty()) retained = std::move(outputs);
      }
    }
    // Eager warmup may leave large, wholly unused ordinary allocator
    // segments. cudaGraphInstantiate cannot reclaim those on OOM. Check
    // reclamation without exhausting the GPU, and replay a live graph after
    // another shape has released cache to protect graph-pool ownership.
    {
      Graph cache_graph(devices);
      Graph::Tensors inputs;
      for (int device : devices)
        inputs.push_back(at::ones({32}, at::TensorOptions()
                                           .device(at::kCUDA, device)
                                           .dtype(at::kFloat)));
      int calls = 0;
      std::vector<void *> warmup_addresses(devices.size());
      const auto work = [&](const Graph::Tensors &in) {
        if (++calls <= 2) {
          for (std::size_t i = 0; i < devices.size(); ++i) {
            auto scratch = at::empty({32 * 1024 * 1024},
                                     in[i].options().dtype(at::kByte));
            warmup_addresses[i] = scratch.data_ptr();
          }
        } else {
          const auto snapshot =
              c10::cuda::CUDACachingAllocator::snapshot({0, 0}, false);
          for (const auto &segment : snapshot.segments) {
            if (segment.owner_private_pool_id != c10::MempoolId_t{0, 0})
              continue;
            for (std::size_t i = 0; i < devices.size(); ++i) {
              const auto address = reinterpret_cast<std::uintptr_t>(warmup_addresses[i]);
              if (segment.device == devices[i] && address >= segment.address &&
                  address - segment.address < segment.total_size)
                throw std::runtime_error("capture retained unused warmup cache");
            }
          }
        }
        Graph::Tensors out;
        for (const auto &x : in) out.push_back(x * 2);
        return out;
      };
      (void)cache_graph.run(inputs, work);
      calls = 0;
      Graph::Tensors smaller;
      for (const auto &x : inputs) smaller.push_back(x.narrow(0, 0, 16));
      (void)cache_graph.run(smaller, work);
      auto replay = cache_graph.run(inputs, work);
      for (std::size_t i = 0; i < inputs.size(); ++i)
        if (!at::equal(replay[i], inputs[i] * 2))
          throw std::runtime_error("warmup reclamation invalidated a live graph");
    }
    Graph graph(devices);
    int metadata = 0, dense_calls = 0, eager_calls = 0;
    const auto work = [&](const Graph::Tensors &in) {
      ++dense_calls;
      Graph::Tensors dense;
      for (const auto &x : in) {
        const c10::cuda::CUDAGuard guard(x.device());
        dense.push_back(x * 2);
      }
      auto middle = Graph::eager(dense, [&](const auto &xs) {
        ++eager_calls;
        Graph::Tensors out;
        for (const auto &x : xs) {
          const c10::cuda::CUDAGuard guard(x.device());
          out.push_back(x + metadata);
        }
        return out;
      });
      for (auto &x : middle) {
        const c10::cuda::CUDAGuard guard(x.device());
        x = x * 3;
      }
      return middle;
    };
    Graph::Tensors retained, expected_retained;
    for (int repeat = 0; repeat < 40; ++repeat) {
      metadata = repeat + 7;
      // Grow and shrink, revisit shapes, and use non-contiguous inputs.
      const int width = 16 * (1 + repeat % 7);
      Graph::Tensors inputs;
      for (int device : devices) {
        const c10::cuda::CUDAGuard guard(device);
        auto x =
            at::arange(
                8 * width,
                at::TensorOptions().device(at::kCUDA, device).dtype(at::kFloat))
                .view({8, width});
        if (repeat % 2)
          x = x.t().contiguous().t();
        inputs.push_back(x + repeat);
      }
      const int before = dense_calls, eager_before = eager_calls;
      auto result = graph.run(inputs, work);
      if (repeat >= 7 &&
          (dense_calls != before || eager_calls != eager_before + 1))
        throw std::runtime_error(
            "replay ran dense host work or skipped the eager break");
      for (std::size_t i = 0; i < inputs.size(); ++i) {
        const c10::cuda::CUDAGuard guard(devices[i]);
        if (!at::equal(result[i], (inputs[i] * 2 + metadata) * 3))
          throw std::runtime_error("breakable replay differs from eager");
        if (!retained.empty() && !at::equal(retained[i], expected_retained[i]))
          throw std::runtime_error("capture/replay corrupted retained output");
      }
      if (retained.empty()) {
        retained = result;
        for (const auto &x : result)
          expected_retained.push_back(x.clone());
      }
    }
    // Fail while recording (not during either warmup), then reuse the owner.
    Graph failing(devices);
    int attempts = 0;
    bool rejected = false;
    try {
      (void)failing.run(retained, [&](const auto &in) {
        auto out = work(in);
        if (++attempts == 3)
          throw std::runtime_error("injected capture failure");
        return out;
      });
    } catch (const std::exception &error) {
      if (std::string(error.what()) != "injected capture failure")
        throw;
      rejected = true;
    }
    if (!rejected || Graph::active() || qvac_grid::get_is_capture_mode())
      throw std::runtime_error("failed capture leaked active state");
    auto recovered = failing.run(retained, work);
    for (std::size_t i = 0; i < retained.size(); ++i)
      if (!at::equal(recovered[i], (retained[i] * 2 + metadata) * 3))
        throw std::runtime_error("failed capture poisoned retry");
    // Fail inside a captured segment while a forked alternate stream is
    // current (a non-RAII stream switch, unjoined): the capture must still
    // end, leaving no stream capturing, and the owner must recover.
    {
      Graph forked(devices);
      std::vector<c10::cuda::CUDAStream> alternates;
      for (int device : devices)
        alternates.push_back(c10::cuda::getStreamFromPool(false, device));
      std::vector<at::cuda::CUDAEvent> forks(devices.size());
      int forked_attempts = 0;
      bool forked_rejected = false;
      try {
        (void)forked.run(retained, [&](const Graph::Tensors &in) {
          auto out = work(in);
          if (++forked_attempts == 3) {
            for (std::size_t i = 0; i < devices.size(); ++i) {
              const c10::cuda::CUDAGuard guard(devices[i]);
              auto main = c10::cuda::getCurrentCUDAStream(devices[i]);
              forks[i].record(main);
              forks[i].block(alternates[i]);
              c10::cuda::setCurrentCUDAStream(alternates[i]);
              (void)(out[i] * 2);
            }
            throw std::runtime_error("injected forked capture failure");
          }
          return out;
        });
      } catch (const std::exception &error) {
        if (std::string(error.what()) != "injected forked capture failure")
          throw;
        forked_rejected = true;
      }
      for (std::size_t i = 0; i < devices.size(); ++i) {
        const c10::cuda::CUDAGuard guard(devices[i]);
        for (const auto &stream :
             {c10::cuda::getCurrentCUDAStream(devices[i]), alternates[i],
              c10::cuda::getDefaultCUDAStream(devices[i])}) {
          cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
          if (cudaStreamIsCapturing(stream.stream(), &status) != cudaSuccess ||
              status != cudaStreamCaptureStatusNone)
            throw std::runtime_error("failed forked capture left a stream capturing");
        }
        c10::cuda::setCurrentCUDAStream(c10::cuda::getDefaultCUDAStream(devices[i]));
      }
      if (!forked_rejected || Graph::active())
        throw std::runtime_error("failed forked capture leaked active state");
      auto again = forked.run(retained, work);
      for (std::size_t i = 0; i < retained.size(); ++i)
        if (!at::equal(again[i], (retained[i] * 2 + metadata) * 3))
          throw std::runtime_error("failed forked capture poisoned retry");
    }
    // Keep a graph-allocated residual live across two eager breaks, as a
    // decoder layer does. Registration must finish before the first replay.
    Graph residual_graph(devices);
    bool registered = false;
    const auto residual_work = [&](const Graph::Tensors &in) {
      Graph::Tensors residual;
      for (const auto &x : in)
        residual.push_back(x * 5);
      const auto core = [&](const Graph::Tensors &xs) {
        if (!Graph::active() && !registered)
          throw std::runtime_error("replay preceded capture registration");
        Graph::Tensors out;
        for (const auto &x : xs)
          out.push_back(x + metadata);
        return out;
      };
      Graph::Tensors out, into_inputs = residual;
      for (const auto &x : residual)
        out.push_back(at::empty_like(x));
      into_inputs.insert(into_inputs.end(), out.begin(), out.end());
      (void)Graph::eager(into_inputs, [&](const Graph::Tensors &xs) {
        if (!Graph::active() && !registered)
          throw std::runtime_error("in-place replay preceded registration");
        for (std::size_t i = 0; i < devices.size(); ++i)
          xs[i + devices.size()].copy_(xs[i] + metadata);
        return Graph::Tensors{};
      });
      for (auto &x : out)
        x = x * 2;
      out = Graph::eager(out, core);
      for (std::size_t i = 0; i < out.size(); ++i)
        out[i] = out[i] + residual[i];
      return out;
    };
    for (int repeat = 0; repeat < 12; ++repeat) {
      metadata = repeat + 3;
      Graph::Tensors inputs;
      for (const auto &x : retained)
        inputs.push_back(x.narrow(0, 0, 1 + repeat % 4).clone());
      auto out =
          residual_graph.run(inputs, residual_work, [&](const auto &capture) {
            registered = false;
            capture();
            registered = true;
          });
      for (std::size_t i = 0; i < inputs.size(); ++i)
        if (!at::equal(out[i], inputs[i] * 15 + metadata * 3))
          throw std::runtime_error(
              "residual across graph breaks was corrupted");
    }
    // A deferred in-place callback is recorded without running its body.
    // Warmup and every replay still execute the stateful body.
    Graph stub_graph(devices);
    int real_calls = 0;
    const auto stub_work = [&](const Graph::Tensors& in) {
      Graph::Tensors out;
      for (const auto& x : in) out.push_back(at::empty_like(x));
      auto args = in;
      args.insert(args.end(), out.begin(), out.end());
      (void)Graph::eager(args, [&](const auto& xs) {
        ++real_calls;
        for (std::size_t i = 0; i < devices.size(); ++i)
          xs[i + devices.size()].copy_(xs[i] + metadata);
        return Graph::Tensors{};
      }, /*defer_to_replay=*/true);
      for (auto& x : out) x = x * 3;
      return out;
    };
    for (int repeat = 0; repeat < 3; ++repeat) {
      metadata = repeat + 31;
      auto out = stub_graph.run(retained, stub_work);
      if (real_calls != repeat + 3)
        throw std::runtime_error("deferred callback ran while recording or skipped warmup/replay");
      for (std::size_t i = 0; i < out.size(); ++i)
        if (!at::equal(out[i], (retained[i] + metadata) * 3))
          throw std::runtime_error("deferred callback failed to write live replay output");
    }
    std::cout << "breakable_cuda_graph=pass devices=" << count
              << " shape_reuse_metadata_lifetime_failure=pass\n";
    return 0;
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
