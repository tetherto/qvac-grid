#include "qvac_grid/layers/attention/kv_indices.h"
#include "qvac_grid/model_executor/multi_device_cuda_graph.h"
#include <c10/cuda/CUDAGuard.h>
#include <iostream>

int main(int argc, char** argv) {
  if (argc != 2) return 2;
  try {
    const std::filesystem::path manifest(argv[1]);
    auto package = std::make_shared<qvac_grid::AotKernelPackage>(
        qvac_grid::KernelManifest::from_file(manifest), manifest.parent_path());
    qvac_grid::PackageKernels kernels(package, 0);
    const c10::cuda::CUDAGuard guard(0);
    const auto options = at::TensorOptions().device(at::kCUDA, 0).dtype(at::kInt);
    auto table = at::arange(8 * 2048, options).reshape({8, 2048}) * 3;
    table[0].zero_();
    const std::vector<std::int64_t> rows{3, 0, 7, 3, 1};
    const std::vector<std::int32_t> lens{513, 1, 0, 1025, 7};
    const std::vector<std::int32_t> starts{17, 0, 0, 100, 13};
    auto requests = at::tensor(rows, at::kLong).to(options.device());
    auto lengths = at::tensor(lens, at::kInt).to(options.device());
    auto offsets = at::tensor(starts, at::kInt).to(options.device());
    auto indptr = at::empty({6}, options);
    for (auto dtype : {at::kInt, at::kLong}) {
      for (bool with_starts : {false, true}) {
        auto indices = at::full({1546 + 19}, -99, options.dtype(dtype));
        auto run = [&] {
          qvac_grid::create_kv_indptr(lengths, indptr);
          qvac_grid::create_flashinfer_kv_indices(kernels, table, requests,
              lengths, indptr, indices, with_starts ? offsets : at::Tensor{});
          return indices;
        };
        // Warm every specialization before capture. Then mutate the request
        // table: replay must read its current contents rather than host indices.
        run();
        qvac_grid::MultiDeviceCudaGraph graph({0});
        graph.capture(run, true);
        for (int delta : {0, 11}) {
          table.add_(delta);
          graph.replay(); graph.synchronize();
          std::vector<at::Tensor> expected;
          auto host = table.cpu();
          for (std::size_t row = 0; row < rows.size(); ++row)
            expected.push_back(host[rows[row]].narrow(0, with_starts ? starts[row] : 0, lens[row]));
          auto reference = at::cat(expected).to(dtype);
          if (!at::equal(indices.narrow(0, 0, reference.numel()).cpu(), reference) ||
              !indices.narrow(0, reference.numel(), indices.numel() - reference.numel())
                   .eq(-99).all().item<bool>())
            throw std::runtime_error("KV indices differ or overwrite the inactive tail");
          if (!at::equal(indptr.cpu(), at::tensor(std::vector<std::int32_t>{0,513,514,514,1539,1546}, at::kInt)))
            throw std::runtime_error("KV cumulative lengths differ");
        }
      }
    }
    for (auto page_size : {1, 16, 64, 256}) {
      auto actual = qvac_grid::create_flashattention_page_table(table, requests, 1025, page_size);
      auto reference = at::floor_divide(table.cpu().slice(1, 0, 1025, page_size)
          .index_select(0, at::tensor(rows, at::kLong)), page_size);
      if (!at::equal(actual.cpu(), reference)) throw std::runtime_error("FA3 page table differs");
    }
    // Shared cached prefixes: eight logical histories exceed a 1024-token
    // physical pool while referencing only 130 distinct positions. Capture
    // once, then cross the former pool+batch+1 bound during graph replay.
    auto shared = at::arange(1024, options).repeat({8, 1});
    auto shared_rows = at::arange(8, options.dtype(at::kLong));
    auto shared_lengths = at::full({8}, 129, options);
    auto shared_indptr = at::empty({9}, options);
    for (auto dtype : {at::kInt, at::kLong}) {
      auto shared_indices = at::full(
          {qvac_grid::cuda_graph_kv_indices_capacity(8, 1024)}, -99,
          options.dtype(dtype));
      auto gather = [&] {
        qvac_grid::create_kv_indptr(shared_lengths, shared_indptr);
        qvac_grid::create_flashinfer_kv_indices(kernels, shared, shared_rows,
            shared_lengths, shared_indptr, shared_indices);
        return shared_indices;
      };
      gather();
      qvac_grid::MultiDeviceCudaGraph graph({0});
      graph.capture(gather, true);
      for (auto length : {129, 130, 1024}) {
        shared_lengths.fill_(length);
        graph.replay(); graph.synchronize();
        const auto expected = at::arange(length, options.dtype(dtype)).repeat({8});
        if (!at::equal(shared_indices.narrow(0, 0, expected.numel()), expected) ||
            shared_indptr[-1].item<std::int32_t>() != expected.numel())
          throw std::runtime_error("shared-prefix graph KV indices differ");
      }
    }
    // Long rows on a table at least 32768 wide take the token-block launch
    // (kv_index_token_blocks). Capture with the blocks of a short bound, then
    // replay with rows longer than the captured bound, and compare against
    // the one-program launch for every length.
    {
      const std::int64_t width = 40960;
      auto wide = (at::arange(4 * width, options).reshape({4, width}) * 7).contiguous();
      const std::vector<std::int64_t> wide_rows{2, 0, 3};
      auto wide_requests = at::tensor(wide_rows, at::kLong).to(options.device());
      auto wide_starts = at::tensor(std::vector<std::int32_t>{500, 0, 7}, at::kInt).to(options.device());
      auto wide_lengths = at::empty({3}, options);
      auto wide_indptr = at::empty({4}, options);
      const auto capacity = 3 * width;
      for (auto dtype : {at::kInt, at::kLong}) {
        for (bool with_starts : {false, true}) {
          auto blocked = at::full({capacity}, -99, options.dtype(dtype));
          auto serial = at::full({capacity}, -99, options.dtype(dtype));
          const auto starts = with_starts ? wide_starts : at::Tensor{};
          auto gather = [&](const at::Tensor& out, std::int64_t bound) {
            qvac_grid::create_kv_indptr(wide_lengths, wide_indptr);
            qvac_grid::create_flashinfer_kv_indices(kernels, wide, wide_requests,
                wide_lengths, wide_indptr, out, starts, bound);
            return out;
          };
          if (qvac_grid::kv_index_token_blocks(width, 20000, 3) < 2)
            throw std::runtime_error("wide table no longer exercises the token-block launch");
          wide_lengths.copy_(at::tensor(std::vector<std::int32_t>{1, 1, 1}, at::kInt));
          gather(blocked, 20000);
          qvac_grid::MultiDeviceCudaGraph graph({0});
          graph.capture([&] { return gather(blocked, 20000); }, true);
          for (const auto& lens : std::vector<std::vector<std::int32_t>>{
                   {9000, 1, 33}, {20000, 8191, 8193}, {40000, 40960, 40000}}) {
            wide_lengths.copy_(at::tensor(lens, at::kInt));
            wide.add_(1);
            blocked.fill_(-99); serial.fill_(-99);
            graph.replay(); graph.synchronize();
            gather(serial, 1);
            const auto host = wide.cpu();
            const std::vector<std::int64_t> offsets{500, 0, 7};
            std::vector<at::Tensor> expected;
            for (std::size_t row = 0; row < wide_rows.size(); ++row)
              expected.push_back(host[wide_rows[row]].narrow(0, with_starts ? offsets[row] : 0, lens[row]));
            const auto reference = at::cat(expected).to(dtype);
            const auto n = reference.numel();
            if (!at::equal(blocked.narrow(0, 0, n).cpu(), reference) ||
                !at::equal(serial.narrow(0, 0, n).cpu(), reference) ||
                !blocked.narrow(0, n, capacity - n).eq(-99).all().item<bool>())
              throw std::runtime_error("token-block KV indices differ from the 1D gather");
          }
        }
      }
    }
    std::cout << "status=pass: GPU CSR, offset gathers, padded/repeated rows, graph replay, "
                 "token-block gathers and FA3 pages\n";
    return 0;
  } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
