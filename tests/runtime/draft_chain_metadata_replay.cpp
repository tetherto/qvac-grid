#include "qvac_grid/speculative/eagle_utils.h"
#include "qvac_grid/kernels/aot_kernel_package.h"
#include "qvac_grid/kernels/package_kernels.h"
#include <ATen/cuda/CUDAGraph.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAFunctions.h>
#include <cstdlib>
#include <iostream>

using namespace qvac_grid;
namespace {
void require(bool ok) {
  if (!ok) throw std::runtime_error("draft chain metadata differs from request mapping");
}
}
int main() {
  try {
    const auto* manifest=std::getenv("QVAC_GRID_TEST_DSA_MANIFEST");
    if (!manifest) {
      std::cout << "QVAC_GRID_TEST_SKIPPED: DSA package required\n";return 77;
    }
    const c10::cuda::CUDAGuard guard(0);
    auto package=std::make_shared<AotKernelPackage>(KernelManifest::from_file(manifest),
        std::filesystem::path(manifest).parent_path());
    PackageKernels kernels(package,0);
    const auto opts=at::TensorOptions().device(at::kCUDA,0).dtype(at::kLong);
    auto table=(at::arange(5*64,opts).reshape({5,64})*7+11).to(at::kInt);
    for (auto n:{1,4,2}) for (auto steps:{1,2,4}) {
      auto slots=at::tensor({4,1,3,2},at::kLong).to(opts).narrow(0,0,n).contiguous();
      auto bases=at::tensor({0,17,31,7},at::kLong).to(opts).narrow(0,0,n).contiguous();
      auto check=[&](const std::vector<ForwardBatch>& batches) {
        require(batches.size()==static_cast<std::size_t>(steps));
        for (int s=0;s<steps;++s) {
          const auto& b=batches[s];
          require(at::equal(b.positions,bases+s));
          require(at::equal(b.seq_lens,bases.to(at::kInt)));
          require(b.seq_lens.data_ptr()==batches[0].seq_lens.data_ptr());
          require(b.req_pool_indices.data_ptr()==batches[0].req_pool_indices.data_ptr());
          require(b.out_cache_loc.is_contiguous());
          require(at::equal(b.out_cache_loc,table.index({slots,bases+s}).to(at::kLong)));
        }
      };
      check(eagle_draft_decode_batches(kernels,table,bases,slots,steps));
      // Warm compilation precedes capture. Changed request order, lengths
      // and physical placement must all remain device inputs on replay.
      auto stream=c10::cuda::getStreamFromPool(false,0);
      c10::cuda::CUDAStreamGuard stream_guard(stream);
      c10::cuda::device_synchronize();
      at::cuda::CUDAGraph graph;
      graph.capture_begin();
      auto captured=eagle_draft_decode_batches(kernels,table,bases,slots,steps);
      graph.capture_end();
      for (int repeat=0;repeat<3;++repeat) {
        slots.copy_(at::roll(slots,{1},{0}));bases.add_(1);table.add_(3);
        graph.replay();check(captured);
      }
    }
    for (auto n:{1,4,2}) for (auto width:{1,4,7}) {
      ForwardBatch verify;
      verify.forward_mode=ForwardMode::TARGET_VERIFY;verify.device=opts.device();verify.batch_size=n;
      // Non-contiguous lengths exercise the kernel's STRIDE parameter.
      auto lengths=at::tensor({0,99,17,99,31,99,7,99},at::kLong).to(opts);
      verify.seq_lens=lengths.slice(0,0,n*2,2);
      verify.req_pool_indices=at::tensor({4,1,3,2},at::kLong).to(opts).narrow(0,0,n);
      verify.positions=(verify.seq_lens.unsqueeze(1)+at::arange(width,opts)).flatten();
      verify.out_cache_loc=table.index({verify.req_pool_indices.unsqueeze(1),
          verify.positions.view({n,width})}).to(at::kLong).flatten();
      verify.input_ids=at::empty_like(verify.positions);
      verify.can_run_decode_cuda_graph=true;
      auto check=[&](const ForwardBatch& b) {
        require(b.forward_mode==ForwardMode::DRAFT_EXTEND_V2 && b.batch_size==n);
        require(b.positions.data_ptr()==verify.positions.data_ptr());
        require(b.out_cache_loc.data_ptr()==verify.out_cache_loc.data_ptr());
        require(b.req_pool_indices.data_ptr()==verify.req_pool_indices.data_ptr());
        require(at::equal(b.seq_lens,verify.seq_lens+width));
        require(at::equal(b.extend_prefix_lens,verify.seq_lens.to(at::kInt)));
        require(at::equal(b.extend_seq_lens,at::full({n},width,opts.dtype(at::kInt))));
      };
      check(eagle_draft_extend_batch(kernels,verify));
      auto stream=c10::cuda::getStreamFromPool(false,0);
      c10::cuda::CUDAStreamGuard stream_guard(stream);
      c10::cuda::device_synchronize();
      at::cuda::CUDAGraph graph;graph.capture_begin();
      auto captured=eagle_draft_extend_batch(kernels,verify);graph.capture_end();
      for (int repeat=0;repeat<3;++repeat) {
        verify.seq_lens.add_(1);verify.positions.add_(1);verify.out_cache_loc.add_(3);
        graph.replay();check(captured);
      }
    }
    std::cout << "draft chain/extend: fixed prefixes, retained verify windows and changed-input graph replay PASS\n";
    return 0;
  } catch (const std::exception& e) {std::cerr << e.what() << '\n';return 1;}
}
