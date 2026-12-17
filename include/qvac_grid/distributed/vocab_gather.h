#pragma once
#include <ATen/ATen.h>
#include <memory>
namespace qvac_grid {
class NcclGroup;
class PackageKernels;
// Generic rank-major transport with row-wise views. The factory chooses
// local/NCCL/NVLink by real plane capability and package specializations,
// never by a model name.
class VocabGather {
 public:
  virtual ~VocabGather()=default;
  virtual at::Tensor operator()(const at::Tensor&)=0;
  virtual at::Tensor gather_stacked(const at::Tensor&)=0;
  virtual bool uses_nvlink() const {return false;}
};
std::shared_ptr<VocabGather> make_vocab_gather(std::shared_ptr<NcclGroup>,const PackageKernels&,
    std::int64_t local_width,at::ScalarType dtype,bool prefer_nvlink,std::int64_t symm_rows);
}
