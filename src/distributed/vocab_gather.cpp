#include "qvac_grid/distributed/vocab_gather.h"
#include "qvac_grid/distributed/nccl_group.h"
#include "qvac_grid/kernels/package_kernels.h"
#include "qvac_grid/distributed/symmetric_memory.h"
#include "qvac_grid/distributed/symm_workspace.h"
#if defined(QVAC_GRID_ENABLE_FLASHINFER_GDN_AOT)
#include "qvac_grid/kernels/tvm_ffi_call.h"
#endif
#include <torch/csrc/distributed/c10d/symm_mem/SymmetricMemory.hpp>
#include <iostream>
#include <string>
#include <stdexcept>
namespace qvac_grid {
namespace {
class LocalVocabGather final : public VocabGather {
 public:
  at::Tensor operator()(const at::Tensor& x) override {return x;}
  at::Tensor gather_stacked(const at::Tensor& x) override {return x;}
};
class NcclVocabGather final : public VocabGather {
 public:
  explicit NcclVocabGather(std::shared_ptr<NcclGroup> g):group_(std::move(g)){}
  at::Tensor operator()(const at::Tensor& x) override {return group_->all_gather(x);}
  at::Tensor gather_stacked(const at::Tensor& x) override {
    return group_->all_gather(x).view({x.size(0),group_->world_size(),x.size(1)}).transpose(0,1).contiguous().view({group_->world_size()*x.size(0),x.size(1)});
  }
 private:
  std::shared_ptr<NcclGroup> group_;
};
class NVLinkVocabGather final : public VocabGather {
 public:
  NVLinkVocabGather(std::shared_ptr<NcclGroup> g,const PackageKernels& k,std::int64_t width,at::ScalarType dtype,std::int64_t rows)
      :group_(std::move(g)),fallback_(group_),width_(width),dtype_(dtype),comm_(group_->custom_all_reduce()) {
    slot_bytes_ = comm_->max_push_size();
    if (comm_->uses_shared_workspace()) {
      lease_ = comm_->request_workspace("vocab_gather", rows > 0);
      register_ = reinterpret_cast<void*>(k.tvm_function("communicator", "register_communicator"));
      config_ = comm_->layout().config;
    }
    const auto type=dtype==at::kFloat?"float32":dtype==at::kBFloat16?"bfloat16":dtype==at::kHalf?"float16":"unsupported";
    for(const auto& record:k.package()->manifest().artifacts()) {
      auto match=[&](const char* key,const std::string& val){auto i=record.selectors.find(key);return i!=record.selectors.end()&&i->second==val;};
      if(!match("dtype",type))continue;
      if(match("operation_family","nvlink_all_gather_push") && match("world_size",std::to_string(group_->world_size()))) {
        if(push_)throw std::runtime_error("ambiguous NVLink push specialization");push_=reinterpret_cast<void*>(k.tvm_function(record.operation,"all_gather"));
      }
      if(match("operation_family","nvlink_all_gather_pull") && match("num_unroll","4")) {
        if(pull_)throw std::runtime_error("ambiguous NVLink pull specialization");pull_=reinterpret_cast<void*>(k.tvm_function(record.operation,"all_gather"));
      }
    }
    if(!push_ || (rows>0 && (lease_ || comm_->has_pull_plane()) && !pull_))throw std::runtime_error("package lacks pinned NVLink vocabulary-gather push/pull specialization for dtype/world size");
    if(rows>0 && (lease_ || comm_->has_pull_plane())) {
      symmetric_=group_->symmetric_memory();allocation_=symmetric_->empty({group_->world_size()*rows,width},dtype);
      multicast_output_=reinterpret_cast<std::int64_t>(allocation_.handle->get_multicast_ptr());
      if(!multicast_output_){allocation_={};if(group_->rank()==0)std::cerr<<"NVLink vocab gather: no output multicast alias; pull path off\n";}
    }
    if(group_->rank()==0)std::cerr<<"NVLinkVocabGather(multicast="<<(comm_->has_multicast()?"True":"False")<<"): push_slot="<<comm_->max_push_size()<<" pull_rows="<<(allocation_.tensor.defined()?allocation_.tensor.size(0):0)<<'\n';
  }
  bool uses_nvlink() const override {return true;}
  at::Tensor operator()(const at::Tensor& x) override {
    validate(x);if(x.size(1)!=width_)throw std::invalid_argument("vocabulary gather local width changed");
    if(x.nbytes()<=static_cast<std::uint64_t>(slot_bytes_))return unstack(push(x));
    if(allocation_.tensor.defined() && group_->world_size()*x.size(0)<=allocation_.tensor.size(0)) {
      auto output=allocation_.tensor.narrow(0,0,group_->world_size()*x.size(0));
      if (lease_) {
#if defined(QVAC_GRID_ENABLE_FLASHINFER_GDN_AOT)
        (void)tvm_ffi_call(reinterpret_cast<TVMFFISafeCallType>(pull_), x.device(),
            communicator(), OwnedTensor{x}, OwnedTensor{output}, nullptr,
            multicast_output_, std::int64_t{0});
#else
        throw std::runtime_error("NVLink gather requires TVM FFI support");
#endif
      } else comm_->all_gather_pull(pull_,x,output,multicast_output_);
      auto full=unstack(output);
      return full.data_ptr()==output.data_ptr()?full.clone():full;
    }
    return fallback_(x);
  }
  at::Tensor gather_stacked(const at::Tensor& x) override {
    validate(x);
    if(x.is_contiguous() && x.size(1)*x.element_size()%16==0 && x.nbytes()<=static_cast<std::uint64_t>(slot_bytes_))return push(x);
    return fallback_.gather_stacked(x);
  }
 private:
  void validate(const at::Tensor& x) const {
    if(!x.is_cuda() || x.get_device()!=group_->devices().front() || x.scalar_type()!=dtype_ || x.dim()!=2)
      throw std::invalid_argument("invalid NVLink vocabulary-gather input device/dtype/shape");
  }
  at::Tensor push(const at::Tensor& x) {
    auto output=at::empty({group_->world_size()*x.size(0),x.size(1)},x.options());
    if (lease_) {
#if defined(QVAC_GRID_ENABLE_FLASHINFER_GDN_AOT)
      (void)tvm_ffi_call(reinterpret_cast<TVMFFISafeCallType>(push_), x.device(),
          communicator(), OwnedTensor{x}, OwnedTensor{output}, nullptr);
#else
      throw std::runtime_error("NVLink gather requires TVM FFI support");
#endif
    } else comm_->all_gather_push(push_,x,output);
    return output;
  }
  const tvm::ffi::ObjectRef& communicator() {
    return lease_->workspace->communicator(register_, config_.num_push_blocks, config_.num_pull_blocks);
  }
  at::Tensor unstack(const at::Tensor& x) const {
    const auto rows=x.size(0)/group_->world_size();
    return rows==1?x.view({1,group_->world_size()*x.size(1)}):x.view({group_->world_size(),rows,x.size(1)}).transpose(0,1).reshape({rows,group_->world_size()*x.size(1)});
  }
  std::shared_ptr<NcclGroup> group_;
  NcclVocabGather fallback_;
  std::int64_t width_;at::ScalarType dtype_;CustomAllReduceV2* comm_;
  std::int64_t slot_bytes_ = 0;
  std::optional<WorkspaceLease> lease_;
  CustomAllReduceV2Config config_;
  void* register_ = nullptr;
  std::shared_ptr<SymmetricMemoryGroup> symmetric_;
  SymmetricMemoryGroup::Allocation allocation_;
  std::int64_t multicast_output_{};void* push_{};void* pull_{};
};
}
namespace {
bool has_nvlink_push(const PackageKernels& kernels,std::int64_t world_size,at::ScalarType dtype) {
  const std::string type=dtype==at::kFloat?"float32":dtype==at::kBFloat16?"bfloat16":"float16";
  for(const auto& record:kernels.manifest().artifacts()) {
    const auto& s=record.selectors;
    const auto is=[&](const char* key,const std::string& value){const auto i=s.find(key);return i!=s.end() && i->second==value;};
    if(is("operation_family","nvlink_all_gather_push") && is("world_size",std::to_string(world_size)) && is("dtype",type))return true;
  }
  return false;
}
}
std::shared_ptr<VocabGather> make_vocab_gather(std::shared_ptr<NcclGroup> group,const PackageKernels& kernels,
    std::int64_t width,at::ScalarType dtype,bool prefer,std::int64_t rows) {
  if(!group || group->world_size()==1)return std::make_shared<LocalVocabGather>();
  auto* plane=group->custom_all_reduce();
  const auto bytes=c10::elementSize(dtype);
  if(!prefer || !plane || width<=0 || width*bytes%16 || !group->process_rank_mode())return std::make_shared<NcclVocabGather>(std::move(group));
  // Below 8 ranks the push path needs no multicast, only the package's push module.
  if(!plane->has_multicast()) {
    if(group->world_size()>=8 || !has_nvlink_push(kernels,group->world_size(),dtype))
      return std::make_shared<NcclVocabGather>(std::move(group));
    rows=0;
  }
  return std::make_shared<NVLinkVocabGather>(std::move(group),kernels,width,dtype,rows);
}
}
