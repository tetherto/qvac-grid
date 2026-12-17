#include "qvac_grid/layers/rotary_embedding.h"
#include "qvac_grid/kernels/package_kernels.h"
#include "qvac_grid/kernels/tvm_ffi_call.h"
#include <cmath>
#include <stdexcept>

namespace qvac_grid {
void complex_rope_out(const PackageKernels& kernels, const at::Tensor& q,
    at::Tensor out, const at::Tensor& freqs, const at::Tensor& positions,
    std::optional<double> eps) {
  if (!q.is_cuda() || q.get_device()!=kernels.device_index() || q.dim()!=3 ||
      q.stride(2)!=1 || q.stride(1)!=q.size(2) || q.stride(0)<q.size(1)*q.size(2) ||
      out.device()!=q.device() || out.scalar_type()!=q.scalar_type() || out.sizes()!=q.sizes() ||
      out.stride(2)!=1 || out.stride(1)!=q.size(2) || out.stride(0)<q.size(1)*q.size(2) ||
      freqs.device()!=q.device() || freqs.scalar_type()!=at::kFloat || freqs.dim()!=2 ||
      !freqs.is_contiguous() || freqs.size(1)<=0 || freqs.size(1)>q.size(2) || freqs.size(1)%2 ||
      positions.device()!=q.device() || positions.dim()!=1 || positions.numel()!=q.size(0) ||
      !positions.is_contiguous() || (positions.scalar_type()!=at::kInt && positions.scalar_type()!=at::kLong) ||
      (eps && (!std::isfinite(*eps) || *eps<=0)))
    throw std::invalid_argument("invalid complex RoPE output geometry, dtype or norm epsilon");
  const std::string dtype=c10::toString(q.scalar_type());
  const KernelArtifactRecord* selected=nullptr;
  for (const auto& a:kernels.manifest().artifacts()) {
    const auto matches=[&](const char* key,const std::string& value) {
      const auto it=a.selectors.find(key);return it!=a.selectors.end() && it->second==value;
    };
    if (a.abi_kind=="tvm_ffi_safe_call" && matches("operation","complex_rope_out") &&
        matches("head_dim",std::to_string(q.size(2))) &&
        matches("rotary_dim",std::to_string(freqs.size(1))) && matches("dtype",dtype)) {
      if(selected)throw std::runtime_error("ambiguous complex RoPE package specialization");
      selected=&a;
    }
  }
  if(!selected)throw std::runtime_error("no packaged complex RoPE output kernel for "+dtype+
      " head_dim="+std::to_string(q.size(2))+" rotary_dim="+std::to_string(freqs.size(1)));
  tvm_ffi_call(kernels.tvm_function(selected->operation,eps?"norm_rope":"rope"),q.device(),
      q,out,freqs,positions,static_cast<float>(eps.value_or(0)));
}
}  // namespace qvac_grid
