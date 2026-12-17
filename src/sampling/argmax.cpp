#include "qvac_grid/sampling/argmax.h"
#include "qvac_grid/kernels/tvm_ffi_call.h"
#include <tvm/ffi/optional.h>
#include <stdexcept>

namespace qvac_grid {
namespace {
bool is_argmax(const KernelArtifactRecord& a) {
  const auto it = a.selectors.find("operation");
  return a.abi_kind == "tvm_ffi_safe_call" && it != a.selectors.end() &&
         it->second == "sampling_argmax";
}
}

bool has_sampling_argmax(const PackageKernels& kernels) {
  for (const auto& a : kernels.manifest().artifacts()) if (is_argmax(a)) return true;
  return false;
}

at::Tensor sampling_argmax(const PackageKernels& kernels, const at::Tensor& x) {
  if (!x.is_cuda() || x.dim() != 2 || x.stride(1) != 1 ||
      (x.scalar_type() != at::kFloat && x.scalar_type() != at::kHalf &&
       x.scalar_type() != at::kBFloat16)) return x.argmax(-1);
  // sampling.argmax (kernels/ops/sampling/argmax_jit.py) for each logits dtype.
  const KernelArtifactRecord* selected = nullptr;
  for (const auto& a : kernels.manifest().artifacts()) {
    if (!is_argmax(a) || a.selectors.at("dtype") != c10::toString(x.scalar_type())) continue;
    if (selected) throw std::runtime_error("ambiguous packaged sampling.argmax dtype");
    selected = &a;
  }
  if (!selected)
    throw std::runtime_error(std::string("kernel package does not declare sampling.argmax for ") +
                             c10::toString(x.scalar_type()) + " logits (sampling_argmax records)");
  const auto bytes = std::stoll(selected->selectors.at("alignment_bytes"));
  if (bytes <= 0 || bytes % x.element_size())
    throw std::runtime_error("invalid sampling.argmax vector alignment in package");
  const auto vec = bytes / x.element_size();
  if (x.size(1) % vec || x.stride(0) % vec ||
      reinterpret_cast<std::uintptr_t>(x.data_ptr()) % bytes) return x.argmax(-1);
  if (x.get_device() != kernels.device_index())
    throw std::invalid_argument("sampling.argmax device does not match package device");
  auto out = at::empty({x.size(0)}, x.options().dtype(at::kLong));
  const tvm::ffi::Optional<tvm::ffi::Tensor> none;
  tvm_ffi_call(kernels.tvm_function(selected->operation, "argmax"), x.device(), x, out, none);
  return out;
}
}  // namespace qvac_grid
