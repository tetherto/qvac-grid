#pragma once

#include <ATen/ATen.h>

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace qvac_grid {

// The specialization key Triton 3.8.0 (as 3.7.1) computes for one JITFunction launch
// (binder + native_specialize_impl), built from the kernel's launch arguments.
// Packages carry no Triton cubins: on the first launch of a key, PackageKernels
// sends the kernel's name and this key to the compile sidecar
// (tools/aot/triton_compile_sidecar.py), which rebuilds Triton's specialization
// from them, compiles it with the pinned Triton and returns the cubin and its
// launch metadata; later launches with the same key reuse the loaded cubin.
//
// Arguments are added in the kernel's parameter order. Constexpr parameters
// are part of the key but not of the launch; so are integers Triton folds to
// constexpr (value 1) and None pointers.
class TritonLaunchArgs final {
 public:
  // Pointer argument: ('*<dtype>', 'D' | '' | None).
  TritonLaunchArgs& pointer(const at::Tensor& tensor, bool specialize = true,
                            bool align = true);
  // Optional pointer passed as None: ('constexpr', None).
  TritonLaunchArgs& none();
  // Integer argument: ('constexpr', 1) | ('i32'|'i64', 'D' | '' | None).
  TritonLaunchArgs& integer(std::int64_t value, bool specialize = true);
  // A parameter annotated `int` (e.g. `batch: int`): Triton keeps it a
  // runtime i32 argument and keys it ('i32', 1 | 'D' | '') instead of
  // folding the value 1 into a constexpr.
  TritonLaunchArgs& annotated_int(std::int32_t value);
  // Integer parameter annotated `tl.int32` in the kernel signature: the type
  // is fixed and a value of 1 is keyed as ('i32', 1) but still passed.
  TritonLaunchArgs& annotated_int32(std::int64_t value);
  // Python float argument: ('fp32', None).
  TritonLaunchArgs& float32(float value);
  // Python bool argument: ('u1', None).
  TritonLaunchArgs& boolean(bool value);
  // tl.constexpr parameters: ('constexpr', <Python repr>).
  TritonLaunchArgs& constexpr_int(std::int64_t value);
  TritonLaunchArgs& constexpr_float(double value);
  TritonLaunchArgs& constexpr_bool(bool value);
  TritonLaunchArgs& constexpr_none();
  TritonLaunchArgs& constexpr_string(std::string_view value);
  // A triton.language dtype passed as constexpr, e.g. "float8e4nv".
  TritonLaunchArgs& constexpr_dtype(std::string_view triton_dtype);
  // One nested Python tuple argument; each child describes one tuple item.
  TritonLaunchArgs& tuple(const std::vector<TritonLaunchArgs>& items);
  TritonLaunchArgs& constexpr_int_tuple(const std::vector<std::int64_t>& items);

  // Python repr of the argument list, e.g. "[('*bf16', 'D'), ('i32', '')]".
  [[nodiscard]] std::string signature_key() const;
  // signature_key() followed by the launch options dict repr that the kernel's
  // call site passes (e.g. "{'num_warps': 8, 'debug': False, ...}"): the
  // JITFunction key the capture recorded.
  [[nodiscard]] std::string key(std::string_view options_repr) const;
  // Kernel-parameter storage for cuLaunchKernel, excluding constexprs.
  [[nodiscard]] std::vector<void*> launch_arguments();

 private:
  struct Value {
    enum class Kind { Pointer, I32, I64, F32, U1 } kind;
    std::uint64_t bits = 0;
  };
  void add(std::string type, std::string specialization);
  struct Entry { std::string type, specialization; };
  std::vector<Entry> entries_;
  std::vector<Value> values_;
};

// Metadata-only stand-in for a launch tensor, to derive a launch's key before
// serving reaches it: the dtype, contiguous sizes and a data pointer that is
// 16-byte aligned or not are all TritonLaunchArgs reads. It views a small
// static host buffer whatever its sizes: never read or write its elements.
[[nodiscard]] at::Tensor triton_key_tensor(at::ScalarType dtype, at::IntArrayRef sizes,
                                           bool aligned = true);
// One count of each Triton integer class (1, a multiple of 16, any other)
// in [1, max_value]: a launch whose key follows a count only through its
// integer arguments takes every key it can over [1, max_value] at these.
[[nodiscard]] std::vector<std::int64_t> triton_integer_class_values(std::int64_t max_value);
// Counts in [1, max_value] reaching every (integer class, bit length) and
// (integer class, next power of two) pair a count in that range has: 1,
// each power of two and its successor, max_value and the largest multiple
// of 16 up to it. Batch-size warmup runs these sizes.
[[nodiscard]] std::vector<std::int64_t> triton_count_class_values(std::int64_t max_value);

// Python repr() of a float (float_repr_style 'short').
[[nodiscard]] std::string python_float_repr(double value);
// Triton pointer type name of a tensor dtype ("bf16", "fp8e4nv", ...).
[[nodiscard]] std::string triton_dtype_name(at::ScalarType type);

}  // namespace qvac_grid
