// Checks TritonLaunchArgs against Triton's native_specialize_impl (vectors
// recorded with 3.7.1 on GB10, which 3.8.0 reproduces) and a key captured from SGLang.
#include "qvac_grid/kernels/triton_specialization.h"

#include <iostream>
#include <string>

namespace {

int failures = 0;

void expect_eq(const std::string& got, const std::string& want,
               const std::string& what) {
  if (got != want) {
    std::cerr << "triton_specialization_smoke: FAIL " << what << "\n  got  "
              << got << "\n  want " << want << '\n';
    ++failures;
  }
}

std::string one_int(std::int64_t value, bool specialize = true) {
  return qvac_grid::TritonLaunchArgs().integer(value, specialize).signature_key();
}

}  // namespace

int main() {
  {
    using qvac_grid::TritonLaunchArgs;
    TritonLaunchArgs args;
    args.tuple({TritonLaunchArgs{}.none()})
        .tuple({TritonLaunchArgs{}.tuple({TritonLaunchArgs{}.integer(3),
                                          TritonLaunchArgs{}.integer(1),
                                          TritonLaunchArgs{}.integer(4294967296LL)})});
    expect_eq(args.signature_key(),
      "[(('constexpr',), (None,)), ((('i32', 'constexpr', 'i64'),), (('', 1, 'D'),))]",
      "nested tuple specialization");
    const auto values = args.launch_arguments();
    if (values.size() != 2 || *static_cast<std::int32_t*>(values[0]) != 3 ||
        *static_cast<std::int64_t*>(values[1]) != 4294967296LL) ++failures;
    expect_eq(TritonLaunchArgs{}.tuple({}).signature_key(),
              "[((), ())]", "empty tuple");
  }
  // native_specialize_impl(BaseBackend, int, False, specialize, True).
  expect_eq(one_int(0), "[('i32', 'D')]", "int 0");
  expect_eq(one_int(1), "[('constexpr', 1)]", "int 1");
  expect_eq(one_int(1, false), "[('i32', None)]", "int 1 unspecialized");
  expect_eq(one_int(2), "[('i32', '')]", "int 2");
  expect_eq(one_int(16), "[('i32', 'D')]", "int 16");
  expect_eq(one_int(-16), "[('i32', 'D')]", "int -16");
  expect_eq(one_int(-1), "[('i32', '')]", "int -1");
  expect_eq(one_int(2147483647), "[('i32', '')]", "int 2^31-1");
  expect_eq(one_int(2147483648LL), "[('i64', 'D')]", "int 2^31");
  expect_eq(one_int(-2147483648LL), "[('i32', 'D')]", "int -2^31");
  expect_eq(one_int(-2147483649LL), "[('i64', '')]", "int -2^31-1");
  expect_eq(one_int(9223372036854775807LL), "[('i64', '')]", "int 2^63-1");
  // Parameters annotated `int` stay runtime arguments (causal_conv1d_update's batch).
  expect_eq(qvac_grid::TritonLaunchArgs().annotated_int(1).signature_key(), "[('i32', 1)]",
            "annotated int 1");
  expect_eq(qvac_grid::TritonLaunchArgs().annotated_int(32).signature_key(), "[('i32', 'D')]",
            "annotated int 32");
  expect_eq(qvac_grid::TritonLaunchArgs().annotated_int(3).signature_key(), "[('i32', '')]",
            "annotated int 3");
  expect_eq(qvac_grid::TritonLaunchArgs().float32(1e-6f).signature_key(),
            "[('fp32', None)]", "float");
  expect_eq(qvac_grid::TritonLaunchArgs().boolean(true).signature_key(),
            "[('u1', None)]", "bool");
  expect_eq(qvac_grid::TritonLaunchArgs().none().signature_key(),
            "[('constexpr', None)]", "None");

  const auto bf16 = at::empty({64}, at::kBFloat16);
  expect_eq(qvac_grid::TritonLaunchArgs().pointer(bf16).signature_key(),
            "[('*bf16', 'D')]", "aligned bf16");
  expect_eq(qvac_grid::TritonLaunchArgs().pointer(bf16.narrow(0, 1, 63)).signature_key(),
            "[('*bf16', '')]", "offset bf16");
  expect_eq(qvac_grid::TritonLaunchArgs().pointer(bf16, true, false).signature_key(),
            "[('*bf16', '')]", "bf16 without alignment specialization");
  expect_eq(qvac_grid::TritonLaunchArgs().pointer(bf16, false).signature_key(),
            "[('*bf16', None)]", "unspecialized bf16");
  expect_eq(qvac_grid::TritonLaunchArgs()
                .pointer(at::empty({64}, at::kFloat8_e4m3fn))
                .pointer(at::empty({64}, at::kBool))
                .signature_key(),
            "[('*fp8e4nv', 'D'), ('*u1', 'D')]", "fp8 and bool pointers");

  // Python repr of constexpr floats.
  expect_eq(qvac_grid::python_float_repr(1e-6), "1e-06", "repr 1e-6");
  expect_eq(qvac_grid::python_float_repr(20.0), "20.0", "repr 20.0");
  expect_eq(qvac_grid::python_float_repr(0.5), "0.5", "repr 0.5");
  expect_eq(qvac_grid::python_float_repr(100000.0), "100000.0", "repr 1e5");
  expect_eq(qvac_grid::python_float_repr(1e16), "1e+16", "repr 1e16");
  expect_eq(qvac_grid::python_float_repr(0.0001), "0.0001", "repr 1e-4");
  expect_eq(qvac_grid::python_float_repr(0.08838834764831845), "0.08838834764831845",
            "repr 1/sqrt(128)");

  // Key Triton computes for a launch of create_flashinfer_kv_indices_triton.
  const auto i32 = at::empty({64}, at::kInt);
  const auto i64 = at::empty({64}, at::kLong);
  qvac_grid::TritonLaunchArgs kv;
  kv.pointer(i32).pointer(i64).pointer(i64).pointer(i32).none().pointer(i32)
      .integer(7).constexpr_int(1).constexpr_bool(false);
  expect_eq(kv.key("{'debug': False, 'instrumentation_mode': ''}"),
            "[('*i32', 'D'), ('*i64', 'D'), ('*i64', 'D'), ('*i32', 'D'), "
            "('constexpr', None), ('*i32', 'D'), ('i32', ''), ('constexpr', 1), "
            "('constexpr', False)]{'debug': False, 'instrumentation_mode': ''}",
            "create_flashinfer_kv_indices_triton key");
  if (kv.launch_arguments().size() != 6)
    expect_eq(std::to_string(kv.launch_arguments().size()), "6", "launch args");

  // Triton's tuple binder nests type/attribute trees and flattens only the
  // non-constexpr leaves into the CUDA parameter list (small_copy strides).
  using Args = qvac_grid::TritonLaunchArgs;
  Args nested;
  nested.tuple({Args().tuple({Args().integer(0), Args().integer(1)}),
                Args().tuple({Args().integer(16), Args().integer(2)})})
      .constexpr_int_tuple({64, 32});
  expect_eq(nested.signature_key(),
      "[((('i32', 'constexpr'), ('i32', 'i32')), (('D', 1), ('D', ''))), ('constexpr', (64, 32))]",
      "nested tuple signature");
  expect_eq(std::to_string(nested.launch_arguments().size()), "3", "tuple runtime leaves");
  expect_eq(Args().tuple({Args().integer(1)}).signature_key(),
      "[(('constexpr',), (1,))]", "singleton tuple");
  expect_eq(Args().tuple({}).constexpr_int_tuple({}).signature_key(),
      "[((), ()), ('constexpr', ())]", "empty tuples");

  if (failures != 0) return 1;
  std::cout << "component=triton_specialization\nstatus=pass\n";
  return 0;
}
