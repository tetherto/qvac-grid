cmake_minimum_required(VERSION 3.22)
get_filename_component(root "${CMAKE_CURRENT_LIST_DIR}/.." ABSOLUTE)
include("${root}/cmake/QvacGridTvmFfiFlags.cmake")

# Exercise the same resolver used by the nvcc command and provenance writer.
if(DEFINED CHECK_MISSING)
  qvac_grid_tvm_ffi_flags(
    "{\"id\":\"example\",\"extra_cuda_cflags\":[],\"extra_cuda_cflags_by_target\":{\"sm90\":[]}}"
    "unlisted" flags)
  message(FATAL_ERROR "unlisted target was accepted")
endif()
qvac_grid_tvm_ffi_flags("{\"extra_cuda_cflags\":[\"-DFIRST\",\"-DSECOND\"]}" anything flags)
if(NOT flags STREQUAL "-DFIRST;-DSECOND")
  message(FATAL_ERROR "common flags changed: ${flags}")
endif()
qvac_grid_tvm_ffi_flags(
  "{\"extra_cuda_cflags\":[\"-DCOMMON\"],\"extra_cuda_cflags_by_target\":{\"example\":[\"-DTARGET\"]}}"
  example flags)
if(NOT flags STREQUAL "-DCOMMON;-DTARGET")
  message(FATAL_ERROR "target flags were not appended: ${flags}")
endif()

file(READ "${root}/kernels/specs/tvm_ffi_modules.json" spec)
string(JSON count LENGTH "${spec}" modules)
math(EXPR last "${count} - 1")
set(found FALSE)
foreach(i RANGE ${last})
  string(JSON module GET "${spec}" modules ${i})
  string(JSON id GET "${module}" id)
  if(id STREQUAL "activation_bf16_t_true")
    set(found TRUE)
    string(JSON targets LENGTH "${module}" targets)
    math(EXPR end "${targets} - 1")
    foreach(j RANGE ${end})
      string(JSON target GET "${module}" targets ${j})
      qvac_grid_tvm_ffi_flags("${module}" "${target}" flags)
      # Activation modules build with --use_fast_math on every CUDA
      # architecture.
      set(expected "--use_fast_math")
      if(NOT flags STREQUAL expected)
        message(FATAL_ERROR "${target} activation flags '${flags}' != '${expected}'")
      endif()
    endforeach()
  endif()
endforeach()
if(NOT found)
  message(FATAL_ERROR "activation module missing")
endif()
execute_process(COMMAND "${CMAKE_COMMAND}" -DCHECK_MISSING=ON -P "${CMAKE_CURRENT_LIST_FILE}"
  RESULT_VARIABLE result OUTPUT_VARIABLE output ERROR_VARIABLE error)
if(result EQUAL 0 OR NOT error MATCHES "missing extra_cuda_cflags_by_target for unlisted")
  message(FATAL_ERROR "missing-target rejection failed: ${result} ${output} ${error}")
endif()
message(STATUS "component=tvm_ffi_flags status=pass")
