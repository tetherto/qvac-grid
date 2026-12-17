# From-source AOT kernel builds.
#
# Every kernel binary of a package is produced here from source archives
# downloaded at configure time and dependencies pinned in
# cmake/QvacGridDependencies.cmake and docker/. Outputs land in
# ${QVAC_GRID_AOT_OUTPUT_DIR}; `qvac_grid_packages` assembles them into
# <build>/artifacts/<target>/<package> from the templates in
# kernels/packages/<target>, and `qvac_grid_refresh_packages` records a
# validated build's hashes in those templates.

include(ExternalProject)

# Download and patch every kernel source archive once; sub-builds reuse the
# prepared trees instead of downloading their own copies.
qvac_grid_fetch_sglang(QVAC_GRID_SGLANG_SOURCE_DIR)
qvac_grid_fetch_flashinfer_src(QVAC_GRID_FLASHINFER_SOURCE_DIR)
if(QVAC_GRID_CUDA_ARCH MATCHES "^(90a|103a)$")
  qvac_grid_fetch_flashmla(QVAC_GRID_FLASHMLA_SOURCE_DIR QVAC_GRID_FLASHMLA_CUTLASS_SOURCE_DIR)
endif()

# Arguments forwarded to every kernel sub-build so it uses exactly the same
# CUDA toolchain and LibTorch as the runtime.
set(QVAC_GRID_AOT_SUBBUILD_ARGS
  -DCMAKE_BUILD_TYPE=Release
  "-DQVAC_GRID_DEPENDENCY_PROFILE=${QVAC_GRID_DEPENDENCY_PROFILE}"
  "-DCMAKE_PREFIX_PATH=${CMAKE_PREFIX_PATH}"
  "-DCMAKE_CXX_COMPILER=${CMAKE_CXX_COMPILER}"
  "-DQVAC_GRID_SOURCE_DIR_sglang=${QVAC_GRID_SGLANG_SOURCE_DIR}"
  "-DQVAC_GRID_SOURCE_DIR_flashinfer=${QVAC_GRID_FLASHINFER_SOURCE_DIR}"
  "-DQVAC_GRID_CUDA_ARCH=${QVAC_GRID_CUDA_ARCH}"
  "-DQVAC_GRID_AOT_OUTPUT_DIR=${QVAC_GRID_AOT_OUTPUT_DIR}")
if(DEFINED QVAC_GRID_KERNEL_COMPILE_THREADS)
  list(APPEND QVAC_GRID_AOT_SUBBUILD_ARGS
    "-DQVAC_GRID_KERNEL_COMPILE_THREADS=${QVAC_GRID_KERNEL_COMPILE_THREADS}")
endif()
if(QVAC_GRID_CUDA_ROOT)
  # TorchConfig still uses the legacy FindCUDA module; hand the sub-builds the
  # same cache seeds the top level sets before find_package(Torch).
  list(APPEND QVAC_GRID_AOT_SUBBUILD_ARGS
    "-DCUDAToolkit_ROOT=${QVAC_GRID_CUDA_ROOT}"
    "-DCMAKE_CUDA_COMPILER=${QVAC_GRID_NVCC_EXECUTABLE}"
    "-DCUDA_TOOLKIT_ROOT_DIR=${CUDA_TOOLKIT_ROOT_DIR}"
    "-DCUDA_NVCC_EXECUTABLE=${CUDA_NVCC_EXECUTABLE}"
    "-DCUDA_CUDART_LIBRARY=${CUDA_CUDART_LIBRARY}"
    "-DCUDA_nvrtc_LIBRARY=${CUDA_nvrtc_LIBRARY}"
    "-DCUDA_NVRTC_LIB=${CUDA_NVRTC_LIB}")
endif()
# Mirror and offline source-tree overrides reach every sub-build.
get_cmake_property(QVAC_GRID_CACHE_VARIABLES CACHE_VARIABLES)
foreach(var IN LISTS QVAC_GRID_CACHE_VARIABLES)
  if(var STREQUAL "QVAC_GRID_DEP_MIRROR" OR var MATCHES "^FETCHCONTENT_SOURCE_DIR_")
    if(${var})
      list(APPEND QVAC_GRID_AOT_SUBBUILD_ARGS "-D${var}=${${var}}")
    endif()
  endif()
endforeach()

add_custom_target(artifacts)

# --- sgl-kernel common_ops (c10 dispatcher library) ------------------------
# Built only when a package template of this target lists it: the default
# build makes the packages, and a target whose packages ship no common_ops
# (SM120) has no common_ops variant to build.
set(QVAC_GRID_KERNEL_COMMON_OPS_NAME "libsgl_kernel_common_ops_sm${QVAC_GRID_CUDA_ARCH}.so")
set(QVAC_GRID_PACKAGES_NEED_COMMON_OPS OFF)
file(GLOB QVAC_GRID_COMMON_OPS_TEMPLATES
  "${QVAC_GRID_PACKAGE_TEMPLATE_DIR}/*/manifest.json")
foreach(template IN LISTS QVAC_GRID_COMMON_OPS_TEMPLATES)
  file(READ "${template}" template_text)
  string(FIND "${template_text}" "\"${QVAC_GRID_KERNEL_COMMON_OPS_NAME}\"" found)
  if(NOT found EQUAL -1)
    set(QVAC_GRID_PACKAGES_NEED_COMMON_OPS ON)
  endif()
endforeach()
if(QVAC_GRID_PACKAGES_NEED_COMMON_OPS)
  ExternalProject_Add(qvac_grid_common_ops_build
    SOURCE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/kernels/build/common_ops"
    BINARY_DIR "${CMAKE_CURRENT_BINARY_DIR}/aot-build/common_ops"
    CMAKE_ARGS ${QVAC_GRID_AOT_SUBBUILD_ARGS}
    BUILD_ALWAYS ON
    INSTALL_COMMAND ""
    BUILD_BYPRODUCTS "${QVAC_GRID_AOT_OUTPUT_DIR}/${QVAC_GRID_KERNEL_COMMON_OPS_NAME}")
  add_dependencies(artifacts qvac_grid_common_ops_build)
endif()

# --- FlashMLA (c10 dispatcher library, SM90a and SM103a) -------------------
set(QVAC_GRID_FLASHMLA_ARGS
  SOURCE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/kernels/build/flashmla"
  BINARY_DIR "${CMAKE_CURRENT_BINARY_DIR}/aot-build/flashmla"
  CMAKE_ARGS ${QVAC_GRID_AOT_SUBBUILD_ARGS}
    "-DQVAC_GRID_SOURCE_DIR_flashmla=${QVAC_GRID_FLASHMLA_SOURCE_DIR}"
    "-DQVAC_GRID_SOURCE_DIR_flashmla_cutlass=${QVAC_GRID_FLASHMLA_CUTLASS_SOURCE_DIR}"
  BUILD_ALWAYS ON)
# INSTALL_COMMAND "" stays in the calls: an empty element is lost in a list.
if(QVAC_GRID_CUDA_ARCH STREQUAL "90a")
  ExternalProject_Add(qvac_grid_flashmla_build ${QVAC_GRID_FLASHMLA_ARGS} INSTALL_COMMAND ""
    BUILD_BYPRODUCTS "${QVAC_GRID_AOT_OUTPUT_DIR}/libqvac_grid_flashmla_sm90_aot.so")
  add_dependencies(artifacts qvac_grid_flashmla_build)
elseif(QVAC_GRID_CUDA_ARCH STREQUAL "103a")
  ExternalProject_Add(qvac_grid_flashmla_build ${QVAC_GRID_FLASHMLA_ARGS} INSTALL_COMMAND ""
    BUILD_BYPRODUCTS "${QVAC_GRID_AOT_OUTPUT_DIR}/libqvac_grid_flashmla_sm103_aot.so")
  add_dependencies(artifacts qvac_grid_flashmla_build)
endif()

# Triton, TileLang and CuTe DSL kernels are not built here: the server
# compiles them at run time (tools/aot/triton_compile_sidecar.py; see
# docs/ARCHITECTURE.md, Python-DSL kernels compiled at run time).

# FA3 is compiled AOT here, never by the serving compile sidecar.
if(QVAC_GRID_CUDA_ARCH STREQUAL "90a")
  qvac_grid_fetch_flashattention(QVAC_GRID_FLASHATTENTION_SOURCE_DIR)
  set(QVAC_GRID_FA3_BYPRODUCT "libsgl_kernel_flash_ops_sm90a.so")
  if(QVAC_GRID_DEP_FA3_SPLIT)
    set(QVAC_GRID_FA3_BYPRODUCT "libsgl_fa3_sm90a.so")
  endif()
  ExternalProject_Add(qvac_grid_flash_ops_build
    SOURCE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/kernels/build/flash_ops"
    BINARY_DIR "${CMAKE_CURRENT_BINARY_DIR}/aot-build/flash_ops"
    CMAKE_ARGS ${QVAC_GRID_AOT_SUBBUILD_ARGS}
      "-DQVAC_GRID_SOURCE_DIR_flashattention=${QVAC_GRID_FLASHATTENTION_SOURCE_DIR}"
    BUILD_ALWAYS ON INSTALL_COMMAND ""
    BUILD_BYPRODUCTS "${QVAC_GRID_AOT_OUTPUT_DIR}/${QVAC_GRID_FA3_BYPRODUCT}")
  add_dependencies(artifacts qvac_grid_flash_ops_build)
endif()
