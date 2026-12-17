# The sgl-kernel FA3 forward kernels, built as a Python-free dispatcher library.
cmake_minimum_required(VERSION 3.22 FATAL_ERROR)
project(sgl_kernel_flash_ops LANGUAGES CXX CUDA)

set(QVAC_GRID_CUDA_ARCH "90a" CACHE STRING "Target SM architecture suffix")
set(QVAC_GRID_AOT_OUTPUT_DIR "${CMAKE_BINARY_DIR}/out" CACHE PATH "Directory receiving the built library")
set(QVAC_GRID_KERNEL_COMPILE_THREADS 8 CACHE STRING "nvcc --threads value")

include("${CMAKE_CURRENT_SOURCE_DIR}/../../../cmake/QvacGridDependencies.cmake")
qvac_grid_fetch_cutlass("${QVAC_GRID_DEP_CUTLASS_VERSION}" "${QVAC_GRID_DEP_CUTLASS_SHA256}" cutlass_SOURCE_DIR)
qvac_grid_fetch_sglang(SGLANG_ROOT)
qvac_grid_fetch_flashattention(FA)

if(NOT QVAC_GRID_CUDA_ARCH STREQUAL "90a")
  message(FATAL_ERROR "FA3 package requires sm90a")
endif()
set(TORCH_CUDA_ARCH_LIST "9.0a")
set(K "${SGLANG_ROOT}/python/sglang/kernels/aot")
# All FA3 forward specializations, without model/head/TP restrictions.
file(GLOB FA3_GEN_SRCS
  "${FA}/hopper/instantiations/flash_fwd_hdim[0-9]*_bf16*_sm90.cu"
  "${FA}/hopper/instantiations/flash_fwd_hdimdiff_bf16*_sm90.cu"
  "${FA}/hopper/instantiations/flash_fwd_hdim[0-9]*_fp16*_sm90.cu"
  "${FA}/hopper/instantiations/flash_fwd_hdimdiff_fp16*_sm90.cu"
  "${FA}/hopper/instantiations/flash_fwd_hdim[0-9]*_e4m3*_sm90.cu"
  "${FA}/hopper/instantiations/flash_fwd_hdimdiff_e4m3*_sm90.cu")
set(QVAC_GRID_FA3_EXTENSION "${K}/csrc/flash_extension.cc")
if(QVAC_GRID_DEP_FA3_SPLIT)
  set(QVAC_GRID_FA3_EXTENSION "${FA}/sgl_fa3/csrc/fa3_extension.cc")
  # Match the split sgl_fa3 build's source selection: it omits duplicate
  # include-only units and Q/K64,V256 specializations.
  list(FILTER FA3_GEN_SRCS EXCLUDE REGEX "flash_fwd_hdimdiff_")
  list(FILTER FA3_GEN_SRCS EXCLUDE REGEX "flash_fwd_hdim64_256_(bf16|fp16)")
endif()
set(QVAC_GRID_KERNEL_SOURCES "${QVAC_GRID_FA3_EXTENSION}"
  "${FA}/hopper/flash_prepare_scheduler.cu" "${FA}/hopper/flash_api.cpp"
  "${FA}/hopper/flash_fwd_combine.cu" ${FA3_GEN_SRCS})

# Toolchain. Torch must not probe a GPU or inject its own gencodes.
set(CMAKE_CUDA_ARCHITECTURES OFF)
find_package(CUDAToolkit REQUIRED)
find_package(Torch REQUIRED)
# TorchConfig appends its -gencode flags to CMAKE_CUDA_FLAGS; every gencode
# comes from QVAC_GRID_KERNEL_GENCODES instead.
string(REGEX REPLACE "-gencode[= ]arch=[^ ]+ *" "" CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS}")

# nvcc takes -std from the flag list below; a second, CMake-generated -std
# would be rejected, so only the host standard is set here. LibTorch 2.14's
# CUDA setup copies the C++ standard into CMAKE_CUDA_STANDARD, a CUDA20
# dialect CMake 3.22 has no flag for: drop it again.
unset(CMAKE_CUDA_STANDARD)
unset(CMAKE_CUDA_STANDARD_REQUIRED)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# Reproducibility: no build-host paths in the output, no RPATH.
set(QVAC_GRID_PREFIX_MAP
  "-ffile-prefix-map=${SGLANG_ROOT}=sglang"
  "-ffile-prefix-map=${FA}=flashattention"
  "-ffile-prefix-map=${cutlass_SOURCE_DIR}=cutlass")

set(QVAC_GRID_KERNEL_CUDA_FLAGS
  -DNDEBUG -DOPERATOR_NAMESPACE=sgl-kernel -O3 -Xcompiler -fPIC
  -gencode=arch=compute_90a,code=sm_90a -std=c++20
  -DCUTE_USE_PACKED_TUPLE=1 -DCUTLASS_ENABLE_TENSOR_CORE_MMA=1
  -DCUTLASS_VERSIONS_GENERATED -DCUTLASS_TEST_LEVEL=0
  -DCUTLASS_TEST_ENABLE_CACHED_RESULTS=1 -DCUTLASS_DEBUG_TRACE_LEVEL=0
  -DCUTLASS_ENABLE_GDC_FOR_SM90 -DCUTE_SM90_EXTENDED_MMA_SHAPES_ENABLED
  --expt-relaxed-constexpr --expt-extended-lambda --use_fast_math
  -Xcompiler=-Wconversion -Xcompiler=-fno-strict-aliasing
  --threads=${QVAC_GRID_KERNEL_COMPILE_THREADS})
set(QVAC_GRID_KERNEL_CUDA_FLAGS_RECORDED ${QVAC_GRID_KERNEL_CUDA_FLAGS})
foreach(map IN LISTS QVAC_GRID_PREFIX_MAP)
  list(APPEND QVAC_GRID_KERNEL_CUDA_FLAGS "-Xcompiler=${map}")
endforeach()

add_library(sgl_kernel_flash_ops SHARED ${QVAC_GRID_KERNEL_SOURCES})
qvac_grid_check_nvcc_random_seed("${CMAKE_CUDA_COMPILER}")
if(QVAC_GRID_NVCC_RANDOM_SEED)
  list(APPEND QVAC_GRID_KERNEL_CUDA_FLAGS_RECORDED "--frandom-seed=<source path>")
endif()
qvac_grid_seed_sources(SOURCES ${QVAC_GRID_KERNEL_SOURCES}
  PREFIXES "${SGLANG_ROOT}=sglang" "${FA}=flashattention")
target_include_directories(sgl_kernel_flash_ops PRIVATE
  "${K}/include" "${FA}/sgl_fa3/include" "${FA}/hopper" "${cutlass_SOURCE_DIR}/include"
  "${cutlass_SOURCE_DIR}/tools/util/include")
target_compile_options(sgl_kernel_flash_ops PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:${QVAC_GRID_KERNEL_CUDA_FLAGS}>
  $<$<COMPILE_LANGUAGE:CXX>:-O3 ${QVAC_GRID_PREFIX_MAP}>)
target_compile_definitions(sgl_kernel_flash_ops PRIVATE
  FLASHATTENTION_DISABLE_BACKWARD
  FLASHATTENTION_DISABLE_DROPOUT
  FLASHATTENTION_DISABLE_UNEVEN_K
  FLASHATTENTION_DISABLE_SM8x FLASHATTENTION_DISABLE_SPARSE_MASK)
if(QVAC_GRID_DEP_FA3_SPLIT)
  target_compile_definitions(sgl_kernel_flash_ops PRIVATE
    FLASHATTENTION_DISABLE_APPENDKV FLASHATTENTION_VARLEN_ONLY_SPLIT_PAGED_SOFTCAP
    FLASHATTENTION_DISABLE_HDIMDIFF64_256)
else()
  target_compile_definitions(sgl_kernel_flash_ops PRIVATE FLASHATTENTION_VARLEN_ONLY)
endif()
# TorchConfig's TORCH_CXX_FLAGS carries the _GLIBCXX_USE_CXX11_ABI setting of
# the LibTorch being linked.
if(TORCH_CXX_FLAGS)
  separate_arguments(QVAC_GRID_TORCH_CXX_FLAGS NATIVE_COMMAND "${TORCH_CXX_FLAGS}")
  target_compile_options(sgl_kernel_flash_ops PRIVATE ${QVAC_GRID_TORCH_CXX_FLAGS})
endif()
# Toolkits assembled from NVIDIA's pip wheels ship only versioned libraries
# (libcublas.so.13), for which FindCUDAToolkit creates no CUDA::cublas target.
foreach(lib IN ITEMS cublas cublasLt)
  find_library(QVAC_GRID_${lib}_LIBRARY
    NAMES ${lib} lib${lib}.so.${CUDAToolkit_VERSION_MAJOR}
    HINTS ${CUDAToolkit_LIBRARY_DIR} "${CUDAToolkit_LIBRARY_ROOT}/lib"
          "${CUDAToolkit_LIBRARY_ROOT}/lib64"
    REQUIRED)
endforeach()
# Drop the local symbol table: nvcc names its intermediate host files after
# its process id and the host compiler records those names as local symbols.
# Exports stay in the dynamic symbol table.
target_link_options(sgl_kernel_flash_ops PRIVATE "LINKER:--strip-all")
target_link_libraries(sgl_kernel_flash_ops PRIVATE
  ${TORCH_LIBRARIES} c10 CUDA::cuda_driver
  "${QVAC_GRID_cublas_LIBRARY}" "${QVAC_GRID_cublasLt_LIBRARY}")
set(QVAC_GRID_FA3_OUTPUT_NAME "sgl_kernel_flash_ops_sm${QVAC_GRID_CUDA_ARCH}")
set(QVAC_GRID_FA3_LEGACY_NAME "flash_ops.abi3.so")
if(QVAC_GRID_DEP_FA3_SPLIT)
  set(QVAC_GRID_FA3_OUTPUT_NAME "sgl_fa3_sm${QVAC_GRID_CUDA_ARCH}")
  set(QVAC_GRID_FA3_LEGACY_NAME "sgl_fa3/_C.abi3.so")
endif()
set_target_properties(sgl_kernel_flash_ops PROPERTIES
  OUTPUT_NAME "${QVAC_GRID_FA3_OUTPUT_NAME}"
  LIBRARY_OUTPUT_DIRECTORY "${QVAC_GRID_AOT_OUTPUT_DIR}"
  SKIP_BUILD_RPATH ON)

# Provenance sidecar consumed by tools/aot/refresh_package.py: every input
# that determines the binary (patched sources by content, dependencies by
# version or commit).
qvac_grid_tree_digest(QVAC_GRID_KERNEL_SOURCES_SHA256 "${SGLANG_ROOT}/.."
  "${K}/include" "${K}/csrc" "${FA}/sgl_fa3" "${FA}/hopper" "${cutlass_SOURCE_DIR}/include")
list(JOIN QVAC_GRID_KERNEL_CUDA_FLAGS_RECORDED " " QVAC_GRID_KERNEL_CUDA_FLAGS_TEXT)
file(GENERATE
  OUTPUT "${QVAC_GRID_AOT_OUTPUT_DIR}/$<TARGET_FILE_NAME:sgl_kernel_flash_ops>.provenance.json"
  CONTENT "{
  \"producer\": \"kernels/build/flash_ops/CMakeLists.txt\",
  \"component\": \"sgl-kernel FA3 (sm${QVAC_GRID_CUDA_ARCH})\",
  \"cuda_compiler\": \"${CMAKE_CUDA_COMPILER_ID} ${CMAKE_CUDA_COMPILER_VERSION}\",
  \"cxx_compiler\": \"${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION}\",
  \"dependencies\": {
    \"sglang\": \"${QVAC_GRID_DEP_SGLANG_COMMIT}\",
    \"flashattention\": \"${QVAC_GRID_DEP_FLASHATTENTION_COMMIT}\",
    \"libtorch\": \"${Torch_VERSION}\",
    \"cuda_toolkit\": \"${CUDAToolkit_VERSION}\",
    \"cutlass\": \"${QVAC_GRID_DEP_CUTLASS_VERSION}\"
  },
  \"cuda_flags\": \"${QVAC_GRID_KERNEL_CUDA_FLAGS_TEXT}\",
  \"legacy_files\": [\"${QVAC_GRID_FA3_LEGACY_NAME}\"],
  \"sources_sha256\": \"${QVAC_GRID_KERNEL_SOURCES_SHA256}\"
}
")
