# Builds the sgl-kernel "common_ops" operator library as a plain shared
# library, without Python, from the SGLang release's kernels/aot sources and
# FlashInfer's norm/renorm (both downloaded and patched by
# cmake/QvacGridDependencies.cmake).
#
# Operators register with the LibTorch dispatcher through
# TORCH_LIBRARY_FRAGMENT static initializers; the C++ runtime opens the
# library and looks the operators up by schema. Other inputs: the CUDA
# toolkit, LibTorch and CUTLASS, pinned in cmake/QvacGridDependencies.cmake and
# docker/.
cmake_minimum_required(VERSION 3.22 FATAL_ERROR)
project(sgl_kernel_common_ops LANGUAGES CXX CUDA)

set(QVAC_GRID_CUDA_ARCH "90a" CACHE STRING "Target SM architecture suffix")
set(QVAC_GRID_AOT_OUTPUT_DIR "${CMAKE_BINARY_DIR}/out" CACHE PATH "Directory receiving the built library")
set(QVAC_GRID_KERNEL_COMPILE_THREADS 8 CACHE STRING "nvcc --threads value")

include("${CMAKE_CURRENT_SOURCE_DIR}/../../../cmake/QvacGridDependencies.cmake")
qvac_grid_fetch_cutlass("${QVAC_GRID_DEP_CUTLASS_VERSION}" "${QVAC_GRID_DEP_CUTLASS_SHA256}" cutlass_SOURCE_DIR)
qvac_grid_fetch_sglang(SGLANG_ROOT)
qvac_grid_fetch_flashinfer_src(FI)

# Two variants of one source list: fast math with sm_90 + sm_90a for H100,
# precise math for Blackwell architecture-specific targets.
if(QVAC_GRID_CUDA_ARCH STREQUAL "90a")
  set(QVAC_GRID_KERNEL_GENCODES
    -gencode=arch=compute_90,code=sm_90
    -gencode=arch=compute_90a,code=sm_90a)
  set(QVAC_GRID_KERNEL_VARIANT_FLAGS -use_fast_math)
  set(TORCH_CUDA_ARCH_LIST "9.0a")
elseif(QVAC_GRID_CUDA_ARCH STREQUAL "121a" OR QVAC_GRID_CUDA_ARCH STREQUAL "103a")
  set(QVAC_GRID_KERNEL_GENCODES
    -gencode=arch=compute_${QVAC_GRID_CUDA_ARCH},code=sm_${QVAC_GRID_CUDA_ARCH})
  set(QVAC_GRID_KERNEL_VARIANT_FLAGS)
  string(REGEX MATCH "^([0-9]+)([0-9])a$" _arch "${QVAC_GRID_CUDA_ARCH}")
  set(TORCH_CUDA_ARCH_LIST "${CMAKE_MATCH_1}.${CMAKE_MATCH_2}a")
else()
  message(FATAL_ERROR "sgl-kernel common_ops has no variant for sm_${QVAC_GRID_CUDA_ARCH}")
endif()

# Same source list as SGLang's own common_ops build target.
set(K "${SGLANG_ROOT}/python/sglang/kernels/aot")
set(QVAC_GRID_KERNEL_SOURCES
  "${K}/csrc/allreduce/custom_all_reduce.cu"
  "${K}/csrc/attention/merge_attn_states.cu"
  "${K}/csrc/common_extension.cc"
  "${K}/csrc/elementwise/activation.cu"
  "${K}/csrc/elementwise/concat_mla.cu"
  "${K}/csrc/elementwise/copy.cu"
  "${K}/csrc/elementwise/dsv4_norm_rope.cu"
  "${K}/csrc/elementwise/fused_add_rms_norm_kernel.cu"
  "${K}/csrc/elementwise/pos_enc.cu"
  "${K}/csrc/elementwise/topk.cu"
  "${K}/csrc/expert_specialization/es_fp8_blockwise.cu"
  "${K}/csrc/expert_specialization/es_sm100_mxfp8_blockscaled.cu"
  "${K}/csrc/expert_specialization/es_sm100_mxfp8_blockscaled_group_quant.cu"
  "${K}/csrc/gemm/fp8_gemm_kernel.cu"
  "${K}/csrc/gemm/int8_gemm_kernel.cu"
  "${K}/csrc/gemm/per_token_group_quant_8bit.cu"
  "${K}/csrc/gemm/per_token_group_quant_8bit_v2.cu"
  "${K}/csrc/gemm/per_token_quant_fp8.cu"
  "${K}/csrc/grammar/apply_token_bitmask_inplace_cuda.cu"
  "${K}/csrc/infllm_v2/max_pooling.cu"
  "${K}/csrc/kvcacheio/transfer.cu"
  "${K}/csrc/mamba/causal_conv1d.cu"
  "${K}/csrc/memory/weak_ref_tensor.cpp"
  "${K}/csrc/moe/cutlass_moe/w4a8/scaled_mm_entry.cu"
  "${K}/csrc/moe/cutlass_moe/w4a8/w4a8_moe_data.cu"
  "${K}/csrc/moe/cutlass_moe/w4a8/w4a8_grouped_mm_c3x.cu"
  "${K}/csrc/moe/moe_align_kernel.cu"
  "${K}/csrc/moe/fused_qknorm_rope_kernel.cu"
  "${K}/csrc/moe/moe_sum.cu"
  "${K}/csrc/moe/moe_sum_reduce.cu"
  "${K}/csrc/moe/moe_topk_softmax_kernels.cu"
  "${K}/csrc/moe/moe_topk_sigmoid_kernels.cu"
  "${K}/csrc/moe/fp8_blockwise_moe_kernel.cu"
  "${K}/csrc/moe/prepare_moe_input.cu"
  "${K}/csrc/quantization/gguf/gguf_kernel.cu"
  "${FI}/csrc/norm.cu"
  "${FI}/csrc/renorm.cu"
)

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
  "-ffile-prefix-map=${FI}=flashinfer"
  "-ffile-prefix-map=${cutlass_SOURCE_DIR}=cutlass")

set(QVAC_GRID_KERNEL_CUDA_FLAGS
  -DNDEBUG
  -DOPERATOR_NAMESPACE=sgl-kernel
  -O3
  -Xcompiler -fPIC
  ${QVAC_GRID_KERNEL_GENCODES}
  -std=c++20
  -DFLASHINFER_ENABLE_F16
  -DFLASHINFER_ENABLE_BF16
  -DFLASHINFER_ENABLE_FP8
  -DFLASHINFER_ENABLE_FP8_E4M3
  -DFLASHINFER_ENABLE_FP8_E5M2
  -DENABLE_NVFP4=1
  -DCUTE_USE_PACKED_TUPLE=1
  -DCUTLASS_ENABLE_TENSOR_CORE_MMA=1
  -DCUTLASS_VERSIONS_GENERATED
  -DCUTLASS_TEST_LEVEL=0
  -DCUTLASS_TEST_ENABLE_CACHED_RESULTS=1
  -DCUTLASS_DEBUG_TRACE_LEVEL=0
  --expt-relaxed-constexpr
  --expt-extended-lambda
  --compress-mode=size
  --threads=${QVAC_GRID_KERNEL_COMPILE_THREADS}
  -Xcompiler=-Wno-conversion
  -Xcompiler=-Wno-deprecated-declarations
  -Xcompiler=-Wno-terminate
  -Xcompiler=-Wfatal-errors
  -Xcompiler=-ftemplate-backtrace-limit=1
  -Xcudafe=--diag_suppress=177
  -Xcudafe=--diag_suppress=2361
  ${QVAC_GRID_KERNEL_VARIANT_FLAGS}
)
set(QVAC_GRID_KERNEL_CUDA_FLAGS_RECORDED ${QVAC_GRID_KERNEL_CUDA_FLAGS})
foreach(map IN LISTS QVAC_GRID_PREFIX_MAP)
  list(APPEND QVAC_GRID_KERNEL_CUDA_FLAGS "-Xcompiler=${map}")
endforeach()

add_library(sgl_kernel_common_ops SHARED ${QVAC_GRID_KERNEL_SOURCES})
qvac_grid_check_nvcc_random_seed("${CMAKE_CUDA_COMPILER}")
if(QVAC_GRID_NVCC_RANDOM_SEED)
  list(APPEND QVAC_GRID_KERNEL_CUDA_FLAGS_RECORDED "--frandom-seed=<source path>")
endif()
qvac_grid_seed_sources(SOURCES ${QVAC_GRID_KERNEL_SOURCES}
  PREFIXES "${SGLANG_ROOT}=sglang" "${FI}=flashinfer")
target_include_directories(sgl_kernel_common_ops PRIVATE
  "${K}/include"
  "${K}/csrc"
  "${cutlass_SOURCE_DIR}/include"
  "${cutlass_SOURCE_DIR}/tools/util/include"
  "${FI}/include"
  "${FI}/csrc"
  "${cutlass_SOURCE_DIR}/examples/77_blackwell_fmha"
  "${cutlass_SOURCE_DIR}/examples/common")
target_compile_options(sgl_kernel_common_ops PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:${QVAC_GRID_KERNEL_CUDA_FLAGS}>
  $<$<COMPILE_LANGUAGE:CXX>:-O3 ${QVAC_GRID_PREFIX_MAP}>)
target_compile_definitions(sgl_kernel_common_ops PRIVATE
  FLASHATTENTION_DISABLE_BACKWARD
  FLASHATTENTION_DISABLE_DROPOUT
  FLASHATTENTION_DISABLE_UNEVEN_K)
# TorchConfig's TORCH_CXX_FLAGS carries the _GLIBCXX_USE_CXX11_ABI setting of
# the LibTorch being linked.
if(TORCH_CXX_FLAGS)
  separate_arguments(QVAC_GRID_TORCH_CXX_FLAGS NATIVE_COMMAND "${TORCH_CXX_FLAGS}")
  target_compile_options(sgl_kernel_common_ops PRIVATE ${QVAC_GRID_TORCH_CXX_FLAGS})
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
target_link_options(sgl_kernel_common_ops PRIVATE "LINKER:--strip-all")
target_link_libraries(sgl_kernel_common_ops PRIVATE
  ${TORCH_LIBRARIES} c10 CUDA::cuda_driver
  "${QVAC_GRID_cublas_LIBRARY}" "${QVAC_GRID_cublasLt_LIBRARY}")
set_target_properties(sgl_kernel_common_ops PROPERTIES
  OUTPUT_NAME "sgl_kernel_common_ops_sm${QVAC_GRID_CUDA_ARCH}"
  LIBRARY_OUTPUT_DIRECTORY "${QVAC_GRID_AOT_OUTPUT_DIR}"
  SKIP_BUILD_RPATH ON)

# Provenance sidecar consumed by tools/aot/refresh_package.py: every input
# that determines the binary (patched sources by content, dependencies by
# version or commit).
qvac_grid_tree_digest(QVAC_GRID_KERNEL_SOURCES_SHA256 "${SGLANG_ROOT}/.."
  "${K}/include" "${K}/csrc" "${FI}/include" "${FI}/csrc")
list(JOIN QVAC_GRID_KERNEL_CUDA_FLAGS_RECORDED " " QVAC_GRID_KERNEL_CUDA_FLAGS_TEXT)
file(GENERATE
  OUTPUT "${QVAC_GRID_AOT_OUTPUT_DIR}/$<TARGET_FILE_NAME:sgl_kernel_common_ops>.provenance.json"
  CONTENT "{
  \"producer\": \"kernels/build/common_ops/CMakeLists.txt\",
  \"component\": \"sgl-kernel common_ops (sm${QVAC_GRID_CUDA_ARCH})\",
  \"cuda_compiler\": \"${CMAKE_CUDA_COMPILER_ID} ${CMAKE_CUDA_COMPILER_VERSION}\",
  \"cxx_compiler\": \"${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION}\",
  \"dependencies\": {
    \"sglang\": \"${QVAC_GRID_DEP_SGLANG_COMMIT}\",
    \"flashinfer_source\": \"${QVAC_GRID_DEP_FLASHINFER_SRC_COMMIT}\",
    \"libtorch\": \"${Torch_VERSION}\",
    \"cuda_toolkit\": \"${CUDAToolkit_VERSION}\",
    \"cutlass\": \"${QVAC_GRID_DEP_CUTLASS_VERSION}\"
  },
  \"cuda_flags\": \"${QVAC_GRID_KERNEL_CUDA_FLAGS_TEXT}\",
  \"legacy_files\": [\"common_ops.abi3.so\"],
  \"sources_sha256\": \"${QVAC_GRID_KERNEL_SOURCES_SHA256}\"
}
")
