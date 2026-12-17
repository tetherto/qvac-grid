cmake_minimum_required(VERSION 3.22 FATAL_ERROR)

project(qvac_grid LANGUAGES CXX)

# AOT kernel architecture. "<sm>a" builds the packages of that SM, from the
# templates in kernels/packages/sm<sm> into <build>/artifacts/sm<sm>: "90a"
# for H100, "103a" for B300, "120a" for RTX 5090, "121a" for DGX Spark GB10.
# Every packaged .so/.cubin name and the nvcc gencode of the release-built
# wrappers derive from this one setting.
set(QVAC_GRID_CUDA_ARCH "90a" CACHE STRING
  "CUDA SM architecture suffix for packaged AOT kernels (90a, 103a, 120a or 121a)")
string(REGEX REPLACE "a$" "" QVAC_GRID_CUDA_ARCH_DIGITS "${QVAC_GRID_CUDA_ARCH}")
set(QVAC_GRID_ARTIFACT_TARGET "sm${QVAC_GRID_CUDA_ARCH_DIGITS}")
set(QVAC_GRID_ARCH_TAG "sm${QVAC_GRID_CUDA_ARCH}")
math(EXPR QVAC_GRID_CUDA_ARCH_NUMBER "${QVAC_GRID_CUDA_ARCH_DIGITS} * 10")
# nvcc target of the JIT-compiled kernel modules for this GPU: the family
# target "120f" for SM 12.0, the arch-specific target otherwise.
if(QVAC_GRID_CUDA_ARCH_DIGITS STREQUAL "120")
  set(QVAC_GRID_JIT_CUDA_ARCH "120f")
else()
  set(QVAC_GRID_JIT_CUDA_ARCH "${QVAC_GRID_CUDA_ARCH}")
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
# Torch's CMake package enables CUDA internally. Its compiler probe must use a
# dialect known to CMake 3.22; the tvm-ffi kernel modules below override nvcc
# to CUDA C++20 explicitly after discovery.
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# The local CI/parser-safety build deliberately stops before GPU and inference
# dependency discovery. It exercises an explicit subset of production sources.
option(QVAC_GRID_CPU_TESTS_ONLY "Build the dependency-free CPU CI subset" OFF)
option(QVAC_GRID_SANITIZERS "Instrument CPU safety targets with ASan and UBSan" OFF)
option(QVAC_GRID_FUZZING "Build Clang libFuzzer parser targets" OFF)
if(QVAC_GRID_FUZZING AND NOT QVAC_GRID_SANITIZERS)
  message(FATAL_ERROR "QVAC_GRID_FUZZING requires QVAC_GRID_SANITIZERS")
endif()
if((QVAC_GRID_SANITIZERS OR QVAC_GRID_FUZZING) AND NOT QVAC_GRID_CPU_TESTS_ONLY)
  message(FATAL_ERROR "Sanitizer/fuzzer options currently require QVAC_GRID_CPU_TESTS_ONLY")
endif()
add_library(qvac_grid_http_transport STATIC src/entrypoints/http_request.cpp)
target_include_directories(qvac_grid_http_transport PUBLIC include)
add_library(qvac_grid_hash STATIC src/common/sha256.cpp src/common/constant_time.cpp)
target_include_directories(qvac_grid_hash PUBLIC include)
if(QVAC_GRID_CPU_TESTS_ONLY)
  enable_testing()
  add_subdirectory(tests/cpu)
  return()
endif()
# Preserve the serving target's existing optimization for extracted transport.
target_compile_options(qvac_grid_http_transport PRIVATE -O3)
target_compile_options(qvac_grid_hash PRIVATE -O3)

set(QVAC_GRID_CUDA_ROOT "" CACHE PATH "CUDA runtime/header root matching LibTorch")
if(QVAC_GRID_CUDA_ROOT)
  find_path(QVAC_GRID_CUDA_INCLUDE_DIR cuda.h HINTS "${QVAC_GRID_CUDA_ROOT}/include" NO_DEFAULT_PATH REQUIRED)
  find_library(QVAC_GRID_CUDART_LIBRARY NAMES cudart libcudart.so.13 HINTS "${QVAC_GRID_CUDA_ROOT}/lib" "${QVAC_GRID_CUDA_ROOT}/lib64" NO_DEFAULT_PATH REQUIRED)
  find_library(QVAC_GRID_NVRTC_LIBRARY NAMES nvrtc libnvrtc.so.13 HINTS "${QVAC_GRID_CUDA_ROOT}/lib" "${QVAC_GRID_CUDA_ROOT}/lib64" NO_DEFAULT_PATH REQUIRED)
  # The toolkit's stub satisfies the link on GPU-less build hosts; the
  # resulting NEEDED entry is libcuda.so.1 either way.
  find_library(QVAC_GRID_CUDA_DRIVER_LIBRARY NAMES cuda libcuda.so.1
    HINTS "${QVAC_GRID_CUDA_ROOT}/lib64/stubs" "${QVAC_GRID_CUDA_ROOT}/lib/stubs" REQUIRED)

  # Torch's CMake package still uses FindCUDA internally. Seed its cache before
  # find_package(Torch) so it cannot silently mix the system CUDA toolkit with
  # the explicitly selected LibTorch-compatible runtime. Versioned-only pip
  # CUDA distributions (for example libnvrtc.so.13) are supported here.
  set(CUDA_TOOLKIT_ROOT_DIR "${QVAC_GRID_CUDA_ROOT}" CACHE PATH "CUDA toolkit selected for LibTorch" FORCE)
  find_program(QVAC_GRID_NVCC_EXECUTABLE nvcc HINTS "${QVAC_GRID_CUDA_ROOT}/bin" NO_DEFAULT_PATH REQUIRED)
  set(CMAKE_CUDA_COMPILER "${QVAC_GRID_NVCC_EXECUTABLE}" CACHE FILEPATH "CUDA compiler selected for CMake" FORCE)
  set(CUDA_NVCC_EXECUTABLE "${QVAC_GRID_NVCC_EXECUTABLE}" CACHE FILEPATH "CUDA compiler selected for LibTorch" FORCE)
  set(CUDA_CUDART_LIBRARY "${QVAC_GRID_CUDART_LIBRARY}" CACHE FILEPATH "CUDA runtime selected for LibTorch" FORCE)
  set(CUDA_nvrtc_LIBRARY "${QVAC_GRID_NVRTC_LIBRARY}" CACHE FILEPATH "NVRTC selected for LibTorch" FORCE)
  set(CUDA_NVRTC_LIB "${QVAC_GRID_NVRTC_LIBRARY}" CACHE FILEPATH "NVRTC selected for Torch" FORCE)
else()
  find_package(CUDAToolkit REQUIRED)
  set(QVAC_GRID_CUDA_INCLUDE_DIR "${CUDAToolkit_INCLUDE_DIRS}")
  set(QVAC_GRID_CUDART_LIBRARY CUDA::cudart)
  set(QVAC_GRID_CUDA_DRIVER_LIBRARY CUDA::cuda_driver)
endif()

find_package(Torch REQUIRED)
find_path(QVAC_GRID_CUDA_PROFILER_INCLUDE_DIR cuda_profiler_api.h
  HINTS
    "${QVAC_GRID_CUDA_ROOT}/include"
    "/usr/local/cuda-13.0"
  PATH_SUFFIXES include targets/x86_64-linux/include
  REQUIRED
)
find_library(QVAC_GRID_UNISTRING_LIBRARY
  NAMES unistring libunistring.so.2
  PATHS /lib/x86_64-linux-gnu /usr/lib/x86_64-linux-gnu
  REQUIRED
)
unset(CMAKE_CUDA_STANDARD)
unset(CMAKE_CUDA_STANDARD_REQUIRED)
set(QVAC_GRID_NCCL_ROOT "" CACHE PATH "NCCL root matching the LibTorch distribution")
if(QVAC_GRID_NCCL_ROOT)
  find_path(NCCL_INCLUDE_DIR nccl.h HINTS "${QVAC_GRID_NCCL_ROOT}/include" NO_DEFAULT_PATH REQUIRED)
  find_library(NCCL_LIBRARY NAMES nccl libnccl.so.2 HINTS "${QVAC_GRID_NCCL_ROOT}/lib" NO_DEFAULT_PATH REQUIRED)
else()
  find_path(NCCL_INCLUDE_DIR nccl.h REQUIRED)
  find_library(NCCL_LIBRARY NAMES nccl libnccl.so.2 REQUIRED)
endif()

set(QVAC_GRID_ZMQ_ROOT "" CACHE PATH "ZeroMQ/cppzmq installation root")
set(QVAC_GRID_MSGPACK_ROOT "" CACHE PATH "msgpack-c C++ installation root")
set(QVAC_GRID_XGRAMMAR_ROOT "" CACHE PATH "XGrammar C++ package root")
if(QVAC_GRID_ZMQ_ROOT)
  find_path(QVAC_GRID_ZMQ_INCLUDE_DIR zmq.h
    HINTS "${QVAC_GRID_ZMQ_ROOT}/include" NO_DEFAULT_PATH REQUIRED)
  find_path(QVAC_GRID_CPPZMQ_INCLUDE_DIR zmq.hpp
    HINTS "${QVAC_GRID_ZMQ_ROOT}/include" NO_DEFAULT_PATH REQUIRED)
  find_library(QVAC_GRID_ZMQ_LIBRARY NAMES zmq libzmq
    HINTS "${QVAC_GRID_ZMQ_ROOT}/lib" "${QVAC_GRID_ZMQ_ROOT}/lib64"
    NO_DEFAULT_PATH REQUIRED)
else()
  find_path(QVAC_GRID_ZMQ_INCLUDE_DIR zmq.h REQUIRED)
  find_path(QVAC_GRID_CPPZMQ_INCLUDE_DIR zmq.hpp REQUIRED)
  find_library(QVAC_GRID_ZMQ_LIBRARY NAMES zmq libzmq REQUIRED)
endif()

if(QVAC_GRID_XGRAMMAR_ROOT)
  find_path(QVAC_GRID_XGRAMMAR_INCLUDE_DIR xgrammar/xgrammar.h
    HINTS "${QVAC_GRID_XGRAMMAR_ROOT}/include" NO_DEFAULT_PATH REQUIRED)
  find_library(QVAC_GRID_XGRAMMAR_LIBRARY NAMES xgrammar_bindings
    HINTS "${QVAC_GRID_XGRAMMAR_ROOT}" NO_DEFAULT_PATH REQUIRED)
endif()
if(QVAC_GRID_MSGPACK_ROOT)
  find_path(QVAC_GRID_MSGPACK_INCLUDE_DIR msgpack.hpp
    HINTS "${QVAC_GRID_MSGPACK_ROOT}/include" NO_DEFAULT_PATH REQUIRED)
else()
  find_path(QVAC_GRID_MSGPACK_INCLUDE_DIR msgpack.hpp REQUIRED)
endif()

# Kernel sources are downloaded at configure time from pinned archives and
# patched where needed (cmake/QvacGridDependencies.cmake, patches/). kernels/
# holds the specialization lists and third-party notices.
include(cmake/QvacGridDependencies.cmake)
include(cmake/QvacGridNgramCorpus.cmake)
set(QVAC_GRID_KERNELS_DIR "${CMAKE_CURRENT_SOURCE_DIR}/kernels")
set(QVAC_GRID_KERNEL_SPECS_DIR "${QVAC_GRID_KERNELS_DIR}/specs" CACHE PATH "Kernel recipe directory")

set(QVAC_GRID_TVM_FFI_ROOT "" CACHE PATH "TVM-FFI (apache-tvm-ffi) installation root")
set(QVAC_GRID_ENABLE_QSA_AOT OFF)
if(QVAC_GRID_TVM_FFI_ROOT)
  find_path(QVAC_GRID_TVM_FFI_INCLUDE_DIR tvm/ffi/function.h
    HINTS "${QVAC_GRID_TVM_FFI_ROOT}/include" NO_DEFAULT_PATH REQUIRED)
  find_library(QVAC_GRID_TVM_FFI_LIBRARY NAMES tvm_ffi libtvm_ffi.so
    HINTS "${QVAC_GRID_TVM_FFI_ROOT}/lib" NO_DEFAULT_PATH REQUIRED)
  set(QVAC_GRID_ENABLE_QSA_AOT ON)
else()
  message(WARNING "QVAC_GRID_TVM_FFI_ROOT is not set: qvac_grid_server, "
    "qvac_grid_rank_worker and the tests that need TVM-FFI are not built.")
endif()

# Kernel packages: the server loads <build>/artifacts/<target>/<package>.
# kernels/packages/<target>/<package> holds each package's template (manifest
# and recorded data); the binaries come from this build (AOT ON) or from a
# directory of prebuilt packages (QVAC_GRID_PACKAGE_DIR).
set(QVAC_GRID_PACKAGE_TEMPLATE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/kernels/packages/${QVAC_GRID_ARTIFACT_TARGET}" CACHE PATH "Kernel package templates")
set(QVAC_GRID_PACKAGE_OUTPUT_DIR "${CMAKE_CURRENT_BINARY_DIR}/artifacts/${QVAC_GRID_ARTIFACT_TARGET}")
file(MAKE_DIRECTORY "${QVAC_GRID_PACKAGE_OUTPUT_DIR}")
set(QVAC_GRID_PACKAGE_DIR "" CACHE PATH
  "Prebuilt kernel packages of QVAC_GRID_CUDA_ARCH (<dir>/<package>/manifest.json), staged into the build tree when QVAC_GRID_BUILD_AOT_KERNELS is OFF")
set(QVAC_GRID_MODEL_REGISTRY_SOURCE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/registry")
set(QVAC_GRID_MODEL_REGISTRY_FILE "${QVAC_GRID_MODEL_REGISTRY_SOURCE_DIR}/models.json"
  CACHE FILEPATH "Model registry for the selected dependency profile")
set(QVAC_GRID_MODEL_REGISTRY_BUILD_DIR "${CMAKE_CURRENT_BINARY_DIR}/artifacts/registry")
file(MAKE_DIRECTORY "${QVAC_GRID_MODEL_REGISTRY_BUILD_DIR}")
configure_file(
  "${QVAC_GRID_MODEL_REGISTRY_FILE}"
  "${QVAC_GRID_MODEL_REGISTRY_BUILD_DIR}/models.json"
  COPYONLY
)

# Every from-source kernel build writes here (see cmake/QvacGridAotKernels.cmake).
set(QVAC_GRID_AOT_OUTPUT_DIR "${CMAKE_CURRENT_BINARY_DIR}/aot/${QVAC_GRID_ARTIFACT_TARGET}")
file(MAKE_DIRECTORY "${QVAC_GRID_AOT_OUTPUT_DIR}")

set(QVAC_GRID_FLASHINFER_ROOT "" CACHE PATH
  "Installed FlashInfer source wheel (vendored CUTLASS headers for SGLang AOT modules)")

option(QVAC_GRID_BUILD_AOT_KERNELS
  "Build packaged AOT kernels from the pinned upstream sources (target: artifacts)"
  OFF)
if(QVAC_GRID_BUILD_AOT_KERNELS)
  # Each root enables a kernel family; an unset one would silently drop that
  # family from `artifacts` and produce an incomplete package.
  set(QVAC_GRID_REQUIRED_AOT_ROOTS QVAC_GRID_TVM_FFI_ROOT QVAC_GRID_FLASHINFER_ROOT)
  foreach(root IN LISTS QVAC_GRID_REQUIRED_AOT_ROOTS)
    if(NOT ${root})
      message(FATAL_ERROR "QVAC_GRID_BUILD_AOT_KERNELS needs ${root} "
        "(docker/build.Dockerfile sets it; CMakePresets.json passes it)")
    endif()
  endforeach()
  include(cmake/QvacGridAotKernels.cmake)
endif()
# qvac_grid_packages: the target's packages in the build tree.
include(cmake/QvacGridPackages.cmake)

find_package(Threads REQUIRED)
add_library(qvac_grid_host_backing STATIC src/mem_cache/host_backing.cpp
  src/mem_cache/host_memory_budget.cpp src/mem_cache/host_pool_sizing.cpp
  src/mem_cache/host_memory.cpp src/mem_cache/hicache_auto_size.cpp
  src/mem_cache/host_registration.cpp src/mem_cache/host_pool.cpp
  src/mem_cache/host_pool_group.cpp)
target_include_directories(qvac_grid_host_backing PUBLIC include)
target_link_libraries(qvac_grid_host_backing PUBLIC Threads::Threads)
# HiCache L3 storage: page keys first.
add_library(qvac_grid_hicache_storage STATIC src/mem_cache/storage_hash.cpp
  src/mem_cache/hicache_storage.cpp src/mem_cache/storage/lru_file_evictor.cpp
  src/mem_cache/storage/backend_factory.cpp)
target_include_directories(qvac_grid_hicache_storage PUBLIC include)
target_link_libraries(qvac_grid_hicache_storage PUBLIC qvac_grid_hash qvac_grid_host_backing)
add_library(qvac_grid_cache_controller STATIC src/managers/cache_controller.cpp
  src/managers/cache_controller_storage.cpp)
target_include_directories(qvac_grid_cache_controller PUBLIC include)
target_link_libraries(qvac_grid_cache_controller PUBLIC qvac_grid_host_backing qvac_grid_hicache_storage)
add_library(qvac_grid_host_pool_payload STATIC src/mem_cache/host_pool_payload.cpp
  src/mem_cache/hybrid_pool_assembler.cpp src/mem_cache/device_pool_info.cpp)
target_include_directories(qvac_grid_host_pool_payload PUBLIC include)
target_link_libraries(qvac_grid_host_pool_payload PUBLIC qvac_grid_host_backing ${TORCH_LIBRARIES})
separate_arguments(QVAC_GRID_HOST_TORCH_FLAGS NATIVE_COMMAND "${TORCH_CXX_FLAGS}")
target_compile_options(qvac_grid_host_pool_payload PUBLIC ${QVAC_GRID_HOST_TORCH_FLAGS})
add_library(qvac_grid_l2_transfer STATIC src/mem_cache/l2_transfer.cpp
  src/managers/hicache_controller.cpp src/mem_cache/host_pool_transfer.cpp
  src/mem_cache/host_allocator.cpp src/mem_cache/hybrid_pool_stack.cpp)
target_include_directories(qvac_grid_l2_transfer PUBLIC include ${QVAC_GRID_CUDA_INCLUDE_DIR})
target_link_libraries(qvac_grid_l2_transfer PUBLIC qvac_grid_cache_controller
  qvac_grid_host_pool_payload ${TORCH_LIBRARIES} ${QVAC_GRID_CUDART_LIBRARY})
target_compile_options(qvac_grid_l2_transfer PUBLIC ${QVAC_GRID_HOST_TORCH_FLAGS})
find_path(QVAC_GRID_PCRE2_INCLUDE_DIR pcre2.h REQUIRED)
find_path(QVAC_GRID_UNISTRING_INCLUDE_DIR uniname.h REQUIRED)
find_library(QVAC_GRID_PCRE2_LIBRARY NAMES pcre2-8 REQUIRED)
add_library(qvac_grid_stop_regex STATIC src/sampling/stop_regex.cpp)
target_include_directories(qvac_grid_stop_regex PUBLIC include PRIVATE
  "${QVAC_GRID_PCRE2_INCLUDE_DIR}" "${QVAC_GRID_UNISTRING_INCLUDE_DIR}")
target_link_libraries(qvac_grid_stop_regex PUBLIC "${QVAC_GRID_PCRE2_LIBRARY}" "${QVAC_GRID_UNISTRING_LIBRARY}")

add_library(qvac_grid_checkpoint STATIC
  src/model_loader/checkpoint.cpp
  src/model_loader/generation_config.cpp
  src/model_loader/kernel_manifest.cpp
  src/kernels/kernel_bundle.cpp
  src/kernels/cute_dsl_runtime.cpp
  src/model_loader/model_config.cpp
  src/model_loader/model_registry.cpp
  src/model_loader/weights_mapper.cpp
  src/model_loader/safetensors.cpp
  src/models/deepseek_v4/deepseek_v4_cache_layout.cpp
  src/model_executor/pool_configurator.cpp
  src/models/deepseek_v41/deepseek_v41_config.cpp
  src/models/deepseek_v41/deepseek_v41_dspark_config.cpp
  src/models/deepseek_v41/deepseek_v41_weight_mapping.cpp
  src/models/deepseek_v4/deepseek_v4_model_config.cpp
  src/models/deepseek_v4/deepseek_v4_weight_schema.cpp
  src/models/qwen3_5/qwen3_5_config.cpp
  src/models/glm5_next/glm5_next_config.cpp
  src/models/glm_moe_dsa/glm_moe_dsa_config.cpp
  src/models/glm_moe_dsa/glm_moe_dsa_weight_mapping.cpp
  src/models/qwen4_exp/qwen_model_config.cpp
)
target_include_directories(qvac_grid_checkpoint PUBLIC include)
target_compile_options(qvac_grid_checkpoint PRIVATE -O3)
# cute_dsl_runtime.cpp opens NVIDIA's user-installed CuTe DSL runtime.
target_link_libraries(qvac_grid_checkpoint PUBLIC ${CMAKE_DL_LIBS} qvac_grid_hash qvac_grid_stop_regex)

add_library(qvac_grid_tokenizer STATIC src/tokenization/tokenizer.cpp
  src/speculative/dflash_tokenizer.cpp)
target_include_directories(qvac_grid_tokenizer PUBLIC include
  PRIVATE "${QVAC_GRID_UNISTRING_INCLUDE_DIR}")
target_compile_options(qvac_grid_tokenizer PRIVATE -O3)
target_link_libraries(qvac_grid_tokenizer PUBLIC ${QVAC_GRID_UNISTRING_LIBRARY})

# Native multimodal request/identity/transport has no CUDA or Torch dependency.
find_package(Threads REQUIRED)
enable_language(C ASM)
qvac_grid_fetch_release(blake3 "1.8.2"
  "6b51aefe515969785da02e87befafc7fdc7a065cd3458cf1141f29267749e81f"
  "https://github.com/BLAKE3-team/BLAKE3/archive/refs/tags/1.8.2.tar.gz")
add_subdirectory("${blake3_SOURCE_DIR}/c" "${PROJECT_BINARY_DIR}/blake3" EXCLUDE_FROM_ALL)
add_library(qvac_grid_multimodal STATIC src/multimodal/identity.cpp
  src/multimodal/structured_digest.cpp
  src/multimodal/request.cpp src/multimodal/transport.cpp src/multimodal/processor.cpp
  src/multimodal/shared_memory.cpp)
target_include_directories(qvac_grid_multimodal PUBLIC include
  PRIVATE "${QVAC_GRID_MSGPACK_INCLUDE_DIR}")
target_link_libraries(qvac_grid_multimodal PUBLIC qvac_grid_checkpoint Threads::Threads PRIVATE blake3)
target_compile_options(qvac_grid_multimodal PRIVATE -O3)

find_package(PNG REQUIRED)
find_package(JPEG REQUIRED)
# Debian splits jconfig.h from jpeglib.h. Discover both include directories.
find_path(QVAC_GRID_JPEG_CONFIG_INCLUDE_DIR jconfig.h HINTS ${JPEG_INCLUDE_DIRS}
  PATH_SUFFIXES "${CMAKE_LIBRARY_ARCHITECTURE}" REQUIRED)
add_library(qvac_grid_image_processor STATIC src/multimodal/image_media.cpp
  src/layers/mrope_positions.cpp
  src/multimodal/video_decoder.cpp
  src/multimodal/video_processor.cpp
  src/multimodal/image_normalization.cpp
  src/multimodal/processor_factory.cpp
  src/models/glm5_next/glm5_next_processor.cpp
  src/models/glm5_next/glm5_next_processor_factory.cpp
  src/models/deepseek_v41/deepseek_v41_processor.cpp
  src/models/deepseek_v41/deepseek_v41_processor_factory.cpp
  src/models/qwen3_vl/qwen_vl_processor.cpp
  src/models/qwen3_vl/qwen_vl_video_sampling.cpp
  src/models/qwen3_vl/qwen_vl_video_processor.cpp
  src/models/qwen3_vl/qwen_vl_video_prompt.cpp
  src/models/qwen3_vl/qwen_vl_processor_factory.cpp)
target_include_directories(qvac_grid_image_processor PUBLIC include
  PRIVATE "${QVAC_GRID_JPEG_CONFIG_INCLUDE_DIR}")
target_link_libraries(qvac_grid_image_processor PUBLIC qvac_grid_multimodal
  qvac_grid_tokenizer qvac_grid_checkpoint ${TORCH_LIBRARIES} PRIVATE PNG::PNG JPEG::JPEG)
separate_arguments(QVAC_GRID_IMAGE_PROCESSOR_CXX_FLAGS NATIVE_COMMAND "${TORCH_CXX_FLAGS}")
target_compile_options(qvac_grid_image_processor PRIVATE -O3 PUBLIC ${QVAC_GRID_IMAGE_PROCESSOR_CXX_FLAGS})
include(cmake/QvacGridVideoDecoder.cmake)

# Request managers shared by every runtime; CUDA-free.
add_library(qvac_grid_managers STATIC src/managers/finish_state.cpp
  src/managers/request_manager.cpp src/managers/load_snapshot.cpp
  src/managers/data_parallel_controller.cpp
  src/speculative/adaptive_spec_params.cpp
  src/speculative/dflash_utils.cpp
  src/model_executor/spec_aux_hidden_state.cpp
  src/entrypoints/dflash_server_args.cpp
  src/entrypoints/speculative_server_args.cpp
  src/speculative/dflash_draft_ring.cpp
  src/observability/metrics_collector.cpp)
target_include_directories(qvac_grid_managers PUBLIC include)
target_link_libraries(qvac_grid_managers PUBLIC qvac_grid_stop_regex)
target_compile_options(qvac_grid_managers PRIVATE -O3)

# Chat serving: each architecture's serving adapter (chat template, default
# parsers) and the reasoning and tool-call parsers registered by their flag
# names; CUDA-free.
# Only the standalone Jinja engine is compiled from this hashed source archive.
# No llama.cpp model, tokenizer, runtime or kernels enter the serving binary.
qvac_grid_fetch_release(jinja "2fb989b9e79bf4da8159855e24892c8f4c20300f"
  "ce798c838dc7a6f9c3442ba2600a890ffece055d7483ce142c3b78826926b3f9"
  "https://codeload.github.com/ggml-org/llama.cpp/tar.gz/2fb989b9e79bf4da8159855e24892c8f4c20300f")
qvac_grid_apply_patches(jinja "${jinja_SOURCE_DIR}")
add_library(qvac_grid_jinja STATIC
  "${jinja_SOURCE_DIR}/common/jinja/lexer.cpp"
  "${jinja_SOURCE_DIR}/common/jinja/parser.cpp"
  "${jinja_SOURCE_DIR}/common/jinja/runtime.cpp"
  "${jinja_SOURCE_DIR}/common/jinja/string.cpp"
  "${jinja_SOURCE_DIR}/common/jinja/value.cpp"
  "${jinja_SOURCE_DIR}/common/unicode.cpp")
target_include_directories(qvac_grid_jinja SYSTEM PUBLIC "${jinja_SOURCE_DIR}/common"
  "${jinja_SOURCE_DIR}/vendor" PRIVATE "${jinja_SOURCE_DIR}/src")
target_compile_options(qvac_grid_jinja PRIVATE -O3)
add_library(qvac_grid_serving STATIC src/models/serving_registry.cpp
  src/parser/template_manager.cpp src/parser/template_detection.cpp
  src/entrypoints/chat_parser_selection.cpp
  src/entrypoints/http_auth.cpp src/managers/server_args_wire.cpp
  src/models/glm5_next/glm5_next_serving_model_adapter.cpp
  src/models/glm_moe_dsa/glm_moe_dsa_serving_model_adapter.cpp
  src/entrypoints/openai/chat_output.cpp
  src/entrypoints/openai/serving_tokenize.cpp
  src/entrypoints/serving_engine.cpp src/entrypoints/v1_loads.cpp
  src/entrypoints/serving_external_corpus.cpp
  src/entrypoints/serving_hicache_storage.cpp
  src/models/deepseek_v4/deepseek_v4_serving_model_adapter.cpp
  src/models/deepseek_v41/deepseek_v41_serving_model_adapter.cpp
  src/function_call/function_call_parser.cpp src/parser/reasoning_parser.cpp
  src/models/glm4_moe/glm4_moe_detector.cpp src/function_call/python_value.cpp
  src/models/deepseek_v4/deepseek_recipe_renderer.cpp src/models/deepseek_v4/deepseek_recipe_output.cpp)
target_include_directories(qvac_grid_serving PUBLIC include)
# The DeepSeek V4 chat encoder tokenizes its prompts (deepseek_recipe.h).
target_link_libraries(qvac_grid_serving PRIVATE qvac_grid_jinja qvac_grid_hash PUBLIC qvac_grid_tokenizer qvac_grid_managers qvac_grid_image_processor)
target_compile_options(qvac_grid_serving PRIVATE -O3)

# HTTP request conversion and OpenAI response handling, independent of CUDA.
add_library(qvac_grid_http_frontend STATIC
  src/entrypoints/openai/protocol.cpp
  src/entrypoints/openai/serving_completions.cpp
  src/entrypoints/openai/serving_chat.cpp
  src/entrypoints/openai/serving_responses.cpp
  src/entrypoints/openai/responses_adapters.cpp
  src/entrypoints/openai/serving_base.cpp)
target_include_directories(qvac_grid_http_frontend PUBLIC include)
# nlohmann::ordered_json (vendored with the Jinja engine) keeps the Responses
# output's member order.
target_link_libraries(qvac_grid_http_frontend PRIVATE qvac_grid_jinja)
target_link_libraries(qvac_grid_http_frontend PUBLIC qvac_grid_serving)
target_link_libraries(qvac_grid_http_frontend PUBLIC qvac_grid_multimodal)
target_link_libraries(qvac_grid_http_frontend PUBLIC qvac_grid_http_transport)
target_compile_options(qvac_grid_http_frontend PRIVATE -O3)

add_library(qvac_grid_libtorch_runtime STATIC
  src/distributed/collective_topology.cpp
  src/distributed/custom_all_reduce_dispatch.cpp
  src/distributed/custom_all_reduce_v2.cpp
  src/distributed/custom_all_reduce_v2_config.cpp
  src/distributed/flashinfer_allreduce_tuning.cpp
  src/distributed/symm_workspace.cpp
  src/distributed/symm_workspace_config.cpp
  src/distributed/multimem_all_gather.cpp
  src/distributed/vocab_gather.cpp
  src/distributed/dp_packed_rows.cpp
  src/distributed/dp_row_transport.cpp
  src/distributed/symmetric_all_to_all.cpp
  src/distributed/nccl_group.cpp
  src/distributed/parallel_state.cpp
  src/distributed/rank_consensus_checker.cpp
  src/distributed/rank_consensus_sync.cpp
  src/distributed/cpu_group.cpp
  src/distributed/peer_device_memory.cpp
  src/layers/engram.cpp
  src/layers/engram_config.cpp
  src/distributed/symmetric_memory.cpp
  src/distributed/torch_symm_mem.cpp
  src/kernels/aot_library.cpp
  src/kernels/mamba_transfer.cpp
  src/kernels/mha_transfer.cpp
  src/kernels/aot_kernel_package.cpp
  src/kernels/aot_ops.cpp
  src/kernels/batch_invariant_ops.cpp
  src/model_executor/debug_tensor_dump.cpp
  src/kernels/deep_gemm_aot.cpp
  src/kernels/deep_gemm_fp4_indexer.cpp
  src/kernels/deep_gemm_sm100_fp8_gemm.cpp
  src/kernels/topk_ops.cpp
  src/kernels/grammar_ops.cpp
  src/models/deepseek_v4/deepseek_aot_ops.cpp
  src/kernels/flash_attention_ops.cpp
  src/kernels/flash_mla_aot.cpp
  src/kernels/autotune_table.cpp
  src/layers/linear/modelopt_fp4_linear.cpp
  src/layers/linear/mxfp8_linear.cpp
  src/layers/linear/bf16_gemm.cpp
  src/layers/linear/package_bf16_gemm.cpp
  src/layers/linear/modelopt_fp8_linear.cpp
  src/layers/attention/flashinfer_paged_attention.cpp
  src/models/glm5_next/glm5_next_linear_attention.cpp
  src/layers/attention/kda_attn_backend.cpp
  src/layers/attention/kda_fused_decode.cpp
  src/layers/attention/kda_cutedsl_verify.cpp
  src/layers/attention/kda_kernel_dispatcher.cpp
  src/layers/attention/kda_prefill_graph.cpp
  src/layers/attention/flashinfer_kda_prefill.cpp
  src/layers/attention/gdn_kernel_dispatcher.cpp
  src/layers/attention/gdn_convolution.cpp
  src/layers/attention/linear_attn_backend.cpp
  src/layers/attention/flashattention_backend.cpp
  src/layers/attention/dsa_kpool_plan.cpp
  src/layers/attention/dsa_kpool_kernels.cpp
  src/layers/attention/dsa_indexer_kernels.cpp
  src/layers/attention/dsa_indexer.cpp
  src/layers/attention/dsa_indexer_v32.cpp
  src/layers/attention/dsa_layer_pattern.cpp
  src/layers/attention/dsa_attention_backend.cpp
  src/layers/attention/flashinfer_sparse_mla.cpp
  src/layers/attention/trtllm_sparse_mla.cpp
  src/layers/attention/trtllm_ragged_attention.cpp
  src/models/glm5_next/glm5_next_memory.cpp
  src/layers/attention/attention_backend.cpp
  src/layers/attention/attention_registry.cpp
  src/layers/radix_attention.cpp
  src/model_executor/forward_context.cpp
  src/layers/attention/triton_paged_attention.cpp
  src/layers/attention/gated_delta_parameters.cpp
  src/layers/attention/gated_delta_layer.cpp
  src/layers/attention/gdn_backend_core.cpp
  src/layers/attention/gdn_replayssm_spec.cpp
  src/layers/attention/gdn_verify_tuples.cpp
  src/layers/attention/gdn_attention_metadata.cpp
  src/layers/attention/qsa_extend_plan.cpp
  src/layers/attention/gdn_attn_backend.cpp
  src/layers/attention/gated_delta_net.cpp
  src/layers/moe/topk.cpp
  src/layers/moe/moe_runner.cpp
  src/layers/moe/fused_moe.cpp
  src/layers/rotary_embedding.cpp
  src/kernels/complex_rope.cpp
  src/layers/attention/paged_attention_backend.cpp
  src/layers/attention/kv_indices.cpp
  src/layers/attention/gated_full_attention.cpp
  src/layers/linear/dense_gated_mlp.cpp
  src/layers/linear/linear.cpp
  src/layers/parameter.cpp
  src/layers/vocab_parallel_embedding.cpp
  src/layers/quantization/base_config.cpp
  src/layers/quantization/modelopt_quant.cpp
  src/layers/quantization/nvfp4_marlin.cpp
  src/layers/quantization/fp8.cpp
  src/layers/quantization/mxfp8_quantize.cpp
  src/layers/quantization/moe.cpp
  src/layers/norm/fused_norm_gate.cpp
  src/layers/norm/gemma_rms_norm.cpp
  src/layers/norm/layer_norm.cpp
  src/layers/norm/rms_norm.cpp
  src/layers/logprob_processor.cpp
  src/layers/logits_processor.cpp
  src/layers/aux_hidden_states.cpp
  src/layers/packed_ngram_plan.cpp
  src/managers/scheduler_loop.cpp
  src/entrypoints/server_args.cpp
  src/entrypoints/server_args_resolution.cpp
  src/entrypoints/arg_groups/hicache_hook.cpp
  src/speculative/ngram_config.cpp
  src/entrypoints/model_defaults.cpp
  src/entrypoints/model_defaults_device.cpp
  src/managers/scheduler_process.cpp
  src/managers/scheduler_engine.cpp src/managers/scheduler_load_inquirer.cpp
  src/managers/scheduler_options.cpp
  src/mem_cache/hybrid_prefix_cache.cpp
  src/mem_cache/allocation_sizing.cpp
  src/mem_cache/hicache_attachment.cpp
  src/mem_cache/kv_cache_configurator.cpp
  src/mem_cache/mamba_radix_cache_strategy.cpp
  src/kernels/package_kernels.cpp
  src/models/qwen4_exp/qwen_package_kernels.cpp
  src/models/qwen4_exp/qwen_speculative_commit.cpp
  src/kernels/triton_compile_sidecar.cpp
  src/kernels/triton_cubin.cpp
  src/kernels/triton_specialization.cpp
  src/model_executor/cuda_graph_input_staging.cpp
  src/models/qwen4_exp/qwen_gated_delta.cpp
  src/models/qwen4_exp/qwen_tp_gated_delta.cpp
  src/models/qwen4_exp/qwen_full_attention_prepare.cpp
  src/layers/hyperconnection/mhc.cpp
  src/layers/hyperconnection/package_mhc_kernels.cpp
  src/models/qwen4_exp/qwen_hyperconnection.cpp
  src/layers/moe/topk_triton.cpp
  src/layers/moe/triton_runner.cpp
  src/layers/moe/quant_methods.cpp
  src/layers/moe/unquantized.cpp
  src/layers/moe/packed_expert_sum.cpp
  src/layers/moe/marlin_runner.cpp
  src/layers/moe/mxfp4_marlin.cpp
  src/layers/moe/humming_launcher.cpp
  src/layers/moe/mxfp4_humming.cpp
  src/layers/moe/mxfp4_flashinfer.cpp
  src/layers/moe/mxfp4_flashinfer_trtllm.cpp
  src/layers/moe/fp8_flashinfer_trtllm.cpp
  src/layers/moe/nvfp4_marlin.cpp
  src/layers/moe/nvfp4_trtllm.cpp
  src/layers/moe/trtllm_moe_common.cpp
  src/layers/moe/marlin_kernels.cpp
  src/layers/moe/moe_gate.cpp
  src/layers/tiny_gemm.cpp
  src/models/glm5_next/glm5_next_moe.cpp
  src/models/glm5_next/glm5_next_decoder_layer.cpp
  src/models/glm5_next/glm5_next_attention.cpp
  src/models/glm5_next/glm5_next_nextn.cpp
  src/models/glm5_next/glm5_next_draft_model.cpp
  src/models/glm5_next/glm5_next_eagle_backend.cpp
  src/models/glm_moe_dsa/glm_moe_dsa_parameters.cpp
  src/models/glm_moe_dsa/glm_moe_dsa_runtime_config.cpp
  src/models/glm_moe_dsa/glm_moe_dsa_model.cpp
  src/models/glm_moe_dsa/glm_moe_dsa_executable_model.cpp
  src/models/glm_moe_dsa/glm_moe_dsa_model_adapter.cpp
  src/models/glm_moe_dsa/glm_moe_dsa_attention.cpp
  src/models/glm_moe_dsa/glm_moe_dsa_moe.cpp
  src/models/glm_moe_dsa/glm_moe_dsa_draft_model.cpp
  src/models/glm_moe_dsa/glm_moe_dsa_eagle_backend.cpp
  src/models/glm_moe_dsa/glm_moe_dsa_verify_cuda_graph.cpp
  src/models/qwen4_exp/qwen_expert_parallel.cpp
  src/models/qwen4_exp/qwen_moe_sublayer.cpp
  src/models/qwen4_exp/qwen_router.cpp
  src/models/qwen4_exp/qwen_shared_expert.cpp
  src/layers/attention/mqa_logits_utils.cpp
  src/models/deepseek_v4/deepseek_v4_kv_pool.cpp
  src/models/deepseek_v4/deepseek_v4_request_cache.cpp
  src/mem_cache/mamba_state_pool.cpp
  src/mem_cache/paged_attention_kv_pool.cpp
  src/mem_cache/kv_cache_copy.cpp
  src/mem_cache/dsa_kv_pool.cpp
  src/mem_cache/dsa_kv_pool_kernels.cpp
  src/mem_cache/paged_sequence_allocator.cpp
  src/mem_cache/paged_token_to_kv_pool_allocator.cpp
  src/mem_cache/swa_token_to_kv_pool_allocator.cpp
  src/mem_cache/token_to_kv_pool_allocator.cpp
  src/mem_cache/request_to_token_pool.cpp
  src/mem_cache/unified_radix_cache.cpp
  src/mem_cache/unified_radix_cache_prefetch.cpp
  src/mem_cache/unified_cache/storage_attachment.cpp
  src/mem_cache/unified_cache/full_component.cpp
  src/mem_cache/unified_cache/mamba_component.cpp
  src/mem_cache/unified_cache/swa_component.cpp
  src/mem_cache/unified_cache/tree_component.cpp
  src/mem_cache/unified_cache/unified_tree_core.cpp
  src/model_executor/forward_batch.cpp
  src/model_executor/forward_batch_dp.cpp
  src/layers/dp_attention.cpp
  src/model_executor/two_batch_overlap.cpp
  src/layers/layer_boundary/ops.cpp
  src/layers/layer_boundary/adapters/attention.cpp
  src/layers/layer_boundary/residual.cpp
  src/layers/layer_boundary/mhc.cpp
  src/layers/layer_boundary/row_transport.cpp
  src/layers/layer_boundary/prepare.cpp
  src/layers/layer_boundary/stage.cpp
  src/layers/layer_boundary/boundary.cpp
  src/layers/layer_boundary/construction.cpp
  src/layers/layer_boundary/factories.cpp
  src/layers/layer_boundary/exit.cpp
  src/constrained/base_grammar_backend.cpp
  src/constrained/xgrammar_backend.cpp
  src/constrained/grammar_manager.cpp
  src/constrained/grammar_sync.cpp
  src/managers/scheduler_components/dp_attn.cpp
  src/model_executor/constrained_decoding.cpp
  src/model_executor/generation_runtime.cpp
  src/model_executor/model_adapter.cpp
  src/model_executor/decode_graph_schedule.cpp
  src/model_executor/cuda_graph_runner.cpp
  src/model_executor/graph_memory_pool.cpp
  src/model_executor/prefill_cuda_graph_runner.cpp
  src/models/deepseek_v4/deepseek_v4_executable_model.cpp
  src/models/deepseek_v4/deepseek_v4_prefill_cuda_graph.cpp
  src/model_executor/model_runner.cpp
  src/eplb/expert_location.cpp
  src/managers/overlap_utils.cpp
  src/managers/async_d2h_copy_worker.cpp
  src/managers/schedule_batch.cpp
  src/managers/generation_batch_result.cpp
  src/managers/batch_result_processor.cpp
  src/utils/device.cpp
  src/utils/confidential_compute.cpp
  src/model_executor/multi_device_cuda_graph.cpp
  src/model_executor/hicache_graph_events.cpp
  src/models/deepseek_v4/deepseek_v4_cuda_graph.cpp
  src/models/qwen4_exp/qwen_decode_cuda_graph.cpp
  src/model_executor/runtime_options.cpp
  src/model_executor/speculative_decoding.cpp
  src/model_executor/speculative_cuda_graph_runner.cpp
  src/speculative/spec_info.cpp
  src/speculative/spec_input_lifecycle.cpp
  src/speculative/spec_utils.cpp
  src/speculative/ngram_info.cpp
  src/speculative/ngram_verify.cpp
  src/speculative/ngram_generation.cpp
  src/speculative/ngram_cuda_graph.cpp
  src/speculative/ngram_serving.cpp
  src/speculative/target_runtime.cpp
  src/speculative/eagle_worker.cpp
  src/speculative/eagle_sample.cpp
  src/speculative/eagle_utils.cpp
  src/scheduler/scheduler.cpp
  src/scheduler/scheduler_ipc.cpp
  src/model_loader/torch_checkpoint.cpp
  src/models/deepseek_v4/deepseek_v4_weight_loader.cpp
  src/models/deepseek_v4/deepseek_v4_rank_worker.cpp
  src/models/deepseek_v4/deepseek_v4_hyperconnection.cpp
  src/models/deepseek_v4/deepseek_v4_attn_backend.cpp
  src/models/deepseek_v4/deepseek_v4_attention.cpp
  src/models/deepseek_v4/deepseek_v4_bounded_topk.cpp
  src/models/deepseek_v4/deepseek_v4_boundary.cpp
  src/models/deepseek_v4/deepseek_v4_decoder_layer.cpp
  src/models/deepseek_v4/deepseek_v4_stream_pool.cpp
  src/models/deepseek_v4/deepseek_v4_dspark.cpp
  src/models/deepseek_v4/deepseek_v4_model.cpp
  src/models/deepseek_v4/deepseek_v4_linear.cpp
  src/models/qwen4_exp/qwen_eagle_draft_worker.cpp
  src/models/qwen4_exp/qwen_executable_model.cpp
  src/models/qwen4_exp/qwen_tp_model_worker.cpp
  src/models/deepseek_v4/deepseek_v4_moe.cpp
  src/models/deepseek_v4/deepseek_v4_weights.cpp
  src/models/deepseek_v41/deepseek_v41_weight_loader.cpp
  src/models/deepseek_v41/deepseek_v41_parameters.cpp
  src/speculative/row_argmax.cpp
  src/kernels/dflash_ops.cpp
  src/kernels/reject_sampling.cpp
  src/kernels/fused_kv_materialize.cpp
  src/kernels/kv_cache_prefix.cpp
  src/mem_cache/kv/router.cpp
  src/kernels/table_qk_norm_rope.cpp
  src/kernels/table_rope.cpp
  src/sampling/topk.cpp
  src/models/dflash/dflash_components.cpp
  src/models/dflash/dflash_model.cpp
  src/models/dflash/dflash_executable_model.cpp
  src/models/dflash/dflash_model_adapter.cpp
  src/speculative/draft_worker_common.cpp
  src/model_executor/uniform_spec_decode_graph.cpp
  src/speculative/dflash_worker_v2.cpp
  src/speculative/spec_tp_sync.cpp
  src/speculative/dflash_embedding.cpp
  src/speculative/dflash_info.cpp
  src/speculative/dflash_info_v2.cpp
  src/speculative/dflash_verify.cpp
  src/speculative/dspark_worker.cpp
  src/speculative/speculative_future_map.cpp
  src/models/deepseek_v41/deepseek_v41_dspark_model.cpp
  src/models/deepseek_v41/deepseek_v41_dspark_worker.cpp
  src/models/deepseek_v41/deepseek_v41_vision.cpp
  src/models/deepseek_v41/deepseek_v41_vision_parameters.cpp
  src/models/deepseek_v41/deepseek_v41_multimodal.cpp
  src/models/deepseek_v4/deepseek_v4_low_ratio_compressor.cpp
  src/models/deepseek_v41/deepseek_v41_decoder_layer.cpp
  src/models/deepseek_v41/deepseek_v41_late_layer_dp.cpp
  src/models/deepseek_v41/deepseek_v41_attention.cpp
  src/models/deepseek_v41/deepseek_v41_sparse_attention.cpp
  src/models/deepseek_v4/deepseek_v4_low_ratio_backend.cpp
  src/models/deepseek_v41/deepseek_v41_rank_worker.cpp
  src/models/deepseek_v41/deepseek_v41_model_adapter.cpp
  src/models/deepseek_v41/deepseek_v41_tp_model_worker.cpp
  src/models/deepseek_v41/deepseek_v41_request_cache.cpp
  src/models/deepseek_v41/deepseek_v41_executable_model.cpp
  src/models/deepseek_v41/deepseek_v41_decode_cuda_graph.cpp
  src/models/deepseek_v41/deepseek_v41_prefill_cuda_graph.cpp
  src/models/deepseek_v41/deepseek_v41_kv_pool.cpp
  src/models/deepseek_v41/deepseek_v41_index_selection.cpp
  src/models/deepseek_v4/deepseek_v4_low_ratio_indexer.cpp
  src/models/deepseek_v41/deepseek_v41_paged_indexer.cpp
  src/models/deepseek_v41/deepseek_v41_deep_gemm_indexer.cpp
  src/models/deepseek_v41/deepseek_v41_cache_ops.cpp
  src/models/deepseek_v41/deepseek_v41_fused_kernels.cpp
  src/models/deepseek_v4/deepseek_v4_low_ratio_source_layer.cpp
  src/models/deepseek_v41/deepseek_v41_engram.cpp
  src/models/deepseek_v41/deepseek_v41_engram_metadata.cpp
  src/models/deepseek_v4/deepseek_v4_hyperconnection_pre_from_previous.cpp
  src/models/qwen3_5/qwen3_5_decoder_layer.cpp
  src/models/qwen3_5/qwen3_5_model.cpp
  src/models/qwen3_5/qwen3_5_mtp.cpp
  src/models/qwen3_5/qwen_model_output.cpp
  src/models/qwen4_exp/qwen_model_output.cpp
  src/models/qwen3_5/qwen_mtp_input_fusion.cpp
  src/models/qwen4_exp/qwen_mtp_input_fusion.cpp
  src/models/qwen3_vl/qwen3_vl_memory.cpp
  src/models/qwen3_vl/qwen3_vl_vision.cpp
  src/layers/attention/vision_attention.cpp
  src/layers/attention/vision_attention_backend.cpp
  src/layers/attention/vision_flash4_attention.cpp
  src/models/qwen3_5/qwen3_5_eagle_draft_worker.cpp
  src/models/qwen3_5/qwen3_5_executable_model.cpp
  src/models/qwen3_5/qwen3_5_tp_model_worker.cpp
  src/models/qwen3_5/qwen3_5_rank_worker.cpp
  src/sampling/renorm.cpp
  src/sampling/argmax.cpp
  src/sampling/sampler.cpp
  src/sampling/sampling_batch_info.cpp
  src/sampling/penaltylib.cpp
  src/model_executor/memory_defaults.cpp
  src/layers/attention/attention_backend_defaults.cpp
  src/models/qwen4_exp/qwen_model_boundary.cpp
  src/models/qwen4_exp/qwen_dp_rows.cpp
  src/models/qwen4_exp/qwen_ple.cpp
  src/models/qwen4_exp/qwen_model_adapter.cpp
  src/models/qwen3_5/qwen3_5_model_adapter.cpp
  src/models/glm5_next/glm5_next_model_adapter.cpp
  src/models/glm5_next/glm5_next_runtime_config.cpp
  src/models/glm5_next/glm5_next_tp_model_worker.cpp
  src/models/deepseek_v4/deepseek_v4_model_adapter.cpp
  src/models/deepseek_v4/deepseek_v4_tp_model_worker.cpp
  src/models/deepseek_v4/deepseek_v4_dspark_worker.cpp
  src/models/registry.cpp
)

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/include/qvac_grid/layers/attention/dsa_attention_backend.h" AND
   EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/include/qvac_grid/models/glm5_next/glm5_next_decoder_layer.h")
  # The GLM executable model, its CUDA graph adapters and vision tower build
  # when the DSA attention backend and GLM decoder layer headers exist.
  target_sources(qvac_grid_libtorch_runtime PRIVATE
    src/models/glm5_next/glm5_next_executable_model.cpp
    src/models/glm5_next/glm5_next_decode_cuda_graph.cpp
    src/models/glm5_next/glm5_next_verify_cuda_graph.cpp
    src/models/glm5_next/glm5_next_prefill_cuda_graph.cpp
    src/models/glm5_next/glm5_next_forward_metadata.cpp
    src/models/glm5_next/glm5_next_vision.cpp
    src/models/glm5_next/glm5_next_model.cpp)
endif()

if(QVAC_GRID_ENABLE_QSA_AOT)
  # Every tvm-ffi kernel module (kernels/specs/tvm_ffi_modules.json), built
  # from the SGLang JIT kernel sources with explicit nvcc
  # invocations: CMake 3.22 predates nvcc 13's CUDA20 dialect table.
  qvac_grid_fetch_sglang(QVAC_GRID_SGLANG_SOURCE_DIR)
  set(QVAC_GRID_JIT_KERNEL_ROOT "${QVAC_GRID_SGLANG_SOURCE_DIR}/python/sglang/kernels/jit")
  # DeepGEMM's headers, added for a module's "cutlass" dependency. DeepGEMM
  # kernels themselves are compiled at run time by the sidecar, never by the
  # build.
  set(QVAC_GRID_DEEP_GEMM_ROOT "" CACHE PATH
    "Installed deep_gemm package directory (site-packages/deep_gemm)")
  include(cmake/QvacGridTvmFfiModules.cmake)
  # The Qwen4Exp QSA indexer and hyperconnection modules exist only for the
  # targets whose packages ship them (kernels/specs/tvm_ffi_modules.json).
  set(QVAC_GRID_QSA_AOT_MODULE "${QVAC_GRID_TVM_FFI_MODULE_qsa_indexer_bf16_t_128_neox}")
  set(QVAC_GRID_HYPERCONNECTION_AOT_MODULE
    "${QVAC_GRID_TVM_FFI_MODULE_hyperconnection_bf16_t_2560}")
  add_custom_target(qvac_grid_qsa_indexer_aot)
  add_custom_target(qvac_grid_hyperconnection_aot)
  if(TARGET qvac_grid_aot_qsa_indexer_bf16_t_128_neox)
    add_dependencies(qvac_grid_qsa_indexer_aot qvac_grid_aot_qsa_indexer_bf16_t_128_neox)
  endif()
  if(TARGET qvac_grid_aot_hyperconnection_bf16_t_2560)
    add_dependencies(qvac_grid_hyperconnection_aot qvac_grid_aot_hyperconnection_bf16_t_2560)
  endif()
  if(TARGET artifacts)
    add_dependencies(artifacts qvac_grid_tvm_ffi_modules)
  endif()
  add_dependencies(qvac_grid_libtorch_runtime qvac_grid_hyperconnection_aot)
  if(QVAC_GRID_HYPERCONNECTION_AOT_MODULE)
    target_compile_definitions(
      qvac_grid_libtorch_runtime PRIVATE
      QVAC_GRID_DEFAULT_HYPERCONNECTION_OPS="${QVAC_GRID_HYPERCONNECTION_AOT_MODULE}")
  endif()

  target_sources(qvac_grid_libtorch_runtime PRIVATE
    src/distributed/flashinfer_allreduce.cpp
    src/layers/moe/flashinfer_cutlass_runner.cpp
    src/layers/attention/flashinfer_gdn_kernel.cpp
    src/layers/attention/flashinfer_gdn_prefill.cpp
    src/layers/attention/flashinfer_workspace.cpp
    src/models/qwen4_exp/qwen_qsa_attn_backend.cpp
    src/models/qwen4_exp/qwen_qsa_attention_decode.cpp
    src/models/qwen4_exp/qwen_qsa_indexer.cpp
    src/models/qwen4_exp/qwen_tp_qsa_attention.cpp
    src/models/qwen4_exp/qwen_generation.cpp
    src/models/qwen4_exp/qwen_decoder_layer.cpp
    src/models/qwen4_exp/qwen_mtp_model.cpp
    src/models/qwen4_exp/qwen_text_model.cpp
  )
  # Public: layers/moe/flashinfer_cutlass_runner.h exposes TVM-FFI module handles.
  target_include_directories(qvac_grid_libtorch_runtime PUBLIC
    "${QVAC_GRID_TVM_FFI_INCLUDE_DIR}"
  )
  target_compile_definitions(
    qvac_grid_libtorch_runtime PUBLIC QVAC_GRID_ENABLE_FLASHINFER_GDN_AOT=1)
  target_link_libraries(qvac_grid_libtorch_runtime PUBLIC "${QVAC_GRID_TVM_FFI_LIBRARY}")
endif()

target_include_directories(qvac_grid_libtorch_runtime PUBLIC include ${NCCL_INCLUDE_DIR})
target_sources(qvac_grid_libtorch_runtime PRIVATE src/multimodal/embedding.cpp)
target_include_directories(qvac_grid_libtorch_runtime PRIVATE
  ${QVAC_GRID_CUDA_INCLUDE_DIR}
  ${QVAC_GRID_CUDA_PROFILER_INCLUDE_DIR}
  ${QVAC_GRID_ZMQ_INCLUDE_DIR}
  ${QVAC_GRID_CPPZMQ_INCLUDE_DIR}
  ${QVAC_GRID_MSGPACK_INCLUDE_DIR}
)
target_compile_definitions(qvac_grid_libtorch_runtime PUBLIC MSGPACK_NO_BOOST=1)
set_property(SOURCE src/model_loader/kernel_manifest.cpp APPEND PROPERTY COMPILE_DEFINITIONS
  "QVAC_GRID_KERNEL_UPSTREAM_COMMIT=\"${QVAC_GRID_DEP_SGLANG_COMMIT}\"")
set_property(SOURCE src/kernels/autotune_table.cpp APPEND PROPERTY COMPILE_DEFINITIONS
  "QVAC_GRID_FLASHINFER_VERSION=\"${QVAC_GRID_DEP_FLASHINFER_VERSION}\"")
set_property(SOURCE src/layers/attention/flashinfer_paged_attention.cpp
  src/layers/attention/paged_attention_backend.cpp APPEND PROPERTY COMPILE_DEFINITIONS
  "QVAC_GRID_FLASHINFER_PREFILL_FIXED_UNIFORM_Q_LEN=$<BOOL:${QVAC_GRID_DEP_FLASHINFER_PREFILL_FIXED_UNIFORM_Q_LEN}>")
# Defaults of the Triton compile sidecar (TritonCompileOptions::defaults):
# the interpreter, SGLang kernel sources and assembler the package build uses.
find_package(Python3 COMPONENTS Interpreter QUIET)
set(QVAC_GRID_TRITON_COMPILE_SGLANG_SOURCE "")
if(DEFINED QVAC_GRID_SGLANG_SOURCE_DIR)
  set(QVAC_GRID_TRITON_COMPILE_SGLANG_SOURCE "${QVAC_GRID_SGLANG_SOURCE_DIR}")
endif()
set(QVAC_GRID_TRITON_COMPILE_PTXAS "")
if(QVAC_GRID_CUDA_ROOT)
  set(QVAC_GRID_TRITON_COMPILE_PTXAS "${QVAC_GRID_CUDA_ROOT}/bin/ptxas")
endif()
set_source_files_properties(src/kernels/triton_compile_sidecar.cpp PROPERTIES
  COMPILE_DEFINITIONS
    "QVAC_GRID_TRITON_COMPILE_PYTHON=\"${Python3_EXECUTABLE}\";QVAC_GRID_TRITON_COMPILE_SCRIPT=\"${CMAKE_CURRENT_SOURCE_DIR}/tools/aot/triton_compile_sidecar.py\";QVAC_GRID_TRITON_COMPILE_SGLANG_SOURCE=\"${QVAC_GRID_TRITON_COMPILE_SGLANG_SOURCE}\";QVAC_GRID_TRITON_COMPILE_PTXAS=\"${QVAC_GRID_TRITON_COMPILE_PTXAS}\"")
if(QVAC_GRID_XGRAMMAR_ROOT)
  target_include_directories(qvac_grid_libtorch_runtime PRIVATE
    "${QVAC_GRID_XGRAMMAR_INCLUDE_DIR}")
  target_compile_definitions(qvac_grid_libtorch_runtime PRIVATE
    QVAC_GRID_ENABLE_XGRAMMAR=1)
  target_link_libraries(qvac_grid_libtorch_runtime PUBLIC
    "${QVAC_GRID_XGRAMMAR_LIBRARY}")
endif()
# The kernel target this build serves (AotKernelPackage::preflight).
set_property(SOURCE src/kernels/aot_kernel_package.cpp APPEND PROPERTY
  COMPILE_DEFINITIONS "QVAC_GRID_ARTIFACT_TARGET=\"${QVAC_GRID_ARTIFACT_TARGET}\"")
target_compile_options(qvac_grid_libtorch_runtime PRIVATE -O3)
target_link_libraries(qvac_grid_libtorch_runtime
  PUBLIC
    qvac_grid_cache_controller
    qvac_grid_l2_transfer
    qvac_grid_checkpoint
    qvac_grid_ngram_corpus
    qvac_grid_multimodal
    qvac_grid_managers
    qvac_grid_serving
    qvac_grid_tokenizer
    ${TORCH_LIBRARIES}
    ${QVAC_GRID_CUDA_DRIVER_LIBRARY}
    ${QVAC_GRID_CUDART_LIBRARY}
    ${NCCL_LIBRARY}
    ${QVAC_GRID_ZMQ_LIBRARY}
    ${CMAKE_DL_LIBS}
)

if(QVAC_GRID_ENABLE_QSA_AOT)
  add_executable(qvac_grid_rank_worker src/entrypoints/rank_worker.cpp)
  target_compile_options(qvac_grid_rank_worker PRIVATE -O3)
  target_link_libraries(qvac_grid_rank_worker PRIVATE qvac_grid_libtorch_runtime)
  add_dependencies(qvac_grid_rank_worker qvac_grid_qsa_indexer_aot)
  add_executable(qvac_grid_server src/entrypoints/http_server.cpp)
  target_compile_options(qvac_grid_server PRIVATE -O3)
  target_link_libraries(qvac_grid_server PRIVATE qvac_grid_http_frontend qvac_grid_libtorch_runtime)
  add_dependencies(qvac_grid_server qvac_grid_qsa_indexer_aot)
  add_dependencies(qvac_grid_server qvac_grid_rank_worker)
  # A server target build also brings its packages up to date.
  add_dependencies(qvac_grid_server qvac_grid_packages)
  # Benchmark and debugging tools built alongside the server.
  add_executable(
    qvac_grid_qwen_single_request_benchmark
    tools/benchmark/qwen_single_request_benchmark.cpp)
  target_compile_options(qvac_grid_qwen_single_request_benchmark PRIVATE -O3)
  target_link_libraries(
    qvac_grid_qwen_single_request_benchmark PRIVATE qvac_grid_libtorch_runtime)
  add_dependencies(qvac_grid_qwen_single_request_benchmark qvac_grid_qsa_indexer_aot)
  add_dependencies(qvac_grid_qwen_single_request_benchmark qvac_grid_rank_worker)
  add_executable(qvac_grid_http_request_prompt_dump
    tools/benchmark/http_request_prompt_dump.cpp)
  target_compile_options(qvac_grid_http_request_prompt_dump PRIVATE -O2)
  target_link_libraries(qvac_grid_http_request_prompt_dump PRIVATE qvac_grid_http_frontend qvac_grid_libtorch_runtime)
endif()

file(GLOB_RECURSE QVAC_GRID_MODEL_DEFAULTS_FILES CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/configs/model_defaults/*.json")
file(REMOVE_RECURSE "${CMAKE_CURRENT_BINARY_DIR}/artifacts/model_defaults")
file(MAKE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/artifacts/model_defaults")
foreach(defaults_file IN LISTS QVAC_GRID_MODEL_DEFAULTS_FILES)
  file(RELATIVE_PATH defaults_name "${CMAKE_CURRENT_SOURCE_DIR}/configs/model_defaults" "${defaults_file}")
  configure_file("${defaults_file}" "${CMAKE_CURRENT_BINARY_DIR}/artifacts/model_defaults/${defaults_name}" COPYONLY)
endforeach()
install(DIRECTORY configs/model_defaults DESTINATION lib/qvac-grid)

install(TARGETS qvac_grid_libtorch_runtime ARCHIVE DESTINATION lib)
install(DIRECTORY "${QVAC_GRID_PACKAGE_OUTPUT_DIR}/"
  DESTINATION lib/qvac-grid/${QVAC_GRID_ARTIFACT_TARGET})
install(FILES "${QVAC_GRID_MODEL_REGISTRY_BUILD_DIR}/models.json"
  DESTINATION lib/qvac-grid/registry)
if(QVAC_GRID_ENABLE_QSA_AOT AND QVAC_GRID_QSA_AOT_MODULE)
  install(FILES
    "${QVAC_GRID_QSA_AOT_MODULE}"
    "${QVAC_GRID_HYPERCONNECTION_AOT_MODULE}"
    DESTINATION lib/qvac-grid/${QVAC_GRID_ARTIFACT_TARGET})
endif()

# Match the C++ ABI used by the installed LibTorch distribution (tests apply
# the same flags in tests/CMakeLists.txt).
if(TORCH_CXX_FLAGS)
  separate_arguments(QVAC_GRID_TORCH_CXX_FLAGS NATIVE_COMMAND "${TORCH_CXX_FLAGS}")
  target_compile_options(qvac_grid_libtorch_runtime PRIVATE ${QVAC_GRID_TORCH_CXX_FLAGS})
  if(QVAC_GRID_ENABLE_QSA_AOT)
    target_compile_options(
      qvac_grid_qwen_single_request_benchmark PRIVATE ${QVAC_GRID_TORCH_CXX_FLAGS})
    target_compile_options(qvac_grid_rank_worker PRIVATE ${QVAC_GRID_TORCH_CXX_FLAGS})
    target_compile_options(qvac_grid_server PRIVATE ${QVAC_GRID_TORCH_CXX_FLAGS})
  endif()
endif()

if(QVAC_GRID_ENABLE_QSA_AOT)
  if(QVAC_GRID_XGRAMMAR_ROOT)
    install(FILES "${QVAC_GRID_XGRAMMAR_LIBRARY}" DESTINATION lib)
  endif()
  set_target_properties(
    qvac_grid_server qvac_grid_rank_worker
    PROPERTIES
    INSTALL_RPATH "$ORIGIN/../lib")
  install(
    TARGETS qvac_grid_server qvac_grid_rank_worker
    RUNTIME DESTINATION bin)
endif()

# The run-time compile sidecar and what it reads (kernel specs, first-party
# Python kernels), in the source layout the tools expect. An installed server
# finds it through QVAC_GRID_TRITON_COMPILE_SCRIPT=
# <prefix>/share/qvac-grid/tools/aot/triton_compile_sidecar.py.
install(FILES
  tools/aot/triton_compile_sidecar.py
  tools/aot/kernel_bundle.py
  tools/aot/license_inventory.py
  tools/aot/flashinfer_runtime.py
  tools/aot/flashinfer_globaltimer.py
  tools/aot/flashinfer_jit_modules.py
  tools/aot/kernel_specs.py
  tools/aot/extract_python_kernels.py
  tools/aot/triton_kernels.py
  tools/aot/deep_gemm_kernels.py
  tools/aot/humming_kernels.py
  tools/aot/tilelang_kernels.py
  tools/aot/cute_dsl_kernels.py
  tools/aot/inductor_kernels.py
  tools/aot/inductor_reference.py
  DESTINATION share/qvac-grid/tools/aot)
install(DIRECTORY "${QVAC_GRID_KERNEL_SPECS_DIR}/" DESTINATION share/qvac-grid/kernels/specs
  FILES_MATCHING PATTERN "*.json")
install(DIRECTORY kernels/build/python_kernels/
  DESTINATION share/qvac-grid/kernels/build/python_kernels
  FILES_MATCHING PATTERN "*.py")
install(FILES LICENSE NOTICE DESTINATION share/qvac-grid)
install(FILES kernels/LICENSE_INVENTORY.md kernels/THIRD_PARTY_NOTICES.md
  DESTINATION share/qvac-grid/kernels)
install(DIRECTORY kernels/licenses/
  DESTINATION share/qvac-grid/kernels/licenses
  FILES_MATCHING PATTERN "*.txt")

option(QVAC_GRID_BUILD_TESTS "Build the smoke tests in tests/ and register them with CTest" ON)
if(QVAC_GRID_BUILD_TESTS)
  enable_testing()
  add_subdirectory(tests)
endif()
