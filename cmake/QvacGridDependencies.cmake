# Every external build input of the AOT kernels, with its pin.
#
# Kernel sources are downloaded at build time and patched only where the
# Python-free build needs it, plus the QSA correctness
# patch (patches/<project>/*.patch). Each input can be
# bumped on its own: change its version (or commit) and archive SHA-256,
# rebuild, and re-validate. The SHA-256 guards the integrity of the download.
#
# Python packages (torch, tvm-ffi, NCCL and XGrammar for the build; Triton,
# TileLang, CuTe DSL, FlashInfer and DeepGEMM for the run-time compile
# sidecar) are pinned by version in docker/requirements-build.txt; the CUDA
# toolkit by the base image tag in docker/build.Dockerfile.

# --- Kernel source archives -------------------------------------------------
# SGLang: sgl-kernel AOT sources (common_ops), JIT
# kernel sources (tvm-ffi modules), and Triton/TileLang kernel definitions.
# Pinned by commit (an exception to release pinning: no SGLang release
# contains this revision). This is the only place the commit is written:
# CMake, the runtime manifest check, tools and tests read it from here.
set(QVAC_GRID_DEP_SGLANG_COMMIT "999a6fa3dc7cb4f9e10d7be8fab9ce5853ae2d4d")
set(QVAC_GRID_DEP_SGLANG_SHA256
  "eca761b9d54a6cdebcc280b027fe68620c9089dd30c10909ce2ebe912648ec0a")

# Pinned by commit: these projects publish no release containing the code
# sgl-kernel builds. The commits are exactly the ones the SGLang sources above
# pin.
#   FlashInfer: csrc/norm.cu, csrc/renorm.cu and headers for common_ops.
set(QVAC_GRID_DEP_FLASHINFER_SRC_COMMIT "bc29697ba20b7e6bdb728ded98f04788e16ee021")
set(QVAC_GRID_DEP_FLASHINFER_SRC_SHA256
  "931dfd118f4b6de8c7d98702153c7c03840139170af21a07607693bd9749744d")
#   FlashMLA: DeepSeek V4 on SM90 runs the `_C_legacy` extension of
#   sgl-flash-mla 1.0.5, built from csrc_legacy/ of sgl-project/FlashMLA tag
#   v1.0.5, and the CUTLASS commit that tag pins as its csrc/3rdparty/cutlass
#   submodule.
set(QVAC_GRID_DEP_FLASHMLA_VERSION "1.0.5")
set(QVAC_GRID_DEP_FLASHMLA_COMMIT "85b5264bbe2fe66327afc8a94f1eed80629937ca")
set(QVAC_GRID_DEP_FLASHMLA_SHA256
  "478bf0e169b00980216ddecb5724ca71decc2deabf4b3cab67d438f30fc7b2b7")
set(QVAC_GRID_DEP_FLASHMLA_CUTLASS_COMMIT "2c85f497547eb441f0fe80bfb0fb2e6f9add1719")
set(QVAC_GRID_DEP_FLASHMLA_CUTLASS_SHA256
  "bc246a2e5eb99be6e9f8cf30ee17f83af7ede97caa39cb7e8a6c7f8ca54a1583")

set(QVAC_GRID_PATCHES_DIR "${CMAKE_CURRENT_LIST_DIR}/../patches")
get_filename_component(QVAC_GRID_PATCHES_DIR "${QVAC_GRID_PATCHES_DIR}" ABSOLUTE)
set(QVAC_GRID_PATCH_FILES_sglang
  "${QVAC_GRID_PATCHES_DIR}/sglang/0001-sgl-kernel-no-python-module-entry-point.patch"
  "${QVAC_GRID_PATCHES_DIR}/sglang/0003-qsa-compact-valid-columns.patch"
  "${QVAC_GRID_PATCHES_DIR}/sglang/0004-v41-fp8-index.patch"
  "${QVAC_GRID_PATCHES_DIR}/sglang/0005-gdn-lossless-tuple-verify.patch")

# CUTLASS / CuTe headers for sgl-kernel common_ops (include/,
# tools/util/include, examples/common, examples/77_blackwell_fmha).
# sgl-kernel pins commit 57e3cfb4; v4.2.0 is the next release and these trees
# are identical in both.
set(QVAC_GRID_DEP_CUTLASS_VERSION "4.2.0")
set(QVAC_GRID_DEP_CUTLASS_SHA256
  "6a3d78bb59202cd4e086d8d4b4ecb5767773c83c87c2c0dee03e7128c3472eea")
# FlashMLA builds against its own CUTLASS submodule commit (above).

# Released Python distributions whose shipped headers/sources the kernel
# builds compile. They are installed from docker/requirements-build.txt; the
# build verifies the installed version before using them.
set(QVAC_GRID_DEP_FLASHINFER_VERSION "0.7.4")      # flashinfer_python
# FlashInfer 0.7.4's prefill plan takes the fixed_uniform_q_len argument.
set(QVAC_GRID_DEP_FLASHINFER_PREFILL_FIXED_UNIFORM_Q_LEN ON)
set(QVAC_GRID_DEP_TVM_FFI_VERSION "0.1.11")         # apache-tvm-ffi

# Mirror for release archives, e.g. an internal artifact store. Archives are
# fetched from ${QVAC_GRID_DEP_MIRROR}/<project>/<name>-<version>.tar.gz when set.
set(QVAC_GRID_DEP_MIRROR "" CACHE STRING "Optional mirror for dependency release archives")

include(FetchContent)
# FetchContent_Populate(<name>) with declared details; functions below record
# this policy setting at definition time.
if(POLICY CMP0169)
  cmake_policy(SET CMP0169 OLD)
endif()

# Makes release archive NAME available and sets <NAME>_SOURCE_DIR in the
# caller. A pre-extracted tree can be supplied with
# -DFETCHCONTENT_SOURCE_DIR_<NAME-UPPERCASE>=<path> for offline builds.
function(qvac_grid_fetch_release NAME VERSION SHA256 GITHUB_URL)
  if(QVAC_GRID_DEP_MIRROR)
    string(REGEX REPLACE "_[0-9_]+$" "" project "${NAME}")
    set(url "${QVAC_GRID_DEP_MIRROR}/${project}/${project}-${VERSION}.tar.gz")
  else()
    set(url "${GITHUB_URL}")
  endif()
  FetchContent_Declare(${NAME} URL "${url}" URL_HASH SHA256=${SHA256})
  FetchContent_GetProperties(${NAME})
  if(NOT ${NAME}_POPULATED)
    FetchContent_Populate(${NAME})
  endif()
  set(${NAME}_SOURCE_DIR "${${NAME}_SOURCE_DIR}" PARENT_SCOPE)
endfunction()

# Makes CUTLASS release VERSION available and sets OUT_VAR to its tree.
# Override with -DFETCHCONTENT_SOURCE_DIR_CUTLASS_<MAJOR>_<MINOR>_<PATCH>.
function(qvac_grid_fetch_cutlass VERSION SHA256 OUT_VAR)
  string(REPLACE "." "_" tag "${VERSION}")
  qvac_grid_fetch_release(cutlass_${tag} "${VERSION}" "${SHA256}"
    "https://github.com/NVIDIA/cutlass/archive/refs/tags/v${VERSION}.tar.gz")
  set(root "${cutlass_${tag}_SOURCE_DIR}")
  # Guard against a mirror or pre-extracted tree of a different release.
  file(STRINGS "${root}/include/cutlass/version.h" version_lines
    REGEX "#define CUTLASS_(MAJOR|MINOR|PATCH) ")
  string(REGEX REPLACE ".*MAJOR ([0-9]+).*MINOR ([0-9]+).*PATCH ([0-9]+).*"
    "\\1.\\2.\\3" found "${version_lines}")
  if(NOT found STREQUAL VERSION)
    message(FATAL_ERROR "CUTLASS at ${root} is ${found}, expected ${VERSION}")
  endif()
  set(${OUT_VAR} "${root}" PARENT_SCOPE)
endfunction()

# Sets QVAC_GRID_NVCC_VERSION (e.g. "release 13.0, V13.0.88") in the caller.
macro(qvac_grid_detect_nvcc_version)
  if(NOT QVAC_GRID_NVCC_VERSION)
    execute_process(COMMAND "${QVAC_GRID_NVCC_EXECUTABLE}" --version
      OUTPUT_VARIABLE _qvac_grid_nvcc_text OUTPUT_STRIP_TRAILING_WHITESPACE)
    string(REGEX MATCH "release [0-9.]+, V[0-9.]+" QVAC_GRID_NVCC_VERSION "${_qvac_grid_nvcc_text}")
  endif()
endmacro()

# Fails unless the Python distribution DIST (dist-info name, e.g.
# flashinfer_python) installed next to PACKAGE_DIR has version EXPECTED.
function(qvac_grid_require_dist_version DIST PACKAGE_DIR EXPECTED)
  file(GLOB info "${PACKAGE_DIR}/../${DIST}-*.dist-info")
  if(NOT info)
    message(FATAL_ERROR "${DIST} ${EXPECTED} is not installed next to ${PACKAGE_DIR}")
  endif()
  list(GET info 0 info)
  string(REGEX MATCH "${DIST}-([^/]+)\\.dist-info$" _ "${info}")
  if(NOT CMAKE_MATCH_1 STREQUAL EXPECTED)
    message(FATAL_ERROR "${DIST} at ${info} is ${CMAKE_MATCH_1}, expected ${EXPECTED}")
  endif()
endfunction()

# Applies patches/<PROJECT>/*.patch (sorted) to the extracted tree DIR with
# `patch -p1 --fuzz=0`. A marker in DIR records which patch set was applied,
# so re-configuring is a no-op; a tree patched with a different set is an
# error (delete it to re-extract).
function(qvac_grid_apply_patches PROJECT DIR)
  if(DEFINED QVAC_GRID_PATCH_FILES_${PROJECT})
    set(patches ${QVAC_GRID_PATCH_FILES_${PROJECT}})
  else()
    file(GLOB patches "${QVAC_GRID_PATCHES_DIR}/${PROJECT}/*.patch")
  endif()
  # Hidden files (editor backups, macOS ._* metadata) are never patches.
  list(FILTER patches EXCLUDE REGEX "/\\.[^/]*$")
  list(SORT patches)
  set(digest_input "")
  foreach(patch_file IN LISTS patches)
    file(SHA256 "${patch_file}" digest)
    get_filename_component(name "${patch_file}" NAME)
    string(APPEND digest_input "${name}:${digest}\n")
  endforeach()
  string(SHA256 patch_set "${digest_input}")
  set(marker "${DIR}/.qvac-grid-patches")
  if(EXISTS "${marker}")
    file(READ "${marker}" applied)
    if(applied STREQUAL patch_set)
      return()
    endif()
    message(FATAL_ERROR "${DIR} carries a different patch set; delete it to re-extract")
  endif()
  find_program(QVAC_GRID_PATCH_EXECUTABLE patch REQUIRED)
  foreach(patch_file IN LISTS patches)
    foreach(mode IN ITEMS --dry-run apply)
      set(args -p1 --forward --fuzz=0 --batch --directory "${DIR}" --input "${patch_file}")
      if(mode STREQUAL "--dry-run")
        list(APPEND args --dry-run)
      endif()
      execute_process(COMMAND "${QVAC_GRID_PATCH_EXECUTABLE}" ${args}
        RESULT_VARIABLE result OUTPUT_VARIABLE out ERROR_VARIABLE out)
      if(NOT result EQUAL 0)
        message(FATAL_ERROR "patch ${patch_file} does not apply to ${DIR}:\n${out}")
      endif()
    endforeach()
    message(STATUS "Applied ${PROJECT} patch ${patch_file}")
  endforeach()
  file(WRITE "${marker}" "${patch_set}")
endfunction()

# Makes the source archive NAME (pinned by PIN, a version or commit) available,
# patched, in OUT_VAR. A parent build passes the already-prepared tree as
# QVAC_GRID_SOURCE_DIR_<NAME>; -DFETCHCONTENT_SOURCE_DIR_<NAME-UPPERCASE>=<path>
# supplies a pre-extracted pristine archive for offline builds.
function(qvac_grid_fetch_source NAME PIN SHA256 URL OUT_VAR)
  if(QVAC_GRID_SOURCE_DIR_${NAME})
    set(${OUT_VAR} "${QVAC_GRID_SOURCE_DIR_${NAME}}" PARENT_SCOPE)
    return()
  endif()
  if(QVAC_GRID_DEP_MIRROR)
    set(URL "${QVAC_GRID_DEP_MIRROR}/${NAME}/${NAME}-${PIN}.tar.gz")
  endif()
  FetchContent_Declare(${NAME} URL "${URL}" URL_HASH SHA256=${SHA256})
  FetchContent_GetProperties(${NAME})
  if(NOT ${NAME}_POPULATED)
    FetchContent_Populate(${NAME})
  endif()
  qvac_grid_apply_patches(${NAME} "${${NAME}_SOURCE_DIR}")
  set(${OUT_VAR} "${${NAME}_SOURCE_DIR}" PARENT_SCOPE)
endfunction()

function(qvac_grid_fetch_sglang OUT_VAR)
  qvac_grid_fetch_source(sglang "${QVAC_GRID_DEP_SGLANG_COMMIT}" "${QVAC_GRID_DEP_SGLANG_SHA256}"
    "https://github.com/sgl-project/sglang/archive/${QVAC_GRID_DEP_SGLANG_COMMIT}.tar.gz"
    root)
  set(${OUT_VAR} "${root}" PARENT_SCOPE)
endfunction()

function(qvac_grid_fetch_flashinfer_src OUT_VAR)
  qvac_grid_fetch_source(flashinfer "${QVAC_GRID_DEP_FLASHINFER_SRC_COMMIT}" "${QVAC_GRID_DEP_FLASHINFER_SRC_SHA256}"
    "https://github.com/flashinfer-ai/flashinfer/archive/${QVAC_GRID_DEP_FLASHINFER_SRC_COMMIT}.tar.gz"
    root)
  set(${OUT_VAR} "${root}" PARENT_SCOPE)
endfunction()

function(qvac_grid_fetch_flashmla OUT_VAR OUT_CUTLASS_VAR)
  qvac_grid_fetch_source(flashmla "${QVAC_GRID_DEP_FLASHMLA_COMMIT}" "${QVAC_GRID_DEP_FLASHMLA_SHA256}"
    "https://github.com/sgl-project/FlashMLA/archive/${QVAC_GRID_DEP_FLASHMLA_COMMIT}.tar.gz"
    root)
  qvac_grid_fetch_source(flashmla_cutlass "${QVAC_GRID_DEP_FLASHMLA_CUTLASS_COMMIT}"
    "${QVAC_GRID_DEP_FLASHMLA_CUTLASS_SHA256}"
    "https://github.com/NVIDIA/cutlass/archive/${QVAC_GRID_DEP_FLASHMLA_CUTLASS_COMMIT}.tar.gz"
    cutlass_root)
  set(${OUT_VAR} "${root}" PARENT_SCOPE)
  set(${OUT_CUTLASS_VAR} "${cutlass_root}" PARENT_SCOPE)
endfunction()

# nvcc 13.0 added --frandom-seed; older releases reject the option. Sets
# QVAC_GRID_NVCC_RANDOM_SEED in the caller's scope. Release builds use the CUDA 13
# build image; older toolkits build the same code without the seed.
function(qvac_grid_check_nvcc_random_seed NVCC)
  execute_process(COMMAND "${NVCC}" --help OUTPUT_VARIABLE help ERROR_QUIET)
  string(FIND "${help}" "--frandom-seed" position)
  if(position GREATER -1)
    set(QVAC_GRID_NVCC_RANDOM_SEED ON PARENT_SCOPE)
  else()
    set(QVAC_GRID_NVCC_RANDOM_SEED OFF PARENT_SCOPE)
    message(STATUS "${NVCC} has no --frandom-seed; nvcc outputs are not reproducible")
  endif()
endfunction()

# Seed nvcc's generated symbol names (tmpxft_*, _INTERNAL_<hash>_*), and the
# host compiler's, per source file so that two builds of the same sources give
# identical objects. nvcc requires a distinct seed per file: each source gets
# its path with the given "<directory>=<name>" prefixes replaced, which is
# unique and independent of where the sources were unpacked. CUDA sources are
# seeded only if qvac_grid_check_nvcc_random_seed found support.
function(qvac_grid_seed_sources)
  cmake_parse_arguments(ARG "" "" "SOURCES;PREFIXES" ${ARGN})
  foreach(source IN LISTS ARG_SOURCES)
    set(seed "${source}")
    foreach(prefix IN LISTS ARG_PREFIXES)
      string(FIND "${prefix}" "=" split REVERSE)
      string(SUBSTRING "${prefix}" 0 ${split} from)
      math(EXPR split "${split} + 1")
      string(SUBSTRING "${prefix}" ${split} -1 to)
      string(REPLACE "${from}" "${to}" seed "${seed}")
    endforeach()
    if(seed MATCHES "^/")
      message(FATAL_ERROR "qvac_grid_seed_sources: no prefix covers ${source}")
    endif()
    if(source MATCHES "\\.cu$")
      if(QVAC_GRID_NVCC_RANDOM_SEED)
        set_property(SOURCE "${source}" APPEND PROPERTY COMPILE_OPTIONS "--frandom-seed=${seed}")
      endif()
    else()
      set_property(SOURCE "${source}" APPEND PROPERTY COMPILE_OPTIONS "-frandom-seed=${seed}")
    endif()
  endforeach()
endfunction()

# SHA-256 over the kernel sources a build reads, for provenance: every file
# under the given directories, by path relative to BASE and content.
function(qvac_grid_tree_digest OUT_VAR BASE)
  set(listing "")
  foreach(dir IN LISTS ARGN)
    file(GLOB_RECURSE files "${dir}/*")
    list(SORT files)
    foreach(file IN LISTS files)
      file(SHA256 "${file}" digest)
      file(RELATIVE_PATH rel "${BASE}" "${file}")
      string(APPEND listing "${rel}:${digest}\n")
    endforeach()
  endforeach()
  string(SHA256 result "${listing}")
  set(${OUT_VAR} "${result}" PARENT_SCOPE)
endfunction()

# FA3 forward kernels, built as their own library (libsgl_fa3_sm90a.so) from
# sgl-flash-attn.
set(QVAC_GRID_DEP_FLASHATTENTION_REPOSITORY "sgl-project/sgl-flash-attn")
set(QVAC_GRID_DEP_FLASHATTENTION_COMMIT "4d03021a0ffc92b6bf76cdab97a680d33dcba8a5")
set(QVAC_GRID_DEP_FLASHATTENTION_SHA256 "c60c5f4e84fbcbfc948986e9fc0927145f6d2909d45f41a2c7617f8ff496de68")
set(QVAC_GRID_DEP_FA3_SPLIT ON)
set(QVAC_GRID_PATCH_FILES_flashattention
  "${QVAC_GRID_PATCHES_DIR}/sgl_fa3/0001-no-python.patch")
function(qvac_grid_fetch_flashattention OUT_VAR)
  qvac_grid_fetch_source(flashattention "${QVAC_GRID_DEP_FLASHATTENTION_COMMIT}"
    "${QVAC_GRID_DEP_FLASHATTENTION_SHA256}"
    "https://github.com/${QVAC_GRID_DEP_FLASHATTENTION_REPOSITORY}/archive/${QVAC_GRID_DEP_FLASHATTENTION_COMMIT}.tar.gz" root)
  set(${OUT_VAR} "${root}" PARENT_SCOPE)
endfunction()

# An experimental profile overrides the pins above; it needs a separate build.
set(QVAC_GRID_DEPENDENCY_PROFILE "" CACHE FILEPATH "Experimental kernel dependency profile")
if(QVAC_GRID_DEPENDENCY_PROFILE)
  include("${QVAC_GRID_DEPENDENCY_PROFILE}")
endif()
