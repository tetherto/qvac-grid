# Regression coverage: a missing input must skip before the executable runs,
# including a missing file beneath an existing package directory.
file(REMOVE_RECURSE "${QVAC_GRID_TEST_DIR}")
file(MAKE_DIRECTORY "${QVAC_GRID_TEST_DIR}/artifacts/sm90/qwen3_5")
set(marker "${QVAC_GRID_TEST_DIR}/executed")
set(helper "${QVAC_GRID_TEST_DIR}/helper.cmake")
file(WRITE "${helper}" "file(WRITE \"${marker}\" \"ran\")\n")
foreach(kind IN ITEMS absent_package absent_manifest present_manifest)
  if(kind STREQUAL "absent_package")
    set(target sm999)
  else()
    set(target sm90)
  endif()
  if(kind STREQUAL "present_manifest")
    file(WRITE "${QVAC_GRID_TEST_DIR}/artifacts/sm90/qwen3_5/manifest.json" "{}")
  endif()
  # Keep the synthetic package independent of the caller's real package root.
  execute_process(COMMAND "${CMAKE_COMMAND}" -E env
    "QVAC_GRID_TEST_ARTIFACTS=${QVAC_GRID_TEST_DIR}/artifacts"
    "${CMAKE_COMMAND}"
    "-DQVAC_GRID_TEST_EXE=${CMAKE_COMMAND}"
    "-DQVAC_GRID_TEST_ARGS=-P|${helper}|@QWEN3_5_PKG@/manifest.json"
    "-DQVAC_GRID_TEST_BUILD_DIR=${QVAC_GRID_TEST_DIR}"
    "-DQVAC_GRID_TEST_ARTIFACT_TARGET=${target}"
    "-DQVAC_GRID_TEST_GPUS=0"
    -P "${QVAC_GRID_RUN_TEST_SCRIPT}"
    RESULT_VARIABLE status OUTPUT_VARIABLE output ERROR_VARIABLE error)
  if(NOT status EQUAL 0)
    message(FATAL_ERROR "${kind}: runner failed: ${output}${error}")
  endif()
  if(kind STREQUAL "present_manifest")
    if(NOT EXISTS "${marker}" OR "${output}${error}" MATCHES "QVAC_GRID_TEST_SKIPPED")
      message(FATAL_ERROR "existing input was skipped")
    endif()
  elseif(EXISTS "${marker}" OR NOT "${output}${error}" MATCHES "QVAC_GRID_TEST_SKIPPED")
    message(FATAL_ERROR "${kind}: missing input was executed instead of skipped")
  endif()
endforeach()

# Fixture variables must reach the executable, not expand to empty paths.
file(WRITE "${helper}" "if(NOT CMAKE_ARGV3 STREQUAL \"${QVAC_GRID_TEST_DIR}/fixture\")\n  message(FATAL_ERROR \"fixture argument was not forwarded\")\nendif()\nfile(WRITE \"${marker}\" \"ran\")\n")
foreach(name IN ITEMS KDA_FIXTURE KDA_LAYER_FIXTURE
    NVFP4_MANIFEST NVFP4_LINEAR_FIXTURE NVFP4_QUANTIZER_FIXTURE BF16_GEMM_FIXTURE HC_PRENORM_FIXTURE MQA_LOGITS_FIXTURE
    NVFP4_TRTLLM_MOE_FIXTURE NVFP4_TRTLLM_BYPASSED_MOE_FIXTURE TRTLLM_SPARSE_MLA_FIXTURE
    DSA_TRTLLM_FIXTURE DSA_TRTLLM_DENSE_FIXTURE
    FLASHINFER_KDA_PREFILL_FIXTURE FLASHINFER_KDA_GRAPH_FIXTURE)
  foreach(present IN ITEMS FALSE TRUE)
    file(REMOVE "${marker}")
    file(REMOVE_RECURSE "${QVAC_GRID_TEST_DIR}/fixture")
    if(present)
      file(MAKE_DIRECTORY "${QVAC_GRID_TEST_DIR}/fixture")
    endif()
    execute_process(COMMAND "${CMAKE_COMMAND}" -E env
      "QVAC_GRID_TEST_${name}=${QVAC_GRID_TEST_DIR}/fixture"
      "${CMAKE_COMMAND}"
      "-DQVAC_GRID_TEST_EXE=${CMAKE_COMMAND}"
      "-DQVAC_GRID_TEST_ARGS=-P|${helper}|@${name}@"
      "-DQVAC_GRID_TEST_REQUIRES=QVAC_GRID_TEST_${name}"
      "-DQVAC_GRID_TEST_GPUS=0"
      -P "${QVAC_GRID_RUN_TEST_SCRIPT}"
      RESULT_VARIABLE status OUTPUT_VARIABLE output ERROR_VARIABLE error)
    if(NOT status EQUAL 0)
      message(FATAL_ERROR "${name}: runner failed: ${output}${error}")
    endif()
    if(present)
      if(NOT EXISTS "${marker}" OR "${output}${error}" MATCHES "QVAC_GRID_TEST_SKIPPED")
        message(FATAL_ERROR "${name}: existing fixture was skipped")
      endif()
    elseif(EXISTS "${marker}" OR NOT "${output}${error}" MATCHES "QVAC_GRID_TEST_SKIPPED")
      message(FATAL_ERROR "${name}: missing fixture was executed")
    endif()
  endforeach()
endforeach()

# @COMMON_OPS@ defaults to the file the Qwen package's manifest records for
# it: in sm90/_shared/<sha256>/ when the record is shared, else in the package.
set(common_ops libsgl_kernel_common_ops_sm90a.so)
set(sha256 0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef)
set(sm90 "${QVAC_GRID_TEST_DIR}/common_ops/sm90")
foreach(shared IN ITEMS true false)
  file(REMOVE "${marker}")
  file(REMOVE_RECURSE "${QVAC_GRID_TEST_DIR}/common_ops")
  if(shared)
    set(expected "${sm90}/_shared/${sha256}/${common_ops}")
  else()
    set(expected "${sm90}/qwen4_exp/${common_ops}")
  endif()
  file(WRITE "${expected}" "")
  file(WRITE "${sm90}/qwen4_exp/manifest.json"
    "{\"kernels\": [{\"file\": \"other.so\", \"sha256\": \"${sha256}\"},
                    {\"file\": \"${common_ops}\", \"sha256\": \"${sha256}\", \"shared\": ${shared}}]}")
  file(WRITE "${helper}" "if(NOT CMAKE_ARGV3 STREQUAL \"${expected}\")\n  message(FATAL_ERROR \"common ops: \${CMAKE_ARGV3}\")\nendif()\nfile(WRITE \"${marker}\" \"ran\")\n")
  execute_process(COMMAND "${CMAKE_COMMAND}" -E env --unset=QVAC_GRID_TEST_COMMON_OPS
    "QVAC_GRID_TEST_ARTIFACTS=${QVAC_GRID_TEST_DIR}/common_ops"
    "${CMAKE_COMMAND}"
    "-DQVAC_GRID_TEST_EXE=${CMAKE_COMMAND}"
    "-DQVAC_GRID_TEST_ARGS=-P|${helper}|@COMMON_OPS@"
    "-DQVAC_GRID_TEST_BUILD_DIR=${QVAC_GRID_TEST_DIR}"
    "-DQVAC_GRID_TEST_GPUS=0"
    -P "${QVAC_GRID_RUN_TEST_SCRIPT}"
    RESULT_VARIABLE status OUTPUT_VARIABLE output ERROR_VARIABLE error)
  if(NOT status EQUAL 0 OR NOT EXISTS "${marker}")
    message(FATAL_ERROR "common ops (shared ${shared}): ${output}${error}")
  endif()
endforeach()
