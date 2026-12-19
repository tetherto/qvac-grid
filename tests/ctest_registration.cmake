# CTest registration. Every test runs through run_test.cmake, which fills the
# argument placeholders from the environment and reports the test as skipped
# when an input or enough GPUs are missing (see tests/README.md).
#
# Labels: cpu (no inputs), model (needs a checkpoint), gpu (one GPU),
# multi_gpu (several), qwen / deepseek (which model), slow (minutes).

# Resolve the interpreter before registering any Python-driven differential.
# An unset EXE would otherwise silently select the replay executable itself.
find_package(Python3 COMPONENTS Interpreter)
if(Python3_EXECUTABLE)
  add_test(NAME qvac_grid_tilelang_compile_server
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/tests/runtime/tilelang_compile_server_test.py")
  set_tests_properties(qvac_grid_tilelang_compile_server PROPERTIES
    LABELS "cpu;runtime;kernels" TIMEOUT 60)
endif()
if(NOT QVAC_GRID_TEST_PYTHON)
  if(Python3_EXECUTABLE)
    set(QVAC_GRID_TEST_PYTHON "${Python3_EXECUTABLE}")
  else()
    set(QVAC_GRID_TEST_PYTHON python3)
  endif()
endif()

# qvac_grid_ctest(<target> [GPUS n] [TIMEOUT s] [LABELS ...] [ARGS ...] [ENV NAME=value ...]
#           [REQUIRES VAR ...] [NAME test-name] [EXE program])
# EXE runs `program` (for example the Python interpreter) instead of <target>'s
# executable; the test is still registered only when <target> exists.
function(qvac_grid_ctest target)
  cmake_parse_arguments(C "" "GPUS;TIMEOUT;NAME;EXE" "LABELS;ARGS;ENV;REQUIRES" ${ARGN})
  if("EXE" IN_LIST C_KEYWORDS_MISSING_VALUES)
    message(FATAL_ERROR "${target}: EXE requires a non-empty program")
  endif()
  if(NOT TARGET ${target})
    return()
  endif()
  if(NOT C_EXE)
    set(C_EXE "$<TARGET_FILE:${target}>")
  endif()
  if(NOT C_NAME)
    set(C_NAME ${target})
  endif()
  if(NOT C_GPUS)
    set(C_GPUS 0)
  endif()
  if(NOT C_TIMEOUT)
    set(C_TIMEOUT 600)
  endif()
  string(REPLACE ";" "|" args "${C_ARGS}")
  string(REPLACE ";" "|" env "${C_ENV}")
  string(REPLACE ";" "|" requires "${C_REQUIRES}")
  add_test(NAME ${C_NAME}
    COMMAND "${CMAKE_COMMAND}"
      "-DQVAC_GRID_TEST_EXE=${C_EXE}"
      "-DQVAC_GRID_TEST_ARGS=${args}"
      "-DQVAC_GRID_TEST_ENV=${env}"
      "-DQVAC_GRID_TEST_REQUIRES=${requires}"
      "-DQVAC_GRID_TEST_GPUS=${C_GPUS}"
      "-DQVAC_GRID_TEST_BUILD_DIR=${PROJECT_BINARY_DIR}"
      "-DQVAC_GRID_TEST_ARTIFACT_TARGET=${QVAC_GRID_ARTIFACT_TARGET}"
      "-DQVAC_GRID_TEST_DS_PACKAGE_CONTRACT=${QVAC_GRID_DS_PACKAGE_CONTRACT}"
      -P "${CMAKE_CURRENT_SOURCE_DIR}/run_test.cmake"
    WORKING_DIRECTORY "${PROJECT_BINARY_DIR}")
  set_tests_properties(${C_NAME} PROPERTIES
    LABELS "${C_LABELS}"
    TIMEOUT ${C_TIMEOUT}
    SKIP_REGULAR_EXPRESSION "QVAC_GRID_TEST_SKIPPED"
    ENVIRONMENT "CUDA_DISABLE_PTX_JIT=1")
  if(C_GPUS GREATER 0)
    # GPU tests share the devices: run them one at a time.
    set_tests_properties(${C_NAME} PROPERTIES RESOURCE_LOCK gpu)
  endif()
endfunction()

set(DS_ARGS @DS_MODEL@ @DS_PKG@/manifest.json @DS_PKG@ @DEVICE@)
qvac_grid_ctest(qvac_grid_vision_attention_options LABELS cpu multimodal ARGS --self-test)
qvac_grid_ctest(qvac_grid_vision_attention_backend LABELS cpu multimodal attention)
qvac_grid_ctest(qvac_grid_vision_triton_attention GPUS 1
  REQUIRES QVAC_GRID_TEST_UPSTREAM_VENV
  LABELS gpu multimodal attention upstream differential cuda_graph
  EXE "${QVAC_GRID_TEST_PYTHON}"
  ARGS ${CMAKE_CURRENT_SOURCE_DIR}/multimodal/vision_triton_attention.py
    $<TARGET_FILE:qvac_grid_vision_triton_attention> @QWEN3_5_PKG@/manifest.json)
qvac_grid_ctest(qvac_grid_flashinfer_ragged_attention GPUS 1
  REQUIRES QVAC_GRID_TEST_UPSTREAM_VENV
  LABELS gpu attention upstream differential qwen3_5
  EXE "${QVAC_GRID_TEST_PYTHON}"
  ARGS ${CMAKE_CURRENT_SOURCE_DIR}/layers/flashinfer_ragged_attention.py
    $<TARGET_FILE:qvac_grid_flashinfer_ragged_attention> @QWEN3_5_PKG@/manifest.json)

qvac_grid_ctest(qvac_grid_fused_norm_gate_selection LABELS cpu layers kernels)
qvac_grid_ctest(qvac_grid_vision_flash4_attention NAME qvac_grid_vision_flash4_attention_gpu
  LABELS gpu multimodal kernels upstream differential cuda_graph GPUS 1 TIMEOUT 2400
  EXE "${QVAC_GRID_TEST_PYTHON}"
  REQUIRES QVAC_GRID_TEST_UPSTREAM_SOURCE QVAC_GRID_TEST_VISION_MANIFEST QVAC_GRID_MM_EVIDENCE_DIR
  ARGS ${CMAKE_CURRENT_SOURCE_DIR}/multimodal/vision_flash4_attention.py
    $<TARGET_FILE:qvac_grid_vision_flash4_attention>)
qvac_grid_ctest(qvac_grid_vision_attention_options NAME qvac_grid_vision_attention_options_gpu
  LABELS gpu multimodal differential GPUS 1 TIMEOUT 1200 EXE "${QVAC_GRID_TEST_PYTHON}"
  REQUIRES QVAC_GRID_TEST_UPSTREAM_SOURCE QVAC_GRID_TEST_UPSTREAM_VENV QVAC_GRID_TEST_QWEN3_5_MODEL QVAC_GRID_TEST_QWEN3_5_MANIFEST
  ARGS ${CMAKE_CURRENT_SOURCE_DIR}/multimodal/vision_attention_options.py
    $<TARGET_FILE:qvac_grid_vision_attention_options>)
qvac_grid_ctest(qvac_grid_multimodal_vision_replay NAME qvac_grid_multimodal_vision_contract
  LABELS cpu multimodal qwen3_5 ARGS --self-test)
qvac_grid_ctest(qvac_grid_multimodal_vision_replay NAME qvac_grid_multimodal_vision_residency
  LABELS cpu multimodal qwen3_5 differential TIMEOUT 1800 EXE "${QVAC_GRID_TEST_PYTHON}"
  REQUIRES QVAC_GRID_TEST_UPSTREAM_SOURCE QVAC_GRID_TEST_QWEN3_5_MODEL
  ARGS ${CMAKE_CURRENT_SOURCE_DIR}/multimodal/vision_differential.py
    $<TARGET_FILE:qvac_grid_multimodal_vision_replay>)
foreach(tp IN ITEMS 1 2)
  qvac_grid_ctest(qvac_grid_multimodal_vision_replay NAME qvac_grid_multimodal_vision_tp${tp}
    LABELS gpu multimodal qwen3_5 differential GPUS ${tp} TIMEOUT 3600 EXE "${QVAC_GRID_TEST_PYTHON}"
    REQUIRES QVAC_GRID_TEST_UPSTREAM_SOURCE QVAC_GRID_TEST_QWEN3_5_MODEL QVAC_GRID_TEST_QWEN3_5_MANIFEST
    ARGS ${CMAKE_CURRENT_SOURCE_DIR}/multimodal/vision_gpu_differential.py
      $<TARGET_FILE:qvac_grid_multimodal_vision_replay> ${tp})
endforeach()
qvac_grid_ctest(qvac_grid_multimodal_ipc_smoke LABELS cpu multimodal ipc)
qvac_grid_ctest(qvac_grid_multimodal_shared_memory LABELS cpu multimodal ipc)
qvac_grid_ctest(qvac_grid_multimodal_shared_memory
  NAME qvac_grid_multimodal_shared_memory_trace LABELS cpu multimodal ipc
  ENV QVAC_GRID_SCHEDULER_TRACE=1)
qvac_grid_ctest(qvac_grid_multimodal_embedding LABELS cpu multimodal)
qvac_grid_ctest(qvac_grid_multimodal_embedding NAME qvac_grid_multimodal_embedding_boundary
  LABELS cpu multimodal differential EXE "${QVAC_GRID_TEST_PYTHON}"
  REQUIRES QVAC_GRID_MM_BOUNDARY_NATIVE QVAC_GRID_MM_BOUNDARY_UPSTREAM QVAC_GRID_TEST_QWEN3_5_MODEL
  ARGS ${CMAKE_CURRENT_SOURCE_DIR}/multimodal/embedding_boundary_differential.py)
qvac_grid_ctest(qvac_grid_multimodal_processor_probe NAME qvac_grid_multimodal_processor_cuda
  LABELS gpu multimodal qwen3_5 differential GPUS 1 TIMEOUT 600 EXE "${QVAC_GRID_TEST_PYTHON}"
  REQUIRES QVAC_GRID_TEST_UPSTREAM_VENV QVAC_GRID_TEST_QWEN3_5_MODEL QVAC_GRID_MM_EVIDENCE_DIR
  ARGS ${CMAKE_CURRENT_SOURCE_DIR}/multimodal/processor_gpu_differential.py
    $<TARGET_FILE:qvac_grid_multimodal_processor_probe>)
qvac_grid_ctest(qvac_grid_multimodal_processor_lifecycle LABELS cpu multimodal http)
qvac_grid_ctest(qvac_grid_multimodal_processor_lifecycle
  NAME qvac_grid_multimodal_processor_lifecycle_trace LABELS cpu multimodal http
  ENV QVAC_GRID_SCHEDULER_TRACE=1)
qvac_grid_ctest(qvac_grid_multimodal_processor_cuda_pool GPUS 1 LABELS gpu multimodal component)
qvac_grid_ctest(qvac_grid_image_normalization LABELS cpu multimodal component)
qvac_grid_ctest(qvac_grid_image_normalization NAME qvac_grid_image_normalization_cuda
  ARGS --cuda GPUS 1 LABELS gpu multimodal component)
qvac_grid_ctest(qvac_grid_multimodal_processor_probe NAME qvac_grid_multimodal_transport
  LABELS cpu multimodal http ipc ARGS --self-test)
qvac_grid_ctest(qvac_grid_multimodal_processor_probe NAME qvac_grid_multimodal_processor_differential
  LABELS cpu multimodal qwen3_5 http differential TIMEOUT 1200 EXE "${QVAC_GRID_TEST_PYTHON}"
  REQUIRES QVAC_GRID_TEST_UPSTREAM_SOURCE QVAC_GRID_TEST_QWEN3_5_MODEL
  ARGS ${CMAKE_CURRENT_SOURCE_DIR}/multimodal/processor_differential.py
    $<TARGET_FILE:qvac_grid_multimodal_processor_probe>)
qvac_grid_ctest(qvac_grid_multimodal_processor_probe NAME qvac_grid_multimodal_media_differential
  LABELS cpu multimodal http differential TIMEOUT 180 EXE "${QVAC_GRID_TEST_PYTHON}"
  REQUIRES QVAC_GRID_TEST_UPSTREAM_SOURCE QVAC_GRID_TEST_QWEN3_5_MODEL
  ARGS ${CMAKE_CURRENT_SOURCE_DIR}/multimodal/media_differential.py
    $<TARGET_FILE:qvac_grid_multimodal_processor_probe>)
qvac_grid_ctest(qvac_grid_worker_exit_status_smoke LABELS cpu)
set(QSA_SO @QWEN_PKG@/libqvac_grid_qsa_indexer_bf16_h128_neox_sm90a.so)
# Qwen4Exp kernels compiled at run time resolve the package from its manifest.
set(QWEN_MANIFEST @QWEN_PKG@/manifest.json)
set(QWEN_TP2_FILES @COMMON_OPS@ ${QWEN_MANIFEST} ${QSA_SO})
# The Qwen4Exp vision tower (TP2 package, NCCL TP reduction) against the
# pinned reference tower on the same checkpoint.
qvac_grid_ctest(qvac_grid_multimodal_vision_replay NAME qvac_grid_qwen4_exp_vision_tp2
  LABELS gpu multimodal qwen differential GPUS 2 TIMEOUT 3600 EXE "${QVAC_GRID_TEST_PYTHON}"
  REQUIRES QVAC_GRID_TEST_UPSTREAM_SOURCE QVAC_GRID_TEST_UPSTREAM_VENV QVAC_GRID_TEST_QWEN_MODEL
  ARGS ${CMAKE_CURRENT_SOURCE_DIR}/multimodal/vision_gpu_differential.py
    $<TARGET_FILE:qvac_grid_multimodal_vision_replay> 2
    --model @QWEN_MODEL@ --manifest ${QWEN_MANIFEST} --nccl)

qvac_grid_ctest(qvac_grid_model_defaults_smoke LABELS cpu configuration)
qvac_grid_ctest(qvac_grid_model_defaults_resolution_smoke LABELS cpu configuration runtime)
qvac_grid_ctest(qvac_grid_server_args_probe LABELS cpu
  ARGS --model-path dummy --artifacts dummy)
qvac_grid_ctest(qvac_grid_server_info_smoke LABELS cpu http)
qvac_grid_ctest(qvac_grid_server_info_smoke NAME qvac_grid_server_info_schema_differential
  LABELS cpu upstream http differential TIMEOUT 120 EXE "${QVAC_GRID_TEST_PYTHON}"
  REQUIRES QVAC_GRID_TEST_UPSTREAM_SOURCE
  ARGS ${CMAKE_CURRENT_SOURCE_DIR}/runtime/server_info_differential.py
    --schema-probe $<TARGET_FILE:qvac_grid_server_info_smoke>)
qvac_grid_ctest(qvac_grid_server NAME qvac_grid_server_info_http_differential
  LABELS cpu upstream http differential TIMEOUT 120 EXE "${QVAC_GRID_TEST_PYTHON}"
  REQUIRES QVAC_GRID_TEST_INFO_NATIVE QVAC_GRID_TEST_INFO_UPSTREAM
  ARGS ${CMAKE_CURRENT_SOURCE_DIR}/runtime/server_info_differential.py)
qvac_grid_ctest(qvac_grid_http_auth_probe NAME qvac_grid_http_auth_differential
  LABELS cpu upstream http differential TIMEOUT 120 EXE "${QVAC_GRID_TEST_PYTHON}"
  REQUIRES QVAC_GRID_TEST_UPSTREAM_SOURCE
  ARGS ${CMAKE_CURRENT_SOURCE_DIR}/runtime/http_auth_differential.py
    $<TARGET_FILE:qvac_grid_http_auth_probe>)
qvac_grid_ctest(qvac_grid_http_route_probe NAME qvac_grid_http_route_differential
  LABELS cpu upstream http differential TIMEOUT 120 EXE "${QVAC_GRID_TEST_PYTHON}"
  REQUIRES QVAC_GRID_TEST_UPSTREAM_SOURCE
  ARGS ${CMAKE_CURRENT_SOURCE_DIR}/runtime/http_auth_differential.py
    $<TARGET_FILE:qvac_grid_http_auth_probe>
    $<TARGET_FILE:qvac_grid_http_route_probe> $<TARGET_FILE:qvac_grid_serving_tokenize_smoke>)
qvac_grid_ctest(qvac_grid_stop_regex_replay NAME qvac_grid_stop_regex_differential
  LABELS cpu upstream runtime sampling TIMEOUT 120
  EXE "${QVAC_GRID_TEST_PYTHON}"
  ARGS ${CMAKE_CURRENT_SOURCE_DIR}/runtime/stop_regex_differential.py
    $<TARGET_FILE:qvac_grid_stop_regex_replay>)
qvac_grid_ctest(qvac_grid_stop_regex_replay NAME qvac_grid_sampling_fields_http_differential
  LABELS cpu upstream http differential TIMEOUT 120 EXE "${QVAC_GRID_TEST_PYTHON}"
  REQUIRES QVAC_GRID_TEST_SAMPLING_HTTP_NATIVE QVAC_GRID_TEST_SAMPLING_HTTP_UPSTREAM
  ARGS ${CMAKE_CURRENT_SOURCE_DIR}/runtime/sampling_fields_http_differential.py)
qvac_grid_ctest(qvac_grid_request_features_replay NAME qvac_grid_request_features_differential
  LABELS cpu http differential EXE "${QVAC_GRID_TEST_PYTHON}"
  REQUIRES QVAC_GRID_TEST_UPSTREAM_SOURCE
  ARGS ${CMAKE_CURRENT_SOURCE_DIR}/runtime/request_features_differential.py
    $<TARGET_FILE:qvac_grid_request_features_replay>
    $<TARGET_FILE:qvac_grid_serving_tokenize_smoke>
    $<TARGET_FILE:qvac_grid_server_args_probe>)
qvac_grid_ctest(qvac_grid_server NAME qvac_grid_prefill_only_http_differential
  LABELS cpu upstream http differential TIMEOUT 180 EXE "${QVAC_GRID_TEST_PYTHON}"
  REQUIRES QVAC_GRID_TEST_PREFILL_HTTP_NATIVE QVAC_GRID_TEST_PREFILL_HTTP_UPSTREAM
  ARGS ${CMAKE_CURRENT_SOURCE_DIR}/runtime/prefill_only_http_differential.py)
qvac_grid_ctest(qvac_grid_server_args_probe NAME qvac_grid_server_args_differential
  LABELS cpu differential EXE "${QVAC_GRID_TEST_PYTHON}"
  REQUIRES QVAC_GRID_TEST_UPSTREAM_SOURCE
  ARGS ${CMAKE_CURRENT_SOURCE_DIR}/runtime/server_args_differential.py
    $<TARGET_FILE:qvac_grid_server_args_probe>)

qvac_grid_ctest(qvac_grid_server_args_probe NAME qvac_grid_server_args_profiles_differential
  LABELS cpu differential EXE "${QVAC_GRID_TEST_PYTHON}"
  REQUIRES QVAC_GRID_TEST_UPSTREAM_SOURCE
  ARGS ${CMAKE_CURRENT_SOURCE_DIR}/runtime/server_args_profiles_differential.py
    $<TARGET_FILE:qvac_grid_server_args_probe>)

qvac_grid_ctest(qvac_grid_scheduler_options_probe LABELS cpu
  ARGS --model-path dummy --artifacts dummy --context-length 8192
    --max-running-requests 17 --random-seed 1234 --reasoning-parser qwen3)
qvac_grid_ctest(qvac_grid_scheduler_options_probe NAME qvac_grid_scheduler_options_differential
  LABELS cpu differential upstream EXE "${QVAC_GRID_TEST_PYTHON}"
  REQUIRES QVAC_GRID_TEST_UPSTREAM_SOURCE
  ARGS ${CMAKE_CURRENT_SOURCE_DIR}/runtime/server_args_differential.py
    $<TARGET_FILE:qvac_grid_scheduler_options_probe>)
qvac_grid_ctest(qvac_grid_scheduler_options_probe NAME qvac_grid_scheduler_options_profiles_differential
  LABELS cpu differential upstream EXE "${QVAC_GRID_TEST_PYTHON}"
  REQUIRES QVAC_GRID_TEST_UPSTREAM_SOURCE
  ARGS ${CMAKE_CURRENT_SOURCE_DIR}/runtime/server_args_profiles_differential.py
    $<TARGET_FILE:qvac_grid_scheduler_options_probe>)
qvac_grid_ctest(qvac_grid_scheduler_options_probe NAME qvac_grid_cuda_graph_config_differential
  LABELS cpu differential upstream EXE "${QVAC_GRID_TEST_PYTHON}"
  REQUIRES QVAC_GRID_TEST_UPSTREAM_SOURCE
  ARGS ${CMAKE_CURRENT_SOURCE_DIR}/runtime/cuda_graph_config_differential.py
    $<TARGET_FILE:qvac_grid_scheduler_options_probe>)

qvac_grid_ctest(qvac_grid_request_ownership_smoke LABELS cpu runtime scheduler)
qvac_grid_ctest(qvac_grid_request_ownership_smoke
  NAME qvac_grid_request_ownership_target_differential LABELS cpu runtime scheduler upstream differential
  EXE "${QVAC_GRID_TEST_PYTHON}" TIMEOUT 30 REQUIRES QVAC_GRID_TEST_UPSTREAM_SOURCE
  ARGS ${CMAKE_CURRENT_SOURCE_DIR}/runtime/request_ownership_differential.py
    $<TARGET_FILE:qvac_grid_request_ownership_smoke>)
qvac_grid_ctest(qvac_grid_grammar_manager_smoke LABELS cpu constrained TIMEOUT 30)
qvac_grid_ctest(qvac_grid_grammar_sync_smoke LABELS cpu constrained ipc TIMEOUT 30)
qvac_grid_ctest(qvac_grid_grammar_manager_smoke NAME qvac_grid_grammar_queue_differential
  LABELS cpu constrained differential EXE "${QVAC_GRID_TEST_PYTHON}"
  REQUIRES QVAC_GRID_TEST_UPSTREAM_SOURCE
  ARGS ${CMAKE_CURRENT_SOURCE_DIR}/runtime/grammar_queue_differential.py
    $<TARGET_FILE:qvac_grid_grammar_manager_smoke>)
qvac_grid_ctest(qvac_grid_request_probe NAME qvac_grid_request_differential
  LABELS cpu http sampling differential upstream EXE "${QVAC_GRID_TEST_PYTHON}"
  REQUIRES QVAC_GRID_TEST_UPSTREAM_VENV
  ARGS ${CMAKE_CURRENT_SOURCE_DIR}/runtime/request_admission_differential.py
    $<TARGET_FILE:qvac_grid_request_probe>)

qvac_grid_ctest(qvac_grid_sample_cap_probe NAME qvac_grid_sample_cap_differential
  LABELS cpu http sampling differential upstream EXE "${QVAC_GRID_TEST_PYTHON}"
  REQUIRES QVAC_GRID_TEST_UPSTREAM_SOURCE
  ARGS ${CMAKE_CURRENT_SOURCE_DIR}/runtime/sample_cap_differential.py
    $<TARGET_FILE:qvac_grid_sample_cap_probe>
    $<TARGET_FILE:qvac_grid_serving_tokenize_smoke>
    $<TARGET_FILE:qvac_grid_server_args_probe>)

# --- No inputs, no GPU ------------------------------------------------------
qvac_grid_ctest(qvac_grid_observability_smoke LABELS cpu http metrics)
qvac_grid_ctest(qvac_grid_dsv4_pool_configurator_smoke LABELS cpu deepseek memory)
qvac_grid_ctest(qvac_grid_dsv4_pool_configurator_smoke NAME qvac_grid_dsv4_pool_configurator_differential
  LABELS cpu deepseek memory differential EXE "${QVAC_GRID_TEST_PYTHON}"
  REQUIRES QVAC_GRID_TEST_UPSTREAM_SOURCE
  ARGS ${CMAKE_CURRENT_SOURCE_DIR}/runtime/dsv4_pool_configurator_differential.py
    $<TARGET_FILE:qvac_grid_dsv4_pool_configurator_smoke>)
qvac_grid_ctest(qvac_grid_observability_smoke NAME qvac_grid_observability_differential
  LABELS cpu http metrics differential EXE "${QVAC_GRID_TEST_PYTHON}"
  REQUIRES QVAC_GRID_TEST_UPSTREAM_SOURCE
  ARGS ${CMAKE_CURRENT_SOURCE_DIR}/runtime/observability_differential.py
    $<TARGET_FILE:qvac_grid_observability_smoke>)
qvac_grid_ctest(qvac_grid_serving_tokenize_smoke LABELS cpu http)
qvac_grid_ctest(qvac_grid_serving_tokenize_chat_replay NAME qvac_grid_serving_tokenize_chat_differential
  LABELS cpu http differential EXE "${QVAC_GRID_TEST_PYTHON}"
  REQUIRES QVAC_GRID_TEST_UPSTREAM_SOURCE QVAC_GRID_TEST_QWEN3_5_MODEL
  ARGS ${CMAKE_CURRENT_SOURCE_DIR}/runtime/serving_tokenize_chat_differential.py
    $<TARGET_FILE:qvac_grid_serving_tokenize_chat_replay>)
qvac_grid_ctest(qvac_grid_serving_tokenize_smoke NAME qvac_grid_serving_tokenize_differential
  LABELS cpu http differential EXE "${QVAC_GRID_TEST_PYTHON}"
  REQUIRES QVAC_GRID_TEST_UPSTREAM_SOURCE
  ARGS ${CMAKE_CURRENT_SOURCE_DIR}/runtime/serving_tokenize_differential.py
    $<TARGET_FILE:qvac_grid_serving_tokenize_smoke>)
qvac_grid_ctest(qvac_grid_http_backpressure_smoke LABELS cpu)
qvac_grid_ctest(qvac_grid_http_tool_schema_smoke LABELS cpu reference
  ARGS ${PROJECT_SOURCE_DIR}/tests/runtime/tool-schema-goldens.json)
qvac_grid_ctest(qvac_grid_http_chat_serialization_smoke LABELS cpu)
qvac_grid_ctest(qvac_grid_http_responses_smoke LABELS cpu http reference)
qvac_grid_ctest(qvac_grid_http_responses_smoke NAME qvac_grid_responses_http_differential
  LABELS cpu upstream http differential TIMEOUT 120 EXE "${QVAC_GRID_TEST_PYTHON}"
  REQUIRES QVAC_GRID_TEST_RESPONSES_HTTP_NATIVE QVAC_GRID_TEST_RESPONSES_HTTP_UPSTREAM
  ARGS ${CMAKE_CURRENT_SOURCE_DIR}/runtime/responses_http_differential.py)
qvac_grid_ctest(qvac_grid_http_chat_serialization_smoke
  NAME qvac_grid_http_chat_serialization_differential LABELS cpu differential
  EXE "${QVAC_GRID_TEST_PYTHON}"
  REQUIRES QVAC_GRID_TEST_UPSTREAM_SOURCE
  ARGS ${CMAKE_CURRENT_SOURCE_DIR}/runtime/http_chat_serialization_differential.py
    $<TARGET_FILE:qvac_grid_http_chat_serialization_smoke>)
qvac_grid_ctest(qvac_grid_schedule_policy_replay
  NAME qvac_grid_schedule_policy_differential LABELS cpu differential
  EXE "${QVAC_GRID_TEST_PYTHON}" REQUIRES QVAC_GRID_TEST_UPSTREAM_SOURCE
  ARGS ${CMAKE_CURRENT_SOURCE_DIR}/runtime/schedule_policy_differential.py
    $<TARGET_FILE:qvac_grid_schedule_policy_replay>)
qvac_grid_ctest(qvac_grid_deepseek_scheduler_replay
  NAME qvac_grid_deepseek_scheduler_differential LABELS cpu deepseek differential upstream
  EXE "${QVAC_GRID_TEST_PYTHON}" REQUIRES QVAC_GRID_TEST_UPSTREAM_SOURCE
  ARGS ${CMAKE_CURRENT_SOURCE_DIR}/deepseek/deepseek_scheduler_differential.py
    $<TARGET_FILE:qvac_grid_deepseek_scheduler_replay>)
qvac_grid_ctest(qvac_grid_prefill_reservation_replay
  NAME qvac_grid_prefill_reservation_differential LABELS cpu differential
  EXE "${QVAC_GRID_TEST_PYTHON}" REQUIRES QVAC_GRID_TEST_UPSTREAM_SOURCE
  ARGS ${CMAKE_CURRENT_SOURCE_DIR}/runtime/prefill_reservation_differential.py
    $<TARGET_FILE:qvac_grid_prefill_reservation_replay>)
qvac_grid_ctest(qvac_grid_prefill_delayer LABELS cpu scheduler)
qvac_grid_ctest(qvac_grid_prefill_delayer_replay
  NAME qvac_grid_prefill_delayer_differential LABELS cpu differential
  EXE "${QVAC_GRID_TEST_PYTHON}" REQUIRES QVAC_GRID_TEST_UPSTREAM_SOURCE
  ARGS ${CMAKE_CURRENT_SOURCE_DIR}/runtime/prefill_delayer_differential.py
    $<TARGET_FILE:qvac_grid_prefill_delayer_replay>)
qvac_grid_ctest(qvac_grid_inflight_finish_replay
  NAME qvac_grid_inflight_finish_differential LABELS cpu differential
  EXE "${QVAC_GRID_TEST_PYTHON}" REQUIRES QVAC_GRID_TEST_UPSTREAM_SOURCE
  ARGS ${CMAKE_CURRENT_SOURCE_DIR}/runtime/inflight_finish_differential.py
    $<TARGET_FILE:qvac_grid_inflight_finish_replay>)
qvac_grid_ctest(qvac_grid_scheduler_overlap_order_replay
  NAME qvac_grid_scheduler_overlap_order_differential LABELS cpu differential
  EXE "${QVAC_GRID_TEST_PYTHON}" REQUIRES QVAC_GRID_TEST_UPSTREAM_SOURCE
  ARGS ${CMAKE_CURRENT_SOURCE_DIR}/runtime/overlap_order_differential.py
    $<TARGET_FILE:qvac_grid_scheduler_overlap_order_replay> @QWEN3_5_MODEL@)
qvac_grid_ctest(qvac_grid_scheduler_overlap_order_replay
  NAME qvac_grid_scheduler_chunk_collection_order LABELS cpu runtime scheduler
  ARGS @QWEN3_5_MODEL@ --chunks)
qvac_grid_ctest(qvac_grid_scheduler_overlap_order_replay
  NAME qvac_grid_scheduler_speculative_prefill_order LABELS cpu runtime scheduler differential
  EXE "${QVAC_GRID_TEST_PYTHON}" REQUIRES QVAC_GRID_TEST_UPSTREAM_SOURCE
  ARGS ${CMAKE_CURRENT_SOURCE_DIR}/runtime/overlap_order_differential.py
    $<TARGET_FILE:qvac_grid_scheduler_overlap_order_replay> @QWEN3_5_MODEL@ --speculative-prefill)
qvac_grid_ctest(qvac_grid_scheduler_overlap_order_replay
  NAME qvac_grid_scheduler_sample_order LABELS cpu runtime model
  ARGS @QWEN3_5_MODEL@ --sampled-penalty)
qvac_grid_ctest(qvac_grid_scheduler_overlap_order_replay
  NAME qvac_grid_scheduler_normal_order_differential LABELS cpu differential
  EXE "${QVAC_GRID_TEST_PYTHON}" REQUIRES QVAC_GRID_TEST_UPSTREAM_SOURCE
  ARGS ${CMAKE_CURRENT_SOURCE_DIR}/runtime/overlap_order_differential.py
    $<TARGET_FILE:qvac_grid_scheduler_overlap_order_replay> @QWEN3_5_MODEL@ --normal)
qvac_grid_ctest(qvac_grid_scheduler_overlap_order_replay
  NAME qvac_grid_scheduler_device_prefill_decode_order LABELS cpu runtime scheduler differential
  EXE "${QVAC_GRID_TEST_PYTHON}" REQUIRES QVAC_GRID_TEST_UPSTREAM_SOURCE
  ARGS ${CMAKE_CURRENT_SOURCE_DIR}/runtime/overlap_order_differential.py
    $<TARGET_FILE:qvac_grid_scheduler_overlap_order_replay> @QWEN3_5_MODEL@ --device-prefill-decode)
qvac_grid_ctest(qvac_grid_scheduler_overlap_order_replay
  NAME qvac_grid_scheduler_target_consecutive_prefill_order LABELS cpu runtime scheduler differential upstream
  EXE "${QVAC_GRID_TEST_PYTHON}" REQUIRES QVAC_GRID_TEST_UPSTREAM_SOURCE
  ARGS ${CMAKE_CURRENT_SOURCE_DIR}/runtime/overlap_order_differential.py
    $<TARGET_FILE:qvac_grid_scheduler_overlap_order_replay> @QWEN3_5_MODEL@ --consecutive-prefills)
qvac_grid_ctest(qvac_grid_scheduler_overlap_order_replay
  NAME qvac_grid_scheduler_target_consecutive_prefill_trace LABELS cpu runtime scheduler differential upstream
  EXE "${QVAC_GRID_TEST_PYTHON}" REQUIRES QVAC_GRID_TEST_UPSTREAM_SOURCE
  ARGS ${CMAKE_CURRENT_SOURCE_DIR}/runtime/overlap_order_differential.py
    $<TARGET_FILE:qvac_grid_scheduler_overlap_order_replay> @QWEN3_5_MODEL@ --consecutive-prefills --trace-phases)
qvac_grid_ctest(qvac_grid_scheduler_overlap_order_replay
  NAME qvac_grid_scheduler_target_overlap_after_prefill_order LABELS cpu runtime scheduler differential upstream
  EXE "${QVAC_GRID_TEST_PYTHON}" REQUIRES QVAC_GRID_TEST_UPSTREAM_SOURCE
  ARGS ${CMAKE_CURRENT_SOURCE_DIR}/runtime/overlap_order_differential.py
    $<TARGET_FILE:qvac_grid_scheduler_overlap_order_replay> @QWEN3_5_MODEL@ --overlap-after-prefill)
qvac_grid_ctest(qvac_grid_scheduler_overlap_order_replay
  NAME qvac_grid_scheduler_target_consecutive_overlap_after_prefill_order LABELS cpu runtime scheduler differential upstream
  EXE "${QVAC_GRID_TEST_PYTHON}" REQUIRES QVAC_GRID_TEST_UPSTREAM_SOURCE
  ARGS ${CMAKE_CURRENT_SOURCE_DIR}/runtime/overlap_order_differential.py
    $<TARGET_FILE:qvac_grid_scheduler_overlap_order_replay> @QWEN3_5_MODEL@ --consecutive-prefills --overlap-after-prefill)
qvac_grid_ctest(qvac_grid_scheduler_overlap_order_replay
  NAME qvac_grid_scheduler_mixed_overlap_order_differential LABELS cpu runtime scheduler differential
  EXE "${QVAC_GRID_TEST_PYTHON}" REQUIRES QVAC_GRID_TEST_UPSTREAM_SOURCE
  ARGS ${CMAKE_CURRENT_SOURCE_DIR}/runtime/overlap_order_differential.py
    $<TARGET_FILE:qvac_grid_scheduler_overlap_order_replay> @QWEN3_5_MODEL@ --mixed)
qvac_grid_ctest(qvac_grid_decode_capacity_replay
  NAME qvac_grid_decode_capacity_differential LABELS cpu differential
  EXE "${QVAC_GRID_TEST_PYTHON}" REQUIRES QVAC_GRID_TEST_UPSTREAM_SOURCE
  ARGS ${CMAKE_CURRENT_SOURCE_DIR}/runtime/decode_capacity_differential.py
    $<TARGET_FILE:qvac_grid_decode_capacity_replay>)
qvac_grid_ctest(qvac_grid_decode_graph_schedule_smoke NAME qvac_grid_dp_decode_graph_differential
  LABELS cpu runtime cuda_graph dp_attention upstream differential
  EXE "${QVAC_GRID_TEST_PYTHON}"
  ARGS "${CMAKE_CURRENT_SOURCE_DIR}/runtime/dp_decode_graph_differential.py"
    $<TARGET_FILE:qvac_grid_decode_graph_schedule_smoke>)
qvac_grid_ctest(qvac_grid_decode_graph_schedule_smoke
  NAME qvac_grid_decode_graph_defaults_differential LABELS cpu differential
  EXE "${QVAC_GRID_TEST_PYTHON}" REQUIRES QVAC_GRID_TEST_UPSTREAM_SOURCE
  ARGS ${CMAKE_CURRENT_SOURCE_DIR}/runtime/decode_graph_defaults_differential.py
    $<TARGET_FILE:qvac_grid_decode_graph_schedule_smoke>)
add_test(NAME qvac_grid_tvm_ffi_flags
  COMMAND "${CMAKE_COMMAND}" -P "${PROJECT_SOURCE_DIR}/tests/tvm_ffi_flags_test.cmake")
set_tests_properties(qvac_grid_tvm_ffi_flags PROPERTIES LABELS "cpu;build;reference" TIMEOUT 30)
foreach(target
    qvac_grid_autotune_tp_smoke qvac_grid_autotune_device_tables_smoke
    qvac_grid_qwen3_5_tp_config_smoke qvac_grid_linear_partition_smoke
    qvac_grid_qwen3_5_attention_selection_smoke
    qvac_grid_speculative_decoding_smoke qvac_grid_kernel_manifest_selection_smoke
    qvac_grid_kernel_manifest_integrity_smoke qvac_grid_parallel_config_smoke
    qvac_grid_http_serving_smoke qvac_grid_http_socket_smoke
    qvac_grid_http_event_signal_smoke qvac_grid_http_intake_smoke
    qvac_grid_runtime_interfaces_smoke
    qvac_grid_attention_backend_smoke
    qvac_grid_model_runner_own_cache_smoke
    qvac_grid_request_to_token_pool_smoke qvac_grid_paged_attention_kv_pool_smoke
    qvac_grid_mamba_state_pool_smoke qvac_grid_kv_cache_configurator_smoke
    qvac_grid_replayssm_spec_smoke
    qvac_grid_decode_graph_schedule_smoke
    qvac_grid_qsa_decode_schedule_smoke
    qvac_grid_memory_defaults_smoke qvac_grid_server_memory_args_smoke
    qvac_grid_scheduler_smoke
    qvac_grid_scheduler_ipc_smoke qvac_grid_qwen_runtime_topology_smoke
    qvac_grid_scheduler_loop_smoke qvac_grid_qwen_tp_model_worker_smoke
    qvac_grid_qwen_dp_attention_smoke
    qvac_grid_deepseek_v4_dspark_smoke qvac_grid_deepseek_v4_mhc_prewarm_smoke
    qvac_grid_model_adapter_table_smoke qvac_grid_registry_manifest_selection_smoke
    qvac_grid_unified_radix_cache_smoke
    qvac_grid_triton_specialization_smoke qvac_grid_flashinfer_allreduce_tuning_smoke
    qvac_grid_marlin_moe_block_size_smoke qvac_grid_humming_launcher_smoke
    qvac_grid_deepseek_v4_attention_stream_policy_smoke
    qvac_grid_deepseek_v41_low_ratio_stream_policy_smoke
    qvac_grid_deep_gemm_bf16_config_smoke
    qvac_grid_mamba_no_buffer_smoke qvac_grid_mamba_radix_cache_strategy_smoke
    qvac_grid_full_prefix_cache_smoke qvac_grid_hybrid_prefix_cache_smoke qvac_grid_custom_all_reduce_v2_config_smoke
    qvac_grid_finish_state_smoke qvac_grid_request_manager_smoke
    qvac_grid_rank_consensus_checker_smoke qvac_grid_swa_token_to_kv_pool_allocator_smoke)
  qvac_grid_ctest(${target} LABELS cpu)
endforeach()

qvac_grid_ctest(qvac_grid_deepseek_v4_attention_backend_smoke LABELS cpu deepseek runtime)
qvac_grid_ctest(qvac_grid_chat_parser_selection_smoke LABELS cpu http)
qvac_grid_ctest(qvac_grid_glm_tool_call_parser_smoke LABELS cpu http)
qvac_grid_ctest(qvac_grid_dsa_kpool_warmup_smoke LABELS cpu attention runtime)
qvac_grid_ctest(qvac_grid_triton_serving_prewarm_smoke LABELS cpu attention deepseek speculative dflash runtime)
qvac_grid_ctest(qvac_grid_kv_memory_profile_trace_smoke LABELS gpu runtime memory GPUS 1)
qvac_grid_ctest(qvac_grid_mamba_temporal_copy_smoke LABELS cpu runtime memory)
qvac_grid_ctest(qvac_grid_mamba_temporal_copy_smoke
  NAME qvac_grid_mamba_temporal_copy_graph LABELS gpu runtime memory cuda_graph
  GPUS 1 ARGS --cuda)
qvac_grid_ctest(qvac_grid_attention_backend_defaults_replay
  NAME qvac_grid_attention_backend_defaults_differential LABELS cpu upstream differential
  EXE "${QVAC_GRID_TEST_PYTHON}" REQUIRES QVAC_GRID_TEST_UPSTREAM_SOURCE
  ARGS ${CMAKE_CURRENT_SOURCE_DIR}/runtime/attention_backend_defaults_differential.py
    $<TARGET_FILE:qvac_grid_attention_backend_defaults_replay>)
qvac_grid_ctest(qvac_grid_kernel_backend_defaults_replay
  NAME qvac_grid_kernel_backend_defaults_differential LABELS cpu upstream differential
  EXE "${QVAC_GRID_TEST_PYTHON}" REQUIRES QVAC_GRID_TEST_UPSTREAM_SOURCE
  ARGS ${CMAKE_CURRENT_SOURCE_DIR}/runtime/kernel_backend_defaults_differential.py
    $<TARGET_FILE:qvac_grid_kernel_backend_defaults_replay>)
qvac_grid_ctest(qvac_grid_attention_backend_smoke
  NAME qvac_grid_attention_backend_differential LABELS cpu upstream differential
  EXE "${QVAC_GRID_TEST_PYTHON}" REQUIRES QVAC_GRID_TEST_UPSTREAM_SOURCE
  ARGS ${CMAKE_CURRENT_SOURCE_DIR}/runtime/attention_backend_differential.py
    $<TARGET_FILE:qvac_grid_attention_backend_smoke>)
qvac_grid_ctest(qvac_grid_attention_backend_smoke
  NAME qvac_grid_attention_metadata_differential LABELS cpu upstream differential attention speculative
  EXE "${QVAC_GRID_TEST_PYTHON}" REQUIRES QVAC_GRID_TEST_UPSTREAM_SOURCE
  ARGS ${CMAKE_CURRENT_SOURCE_DIR}/runtime/spec_attention_metadata_differential.py
    $<TARGET_FILE:qvac_grid_attention_backend_smoke>)
qvac_grid_ctest(qvac_grid_attention_registry_smoke LABELS cpu runtime attention)
qvac_grid_ctest(qvac_grid_memory_pool_build_smoke LABELS cpu runtime pools)
qvac_grid_ctest(qvac_grid_attention_registry_smoke
  NAME qvac_grid_attention_registry_differential LABELS cpu upstream differential attention
  EXE "${QVAC_GRID_TEST_PYTHON}" REQUIRES QVAC_GRID_TEST_UPSTREAM_SOURCE
  ARGS ${CMAKE_CURRENT_SOURCE_DIR}/runtime/attention_registry_differential.py
    $<TARGET_FILE:qvac_grid_attention_registry_smoke>)
qvac_grid_ctest(qvac_grid_deep_gemm_fp8_config_smoke LABELS cpu deepseek reference)
qvac_grid_ctest(qvac_grid_deep_gemm_sm100_fp8_config_smoke LABELS cpu kernels reference)
qvac_grid_ctest(qvac_grid_model_runner_deferred_pool_smoke GPUS 1 LABELS gpu runtime)
# SchedulerLoop over a scripted worker (no weights): a stop-token finish under
# KV pressure rides the next decode after retraction; releases apply once.
qvac_grid_ctest(qvac_grid_scheduler_loop_release_smoke GPUS 1 LABELS gpu runtime model
  TIMEOUT 900 ARGS @QWEN3_5_MODEL@)
if(TARGET qvac_grid_retraction_fixture_worker)
  qvac_grid_ctest(qvac_grid_speculative_retraction_replay LABELS cpu runtime speculative lifecycle
    REQUIRES QVAC_GRID_TEST_RETRACTION_MODEL)
  qvac_grid_ctest(qvac_grid_retraction_fixture_worker NAME qvac_grid_dspark_retraction_resume
    GPUS 8 LABELS gpu runtime speculative lifecycle TIMEOUT 1800
    EXE "${QVAC_GRID_TEST_PYTHON}"
    REQUIRES QVAC_GRID_TEST_RETRACTION_COMMAND QVAC_GRID_TEST_RETRACTION_PROMPT QVAC_GRID_TEST_OUTPUT
    ARGS ${CMAKE_CURRENT_SOURCE_DIR}/runtime/dspark_retraction_resume.py
      $<TARGET_FILE:qvac_grid_server> $<TARGET_FILE:qvac_grid_retraction_fixture_worker>)
endif()
qvac_grid_ctest(qvac_grid_request_length_smoke LABELS cpu reference)
qvac_grid_ctest(qvac_grid_request_generation_replay
  NAME qvac_grid_request_generation_differential LABELS cpu upstream TIMEOUT 120
  EXE "${QVAC_GRID_TEST_PYTHON}"
  ARGS ${CMAKE_CURRENT_SOURCE_DIR}/runtime/request_generation_differential.py
    $<TARGET_FILE:qvac_grid_request_generation_replay>)
qvac_grid_ctest(qvac_grid_mamba_extend_capacity_smoke LABELS cpu runtime reference)
qvac_grid_ctest(qvac_grid_prefill_admission_blocked_smoke LABELS cpu runtime reference)
qvac_grid_ctest(qvac_grid_grammar_accept_replay
  NAME qvac_grid_grammar_accept_differential LABELS cpu upstream TIMEOUT 120
  EXE "${QVAC_GRID_TEST_PYTHON}"
  ARGS ${CMAKE_CURRENT_SOURCE_DIR}/runtime/grammar_accept_differential.py
    $<TARGET_FILE:qvac_grid_grammar_accept_replay>)
qvac_grid_ctest(qvac_grid_admission_budget_replay NAME qvac_grid_admission_budget_differential
  LABELS cpu upstream TIMEOUT 120 EXE "${QVAC_GRID_TEST_PYTHON}"
  ARGS ${CMAKE_CURRENT_SOURCE_DIR}/runtime/admission_budget_differential.py
    $<TARGET_FILE:qvac_grid_admission_budget_replay>)

qvac_grid_ctest(qvac_grid_torch_sampling_replay
  NAME qvac_grid_torch_sampling_differential LABELS cpu upstream TIMEOUT 120
  EXE "${QVAC_GRID_TEST_PYTHON}"
  ARGS ${CMAKE_CURRENT_SOURCE_DIR}/runtime/torch_sampling_differential.py
    $<TARGET_FILE:qvac_grid_torch_sampling_replay>)
qvac_grid_ctest(qvac_grid_cuda_graph_warmup_smoke LABELS cpu runtime reference)
qvac_grid_ctest(qvac_grid_aot_library_isolation_smoke LABELS cpu
  ARGS $<TARGET_FILE:qvac_grid_aot_library_isolation_1> $<TARGET_FILE:qvac_grid_aot_library_isolation_2>)
# Build tooling: package staging syncs prebuilt packages (QVAC_GRID_PACKAGE_DIR)
# into the build tree.
add_test(NAME qvac_grid_stage_packages_test
  COMMAND "${CMAKE_COMMAND}"
    "-DQVAC_GRID_STAGE_SCRIPT=${PROJECT_SOURCE_DIR}/cmake/QvacGridStagePackages.cmake"
    "-DQVAC_GRID_TEST_DIR=${PROJECT_BINARY_DIR}/stage_packages_test"
    -P "${CMAKE_CURRENT_SOURCE_DIR}/stage_packages_test.cmake")
set_tests_properties(qvac_grid_stage_packages_test PROPERTIES LABELS cpu TIMEOUT 60)

add_test(NAME qvac_grid_test_input_skip
  COMMAND "${CMAKE_COMMAND}"
    "-DQVAC_GRID_RUN_TEST_SCRIPT=${CMAKE_CURRENT_SOURCE_DIR}/run_test.cmake"
    "-DQVAC_GRID_TEST_DIR=${PROJECT_BINARY_DIR}/test_input_skip"
    -P "${CMAKE_CURRENT_SOURCE_DIR}/run_test_inputs_test.cmake")
set_tests_properties(qvac_grid_test_input_skip PROPERTIES LABELS cpu TIMEOUT 60)

# The committed license inventory must match the package templates: every
# kernel classified, no NVIDIA DSL runtime packaged (tools/aot/license_inventory.py).
if(Python3_FOUND)
  if(TARGET qvac_grid_install_registry_probe)
    add_test(NAME qvac_grid_installed_layout
      COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/runtime/installed_layout_test.py"
        --cmake "${CMAKE_COMMAND}" --build-dir "${PROJECT_BINARY_DIR}"
        --source-dir "${PROJECT_SOURCE_DIR}" --configuration "$<CONFIG>"
        --registry-source "${QVAC_GRID_MODEL_REGISTRY_FILE}"
        --specs-dir "${QVAC_GRID_KERNEL_SPECS_DIR}"
        --artifact-target "${QVAC_GRID_ARTIFACT_TARGET}"
        --registry-probe $<TARGET_FILE:qvac_grid_install_registry_probe>)
    set_tests_properties(qvac_grid_installed_layout PROPERTIES
      LABELS "cpu;install" TIMEOUT 180 SKIP_RETURN_CODE 77 RUN_SERIAL TRUE)
  endif()
  add_test(NAME qvac_grid_refactor_gate
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/tools/refactor_gate/test_gate.py")
  set_tests_properties(qvac_grid_refactor_gate PROPERTIES LABELS "cpu;tools" TIMEOUT 60)
  add_test(NAME qvac_grid_ctest_registration
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/tests/runtime/ctest_registration_test.py")
  set_tests_properties(qvac_grid_ctest_registration PROPERTIES LABELS cpu TIMEOUT 60
    SKIP_REGULAR_EXPRESSION "QVAC_GRID_TEST_SKIPPED")
  if(TARGET qvac_grid_decode_graph_schedule_smoke)
    add_test(NAME qvac_grid_decode_graph_schedule_differential
      COMMAND "${Python3_EXECUTABLE}"
        "${PROJECT_SOURCE_DIR}/tests/runtime/decode_graph_schedule_differential.py"
        --native $<TARGET_FILE:qvac_grid_decode_graph_schedule_smoke>)
    set_tests_properties(qvac_grid_decode_graph_schedule_differential PROPERTIES
      LABELS "cpu;upstream" TIMEOUT 60 SKIP_RETURN_CODE 77)
  endif()
  add_test(NAME qvac_grid_allocator_shape_stress_tool
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/tests/runtime/allocator_shape_stress_test.py")
  set_tests_properties(qvac_grid_allocator_shape_stress_tool PROPERTIES LABELS cpu TIMEOUT 60)
  add_test(NAME qvac_grid_allocator_shape_stress
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/tests/integration/allocator_shape_stress.py")
  set_tests_properties(qvac_grid_allocator_shape_stress PROPERTIES
    LABELS "model;gpu;slow" TIMEOUT 7200 RESOURCE_LOCK gpu
    SKIP_REGULAR_EXPRESSION "QVAC_GRID_TEST_SKIPPED"
    ENVIRONMENT "CUDA_DISABLE_PTX_JIT=1")
  add_test(NAME qvac_grid_autotune_package
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/tests/runtime/autotune_package_test.py")
  set_tests_properties(qvac_grid_autotune_package PROPERTIES LABELS "cpu;reference;autotune" TIMEOUT 60)
  add_test(NAME qvac_grid_jit_specs_from_cache
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/tests/runtime/jit_specs_from_cache_test.py")
  set_tests_properties(qvac_grid_jit_specs_from_cache PROPERTIES LABELS "cpu;reference" TIMEOUT 60)
  add_test(NAME qvac_grid_traffic_parity_arguments
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/tests/runtime/traffic_parity_arguments_test.py")
  set_tests_properties(qvac_grid_traffic_parity_arguments PROPERTIES LABELS "cpu;reference" TIMEOUT 60)
  add_test(NAME qvac_grid_traffic_parity_cleanup
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/tests/runtime/traffic_parity_cleanup_test.py")
  set_tests_properties(qvac_grid_traffic_parity_cleanup PROPERTIES
    LABELS "cpu;reference" TIMEOUT 60 SKIP_RETURN_CODE 77)
  add_test(NAME qvac_grid_correctness_matrix
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/tests/runtime/correctness_matrix_test.py")
  set_tests_properties(qvac_grid_correctness_matrix PROPERTIES LABELS "cpu;reference" TIMEOUT 60)
  add_test(NAME qvac_grid_flashinfer_policy_persistence
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/tests/runtime/flashinfer_policy_persistence_test.py")
  set_tests_properties(qvac_grid_flashinfer_policy_persistence PROPERTIES
    LABELS "cpu;reference;autotune" TIMEOUT 60
    SKIP_REGULAR_EXPRESSION "QVAC_GRID_TEST_SKIPPED")
  add_test(NAME qvac_grid_flashinfer_policy_restart
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/tests/qwen3_5/flashinfer_policy_restart_test.py")
  set_tests_properties(qvac_grid_flashinfer_policy_restart PROPERTIES
    LABELS "gpu;reference;autotune" TIMEOUT 3600 RESOURCE_LOCK gpu
    SKIP_REGULAR_EXPRESSION "QVAC_GRID_TEST_SKIPPED"
    ENVIRONMENT "CUDA_DISABLE_PTX_JIT=1")
  add_test(NAME qvac_grid_batched_prefix_cache_tool
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/tests/runtime/batched_prefix_cache_test.py")
  set_tests_properties(qvac_grid_batched_prefix_cache_tool PROPERTIES LABELS "cpu;prefix_cache" TIMEOUT 60)
  add_test(NAME qvac_grid_flashinfer_runtime_policy COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/tests/runtime/flashinfer_runtime_test.py")
  set_tests_properties(qvac_grid_flashinfer_runtime_policy PROPERTIES LABELS "cpu;runtime_compile" TIMEOUT 60)
  add_test(NAME qvac_grid_fixed_shape_tool
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/tests/runtime/fixed_shape_tool_test.py")
  set_tests_properties(qvac_grid_fixed_shape_tool PROPERTIES LABELS cpu TIMEOUT 60)
  add_test(NAME qvac_grid_token_corpus_tool
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/tests/runtime/token_corpus_test.py")
  set_tests_properties(qvac_grid_token_corpus_tool PROPERTIES LABELS cpu TIMEOUT 60)
  add_test(NAME qvac_grid_serving_evidence_tool
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/tests/runtime/serving_evidence_test.py")
  set_tests_properties(qvac_grid_serving_evidence_tool PROPERTIES LABELS cpu TIMEOUT 60)
  add_test(NAME qvac_grid_campaign_adapter
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/tests/runtime/campaign_adapter_test.py")
  set_tests_properties(qvac_grid_campaign_adapter PROPERTIES LABELS cpu TIMEOUT 60)
  add_test(NAME qvac_grid_benchmark_gate_http_tool
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/tests/runtime/benchmark_gate_http_test.py")
  set_tests_properties(qvac_grid_benchmark_gate_http_tool PROPERTIES LABELS cpu TIMEOUT 60)
  add_test(NAME qvac_grid_qualification_campaign_tool
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/tests/runtime/qualification_campaign_test.py")
  set_tests_properties(qvac_grid_qualification_campaign_tool PROPERTIES LABELS cpu TIMEOUT 60)
  add_test(NAME qvac_grid_sampling_distribution_tool
    COMMAND "${Python3_EXECUTABLE}"
      "${PROJECT_SOURCE_DIR}/tests/runtime/sampling_distribution_test.py")
  set_tests_properties(qvac_grid_sampling_distribution_tool PROPERTIES LABELS cpu TIMEOUT 60)
  add_test(NAME qvac_grid_shared_code_policy
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/tests/runtime/shared_code_policy_test.py")
  set_tests_properties(qvac_grid_shared_code_policy PROPERTIES LABELS cpu TIMEOUT 60)
  add_test(NAME qvac_grid_decode_window_analysis
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/tests/runtime/decode_window_analysis_test.py")
  set_tests_properties(qvac_grid_decode_window_analysis PROPERTIES LABELS "cpu;reference" TIMEOUT 60)
  add_test(NAME qvac_grid_environment_policy
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/tests/runtime/environment_policy_test.py")
  set_tests_properties(qvac_grid_environment_policy PROPERTIES LABELS cpu TIMEOUT 60)
  add_test(NAME qvac_grid_kv_cache_configurator_differential
    COMMAND "${Python3_EXECUTABLE}"
      "${PROJECT_SOURCE_DIR}/tools/upstream_reference/memory_sizing_reference.py"
      --check-native $<TARGET_FILE:qvac_grid_kv_cache_configurator_smoke>)
  set_tests_properties(qvac_grid_kv_cache_configurator_differential PROPERTIES
    LABELS "cpu;reference" TIMEOUT 60)
  # Package builds from kernels/packages templates (tools/aot/build_package.py)
  # and the template refresh, on a synthetic template and fake build outputs.
  add_test(NAME qvac_grid_build_package_tool
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/tests/kernels/build_package_test.py")
  set_tests_properties(qvac_grid_build_package_tool PROPERTIES LABELS "cpu;build" TIMEOUT 60)
  add_test(NAME qvac_grid_assemble_package_tool
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/tests/kernels/assemble_package_test.py")
  set_tests_properties(qvac_grid_assemble_package_tool PROPERTIES LABELS "cpu;build" TIMEOUT 60)
  # For every target, the template a build packages from lists exactly the
  # spec entries of its package and target.
  add_test(NAME qvac_grid_package_templates
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/tests/kernels/package_templates_test.py")
  set_tests_properties(qvac_grid_package_templates PROPERTIES LABELS "cpu;build" TIMEOUT 60)
  # These tests audit committed production templates, regardless of the
  # opt-in recipe directory used to build an experimental target package.
  set_tests_properties(qvac_grid_package_templates qvac_grid_flashinfer_runtime_policy
    PROPERTIES ENVIRONMENT "QVAC_GRID_KERNEL_SPECS_DIR=${PROJECT_SOURCE_DIR}/kernels/specs")
  # The compile sidecar's generated kernel package key follows the content of
  # the source it is extracted from (a patched or different tree).
  add_test(NAME qvac_grid_kernel_package_key
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/tests/kernels/kernel_package_key_test.py")
  set_tests_properties(qvac_grid_kernel_package_key PROPERTIES LABELS "cpu;build" TIMEOUT 60)
  if(TARGET qvac_grid_kernel_bundle_probe AND TARGET qvac_grid_server_args_probe)
    add_test(NAME qvac_grid_kernel_bundle
      COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/tests/kernels/kernel_bundle_test.py"
        $<TARGET_FILE:qvac_grid_kernel_bundle_probe> $<TARGET_FILE:qvac_grid_server_args_probe>)
    set_tests_properties(qvac_grid_kernel_bundle PROPERTIES LABELS "cpu;kernels;build" TIMEOUT 60)
  endif()
  add_test(NAME qvac_grid_license_inventory
    COMMAND "${Python3_EXECUTABLE}"
      "${PROJECT_SOURCE_DIR}/tools/aot/license_inventory.py" --check)
  set_tests_properties(qvac_grid_license_inventory PROPERTIES
    LABELS cpu
    TIMEOUT 120
    SKIP_REGULAR_EXPRESSION "QVAC_GRID_TEST_SKIPPED")
  add_test(NAME qvac_grid_triton_default_binding
    COMMAND "${Python3_EXECUTABLE}"
      "${PROJECT_SOURCE_DIR}/tests/kernels/triton_default_binding_test.py")
  set_tests_properties(qvac_grid_triton_default_binding PROPERTIES
    LABELS "cpu;kernels;upstream" TIMEOUT 60 SKIP_RETURN_CODE 77)
endif()

# --- GPUs, no model ---------------------------------------------------------
qvac_grid_ctest(qvac_grid_model_runner_collectives_smoke LABELS cpu runtime distributed)
qvac_grid_ctest(qvac_grid_model_runner_memory_profile_smoke GPUS 1 LABELS runtime memory distributed)
qvac_grid_ctest(qvac_grid_forward_batch_smoke GPUS 1 LABELS gpu)
qvac_grid_ctest(qvac_grid_linear_collectives_process_smoke GPUS 2 LABELS multi_gpu)
qvac_grid_ctest(qvac_grid_nccl_process_rank_smoke GPUS 2 LABELS multi_gpu)
qvac_grid_ctest(qvac_grid_spec_tp_sync_process_smoke GPUS 2 LABELS multi_gpu speculative dflash)
qvac_grid_ctest(qvac_grid_flashinfer_allreduce_process_smoke GPUS 2 TIMEOUT 1800 LABELS multi_gpu qwen
  ENV QVAC_GRID_FLASHINFER_TRTLLM_COMM=runtime:trtllm_comm
      QVAC_GRID_KERNEL_MANIFEST=@QWEN_PKG@/manifest.json)
qvac_grid_ctest(qvac_grid_eagle_worker_smoke GPUS 1 LABELS gpu runtime speculative ARGS ${QWEN_MANIFEST})
# Same steps with the CC async D2H readback (SGLANG_FORCE_CONFIDENTIAL_COMPUTE).
qvac_grid_ctest(qvac_grid_eagle_worker_smoke NAME qvac_grid_eagle_worker_smoke_async_d2h
  GPUS 1 LABELS gpu runtime speculative ARGS ${QWEN_MANIFEST}
  ENV SGLANG_FORCE_CONFIDENTIAL_COMPUTE=1)
qvac_grid_ctest(qvac_grid_grammar_bitmask GPUS 1 LABELS gpu constrained differential
  ARGS ${QWEN_MANIFEST})
# Greedy chain steps at --speculative-num-steps 1-3 (verify tokens and
# positions, argmax, acceptance, commit bookkeeping) through the shared
# EagleWorker against SGLang's EAGLE verify path on the same inputs.
qvac_grid_ctest(qvac_grid_eagle_step_smoke
  NAME qvac_grid_eagle_step_differential GPUS 1 LABELS gpu runtime speculative upstream
  EXE "${QVAC_GRID_TEST_PYTHON}"
  ARGS ${CMAKE_CURRENT_SOURCE_DIR}/kernels/upstream_fixture_differential.py
    @UPSTREAM_VENV@ ${PROJECT_SOURCE_DIR}/tools/upstream_reference/eagle_step_fixture.py
    @DEVICE@ $<TARGET_FILE:qvac_grid_eagle_step_smoke> ${QWEN_MANIFEST})
qvac_grid_ctest(qvac_grid_eagle_step_smoke
  NAME qvac_grid_eagle_step_differential_async_d2h GPUS 1 LABELS gpu runtime speculative upstream
  EXE "${QVAC_GRID_TEST_PYTHON}"
  ARGS ${CMAKE_CURRENT_SOURCE_DIR}/kernels/upstream_fixture_differential.py
    @UPSTREAM_VENV@ ${PROJECT_SOURCE_DIR}/tools/upstream_reference/eagle_step_fixture.py
    @DEVICE@ $<TARGET_FILE:qvac_grid_eagle_step_smoke> ${QWEN_MANIFEST}
  ENV SGLANG_FORCE_CONFIDENTIAL_COMPUTE=1)
qvac_grid_ctest(qvac_grid_eagle_step_smoke
  NAME qvac_grid_eagle_sampled_step_differential GPUS 1 LABELS gpu runtime speculative upstream
  EXE "${QVAC_GRID_TEST_PYTHON}"
  ARGS ${CMAKE_CURRENT_SOURCE_DIR}/kernels/upstream_fixture_differential.py
    @UPSTREAM_VENV@ ${PROJECT_SOURCE_DIR}/tools/upstream_reference/eagle_sampled_step_fixture.py
    @DEVICE@ $<TARGET_FILE:qvac_grid_eagle_step_smoke> ${QWEN_MANIFEST})
qvac_grid_ctest(qvac_grid_aot_bridge_smoke GPUS 1 LABELS gpu ARGS @COMMON_OPS@)
# Every package of the build's artifact target against the TVM-FFI module spec.
qvac_grid_ctest(qvac_grid_aot_kernel_package_smoke GPUS 1 LABELS gpu kernels
  ARGS @TARGET_PKGS@ ${QVAC_GRID_KERNEL_SPECS_DIR}/tvm_ffi_modules.json @DEVICE@)
qvac_grid_ctest(qvac_grid_deep_gemm_aot_smoke GPUS 1 LABELS gpu deepseek
  ARGS @DS_PKG@/manifest.json @DS_PKG@ @DEVICE@)
qvac_grid_ctest(qvac_grid_deepseek_aot_ops_smoke GPUS 1 LABELS gpu deepseek
  ARGS @DS_PKG@/manifest.json @DS_PKG@ @DEVICE@)
qvac_grid_ctest(qvac_grid_deepseek_indexer_gather_smoke GPUS 1 LABELS gpu deepseek reference
  ARGS @DS_PKG@/manifest.json @DS_PKG@ @DEVICE@)
qvac_grid_ctest(qvac_grid_deepseek_compress_decode_metadata_smoke GPUS 1 LABELS gpu deepseek cuda_graph reference
  ARGS @DS_PKG@/manifest.json @DS_PKG@ @DEVICE@)
qvac_grid_ctest(qvac_grid_deepseek_moe_align_smoke GPUS 1 LABELS gpu deepseek
  ARGS @DS_PKG@/manifest.json @DS_PKG@ @DEVICE@ 64)
qvac_grid_ctest(qvac_grid_flash_mla_aot_smoke GPUS 1 LABELS gpu deepseek
  ARGS @DS_PKG@/manifest.json @DS_PKG@)
qvac_grid_ctest(qvac_grid_gdn_rmsnorm_gate_smoke GPUS 1 LABELS gpu qwen
  ARGS ${QWEN_MANIFEST})
qvac_grid_ctest(qvac_grid_qsa_compact_cubin_smoke GPUS 1 LABELS gpu qwen
  ARGS ${QWEN_MANIFEST})
qvac_grid_ctest(qvac_grid_qsa_compact_cubin_smoke
  NAME qvac_grid_qsa_patched_reference GPUS 1 LABELS gpu qwen upstream
  EXE "${QVAC_GRID_TEST_PYTHON}"
  REQUIRES QVAC_GRID_TEST_QSA_PATCHED_SOURCE
  ARGS ${CMAKE_CURRENT_SOURCE_DIR}/kernels/qsa_patched_reference.py
    --venv @UPSTREAM_VENV@)
# The per-step QSA decode metadata (launch_graph_metadata, mode 0).
qvac_grid_ctest(qvac_grid_qsa_decode_graph_metadata_smoke GPUS 1 LABELS gpu qwen
  ARGS ${QWEN_MANIFEST})
qvac_grid_ctest(qvac_grid_model_runner_dispatch_smoke GPUS 1 LABELS gpu)
qvac_grid_ctest(qvac_grid_cuda_graph_runner_smoke GPUS 1 LABELS gpu)
qvac_grid_ctest(qvac_grid_cuda_graph_runner_smoke GPUS 2
  NAME qvac_grid_cuda_graph_runner_multi_gpu_smoke LABELS "gpu;multi_gpu" ARGS 2)
qvac_grid_ctest(qvac_grid_prefill_cuda_graph_runner_smoke GPUS 1 LABELS gpu)
qvac_grid_ctest(qvac_grid_prefill_cuda_graph_runner_smoke GPUS 2
  NAME qvac_grid_prefill_cuda_graph_runner_multi_gpu_smoke LABELS "gpu;multi_gpu" ARGS 2)
qvac_grid_ctest(qvac_grid_multi_device_cuda_graph_smoke GPUS 2
  LABELS gpu multi_gpu cuda_graph)
qvac_grid_ctest(qvac_grid_qwen_speculative_commit_smoke GPUS 1 LABELS gpu qwen
  ARGS ${QWEN_MANIFEST})
qvac_grid_ctest(qvac_grid_gdn_tuple_verify_replay GPUS 1
  LABELS gpu qwen kernels attention speculative
  ARGS ${QWEN_MANIFEST})
qvac_grid_ctest(qvac_grid_deep_gemm_bf16_smoke GPUS 1 LABELS gpu qwen
  ARGS ${QWEN_MANIFEST} @DEVICE@)

# --- Qwen3.8-Flash-Next checkpoint --------------------------------------------
qvac_grid_ctest(qvac_grid_qwen_model_config_smoke LABELS model qwen ARGS @QWEN_MODEL@)
qvac_grid_ctest(qvac_grid_qwen_model_config_smoke NAME qvac_grid_qwen_tp_package_guard
  LABELS cpu model qwen ARGS --tp-guard)
qvac_grid_ctest(qvac_grid_qwen_positions_smoke LABELS cpu qwen multimodal)
qvac_grid_ctest(qvac_grid_generation_config_smoke LABELS model qwen ARGS @QWEN_MODEL@)
qvac_grid_ctest(qvac_grid_model_registry_smoke LABELS model qwen
  ARGS @QWEN_MODEL@ @REGISTRY@ ${QWEN_MANIFEST} @QWEN_PKG@)
qvac_grid_ctest(qvac_grid_torch_checkpoint_smoke GPUS 1 LABELS model gpu qwen ARGS @QWEN_MODEL@)
qvac_grid_ctest(qvac_grid_qwen_hyperconnection_smoke GPUS 1 LABELS model gpu qwen
  ARGS @QWEN_MODEL@ ${QWEN_MANIFEST})
qvac_grid_ctest(qvac_grid_hc_combine_norm_bitwise GPUS 1 LABELS gpu kernels qwen
  ARGS ${QWEN_MANIFEST} @QWEN_PKG@ @DEVICE@)
# --enable-fused-hc-up-mix and --enable-fused-hc-combine-gate against the
# kernels they replace, on checkpoint weights.
qvac_grid_ctest(qvac_grid_hc_fused_kernels_bitwise GPUS 1 LABELS model gpu qwen
  ARGS @QWEN_MODEL@ ${QWEN_MANIFEST})
# The one-launch route permutation (64- and 256-expert entries) against the
# sort plus moe_permute_prepare chain it replaces.
qvac_grid_ctest(qvac_grid_route_permute_prepare_bitwise GPUS 1 LABELS gpu kernels qwen
  ARGS ${QWEN_MANIFEST} @QWEN_PKG@ @DEVICE@)
qvac_grid_ctest(qvac_grid_qwen_ple_smoke GPUS 1 LABELS model gpu qwen
  ARGS @QWEN_MODEL@ ${QWEN_MANIFEST}
  ENV QVAC_GRID_HYPERCONNECTION_OPS=@QWEN_PKG@/libqvac_grid_hyperconnection_bf16_h2560_sm90a.so)
qvac_grid_ctest(qvac_grid_qwen_router_smoke GPUS 1 LABELS model gpu qwen
  ARGS @QWEN_MODEL@ @COMMON_OPS@ ${QWEN_MANIFEST})
qvac_grid_ctest(qvac_grid_qwen_shared_expert_smoke GPUS 1 LABELS model gpu qwen
  ARGS @QWEN_MODEL@ @COMMON_OPS@ ${QWEN_MANIFEST})
qvac_grid_ctest(qvac_grid_qwen_cutlass_moe_smoke GPUS 1 LABELS model gpu qwen
  ARGS @QWEN_MODEL@ @COMMON_OPS@ 256 8 ${QWEN_MANIFEST})
qvac_grid_ctest(qvac_grid_qwen_moe_graph_smoke GPUS 2
  LABELS model gpu multi_gpu cuda_graph qwen
  ARGS @QWEN_MODEL@ @COMMON_OPS@ ${QWEN_MANIFEST}
  ENV QVAC_GRID_HYPERCONNECTION_OPS=@QWEN_PKG@/libqvac_grid_hyperconnection_bf16_h2560_sm90a.so)
qvac_grid_ctest(qvac_grid_qwen_filtered_activation_smoke GPUS 1
  LABELS gpu qwen speculative ARGS ${QWEN_MANIFEST})
foreach(width 1 2 3 4)
  qvac_grid_ctest(qvac_grid_qwen_moe_graph_smoke
    NAME qvac_grid_qwen_moe_graph_deterministic_width_${width} GPUS 2
    LABELS model gpu multi_gpu cuda_graph qwen speculative
    ARGS @QWEN_MODEL@ @COMMON_OPS@ ${QWEN_MANIFEST} ${width} deterministic
    ENV QVAC_GRID_HYPERCONNECTION_OPS=@QWEN_PKG@/libqvac_grid_hyperconnection_bf16_h2560_sm90a.so)
endforeach()
foreach(width 2 3 4)
  qvac_grid_ctest(qvac_grid_qsa_decode_graph_metadata_smoke
    NAME qvac_grid_qsa_verify_metadata_width_${width} GPUS 1
    LABELS gpu qwen speculative
    ARGS ${QWEN_MANIFEST} ${width})
  qvac_grid_ctest(qvac_grid_qwen_cutlass_moe_smoke
    NAME qvac_grid_qwen_moe_verify_reference_width_${width} GPUS 1
    LABELS model gpu qwen speculative
    ARGS @QWEN_MODEL@ @COMMON_OPS@ 256 ${width} ${QWEN_MANIFEST})
  qvac_grid_ctest(qvac_grid_qwen_moe_graph_smoke
    NAME qvac_grid_qwen_moe_verify_width_${width} GPUS 2
    LABELS model gpu multi_gpu cuda_graph qwen speculative
    ARGS @QWEN_MODEL@ @COMMON_OPS@ ${QWEN_MANIFEST} ${width}
    ENV QVAC_GRID_HYPERCONNECTION_OPS=@QWEN_PKG@/libqvac_grid_hyperconnection_bf16_h2560_sm90a.so)
endforeach()
qvac_grid_ctest(qvac_grid_qwen_tp_qsa_graph_smoke GPUS 2
  LABELS model gpu multi_gpu cuda_graph qwen
  ARGS @QWEN_MODEL@ ${QWEN_MANIFEST} ${QSA_SO}
  ENV CUDACXX=${CMAKE_CUDA_COMPILER})
qvac_grid_ctest(qvac_grid_qwen_full_attention_prepare_smoke GPUS 1 LABELS model gpu qwen
  ARGS @QWEN_MODEL@ ${QWEN_MANIFEST} 2)
qvac_grid_ctest(qvac_grid_qwen_gated_delta_smoke GPUS 1 LABELS model gpu qwen
  ARGS @QWEN_MODEL@ @COMMON_OPS@ ${QWEN_MANIFEST} 2)
foreach(width 2 3)
  qvac_grid_ctest(qvac_grid_qwen_gated_delta_smoke
    NAME qvac_grid_qwen_gated_delta_verify_width_${width} GPUS 1
    LABELS model gpu qwen speculative
    ARGS @QWEN_MODEL@ @COMMON_OPS@ ${QWEN_MANIFEST} 2 ${width})
endforeach()
if(QVAC_GRID_ENABLE_QSA_AOT)
  foreach(width 2 3 4)
    qvac_grid_ctest(qvac_grid_qwen_gated_delta_smoke
      NAME qvac_grid_qwen_gated_delta_flashinfer_width_${width} GPUS 1
      LABELS model gpu qwen speculative cuda_graph
      ARGS @QWEN_MODEL@ @COMMON_OPS@ ${QWEN_MANIFEST} 2 ${width} flashinfer)
  endforeach()
endif()
qvac_grid_ctest(qvac_grid_qwen_gated_delta_prefill_smoke GPUS 1 LABELS model gpu qwen slow
  TIMEOUT 1800
  ARGS @QWEN_MODEL@ @COMMON_OPS@ ${QWEN_MANIFEST})
# Prefix-cache tracking during extend: GDN conv/SSM and PLE state snapshots
# at the aligned length, exact under --enable-deterministic-inference.
qvac_grid_ctest(qvac_grid_qwen_extend_track_smoke GPUS 1 LABELS model gpu qwen
  TIMEOUT 1800
  ARGS @QWEN_MODEL@ @COMMON_OPS@ ${QWEN_MANIFEST})
qvac_grid_ctest(qvac_grid_qwen_qsa_indexer_smoke GPUS 1 LABELS model gpu qwen
  ARGS @QWEN_MODEL@ ${QSA_SO})
# --enable-deterministic-inference's reproducible QSA block selection.
qvac_grid_ctest(qvac_grid_qsa_deterministic_topk_smoke GPUS 1 TIMEOUT 1800 LABELS gpu qwen
  ARGS ${QWEN_MANIFEST})
qvac_grid_ctest(qvac_grid_qwen_qsa_attention_decode_smoke GPUS 1 LABELS model gpu qwen
  ARGS @QWEN_MODEL@ ${QWEN_MANIFEST} ${QSA_SO} 2)
qvac_grid_ctest(qvac_grid_qwen_qsa_attention_prefill_smoke GPUS 1 LABELS model gpu qwen
  ARGS @QWEN_MODEL@ ${QWEN_MANIFEST} ${QSA_SO})
qvac_grid_ctest(qvac_grid_qsa_attention_graph_pack_smoke GPUS 1 LABELS model gpu qwen
  ARGS @QWEN_MODEL@ ${QWEN_MANIFEST} ${QSA_SO}
  ENV CUDACXX=${CMAKE_CUDA_COMPILER})
qvac_grid_ctest(qvac_grid_qsa_batch_decode_smoke GPUS 1 LABELS model gpu qwen
  ARGS @QWEN_MODEL@ ${QWEN_MANIFEST} ${QSA_SO})
# --enable-split-k-qsa-decode against the compacting decode path.
qvac_grid_ctest(qvac_grid_qsa_split_k_decode_smoke GPUS 1 LABELS model gpu qwen
  ARGS @QWEN_MODEL@ ${QWEN_MANIFEST} ${QSA_SO})
qvac_grid_ctest(qvac_grid_qsa_deferred_workspace_smoke GPUS 1 LABELS model gpu qwen
  ARGS @QWEN_MODEL@ ${QWEN_MANIFEST} ${QSA_SO})
qvac_grid_ctest(qvac_grid_model_runner_smoke GPUS 2 LABELS model multi_gpu qwen
  ARGS @QWEN_MODEL@ ${QWEN_TP2_FILES}
  ENV QVAC_GRID_HYPERCONNECTION_OPS=@QWEN_PKG@/libqvac_grid_hyperconnection_bf16_h2560_sm90a.so)
# The rank workers' ModelRunner takes the package manifest only together with
# the model registry.
qvac_grid_ctest(qvac_grid_qwen_generation_smoke GPUS 2 LABELS model multi_gpu qwen slow
  TIMEOUT 3600 ARGS @QWEN_MODEL@ ${QWEN_TP2_FILES} 0 1 1 2
  ENV QVAC_GRID_MODEL_REGISTRY=@REGISTRY@
      QVAC_GRID_HYPERCONNECTION_OPS=@QWEN_PKG@/libqvac_grid_hyperconnection_bf16_h2560_sm90a.so
      QVAC_GRID_MEM_FRACTION_STATIC=0.9)

# SGLang's Python and optional Rust unified radix cache backends (no fallback).
qvac_grid_ctest(qvac_grid_unified_radix_cache_replay
  NAME qvac_grid_unified_radix_cache_differential LABELS cpu upstream TIMEOUT 1800
  EXE "${QVAC_GRID_TEST_PYTHON}"
  ARGS ${CMAKE_CURRENT_SOURCE_DIR}/runtime/unified_radix_backends_differential.py
    @UPSTREAM_VENV@ $<TARGET_FILE:qvac_grid_unified_radix_cache_replay>
    ${PROJECT_SOURCE_DIR}/tools/upstream_reference/unified_radix_backends_reference.py)

# Checkpoint level 2 (the default): one mamba state per path.
qvac_grid_ctest(qvac_grid_unified_radix_cache_replay
  NAME qvac_grid_unified_radix_cache_level2_differential LABELS cpu upstream TIMEOUT 1800
  EXE "${QVAC_GRID_TEST_PYTHON}"
  ARGS ${CMAKE_CURRENT_SOURCE_DIR}/runtime/unified_radix_backends_differential.py
    @UPSTREAM_VENV@ $<TARGET_FILE:qvac_grid_unified_radix_cache_replay>
    ${PROJECT_SOURCE_DIR}/tools/upstream_reference/unified_radix_backends_reference.py
    --checkpoints-level 2)

qvac_grid_ctest(qvac_grid_unified_radix_cache_replay
  NAME qvac_grid_full_radix_cache_differential LABELS cpu upstream TIMEOUT 1800
  EXE "${QVAC_GRID_TEST_PYTHON}"
  ARGS ${CMAKE_CURRENT_SOURCE_DIR}/runtime/unified_radix_backends_differential.py
    @UPSTREAM_VENV@ $<TARGET_FILE:qvac_grid_unified_radix_cache_replay>
    ${PROJECT_SOURCE_DIR}/tools/upstream_reference/unified_radix_backends_reference.py --full-only)

# Finished checkpoint identity after speculative/overlap output truncation.
qvac_grid_ctest(qvac_grid_hybrid_prefix_cache_smoke
  NAME qvac_grid_mamba_checkpoint_differential LABELS cpu upstream TIMEOUT 120
  EXE "${QVAC_GRID_TEST_PYTHON}"
  ARGS ${CMAKE_CURRENT_SOURCE_DIR}/runtime/mamba_checkpoint_differential.py
    @UPSTREAM_VENV@ $<TARGET_FILE:qvac_grid_hybrid_prefix_cache_smoke>
    ${PROJECT_SOURCE_DIR}/tools/upstream_reference/mamba_checkpoint_reference.py)

# SWA window retirement with enabled and disabled prefix sharing.
qvac_grid_ctest(qvac_grid_hybrid_prefix_cache_smoke
  NAME qvac_grid_swa_window_differential LABELS cpu upstream TIMEOUT 120
  EXE "${QVAC_GRID_TEST_PYTHON}"
  ARGS ${CMAKE_CURRENT_SOURCE_DIR}/runtime/swa_window_differential.py
    @UPSTREAM_VENV@ $<TARGET_FILE:qvac_grid_hybrid_prefix_cache_smoke>
    ${PROJECT_SOURCE_DIR}/tools/upstream_reference/swa_window_reference.py)

# UnifiedRadixCache with FULL + SWA over SWATokenToKVPoolAllocator replays match
# SGLang's public results and allocator state on both tree backends over a
# (page size, sliding window) grid (CPU; needs QVAC_GRID_TEST_UPSTREAM_VENV).
qvac_grid_ctest(qvac_grid_swa_radix_cache_replay
  NAME qvac_grid_swa_radix_cache_differential LABELS cpu upstream TIMEOUT 2400
  EXE "${QVAC_GRID_TEST_PYTHON}"
  ARGS ${CMAKE_CURRENT_SOURCE_DIR}/runtime/swa_radix_cache_differential.py
    @UPSTREAM_VENV@ $<TARGET_FILE:qvac_grid_swa_radix_cache_replay>
    ${PROJECT_SOURCE_DIR}/tools/upstream_reference/swa_radix_differential.py)

# ReplicatedLinear, ColumnParallelLinear, MergedColumnParallelLinear,
# QKVParallelLinear and RowParallelLinear load weights as SGLang's do at every
# rank of TP 1-8: the same rejected constructions and loads and byte-identical
# parameters, for weight_loader and each BasevLLMParameter class through
# weight_loader_v2 (CPU; needs QVAC_GRID_TEST_UPSTREAM_VENV).
qvac_grid_ctest(qvac_grid_linear_weight_loader_replay
  NAME qvac_grid_linear_weight_loader_differential LABELS cpu upstream TIMEOUT 600
  EXE "${QVAC_GRID_TEST_PYTHON}"
  ARGS ${CMAKE_CURRENT_SOURCE_DIR}/layers/linear_weight_loader_differential.py
    @UPSTREAM_VENV@ $<TARGET_FILE:qvac_grid_linear_weight_loader_replay>
    ${PROJECT_SOURCE_DIR}/tools/upstream_reference/linear_weight_loader_differential.py)

# The ModelOpt quantization configs resolve from the checkpoint and pick each
# Qwen3.5 linear's method as SGLang's do (FP8, NVFP4, W4A16, AWQ,
# MIXED_PRECISION; exclusions and fused layers); unsupported methods are refused
# by name (CPU; needs QVAC_GRID_TEST_UPSTREAM_VENV).
qvac_grid_ctest(qvac_grid_quant_method_selection_replay
  NAME qvac_grid_quant_method_selection_differential LABELS cpu upstream TIMEOUT 600
  EXE "${QVAC_GRID_TEST_PYTHON}"
  ARGS ${CMAKE_CURRENT_SOURCE_DIR}/layers/quant_method_selection_differential.py
    @UPSTREAM_VENV@ $<TARGET_FILE:qvac_grid_quant_method_selection_replay>
    ${PROJECT_SOURCE_DIR}/tools/upstream_reference/quant_method_selection_differential.py)

# VocabParallelEmbedding and ParallelLMHead shard, pad, load and look up as
# SGLang's do at every rank of TP 1-8, unquantized and with ModelOpt FP8 / NVFP4
# LM heads (CPU; needs QVAC_GRID_TEST_UPSTREAM_VENV).
qvac_grid_ctest(qvac_grid_vocab_parallel_replay
  NAME qvac_grid_vocab_parallel_differential LABELS cpu upstream TIMEOUT 600
  EXE "${QVAC_GRID_TEST_PYTHON}"
  ARGS ${CMAKE_CURRENT_SOURCE_DIR}/layers/vocab_parallel_differential.py
    @UPSTREAM_VENV@ $<TARGET_FILE:qvac_grid_vocab_parallel_replay>
    ${PROJECT_SOURCE_DIR}/tools/upstream_reference/vocab_parallel_differential.py)

# update_finish_state decides finish step, reason and finished_len exactly as
# SGLang's does (CPU; needs QVAC_GRID_TEST_UPSTREAM_VENV).
qvac_grid_ctest(qvac_grid_finish_state_replay
  NAME qvac_grid_finish_state_differential LABELS cpu upstream TIMEOUT 600
  EXE "${QVAC_GRID_TEST_PYTHON}"
  ARGS ${CMAKE_CURRENT_SOURCE_DIR}/runtime/finish_state_differential.py
    @UPSTREAM_VENV@ $<TARGET_FILE:qvac_grid_finish_state_replay>
    ${PROJECT_SOURCE_DIR}/tools/upstream_reference/finish_state_differential.py)

# Adaptive speculative step selection (AdaptiveSpeculativeParams) replays
# byte-identical to SGLang's on random configs and acceptance streams (CPU; the
# differential needs QVAC_GRID_TEST_UPSTREAM_VENV).
qvac_grid_ctest(qvac_grid_adaptive_spec_replay LABELS cpu speculative)
qvac_grid_ctest(qvac_grid_adaptive_spec_replay
  NAME qvac_grid_adaptive_spec_differential LABELS cpu upstream speculative TIMEOUT 600
  EXE "${QVAC_GRID_TEST_PYTHON}"
  ARGS ${CMAKE_CURRENT_SOURCE_DIR}/runtime/adaptive_spec_differential.py
    @UPSTREAM_VENV@ $<TARGET_FILE:qvac_grid_adaptive_spec_replay>
    ${PROJECT_SOURCE_DIR}/tools/upstream_reference/adaptive_spec_differential.py)

# PagedTokenToKVPoolAllocator replays byte-identical to SGLang's (indices and
# free-list order) at pages 4, 16 and 64, with and without need_sort (CPU; needs
# QVAC_GRID_TEST_UPSTREAM_VENV).
qvac_grid_ctest(qvac_grid_paged_token_to_kv_pool_allocator_replay
  NAME qvac_grid_paged_token_to_kv_pool_allocator_differential LABELS cpu upstream TIMEOUT 1800
  EXE "${QVAC_GRID_TEST_PYTHON}"
  ARGS ${CMAKE_CURRENT_SOURCE_DIR}/runtime/paged_token_to_kv_pool_allocator_differential.py
    @UPSTREAM_VENV@ $<TARGET_FILE:qvac_grid_paged_token_to_kv_pool_allocator_replay>
    ${PROJECT_SOURCE_DIR}/tools/upstream_reference/paged_allocator_differential.py)

# SWATokenToKVPoolAllocator (two page-1 or two paged allocators and the
# full-to-SWA mapping) replays byte-identical to SGLang's at page sizes 1, 4,
# 16, 64 and 256, several full:SWA size ratios, with and without need_sort (CPU;
# needs QVAC_GRID_TEST_UPSTREAM_VENV).
qvac_grid_ctest(qvac_grid_swa_token_to_kv_pool_allocator_replay
  NAME qvac_grid_swa_token_to_kv_pool_allocator_differential LABELS cpu upstream TIMEOUT 1800
  EXE "${QVAC_GRID_TEST_PYTHON}"
  ARGS ${CMAKE_CURRENT_SOURCE_DIR}/runtime/swa_token_to_kv_pool_allocator_differential.py
    @UPSTREAM_VENV@ $<TARGET_FILE:qvac_grid_swa_token_to_kv_pool_allocator_replay>
    ${PROJECT_SOURCE_DIR}/tools/upstream_reference/swa_allocator_differential.py)

# HybridPrefixCache follows SGLang's request cache lifecycle (paged allocator,
# radix tree, mamba extra_buffer tracking) call for call at page 64, with plain
# and speculative decoding, with and without overlap scheduling. The reference
# scheduler-side code needs a GPU for its pools.
qvac_grid_ctest(qvac_grid_hybrid_prefix_cache_replay
  NAME qvac_grid_hybrid_prefix_cache_differential GPUS 1 LABELS gpu upstream TIMEOUT 1800
  EXE "${QVAC_GRID_TEST_PYTHON}"
  ARGS ${CMAKE_CURRENT_SOURCE_DIR}/runtime/hybrid_prefix_cache_differential.py
    @UPSTREAM_VENV@ $<TARGET_FILE:qvac_grid_hybrid_prefix_cache_replay>
    ${PROJECT_SOURCE_DIR}/tools/upstream_reference/hybrid_cache_lifecycle.py @DEVICE@)
# HybridPrefixCache with FULL + SWA follows SGLang's request cache lifecycle for
# a hybrid sliding-window model (SWATokenToKVPoolAllocator,
# UnifiedRadixCache([FULL, SWA]), out-of-window frees, SWA branching points,
# retraction, aborts) call for call over a (page size, window) grid, with and
# without overlap scheduling. The reference pools need a GPU.
qvac_grid_ctest(qvac_grid_swa_prefix_cache_replay
  NAME qvac_grid_swa_prefix_cache_differential GPUS 1 LABELS gpu upstream TIMEOUT 3600
  EXE "${QVAC_GRID_TEST_PYTHON}"
  ARGS ${CMAKE_CURRENT_SOURCE_DIR}/runtime/swa_prefix_cache_differential.py
    @UPSTREAM_VENV@ $<TARGET_FILE:qvac_grid_swa_prefix_cache_replay>
    ${PROJECT_SOURCE_DIR}/tools/upstream_reference/swa_cache_lifecycle.py @DEVICE@)
# The same with DSPARK speculative decoding (DFlashDraftInputV2's verify
# allocation ahead, the commit, the release of the KV allocated ahead).
qvac_grid_ctest(qvac_grid_swa_prefix_cache_replay
  NAME qvac_grid_swa_prefix_cache_spec_differential GPUS 1 LABELS gpu upstream TIMEOUT 3600
  EXE "${QVAC_GRID_TEST_PYTHON}"
  ARGS ${CMAKE_CURRENT_SOURCE_DIR}/runtime/swa_prefix_cache_differential.py
    @UPSTREAM_VENV@ $<TARGET_FILE:qvac_grid_swa_prefix_cache_replay>
    ${PROJECT_SOURCE_DIR}/tools/upstream_reference/swa_cache_lifecycle.py @DEVICE@ spec)
# Admission by SGLang's PrefillAdder against qvac_grid's (SWA budget, the
# matched node's temporary lock, the admitted request's lock), alone and with
# DSPARK.
qvac_grid_ctest(qvac_grid_swa_prefix_cache_replay
  NAME qvac_grid_swa_prefix_cache_adder_differential GPUS 1 LABELS gpu upstream TIMEOUT 3600
  EXE "${QVAC_GRID_TEST_PYTHON}"
  ARGS ${CMAKE_CURRENT_SOURCE_DIR}/runtime/swa_prefix_cache_differential.py
    @UPSTREAM_VENV@ $<TARGET_FILE:qvac_grid_swa_prefix_cache_replay>
    ${PROJECT_SOURCE_DIR}/tools/upstream_reference/swa_cache_lifecycle.py @DEVICE@ adder)
# The same without the radix cache (SWAChunkCache), alone and with DSPARK.
qvac_grid_ctest(qvac_grid_swa_prefix_cache_replay
  NAME qvac_grid_swa_prefix_cache_chunk_differential GPUS 1 LABELS gpu upstream TIMEOUT 3600
  EXE "${QVAC_GRID_TEST_PYTHON}"
  ARGS ${CMAKE_CURRENT_SOURCE_DIR}/runtime/swa_prefix_cache_differential.py
    @UPSTREAM_VENV@ $<TARGET_FILE:qvac_grid_swa_prefix_cache_replay>
    ${PROJECT_SOURCE_DIR}/tools/upstream_reference/swa_cache_lifecycle.py @DEVICE@ chunk)

# FlashInfer's GDN prefill (context-parallel and non-CP, with state
# checkpoints) bit-identical to the pinned FlashInfer release, for the
# 8/24 per-rank head layout (Qwen4Exp, Qwen3.5 TP2) and Qwen3.5 TP1's 16/48.
if(TARGET qvac_grid_flashinfer_gdn_prefill_smoke)
  qvac_grid_ctest(qvac_grid_flashinfer_gdn_prefill_smoke
    NAME qvac_grid_flashinfer_gdn_prefill_differential GPUS 1 LABELS gpu qwen upstream
    EXE "${QVAC_GRID_TEST_PYTHON}"
    ARGS ${CMAKE_CURRENT_SOURCE_DIR}/kernels/flashinfer_gdn_prefill_differential.py
      @UPSTREAM_VENV@ $<TARGET_FILE:qvac_grid_flashinfer_gdn_prefill_smoke>
      ${PROJECT_SOURCE_DIR}/tools/upstream_reference/gdn_prefill_fixture.py
      ${QWEN_MANIFEST} @DEVICE@)
  qvac_grid_ctest(qvac_grid_flashinfer_gdn_prefill_smoke
    NAME qvac_grid_flashinfer_gdn_prefill_tp1_differential GPUS 1 LABELS gpu qwen upstream
    EXE "${QVAC_GRID_TEST_PYTHON}"
    ARGS ${CMAKE_CURRENT_SOURCE_DIR}/kernels/flashinfer_gdn_prefill_differential.py
      @UPSTREAM_VENV@ $<TARGET_FILE:qvac_grid_flashinfer_gdn_prefill_smoke>
      ${PROJECT_SOURCE_DIR}/tools/upstream_reference/gdn_prefill_fixture.py
      ${QWEN_MANIFEST} @DEVICE@ --heads 16 48)
endif()

# UE8M0 block-FP8 linears (DeepSeek V4's scale_fmt "ue8m0"): activation
# quantization and DeepGEMM output bit-identical to SGLang's block-FP8 linear
# with UE8M0 activation scales.
qvac_grid_ctest(qvac_grid_fp8_ue8m0_linear_smoke
  NAME qvac_grid_fp8_ue8m0_linear_differential GPUS 1 LABELS gpu deepseek upstream
  EXE "${QVAC_GRID_TEST_PYTHON}"
  ARGS ${CMAKE_CURRENT_SOURCE_DIR}/kernels/upstream_fixture_differential.py
    @UPSTREAM_VENV@ ${PROJECT_SOURCE_DIR}/tools/upstream_reference/fp8_ue8m0_linear_fixture.py
    @DEVICE@ $<TARGET_FILE:qvac_grid_fp8_ue8m0_linear_smoke>
    @DS_PKG@/manifest.json @DS_PKG@ @DEVICE@)
# The package's first-party UE8M0 quantizer with MN-major scales against the
# row-major quantizer it replaces followed by DeepGEMM's transpose_fp32: same
# codes, scales and GEMM output.
qvac_grid_ctest(qvac_grid_fp8_ue8m0_mn_major_bitwise GPUS 1 TIMEOUT 1800
  LABELS gpu kernels deepseek
  ARGS @DS_PKG@/manifest.json @DS_PKG@ @DEVICE@)
# DeepSeek V4 prefill C4 top-k: plan_topk_v2 + topk_transform_paged_v2 with raw
# output (DUAL_OUTPUT) bit-identical to SGLang's wrappers.
qvac_grid_ctest(qvac_grid_dsv4_topk_v2_dual_smoke
  NAME qvac_grid_dsv4_topk_v2_dual_differential GPUS 1 LABELS gpu deepseek upstream
  EXE "${QVAC_GRID_TEST_PYTHON}"
  ARGS ${CMAKE_CURRENT_SOURCE_DIR}/kernels/upstream_fixture_differential.py
    @UPSTREAM_VENV@ ${PROJECT_SOURCE_DIR}/tools/upstream_reference/dsv4_topk_v2_dual_fixture.py
    @DEVICE@ $<TARGET_FILE:qvac_grid_dsv4_topk_v2_dual_smoke>
    @DS_PKG@/manifest.json @DS_PKG@ @DEVICE@)
# FlashMLA sparse decode and prefill (the package's FlashMLA 3620b63 build)
# bit-identical to the sgl-flash-mla 1.0.0 _C_legacy kernels SGLang runs.
qvac_grid_ctest(qvac_grid_flash_mla_legacy_smoke
  NAME qvac_grid_flash_mla_legacy_differential GPUS 1 LABELS gpu deepseek upstream
  EXE "${QVAC_GRID_TEST_PYTHON}"
  ARGS ${CMAKE_CURRENT_SOURCE_DIR}/kernels/upstream_fixture_differential.py
    @UPSTREAM_VENV@ ${PROJECT_SOURCE_DIR}/tools/upstream_reference/flash_mla_legacy_fixture.py
    @DEVICE@ $<TARGET_FILE:qvac_grid_flash_mla_legacy_smoke>
    @DS_PKG@/manifest.json @DS_PKG@ @DEVICE@)
# The routed experts' clamped SwiGLU (the non-fast-math rounded_activation
# kernel) bit-identical to SGLang's clamped SwiGLU.
qvac_grid_ctest(qvac_grid_rounded_swiglu_smoke
  NAME qvac_grid_rounded_swiglu_differential GPUS 1 LABELS gpu deepseek upstream
  EXE "${QVAC_GRID_TEST_PYTHON}"
  ARGS ${CMAKE_CURRENT_SOURCE_DIR}/kernels/upstream_fixture_differential.py
    @UPSTREAM_VENV@ ${PROJECT_SOURCE_DIR}/tools/upstream_reference/rounded_swiglu_fixture.py
    @DEVICE@ $<TARGET_FILE:qvac_grid_rounded_swiglu_smoke>
    @DS_PKG@/manifest.json @DS_PKG@ @DEVICE@)
# Marlin MoE alignment with int32[2] inactive-prefix counts (the three
# producers, picked by routed size) against SGLang's own wrappers.
qvac_grid_ctest(qvac_grid_marlin_moe_align_smoke
  NAME qvac_grid_marlin_moe_align_differential GPUS 1 LABELS gpu deepseek upstream
  EXE "${QVAC_GRID_TEST_PYTHON}"
  ARGS ${CMAKE_CURRENT_SOURCE_DIR}/kernels/upstream_fixture_differential.py
    @UPSTREAM_VENV@ ${PROJECT_SOURCE_DIR}/tools/upstream_reference/marlin_moe_align_fixture.py
    @DEVICE@ $<TARGET_FILE:qvac_grid_marlin_moe_align_smoke>
    @DS_PKG@/manifest.json @DS_PKG@ @DEVICE@)

# NVFP4 Humming indexed and grouped projections against an exact oracle, and
# the grouped launch that a breakable prefill graph runs eagerly on each
# replay's exact local routes when the foreign route rows exceed L2.
qvac_grid_ctest(qvac_grid_nvfp4_humming_moe GPUS 1 LABELS gpu quantization kernels moe
  ARGS @DS41_PKG@/manifest.json @DS41_PKG@ @DEVICE@)

# Humming MXFP4 MoE (--moe-runner-backend humming) against SGLang's Humming
# layer preparation and indexed GEMM on V4.1's TP8 expert shapes, eager and from
# a CUDA graph: bitwise where the reference reproduces itself, else within its
# own run-to-run range (stream-K atomics). The kernels compile in the sidecar,
# which needs the pinned humming-kernels release.
qvac_grid_ctest(qvac_grid_humming_moe_smoke
  NAME qvac_grid_humming_moe_differential GPUS 1 LABELS gpu deepseek upstream kernels
  TIMEOUT 3600 EXE "${QVAC_GRID_TEST_PYTHON}"
  ARGS ${CMAKE_CURRENT_SOURCE_DIR}/kernels/upstream_fixture_differential.py
    @UPSTREAM_VENV@ ${PROJECT_SOURCE_DIR}/tools/upstream_reference/humming_moe_fixture.py
    @DEVICE@ $<TARGET_FILE:qvac_grid_humming_moe_smoke>
    @DS_PKG@/manifest.json @DS_PKG@ @DEVICE@)

# MTP speculative serving end to end at TP2: requests complete, drafts are
# accepted, the target-verify CUDA graph is captured, and the target and
# draft committed lengths stay in step.
qvac_grid_ctest(qvac_grid_server NAME qvac_grid_qwen4_nextn_http_differential
  GPUS 2 LABELS gpu model multi_gpu qwen speculative upstream differential cuda_graph slow
  TIMEOUT 7200 EXE "${QVAC_GRID_TEST_PYTHON}"
  REQUIRES QVAC_GRID_TEST_UPSTREAM_VENV QVAC_GRID_TEST_UPSTREAM_SOURCE
  ARGS ${CMAKE_CURRENT_SOURCE_DIR}/qwen4_exp/target_nextn_http_differential.py
    $<TARGET_FILE:qvac_grid_server> @QWEN_MODEL@ @ARTIFACTS@)
# With --disable-overlap-after-prefill: a prefill's first tokens return
# before the next launch. The variants below keep the default overlap.
qvac_grid_ctest(qvac_grid_server NAME qvac_grid_qwen_mtp_serving GPUS 2
  LABELS model multi_gpu qwen slow TIMEOUT 3600
  EXE "${QVAC_GRID_TEST_PYTHON}"
  ARGS ${CMAKE_CURRENT_SOURCE_DIR}/qwen4_exp/mtp_serving_test.py
    $<TARGET_FILE:qvac_grid_server> @QWEN_MODEL@ @ARTIFACTS@ 30196 mtp
    prefill-result-early)
# Unequal extend lengths crossing chunks exercise request-local draft tails,
# packed seed selection, radix reuse and the next speculative decode.
qvac_grid_ctest(qvac_grid_server NAME qvac_grid_qwen_mtp_packed_prefill GPUS 2
  LABELS model multi_gpu qwen speculative slow TIMEOUT 3600
  EXE "${QVAC_GRID_TEST_PYTHON}"
  ARGS ${CMAKE_CURRENT_SOURCE_DIR}/qwen4_exp/mtp_serving_test.py
    $<TARGET_FILE:qvac_grid_server> @QWEN_MODEL@ @ARTIFACTS@ 30788 mtp chunked)
# --speculative-num-steps 1 and 2 (verify widths 2 and 3), and eager
# speculative steps: above the largest graph batch size (graph-bs 1,2,4 with
# 8 running requests) and with --disable-cuda-graph.
foreach(variant "steps1;30791;steps=1" "steps2;30792;steps=2"
                "eager;30793;graph-bs=1,2,4" "no_graph;30794;steps=2;no-graph")
  list(GET variant 0 name)
  list(GET variant 1 port)
  list(SUBLIST variant 2 -1 options)
  qvac_grid_ctest(qvac_grid_server NAME qvac_grid_qwen_mtp_serving_${name} GPUS 2
    LABELS model multi_gpu qwen speculative slow TIMEOUT 3600
    EXE "${QVAC_GRID_TEST_PYTHON}"
    ARGS ${CMAKE_CURRENT_SOURCE_DIR}/qwen4_exp/mtp_serving_test.py
      $<TARGET_FILE:qvac_grid_server> @QWEN_MODEL@ @ARTIFACTS@ ${port} mtp ${options})
endforeach()
# The same requests through overlap-scheduled ordinary decode (no MTP) with
# mixed chunks, whose first tokens also return before the next launch.
qvac_grid_ctest(qvac_grid_server NAME qvac_grid_qwen_plain_serving GPUS 2
  LABELS model multi_gpu qwen slow TIMEOUT 3600
  EXE "${QVAC_GRID_TEST_PYTHON}"
  ARGS ${CMAKE_CURRENT_SOURCE_DIR}/qwen4_exp/mtp_serving_test.py
    $<TARGET_FILE:qvac_grid_server> @QWEN_MODEL@ @ARTIFACTS@ 30197 plain
    prefill-result-early)

foreach(mode plain nextn)
  qvac_grid_ctest(qvac_grid_server NAME qvac_grid_qwen_prefill_graph_${mode}
    GPUS 2 LABELS gpu model multi_gpu qwen cuda_graph slow TIMEOUT 3600
    EXE "${QVAC_GRID_TEST_PYTHON}"
    ARGS ${CMAKE_CURRENT_SOURCE_DIR}/qwen4_exp/prefill_graph_http_test.py
      $<TARGET_FILE:qvac_grid_server> @QWEN_MODEL@ @ARTIFACTS@ ${mode})
endforeach()

qvac_grid_ctest(qvac_grid_server NAME qvac_grid_qwen_eager_single_row_prefill
  GPUS 2 LABELS gpu model multi_gpu qwen regression slow TIMEOUT 3600
  EXE "${QVAC_GRID_TEST_PYTHON}"
  ARGS ${CMAKE_CURRENT_SOURCE_DIR}/qwen4_exp/prefill_graph_http_test.py
    $<TARGET_FILE:qvac_grid_server> @QWEN_MODEL@ @ARTIFACTS@ plain --eager-symm)

# --- DeepSeek-V4-Flash checkpoint ---------------------------------------------
qvac_grid_ctest(qvac_grid_server_warmup_smoke
  NAME qvac_grid_server_warmup_deepseek LABELS cpu model deepseek reference
  ARGS DeepseekV4ForCausalLM @DS_MODEL@ ${CMAKE_CURRENT_SOURCE_DIR}/runtime/server-warmup-goldens.json)
qvac_grid_ctest(qvac_grid_server_warmup_smoke
  NAME qvac_grid_server_warmup_qwen LABELS cpu model qwen reference
  ARGS Qwen4ExpForConditionalGeneration @QWEN_MODEL@ ${CMAKE_CURRENT_SOURCE_DIR}/runtime/server-warmup-goldens.json)
qvac_grid_ctest(qvac_grid_server_warmup_smoke
  NAME qvac_grid_server_warmup_qwen3_5 LABELS cpu model qwen3_5 reference
  ARGS Qwen3_5ForConditionalGeneration @QWEN3_5_MODEL@ ${CMAKE_CURRENT_SOURCE_DIR}/runtime/server-warmup-goldens.json)
foreach(target
    qvac_grid_deepseek_v4_model_config_smoke qvac_grid_deepseek_v4_weight_schema_smoke
    qvac_grid_deepseek_v4_cache_layout_smoke
    qvac_grid_deepseek_v4_request_cache_smoke qvac_grid_deepseek_tool_prompt_parity
    qvac_grid_constrained_decoding_smoke qvac_grid_http_response_shape_smoke)
  qvac_grid_ctest(${target} LABELS model deepseek ARGS @DS_MODEL@)
endforeach()
qvac_grid_ctest(qvac_grid_http_response_shape_smoke
  NAME qvac_grid_custom_chat_media_smoke LABELS cpu multimodal http
  ARGS @DS_MODEL@)
# DeepSeek V4 and V4.1 chat rendering and output parsing against the recorded
# golden files (deepseek-recipe 0.2.0); CPU only, reads the checkpoint's
# tokenizer.
qvac_grid_ctest(qvac_grid_deepseek_chat_recipe_parity LABELS cpu deepseek
  ARGS @DS_MODEL@ ${CMAKE_CURRENT_SOURCE_DIR}/deepseek/data/deepseek_v4_chat_golden.json)
qvac_grid_ctest(qvac_grid_deepseek_chat_recipe_parity NAME qvac_grid_deepseek_v41_chat_recipe_parity
  LABELS cpu deepseek
  ARGS @DS41_MODEL@ ${CMAKE_CURRENT_SOURCE_DIR}/deepseek/data/deepseek_v41_chat_golden.json)
qvac_grid_ctest(qvac_grid_model_adapter_smoke LABELS model deepseek
  ARGS @DS_MODEL@ @REGISTRY@ @DS_PKG@/manifest.json)
set(QVAC_GRID_DS_PACKAGE_CONTRACT "${QVAC_GRID_PACKAGE_TEMPLATE_DIR}/deepseek_v4_tp4/manifest.json")
if(QVAC_GRID_BUILD_AOT_KERNELS OR QVAC_GRID_PACKAGE_DIR)
  # Target-only module declarations have no binary/hash until the AOT build;
  # validate the completed package, not its deliberately unqualified template.
  set(QVAC_GRID_DS_PACKAGE_CONTRACT "${QVAC_GRID_PACKAGE_OUTPUT_DIR}/deepseek_v4_tp4/manifest.json")
endif()
qvac_grid_ctest(qvac_grid_model_adapter_smoke NAME qvac_grid_deepseek_v4_package_contract
  LABELS cpu deepseek kernels
  ARGS --package-only @DS_PACKAGE_CONTRACT@ @REGISTRY@)
qvac_grid_ctest(qvac_grid_deepseek_v4_weight_loader_smoke LABELS model deepseek slow
  TIMEOUT 3600 ARGS @DS_MODEL@)
qvac_grid_ctest(qvac_grid_deepseek_v4_weights_smoke GPUS 1 LABELS model gpu deepseek
  ARGS @DS_MODEL@)
foreach(target
    qvac_grid_deepseek_v4_attention_smoke qvac_grid_deepseek_v4_graph_metadata_smoke
    qvac_grid_deepseek_v4_hyperconnection_smoke qvac_grid_deepseek_v4_linear_smoke
    qvac_grid_deepseek_v4_moe_smoke qvac_grid_deepseek_v4_nonhash_route_smoke
    qvac_grid_fp8_linear_method_smoke)
  qvac_grid_ctest(${target} GPUS 1 LABELS model gpu deepseek ARGS ${DS_ARGS})
endforeach()
qvac_grid_ctest(qvac_grid_deepseek_v4_attention_smoke
  NAME qvac_grid_deepseek_v4_swa_prefix_smoke GPUS 1 LABELS model gpu deepseek hicache
  ARGS ${DS_ARGS} --swa-prefix)
# Exercise shared FusedMoE dispatch at single-token and batched Marlin alignment sizes.
foreach(rows 1 16 33 257)
  qvac_grid_ctest(qvac_grid_deepseek_v4_moe_smoke
    NAME qvac_grid_deepseek_v4_fused_moe_${rows} GPUS 1 LABELS model gpu deepseek
    ARGS ${DS_ARGS} ${rows})
endforeach()
qvac_grid_ctest(qvac_grid_deepseek_v4_model_boundary_smoke GPUS 1 LABELS model gpu deepseek
  ARGS @DS_MODEL@ @DEVICE@ 4)
qvac_grid_ctest(qvac_grid_deepseek_v4_model_tp4_process_smoke GPUS 4 LABELS model multi_gpu deepseek
  TIMEOUT 1800 ARGS @DS_MODEL@ @DS_PKG@/manifest.json @DS_PKG@ 1 5 0 1)
qvac_grid_ctest(qvac_grid_server NAME qvac_grid_dspark_mixed_stress GPUS 4
  LABELS model gpu multi_gpu deepseek speculative slow TIMEOUT 7200
  EXE "${QVAC_GRID_TEST_PYTHON}"
  ARGS ${CMAKE_CURRENT_SOURCE_DIR}/deepseek/dspark_mixed_stress.py
    $<TARGET_FILE:qvac_grid_server> @DS_MODEL@ @ARTIFACTS@)

# compute_spec_logprobs: grammar-masked DSpark top logprobs are finite.
qvac_grid_ctest(qvac_grid_server NAME qvac_grid_dspark_grammar_top_logprobs GPUS 4
  LABELS model gpu multi_gpu deepseek speculative constrained TIMEOUT 3600
  EXE "${QVAC_GRID_TEST_PYTHON}"
  ARGS ${CMAKE_CURRENT_SOURCE_DIR}/deepseek/dspark_mixed_stress.py
    $<TARGET_FILE:qvac_grid_server> @DS_MODEL@ @ARTIFACTS@
    --grammar-logprobs --rounds 1)

foreach(mode ordinary dspark)
  qvac_grid_ctest(qvac_grid_server NAME qvac_grid_deepseek_packed_extend_${mode} GPUS 4
    LABELS model gpu multi_gpu deepseek logits slow TIMEOUT 7200
    EXE "${QVAC_GRID_TEST_PYTHON}"
    ARGS ${CMAKE_CURRENT_SOURCE_DIR}/deepseek/dspark_mixed_stress.py
      $<TARGET_FILE:qvac_grid_server> @DS_MODEL@ @ARTIFACTS@
      --mode ${mode} --consensus-replay --rounds 1
      --server-arg=--context-length --server-arg=32768
      --server-arg=--disable-custom-all-reduce)
endforeach()

# Terminal output precedes draining the discarded overlap step. Shared
# scheduler regression, with each model's normal serving arguments.
foreach(mode plain mtp)
  qvac_grid_ctest(qvac_grid_server NAME qvac_grid_qwen_terminal_overlap_${mode} GPUS 2
    LABELS model gpu multi_gpu qwen cuda_graph slow TIMEOUT 1800
    EXE "${QVAC_GRID_TEST_PYTHON}"
    ARGS ${CMAKE_CURRENT_SOURCE_DIR}/qwen4_exp/terminal_overlap_test.py
      $<TARGET_FILE:qvac_grid_server> @QWEN_MODEL@ @ARTIFACTS@ ${mode}
      --ep-size 2
      --server-arg=--enable-deterministic-inference)
endforeach()
qvac_grid_ctest(qvac_grid_server NAME qvac_grid_qwen3_5_terminal_overlap_plain GPUS 2
  LABELS model gpu multi_gpu qwen3_5 cuda_graph slow TIMEOUT 1800
  EXE "${QVAC_GRID_TEST_PYTHON}"
  ARGS ${CMAKE_CURRENT_SOURCE_DIR}/qwen4_exp/terminal_overlap_test.py
    $<TARGET_FILE:qvac_grid_server> @QWEN3_5_MODEL@ @ARTIFACTS@ plain
    --package @QWEN3_5_PKG@)
qvac_grid_ctest(qvac_grid_server NAME qvac_grid_qwen3_5_checkpoint_level2 GPUS 2
  LABELS model gpu multi_gpu qwen3_5 cuda_graph cache slow TIMEOUT 1800
  EXE "${QVAC_GRID_TEST_PYTHON}"
  ARGS ${CMAKE_CURRENT_SOURCE_DIR}/qwen4_exp/terminal_overlap_test.py
    $<TARGET_FILE:qvac_grid_server> @QWEN3_5_MODEL@ @ARTIFACTS@ plain
    --package @QWEN3_5_PKG@
    --server-arg=--hybrid-cache-checkpoints-level --server-arg=2)

# Ready-output yield with queued cache-hit rows: ordinary decode (Qwen3.5)
# and pending speculative steps (Qwen4Exp MTP; Qwen3.5 EAGLE runs whole
# rounds and never leaves a step pending).
qvac_grid_ctest(qvac_grid_server NAME qvac_grid_qwen3_5_unflushed_queue GPUS 1
  LABELS model gpu qwen3_5 cuda_graph prefix_cache slow TIMEOUT 2400
  EXE "${QVAC_GRID_TEST_PYTHON}"
  ARGS ${CMAKE_CURRENT_SOURCE_DIR}/qwen4_exp/unflushed_queue_test.py
    $<TARGET_FILE:qvac_grid_server> @QWEN3_5_MODEL@ @ARTIFACTS@
    --server-arg=--tp-size --server-arg=1 --server-arg=--context-length --server-arg=16384
    --server-arg=--attention-backend --server-arg=flashinfer
    --server-arg=--linear-attn-prefill-backend --server-arg=triton)
qvac_grid_ctest(qvac_grid_server NAME qvac_grid_qwen_unflushed_queue_mtp GPUS 2
  LABELS model gpu multi_gpu qwen cuda_graph prefix_cache speculative slow TIMEOUT 2400
  EXE "${QVAC_GRID_TEST_PYTHON}"
  ARGS ${CMAKE_CURRENT_SOURCE_DIR}/qwen4_exp/unflushed_queue_test.py
    $<TARGET_FILE:qvac_grid_server> @QWEN_MODEL@ @ARTIFACTS@ --tag=mtp
    --server-arg=--tp-size --server-arg=2 --server-arg=--ep-size --server-arg=2
    --server-arg=--context-length --server-arg=8192
    --server-arg=--max-total-tokens --server-arg=8256
    --server-arg=--max-mamba-cache-size --server-arg=40
    --server-arg=--mem-fraction-static --server-arg=0.9 --server-arg=--random-seed
    --server-arg=1234 --server-arg=--cuda-graph-batch-sizes
    --server-arg=1,2,3,4,5,6,7,8 --server-arg=--enable-deterministic-inference
    --server-arg=--speculative-algorithm --server-arg=NEXTN
    --server-arg=--speculative-num-steps --server-arg=2
    --server-arg=--speculative-eagle-topk --server-arg=1
    --server-arg=--speculative-num-draft-tokens --server-arg=3)

# The prefill/decode interval must preserve terminal publication, overlap
# draining and slot reuse with queued requests in all shared paths.
foreach(mode plain mtp)
  qvac_grid_ctest(qvac_grid_server NAME qvac_grid_qwen_prefill_decode_interval_${mode} GPUS 2
    LABELS model gpu multi_gpu qwen cuda_graph slow TIMEOUT 1800
    EXE "${QVAC_GRID_TEST_PYTHON}"
    ARGS ${CMAKE_CURRENT_SOURCE_DIR}/qwen4_exp/terminal_overlap_test.py
      $<TARGET_FILE:qvac_grid_server> @QWEN_MODEL@ @ARTIFACTS@ ${mode}
      --ep-size 2
      --server-arg=--enable-deterministic-inference
      --server-arg=--prefill-decode-interval --server-arg=2)
endforeach()
qvac_grid_ctest(qvac_grid_server NAME qvac_grid_qwen3_5_prefill_decode_interval_plain GPUS 2
  LABELS model gpu multi_gpu qwen3_5 cuda_graph slow TIMEOUT 1800
  EXE "${QVAC_GRID_TEST_PYTHON}"
  ARGS ${CMAKE_CURRENT_SOURCE_DIR}/qwen4_exp/terminal_overlap_test.py
    $<TARGET_FILE:qvac_grid_server> @QWEN3_5_MODEL@ @ARTIFACTS@ plain
    --package @QWEN3_5_PKG@
    --server-arg=--prefill-decode-interval --server-arg=2)

# The interval defaults to 0; positive values opt in.
foreach(mode plain mtp)
  qvac_grid_ctest(qvac_grid_server NAME qvac_grid_qwen_prefill_decode_disabled_${mode} GPUS 2
    LABELS model gpu multi_gpu qwen cuda_graph slow TIMEOUT 1800
    EXE "${QVAC_GRID_TEST_PYTHON}"
    ARGS ${CMAKE_CURRENT_SOURCE_DIR}/qwen4_exp/terminal_overlap_test.py
      $<TARGET_FILE:qvac_grid_server> @QWEN_MODEL@ @ARTIFACTS@ ${mode}
      --ep-size 2
      --server-arg=--enable-deterministic-inference
      --server-arg=--prefill-decode-interval --server-arg=0)
endforeach()

# --- Qwen3.5 (Qwen3.8-27B-NVFP4, the build target's package) -----------------
# Layer fixtures compare against the recorded module outputs for
# tools/upstream_reference/qwen3_5/tensor-dump/fixture-request.json, dumped on
# the same GPU architecture: request prefill and first decode are selected by row count,
# independently of autotune/health-check pass numbering. Greedy references for stamped tables are in <target>/<GPU>/;
# unstamped Triton-only references stay in <target>/.
qvac_grid_ctest(qvac_grid_local_collectives_smoke GPUS 2 LABELS gpu tensor_parallel)

set(Q35 @QWEN3_5_MODEL@ @QWEN3_5_PKG@/manifest.json)
qvac_grid_ctest(qvac_grid_activation_math_smoke GPUS 1 LABELS gpu kernels reference
  ARGS @QWEN3_5_PKG@/manifest.json)
set(Q35_REF "${PROJECT_SOURCE_DIR}/tools/upstream_reference/qwen3_5")
set(Q35_TARGET_REF "${Q35_REF}/${QVAC_GRID_ARTIFACT_TARGET}")
qvac_grid_ctest(qvac_grid_qwen3_5_config_smoke LABELS model qwen3_5 ARGS @QWEN3_5_MODEL@)
qvac_grid_ctest(qvac_grid_qwen3_5_config_smoke NAME qvac_grid_qwen3_5_language_model_only
  LABELS cpu unit qwen3_5
  EXE "${QVAC_GRID_TEST_PYTHON}"
  ARGS ${CMAKE_CURRENT_SOURCE_DIR}/qwen3_5/language_model_only_test.py
    $<TARGET_FILE:qvac_grid_qwen3_5_config_smoke>)
foreach(config IN ITEMS language_only stock_image nextn)
  string(TOUPPER "${config}" config_upper)
  qvac_grid_ctest(qvac_grid_server NAME qvac_grid_qwen3_5_${config}_serving
    GPUS 1 LABELS gpu model qwen3_5 upstream multimodal TIMEOUT 900
    REQUIRES QVAC_GRID_TEST_${config_upper}_URL QVAC_GRID_TEST_${config_upper}_REFERENCE
    EXE "${QVAC_GRID_TEST_PYTHON}"
    ARGS ${CMAKE_CURRENT_SOURCE_DIR}/qwen3_5/config_serving_parity.py ${config})
endforeach()
if(QVAC_GRID_ARTIFACT_TARGET STREQUAL "sm103")
  foreach(tp IN ITEMS 2 4)
    qvac_grid_ctest(qvac_grid_aot_package_load_smoke
      NAME qvac_grid_glm5_next_sm103_package_tp${tp}
      GPUS 1 LABELS gpu glm5_next build
      ARGS @ARTIFACTS@/sm103/glm5_next/manifest.json Glm5NextForConditionalGeneration ${tp}
      ENV CUDA_DISABLE_PTX_JIT=1)
  endforeach()
  qvac_grid_ctest(qvac_grid_aot_package_load_smoke
    NAME qvac_grid_deepseek_v41_sm103_package_tp4
    GPUS 1 LABELS gpu deepseek build
    ARGS @ARTIFACTS@/sm103/deepseek_v41_tp4/manifest.json DeepseekV41ForCausalLM 4
    ENV CUDA_DISABLE_PTX_JIT=1)
  qvac_grid_ctest(qvac_grid_aot_package_load_smoke
    NAME qvac_grid_deepseek_v41_sm103_package_tp8
    GPUS 1 LABELS gpu deepseek build
    ARGS @ARTIFACTS@/sm103/deepseek_v41_tp8/manifest.json DeepseekV41ForCausalLM 8
    ENV CUDA_DISABLE_PTX_JIT=1)
  # SM100 UE8M0 DeepGEMM block-FP8 linears (weight requant, packed
  # activation quant, fp8_gemm_nt 1D1D) on GLM-5.3's TP4/TP8 shapes, bit for
  # bit against the reference fixture.
  qvac_grid_ctest(qvac_grid_fp8_ue8m0_deepgemm_sm100_smoke
    NAME qvac_grid_fp8_ue8m0_deepgemm_sm100_differential GPUS 1 TIMEOUT 1800
    LABELS gpu kernels upstream
    EXE "${QVAC_GRID_TEST_PYTHON}"
    ARGS ${CMAKE_CURRENT_SOURCE_DIR}/kernels/upstream_fixture_differential.py
      @UPSTREAM_VENV@ ${PROJECT_SOURCE_DIR}/tools/upstream_reference/fp8_ue8m0_deepgemm_sm100_fixture.py
      @DEVICE@ $<TARGET_FILE:qvac_grid_fp8_ue8m0_deepgemm_sm100_smoke>
      @ARTIFACTS@/sm103/glm_moe_dsa/manifest.json @ARTIFACTS@/sm103/glm_moe_dsa @DEVICE@)
  # GLM-5.3's row transport, attention-DP boundary and MNNVL fusion, TP8.
  qvac_grid_ctest(qvac_grid_dp_row_transport_process_smoke
    NAME qvac_grid_glm_moe_dsa_dp_transport_tp8 GPUS 8 TIMEOUT 1200
    LABELS gpu multi_gpu distributed glm_moe_dsa
    ARGS 8 @ARTIFACTS@/sm103/glm_moe_dsa/manifest.json @ARTIFACTS@/sm103/glm_moe_dsa 6144)
  # GLM-5.3-Flash's row transport with the column gather and sparse return, TP8.
  qvac_grid_ctest(qvac_grid_dp_row_transport_process_smoke
    NAME qvac_grid_glm5_next_dp_transport_tp8 GPUS 8 TIMEOUT 1800
    LABELS gpu multi_gpu distributed glm5_next
    ARGS 8 @ARTIFACTS@/sm103/glm5_next/manifest.json @ARTIFACTS@/sm103/glm5_next 4096)
  qvac_grid_ctest(qvac_grid_planar_causal_conv_triton
    NAME qvac_grid_glm5_next_planar_causal_conv GPUS 1 TIMEOUT 1200
    LABELS gpu glm5_next attention reference cuda_graph
    ARGS @ARTIFACTS@/sm103/glm5_next @DEVICE@)
endif()
# A served GLM-5.3 (attention DP8, EP8, NEXTN), block-FP8 or NVFP4 checkpoint.
add_test(NAME qvac_grid_glm_moe_dsa_dp_http_smoke
  COMMAND "${QVAC_GRID_TEST_PYTHON}" "${CMAKE_CURRENT_SOURCE_DIR}/glm_moe_dsa/glm_moe_dsa_dp_http_smoke.py")
set_tests_properties(qvac_grid_glm_moe_dsa_dp_http_smoke PROPERTIES
  LABELS "integration;glm_moe_dsa;runtime;http;speculative" SKIP_RETURN_CODE 77 TIMEOUT 1800)
qvac_grid_ctest(qvac_grid_aot_package_load_smoke GPUS 1 LABELS gpu qwen3_5
  ARGS @QWEN3_5_PKG@/manifest.json Qwen3_5ForConditionalGeneration 1)
qvac_grid_ctest(qvac_grid_modelopt_fp8_linear_fixture_smoke GPUS 1 LABELS model gpu qwen3_5
  ARGS ${Q35} @QWEN3_5_FIXTURES@ prefill:64 decode:64)
qvac_grid_ctest(qvac_grid_modelopt_fp8_linear_fixture_smoke
  NAME qvac_grid_modelopt_fp8_linear_c8_fixture GPUS 1
  LABELS model gpu qwen3_5 upstream differential
  ARGS ${Q35} @QWEN3_5_C8_FIXTURES@ prefill:512)
qvac_grid_ctest(qvac_grid_dense_gated_mlp_graph_smoke GPUS 1 LABELS model gpu qwen3_5 cuda_graph
  ARGS ${Q35})
qvac_grid_ctest(qvac_grid_dense_gated_mlp_fixture_smoke GPUS 1 LABELS model gpu qwen3_5
  ARGS ${Q35} @QWEN3_5_FIXTURES@ prefill:64 decode:64)
qvac_grid_ctest(qvac_grid_gemma_rms_norm_fixture_smoke GPUS 1 LABELS model gpu qwen3_5
  ARGS ${Q35} @QWEN3_5_FIXTURES@ prefill:64 decode:64)
qvac_grid_ctest(qvac_grid_qwen3_5_boundary_fixture_smoke GPUS 1 LABELS model gpu qwen3_5
  ARGS ${Q35} @QWEN3_5_FIXTURES@ ${Q35_REF}/tensor-dump/fixture-request.json prefill:64)
qvac_grid_ctest(qvac_grid_gated_full_attention_fixture_smoke GPUS 1 LABELS model gpu qwen3_5
  ARGS ${Q35} @QWEN3_5_FIXTURES@ prefill:64 decode:64)
qvac_grid_ctest(qvac_grid_gated_delta_parameters_smoke
  LABELS cpu unit qwen qwen3_5)

qvac_grid_ctest(qvac_grid_gated_delta_input_projection_smoke GPUS 1
  LABELS model gpu qwen3_5 ARGS ${Q35})
qvac_grid_ctest(qvac_grid_gated_delta_net_fixture_smoke GPUS 1 LABELS model gpu qwen3_5
  ARGS ${Q35} @QWEN3_5_FIXTURES@ prefill:64 decode:64)
qvac_grid_ctest(qvac_grid_gated_full_attention_fixture_smoke
  NAME qvac_grid_triton_full_attention_fixture_smoke GPUS 1
  LABELS model gpu qwen3_5 tensor_parallel
  ARGS ${Q35} @QWEN3_5_TRITON_FIXTURES@ 0 1 triton)
qvac_grid_ctest(qvac_grid_piecewise_graph_pool_smoke GPUS 1 LABELS gpu cuda_graph)
qvac_grid_ctest(qvac_grid_graph_memory_pool LABELS cpu runtime cuda_graph)
qvac_grid_ctest(qvac_grid_breakable_cuda_graph_smoke GPUS 1 LABELS gpu cuda_graph)
qvac_grid_ctest(qvac_grid_breakable_cuda_graph_smoke GPUS 2
  NAME qvac_grid_breakable_cuda_graph_tp2_smoke LABELS gpu multi_gpu cuda_graph ARGS 2)
qvac_grid_ctest(qvac_grid_triton_large_kv_index_smoke GPUS 1
  LABELS gpu qwen3_5 cuda_graph ARGS @QWEN3_5_PKG@/manifest.json)
qvac_grid_ctest(qvac_grid_optimized_collectives_smoke GPUS 2
  LABELS gpu qwen3_5 tensor_parallel cuda_graph ARGS @QWEN3_5_PKG@/manifest.json)
qvac_grid_ctest(qvac_grid_custom_all_reduce_v2_smoke GPUS 2
  LABELS gpu qwen3_5 tensor_parallel cuda_graph ARGS @QWEN3_5_PKG@/manifest.json)
# The same reductions with one rank per process: peer workspaces and captured
# inputs mapped through cudaIpc handles exchanged over the TP group.
qvac_grid_ctest(qvac_grid_custom_all_reduce_v2_process_smoke GPUS 2
  LABELS gpu qwen3_5 tensor_parallel cuda_graph multi_gpu
  ENV QVAC_GRID_CUSTOM_ALL_REDUCE_V2_MANIFEST=@QWEN3_5_PKG@/manifest.json)
# The shared custom all-reduce selection (dispatch_custom_allreduce) with one
# rank per process: CustomAllReduceV2 in the group's symmetric memory, eager
# and captured, at the Qwen3.5 package's TP2 and the DeepSeek package's TP4
# (multicast on NVLS hosts).
qvac_grid_ctest(qvac_grid_custom_all_reduce_v2_dispatch_smoke
  NAME qvac_grid_custom_all_reduce_v2_dispatch_smoke_tp2 GPUS 2 TIMEOUT 600
  LABELS gpu multi_gpu tensor_parallel cuda_graph qwen3_5 runtime memory distributed
  ARGS 2 @QWEN3_5_PKG@/manifest.json @QWEN3_5_PKG@)
qvac_grid_ctest(qvac_grid_custom_all_reduce_v2_dispatch_smoke
  NAME qvac_grid_custom_all_reduce_v2_dispatch_smoke_tp4 GPUS 4 TIMEOUT 600
  LABELS gpu multi_gpu tensor_parallel cuda_graph deepseek
  ARGS 4 @DS_PKG@/manifest.json @DS_PKG@)
# The same at TP4 against SGLang's CustomAllReduceV2 on the same inputs:
# can_use_custom_all_reduce_v2, should_custom_ar, the picked algorithm and every
# output (tools/upstream_reference/custom_all_reduce_v2_fixture.py).
qvac_grid_ctest(qvac_grid_custom_all_reduce_v2_dispatch_smoke
  NAME qvac_grid_custom_all_reduce_v2_differential_tp4 GPUS 4 TIMEOUT 1200
  LABELS gpu multi_gpu tensor_parallel cuda_graph deepseek upstream
  EXE "${QVAC_GRID_TEST_PYTHON}"
  ARGS ${CMAKE_CURRENT_SOURCE_DIR}/runtime/symm_mem_differential.py
    @UPSTREAM_VENV@ ${PROJECT_SOURCE_DIR}/tools/upstream_reference/custom_all_reduce_v2_fixture.py 4
    $<TARGET_FILE:qvac_grid_custom_all_reduce_v2_dispatch_smoke> 4 @DS_PKG@/manifest.json @DS_PKG@)
# The symmetric-memory collectives with one rank per process: the multimem
# logits all-gather (bit-identical to NCCL, eager and captured) and the
# --enable-torch-symm-mem all-reduce (two-shot at TP2, multimem at TP4). The
# run-time-compiled Triton kernel comes from the DeepSeek package.
foreach(world 2 4)
  qvac_grid_ctest(qvac_grid_symm_mem_process_smoke NAME qvac_grid_symm_mem_process_smoke_tp${world}
    GPUS ${world} TIMEOUT 1200 LABELS gpu multi_gpu tensor_parallel cuda_graph deepseek
    ARGS ${world} @DS_PKG@/manifest.json @DS_PKG@)
  # The same collectives against SGLang's run on the same inputs: the multimem
  # all-gather and TorchSymmMemCommunicator outputs, reproduced bit for bit
  # (tools/upstream_reference/symm_mem_fixture.py).
  qvac_grid_ctest(qvac_grid_symm_mem_process_smoke NAME qvac_grid_symm_mem_differential_tp${world}
    GPUS ${world} TIMEOUT 1800 LABELS gpu multi_gpu tensor_parallel deepseek upstream
    EXE "${QVAC_GRID_TEST_PYTHON}"
    ARGS ${CMAKE_CURRENT_SOURCE_DIR}/runtime/symm_mem_differential.py
      @UPSTREAM_VENV@ ${PROJECT_SOURCE_DIR}/tools/upstream_reference/symm_mem_fixture.py ${world}
      $<TARGET_FILE:qvac_grid_symm_mem_process_smoke> ${world} @DS_PKG@/manifest.json @DS_PKG@)
endforeach()
# Engram's all_to_all lookup over symmetric memory (SymmetricAllToAll) with
# one rank per process: rows bit-identical to NCCL all_to_all_single for
# unequal and zero splits, buffer growth, and a graph replayed on the serving
# forward stream with expandable segments.
foreach(world 2 8)
  qvac_grid_ctest(qvac_grid_symmetric_all_to_all_process_smoke
    NAME qvac_grid_symmetric_all_to_all_process_smoke_tp${world}
    GPUS ${world} TIMEOUT 600 LABELS gpu multi_gpu distributed cuda_graph memory ARGS ${world})
endforeach()
# Adaptive expert layout switches over peer-mapped slabs (ExpertLayoutStorage
# with a SymmetricBarrier) and the load-time reshard over a call-local
# SymmetricAllToAll, one rank per process at the V4.1 Flash expert geometry:
# every field bit-identical to the NCCL all_to_all_single path; rank 0
# prints both switches' time.
foreach(world 2 8)
  qvac_grid_ctest(qvac_grid_expert_layout_peer_process_smoke
    NAME qvac_grid_expert_layout_peer_process_smoke_tp${world}
    GPUS ${world} TIMEOUT 900 LABELS gpu multi_gpu distributed moe memory ARGS ${world})
endforeach()
qvac_grid_ctest(qvac_grid_qwen3_5_greedy_smoke NAME qvac_grid_flashinfer_autotune
  GPUS 1 LABELS gpu qwen3_5 autotune slow TIMEOUT 1800
  REQUIRES QVAC_GRID_TEST_AUTOTUNE_ARCH EXE "${QVAC_GRID_TEST_PYTHON}"
  ARGS ${CMAKE_CURRENT_SOURCE_DIR}/qwen3_5/flashinfer_autotune_test.py)
qvac_grid_ctest(qvac_grid_server NAME qvac_grid_deepseek_decode_graph_http
  GPUS 4 LABELS model gpu deepseek cuda_graph slow TIMEOUT 1800
  REQUIRES QVAC_GRID_TEST_DEEPSEEK_GRAPH_URL EXE "${QVAC_GRID_TEST_PYTHON}"
  ARGS ${CMAKE_CURRENT_SOURCE_DIR}/deepseek/deepseek_decode_graph_http_test.py)
qvac_grid_ctest(qvac_grid_server NAME qvac_grid_deepseek_swa_admission_http
  GPUS 4 LABELS model gpu deepseek cache slow TIMEOUT 1800
  REQUIRES QVAC_GRID_TEST_DEEPSEEK_GRAPH_URL QVAC_GRID_TEST_SWA_CORPUS
  EXE "${QVAC_GRID_TEST_PYTHON}"
  ARGS ${CMAKE_CURRENT_SOURCE_DIR}/deepseek/deepseek_swa_admission_http_test.py)
# Whole-model greedy decoding against the recorded tokens and logprobs.
qvac_grid_ctest(qvac_grid_qwen3_5_greedy_smoke GPUS 1 LABELS model gpu qwen3_5 slow
  TIMEOUT 1800 ARGS ${Q35} ${Q35_TARGET_REF} chat0)
qvac_grid_ctest(qvac_grid_qwen3_5_greedy_smoke NAME qvac_grid_qwen3_5_greedy_tp2_smoke GPUS 2
  LABELS model gpu qwen3_5 tensor_parallel slow
  TIMEOUT 1800 ARGS ${Q35} @QWEN3_5_TP2_PROBE@ chat0 0 0 0 2 triton)
# The same decode replayed from one captured CUDA graph (decode_cuda_graph_runner).
qvac_grid_ctest(qvac_grid_qwen3_5_greedy_smoke NAME qvac_grid_qwen3_5_greedy_graph_smoke GPUS 1
  LABELS model gpu qwen3_5 slow
  TIMEOUT 1800 ARGS ${Q35} ${Q35_TARGET_REF} chat0 0 1 1)
foreach(tp RANGE 1 2)
  qvac_grid_ctest(qvac_grid_qwen3_5_greedy_smoke
    NAME qvac_grid_qwen3_5_batched_prefix_serving_tp${tp} GPUS ${tp}
    LABELS model gpu qwen3_5 upstream tensor_parallel prefix_cache cuda_graph slow TIMEOUT 1800
    REQUIRES QVAC_GRID_TEST_NATIVE_TP${tp}_URL QVAC_GRID_TEST_BATCHED_PREFIX_TP${tp}_REFERENCE
    EXE "${QVAC_GRID_TEST_PYTHON}"
    ARGS ${CMAKE_CURRENT_SOURCE_DIR}/qwen3_5/batched_prefix_cache_test.py ${tp})
  qvac_grid_ctest(qvac_grid_fixed_shape_native
    NAME qvac_grid_qwen3_5_fixed_shape_tp${tp} GPUS ${tp}
    LABELS model gpu qwen3_5 upstream tensor_parallel cuda_graph slow TIMEOUT 7200
    REQUIRES QVAC_GRID_TEST_FIXED_SHAPE_TP${tp}_FIXTURE
    EXE "${QVAC_GRID_TEST_PYTHON}"
    ARGS ${CMAKE_CURRENT_SOURCE_DIR}/qwen3_5/fixed_shape_test.py
      $<TARGET_FILE:qvac_grid_fixed_shape_native> ${Q35} ${tp})
  foreach(suite prefix graph)
    string(TOUPPER "${suite}" suite_upper)
    qvac_grid_ctest(qvac_grid_qwen3_5_greedy_smoke
      NAME qvac_grid_qwen3_5_${suite}_serving_tp${tp} GPUS ${tp}
      LABELS model gpu qwen3_5 upstream tensor_parallel cuda_graph slow TIMEOUT 1800
      REQUIRES QVAC_GRID_TEST_NATIVE_TP${tp}_URL QVAC_GRID_TEST_${suite_upper}_TP${tp}_REFERENCE
        QVAC_GRID_TEST_QWEN3_5_TP${tp}_PROBE QVAC_GRID_TEST_KV_CAPACITY QVAC_GRID_TEST_PREFILL_CHUNK
      EXE "${QVAC_GRID_TEST_PYTHON}"
      ARGS ${CMAKE_CURRENT_SOURCE_DIR}/qwen3_5/serving_optimization_test.py ${suite} ${tp})
  endforeach()
  qvac_grid_ctest(qvac_grid_qwen3_5_greedy_smoke
    NAME qvac_grid_qwen3_5_triton_graph_tp${tp} GPUS ${tp}
    LABELS model gpu qwen3_5 tensor_parallel cuda_graph slow
    TIMEOUT 1800 ARGS ${Q35} @QWEN3_5_TP${tp}_PROBE@ chat0 0 1 1 ${tp} triton)
  qvac_grid_ctest(qvac_grid_qwen3_5_greedy_smoke
    NAME qvac_grid_qwen3_5_piecewise_graph_tp${tp} GPUS ${tp}
    LABELS model gpu qwen3_5 tensor_parallel cuda_graph slow
    TIMEOUT 1800 ARGS ${Q35} @QWEN3_5_TP${tp}_PROBE@ chat0 0 1 1 ${tp} triton 128)
endforeach()
# Every flag the Qwen3.5 runtime rejects fails at startup naming the flag; one
# startup with every accepted flag spelled out serves a request.
# A scheduler process that dies takes the server down: its request fails, the
# server exits non-zero and no rank is left behind (Qwen4Exp TP2; the scheduler
# processes are shared).
qvac_grid_ctest(qvac_grid_server NAME qvac_grid_qwen_worker_failure GPUS 2
  LABELS model gpu qwen multi_gpu TIMEOUT 1800
  EXE "${QVAC_GRID_TEST_PYTHON}"
  ARGS ${PROJECT_SOURCE_DIR}/tests/integration/http_server_integration.py
    --server $<TARGET_FILE:qvac_grid_server> --model @QWEN_MODEL@ --artifacts @ARTIFACTS@
    --tp-size 2 --ep-size 2 --scenario worker-failure)
# A forward batch running longer than --watchdog-timeout takes the server down
# (the scheduler watchdog).
qvac_grid_ctest(qvac_grid_server NAME qvac_grid_qwen_scheduler_watchdog GPUS 2
  LABELS model gpu qwen multi_gpu TIMEOUT 1800
  EXE "${QVAC_GRID_TEST_PYTHON}"
  ARGS ${PROJECT_SOURCE_DIR}/tests/integration/http_server_integration.py
    --server $<TARGET_FILE:qvac_grid_server> --model @QWEN_MODEL@ --artifacts @ARTIFACTS@
    --tp-size 2 --ep-size 2 --scenario watchdog)
qvac_grid_ctest(qvac_grid_server NAME qvac_grid_qwen3_5_flush_allocator GPUS 1
  LABELS model gpu qwen3_5 TIMEOUT 1800
  EXE "${QVAC_GRID_TEST_PYTHON}"
  ARGS ${CMAKE_CURRENT_SOURCE_DIR}/qwen3_5/flush_allocator_test.py
    $<TARGET_FILE:qvac_grid_server> @QWEN3_5_MODEL@ @ARTIFACTS@)
qvac_grid_ctest(qvac_grid_server NAME qvac_grid_qwen3_5_server_flags GPUS 1
  LABELS model gpu qwen3_5 TIMEOUT 1200
  EXE "${QVAC_GRID_TEST_PYTHON}"
  ARGS ${CMAKE_CURRENT_SOURCE_DIR}/qwen3_5/server_flags_test.py
    $<TARGET_FILE:qvac_grid_server> @QWEN3_5_MODEL@ @ARTIFACTS@ @QWEN3_5_PKG@)
qvac_grid_ctest(qvac_grid_server NAME qvac_grid_qwen3_5_hicache_prewarm GPUS 1
  LABELS model gpu qwen3_5 hicache storage http TIMEOUT 1200
  EXE "${QVAC_GRID_TEST_PYTHON}" REQUIRES TMPDIR
  ARGS ${CMAKE_CURRENT_SOURCE_DIR}/integration/http_server_integration.py
    --server $<TARGET_FILE:qvac_grid_server> --model @QWEN3_5_MODEL@ --artifacts @ARTIFACTS@
    --tp-size 1 --context-length 8192 --max-total-tokens 8192 --scenario hicache-prewarm)
# Triton runtime compile: the auto-sized and an explicit recurrent pool, both
# compiled at run time, answer identically.
qvac_grid_ctest(qvac_grid_server NAME qvac_grid_qwen3_5_triton_runtime_compile GPUS 1
  LABELS model gpu qwen3_5 TIMEOUT 1800
  EXE "${QVAC_GRID_TEST_PYTHON}"
  ARGS ${CMAKE_CURRENT_SOURCE_DIR}/qwen3_5/triton_runtime_compile_test.py
    $<TARGET_FILE:qvac_grid_server> @QWEN3_5_MODEL@ @ARTIFACTS@ @QWEN3_5_PKG@)
# Server-level parity: an SGLang server and qvac_grid_server take turns on the
# GPU with the package's serving arguments, serve the same drive_traffic.py
# cases, and must answer identically
# (tools/upstream_reference/traffic_parity.py).
qvac_grid_ctest(qvac_grid_server NAME qvac_grid_qwen3_5_traffic_parity GPUS 1
  LABELS model gpu qwen3_5 slow upstream TIMEOUT 7200
  EXE "${QVAC_GRID_TEST_PYTHON}"
  ARGS ${PROJECT_SOURCE_DIR}/tools/upstream_reference/traffic_parity.py
    --upstream-venv @UPSTREAM_VENV@ --model @QWEN3_5_MODEL@
    --server $<TARGET_FILE:qvac_grid_server> --artifacts @ARTIFACTS@ --package @QWEN3_5_PKG@
    --out ${PROJECT_BINARY_DIR}/qwen3_5_traffic_parity)
# The same traffic with EAGLE (MTP) speculative decoding on both servers (the
# reference server's resolved NEXTN settings; the package's speculative
# section). The reference server counts the draft weights before sizing its
# pools, and its automatic memory fraction leaves no recurrent slot for a
# request on an 80 GB GPU, so both servers take --mem-fraction-static 0.90 (the
# refactor gate's NEXTN profile).
qvac_grid_ctest(qvac_grid_server NAME qvac_grid_qwen3_5_traffic_parity_mtp GPUS 1
  LABELS model gpu qwen3_5 slow upstream TIMEOUT 7200
  EXE "${QVAC_GRID_TEST_PYTHON}"
  ARGS ${PROJECT_SOURCE_DIR}/tools/upstream_reference/traffic_parity.py
    --upstream-venv @UPSTREAM_VENV@ --model @QWEN3_5_MODEL@
    --server $<TARGET_FILE:qvac_grid_server> --artifacts @ARTIFACTS@ --package @QWEN3_5_PKG@
    --upstream-arg=--mem-fraction-static --upstream-arg=0.90
    --native-arg=--mem-fraction-static --native-arg=0.90
    --upstream-arg=--speculative-algorithm --upstream-arg=NEXTN
    --native-arg=--speculative-algorithm --native-arg=NEXTN
    --out ${PROJECT_BINARY_DIR}/qwen3_5_traffic_parity_mtp)
# Fixed batch membership also exercises cache-history ordering: the later
# logprobs case shares a short prefix with earlier prefills. Its first verify
# must use fresh prompt KV before the pending prefix checkpoint is inserted.
qvac_grid_ctest(qvac_grid_server NAME qvac_grid_qwen3_5_traffic_parity_mtp_atomic GPUS 1
  LABELS model gpu qwen3_5 slow upstream TIMEOUT 7200
  EXE "${QVAC_GRID_TEST_PYTHON}"
  ARGS ${PROJECT_SOURCE_DIR}/tools/upstream_reference/traffic_parity.py
    --upstream-venv @UPSTREAM_VENV@ --model @QWEN3_5_MODEL@
    --server $<TARGET_FILE:qvac_grid_server> --artifacts @ARTIFACTS@ --package @QWEN3_5_PKG@
    --batch-request-mode atomic
    --upstream-arg=--mem-fraction-static --upstream-arg=0.90
    --native-arg=--mem-fraction-static --native-arg=0.90
    --upstream-arg=--speculative-algorithm --upstream-arg=NEXTN
    --native-arg=--speculative-algorithm --native-arg=NEXTN
    --out ${PROJECT_BINARY_DIR}/qwen3_5_traffic_parity_mtp_atomic)
# EAGLE draft trees (topk > 1): tree drafting, the tree-masked verify, GDN
# tree verify and the accepted path's KV compaction.
qvac_grid_ctest(qvac_grid_server NAME qvac_grid_qwen3_5_traffic_parity_mtp_tree GPUS 1
  LABELS model gpu qwen3_5 slow upstream TIMEOUT 7200
  EXE "${QVAC_GRID_TEST_PYTHON}"
  ARGS ${PROJECT_SOURCE_DIR}/tools/upstream_reference/traffic_parity.py
    --upstream-venv @UPSTREAM_VENV@ --model @QWEN3_5_MODEL@
    --server $<TARGET_FILE:qvac_grid_server> --artifacts @ARTIFACTS@ --package @QWEN3_5_PKG@
    --upstream-arg=--mem-fraction-static --upstream-arg=0.90
    --native-arg=--mem-fraction-static --native-arg=0.90
    --upstream-arg=--speculative-algorithm --upstream-arg=NEXTN
    --native-arg=--speculative-algorithm --native-arg=NEXTN
    --upstream-arg=--speculative-num-steps --upstream-arg=3
    --native-arg=--speculative-num-steps --native-arg=3
    --upstream-arg=--speculative-eagle-topk --upstream-arg=4
    --native-arg=--speculative-eagle-topk --native-arg=4
    --upstream-arg=--speculative-num-draft-tokens --upstream-arg=8
    --native-arg=--speculative-num-draft-tokens --native-arg=8
    --out ${PROJECT_BINARY_DIR}/qwen3_5_traffic_parity_mtp_tree)

# TP2 also covers the MTP LayerCommunicator fused residual/norm boundary.
qvac_grid_ctest(qvac_grid_server NAME qvac_grid_qwen3_5_traffic_parity_mtp_tree_tp2 GPUS 2
  LABELS model gpu qwen3_5 slow upstream TIMEOUT 7200
  EXE "${QVAC_GRID_TEST_PYTHON}"
  ARGS ${PROJECT_SOURCE_DIR}/tools/upstream_reference/traffic_parity.py
    --upstream-venv @UPSTREAM_VENV@ --model @QWEN3_5_MODEL@
    --server $<TARGET_FILE:qvac_grid_server> --artifacts @ARTIFACTS@ --package @QWEN3_5_PKG@
    --batch-request-mode atomic
    --upstream-arg=--tp-size --upstream-arg=2
    --native-arg=--tp-size --native-arg=2
    --upstream-arg=--max-running-requests --upstream-arg=8
    --native-arg=--max-running-requests --native-arg=8
    --upstream-arg=--max-total-tokens --upstream-arg=49152
    --native-arg=--max-total-tokens --native-arg=49152
    --upstream-arg=--context-length --upstream-arg=32768
    --native-arg=--context-length --native-arg=32768
    --upstream-arg=--max-mamba-cache-size --upstream-arg=48
    --native-arg=--max-mamba-cache-size --native-arg=48
    --upstream-arg=--mem-fraction-static --upstream-arg=0.92
    --native-arg=--mem-fraction-static --native-arg=0.92
    --upstream-arg=--speculative-algorithm --upstream-arg=NEXTN
    --native-arg=--speculative-algorithm --native-arg=NEXTN
    --upstream-arg=--speculative-num-steps --upstream-arg=3
    --native-arg=--speculative-num-steps --native-arg=3
    --upstream-arg=--speculative-eagle-topk --upstream-arg=4
    --native-arg=--speculative-eagle-topk --native-arg=4
    --upstream-arg=--speculative-num-draft-tokens --upstream-arg=8
    --native-arg=--speculative-num-draft-tokens --native-arg=8
    --out ${PROJECT_BINARY_DIR}/qwen3_5_traffic_parity_mtp_tree_tp2)

qvac_grid_ctest(qvac_grid_controlled_sampling_native
  NAME qvac_grid_controlled_sampling GPUS 1
  LABELS gpu qwen3_5 upstream sampling TIMEOUT 1800
  REQUIRES QVAC_GRID_TEST_CONTROLLED_SAMPLING_FIXTURE
  EXE "${QVAC_GRID_TEST_PYTHON}"
  ARGS ${CMAKE_CURRENT_SOURCE_DIR}/qwen3_5/controlled_sampling_test.py
    $<TARGET_FILE:qvac_grid_controlled_sampling_native> @QWEN3_5_PKG@/manifest.json)

# The shared Sampler (penaltylib, SamplingBatchInfo, both sampling backends,
# seeded deterministic sampling) identical to SGLang's penalizers and sampling
# functions, with each package's kernels.
qvac_grid_ctest(qvac_grid_verify_coins_replay
  NAME qvac_grid_verify_coins_differential GPUS 1
  LABELS gpu qwen3_5 upstream sampling speculative TIMEOUT 600
  EXE "${QVAC_GRID_TEST_PYTHON}"
  ARGS ${CMAKE_CURRENT_SOURCE_DIR}/runtime/sampler_differential.py
    @UPSTREAM_VENV@ $<TARGET_FILE:qvac_grid_verify_coins_replay>
    ${PROJECT_SOURCE_DIR}/tools/upstream_reference/verify_coins_differential.py
    @QWEN3_5_PKG@/manifest.json)
qvac_grid_ctest(qvac_grid_sampler_replay
  NAME qvac_grid_sampler_differential GPUS 1
  LABELS gpu qwen3_5 upstream sampling TIMEOUT 1800
  EXE "${QVAC_GRID_TEST_PYTHON}"
  ARGS ${CMAKE_CURRENT_SOURCE_DIR}/runtime/sampler_differential.py
    @UPSTREAM_VENV@ $<TARGET_FILE:qvac_grid_sampler_replay>
    ${PROJECT_SOURCE_DIR}/tools/upstream_reference/sampler_differential.py
    @QWEN3_5_PKG@/manifest.json)
qvac_grid_ctest(qvac_grid_sampler_replay
  NAME qvac_grid_qwen_sampler_differential GPUS 1
  LABELS gpu qwen upstream sampling TIMEOUT 1800
  EXE "${QVAC_GRID_TEST_PYTHON}"
  ARGS ${CMAKE_CURRENT_SOURCE_DIR}/runtime/sampler_differential.py
    @UPSTREAM_VENV@ $<TARGET_FILE:qvac_grid_sampler_replay>
    ${PROJECT_SOURCE_DIR}/tools/upstream_reference/sampler_differential.py
    ${QWEN_MANIFEST})

qvac_grid_ctest(qvac_grid_gpu_timer_span_smoke GPUS 1
  LABELS gpu runtime cuda_graph TIMEOUT 300
  REQUIRES QVAC_GRID_TEST_GLOBALTIMER_MANIFEST
  ARGS @GLOBALTIMER_MANIFEST@)

qvac_grid_ctest(qvac_grid_flashinfer_runtime_smoke GPUS 1 TIMEOUT 1800
  LABELS gpu runtime_compile cuda_graph ARGS @QWEN3_5_PKG@/manifest.json)

# The DSpark Markov draft block (MarkovSampleStep, DraftNoise) bit-identical to
# SGLang's: tokens, step logits, noise offset.
qvac_grid_ctest(qvac_grid_deepseek_dspark_markov_replay
  NAME qvac_grid_deepseek_dspark_markov_differential GPUS 1
  LABELS gpu deepseek upstream speculative TIMEOUT 1200
  EXE "${QVAC_GRID_TEST_PYTHON}"
  ARGS ${CMAKE_CURRENT_SOURCE_DIR}/kernels/deepseek_fixture_differential.py
    @UPSTREAM_VENV@ $<TARGET_FILE:qvac_grid_deepseek_dspark_markov_replay>
    ${PROJECT_SOURCE_DIR}/tools/upstream_reference/dspark_markov_fixture.py
    @DS_PKG@/manifest.json @DS_PKG@ @DEVICE@)
# The DSpark draft stages' unfused mHC boundaries (hc_pre without the norm,
# RMSNorm, standalone hc_post) and RMSNorm bit-identical to SGLang's.
qvac_grid_ctest(qvac_grid_deepseek_dspark_stage_boundary_replay
  NAME qvac_grid_deepseek_dspark_stage_boundary_differential GPUS 1
  LABELS gpu deepseek upstream speculative TIMEOUT 1200
  EXE "${QVAC_GRID_TEST_PYTHON}"
  ARGS ${CMAKE_CURRENT_SOURCE_DIR}/kernels/deepseek_fixture_differential.py
    @UPSTREAM_VENV@ $<TARGET_FILE:qvac_grid_deepseek_dspark_stage_boundary_replay>
    ${PROJECT_SOURCE_DIR}/tools/upstream_reference/dspark_stage_boundary_fixture.py
    @DS_PKG@/manifest.json @DS_PKG@ @DEVICE@)
# The DSpark draft block's SWA keys (the context window before the block, then
# every block row, shared by the block's rows) bit-identical to SGLang's.
qvac_grid_ctest(qvac_grid_deepseek_dspark_swa_indices_replay
  NAME qvac_grid_deepseek_dspark_swa_indices_differential GPUS 1
  LABELS gpu deepseek upstream speculative TIMEOUT 1200
  EXE "${QVAC_GRID_TEST_PYTHON}"
  ARGS ${CMAKE_CURRENT_SOURCE_DIR}/kernels/deepseek_fixture_differential.py
    @UPSTREAM_VENV@ $<TARGET_FILE:qvac_grid_deepseek_dspark_swa_indices_replay>
    ${PROJECT_SOURCE_DIR}/tools/upstream_reference/dspark_swa_indices_fixture.py
    @DS_PKG@/manifest.json @DS_PKG@ @DEVICE@)

qvac_grid_ctest(qvac_grid_batch_invariant_smoke
  NAME qvac_grid_batch_invariant_differential GPUS 1 LABELS gpu upstream
  EXE "${QVAC_GRID_TEST_PYTHON}"
  ARGS ${CMAKE_CURRENT_SOURCE_DIR}/kernels/batch_invariant_differential.py
    @UPSTREAM_VENV@ $<TARGET_FILE:qvac_grid_batch_invariant_smoke>
    ${PROJECT_SOURCE_DIR}/tools/upstream_reference/batch_invariant_fixture.py
    ${QWEN_MANIFEST} @DEVICE@)

qvac_grid_ctest(qvac_grid_batch_invariant_smoke
  NAME qvac_grid_qwen3_5_batch_invariant_differential GPUS 1 LABELS gpu upstream qwen3_5
  EXE "${QVAC_GRID_TEST_PYTHON}"
  ARGS ${CMAKE_CURRENT_SOURCE_DIR}/kernels/batch_invariant_differential.py
    @UPSTREAM_VENV@ $<TARGET_FILE:qvac_grid_batch_invariant_smoke>
    ${PROJECT_SOURCE_DIR}/tools/upstream_reference/batch_invariant_fixture.py
    @QWEN3_5_PKG@/manifest.json @DEVICE@)

qvac_grid_ctest(qvac_grid_server NAME qvac_grid_qwen_deterministic_logprob_http
  GPUS 2 LABELS gpu model qwen multi_gpu upstream
  EXE "${QVAC_GRID_TEST_PYTHON}"
  ARGS ${CMAKE_CURRENT_SOURCE_DIR}/qwen4_exp/deterministic_logprob_http_test.py
  REQUIRES QVAC_GRID_TEST_QWEN_DETERMINISTIC_URL QVAC_GRID_TEST_QWEN_LOGPROB_REFERENCE)
qvac_grid_ctest(qvac_grid_server NAME qvac_grid_qwen_mtp_sampled_reference_http
  GPUS 2 LABELS gpu model qwen multi_gpu upstream speculative
  EXE "${QVAC_GRID_TEST_PYTHON}"
  ARGS ${CMAKE_CURRENT_SOURCE_DIR}/qwen4_exp/mtp_sampled_reference_http_test.py
  REQUIRES QVAC_GRID_TEST_QWEN_MTP_SAMPLED_URL QVAC_GRID_TEST_QWEN_MTP_SAMPLED_REFERENCE)
qvac_grid_ctest(qvac_grid_fp8_block32_replay NAME qvac_grid_fp8_block32_differential
  GPUS 1 LABELS gpu deepseek reference TIMEOUT 3600
  EXE "${QVAC_GRID_TEST_PYTHON}"
  ARGS ${PROJECT_SOURCE_DIR}/tools/upstream_reference/fp8_block32_differential.py
    --venv @UPSTREAM_VENV@ --native $<TARGET_FILE:qvac_grid_fp8_block32_replay>
    --manifest @DS_PKG@/manifest.json --artifacts @DS_PKG@ --device @DEVICE@
    --out ${CMAKE_CURRENT_BINARY_DIR}/fp8-block32-reference)

qvac_grid_ctest(qvac_grid_logits_processor_replay
  NAME qvac_grid_logits_processor_differential LABELS cpu upstream TIMEOUT 600
  EXE "${QVAC_GRID_TEST_PYTHON}"
  ARGS ${CMAKE_CURRENT_SOURCE_DIR}/layers/logits_processor_differential.py
    @UPSTREAM_VENV@ $<TARGET_FILE:qvac_grid_logits_processor_replay>
    ${PROJECT_SOURCE_DIR}/tools/upstream_reference/logits_processor_differential.py)

qvac_grid_ctest(qvac_grid_rotary_embedding_replay
  NAME qvac_grid_rotary_embedding_differential LABELS cpu upstream TIMEOUT 600
  EXE "${QVAC_GRID_TEST_PYTHON}"
  ARGS ${CMAKE_CURRENT_SOURCE_DIR}/layers/rotary_embedding_differential.py
    @UPSTREAM_VENV@ $<TARGET_FILE:qvac_grid_rotary_embedding_replay>
    ${PROJECT_SOURCE_DIR}/tools/upstream_reference/rotary_embedding_differential.py)

qvac_grid_ctest(qvac_grid_rotary_embedding_replay
  NAME qvac_grid_complex_rotary_embedding_cuda_differential LABELS gpu upstream deepseek_v4 TIMEOUT 600
  EXE "${QVAC_GRID_TEST_PYTHON}"
  ARGS ${CMAKE_CURRENT_SOURCE_DIR}/layers/rotary_embedding_differential.py
    @UPSTREAM_VENV@ $<TARGET_FILE:qvac_grid_rotary_embedding_replay>
    ${PROJECT_SOURCE_DIR}/tools/upstream_reference/rotary_embedding_differential.py --complex-cuda)

qvac_grid_ctest(qvac_grid_qwen3_5_weight_loader_replay
  NAME qvac_grid_qwen3_5_weight_loader_differential LABELS cpu upstream qwen3_5 TIMEOUT 600
  EXE "${QVAC_GRID_TEST_PYTHON}"
  ARGS ${CMAKE_CURRENT_SOURCE_DIR}/layers/qwen3_5_weight_loader_differential.py
    @UPSTREAM_VENV@ $<TARGET_FILE:qvac_grid_qwen3_5_weight_loader_replay>
    ${PROJECT_SOURCE_DIR}/tools/upstream_reference/qwen3_5_weight_loader_differential.py)
qvac_grid_ctest(qvac_grid_json_array_tools_smoke LABELS cpu)
qvac_grid_ctest(qvac_grid_json_array_tools_smoke
  NAME qvac_grid_json_array_tools_differential LABELS cpu differential
  EXE "${QVAC_GRID_TEST_PYTHON}"
  REQUIRES QVAC_GRID_TEST_UPSTREAM_SOURCE
  ARGS ${CMAKE_CURRENT_SOURCE_DIR}/runtime/json_array_tools_differential.py
    $<TARGET_FILE:qvac_grid_json_array_tools_smoke>)

qvac_grid_ctest(qvac_grid_deepseek_v41_tensor_replay
  NAME qvac_grid_deepseek_v41_tensor_gpu_differential LABELS gpu deepseek upstream GPUS 1
  EXE ${QVAC_GRID_TEST_PYTHON}
  ARGS ${CMAKE_CURRENT_SOURCE_DIR}/deepseek/deepseek_v41_tensor_differential.py
    $<TARGET_FILE:qvac_grid_deepseek_v41_tensor_replay> @DS_PKG@/manifest.json @DS_PKG@ TIMEOUT 600)
qvac_grid_ctest(qvac_grid_deepseek_v41_tensor_replay
  NAME qvac_grid_deepseek_v41_tensor_differential LABELS cpu deepseek upstream
  EXE ${QVAC_GRID_TEST_PYTHON}
  ARGS ${CMAKE_CURRENT_SOURCE_DIR}/deepseek/deepseek_v41_tensor_differential.py
    $<TARGET_FILE:qvac_grid_deepseek_v41_tensor_replay> TIMEOUT 180)
qvac_grid_ctest(qvac_grid_deepseek_v41_cpu_replay
  NAME qvac_grid_deepseek_v41_cpu_differential LABELS cpu deepseek upstream
  EXE "${QVAC_GRID_TEST_PYTHON}" REQUIRES QVAC_GRID_TEST_UPSTREAM_SOURCE
  ENV QVAC_GRID_TEST_MODEL_REGISTRY=${QVAC_GRID_MODEL_REGISTRY_BUILD_DIR}/models.json
  ARGS ${CMAKE_CURRENT_SOURCE_DIR}/deepseek/deepseek_v41_cpu_differential.py
    $<TARGET_FILE:qvac_grid_deepseek_v41_cpu_replay> TIMEOUT 120)
qvac_grid_ctest(qvac_grid_linear_attn_backend_smoke
  NAME qvac_grid_linear_attn_backend_differential LABELS cpu upstream differential
  EXE "${QVAC_GRID_TEST_PYTHON}" REQUIRES QVAC_GRID_TEST_UPSTREAM_SOURCE
  ARGS ${CMAKE_CURRENT_SOURCE_DIR}/runtime/linear_attn_backend_differential.py
    $<TARGET_FILE:qvac_grid_linear_attn_backend_smoke>)

qvac_grid_ctest(qvac_grid_flashinfer_gdn_mtp_smoke GPUS 1 LABELS gpu kernels upstream differential
  REQUIRES QVAC_GRID_TEST_QWEN_MANIFEST QVAC_GRID_TEST_GDN_MTP_FIXTURE
  ARGS @GDN_MTP_MANIFEST@ @DEVICE@ @GDN_MTP_FIXTURE@)

qvac_grid_ctest(qvac_grid_flashinfer_gdn_prefill_smoke
  NAME qvac_grid_gdn_dispatcher_extend GPUS 1 LABELS gpu kernels upstream differential
  REQUIRES QVAC_GRID_TEST_QWEN_MANIFEST QVAC_GRID_TEST_GDN_DISPATCHER_FIXTURE
  ARGS @GDN_MTP_MANIFEST@ @DEVICE@ @GDN_DISPATCHER_FIXTURE@ dispatcher)

qvac_grid_ctest(qvac_grid_gated_delta_layer_smoke GPUS 1 LABELS gpu kernels qwen qwen3_5
  REQUIRES QVAC_GRID_TEST_QWEN_MANIFEST ARGS @GDN_MTP_MANIFEST@)

qvac_grid_ctest(qvac_grid_flashinfer_gdn_decode_smoke GPUS 1 LABELS gpu kernels upstream differential
  REQUIRES QVAC_GRID_TEST_QWEN_MANIFEST QVAC_GRID_TEST_GDN_DECODE_FIXTURE
  ARGS @GDN_MTP_MANIFEST@ @DEVICE@ @GDN_DECODE_FIXTURE@)

qvac_grid_ctest(qvac_grid_linear_attn_backend_smoke
  NAME qvac_grid_cute_source_fingerprints LABELS cpu kernels
  EXE "${QVAC_GRID_TEST_PYTHON}"
  ARGS ${CMAKE_CURRENT_SOURCE_DIR}/runtime/cute_source_fingerprints_test.py)
qvac_grid_ctest(qvac_grid_linear_attn_backend_smoke
  NAME qvac_grid_cute_resolver_keying LABELS cpu kernels
  EXE "${QVAC_GRID_TEST_PYTHON}"
  ARGS ${CMAKE_CURRENT_SOURCE_DIR}/runtime/cute_resolver_keying_test.py)
qvac_grid_ctest(qvac_grid_linear_attn_backend_smoke
  NAME qvac_grid_extract_gluon_kernels LABELS cpu kernels
  EXE "${QVAC_GRID_TEST_PYTHON}"
  ARGS ${CMAKE_CURRENT_SOURCE_DIR}/runtime/extract_gluon_kernels_test.py)
qvac_grid_ctest(qvac_grid_linear_attn_backend_smoke
  NAME qvac_grid_bf16_splitk_selector LABELS cpu kernels upstream differential
  EXE "${QVAC_GRID_TEST_PYTHON}" REQUIRES QVAC_GRID_TEST_UPSTREAM_SOURCE
  ARGS ${CMAKE_CURRENT_SOURCE_DIR}/kernels/bf16_splitk_selector_test.py)
qvac_grid_ctest(qvac_grid_linear_attn_backend_smoke
  NAME qvac_grid_vision_fa4_runtime_recipe GPUS 1 LABELS gpu kernels upstream differential build
  EXE "${QVAC_GRID_TEST_PYTHON}" TIMEOUT 1800
  REQUIRES QVAC_GRID_TEST_UPSTREAM_SOURCE QVAC_GRID_TEST_VISION_CONFIG QVAC_GRID_MM_EVIDENCE_DIR
  ARGS ${CMAKE_CURRENT_SOURCE_DIR}/kernels/vision_fa4_runtime_recipe.py)

qvac_grid_ctest(qvac_grid_gdn_recurrent_extend_smoke GPUS 1 LABELS gpu kernels upstream differential cuda_graph
  REQUIRES QVAC_GRID_TEST_QWEN_MANIFEST QVAC_GRID_TEST_GDN_RECURRENT_FIXTURE
  ARGS @GDN_MTP_MANIFEST@ @DEVICE@ @GDN_RECURRENT_FIXTURE@)
qvac_grid_ctest(qvac_grid_gdn_replayssm_spec_replay GPUS 1
  LABELS gpu kernels attention speculative upstream differential cuda_graph
  REQUIRES QVAC_GRID_TEST_QWEN_MANIFEST QVAC_GRID_TEST_GDN_REPLAYSSM_FIXTURE
  ARGS @GDN_MTP_MANIFEST@ @DEVICE@ @GDN_REPLAYSSM_FIXTURE@)

qvac_grid_ctest(qvac_grid_kda_replay GPUS 1 LABELS gpu kernels upstream differential cuda_graph
  REQUIRES QVAC_GRID_TEST_QWEN_MANIFEST QVAC_GRID_TEST_KDA_FIXTURE
  ARGS @GDN_MTP_MANIFEST@ @DEVICE@ @KDA_FIXTURE@)
qvac_grid_ctest(qvac_grid_kda_replay NAME qvac_grid_kda_singleton_package_replay
  GPUS 1 LABELS gpu kernels upstream differential cuda_graph
  REQUIRES QVAC_GRID_TEST_QWEN_MANIFEST QVAC_GRID_TEST_KDA_FIXTURE
  ARGS @GDN_MTP_MANIFEST@ @DEVICE@ @KDA_FIXTURE@ --package-tuning)
qvac_grid_ctest(qvac_grid_kda_replay NAME qvac_grid_kda_attention_dp_package_replay
  GPUS 1 LABELS gpu kernels upstream differential cuda_graph dp_attention
  REQUIRES QVAC_GRID_TEST_QWEN_MANIFEST QVAC_GRID_TEST_KDA_FIXTURE
  ARGS @GDN_MTP_MANIFEST@ @DEVICE@ @KDA_FIXTURE@ --package-tuning)
qvac_grid_ctest(qvac_grid_kda_state_pool_smoke LABELS cpu runtime attention)
qvac_grid_ctest(qvac_grid_nvfp4_cute_linear_replay GPUS 1 LABELS gpu kernels upstream differential cuda_graph
  REQUIRES QVAC_GRID_TEST_NVFP4_MANIFEST QVAC_GRID_TEST_NVFP4_LINEAR_FIXTURE
  ARGS @NVFP4_MANIFEST@ @DEVICE@ @NVFP4_LINEAR_FIXTURE@)
qvac_grid_ctest(qvac_grid_nvfp4_cute_linear_replay NAME qvac_grid_nvfp4_cute_tactics_replay
  GPUS 1 TIMEOUT 3600 LABELS gpu kernels upstream differential cuda_graph
  REQUIRES QVAC_GRID_TEST_NVFP4_MANIFEST QVAC_GRID_TEST_NVFP4_TACTICS_FIXTURE
  ARGS @NVFP4_MANIFEST@ @DEVICE@ @NVFP4_TACTICS_FIXTURE@ --package-tuning)
qvac_grid_ctest(qvac_grid_mqa_logits_replay GPUS 1 TIMEOUT 900 LABELS gpu kernels upstream differential cuda_graph
  REQUIRES QVAC_GRID_TEST_NVFP4_MANIFEST QVAC_GRID_TEST_MQA_LOGITS_FIXTURE
  ARGS @NVFP4_MANIFEST@ @DEVICE@ @MQA_LOGITS_FIXTURE@)
qvac_grid_ctest(qvac_grid_hc_prenorm_replay GPUS 1 LABELS gpu kernels upstream differential cuda_graph
  REQUIRES QVAC_GRID_TEST_NVFP4_MANIFEST QVAC_GRID_TEST_HC_PRENORM_FIXTURE
  ARGS @NVFP4_MANIFEST@ @DEVICE@ @HC_PRENORM_FIXTURE@)
qvac_grid_ctest(qvac_grid_bf16_gemm_replay GPUS 1 TIMEOUT 1800 LABELS gpu kernels upstream differential cuda_graph
  REQUIRES QVAC_GRID_TEST_NVFP4_MANIFEST QVAC_GRID_TEST_BF16_GEMM_FIXTURE
  ARGS @NVFP4_MANIFEST@ @DEVICE@ @BF16_GEMM_FIXTURE@)
qvac_grid_ctest(qvac_grid_nvfp4_quantizer_replay GPUS 1 LABELS gpu kernels upstream differential cuda_graph
  REQUIRES QVAC_GRID_TEST_NVFP4_MANIFEST QVAC_GRID_TEST_NVFP4_QUANTIZER_FIXTURE
  ARGS @NVFP4_MANIFEST@ @DEVICE@ @NVFP4_QUANTIZER_FIXTURE@)
qvac_grid_ctest(qvac_grid_nvfp4_trtllm_moe_replay GPUS 1 LABELS gpu kernels upstream differential cuda_graph
  REQUIRES QVAC_GRID_TEST_NVFP4_MANIFEST QVAC_GRID_TEST_NVFP4_TRTLLM_MOE_FIXTURE
  ARGS @NVFP4_MANIFEST@ @DEVICE@ @NVFP4_TRTLLM_MOE_FIXTURE@)
qvac_grid_ctest(qvac_grid_nvfp4_trtllm_moe_replay
  NAME qvac_grid_nvfp4_trtllm_bypassed_moe_replay GPUS 1 LABELS gpu kernels upstream differential cuda_graph
  REQUIRES QVAC_GRID_TEST_NVFP4_MANIFEST QVAC_GRID_TEST_NVFP4_TRTLLM_BYPASSED_MOE_FIXTURE
  ARGS @NVFP4_MANIFEST@ @DEVICE@ @NVFP4_TRTLLM_BYPASSED_MOE_FIXTURE@)
qvac_grid_ctest(qvac_grid_flashinfer_sparse_mla_replay GPUS 1 LABELS gpu kernels attention differential cuda_graph
  REQUIRES QVAC_GRID_TEST_NVFP4_MANIFEST ARGS @NVFP4_MANIFEST@ @DEVICE@)
qvac_grid_ctest(qvac_grid_trtllm_sparse_mla_replay GPUS 1 LABELS gpu kernels upstream differential cuda_graph
  REQUIRES QVAC_GRID_TEST_NVFP4_MANIFEST QVAC_GRID_TEST_TRTLLM_SPARSE_MLA_FIXTURE
  ARGS @NVFP4_MANIFEST@ @DEVICE@ @TRTLLM_SPARSE_MLA_FIXTURE@)
qvac_grid_ctest(qvac_grid_dsa_trtllm_replay GPUS 1 LABELS gpu attention memory upstream differential cuda_graph
  REQUIRES QVAC_GRID_TEST_NVFP4_MANIFEST QVAC_GRID_TEST_DSA_TRTLLM_FIXTURE
  ARGS @NVFP4_MANIFEST@ @DEVICE@ @DSA_TRTLLM_FIXTURE@)
qvac_grid_ctest(qvac_grid_dsa_trtllm_dense_replay GPUS 1 LABELS gpu attention memory upstream differential cuda_graph
  REQUIRES QVAC_GRID_TEST_NVFP4_MANIFEST QVAC_GRID_TEST_DSA_TRTLLM_DENSE_FIXTURE
  ARGS @NVFP4_MANIFEST@ @DEVICE@ @DSA_TRTLLM_DENSE_FIXTURE@)
qvac_grid_ctest(qvac_grid_flashinfer_kda_prefill_replay GPUS 1 LABELS gpu kernels upstream differential cuda_graph TIMEOUT 1800
  REQUIRES QVAC_GRID_TEST_NVFP4_MANIFEST QVAC_GRID_TEST_FLASHINFER_KDA_PREFILL_FIXTURE
  ARGS @NVFP4_MANIFEST@ @DEVICE@ @FLASHINFER_KDA_PREFILL_FIXTURE@)

qvac_grid_ctest(qvac_grid_kda_verify_replay GPUS 1 LABELS gpu attention upstream differential cuda_graph
  REQUIRES QVAC_GRID_TEST_QWEN_MANIFEST QVAC_GRID_TEST_KDA_VERIFY_FIXTURE
  ARGS @GDN_MTP_MANIFEST@ @DEVICE@)
qvac_grid_ctest(qvac_grid_kda_verify_replay NAME qvac_grid_kda_replayssm_verify_replay GPUS 1
  LABELS gpu attention speculative upstream differential cuda_graph TIMEOUT 1800
  REQUIRES QVAC_GRID_TEST_DSA_MANIFEST QVAC_GRID_TEST_KDA_VERIFY_FIXTURE
  ARGS @DEVICE@ --replayssm)
qvac_grid_ctest(qvac_grid_kda_verify_replay NAME qvac_grid_kda_nv_cutedsl_verify_replay GPUS 1
  LABELS gpu attention speculative upstream differential cuda_graph TIMEOUT 1800
  REQUIRES QVAC_GRID_TEST_DSA_MANIFEST QVAC_GRID_TEST_KDA_NV_CUTEDSL_VERIFY_FIXTURE
  ARGS @DEVICE@ --nv-cutedsl)
qvac_grid_ctest(qvac_grid_kda_cutedsl_verify_smoke LABELS cpu runtime attention speculative)
qvac_grid_ctest(qvac_grid_linear_attn_backend_smoke
  NAME qvac_grid_kda_cutedsl_verify_recipe LABELS cpu kernels speculative
  EXE "${QVAC_GRID_TEST_PYTHON}"
  ARGS ${CMAKE_CURRENT_SOURCE_DIR}/runtime/kda_cutedsl_verify_recipe_test.py)
qvac_grid_ctest(qvac_grid_mamba_track_states_smoke GPUS 1 LABELS gpu kernels upstream cuda_graph
  REQUIRES QVAC_GRID_TEST_QWEN_MANIFEST
  ARGS @GDN_MTP_MANIFEST@ @DEVICE@)

qvac_grid_ctest(qvac_grid_qwen_mtp_input_fusion_smoke
  NAME qvac_grid_qwen3_5_mtp_input_fusion GPUS 1 LABELS model gpu qwen3_5 cuda_graph
  ARGS ${Q35} standard)
qvac_grid_ctest(qvac_grid_qwen_mtp_input_fusion_smoke
  NAME qvac_grid_qwen4_mtp_input_fusion GPUS 1 LABELS model gpu qwen cuda_graph
  REQUIRES QVAC_GRID_TEST_QWEN_MANIFEST
  ARGS @QWEN_MODEL@ @GDN_MTP_MANIFEST@ hc)

qvac_grid_ctest(qvac_grid_server
  NAME qvac_grid_gdn_backend_startup GPUS 1 TIMEOUT 3000 LABELS model gpu qwen3_5 slow
  EXE "${QVAC_GRID_TEST_PYTHON}" REQUIRES QVAC_GRID_TEST_QWEN3_5_MODEL
  ARGS ${CMAKE_CURRENT_SOURCE_DIR}/runtime/gdn_backend_startup.py
    $<TARGET_FILE:qvac_grid_server> $<TARGET_FILE:qvac_grid_rank_worker>
    ${PROJECT_BINARY_DIR}/artifacts @QWEN3_5_MODEL@)

qvac_grid_ctest(qvac_grid_server
  NAME qvac_grid_gdn_backend_startup_graphs GPUS 1 TIMEOUT 3000 LABELS model gpu qwen3_5 slow cuda_graph
  EXE "${QVAC_GRID_TEST_PYTHON}" REQUIRES QVAC_GRID_TEST_QWEN3_5_MODEL
  ARGS ${CMAKE_CURRENT_SOURCE_DIR}/runtime/gdn_backend_startup.py
    $<TARGET_FILE:qvac_grid_server> $<TARGET_FILE:qvac_grid_rank_worker>
    ${PROJECT_BINARY_DIR}/artifacts @QWEN3_5_MODEL@ --graphs)

qvac_grid_ctest(qvac_grid_server
  NAME qvac_grid_qwen3_5_gdn_prefix_checkpoints GPUS 1 TIMEOUT 3000 LABELS model gpu qwen3_5 slow cuda_graph
  EXE "${QVAC_GRID_TEST_PYTHON}" REQUIRES QVAC_GRID_TEST_QWEN3_5_MODEL
  ARGS ${CMAKE_CURRENT_SOURCE_DIR}/runtime/gdn_backend_startup.py
    $<TARGET_FILE:qvac_grid_server> $<TARGET_FILE:qvac_grid_rank_worker>
    ${PROJECT_BINARY_DIR}/artifacts @QWEN3_5_MODEL@ --graphs --prefix-cache)

# Qwen4Exp automatic selection must depend on scheduling, not its head count.
foreach(gdn_case IN ITEMS automatic unchunked deterministic)
  set(gdn_args --qwen4)
  if(gdn_case STREQUAL "unchunked")
    list(APPEND gdn_args --chunk-size -1 --expected-backend triton)
  elseif(gdn_case STREQUAL "deterministic")
    list(APPEND gdn_args --deterministic --expected-backend triton)
  endif()
  qvac_grid_ctest(qvac_grid_server
    NAME qvac_grid_qwen4_gdn_backend_${gdn_case} GPUS 2 TIMEOUT 3000 LABELS model gpu multi_gpu qwen slow
    EXE "${QVAC_GRID_TEST_PYTHON}" REQUIRES QVAC_GRID_TEST_QWEN_MODEL
    ARGS ${CMAKE_CURRENT_SOURCE_DIR}/runtime/gdn_backend_startup.py
      $<TARGET_FILE:qvac_grid_server> $<TARGET_FILE:qvac_grid_rank_worker>
      ${PROJECT_BINARY_DIR}/artifacts @QWEN_MODEL@ ${gdn_args})
endforeach()

qvac_grid_ctest(qvac_grid_qwen3_5_decoder_layer_smoke GPUS 1
  LABELS model gpu qwen3_5 differential cuda_graph ARGS ${Q35})

qvac_grid_ctest(qvac_grid_gated_delta_config_smoke LABELS cpu model qwen)

qvac_grid_ctest(qvac_grid_qwen_gated_delta_smoke
  NAME qvac_grid_gated_delta_config_gpu GPUS 1 TIMEOUT 1800
  LABELS gpu model qwen cuda_graph
  EXE "${QVAC_GRID_TEST_PYTHON}"
  ARGS ${CMAKE_CURRENT_SOURCE_DIR}/qwen4_exp/gated_delta_config_gpu.py
    $<TARGET_FILE:qvac_grid_qwen_gated_delta_smoke> @QWEN_MODEL@ @COMMON_OPS@ ${QWEN_MANIFEST})
qvac_grid_ctest(qvac_grid_paged_token_to_kv_pool_allocator_replay
  NAME qvac_grid_token_to_kv_pool_allocator_differential LABELS cpu upstream TIMEOUT 180
  EXE "${QVAC_GRID_TEST_PYTHON}"
  ARGS ${CMAKE_CURRENT_SOURCE_DIR}/runtime/token_allocator_differential.py
    @UPSTREAM_VENV@ $<TARGET_FILE:qvac_grid_paged_token_to_kv_pool_allocator_replay>)

qvac_grid_ctest(qvac_grid_mamba_no_buffer_smoke
  NAME qvac_grid_mamba_no_buffer_differential LABELS cpu upstream TIMEOUT 120
  EXE "${QVAC_GRID_TEST_PYTHON}"
  ARGS ${CMAKE_CURRENT_SOURCE_DIR}/runtime/mamba_no_buffer_differential.py
    @UPSTREAM_VENV@ $<TARGET_FILE:qvac_grid_mamba_no_buffer_smoke>
    ${PROJECT_SOURCE_DIR}/tools/upstream_reference/mamba_no_buffer_reference.py)

qvac_grid_ctest(qvac_grid_shared_vocab_rope_gpu_smoke GPUS 1 LABELS gpu qwen layers cuda_graph
  ARGS ${QWEN_MANIFEST})

qvac_grid_ctest(qvac_grid_deepseek_shared_boundary_smoke GPUS 1 LABELS gpu deepseek layers
  ARGS @DS_MODEL@ @DS_PKG@ 4)

qvac_grid_ctest(qvac_grid_mhc_dispatch_smoke
  NAME qvac_grid_mhc_differential LABELS cpu upstream TIMEOUT 600
  REQUIRES QVAC_GRID_TEST_UPSTREAM_SOURCE
  EXE "${QVAC_GRID_TEST_PYTHON}"
  ARGS ${CMAKE_CURRENT_SOURCE_DIR}/layers/mhc_differential.py
    $<TARGET_FILE:qvac_grid_mhc_dispatch_smoke>)
qvac_grid_ctest(qvac_grid_deepseek_v4_mhc_dispatch_replay
  NAME qvac_grid_mhc_dispatch_differential GPUS 1 LABELS gpu deepseek reference TIMEOUT 1800
  EXE "${QVAC_GRID_TEST_PYTHON}" REQUIRES QVAC_GRID_TEST_MHC_BASELINE
  ARGS ${CMAKE_CURRENT_SOURCE_DIR}/deepseek/mhc_dispatch_differential.py
    @DS_MODEL@ @DS_PKG@ $<TARGET_FILE:qvac_grid_deepseek_v4_mhc_dispatch_replay>
    @DEVICE@ ${CMAKE_CURRENT_BINARY_DIR}/mhc-dispatch-reference)

qvac_grid_ctest(qvac_grid_qsa_attn_backend_smoke LABELS cpu runtime attention)

qvac_grid_ctest(qvac_grid_flashattention_backend_replay
  NAME qvac_grid_fa3_differential LABELS gpu upstream differential attention cuda_graph
  GPUS 1 EXE "${QVAC_GRID_TEST_PYTHON}" TIMEOUT 1800
  REQUIRES QVAC_GRID_TEST_UPSTREAM_VENV QVAC_GRID_TEST_FA3_MANIFEST TMPDIR
  ARGS ${CMAKE_CURRENT_SOURCE_DIR}/runtime/fa3_paged_differential.py
    $<TARGET_FILE:qvac_grid_flashattention_backend_replay>)
qvac_grid_ctest(qvac_grid_flashattention_backend_replay
  NAME qvac_grid_fa3_metadata_differential LABELS cpu upstream differential speculative
  EXE "${QVAC_GRID_TEST_PYTHON}" REQUIRES QVAC_GRID_TEST_UPSTREAM_SOURCE
  ARGS ${CMAKE_CURRENT_SOURCE_DIR}/runtime/flashattention_backend_differential.py
    $<TARGET_FILE:qvac_grid_flashattention_backend_replay>)
foreach(tp IN ITEMS 1 2)
  qvac_grid_ctest(qvac_grid_flashattention_backend_replay
    NAME qvac_grid_fa3_gpu_tp${tp}_differential LABELS gpu upstream differential qwen3_5 speculative attention cuda_graph
    GPUS 1 EXE "${QVAC_GRID_TEST_PYTHON}"
    REQUIRES QVAC_GRID_TEST_UPSTREAM_SOURCE QVAC_GRID_TEST_UPSTREAM_VENV QVAC_GRID_TEST_FA3_MANIFEST TMPDIR
    ARGS ${CMAKE_CURRENT_SOURCE_DIR}/runtime/flashattention_backend_differential.py
      $<TARGET_FILE:qvac_grid_flashattention_backend_replay> --gpu --tp-size ${tp})
endforeach()

qvac_grid_ctest(qvac_grid_moe_replay
  NAME qvac_grid_moe_differential LABELS cpu upstream TIMEOUT 600
  EXE "${QVAC_GRID_TEST_PYTHON}" REQUIRES QVAC_GRID_TEST_UPSTREAM_SOURCE
  ARGS ${CMAKE_CURRENT_SOURCE_DIR}/layers/moe_differential.py
    @UPSTREAM_VENV@ $<TARGET_FILE:qvac_grid_moe_replay>)

qvac_grid_ctest(qvac_grid_moe_replay
  NAME qvac_grid_moe_contracts LABELS cpu ARGS --contracts)

qvac_grid_ctest(qvac_grid_gated_delta_input_projection_smoke
  NAME qvac_grid_gdn_hybrid_dispatch GPUS 1 LABELS model gpu qwen3_5 differential
  ARGS ${Q35} backend)

qvac_grid_ctest(qvac_grid_deepseek_non_expert_weights_smoke LABELS cpu deepseek)
qvac_grid_ctest(qvac_grid_deepseek_weights_cpu_replay
  NAME qvac_grid_deepseek_weights_cpu_differential LABELS cpu deepseek reference slow TIMEOUT 1800
  EXE "${QVAC_GRID_TEST_PYTHON}" REQUIRES QVAC_GRID_TEST_WEIGHT_BASELINE
  ARGS ${CMAKE_CURRENT_SOURCE_DIR}/layers/deepseek_weights_cpu_differential.py
    @DS_MODEL@ $<TARGET_FILE:qvac_grid_deepseek_weights_cpu_replay>
    ${CMAKE_CURRENT_BINARY_DIR}/deepseek-weights-cpu-reference)
qvac_grid_ctest(qvac_grid_deepseek_non_expert_weights_smoke
  NAME qvac_grid_deepseek_weight_mapping_differential LABELS cpu deepseek upstream
  EXE "${QVAC_GRID_TEST_PYTHON}" REQUIRES QVAC_GRID_TEST_UPSTREAM_SOURCE
  ARGS ${CMAKE_CURRENT_SOURCE_DIR}/layers/deepseek_weight_mapping_differential.py
    $<TARGET_FILE:qvac_grid_deepseek_non_expert_weights_smoke>)

qvac_grid_ctest(qvac_grid_qwen4_exp_weights_cpu_replay LABELS cpu qwen reference TIMEOUT 900 ARGS @QWEN_MODEL@)
qvac_grid_ctest(qvac_grid_qwen4_exp_weights_cpu_replay
  NAME qvac_grid_qwen4_exp_weight_mapping_differential LABELS cpu qwen upstream
  EXE "${QVAC_GRID_TEST_PYTHON}" REQUIRES QVAC_GRID_TEST_UPSTREAM_SOURCE
  ARGS ${CMAKE_CURRENT_SOURCE_DIR}/layers/qwen4_exp_weight_mapping_differential.py
    $<TARGET_FILE:qvac_grid_qwen4_exp_weights_cpu_replay>)

qvac_grid_ctest(qvac_grid_deepseek_weights_cpu_replay
  NAME qvac_grid_deepseek_weights_device_differential GPUS 1 LABELS gpu deepseek reference slow TIMEOUT 1800
  EXE "${QVAC_GRID_TEST_PYTHON}" REQUIRES QVAC_GRID_TEST_WEIGHT_BASELINE
  ARGS ${CMAKE_CURRENT_SOURCE_DIR}/layers/deepseek_weights_cpu_differential.py
    @DS_MODEL@ $<TARGET_FILE:qvac_grid_deepseek_weights_cpu_replay>
    ${CMAKE_CURRENT_BINARY_DIR}/deepseek-weights-device-reference cuda:0)

qvac_grid_ctest(qvac_grid_expert_weight_loader_smoke LABELS cpu moe)

qvac_grid_ctest(qvac_grid_kv_indices_smoke GPUS 1
  LABELS gpu runtime attention cuda_graph ARGS @QWEN3_5_PKG@/manifest.json)
qvac_grid_ctest(qvac_grid_kv_indices_capacity LABELS cpu runtime attention cuda_graph)

qvac_grid_ctest(qvac_grid_qsa_sequence_capacity_smoke LABELS cpu qwen reference)
if(TARGET qvac_grid_cuda_graph_instantiate_failure)
  qvac_grid_ctest(qvac_grid_cuda_graph_instantiate_failure GPUS 1 LABELS gpu cuda_graph)
endif()
qvac_grid_ctest(qvac_grid_glm5_next_config_probe
  NAME qvac_grid_glm5_next_config_differential LABELS cpu glm5_next reference
  EXE "${QVAC_GRID_TEST_PYTHON}"
  REQUIRES QVAC_GRID_TEST_UPSTREAM_SOURCE
  ARGS "${CMAKE_CURRENT_SOURCE_DIR}/glm5_next/config_differential.py" $<TARGET_FILE:qvac_grid_glm5_next_config_probe>)

qvac_grid_ctest(qvac_grid_glm5_next_weights_replay LABELS cpu glm5_next)
qvac_grid_ctest(qvac_grid_deepseek_v41_processor_replay LABELS cpu deepseek_v41 multimodal reference
  REQUIRES QVAC_GRID_TEST_DEEPSEEK_V41_MODEL QVAC_GRID_TEST_DEEPSEEK_V41_VISION_FIXTURE
    QVAC_GRID_TEST_DEEPSEEK_V41_IMAGE_CORPUS)
qvac_grid_ctest(qvac_grid_deepseek_v41_image_chat_probe
  NAME qvac_grid_deepseek_v41_image_chat_differential LABELS cpu deepseek_v41 multimodal reference http
  EXE "${QVAC_GRID_TEST_PYTHON}"
  REQUIRES QVAC_GRID_TEST_DEEPSEEK_V41_MODEL QVAC_GRID_TEST_UPSTREAM_SOURCE
    QVAC_GRID_TEST_DEEPSEEK_V41_IMAGE_CORPUS
  ARGS "${CMAKE_CURRENT_SOURCE_DIR}/deepseek/deepseek_v41_image_chat_differential.py"
    $<TARGET_FILE:qvac_grid_deepseek_v41_image_chat_probe>
    $<TARGET_FILE:qvac_grid_deepseek_v41_processor_replay>)
qvac_grid_ctest(qvac_grid_deepseek_v41_vision_replay
  NAME qvac_grid_deepseek_v41_vision_residency LABELS cpu deepseek_v41 multimodal weights
  REQUIRES QVAC_GRID_TEST_DEEPSEEK_V41_MODEL ARGS --cpu)
qvac_grid_ctest(qvac_grid_deepseek_v41_vision_replay
  NAME qvac_grid_deepseek_v41_vision_differential LABELS gpu deepseek_v41 multimodal reference
  GPUS 1 REQUIRES QVAC_GRID_TEST_DEEPSEEK_V41_MODEL
    QVAC_GRID_TEST_DEEPSEEK_V41_VISION_FIXTURE QVAC_GRID_TEST_DEEPSEEK_V41_VISION_MANIFEST)
qvac_grid_ctest(qvac_grid_glm5_next_serving_config_smoke LABELS cpu glm5_next runtime)
qvac_grid_ctest(qvac_grid_glm5_next_chat_probe NAME qvac_grid_glm5_next_chat_differential
  LABELS cpu glm5_next reference http TIMEOUT 1200
  EXE "${QVAC_GRID_TEST_PYTHON}"
  REQUIRES QVAC_GRID_TEST_UPSTREAM_SOURCE QVAC_GRID_TEST_GLM5_NEXT_MODEL
  ARGS "${CMAKE_CURRENT_SOURCE_DIR}/glm5_next/chat_differential.py" $<TARGET_FILE:qvac_grid_glm5_next_chat_probe>)
qvac_grid_ctest(qvac_grid_glm5_next_chat_probe NAME qvac_grid_glm5_next_image_chat_differential
  LABELS cpu glm5_next multimodal reference http
  EXE "${QVAC_GRID_TEST_PYTHON}"
  REQUIRES QVAC_GRID_TEST_GLM5_NEXT_MODEL QVAC_GRID_TEST_UPSTREAM_SOURCE
  ARGS "${CMAKE_CURRENT_SOURCE_DIR}/glm5_next/image_chat_differential.py" $<TARGET_FILE:qvac_grid_glm5_next_chat_probe>)
qvac_grid_ctest(qvac_grid_glm5_next_forward_metadata_smoke LABELS cpu glm5_next runtime memory)
qvac_grid_ctest(qvac_grid_glm5_next_target_verify_tp LABELS multi_gpu glm5_next attention speculative cuda_graph memory
  GPUS 4 TIMEOUT 3600 EXE "${QVAC_GRID_TEST_PYTHON}"
  REQUIRES QVAC_GRID_TEST_MARLIN_MANIFEST QVAC_GRID_TEST_GLM5_NEXT_MODEL
  ARGS "${CMAKE_CURRENT_SOURCE_DIR}/glm5_next/model_load_tp.py" $<TARGET_FILE:qvac_grid_glm5_next_target_verify_tp>)
qvac_grid_ctest(qvac_grid_glm5_next_nextn_tp LABELS multi_gpu glm5_next attention speculative cuda_graph memory
  GPUS 4 TIMEOUT 3600 EXE "${QVAC_GRID_TEST_PYTHON}"
  REQUIRES QVAC_GRID_TEST_MARLIN_MANIFEST QVAC_GRID_TEST_GLM5_NEXT_MODEL
  ARGS "${CMAKE_CURRENT_SOURCE_DIR}/glm5_next/model_load_tp.py" $<TARGET_FILE:qvac_grid_glm5_next_nextn_tp>)
qvac_grid_ctest(qvac_grid_glm5_next_eagle_worker_tp LABELS multi_gpu glm5_next attention speculative cuda_graph memory
  GPUS 4 TIMEOUT 3600 EXE "${QVAC_GRID_TEST_PYTHON}"
  REQUIRES QVAC_GRID_TEST_MARLIN_MANIFEST QVAC_GRID_TEST_GLM5_NEXT_MODEL
  ARGS "${CMAKE_CURRENT_SOURCE_DIR}/glm5_next/model_load_tp.py" $<TARGET_FILE:qvac_grid_glm5_next_eagle_worker_tp>)
qvac_grid_ctest(qvac_grid_glm5_next_eagle_worker_tp NAME qvac_grid_glm5_next_eagle_worker_eager_tp
  LABELS multi_gpu glm5_next attention speculative memory
  GPUS 4 TIMEOUT 3600 EXE "${QVAC_GRID_TEST_PYTHON}"
  REQUIRES QVAC_GRID_TEST_MARLIN_MANIFEST QVAC_GRID_TEST_GLM5_NEXT_MODEL
  ARGS "${CMAKE_CURRENT_SOURCE_DIR}/glm5_next/model_load_tp.py" $<TARGET_FILE:qvac_grid_glm5_next_eagle_worker_tp> --eager)
qvac_grid_ctest(qvac_grid_glm5_next_kda_verify_layer_replay LABELS gpu glm5_next attention speculative reference cuda_graph GPUS 1 TIMEOUT 1800
  REQUIRES QVAC_GRID_TEST_DSA_MANIFEST QVAC_GRID_TEST_KDA_VERIFY_LAYER_FIXTURE)
qvac_grid_ctest(qvac_grid_kda_prefill_graph_replay LABELS gpu attention reference cuda_graph GPUS 1 TIMEOUT 1800
  REQUIRES QVAC_GRID_TEST_MARLIN_MANIFEST QVAC_GRID_TEST_KDA_PREFILL_GRAPH_FIXTURE)
qvac_grid_ctest(qvac_grid_kda_prefill_graph_replay
  NAME qvac_grid_flashinfer_kda_graph_replay LABELS gpu attention upstream differential cuda_graph GPUS 1 TIMEOUT 1800
  REQUIRES QVAC_GRID_TEST_NVFP4_MANIFEST QVAC_GRID_TEST_FLASHINFER_KDA_GRAPH_FIXTURE
  ARGS @NVFP4_MANIFEST@ @DEVICE@ @FLASHINFER_KDA_GRAPH_FIXTURE@)
qvac_grid_ctest(qvac_grid_glm5_next_model_load_smoke NAME qvac_grid_glm5_next_model_load_tp4
  LABELS multi_gpu glm5_next weights runtime GPUS 4 TIMEOUT 3600
  EXE "${QVAC_GRID_TEST_PYTHON}"
  REQUIRES QVAC_GRID_TEST_MARLIN_MANIFEST QVAC_GRID_TEST_GLM5_NEXT_MODEL
  ARGS "${CMAKE_CURRENT_SOURCE_DIR}/glm5_next/model_load_tp.py"
    $<TARGET_FILE:qvac_grid_glm5_next_model_load_smoke>)
qvac_grid_ctest(qvac_grid_glm5_next_model_load_smoke NAME qvac_grid_glm5_next_model_forward_tp4
  LABELS multi_gpu glm5_next runtime attention GPUS 4 TIMEOUT 3600
  EXE "${QVAC_GRID_TEST_PYTHON}"
  REQUIRES QVAC_GRID_TEST_MARLIN_MANIFEST QVAC_GRID_TEST_GLM5_NEXT_MODEL
  ARGS "${CMAKE_CURRENT_SOURCE_DIR}/glm5_next/model_load_tp.py"
    $<TARGET_FILE:qvac_grid_glm5_next_model_load_smoke> --forward)
foreach(dp_head IN ITEMS tp attn_tp)
  set(dp_head_args --dp-load 2)
  if(dp_head STREQUAL "attn_tp")
    list(APPEND dp_head_args --dp-lm-head)
  endif()
  qvac_grid_ctest(qvac_grid_glm5_next_model_load_smoke NAME qvac_grid_glm5_next_model_load_tp4_dp2_${dp_head}
    LABELS multi_gpu glm5_next weights runtime dp_attention GPUS 4 TIMEOUT 3600
    EXE "${QVAC_GRID_TEST_PYTHON}"
    REQUIRES QVAC_GRID_TEST_MARLIN_MANIFEST QVAC_GRID_TEST_GLM5_NEXT_MODEL
    ARGS "${CMAKE_CURRENT_SOURCE_DIR}/glm5_next/model_load_tp.py"
      $<TARGET_FILE:qvac_grid_glm5_next_model_load_smoke> ${dp_head_args})
endforeach()
qvac_grid_ctest(qvac_grid_glm5_next_model_load_smoke NAME qvac_grid_glm5_next_model_forward_tp4_dp2
  LABELS multi_gpu glm5_next runtime attention dp_attention GPUS 4 TIMEOUT 3600
  EXE "${QVAC_GRID_TEST_PYTHON}"
  REQUIRES QVAC_GRID_TEST_MARLIN_MANIFEST QVAC_GRID_TEST_GLM5_NEXT_MODEL
  ARGS "${CMAKE_CURRENT_SOURCE_DIR}/glm5_next/model_load_tp.py"
    $<TARGET_FILE:qvac_grid_glm5_next_model_load_smoke> --dp-forward 2)
foreach(dp_width IN ITEMS 2 4)
  qvac_grid_ctest(qvac_grid_glm5_next_model_load_smoke NAME qvac_grid_glm5_next_model_graph_tp4_dp${dp_width}
    LABELS multi_gpu glm5_next runtime attention dp_attention cuda_graph GPUS 4 TIMEOUT 3600
    EXE "${QVAC_GRID_TEST_PYTHON}"
    REQUIRES QVAC_GRID_TEST_MARLIN_MANIFEST QVAC_GRID_TEST_GLM5_NEXT_MODEL
    ARGS "${CMAKE_CURRENT_SOURCE_DIR}/glm5_next/model_load_tp.py"
      $<TARGET_FILE:qvac_grid_glm5_next_model_load_smoke> --dp-graphs ${dp_width})
  qvac_grid_ctest(qvac_grid_glm5_next_model_load_smoke NAME qvac_grid_glm5_next_model_prefill_graph_tp4_dp${dp_width}
    LABELS multi_gpu glm5_next runtime attention dp_attention cuda_graph GPUS 4 TIMEOUT 3600
    EXE "${QVAC_GRID_TEST_PYTHON}"
    REQUIRES QVAC_GRID_TEST_MARLIN_MANIFEST QVAC_GRID_TEST_GLM5_NEXT_MODEL
    ARGS "${CMAKE_CURRENT_SOURCE_DIR}/glm5_next/model_load_tp.py"
      $<TARGET_FILE:qvac_grid_glm5_next_model_load_smoke> --dp-prefill-graphs ${dp_width})
endforeach()
foreach(dp_width IN ITEMS 2 4)
  qvac_grid_ctest(qvac_grid_glm5_next_model_load_smoke NAME qvac_grid_glm5_next_scheduler_tp4_dp${dp_width}
    LABELS multi_gpu glm5_next runtime scheduler sampling dp_attention GPUS 4 TIMEOUT 3600
    EXE "${QVAC_GRID_TEST_PYTHON}"
    REQUIRES QVAC_GRID_TEST_MARLIN_MANIFEST QVAC_GRID_TEST_GLM5_NEXT_MODEL
    ARGS "${CMAKE_CURRENT_SOURCE_DIR}/glm5_next/model_load_tp.py"
      $<TARGET_FILE:qvac_grid_glm5_next_model_load_smoke> --dp-scheduler ${dp_width})
  qvac_grid_ctest(qvac_grid_glm5_next_model_load_smoke NAME qvac_grid_glm5_next_scheduler_graph_tp4_dp${dp_width}
    LABELS multi_gpu glm5_next runtime scheduler sampling dp_attention cuda_graph GPUS 4 TIMEOUT 3600
    EXE "${QVAC_GRID_TEST_PYTHON}"
    REQUIRES QVAC_GRID_TEST_MARLIN_MANIFEST QVAC_GRID_TEST_GLM5_NEXT_MODEL
    ARGS "${CMAKE_CURRENT_SOURCE_DIR}/glm5_next/model_load_tp.py"
      $<TARGET_FILE:qvac_grid_glm5_next_model_load_smoke> --dp-scheduler-graphs ${dp_width})
  qvac_grid_ctest(qvac_grid_glm5_next_model_load_smoke NAME qvac_grid_glm5_next_scheduler_prefill_graph_tp4_dp${dp_width}
    LABELS multi_gpu glm5_next runtime scheduler sampling dp_attention cuda_graph GPUS 4 TIMEOUT 3600
    EXE "${QVAC_GRID_TEST_PYTHON}"
    REQUIRES QVAC_GRID_TEST_MARLIN_MANIFEST QVAC_GRID_TEST_GLM5_NEXT_MODEL
    ARGS "${CMAKE_CURRENT_SOURCE_DIR}/glm5_next/model_load_tp.py"
      $<TARGET_FILE:qvac_grid_glm5_next_model_load_smoke> --dp-scheduler-prefill-graphs ${dp_width})
endforeach()
# Public flags through the server, controller and rank processes; DP4 uses the
# deprecated --dp-size N --enable-dp-attention spelling. The _overlap cells keep
# the default overlap schedule (event_loop_overlap under DP).
foreach(dp_layout IN ITEMS "2;;--disable-overlap-schedule;" "4;--deprecated;--disable-overlap-schedule;"
                           "2;;;_overlap" "4;;;_overlap")
  list(GET dp_layout 0 dp_width)
  list(GET dp_layout 1 dp_spelling)
  list(GET dp_layout 2 dp_schedule)
  list(GET dp_layout 3 dp_suffix)
  qvac_grid_ctest(qvac_grid_server NAME qvac_grid_glm5_next_dp_serving_tp4_dp${dp_width}${dp_suffix}
    LABELS model multi_gpu glm5_next serving dp_attention cuda_graph slow GPUS 4 TIMEOUT 3600
    EXE "${QVAC_GRID_TEST_PYTHON}" REQUIRES QVAC_GRID_TEST_GLM5_NEXT_MODEL
    ARGS ${CMAKE_CURRENT_SOURCE_DIR}/runtime/dp_attention_serving_smoke.py
      $<TARGET_FILE:qvac_grid_server> $<TARGET_FILE:qvac_grid_rank_worker>
      ${PROJECT_BINARY_DIR}/artifacts @GLM5_NEXT_MODEL@ --tp 4 --attn-dp-size ${dp_width}
      ${dp_spelling} -- --kv-cache-dtype bfloat16 --context-length 8192 --max-total-tokens 16384
      --max-running-requests 8 --max-mamba-cache-size 48 --chunked-prefill-size 2048
      --mem-fraction-static 0.80 --mamba-radix-cache-strategy extra_buffer
      ${dp_schedule} --cuda-graph-bs-decode 1 2 4 8 --cuda-graph-max-bs-decode 8
      --disable-model-defaults --trust-remote-code)
endforeach()
foreach(degree IN ITEMS 4 8)
  math(EXPR requests "2 * ${degree}")
  math(EXPR state_slots "8 * ${degree}")
  qvac_grid_ctest(qvac_grid_server NAME qvac_grid_glm5_next_dp${degree}_ep${degree}_nextn
    LABELS model multi_gpu glm5_next serving dp_attention speculative cuda_graph slow GPUS ${degree} TIMEOUT 600
    EXE "${QVAC_GRID_TEST_PYTHON}" REQUIRES QVAC_GRID_TEST_GLM5_NEXT_MODEL
    ARGS ${CMAKE_CURRENT_SOURCE_DIR}/runtime/dp_attention_serving_smoke.py
      $<TARGET_FILE:qvac_grid_server> $<TARGET_FILE:qvac_grid_rank_worker>
      ${PROJECT_BINARY_DIR}/artifacts @GLM5_NEXT_MODEL@ --tp ${degree} --attn-dp-size ${degree} --server-timeout 540
      -- --ep-size ${degree} --kv-cache-dtype fp8_e4m3 --context-length 8192 --max-total-tokens 16384
      --max-running-requests ${requests} --max-mamba-cache-size ${state_slots} --chunked-prefill-size 2048
      --disable-radix-cache --cuda-graph-bs-decode 1 2 --cuda-graph-max-bs-decode 2
      --speculative-algorithm NEXTN --speculative-num-steps 3 --speculative-eagle-topk 1
      --speculative-num-draft-tokens 4 --trust-remote-code)
  foreach(ep IN ITEMS 1 ${degree})
    qvac_grid_ctest(qvac_grid_server NAME qvac_grid_glm5_next_dp${degree}_ep${ep}_dflash2
      LABELS model multi_gpu glm5_next serving dp_attention speculative dflash cuda_graph slow GPUS ${degree} TIMEOUT 600
      EXE "${QVAC_GRID_TEST_PYTHON}" REQUIRES QVAC_GRID_TEST_GLM5_NEXT_MODEL QVAC_GRID_TEST_DFLASH_MODEL
      ARGS ${CMAKE_CURRENT_SOURCE_DIR}/runtime/dp_attention_serving_smoke.py
        $<TARGET_FILE:qvac_grid_server> $<TARGET_FILE:qvac_grid_rank_worker>
        ${PROJECT_BINARY_DIR}/artifacts @GLM5_NEXT_MODEL@ --tp ${degree} --attn-dp-size ${degree} --server-timeout 540
        -- --ep-size ${ep} --enable-dp-lm-head --kv-cache-dtype fp8_e4m3
        --context-length 8192 --max-total-tokens 16384 --max-running-requests ${requests}
        --max-mamba-cache-size ${state_slots} --chunked-prefill-size 2048 --disable-radix-cache
        --cuda-graph-bs-decode 1 2 --cuda-graph-max-bs-decode 2 --speculative-algorithm DFLASH
        --speculative-draft-model-path @DFLASH_MODEL@ --speculative-draft-attention-backend fa3
        --speculative-draft-kv-cache-dtype fp8_e4m3 --speculative-num-draft-tokens 8 --trust-remote-code)
  endforeach()
endforeach()
# Two requests per shard align to four attention-TP ranks. The target's
# three scratch rows cover both live requests and the shared discard row.
qvac_grid_ctest(qvac_grid_server NAME qvac_grid_glm5_next_tp4_dp2_dflash2_padding
  LABELS model multi_gpu glm5_next serving dp_attention speculative dflash cuda_graph slow GPUS 8 TIMEOUT 3600
  EXE "${QVAC_GRID_TEST_PYTHON}" REQUIRES QVAC_GRID_TEST_GLM5_NEXT_MODEL QVAC_GRID_TEST_DFLASH_MODEL
  ARGS ${CMAKE_CURRENT_SOURCE_DIR}/runtime/dp_attention_serving_smoke.py
    $<TARGET_FILE:qvac_grid_server> $<TARGET_FILE:qvac_grid_rank_worker>
    ${PROJECT_BINARY_DIR}/artifacts @GLM5_NEXT_MODEL@ --tp 8 --attn-dp-size 2
    -- --enable-dp-lm-head --kv-cache-dtype fp8_e4m3 --context-length 8192 --max-total-tokens 16384
    --max-running-requests 4 --max-mamba-cache-size 32 --chunked-prefill-size 2048 --disable-radix-cache
    --cuda-graph-bs-decode 1 2 4 --cuda-graph-max-bs-decode 4 --speculative-algorithm DFLASH
    --speculative-draft-model-path @DFLASH_MODEL@ --speculative-draft-attention-backend fa3
    --speculative-draft-kv-cache-dtype fp8_e4m3 --speculative-num-draft-tokens 8 --trust-remote-code)
# At three requests per shard, exercise a padded four-row capture and eager
# verification above a user-specified two-row capture limit.
foreach(case IN ITEMS odd_capacity above_capture)
  if(case STREQUAL "odd_capacity")
    set(buckets 1 2 4 8)
  else()
    set(buckets 1 2)
  endif()
  list(GET buckets -1 max_bucket)
  qvac_grid_ctest(qvac_grid_server NAME qvac_grid_glm5_next_dp2_nextn_${case}
    LABELS model multi_gpu glm5_next serving dp_attention speculative cuda_graph slow GPUS 4 TIMEOUT 3600
    EXE "${QVAC_GRID_TEST_PYTHON}" REQUIRES QVAC_GRID_TEST_GLM5_NEXT_MODEL
    ARGS ${CMAKE_CURRENT_SOURCE_DIR}/runtime/dp_attention_serving_smoke.py
      $<TARGET_FILE:qvac_grid_server> $<TARGET_FILE:qvac_grid_rank_worker>
      ${PROJECT_BINARY_DIR}/artifacts @GLM5_NEXT_MODEL@ --tp 4 --attn-dp-size 2
      -- --kv-cache-dtype bfloat16 --context-length 8192 --max-total-tokens 16384
      --max-running-requests 6 --max-mamba-cache-size 48 --chunked-prefill-size 2048
      --mem-fraction-static 0.80 --mamba-radix-cache-strategy extra_buffer
      --cuda-graph-bs-decode ${buckets} --cuda-graph-max-bs-decode ${max_bucket}
      --speculative-algorithm NEXTN --speculative-num-steps 3 --speculative-eagle-topk 1
      --speculative-num-draft-tokens 4 --disable-model-defaults --trust-remote-code)
endforeach()
# DeepSeek V4 attention DP with DP decode CUDA graphs and the attention-TP
# custom all-reduce; the eager DP2 cell below covers the path without graphs.
foreach(dp_layout IN ITEMS "2;--disable-overlap-schedule;" "4;--disable-overlap-schedule;"
                           "2;;_overlap" "4;;_overlap")
  list(GET dp_layout 0 dp_width)
  list(GET dp_layout 1 dp_schedule)
  list(GET dp_layout 2 dp_suffix)
  qvac_grid_ctest(qvac_grid_server NAME qvac_grid_deepseek_v4_dp_serving_tp4_dp${dp_width}${dp_suffix}
    LABELS model multi_gpu deepseek serving dp_attention cuda_graph slow GPUS 4 TIMEOUT 3600
    EXE "${QVAC_GRID_TEST_PYTHON}" REQUIRES QVAC_GRID_TEST_DEEPSEEK_MODEL
    ARGS ${CMAKE_CURRENT_SOURCE_DIR}/runtime/dp_attention_serving_smoke.py
      $<TARGET_FILE:qvac_grid_server> $<TARGET_FILE:qvac_grid_rank_worker>
      ${PROJECT_BINARY_DIR}/artifacts @DS_MODEL@ --tp 4 --attn-dp-size ${dp_width}
      -- --context-length 8192 --max-running-requests 8 --chunked-prefill-size 2048
      --mem-fraction-static 0.80 ${dp_schedule}
      --cuda-graph-bs-decode 1 2 4 8 --cuda-graph-max-bs-decode 8 --disable-model-defaults)
endforeach()
# DeepSeek V4.1 attention DP on TP8: bounded replay resolves off (attention
# TP > 1), CPU Engram placement takes the DP all_reduce lookup. Marlin MoE is
# the SM90 model default (FlashInfer's MXFP4 MoE rejects TP8 shards).
foreach(dp_layout IN ITEMS "2;--disable-overlap-schedule;" "4;;_overlap" "2;;_overlap")
  list(GET dp_layout 0 dp_width)
  list(GET dp_layout 1 dp_schedule)
  list(GET dp_layout 2 dp_suffix)
  qvac_grid_ctest(qvac_grid_server NAME qvac_grid_deepseek_v41_dp_serving_tp8_dp${dp_width}${dp_suffix}
    LABELS model multi_gpu deepseek_v41 serving dp_attention cuda_graph slow GPUS 8 TIMEOUT 3600
    EXE "${QVAC_GRID_TEST_PYTHON}" REQUIRES QVAC_GRID_TEST_DEEPSEEK_V41_MODEL
    ARGS ${CMAKE_CURRENT_SOURCE_DIR}/runtime/dp_attention_serving_smoke.py
      $<TARGET_FILE:qvac_grid_server> $<TARGET_FILE:qvac_grid_rank_worker>
      ${PROJECT_BINARY_DIR}/artifacts @DS41_MODEL@ --tp 8 --attn-dp-size ${dp_width}
      -- --context-length 16384 --max-running-requests 16 --chunked-prefill-size 2048
      --mem-fraction-static 0.874 ${dp_schedule} --engram-config [=[{"placement":"cpu"}]=]
      --moe-runner-backend marlin
      --cuda-graph-bs-decode 1 2 4 8 --cuda-graph-max-bs-decode 8 --disable-model-defaults)
endforeach()
# DP8 (attention TP 1): bounded replay stays on (late-layer DP row counts);
# CPU Engram placement resolves auto to all_to_all; the eager cell takes the
# reduce_scatter exchange. Chunk 2048 keeps 256-row chunks per DP rank.
foreach(dp8_cell IN ITEMS "auto;;_overlap" "reduce_scatter;--disable-overlap-schedule;_reduce_scatter")
  list(GET dp8_cell 0 engram_lookup)
  list(GET dp8_cell 1 dp_schedule)
  list(GET dp8_cell 2 dp_suffix)
  set(engram_json "{\"placement\":\"cpu\",\"lookup\":\"${engram_lookup}\"}")
  qvac_grid_ctest(qvac_grid_server NAME qvac_grid_deepseek_v41_dp_serving_tp8_dp8${dp_suffix}
    LABELS model multi_gpu deepseek_v41 serving dp_attention cuda_graph slow GPUS 8 TIMEOUT 3600
    EXE "${QVAC_GRID_TEST_PYTHON}" REQUIRES QVAC_GRID_TEST_DEEPSEEK_V41_MODEL
    ARGS ${CMAKE_CURRENT_SOURCE_DIR}/runtime/dp_attention_serving_smoke.py
      $<TARGET_FILE:qvac_grid_server> $<TARGET_FILE:qvac_grid_rank_worker>
      ${PROJECT_BINARY_DIR}/artifacts @DS41_MODEL@ --tp 8 --attn-dp-size 8
      -- --context-length 16384 --max-running-requests 16 --chunked-prefill-size 2048
      --mem-fraction-static 0.874 ${dp_schedule} --engram-config ${engram_json}
      --moe-runner-backend marlin
      --cuda-graph-bs-decode 1 2 4 8 --cuda-graph-max-bs-decode 8 --disable-model-defaults)
endforeach()
qvac_grid_ctest(qvac_grid_server NAME qvac_grid_deepseek_v4_dp_serving_tp4_dp2_eager
  LABELS model multi_gpu deepseek serving dp_attention slow GPUS 4 TIMEOUT 3600
  EXE "${QVAC_GRID_TEST_PYTHON}" REQUIRES QVAC_GRID_TEST_DEEPSEEK_MODEL
  ARGS ${CMAKE_CURRENT_SOURCE_DIR}/runtime/dp_attention_serving_smoke.py
    $<TARGET_FILE:qvac_grid_server> $<TARGET_FILE:qvac_grid_rank_worker>
    ${PROJECT_BINARY_DIR}/artifacts @DS_MODEL@ --tp 4 --attn-dp-size 2
    -- --context-length 8192 --max-running-requests 8 --chunked-prefill-size 2048
    --mem-fraction-static 0.80 --disable-overlap-schedule --disable-cuda-graph
    --disable-model-defaults)
qvac_grid_ctest(qvac_grid_glm5_next_model_load_smoke NAME qvac_grid_glm5_next_model_graph_tp4
  LABELS multi_gpu glm5_next runtime attention cuda_graph GPUS 4 TIMEOUT 3600
  EXE "${QVAC_GRID_TEST_PYTHON}"
  REQUIRES QVAC_GRID_TEST_MARLIN_MANIFEST QVAC_GRID_TEST_GLM5_NEXT_MODEL
  ARGS "${CMAKE_CURRENT_SOURCE_DIR}/glm5_next/model_load_tp.py"
    $<TARGET_FILE:qvac_grid_glm5_next_model_load_smoke> --graphs)
qvac_grid_ctest(qvac_grid_glm5_next_model_load_smoke NAME qvac_grid_glm5_next_model_overlap_tp4
  LABELS multi_gpu glm5_next runtime attention sampling cuda_graph GPUS 4 TIMEOUT 3600
  EXE "${QVAC_GRID_TEST_PYTHON}"
  REQUIRES QVAC_GRID_TEST_MARLIN_MANIFEST QVAC_GRID_TEST_GLM5_NEXT_MODEL
  ARGS "${CMAKE_CURRENT_SOURCE_DIR}/glm5_next/model_load_tp.py"
    $<TARGET_FILE:qvac_grid_glm5_next_model_load_smoke> --overlap)
qvac_grid_ctest(qvac_grid_glm5_next_model_load_smoke NAME qvac_grid_glm5_next_model_prefill_graph_tp4
  LABELS multi_gpu glm5_next runtime attention cuda_graph GPUS 4 TIMEOUT 3600
  EXE "${QVAC_GRID_TEST_PYTHON}"
  REQUIRES QVAC_GRID_TEST_MARLIN_MANIFEST QVAC_GRID_TEST_GLM5_NEXT_MODEL
  ARGS "${CMAKE_CURRENT_SOURCE_DIR}/glm5_next/model_load_tp.py"
    $<TARGET_FILE:qvac_grid_glm5_next_model_load_smoke> --prefill-graphs)
qvac_grid_ctest(qvac_grid_glm5_next_model_load_smoke NAME qvac_grid_glm5_next_hicache_graph_tp4
  LABELS multi_gpu glm5_next runtime attention cuda_graph hicache GPUS 4 TIMEOUT 3600
  EXE "${QVAC_GRID_TEST_PYTHON}"
  REQUIRES QVAC_GRID_TEST_MARLIN_MANIFEST QVAC_GRID_TEST_GLM5_NEXT_MODEL
  ARGS "${CMAKE_CURRENT_SOURCE_DIR}/glm5_next/model_load_tp.py"
    $<TARGET_FILE:qvac_grid_glm5_next_model_load_smoke> --hicache-graphs)
add_test(NAME qvac_grid_glm5_next_nextn_http_smoke
  COMMAND "${QVAC_GRID_TEST_PYTHON}" "${CMAKE_CURRENT_SOURCE_DIR}/glm5_next/nextn_http_smoke.py")
set_tests_properties(qvac_grid_glm5_next_nextn_http_smoke PROPERTIES
  LABELS "integration;glm5_next;runtime;http;speculative" SKIP_RETURN_CODE 77 TIMEOUT 1200)
add_test(NAME qvac_grid_glm5_next_plain_http_smoke
  COMMAND "${QVAC_GRID_TEST_PYTHON}" "${CMAKE_CURRENT_SOURCE_DIR}/glm5_next/plain_http_smoke.py")
set_tests_properties(qvac_grid_glm5_next_plain_http_smoke PROPERTIES
  LABELS "integration;glm5_next;runtime;http" SKIP_RETURN_CODE 77 TIMEOUT 1200)
add_test(NAME qvac_grid_glm5_next_image_http_smoke
  COMMAND "${QVAC_GRID_TEST_PYTHON}" "${CMAKE_CURRENT_SOURCE_DIR}/glm5_next/image_http_smoke.py")
set_tests_properties(qvac_grid_glm5_next_image_http_smoke PROPERTIES
  LABELS "integration;glm5_next;multimodal;runtime;http" SKIP_RETURN_CODE 77 TIMEOUT 1800)
qvac_grid_ctest(qvac_grid_glm5_next_processor_probe NAME qvac_grid_glm5_next_processor_differential
  LABELS cpu multimodal glm5_next reference TIMEOUT 1200
  EXE "${QVAC_GRID_TEST_PYTHON}"
  REQUIRES QVAC_GRID_TEST_UPSTREAM_SOURCE QVAC_GRID_TEST_GLM5_NEXT_MODEL
  ARGS "${CMAKE_CURRENT_SOURCE_DIR}/glm5_next/processor_differential.py"
    $<TARGET_FILE:qvac_grid_glm5_next_processor_probe>)
qvac_grid_ctest(qvac_grid_glm5_next_processor_probe NAME qvac_grid_glm5_next_processor_cuda_differential
  LABELS gpu multimodal glm5_next reference GPUS 1 TIMEOUT 1200
  EXE "${QVAC_GRID_TEST_PYTHON}"
  REQUIRES QVAC_GRID_TEST_UPSTREAM_SOURCE QVAC_GRID_TEST_GLM5_NEXT_MODEL
  ARGS "${CMAKE_CURRENT_SOURCE_DIR}/glm5_next/processor_differential.py"
    $<TARGET_FILE:qvac_grid_glm5_next_processor_probe> --device cuda:0)
qvac_grid_ctest(qvac_grid_glm5_next_vision_weights_probe NAME qvac_grid_glm5_next_vision_weights_differential
  LABELS cpu glm5_next weights reference TIMEOUT 1800
  EXE "${QVAC_GRID_TEST_PYTHON}"
  REQUIRES QVAC_GRID_TEST_UPSTREAM_SOURCE QVAC_GRID_TEST_GLM5_NEXT_MODEL
  ARGS "${CMAKE_CURRENT_SOURCE_DIR}/glm5_next/vision_weights_differential.py"
    $<TARGET_FILE:qvac_grid_glm5_next_vision_weights_probe> @GLM5_NEXT_MODEL@)
qvac_grid_ctest(qvac_grid_glm5_next_vision_replay LABELS multi_gpu multimodal glm5_next reference
  GPUS 4 TIMEOUT 3600 EXE "${QVAC_GRID_TEST_PYTHON}"
  REQUIRES QVAC_GRID_TEST_MARLIN_MANIFEST QVAC_GRID_TEST_GLM5_NEXT_MODEL QVAC_GRID_TEST_GLM5_NEXT_VISION_FIXTURE
  ARGS "${CMAKE_CURRENT_SOURCE_DIR}/glm5_next/model_load_tp.py" $<TARGET_FILE:qvac_grid_glm5_next_vision_replay>)
qvac_grid_ctest(qvac_grid_glm5_next_mla_replay LABELS gpu glm5_next attention reference GPUS 1 TIMEOUT 1800
  REQUIRES QVAC_GRID_TEST_DSA_MANIFEST QVAC_GRID_TEST_GLM5_NEXT_MLA_FIXTURE)
qvac_grid_ctest(qvac_grid_glm5_next_mla_replay NAME qvac_grid_glm5_next_nextn_mla_replay
  LABELS gpu glm5_next attention speculative reference cuda_graph GPUS 1 TIMEOUT 1800 ARGS --nextn
  REQUIRES QVAC_GRID_TEST_DSA_MANIFEST QVAC_GRID_TEST_GLM5_NEXT_NEXTN_MLA_FIXTURE)
add_test(NAME qvac_grid_glm5_next_component_interfaces
  COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/glm5_next/component_interfaces.py" "${PROJECT_BINARY_DIR}")
set_tests_properties(qvac_grid_glm5_next_component_interfaces PROPERTIES
  LABELS "cpu;glm5_next;model" SKIP_RETURN_CODE 77 TIMEOUT 120)
qvac_grid_ctest(qvac_grid_dsa_pool_replay LABELS cpu memory attention)
qvac_grid_ctest(qvac_grid_dsa_kpool_replay LABELS gpu memory attention reference GPUS 1
  REQUIRES QVAC_GRID_TEST_DSA_MANIFEST QVAC_GRID_TEST_DSA_KPOOL_FIXTURE)
qvac_grid_ctest(qvac_grid_dsa_indexer_replay LABELS gpu attention reference cuda_graph GPUS 1
  REQUIRES QVAC_GRID_TEST_DSA_MANIFEST QVAC_GRID_TEST_DSA_INDEXER_FIXTURE)
# GLM-5 / V3.2 DSA (unpooled index keys, RoPE MLA) kernels against ATen references.
qvac_grid_ctest(qvac_grid_dsa_v32_kernels GPUS 1 LABELS gpu attention kernels reference
  REQUIRES QVAC_GRID_TEST_GLM_MOE_DSA_MANIFEST
  ARGS @GLM_MOE_DSA_MANIFEST@ @DEVICE@)
qvac_grid_ctest(qvac_grid_dsa_indexer_replay NAME qvac_grid_dsa_indexer_unaligned_replay
  LABELS gpu attention reference cuda_graph GPUS 1 ARGS --unaligned2048
  REQUIRES QVAC_GRID_TEST_DSA_MANIFEST QVAC_GRID_TEST_DSA_INDEXER_UNALIGNED_FIXTURE)
qvac_grid_ctest(qvac_grid_dsa_indexer_forward_replay NAME qvac_grid_dsa_indexer_short_replay
  LABELS gpu memory attention reference GPUS 1 ARGS --short
  REQUIRES QVAC_GRID_TEST_DSA_MANIFEST QVAC_GRID_TEST_DSA_FA3_LIBRARY QVAC_GRID_TEST_DSA_INDEXER_SHORT_FIXTURE)
qvac_grid_ctest(qvac_grid_dsa_indexer_forward_replay NAME qvac_grid_dsa_indexer_short_seed_replay
  LABELS gpu memory attention reference speculative GPUS 1 ARGS --short --seed-capture
  REQUIRES QVAC_GRID_TEST_DSA_MANIFEST QVAC_GRID_TEST_DSA_FA3_LIBRARY QVAC_GRID_TEST_DSA_INDEXER_SHORT_FIXTURE)
qvac_grid_ctest(qvac_grid_dsa_indexer_forward_replay NAME qvac_grid_dsa_indexer_seed_replay
  LABELS gpu memory attention reference speculative GPUS 1 ARGS --seed-capture
  REQUIRES QVAC_GRID_TEST_DSA_MANIFEST QVAC_GRID_TEST_DSA_FA3_LIBRARY QVAC_GRID_TEST_DSA_INDEXER_FORWARD_FIXTURE)
qvac_grid_ctest(qvac_grid_dsa_mqa_replay LABELS gpu attention reference cuda_graph GPUS 1
  REQUIRES QVAC_GRID_TEST_DSA_MANIFEST QVAC_GRID_TEST_DSA_MQA_FIXTURE)
qvac_grid_ctest(qvac_grid_dsa_dense_replay LABELS gpu memory attention reference GPUS 1
  REQUIRES QVAC_GRID_TEST_DSA_MANIFEST QVAC_GRID_TEST_DSA_FA3_LIBRARY QVAC_GRID_TEST_DSA_DENSE_FIXTURE)
qvac_grid_ctest(qvac_grid_dsa_dense_replay NAME qvac_grid_dsa_dense_dp_replay
  LABELS gpu attention differential dp_attention upstream GPUS 1
  REQUIRES QVAC_GRID_TEST_DSA_MANIFEST QVAC_GRID_TEST_DSA_FA3_LIBRARY QVAC_GRID_TEST_DSA_DENSE_FIXTURE)
qvac_grid_ctest(qvac_grid_dsa_mqa_schedule_replay LABELS gpu attention reference cuda_graph GPUS 1
  REQUIRES QVAC_GRID_TEST_DSA_MANIFEST QVAC_GRID_TEST_DSA_MQA_SCHEDULE_FIXTURE)
qvac_grid_ctest(qvac_grid_dsa_projection_replay LABELS gpu attention reference cuda_graph GPUS 1
  REQUIRES QVAC_GRID_TEST_DSA_MANIFEST QVAC_GRID_TEST_DSA_PROJECTION_FIXTURE)
qvac_grid_ctest(qvac_grid_dsa_indexer_forward_replay LABELS gpu memory attention reference cuda_graph GPUS 1
  REQUIRES QVAC_GRID_TEST_DSA_MANIFEST QVAC_GRID_TEST_DSA_FA3_LIBRARY QVAC_GRID_TEST_DSA_INDEXER_FORWARD_FIXTURE)
qvac_grid_ctest(qvac_grid_dsa_pool_kernels_replay LABELS gpu memory attention reference GPUS 1
  REQUIRES QVAC_GRID_TEST_DSA_MANIFEST QVAC_GRID_TEST_DSA_POOL_FIXTURE)
qvac_grid_ctest(qvac_grid_dsa_attention_replay LABELS gpu memory attention reference GPUS 1
  REQUIRES QVAC_GRID_TEST_DSA_MANIFEST QVAC_GRID_TEST_DSA_FA3_LIBRARY QVAC_GRID_TEST_DSA_ATTENTION_FIXTURE)
qvac_grid_ctest(qvac_grid_dsa_attention_replay NAME qvac_grid_dsa_attention_tp4_replay
  LABELS multi_gpu memory attention reference cuda_graph GPUS 4 TIMEOUT 600
  EXE "${QVAC_GRID_TEST_PYTHON}"
  REQUIRES QVAC_GRID_TEST_DSA_MANIFEST QVAC_GRID_TEST_DSA_FA3_LIBRARY QVAC_GRID_TEST_DSA_TP_FIXTURE
  ARGS "${CMAKE_CURRENT_SOURCE_DIR}/glm5_next/dsa_tp_replay.py" $<TARGET_FILE:qvac_grid_dsa_attention_replay>)
qvac_grid_ctest(qvac_grid_dsa_graph_lifecycle_replay LABELS gpu memory attention reference cuda_graph GPUS 1
  REQUIRES QVAC_GRID_TEST_DSA_MANIFEST QVAC_GRID_TEST_DSA_FA3_LIBRARY QVAC_GRID_TEST_DSA_ATTENTION_FIXTURE)
qvac_grid_ctest(qvac_grid_dsa_graph_lifecycle_replay NAME qvac_grid_dsa_prefill_graph_replay
  LABELS gpu memory attention reference cuda_graph GPUS 1 ARGS --prefill
  REQUIRES QVAC_GRID_TEST_DSA_MANIFEST QVAC_GRID_TEST_DSA_FA3_LIBRARY QVAC_GRID_TEST_DSA_ATTENTION_FIXTURE)
qvac_grid_ctest(qvac_grid_dsa_indexer_forward_replay NAME qvac_grid_dsa_indexer_prefill_graph_replay
  LABELS gpu memory attention reference cuda_graph GPUS 1 ARGS --prefill-graph
  REQUIRES QVAC_GRID_TEST_DSA_MANIFEST QVAC_GRID_TEST_DSA_FA3_LIBRARY QVAC_GRID_TEST_DSA_INDEXER_FORWARD_FIXTURE)
qvac_grid_ctest(qvac_grid_dsa_indexer_forward_replay NAME qvac_grid_dsa_indexer_short_prefill_graph_replay
  LABELS gpu memory attention reference cuda_graph GPUS 1 ARGS --short --prefill-graph
  REQUIRES QVAC_GRID_TEST_DSA_MANIFEST QVAC_GRID_TEST_DSA_FA3_LIBRARY QVAC_GRID_TEST_DSA_INDEXER_SHORT_FIXTURE)
qvac_grid_ctest(qvac_grid_dsa_runner_pool_smoke LABELS gpu memory attention GPUS 1)
qvac_grid_ctest(qvac_grid_dsa_metadata_smoke LABELS gpu memory attention cuda_graph GPUS 1)
qvac_grid_ctest(qvac_grid_dsa_runner_pool_smoke NAME qvac_grid_dsa_runner_pool_validation
  LABELS cpu memory attention ARGS --validation-only)
qvac_grid_ctest(qvac_grid_dsa_pool_replay
  NAME qvac_grid_glm5_next_dsa_layout_differential LABELS cpu memory attention reference
  EXE "${QVAC_GRID_TEST_PYTHON}" REQUIRES QVAC_GRID_TEST_UPSTREAM_SOURCE
  ARGS "${CMAKE_CURRENT_SOURCE_DIR}/glm5_next/dsa_layout_differential.py" $<TARGET_FILE:qvac_grid_dsa_pool_replay>)
qvac_grid_ctest(qvac_grid_dsa_pool_replay
  NAME qvac_grid_glm5_next_nextn_dsa_layout_differential LABELS cpu glm5_next memory attention speculative reference
  EXE "${QVAC_GRID_TEST_PYTHON}" REQUIRES QVAC_GRID_TEST_UPSTREAM_SOURCE
  ARGS "${CMAKE_CURRENT_SOURCE_DIR}/glm5_next/dsa_layout_differential.py" $<TARGET_FILE:qvac_grid_dsa_pool_replay> --nextn)
qvac_grid_ctest(qvac_grid_dsa_pool_replay
  NAME qvac_grid_dsa_pool_differential LABELS cpu memory attention reference
  EXE "${QVAC_GRID_TEST_PYTHON}" REQUIRES QVAC_GRID_TEST_UPSTREAM_SOURCE
  ARGS "${CMAKE_CURRENT_SOURCE_DIR}/glm5_next/dsa_pool_differential.py" $<TARGET_FILE:qvac_grid_dsa_pool_replay>)
qvac_grid_ctest(qvac_grid_glm5_next_weights_replay
  NAME qvac_grid_glm5_next_weights_differential LABELS cpu glm5_next reference
  EXE "${QVAC_GRID_TEST_PYTHON}" REQUIRES QVAC_GRID_TEST_UPSTREAM_SOURCE
  ARGS "${CMAKE_CURRENT_SOURCE_DIR}/glm5_next/weights_differential.py" $<TARGET_FILE:qvac_grid_glm5_next_weights_replay>)
qvac_grid_ctest(qvac_grid_glm5_next_nextn_weights_replay LABELS cpu glm5_next weights speculative)
qvac_grid_ctest(qvac_grid_glm5_next_nextn_boundary_replay LABELS gpu glm5_next speculative reference cuda_graph GPUS 1 TIMEOUT 1800
  REQUIRES QVAC_GRID_TEST_DSA_MANIFEST QVAC_GRID_TEST_GLM5_NEXT_NEXTN_FIXTURE)
qvac_grid_ctest(qvac_grid_glm5_next_nextn_shared_stream LABELS gpu glm5_next speculative cuda_graph moe GPUS 1 TIMEOUT 600
  REQUIRES QVAC_GRID_TEST_DSA_MANIFEST QVAC_GRID_TEST_GLM5_NEXT_MODEL)
qvac_grid_ctest(qvac_grid_glm5_next_nextn_expert_partition LABELS gpu glm5_next speculative moe GPUS 1
  REQUIRES QVAC_GRID_TEST_MARLIN_MANIFEST ARGS @MARLIN_MANIFEST@ @DEVICE@)
qvac_grid_ctest(qvac_grid_glm5_next_nextn_moe_replay LABELS gpu glm5_next speculative reference cuda_graph moe GPUS 1 TIMEOUT 1800
  REQUIRES QVAC_GRID_TEST_DSA_MANIFEST QVAC_GRID_TEST_GLM5_NEXT_MODEL QVAC_GRID_TEST_GLM5_NEXT_NEXTN_MOE_FIXTURE)
qvac_grid_ctest(qvac_grid_glm5_next_nextn_decoder_replay LABELS gpu glm5_next speculative reference cuda_graph moe GPUS 1 TIMEOUT 1800
  REQUIRES QVAC_GRID_TEST_DSA_MANIFEST QVAC_GRID_TEST_GLM5_NEXT_MODEL QVAC_GRID_TEST_GLM5_NEXT_NEXTN_DECODER_FIXTURE)
qvac_grid_ctest(qvac_grid_glm5_next_nextn_live_replay LABELS gpu glm5_next speculative reference cuda_graph attention moe GPUS 1 TIMEOUT 1800
  REQUIRES QVAC_GRID_TEST_DSA_MANIFEST QVAC_GRID_TEST_DSA_FA3_LIBRARY QVAC_GRID_TEST_GLM5_NEXT_MODEL QVAC_GRID_TEST_GLM5_NEXT_NEXTN_LIVE_FIXTURE)
qvac_grid_ctest(qvac_grid_glm5_next_nextn_live_replay NAME qvac_grid_dsa_speculative_live_replay
  LABELS gpu attention speculative reference cuda_graph moe GPUS 1 TIMEOUT 1800
  REQUIRES QVAC_GRID_TEST_DSA_MANIFEST QVAC_GRID_TEST_DSA_FA3_LIBRARY QVAC_GRID_TEST_GLM5_NEXT_MODEL QVAC_GRID_TEST_DSA_SPECULATIVE_LIVE_FIXTURE
  ARGS --speculative)
qvac_grid_ctest(qvac_grid_glm5_next_nextn_weights_replay
  NAME qvac_grid_glm5_next_nextn_weights_differential LABELS cpu glm5_next weights speculative reference
  EXE "${QVAC_GRID_TEST_PYTHON}" REQUIRES QVAC_GRID_TEST_UPSTREAM_SOURCE
  ARGS "${CMAKE_CURRENT_SOURCE_DIR}/glm5_next/nextn_weights_differential.py" $<TARGET_FILE:qvac_grid_glm5_next_nextn_weights_replay>)
qvac_grid_ctest(qvac_grid_glm5_next_marlin_replay LABELS gpu glm5_next reference GPUS 1
  REQUIRES QVAC_GRID_TEST_MARLIN_MANIFEST QVAC_GRID_TEST_GLM5_NEXT_MARLIN_FIXTURE
  ARGS @MARLIN_MANIFEST@ @GLM5_NEXT_MARLIN_FIXTURE@ @DEVICE@)
qvac_grid_ctest(qvac_grid_glm5_next_checkpoint_replay
  NAME qvac_grid_glm5_next_checkpoint_differential LABELS cpu model glm5_next reference TIMEOUT 1800
  EXE "${QVAC_GRID_TEST_PYTHON}" REQUIRES QVAC_GRID_TEST_UPSTREAM_SOURCE QVAC_GRID_TEST_GLM5_NEXT_MODEL
  ARGS "${CMAKE_CURRENT_SOURCE_DIR}/glm5_next/checkpoint_differential.py"
    $<TARGET_FILE:qvac_grid_glm5_next_checkpoint_replay> @GLM5_NEXT_MODEL@)
qvac_grid_ctest(qvac_grid_glm5_next_checkpoint_replay
  NAME qvac_grid_glm5_next_checkpoint_trtllm_differential LABELS cpu model glm5_next reference moe TIMEOUT 1800
  EXE "${QVAC_GRID_TEST_PYTHON}" REQUIRES QVAC_GRID_TEST_UPSTREAM_SOURCE QVAC_GRID_TEST_GLM5_NEXT_MODEL
  ARGS "${CMAKE_CURRENT_SOURCE_DIR}/glm5_next/checkpoint_differential.py"
    $<TARGET_FILE:qvac_grid_glm5_next_checkpoint_replay> @GLM5_NEXT_MODEL@ trtllm)

qvac_grid_ctest(qvac_grid_glm5_next_moe_replay LABELS gpu glm5_next reference moe GPUS 1 TIMEOUT 1800
  REQUIRES QVAC_GRID_TEST_MARLIN_MANIFEST QVAC_GRID_TEST_GLM5_NEXT_MODEL QVAC_GRID_TEST_GLM5_NEXT_MOE_FIXTURE
  ARGS @MARLIN_MANIFEST@ @GLM5_NEXT_MODEL@ @GLM5_NEXT_MOE_FIXTURE@ @DEVICE@)

qvac_grid_ctest(qvac_grid_nvfp4_marlin_contract LABELS cpu moe quantization)
qvac_grid_ctest(qvac_grid_nvfp4_marlin_source_binding LABELS cpu moe quantization)
qvac_grid_ctest(qvac_grid_upstream_storage_contract LABELS cpu runtime speculative quantization)
qvac_grid_ctest(qvac_grid_prefix_cache_coverage
  NAME qvac_grid_prefix_cache_coverage_differential LABELS cpu cache reference
  EXE "${QVAC_GRID_TEST_PYTHON}"
  REQUIRES QVAC_GRID_TEST_UPSTREAM_SOURCE QVAC_GRID_TEST_UPSTREAM_VENV
  ARGS ${CMAKE_CURRENT_SOURCE_DIR}/runtime/prefix_cache_coverage_differential.py
    $<TARGET_FILE:qvac_grid_prefix_cache_coverage>)
qvac_grid_ctest(qvac_grid_kda_layer_replay GPUS 1 LABELS gpu model upstream differential
  REQUIRES QVAC_GRID_TEST_QWEN_MANIFEST QVAC_GRID_TEST_KDA_LAYER_FIXTURE
  ARGS @GDN_MTP_MANIFEST@ @DEVICE@ @KDA_LAYER_FIXTURE@)
qvac_grid_ctest(qvac_grid_kda_layer_replay NAME qvac_grid_kda_package_tuning_replay
  GPUS 1 LABELS gpu model upstream differential cuda_graph
  REQUIRES QVAC_GRID_TEST_QWEN_MANIFEST QVAC_GRID_TEST_KDA_LAYER_FIXTURE
  ARGS @GDN_MTP_MANIFEST@ @DEVICE@ @KDA_LAYER_FIXTURE@ --package-tuning)
qvac_grid_ctest(qvac_grid_kda_layer_replay NAME qvac_grid_kda_projection_differential
  LABELS cpu model upstream differential EXE "${QVAC_GRID_TEST_PYTHON}"
  REQUIRES QVAC_GRID_TEST_UPSTREAM_SOURCE TMPDIR
  ARGS ${CMAKE_CURRENT_SOURCE_DIR}/glm5_next/kda_projection_differential.py $<TARGET_FILE:qvac_grid_kda_layer_replay>)

qvac_grid_ctest(qvac_grid_deepseek_v41_router_replay
  NAME qvac_grid_deepseek_v41_vision_language_differential
  LABELS gpu model deepseek_v41 vision reference GPUS 1 TIMEOUT 1800
  EXE "${QVAC_GRID_TEST_PYTHON}"
  REQUIRES QVAC_GRID_TEST_DEEPSEEK_V41_MODEL QVAC_GRID_TEST_DEEPSEEK_PACKAGE
    QVAC_GRID_TEST_UPSTREAM_SOURCE QVAC_GRID_TEST_UPSTREAM_VENV
    QVAC_GRID_TEST_V41_VISION_LANGUAGE_OUTPUT
  ARGS ${CMAKE_CURRENT_SOURCE_DIR}/deepseek/deepseek_v41_vision_language_differential.py
    $<TARGET_FILE:qvac_grid_deepseek_v41_router_replay>
    $<TARGET_FILE:qvac_grid_deepseek_v41_engram_replay>)

qvac_grid_ctest(qvac_grid_deepseek_v41_image_dspark_flow LABELS cpu deepseek_v41 multimodal speculative)
qvac_grid_ctest(qvac_grid_deepseek_v41_auxiliary_rows LABELS cpu deepseek_v41 speculative)
qvac_grid_ctest(qvac_grid_deepseek_v41_late_layer_dp LABELS cpu deepseek_v41 dp_attention)
qvac_grid_ctest(qvac_grid_deepseek_v41_late_layer_smoke
  NAME qvac_grid_deepseek_v41_late_layer_differential LABELS cpu deepseek_v41 upstream differential
  EXE "${QVAC_GRID_TEST_PYTHON}" REQUIRES QVAC_GRID_TEST_UPSTREAM_SOURCE
  ARGS ${CMAKE_CURRENT_SOURCE_DIR}/deepseek/deepseek_v41_late_layer_differential.py
    $<TARGET_FILE:qvac_grid_deepseek_v41_late_layer_smoke>)
qvac_grid_ctest(qvac_grid_overlap_future_map LABELS cpu runtime overlap)
qvac_grid_ctest(qvac_grid_overlap_decode_relay LABELS gpu runtime overlap sampling
  GPUS 1 ARGS ${QWEN_MANIFEST})
qvac_grid_ctest(qvac_grid_model_runner_device_decode LABELS gpu runtime overlap sampling
  GPUS 1 ARGS ${QWEN_MANIFEST})
qvac_grid_ctest(qvac_grid_overlap_decode_relay NAME qvac_grid_overlap_decode_relay_async_d2h
  LABELS gpu runtime overlap sampling GPUS 1 ARGS ${QWEN_MANIFEST}
  ENV SGLANG_FORCE_CONFIDENTIAL_COMPUTE=1)
qvac_grid_ctest(qvac_grid_overlap_future_map NAME qvac_grid_overlap_future_map_cuda
  LABELS gpu runtime overlap GPUS 1 ARGS --cuda)
qvac_grid_ctest(qvac_grid_overlap_future_map NAME qvac_grid_overlap_future_map_differential
  LABELS cpu runtime overlap upstream differential
  EXE "${QVAC_GRID_TEST_PYTHON}" REQUIRES QVAC_GRID_TEST_UPSTREAM_SOURCE
  ARGS ${CMAKE_CURRENT_SOURCE_DIR}/runtime/overlap_future_map_differential.py
    $<TARGET_FILE:qvac_grid_overlap_future_map>)
qvac_grid_ctest(qvac_grid_deepseek_v41_stream_policy LABELS cpu deepseek overlap
  ARGS ${PROJECT_SOURCE_DIR}/kernels/packages/sm90/deepseek_v41_tp8/mhc_stream_policy.json)
qvac_grid_ctest(qvac_grid_deepseek_v41_hc_projection_policy LABELS cpu deepseek
  ARGS ${PROJECT_SOURCE_DIR}/kernels/packages/sm103/deepseek_v41_tp4/mhc_projection_policy.json)
qvac_grid_ctest(qvac_grid_deepseek_v41_hc_projection_policy NAME qvac_grid_deepseek_v41_hc_projection_policy_tp8
  LABELS cpu deepseek
  ARGS ${PROJECT_SOURCE_DIR}/kernels/packages/sm103/deepseek_v41_tp8/mhc_projection_policy.json)
qvac_grid_ctest(qvac_grid_deepseek_v41_draft_attention_stream_policy LABELS cpu deepseek speculative overlap
  ARGS ${PROJECT_SOURCE_DIR}/kernels/packages/sm90/deepseek_v41_tp8/dspark_stream_policy.json)
qvac_grid_ctest(qvac_grid_deepseek_v41_draft_attention_stream_policy
  NAME qvac_grid_deepseek_v41_draft_attention_stream_policy_differential
  LABELS cpu deepseek speculative overlap differential EXE "${QVAC_GRID_TEST_PYTHON}"
  REQUIRES QVAC_GRID_TEST_UPSTREAM_SOURCE
  ARGS ${CMAKE_CURRENT_SOURCE_DIR}/deepseek/deepseek_v41_draft_attention_stream_policy_differential.py
    $<TARGET_FILE:qvac_grid_deepseek_v41_draft_attention_stream_policy>
    ${PROJECT_SOURCE_DIR}/kernels/packages/sm90/deepseek_v41_tp8/dspark_stream_policy.json)
qvac_grid_ctest(qvac_grid_deepseek_v41_draft_attention_stream_policy
  NAME qvac_grid_deepseek_v41_draft_attention_stream_policy_sm103_differential
  LABELS cpu deepseek speculative overlap differential EXE "${QVAC_GRID_TEST_PYTHON}"
  REQUIRES QVAC_GRID_TEST_UPSTREAM_SOURCE
  ARGS ${CMAKE_CURRENT_SOURCE_DIR}/deepseek/deepseek_v41_draft_attention_stream_policy_differential.py
    $<TARGET_FILE:qvac_grid_deepseek_v41_draft_attention_stream_policy>
    ${PROJECT_SOURCE_DIR}/kernels/packages/sm103/deepseek_v41_tp4/dspark_stream_policy.json blackwell)
qvac_grid_ctest(qvac_grid_deepseek_v41_draft_attention_stream_policy
  NAME qvac_grid_deepseek_v41_draft_attention_stream_policy_sm103_tp8_differential
  LABELS cpu deepseek speculative overlap differential EXE "${QVAC_GRID_TEST_PYTHON}"
  REQUIRES QVAC_GRID_TEST_UPSTREAM_SOURCE
  ARGS ${CMAKE_CURRENT_SOURCE_DIR}/deepseek/deepseek_v41_draft_attention_stream_policy_differential.py
    $<TARGET_FILE:qvac_grid_deepseek_v41_draft_attention_stream_policy>
    ${PROJECT_SOURCE_DIR}/kernels/packages/sm103/deepseek_v41_tp8/dspark_stream_policy.json blackwell)
qvac_grid_ctest(qvac_grid_deepseek_v41_draft_attention_stream_replay
  NAME qvac_grid_deepseek_v41_draft_attention_stream_differential
  LABELS gpu deepseek speculative overlap differential GPUS 1 TIMEOUT 1800 EXE "${QVAC_GRID_TEST_PYTHON}"
  REQUIRES QVAC_GRID_TEST_DEEPSEEK_PACKAGE QVAC_GRID_TEST_V41_DRAFT_QKV_FIXTURE
  ARGS ${CMAKE_CURRENT_SOURCE_DIR}/deepseek/deepseek_v41_draft_attention_stream_differential.py
    $<TARGET_FILE:qvac_grid_deepseek_v41_draft_attention_stream_replay>)
qvac_grid_ctest(qvac_grid_deepseek_v41_hc_replay NAME qvac_grid_deepseek_v41_hc_stream_differential
  LABELS gpu deepseek reference overlap GPUS 1 TIMEOUT 1800 EXE "${QVAC_GRID_TEST_PYTHON}"
  REQUIRES QVAC_GRID_TEST_DEEPSEEK_PACKAGE QVAC_GRID_TEST_UPSTREAM_VENV
  ARGS ${CMAKE_CURRENT_SOURCE_DIR}/deepseek/deepseek_v41_hc_differential.py
    $<TARGET_FILE:qvac_grid_deepseek_v41_hc_replay> --streams)
qvac_grid_ctest(qvac_grid_deepseek_v41_stream_policy NAME qvac_grid_deepseek_v41_stream_policy_differential
  LABELS cpu deepseek overlap differential EXE "${QVAC_GRID_TEST_PYTHON}"
  REQUIRES QVAC_GRID_TEST_UPSTREAM_SOURCE
  ARGS ${CMAKE_CURRENT_SOURCE_DIR}/deepseek/deepseek_v41_stream_policy_differential.py
    $<TARGET_FILE:qvac_grid_deepseek_v41_stream_policy>
    ${PROJECT_SOURCE_DIR}/kernels/packages/sm90/deepseek_v41_tp8/mhc_stream_policy.json)
qvac_grid_ctest(qvac_grid_deepseek_v41_stream_policy NAME qvac_grid_deepseek_v41_stream_policy_sm103_differential
  LABELS cpu deepseek overlap differential EXE "${QVAC_GRID_TEST_PYTHON}"
  REQUIRES QVAC_GRID_TEST_UPSTREAM_SOURCE
  ARGS ${CMAKE_CURRENT_SOURCE_DIR}/deepseek/deepseek_v41_stream_policy_differential.py
    $<TARGET_FILE:qvac_grid_deepseek_v41_stream_policy>
    ${PROJECT_SOURCE_DIR}/kernels/packages/sm103/deepseek_v41_tp4/mhc_stream_policy.json blackwell)
qvac_grid_ctest(qvac_grid_deepseek_v41_stream_policy NAME qvac_grid_deepseek_v41_stream_policy_sm103_tp8_differential
  LABELS cpu deepseek overlap differential EXE "${QVAC_GRID_TEST_PYTHON}"
  REQUIRES QVAC_GRID_TEST_UPSTREAM_SOURCE
  ARGS ${CMAKE_CURRENT_SOURCE_DIR}/deepseek/deepseek_v41_stream_policy_differential.py
    $<TARGET_FILE:qvac_grid_deepseek_v41_stream_policy>
    ${PROJECT_SOURCE_DIR}/kernels/packages/sm103/deepseek_v41_tp8/mhc_stream_policy.json blackwell)
qvac_grid_ctest(qvac_grid_deepseek_v41_causal_swa_metadata
  LABELS gpu deepseek_v41 speculative metadata GPUS 1
  REQUIRES QVAC_GRID_TEST_DEEPSEEK_V41_PACKAGE)
qvac_grid_ctest(qvac_grid_deepseek_v41_draft_hc_replay
  NAME qvac_grid_deepseek_v41_draft_hc_differential GPUS 1 TIMEOUT 1800
  LABELS gpu deepseek speculative reference cuda_graph EXE "${QVAC_GRID_TEST_PYTHON}"
  REQUIRES QVAC_GRID_TEST_DEEPSEEK_PACKAGE QVAC_GRID_TEST_V41_DRAFT_HC_FIXTURE
  ARGS ${CMAKE_CURRENT_SOURCE_DIR}/deepseek/deepseek_v41_draft_hc_differential.py
    $<TARGET_FILE:qvac_grid_deepseek_v41_draft_hc_replay>)

qvac_grid_ctest(qvac_grid_mxfp4_flashinfer_scales LABELS cpu)
qvac_grid_ctest(qvac_grid_flashinfer_moe_tactics LABELS cpu upstream deepseek)
qvac_grid_ctest(qvac_grid_autotune_table LABELS cpu upstream)
# The Qwen3.5 package table's BF16 GEMM modules for the local GPU against F.linear.
qvac_grid_ctest(qvac_grid_package_bf16_gemm_identity GPUS 1 LABELS gpu reference layers kernels cuda_graph
  ARGS @QWEN3_5_PKG@/manifest.json @QWEN3_5_PKG@ @DEVICE@ ENV CUDA_DISABLE_PTX_JIT=1)
qvac_grid_ctest(qvac_grid_moe_trtllm_bf16_layout LABELS cpu moe speculative)
if(QVAC_GRID_ARTIFACT_TARGET MATCHES "^sm10")
  qvac_grid_ctest(qvac_grid_moe_trtllm_bf16_replay GPUS 1 LABELS gpu moe speculative reference
    ARGS @ARTIFACTS@/${QVAC_GRID_ARTIFACT_TARGET}/glm5_next/manifest.json
    ENV CUDA_DISABLE_PTX_JIT=1)
endif()
# Block-FP8 TRT-LLM MoE on one real block-FP8 noaux_tc layer (GLM-5.3 layer 3)
# at a TP4 and a TP8 rank's shapes, against a w8a8 block MoE computed
# with plain tensor operations. FP8_TRTLLM_MOE_MANIFEST is an SM10x package with the
# trtllm_fused_moe recipe and the per_token_group_quant (128, column-major)
# module.
foreach(tp IN ITEMS 4 8)
  qvac_grid_ctest(qvac_grid_fp8_block_trtllm_moe_replay NAME qvac_grid_fp8_block_trtllm_moe_tp${tp}
    GPUS 1 TIMEOUT 1800 LABELS model gpu moe quantization reference
    REQUIRES QVAC_GRID_TEST_FP8_TRTLLM_MOE_MANIFEST QVAC_GRID_TEST_GLM53_MODEL
    ARGS @FP8_TRTLLM_MOE_MANIFEST@ @GLM53_MODEL@ 3 ${tp} 0 @DEVICE@)
  # The same inputs through the Python FlashInfer call.
  qvac_grid_ctest(qvac_grid_fp8_block_trtllm_moe_replay
    NAME qvac_grid_fp8_block_trtllm_moe_upstream_tp${tp} GPUS 1 TIMEOUT 3600
    LABELS model gpu moe quantization upstream differential EXE "${QVAC_GRID_TEST_PYTHON}"
    REQUIRES QVAC_GRID_TEST_FP8_TRTLLM_MOE_MANIFEST QVAC_GRID_TEST_GLM53_MODEL
    ARGS ${CMAKE_CURRENT_SOURCE_DIR}/layers/fp8_block_trtllm_moe_upstream.py
      $<TARGET_FILE:qvac_grid_fp8_block_trtllm_moe_replay>
      @FP8_TRTLLM_MOE_MANIFEST@ @GLM53_MODEL@ 3 ${tp} 0)
endforeach()
qvac_grid_ctest(qvac_grid_mxfp4_flashinfer_replay
  NAME qvac_grid_mxfp4_flashinfer_differential LABELS gpu upstream deepseek
  GPUS 1 TIMEOUT 3600 EXE "${QVAC_GRID_TEST_PYTHON}"
  REQUIRES TMPDIR QVAC_GRID_TEST_MXFP4_MANIFEST QVAC_GRID_TEST_MXFP4_ARTIFACTS
  ARGS ${CMAKE_CURRENT_SOURCE_DIR}/layers/mxfp4_flashinfer_differential.py
    $<TARGET_FILE:qvac_grid_mxfp4_flashinfer_replay>)
qvac_grid_ctest(qvac_grid_mxfp4_flashinfer_replay
  NAME qvac_grid_mxfp4_flashinfer_checkpoint_differential LABELS model gpu upstream deepseek
  GPUS 1 TIMEOUT 3600 EXE "${QVAC_GRID_TEST_PYTHON}"
  REQUIRES TMPDIR QVAC_GRID_TEST_MXFP4_MANIFEST QVAC_GRID_TEST_MXFP4_ARTIFACTS
  ARGS ${CMAKE_CURRENT_SOURCE_DIR}/layers/mxfp4_flashinfer_differential.py
    $<TARGET_FILE:qvac_grid_mxfp4_flashinfer_replay> --checkpoint @DS_MODEL@ --tp-size 4
    --upstream-venv @UPSTREAM_VENV@)

qvac_grid_ctest(qvac_grid_sampling_replay
  NAME qvac_grid_sampling_differential LABELS gpu upstream differential sampling cuda_graph
  GPUS 1 EXE "${QVAC_GRID_TEST_PYTHON}" TIMEOUT 1800
  REQUIRES QVAC_GRID_TEST_UPSTREAM_VENV QVAC_GRID_TEST_UPSTREAM_SOURCE QVAC_GRID_TEST_QWEN3_5_MANIFEST TMPDIR
  ARGS ${CMAKE_CURRENT_SOURCE_DIR}/runtime/sampling_argmax_differential.py
    $<TARGET_FILE:qvac_grid_sampling_replay>)

qvac_grid_ctest(qvac_grid_fp8_expert_layout_contract LABELS cpu layers quantization moe)
qvac_grid_ctest(qvac_grid_mxfp8_layout_contract LABELS cpu layers quantization)
qvac_grid_ctest(qvac_grid_mxfp8_layout_contract
  NAME qvac_grid_mxfp8_cutedsl_recipes LABELS cpu kernels quantization
  EXE "${QVAC_GRID_TEST_PYTHON}"
  ARGS ${CMAKE_CURRENT_SOURCE_DIR}/kernels/mxfp8_cutedsl_recipe_test.py)
qvac_grid_ctest(qvac_grid_install_registry_probe
  NAME qvac_grid_registry_revision_contract LABELS cpu kernels registry ARGS --registry-contract)

foreach(kind tiny finalize route convolution qkv_split chunk_output chunk_scatter verify_plan gdn_verify ple_varlen)
  if(kind MATCHES "^(tiny|finalize|route)$")
    set(component_labels moe)
  else()
    set(component_labels attention)
  endif()
  if(kind MATCHES "^(verify_plan|gdn_verify)$")
    list(APPEND component_labels speculative)
  endif()
  qvac_grid_ctest(qvac_grid_backend_replay
    NAME qvac_grid_backend_${kind}_differential LABELS gpu upstream differential ${component_labels} cuda_graph
    GPUS 1 EXE "${QVAC_GRID_TEST_PYTHON}" TIMEOUT 3600
    REQUIRES QVAC_GRID_TEST_UPSTREAM_VENV QVAC_GRID_TEST_UPSTREAM_SOURCE QVAC_GRID_TEST_ARTIFACTS
      QVAC_GRID_KERNEL_SPECS_DIR TMPDIR
    ARGS ${CMAKE_CURRENT_SOURCE_DIR}/layers/backend_differential.py
      $<TARGET_FILE:qvac_grid_backend_replay> ${kind})
endforeach()

qvac_grid_ctest(qvac_grid_glm5_next_marlin_replay
  NAME qvac_grid_glm5_next_marlin_differential LABELS gpu upstream differential quantization
  GPUS 1 EXE "${QVAC_GRID_TEST_PYTHON}" TIMEOUT 1800
  REQUIRES QVAC_GRID_TEST_UPSTREAM_VENV QVAC_GRID_TEST_UPSTREAM_SOURCE
    QVAC_GRID_TEST_GLM5_NEXT_MODEL QVAC_GRID_TEST_ARTIFACTS TMPDIR
  ARGS ${CMAKE_CURRENT_SOURCE_DIR}/glm5_next/marlin_differential.py
    $<TARGET_FILE:qvac_grid_glm5_next_marlin_replay>)
