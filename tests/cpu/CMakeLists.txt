# Explicit model/fixture-free subset; this is not the full LibTorch CPU suite.
find_package(Threads REQUIRED)
find_package(Python3 REQUIRED COMPONENTS Interpreter)

if(QVAC_GRID_SANITIZERS)
  if(NOT CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
    message(FATAL_ERROR "ASan/UBSan requires Clang or GCC")
  endif()
  add_compile_options(-O1 -g -fno-omit-frame-pointer -fsanitize=address,undefined
    -fno-sanitize-recover=all)
  add_link_options(-fsanitize=address,undefined -fno-sanitize-recover=all)
  target_compile_options(qvac_grid_http_transport PRIVATE -O1 -g
    -fno-omit-frame-pointer -fsanitize=address,undefined -fno-sanitize-recover=all)
  target_compile_options(qvac_grid_hash PRIVATE -O1 -g
    -fno-omit-frame-pointer -fsanitize=address,undefined -fno-sanitize-recover=all)
endif()

function(cpu_test name source)
  add_executable(${name} "${PROJECT_SOURCE_DIR}/tests/${source}" ${ARGN})
  target_include_directories(${name} PRIVATE "${PROJECT_SOURCE_DIR}/include"
    "${PROJECT_SOURCE_DIR}/src/managers")
  target_link_libraries(${name} PRIVATE Threads::Threads)
  add_test(NAME ${name} COMMAND ${name})
  set_tests_properties(${name} PROPERTIES LABELS "cpu;ci_cpu" TIMEOUT 60)
endfunction()

cpu_test(qvac_grid_http_socket_smoke runtime/http_socket_smoke.cpp)
cpu_test(qvac_grid_http_event_signal_smoke runtime/http_event_signal_smoke.cpp)
cpu_test(qvac_grid_http_intake_smoke runtime/http_intake_smoke.cpp)
cpu_test(qvac_grid_parallel_config_smoke runtime/parallel_config_smoke.cpp)
cpu_test(qvac_grid_worker_exit_status_smoke runtime/worker_exit_status_smoke.cpp)
cpu_test(qvac_grid_qsa_decode_schedule_smoke kernels/qsa_decode_schedule_smoke.cpp)
cpu_test(qvac_grid_server_environment_smoke runtime/server_environment_smoke.cpp)
cpu_test(qvac_grid_decode_graph_schedule_smoke runtime/decode_graph_schedule_smoke.cpp
  "${PROJECT_SOURCE_DIR}/src/model_executor/decode_graph_schedule.cpp")
# The committed SM103 DeepSeek V4.1 HC projection policies, TP4 and TP8.
add_executable(qvac_grid_deepseek_v41_hc_projection_policy
  "${PROJECT_SOURCE_DIR}/tests/deepseek/deepseek_v41_hc_projection_policy.cpp"
  "${PROJECT_SOURCE_DIR}/src/models/deepseek_v4/deepseek_v4_hc_projection_policy.cpp")
target_include_directories(qvac_grid_deepseek_v41_hc_projection_policy PRIVATE
  "${PROJECT_SOURCE_DIR}/include")
foreach(tp IN ITEMS 4 8)
  set(name qvac_grid_deepseek_v41_hc_projection_policy)
  if(tp EQUAL 8)
    string(APPEND name _tp8)
  endif()
  add_test(NAME ${name} COMMAND qvac_grid_deepseek_v41_hc_projection_policy
    "${PROJECT_SOURCE_DIR}/kernels/packages/sm103/deepseek_v41_tp${tp}/mhc_projection_policy.json")
  # A missing policy file exits 77; in CI that is a failure, not a skip.
  set_tests_properties(${name} PROPERTIES LABELS "cpu;ci_cpu" TIMEOUT 60)
endforeach()

foreach(pair IN ITEMS
    "environment_policy|runtime/environment_policy_test.py"
    "shared_code_policy|runtime/shared_code_policy_test.py"
    "qualification_campaign_tool|runtime/qualification_campaign_test.py"
    "correctness_matrix|runtime/correctness_matrix_test.py"
    "serving_evidence_tool|runtime/serving_evidence_test.py"
    "campaign_adapter|runtime/campaign_adapter_test.py"
    "tilelang_compile_server|runtime/tilelang_compile_server_test.py"
    "sidecar_cache_lock|runtime/sidecar_cache_lock_test.py"
    "benchmark_gate_http_tool|runtime/benchmark_gate_http_test.py"
    "build_package_tool|kernels/build_package_test.py"
    "package_templates|kernels/package_templates_test.py"
    "autotune_package|runtime/autotune_package_test.py"
    "target_kernel_profile|kernels/target_profile_test.py"
    "stage_reference_data|kernels/stage_reference_data_test.py"
    # Without the C++ probes of a full build, the bundle protocol cases skip;
    # the export and licensing cases run.
    "kernel_bundle|kernels/kernel_bundle_test.py")
  string(REPLACE "|" ";" fields "${pair}")
  list(GET fields 0 name)
  list(GET fields 1 source)
  add_test(NAME qvac_grid_${name}
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/tests/${source}")
  set_tests_properties(qvac_grid_${name} PROPERTIES LABELS "cpu;ci_fast" TIMEOUT 120
    ENVIRONMENT "PYTHONDONTWRITEBYTECODE=1")
endforeach()
# kernel_bundle_test.py makes its scratch directories in $TMPDIR, never in the
# system's: give it one in the build tree when CTest runs it directly.
file(MAKE_DIRECTORY "${PROJECT_BINARY_DIR}/kernel_bundle_tmp")
set_tests_properties(qvac_grid_kernel_bundle PROPERTIES ENVIRONMENT
  "PYTHONDONTWRITEBYTECODE=1;TMPDIR=${PROJECT_BINARY_DIR}/kernel_bundle_tmp")
# The committed production templates, not an opt-in recipe directory.
set_tests_properties(qvac_grid_package_templates PROPERTIES ENVIRONMENT
  "PYTHONDONTWRITEBYTECODE=1;QVAC_GRID_KERNEL_SPECS_DIR=${PROJECT_SOURCE_DIR}/kernels/specs")
# Package staging into the build tree, and the test runner's placeholder
# inputs (cmake -P only).
add_test(NAME qvac_grid_stage_packages_test
  COMMAND "${CMAKE_COMMAND}"
    "-DQVAC_GRID_STAGE_SCRIPT=${PROJECT_SOURCE_DIR}/cmake/QvacGridStagePackages.cmake"
    "-DQVAC_GRID_TEST_DIR=${PROJECT_BINARY_DIR}/stage_packages_test"
    -P "${PROJECT_SOURCE_DIR}/tests/stage_packages_test.cmake")
add_test(NAME qvac_grid_test_input_skip
  COMMAND "${CMAKE_COMMAND}"
    "-DQVAC_GRID_RUN_TEST_SCRIPT=${PROJECT_SOURCE_DIR}/tests/run_test.cmake"
    "-DQVAC_GRID_TEST_DIR=${PROJECT_BINARY_DIR}/test_input_skip"
    -P "${PROJECT_SOURCE_DIR}/tests/run_test_inputs_test.cmake")
set_tests_properties(qvac_grid_stage_packages_test qvac_grid_test_input_skip
  PROPERTIES LABELS "cpu;ci_fast" TIMEOUT 60)
add_test(NAME qvac_grid_ci_runner
  COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/tests/cpu/ci_runner_test.py")
set_tests_properties(qvac_grid_ci_runner PROPERTIES LABELS "cpu;ci_fast" TIMEOUT 60
  ENVIRONMENT "PYTHONDONTWRITEBYTECODE=1")
add_subdirectory(../safety "${CMAKE_CURRENT_BINARY_DIR}/safety")
