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

foreach(pair IN ITEMS
    "environment_policy|runtime/environment_policy_test.py"
    "shared_code_policy|runtime/shared_code_policy_test.py"
    "qualification_campaign_tool|runtime/qualification_campaign_test.py"
    "correctness_matrix|runtime/correctness_matrix_test.py"
    "serving_evidence_tool|runtime/serving_evidence_test.py"
    "campaign_adapter|runtime/campaign_adapter_test.py"
    "tilelang_compile_server|runtime/tilelang_compile_server_test.py"
    "benchmark_gate_http_tool|runtime/benchmark_gate_http_test.py"
    "build_package_tool|kernels/build_package_test.py")
  string(REPLACE "|" ";" fields "${pair}")
  list(GET fields 0 name)
  list(GET fields 1 source)
  add_test(NAME qvac_grid_${name}
    COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/tests/${source}")
  set_tests_properties(qvac_grid_${name} PROPERTIES LABELS "cpu;ci_fast" TIMEOUT 120
    ENVIRONMENT "PYTHONDONTWRITEBYTECODE=1")
endforeach()
add_test(NAME qvac_grid_ci_runner
  COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/tests/cpu/ci_runner_test.py")
set_tests_properties(qvac_grid_ci_runner PROPERTIES LABELS "cpu;ci_fast" TIMEOUT 60
  ENVIRONMENT "PYTHONDONTWRITEBYTECODE=1")
add_subdirectory(../safety "${CMAKE_CURRENT_BINARY_DIR}/safety")
