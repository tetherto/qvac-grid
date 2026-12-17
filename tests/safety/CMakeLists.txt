# Sources shared with production serving; instrument these, not just harnesses.
add_library(qvac_grid_parser_safety STATIC
  "${PROJECT_SOURCE_DIR}/src/parser/reasoning_parser.cpp"
  "${PROJECT_SOURCE_DIR}/src/function_call/function_call_parser.cpp"
  "${PROJECT_SOURCE_DIR}/src/function_call/python_value.cpp"
  "${PROJECT_SOURCE_DIR}/src/models/glm4_moe/glm4_moe_detector.cpp")
target_include_directories(qvac_grid_parser_safety PUBLIC "${PROJECT_SOURCE_DIR}/include")
target_link_libraries(qvac_grid_parser_safety PUBLIC qvac_grid_hash)
foreach(area IN ITEMS http json stream)
  add_executable(qvac_grid_${area}_safety "${CMAKE_CURRENT_SOURCE_DIR}/${area}_safety.cpp")
  target_link_libraries(qvac_grid_${area}_safety PRIVATE qvac_grid_parser_safety qvac_grid_http_transport)
  add_test(NAME qvac_grid_${area}_safety COMMAND qvac_grid_${area}_safety)
  set_tests_properties(qvac_grid_${area}_safety PROPERTIES
    LABELS "cpu;http;parser;ci_safety" TIMEOUT 30)
endforeach()
if(QVAC_GRID_FUZZING)
  if(NOT CMAKE_CXX_COMPILER_ID MATCHES "Clang")
    message(FATAL_ERROR "libFuzzer requires Clang")
  endif()
  target_compile_options(qvac_grid_parser_safety PRIVATE -fsanitize=fuzzer-no-link)
  target_compile_options(qvac_grid_http_transport PRIVATE -fsanitize=fuzzer-no-link)
  # Ordinary tests also link coverage-instrumented objects, without a fuzzer main.
  link_libraries(-fsanitize=fuzzer-no-link)
  set(QVAC_GRID_FUZZ_SECONDS 10 CACHE STRING "Seconds per fuzz smoke target")
  foreach(area IN ITEMS http json stream)
    add_executable(qvac_grid_fuzz_${area} "${PROJECT_SOURCE_DIR}/tests/fuzz/${area}_fuzz.cpp")
    target_link_libraries(qvac_grid_fuzz_${area} PRIVATE qvac_grid_parser_safety qvac_grid_http_transport)
    target_compile_options(qvac_grid_fuzz_${area} PRIVATE -fsanitize=fuzzer)
    target_link_options(qvac_grid_fuzz_${area} PRIVATE -fsanitize=fuzzer)
    set(corpus "${PROJECT_BINARY_DIR}/fuzz-corpus/${area}")
    file(MAKE_DIRECTORY "${corpus}" "${PROJECT_BINARY_DIR}/fuzz-artifacts/${area}")
    # The checked-in seed corpus stays read-only; discoveries go in the build.
    add_test(NAME qvac_grid_fuzz_${area}_corpus COMMAND qvac_grid_fuzz_${area}
      -runs=0 -timeout=3 -rss_limit_mb=1024 -max_len=4096
      "${PROJECT_SOURCE_DIR}/tests/fuzz/corpus/${area}")
    add_test(NAME qvac_grid_fuzz_${area}_smoke COMMAND qvac_grid_fuzz_${area}
      -max_total_time=${QVAC_GRID_FUZZ_SECONDS} -timeout=3 -rss_limit_mb=1024 -max_len=4096
      "-artifact_prefix=${PROJECT_BINARY_DIR}/fuzz-artifacts/${area}/"
      "-dict=${PROJECT_SOURCE_DIR}/tests/fuzz/${area}.dict"
      "${corpus}" "${PROJECT_SOURCE_DIR}/tests/fuzz/corpus/${area}")
    math(EXPR fuzz_timeout "${QVAC_GRID_FUZZ_SECONDS} + 30")
    set_tests_properties(qvac_grid_fuzz_${area}_corpus qvac_grid_fuzz_${area}_smoke
      PROPERTIES LABELS "cpu;http;parser;ci_fuzz" TIMEOUT ${fuzz_timeout})
  endforeach()
endif()
