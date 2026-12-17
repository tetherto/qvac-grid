# Smoke tests. Executables are written to the build root, next to the server,
# so existing commands and relative lookups keep working.
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}")
find_package(Threads REQUIRED)

set(QVAC_GRID_TEST_TORCH_CXX_FLAGS)
if(TORCH_CXX_FLAGS)
  separate_arguments(QVAC_GRID_TEST_TORCH_CXX_FLAGS NATIVE_COMMAND "${TORCH_CXX_FLAGS}")
endif()

# qvac_grid_test(<target> <source>
#          [OPT <flag>] [NO_OPT] [QSA]
#          [LINK <libs...>] [INCLUDES <dirs...>] [DEFINES <defs...>]
#          [DEPENDS <targets...>])
# Tests linking qvac_grid_libtorch_runtime get LibTorch's C++ ABI flags. QSA adds a
# dependency on the packaged QSA indexer module.
function(qvac_grid_test name source)
  cmake_parse_arguments(T "NO_OPT;QSA" "OPT" "LINK;INCLUDES;DEFINES;DEPENDS" ${ARGN})
  add_executable(${name} ${source})
  if(NOT T_NO_OPT)
    if(NOT T_OPT)
      set(T_OPT -O3)
    endif()
    target_compile_options(${name} PRIVATE ${T_OPT})
  endif()
  target_include_directories(${name} PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/common" ${T_INCLUDES})
  if(T_LINK)
    target_link_libraries(${name} PRIVATE ${T_LINK})
  endif()
  if("qvac_grid_libtorch_runtime" IN_LIST T_LINK AND QVAC_GRID_TEST_TORCH_CXX_FLAGS)
    target_compile_options(${name} PRIVATE ${QVAC_GRID_TEST_TORCH_CXX_FLAGS})
  endif()
  if(T_DEFINES)
    target_compile_definitions(${name} PRIVATE ${T_DEFINES})
  endif()
  if(T_QSA)
    add_dependencies(${name} qvac_grid_qsa_indexer_aot)
  endif()
  if(T_DEPENDS)
    add_dependencies(${name} ${T_DEPENDS})
  endif()
endfunction()

set(R qvac_grid_libtorch_runtime)
qvac_grid_test(qvac_grid_return_slot runtime/return_test.cpp LINK ${R})
qvac_grid_test(qvac_grid_two_batch_moe_compute deepseek/deepseek_v41_two_batch_moe.cpp LINK ${R})
add_test(NAME qvac_grid_two_batch_token_split COMMAND qvac_grid_two_batch_moe_compute split)
set_tests_properties(qvac_grid_two_batch_token_split PROPERTIES LABELS "cpu;scheduler")
add_test(NAME qvac_grid_two_batch_moe_prefill COMMAND qvac_grid_two_batch_moe_compute prefill)
set_tests_properties(qvac_grid_two_batch_moe_prefill PROPERTIES
  LABELS "gpu;deepseek;reference" SKIP_RETURN_CODE 77 TIMEOUT 600)
add_test(NAME qvac_grid_two_batch_moe_distributed_prefill COMMAND qvac_grid_two_batch_moe_compute distributed-prefill)
set_tests_properties(qvac_grid_two_batch_moe_distributed_prefill PROPERTIES
  LABELS "gpu;deepseek;distributed;reference" SKIP_RETURN_CODE 77 TIMEOUT 600)
set(QVAC_GRID_MOE_RETURN_FIXTURE_DIR "" CACHE PATH "Directory of captured rank-local MoE partials")
set(QVAC_GRID_MOE_RETURN_FIXTURE_WORLD_SIZE 8 CACHE STRING "Rank count of the retained return fixture")
add_test(NAME qvac_grid_return_slot COMMAND qvac_grid_return_slot
  "${QVAC_GRID_MOE_RETURN_FIXTURE_WORLD_SIZE}" "${QVAC_GRID_MOE_RETURN_FIXTURE_DIR}")
add_test(NAME qvac_grid_two_batch_moe_return COMMAND qvac_grid_return_slot
  "${QVAC_GRID_MOE_RETURN_FIXTURE_WORLD_SIZE}" "${QVAC_GRID_MOE_RETURN_FIXTURE_DIR}" two_batch)
set_tests_properties(qvac_grid_two_batch_moe_return qvac_grid_return_slot PROPERTIES LABELS "gpu;distributed;reference" SKIP_RETURN_CODE 77 TIMEOUT 120)
qvac_grid_test(qvac_grid_spec_result_probe runtime/spec_result_probe.cpp LINK ${R})
add_test(NAME qvac_grid_spec_result_differential COMMAND ${Python3_EXECUTABLE}
  "${PROJECT_SOURCE_DIR}/tests/runtime/spec_result_differential.py" $<TARGET_FILE:qvac_grid_spec_result_probe>)
set_tests_properties(qvac_grid_spec_result_differential PROPERTIES
  LABELS "cpu;runtime;scheduler;speculative;differential" SKIP_RETURN_CODE 77 TIMEOUT 120)
qvac_grid_test(qvac_grid_generation_result_probe runtime/generation_result_probe.cpp LINK ${R})
foreach(mode IN ITEMS cpu gpu)
  set(extra_args)
  if(mode STREQUAL "gpu")
    set(extra_args --gpu)
  endif()
  add_test(NAME qvac_grid_generation_result_${mode}_differential COMMAND ${Python3_EXECUTABLE}
    "${PROJECT_SOURCE_DIR}/tests/runtime/generation_result_differential.py" $<TARGET_FILE:qvac_grid_generation_result_probe> ${extra_args})
  set_tests_properties(qvac_grid_generation_result_${mode}_differential PROPERTIES
    LABELS "${mode};runtime;scheduler;differential" SKIP_RETURN_CODE 77 TIMEOUT 120)
endforeach()
qvac_grid_test(qvac_grid_dflash_graph_startup_probe runtime/dflash_graph_startup_probe.cpp LINK ${R})
add_test(NAME qvac_grid_dflash_graph_startup_differential COMMAND ${Python3_EXECUTABLE}
  "${PROJECT_SOURCE_DIR}/tests/runtime/dflash_graph_startup_differential.py" $<TARGET_FILE:qvac_grid_dflash_graph_startup_probe>)
set_tests_properties(qvac_grid_dflash_graph_startup_differential PROPERTIES
  LABELS "cpu;runtime;speculative;dflash;differential" SKIP_RETURN_CODE 77 TIMEOUT 120)
qvac_grid_test(qvac_grid_spec_tp_sync_probe runtime/spec_tp_sync_probe.cpp LINK ${R})
add_test(NAME qvac_grid_spec_tp_sync_differential COMMAND ${Python3_EXECUTABLE}
  "${PROJECT_SOURCE_DIR}/tests/runtime/spec_tp_sync_differential.py" $<TARGET_FILE:qvac_grid_spec_tp_sync_probe>)
set_tests_properties(qvac_grid_spec_tp_sync_differential PROPERTIES
  LABELS "cpu;runtime;speculative;dflash;differential" SKIP_RETURN_CODE 77 TIMEOUT 120)
qvac_grid_test(qvac_grid_dflash_embedding_probe runtime/dflash_embedding_probe.cpp LINK ${R})
foreach(mode IN ITEMS cpu gpu)
  set(extra_args)
  if(mode STREQUAL "gpu")
    set(extra_args --gpu)
  endif()
  add_test(NAME qvac_grid_dflash_embedding_${mode}_differential COMMAND ${Python3_EXECUTABLE}
    "${PROJECT_SOURCE_DIR}/tests/runtime/dflash_embedding_differential.py" $<TARGET_FILE:qvac_grid_dflash_embedding_probe> ${extra_args})
  set_tests_properties(qvac_grid_dflash_embedding_${mode}_differential PROPERTIES
    LABELS "${mode};runtime;speculative;dflash;differential" SKIP_RETURN_CODE 77 TIMEOUT 600)
endforeach()
qvac_grid_test(qvac_grid_dflash_decode_prepare_smoke runtime/dflash_decode_prepare_smoke.cpp LINK ${R})
add_test(NAME qvac_grid_dflash_decode_prepare_smoke COMMAND qvac_grid_dflash_decode_prepare_smoke)
set_tests_properties(qvac_grid_dflash_decode_prepare_smoke PROPERTIES LABELS "cpu;runtime;speculative;dflash")
qvac_grid_test(qvac_grid_uniform_verify_host_plan_smoke runtime/uniform_verify_host_plan_smoke.cpp LINK ${R})
add_test(NAME qvac_grid_uniform_verify_host_plan_smoke COMMAND qvac_grid_uniform_verify_host_plan_smoke)
set_tests_properties(qvac_grid_uniform_verify_host_plan_smoke PROPERTIES LABELS "cpu;runtime;speculative;dflash;attention")
qvac_grid_test(qvac_grid_draft_window_attention_smoke runtime/draft_window_attention_smoke.cpp LINK ${R})
add_test(NAME qvac_grid_draft_window_attention_smoke COMMAND qvac_grid_draft_window_attention_smoke)
set_tests_properties(qvac_grid_draft_window_attention_smoke PROPERTIES LABELS "cpu;runtime;speculative;dflash;attention")
qvac_grid_test(qvac_grid_dflash_target_metadata_probe runtime/dflash_target_metadata_probe.cpp LINK ${R})
qvac_grid_test(qvac_grid_dflash_target_replay runtime/dflash_target_replay.cpp LINK ${R})
add_test(NAME qvac_grid_dflash_target_differential COMMAND ${Python3_EXECUTABLE}
  "${PROJECT_SOURCE_DIR}/tests/runtime/dflash_target_differential.py" $<TARGET_FILE:qvac_grid_dflash_target_replay>)
set_tests_properties(qvac_grid_dflash_target_differential PROPERTIES
  LABELS "gpu;runtime;speculative;dflash;differential" SKIP_RETURN_CODE 77 TIMEOUT 1800)
add_test(NAME qvac_grid_dflash_target_draft_differential COMMAND ${Python3_EXECUTABLE}
  "${PROJECT_SOURCE_DIR}/tests/runtime/dflash_target_differential.py" $<TARGET_FILE:qvac_grid_dflash_target_replay> --draft)
set_tests_properties(qvac_grid_dflash_target_draft_differential PROPERTIES
  LABELS "gpu;runtime;speculative;dflash;differential" SKIP_RETURN_CODE 77 TIMEOUT 1800 RESOURCE_LOCK gpu)
add_test(NAME qvac_grid_dflash_target_completion_differential COMMAND ${Python3_EXECUTABLE}
  "${PROJECT_SOURCE_DIR}/tests/runtime/dflash_target_differential.py" $<TARGET_FILE:qvac_grid_dflash_target_replay> --completion)
set_tests_properties(qvac_grid_dflash_target_completion_differential PROPERTIES
  LABELS "gpu;runtime;speculative;dflash;differential" SKIP_RETURN_CODE 77 TIMEOUT 1800 RESOURCE_LOCK gpu)
add_test(NAME qvac_grid_dflash_target_compact_startup_differential COMMAND ${Python3_EXECUTABLE}
  "${PROJECT_SOURCE_DIR}/tests/runtime/dflash_target_differential.py" $<TARGET_FILE:qvac_grid_dflash_target_replay> --completion --compact-startup)
set_tests_properties(qvac_grid_dflash_target_compact_startup_differential PROPERTIES
  LABELS "gpu;runtime;speculative;dflash;differential" SKIP_RETURN_CODE 77 TIMEOUT 1800 RESOURCE_LOCK gpu)
foreach(layout IN ITEMS full compact)
  set(extra_args)
  if(layout STREQUAL "compact")
    list(APPEND extra_args --compact-startup)
  endif()
  add_test(NAME qvac_grid_dflash_target_${layout}_sampled_generation_differential COMMAND ${Python3_EXECUTABLE}
    "${PROJECT_SOURCE_DIR}/tests/runtime/dflash_target_differential.py" $<TARGET_FILE:qvac_grid_dflash_target_replay> --sampled-generation ${extra_args})
  set_tests_properties(qvac_grid_dflash_target_${layout}_sampled_generation_differential PROPERTIES
    LABELS "gpu;runtime;speculative;upstream" SKIP_RETURN_CODE 77 TIMEOUT 1800 RESOURCE_LOCK gpu)
  add_test(NAME qvac_grid_dflash_target_${layout}_filtered_generation_differential COMMAND ${Python3_EXECUTABLE}
    "${PROJECT_SOURCE_DIR}/tests/runtime/dflash_target_differential.py" $<TARGET_FILE:qvac_grid_dflash_target_replay> --sampled-generation --filtered-generation ${extra_args})
  set_tests_properties(qvac_grid_dflash_target_${layout}_filtered_generation_differential PROPERTIES
    LABELS "gpu;runtime;speculative;dflash;differential" SKIP_RETURN_CODE 77 TIMEOUT 1800 RESOURCE_LOCK gpu)
  add_test(NAME qvac_grid_dflash_target_${layout}_automatic_capacity_differential COMMAND ${Python3_EXECUTABLE}
    "${PROJECT_SOURCE_DIR}/tests/runtime/dflash_target_differential.py" $<TARGET_FILE:qvac_grid_dflash_target_replay> --multi-round --automatic-capacity ${extra_args})
  set_tests_properties(qvac_grid_dflash_target_${layout}_automatic_capacity_differential PROPERTIES
    LABELS "gpu;runtime;speculative;dflash;differential" SKIP_RETURN_CODE 77 TIMEOUT 1800 RESOURCE_LOCK gpu)
  add_test(NAME qvac_grid_dflash_target_${layout}_draft_graph_differential COMMAND ${Python3_EXECUTABLE}
    "${PROJECT_SOURCE_DIR}/tests/runtime/dflash_target_differential.py" $<TARGET_FILE:qvac_grid_dflash_target_replay> --multi-round --automatic-capacity --draft-graphs ${extra_args})
  set_tests_properties(qvac_grid_dflash_target_${layout}_draft_graph_differential PROPERTIES
    LABELS "gpu;runtime;speculative;upstream" SKIP_RETURN_CODE 77 TIMEOUT 900 RESOURCE_LOCK gpu
    ENVIRONMENT "QVAC_GRID_KERNEL_SPECS_DIR=${QVAC_GRID_KERNEL_SPECS_DIR}")
  add_test(NAME qvac_grid_dflash_target_${layout}_draft_graph_filtered_differential COMMAND ${Python3_EXECUTABLE}
    "${PROJECT_SOURCE_DIR}/tests/runtime/dflash_target_differential.py" $<TARGET_FILE:qvac_grid_dflash_target_replay> --sampled-generation --filtered-generation --automatic-capacity --draft-graphs ${extra_args})
  set_tests_properties(qvac_grid_dflash_target_${layout}_draft_graph_filtered_differential PROPERTIES
    LABELS "gpu;runtime;speculative;upstream" SKIP_RETURN_CODE 77 TIMEOUT 900 RESOURCE_LOCK gpu)
  add_test(NAME qvac_grid_dflash_target_${layout}_target_graph_differential COMMAND ${Python3_EXECUTABLE}
    "${PROJECT_SOURCE_DIR}/tests/runtime/dflash_target_differential.py" $<TARGET_FILE:qvac_grid_dflash_target_replay> --multi-round --automatic-capacity --draft-graphs --target-graphs ${extra_args})
  set_tests_properties(qvac_grid_dflash_target_${layout}_target_graph_differential PROPERTIES
    LABELS "gpu;runtime;speculative;upstream" SKIP_RETURN_CODE 77 TIMEOUT 900 RESOURCE_LOCK gpu
    ENVIRONMENT "QVAC_GRID_KERNEL_SPECS_DIR=${QVAC_GRID_KERNEL_SPECS_DIR}")
  add_test(NAME qvac_grid_dflash_target_${layout}_target_graph_filtered_differential COMMAND ${Python3_EXECUTABLE}
    "${PROJECT_SOURCE_DIR}/tests/runtime/dflash_target_differential.py" $<TARGET_FILE:qvac_grid_dflash_target_replay> --sampled-generation --filtered-generation --automatic-capacity --draft-graphs --target-graphs ${extra_args})
  set_tests_properties(qvac_grid_dflash_target_${layout}_target_graph_filtered_differential PROPERTIES
    LABELS "gpu;runtime;speculative;upstream" SKIP_RETURN_CODE 77 TIMEOUT 900 RESOURCE_LOCK gpu)
  add_test(NAME qvac_grid_dflash_target_${layout}_automatic_filtered_capacity_differential COMMAND ${Python3_EXECUTABLE}
    "${PROJECT_SOURCE_DIR}/tests/runtime/dflash_target_differential.py" $<TARGET_FILE:qvac_grid_dflash_target_replay> --sampled-generation --filtered-generation --automatic-capacity ${extra_args})
  set_tests_properties(qvac_grid_dflash_target_${layout}_automatic_filtered_capacity_differential PROPERTIES
    LABELS "gpu;runtime;speculative;dflash;differential" SKIP_RETURN_CODE 77 TIMEOUT 1800 RESOURCE_LOCK gpu)
endforeach()
add_test(NAME qvac_grid_dflash_target_generation_differential COMMAND ${Python3_EXECUTABLE}
  "${PROJECT_SOURCE_DIR}/tests/runtime/dflash_target_differential.py" $<TARGET_FILE:qvac_grid_dflash_target_replay> --generation)
set_tests_properties(qvac_grid_dflash_target_generation_differential PROPERTIES
  LABELS "gpu;runtime;speculative;dflash;differential" SKIP_RETURN_CODE 77 TIMEOUT 1800 RESOURCE_LOCK gpu)
add_test(NAME qvac_grid_dflash_target_compact_generation_differential COMMAND ${Python3_EXECUTABLE}
  "${PROJECT_SOURCE_DIR}/tests/runtime/dflash_target_differential.py" $<TARGET_FILE:qvac_grid_dflash_target_replay> --generation --compact-startup)
set_tests_properties(qvac_grid_dflash_target_compact_generation_differential PROPERTIES
  LABELS "gpu;runtime;speculative;dflash;differential" SKIP_RETURN_CODE 77 TIMEOUT 1800 RESOURCE_LOCK gpu)
add_test(NAME qvac_grid_dflash_target_metadata_differential COMMAND ${Python3_EXECUTABLE}
  "${PROJECT_SOURCE_DIR}/tests/runtime/dflash_target_metadata_differential.py" $<TARGET_FILE:qvac_grid_dflash_target_metadata_probe>)
set_tests_properties(qvac_grid_dflash_target_metadata_differential PROPERTIES
  LABELS "cpu;runtime;speculative;upstream" SKIP_RETURN_CODE 77 TIMEOUT 240)
foreach(mode IN ITEMS multi_round compact_multi_round)
  set(extra_args)
  if(mode STREQUAL "compact_multi_round")
    set(extra_args --compact-startup)
  endif()
  add_test(NAME qvac_grid_dflash_target_${mode}_differential COMMAND ${Python3_EXECUTABLE}
    "${PROJECT_SOURCE_DIR}/tests/runtime/dflash_target_differential.py" $<TARGET_FILE:qvac_grid_dflash_target_replay> --multi-round ${extra_args})
  set_tests_properties(qvac_grid_dflash_target_${mode}_differential PROPERTIES
    LABELS "gpu;runtime;speculative;dflash;differential" SKIP_RETURN_CODE 77 TIMEOUT 1800 RESOURCE_LOCK gpu)
endforeach()
foreach(mode IN ITEMS prefill compact_prefill)
  set(extra_args)
  if(mode STREQUAL "compact_prefill")
    set(extra_args --compact-startup)
  endif()
  add_test(NAME qvac_grid_dflash_target_${mode}_generation_differential COMMAND ${Python3_EXECUTABLE}
    "${PROJECT_SOURCE_DIR}/tests/runtime/dflash_target_differential.py" $<TARGET_FILE:qvac_grid_dflash_target_replay> --prefill-generation ${extra_args})
  set_tests_properties(qvac_grid_dflash_target_${mode}_generation_differential PROPERTIES
    LABELS "gpu;runtime;speculative;dflash;differential" SKIP_RETURN_CODE 77 TIMEOUT 1800 RESOURCE_LOCK gpu)
endforeach()
add_test(NAME qvac_grid_dflash_target_metadata_gpu_differential COMMAND ${Python3_EXECUTABLE}
  "${PROJECT_SOURCE_DIR}/tests/runtime/dflash_target_metadata_differential.py" $<TARGET_FILE:qvac_grid_dflash_target_metadata_probe> --gpu)
set_tests_properties(qvac_grid_dflash_target_metadata_gpu_differential PROPERTIES
  LABELS "gpu;runtime;speculative;upstream" SKIP_RETURN_CODE 77 TIMEOUT 240 RESOURCE_LOCK gpu)
qvac_grid_test(qvac_grid_dflash_paged_replay runtime/dflash_paged_replay.cpp LINK ${R})
add_test(NAME qvac_grid_dflash_paged_differential COMMAND ${Python3_EXECUTABLE}
  "${PROJECT_SOURCE_DIR}/tests/runtime/dflash_model_differential.py" $<TARGET_FILE:qvac_grid_dflash_paged_replay> --paged)
set_tests_properties(qvac_grid_dflash_paged_differential PROPERTIES
  LABELS "gpu;runtime;speculative;upstream" SKIP_RETURN_CODE 77 TIMEOUT 900 RESOURCE_LOCK gpu
  ENVIRONMENT "QVAC_GRID_KERNEL_SPECS_DIR=${QVAC_GRID_KERNEL_SPECS_DIR}")
add_test(NAME qvac_grid_dflash_checkpoint_differential COMMAND ${Python3_EXECUTABLE}
  "${PROJECT_SOURCE_DIR}/tests/runtime/dflash_model_differential.py" $<TARGET_FILE:qvac_grid_dflash_paged_replay> --checkpoint)
set_tests_properties(qvac_grid_dflash_checkpoint_differential PROPERTIES
  LABELS "gpu;runtime;speculative;upstream" SKIP_RETURN_CODE 77 TIMEOUT 900 RESOURCE_LOCK gpu
  ENVIRONMENT "QVAC_GRID_KERNEL_SPECS_DIR=${QVAC_GRID_KERNEL_SPECS_DIR}")
add_test(NAME qvac_grid_dflash_draft_forward_differential COMMAND ${Python3_EXECUTABLE}
  "${PROJECT_SOURCE_DIR}/tests/runtime/dflash_model_differential.py" $<TARGET_FILE:qvac_grid_dflash_paged_replay> --checkpoint --draft-block)
set_tests_properties(qvac_grid_dflash_draft_forward_differential PROPERTIES
  LABELS "gpu;runtime;speculative;upstream" SKIP_RETURN_CODE 77 TIMEOUT 900 RESOURCE_LOCK gpu
  ENVIRONMENT "QVAC_GRID_KERNEL_SPECS_DIR=${QVAC_GRID_KERNEL_SPECS_DIR}")
add_test(NAME qvac_grid_dflash_verify_paged_differential COMMAND ${Python3_EXECUTABLE}
  "${PROJECT_SOURCE_DIR}/tests/runtime/dflash_model_differential.py" $<TARGET_FILE:qvac_grid_dflash_paged_replay> --paged --verify-input)
set_tests_properties(qvac_grid_dflash_verify_paged_differential PROPERTIES
  LABELS "gpu;runtime;speculative;upstream" SKIP_RETURN_CODE 77 TIMEOUT 900 RESOURCE_LOCK gpu
  ENVIRONMENT "QVAC_GRID_KERNEL_SPECS_DIR=${QVAC_GRID_KERNEL_SPECS_DIR}")
qvac_grid_test(qvac_grid_dflash_verify_input_probe runtime/dflash_verify_input_probe.cpp LINK ${R})
add_test(NAME qvac_grid_dflash_verify_input_differential COMMAND ${Python3_EXECUTABLE}
  "${PROJECT_SOURCE_DIR}/tests/runtime/dflash_verify_input_differential.py" $<TARGET_FILE:qvac_grid_dflash_verify_input_probe>)
set_tests_properties(qvac_grid_dflash_verify_input_differential PROPERTIES
  LABELS "cpu;runtime;speculative;upstream" SKIP_RETURN_CODE 77 TIMEOUT 240)
add_test(NAME qvac_grid_dflash_verify_input_gpu_differential COMMAND ${Python3_EXECUTABLE}
  "${PROJECT_SOURCE_DIR}/tests/runtime/dflash_verify_input_differential.py" $<TARGET_FILE:qvac_grid_dflash_verify_input_probe> --gpu)
set_tests_properties(qvac_grid_dflash_verify_input_gpu_differential PROPERTIES
  LABELS "gpu;runtime;speculative;upstream" SKIP_RETURN_CODE 77 TIMEOUT 240 RESOURCE_LOCK gpu)
qvac_grid_test(qvac_grid_dflash_completion_replay runtime/dflash_completion_replay.cpp LINK ${R})
qvac_grid_test(qvac_grid_dflash_prefill_replay runtime/dflash_prefill_replay.cpp LINK ${R})
add_test(NAME qvac_grid_dflash_prefill_differential COMMAND ${Python3_EXECUTABLE}
  "${PROJECT_SOURCE_DIR}/tests/runtime/dflash_model_differential.py" $<TARGET_FILE:qvac_grid_dflash_prefill_replay> --prefill-completion)
set_tests_properties(qvac_grid_dflash_prefill_differential PROPERTIES
  LABELS "gpu;runtime;speculative;upstream" SKIP_RETURN_CODE 77 TIMEOUT 900 RESOURCE_LOCK gpu
  ENVIRONMENT "QVAC_GRID_KERNEL_SPECS_DIR=${QVAC_GRID_KERNEL_SPECS_DIR}")
add_test(NAME qvac_grid_dflash_completion_differential COMMAND ${Python3_EXECUTABLE}
  "${PROJECT_SOURCE_DIR}/tests/runtime/dflash_model_differential.py" $<TARGET_FILE:qvac_grid_dflash_completion_replay> --verify-completion)
set_tests_properties(qvac_grid_dflash_completion_differential PROPERTIES
  LABELS "gpu;runtime;speculative;upstream" SKIP_RETURN_CODE 77 TIMEOUT 900 RESOURCE_LOCK gpu
  ENVIRONMENT "QVAC_GRID_KERNEL_SPECS_DIR=${QVAC_GRID_KERNEL_SPECS_DIR}")
qvac_grid_test(qvac_grid_dflash_mamba_replay runtime/dflash_mamba_replay.cpp LINK ${R})
add_test(NAME qvac_grid_dflash_mamba_differential COMMAND ${Python3_EXECUTABLE}
  "${PROJECT_SOURCE_DIR}/tests/runtime/dflash_mamba_differential.py" $<TARGET_FILE:qvac_grid_dflash_mamba_replay>)
set_tests_properties(qvac_grid_dflash_mamba_differential PROPERTIES
  LABELS "gpu;runtime;speculative;upstream" SKIP_RETURN_CODE 77 TIMEOUT 900 RESOURCE_LOCK gpu
  ENVIRONMENT "QVAC_GRID_KERNEL_SPECS_DIR=${QVAC_GRID_KERNEL_SPECS_DIR}")
qvac_grid_test(qvac_grid_dflash_verify_probe runtime/dflash_verify_probe.cpp LINK ${R})
qvac_grid_test(qvac_grid_dflash_sampling_replay runtime/dflash_sampling_replay.cpp LINK ${R})
qvac_grid_test(qvac_grid_dflash_probs_replay runtime/dflash_probs_replay.cpp LINK ${R})
add_test(NAME qvac_grid_dflash_probs_differential COMMAND ${Python3_EXECUTABLE}
  "${PROJECT_SOURCE_DIR}/tests/runtime/dflash_probs_differential.py" $<TARGET_FILE:qvac_grid_dflash_probs_replay>)
set_tests_properties(qvac_grid_dflash_probs_differential PROPERTIES
  LABELS "gpu;runtime;speculative;upstream" SKIP_RETURN_CODE 77 TIMEOUT 900)
add_test(NAME qvac_grid_dflash_sampling_differential COMMAND ${Python3_EXECUTABLE}
  "${PROJECT_SOURCE_DIR}/tests/runtime/dflash_sampling_differential.py" $<TARGET_FILE:qvac_grid_dflash_sampling_replay>)
set_tests_properties(qvac_grid_dflash_sampling_differential PROPERTIES
  LABELS "gpu;runtime;speculative;upstream" SKIP_RETURN_CODE 77 TIMEOUT 900)
add_test(NAME qvac_grid_dflash_verify_differential COMMAND ${Python3_EXECUTABLE}
  "${PROJECT_SOURCE_DIR}/tests/runtime/dflash_verify_differential.py" $<TARGET_FILE:qvac_grid_dflash_verify_probe>)
set_tests_properties(qvac_grid_dflash_verify_differential PROPERTIES
  LABELS "cpu;runtime;speculative;upstream" SKIP_RETURN_CODE 77 TIMEOUT 180)
add_test(NAME qvac_grid_dflash_verify_gpu_differential COMMAND ${Python3_EXECUTABLE}
  "${PROJECT_SOURCE_DIR}/tests/runtime/dflash_verify_differential.py" $<TARGET_FILE:qvac_grid_dflash_verify_probe> --gpu)
set_tests_properties(qvac_grid_dflash_verify_gpu_differential PROPERTIES
  LABELS "gpu;runtime;speculative;upstream" SKIP_RETURN_CODE 77 TIMEOUT 240 RESOURCE_LOCK gpu)
qvac_grid_test(qvac_grid_aux_hidden_states_replay layers/aux_hidden_states_replay.cpp LINK ${R})
add_test(NAME qvac_grid_aux_hidden_states_differential COMMAND ${Python3_EXECUTABLE}
  "${PROJECT_SOURCE_DIR}/tests/layers/aux_hidden_states_differential.py" $<TARGET_FILE:qvac_grid_aux_hidden_states_replay>)
set_tests_properties(qvac_grid_aux_hidden_states_differential PROPERTIES
  LABELS "cpu;runtime;layers;upstream" SKIP_RETURN_CODE 77 TIMEOUT 120)
add_test(NAME qvac_grid_aux_hidden_states_gpu_differential COMMAND ${Python3_EXECUTABLE}
  "${PROJECT_SOURCE_DIR}/tests/layers/aux_hidden_states_differential.py" $<TARGET_FILE:qvac_grid_aux_hidden_states_replay> --gpu)
set_tests_properties(qvac_grid_aux_hidden_states_gpu_differential PROPERTIES
  LABELS "gpu;runtime;layers;upstream" SKIP_RETURN_CODE 77 TIMEOUT 180 RESOURCE_LOCK gpu)
qvac_grid_test(qvac_grid_dflash_selector_replay runtime/dflash_selector_replay.cpp LINK ${R})
add_test(NAME qvac_grid_dflash_selector_differential COMMAND ${Python3_EXECUTABLE}
  "${PROJECT_SOURCE_DIR}/tests/runtime/dflash_selector_differential.py" $<TARGET_FILE:qvac_grid_dflash_selector_replay>)
set_tests_properties(qvac_grid_dflash_selector_differential PROPERTIES
  LABELS "gpu;runtime;speculative;upstream" SKIP_RETURN_CODE 77 TIMEOUT 900 RESOURCE_LOCK gpu
  ENVIRONMENT "QVAC_GRID_KERNEL_SPECS_DIR=${QVAC_GRID_KERNEL_SPECS_DIR}")
qvac_grid_test(qvac_grid_dflash_info_probe runtime/dflash_info_probe.cpp LINK ${R})
add_test(NAME qvac_grid_dflash_info_differential COMMAND ${Python3_EXECUTABLE}
  "${PROJECT_SOURCE_DIR}/tests/runtime/dflash_info_differential.py" $<TARGET_FILE:qvac_grid_dflash_info_probe>)
set_tests_properties(qvac_grid_dflash_info_differential PROPERTIES
  LABELS "cpu;runtime;speculative;upstream" SKIP_RETURN_CODE 77 TIMEOUT 120)
add_test(NAME qvac_grid_dflash_info_gpu_differential COMMAND ${Python3_EXECUTABLE}
  "${PROJECT_SOURCE_DIR}/tests/runtime/dflash_info_differential.py" $<TARGET_FILE:qvac_grid_dflash_info_probe> --gpu)
set_tests_properties(qvac_grid_dflash_info_gpu_differential PROPERTIES
  LABELS "gpu;runtime;speculative;upstream" SKIP_RETURN_CODE 77 TIMEOUT 180 RESOURCE_LOCK gpu)
qvac_grid_test(qvac_grid_dflash_block_replay runtime/dflash_block_replay.cpp LINK ${R})
add_test(NAME qvac_grid_dflash_block_differential COMMAND ${Python3_EXECUTABLE}
  "${PROJECT_SOURCE_DIR}/tests/runtime/dflash_block_differential.py" $<TARGET_FILE:qvac_grid_dflash_block_replay>)
set_tests_properties(qvac_grid_dflash_block_differential PROPERTIES
  LABELS "gpu;runtime;speculative;upstream" SKIP_RETURN_CODE 77 TIMEOUT 900 RESOURCE_LOCK gpu
  ENVIRONMENT "QVAC_GRID_KERNEL_SPECS_DIR=${QVAC_GRID_KERNEL_SPECS_DIR}")
qvac_grid_test(qvac_grid_dflash_accept_replay runtime/dflash_accept_replay.cpp LINK ${R})
add_test(NAME qvac_grid_dflash_accept_differential COMMAND ${Python3_EXECUTABLE}
  "${PROJECT_SOURCE_DIR}/tests/runtime/dflash_accept_differential.py" $<TARGET_FILE:qvac_grid_dflash_accept_replay>)
set_tests_properties(qvac_grid_dflash_accept_differential PROPERTIES
  LABELS "gpu;runtime;speculative;upstream" SKIP_RETURN_CODE 77 TIMEOUT 900 RESOURCE_LOCK gpu
  ENVIRONMENT "QVAC_GRID_KERNEL_SPECS_DIR=${QVAC_GRID_KERNEL_SPECS_DIR}")
qvac_grid_test(qvac_grid_dflash_compact_replay runtime/dflash_compact_replay.cpp LINK ${R})
add_test(NAME qvac_grid_dflash_compact_differential COMMAND ${Python3_EXECUTABLE}
  "${PROJECT_SOURCE_DIR}/tests/runtime/dflash_compact_differential.py" $<TARGET_FILE:qvac_grid_dflash_compact_replay>)
set_tests_properties(qvac_grid_dflash_compact_differential PROPERTIES
  LABELS "gpu;runtime;speculative;upstream" SKIP_RETURN_CODE 77 TIMEOUT 900 RESOURCE_LOCK gpu
  ENVIRONMENT "QVAC_GRID_KERNEL_SPECS_DIR=${QVAC_GRID_KERNEL_SPECS_DIR}")
qvac_grid_test(qvac_grid_dflash_context_replay runtime/dflash_context_replay.cpp LINK ${R})
add_test(NAME qvac_grid_dflash_context_differential COMMAND ${Python3_EXECUTABLE}
  "${PROJECT_SOURCE_DIR}/tests/runtime/dflash_model_differential.py" $<TARGET_FILE:qvac_grid_dflash_context_replay> --context-only)
set_tests_properties(qvac_grid_dflash_context_differential PROPERTIES
  LABELS "gpu;runtime;speculative;upstream" SKIP_RETURN_CODE 77 TIMEOUT 900 RESOURCE_LOCK gpu
  ENVIRONMENT "QVAC_GRID_KERNEL_SPECS_DIR=${QVAC_GRID_KERNEL_SPECS_DIR}")
qvac_grid_test(qvac_grid_kv_router_probe runtime/kv_router_probe.cpp LINK ${R})
add_test(NAME qvac_grid_kv_router_differential COMMAND ${Python3_EXECUTABLE}
  "${PROJECT_SOURCE_DIR}/tests/runtime/kv_router_differential.py" $<TARGET_FILE:qvac_grid_kv_router_probe>)
set_tests_properties(qvac_grid_kv_router_differential PROPERTIES
  LABELS "cpu;runtime;memory;upstream" SKIP_RETURN_CODE 77 TIMEOUT 240)
qvac_grid_test(qvac_grid_kv_cache_prefix_replay runtime/kv_cache_prefix_replay.cpp LINK ${R})
add_test(NAME qvac_grid_kv_cache_prefix_differential COMMAND ${Python3_EXECUTABLE}
  "${PROJECT_SOURCE_DIR}/tests/runtime/kv_cache_prefix_differential.py" $<TARGET_FILE:qvac_grid_kv_cache_prefix_replay>)
set_tests_properties(qvac_grid_kv_cache_prefix_differential PROPERTIES
  LABELS "gpu;runtime;speculative;upstream" SKIP_RETURN_CODE 77 TIMEOUT 900 RESOURCE_LOCK gpu
  ENVIRONMENT "QVAC_GRID_KERNEL_SPECS_DIR=${QVAC_GRID_KERNEL_SPECS_DIR}")
qvac_grid_test(qvac_grid_fused_kv_materialize_replay runtime/fused_kv_materialize_replay.cpp LINK ${R})
add_test(NAME qvac_grid_fused_kv_materialize_differential COMMAND ${Python3_EXECUTABLE}
  "${PROJECT_SOURCE_DIR}/tests/runtime/fused_kv_materialize_differential.py" $<TARGET_FILE:qvac_grid_fused_kv_materialize_replay>)
set_tests_properties(qvac_grid_fused_kv_materialize_differential PROPERTIES
  LABELS "gpu;runtime;speculative;upstream" SKIP_RETURN_CODE 77 TIMEOUT 900 RESOURCE_LOCK gpu
  ENVIRONMENT "QVAC_GRID_KERNEL_SPECS_DIR=${QVAC_GRID_KERNEL_SPECS_DIR}")
qvac_grid_test(qvac_grid_checkpoint_discovery runtime/checkpoint_discovery.cpp LINK qvac_grid_checkpoint)
add_test(NAME qvac_grid_checkpoint_discovery COMMAND qvac_grid_checkpoint_discovery)
set_tests_properties(qvac_grid_checkpoint_discovery PROPERTIES LABELS "cpu;runtime;checkpoint" SKIP_RETURN_CODE 77)
qvac_grid_test(qvac_grid_dflash_model_replay runtime/dflash_model_replay.cpp LINK ${R})
add_test(NAME qvac_grid_dflash_model_differential COMMAND ${Python3_EXECUTABLE}
  "${PROJECT_SOURCE_DIR}/tests/runtime/dflash_model_differential.py" $<TARGET_FILE:qvac_grid_dflash_model_replay>)
set_tests_properties(qvac_grid_dflash_model_differential PROPERTIES
  LABELS "gpu;runtime;speculative;upstream" SKIP_RETURN_CODE 77 TIMEOUT 900 RESOURCE_LOCK gpu
  ENVIRONMENT "QVAC_GRID_KERNEL_SPECS_DIR=${QVAC_GRID_KERNEL_SPECS_DIR}")
qvac_grid_test(qvac_grid_dflash_components_replay runtime/dflash_components_replay.cpp LINK ${R})
add_test(NAME qvac_grid_dflash_components_differential COMMAND ${Python3_EXECUTABLE}
  "${PROJECT_SOURCE_DIR}/tests/runtime/dflash_components_differential.py" $<TARGET_FILE:qvac_grid_dflash_components_replay>)
set_tests_properties(qvac_grid_dflash_components_differential PROPERTIES
  LABELS "gpu;runtime;speculative;upstream" SKIP_RETURN_CODE 77 TIMEOUT 900 RESOURCE_LOCK gpu
  ENVIRONMENT "QVAC_GRID_KERNEL_SPECS_DIR=${QVAC_GRID_KERNEL_SPECS_DIR}")
add_test(NAME qvac_grid_table_qk_norm_rope_differential COMMAND ${Python3_EXECUTABLE}
  "${PROJECT_SOURCE_DIR}/tests/runtime/dflash_components_differential.py" $<TARGET_FILE:qvac_grid_dflash_components_replay>
  --table-rope-only)
set_tests_properties(qvac_grid_table_qk_norm_rope_differential PROPERTIES
  LABELS "gpu;runtime;attention;upstream" SKIP_RETURN_CODE 77 TIMEOUT 900 RESOURCE_LOCK gpu
  ENVIRONMENT "QVAC_GRID_KERNEL_SPECS_DIR=${QVAC_GRID_KERNEL_SPECS_DIR}")
add_test(NAME qvac_grid_table_rope_differential COMMAND ${Python3_EXECUTABLE}
  "${PROJECT_SOURCE_DIR}/tests/runtime/dflash_components_differential.py" $<TARGET_FILE:qvac_grid_dflash_components_replay>
  --rope-only)
set_tests_properties(qvac_grid_table_rope_differential PROPERTIES
  LABELS "gpu;runtime;attention;upstream" SKIP_RETURN_CODE 77 TIMEOUT 900 RESOURCE_LOCK gpu
  ENVIRONMENT "QVAC_GRID_KERNEL_SPECS_DIR=${QVAC_GRID_KERNEL_SPECS_DIR}")
qvac_grid_test(qvac_grid_external_corpus_manager_probe runtime/external_corpus_manager_probe.cpp LINK qvac_grid_ngram_corpus)
add_test(NAME qvac_grid_external_corpus_manager_lifecycle COMMAND ${Python3_EXECUTABLE}
  "${CMAKE_CURRENT_SOURCE_DIR}/runtime/external_corpus_manager_differential.py"
  $<TARGET_FILE:qvac_grid_external_corpus_manager_probe> --native-only)
set_tests_properties(qvac_grid_external_corpus_manager_lifecycle PROPERTIES
  LABELS "cpu;runtime;speculative" TIMEOUT 120)
add_test(NAME qvac_grid_external_corpus_manager_differential COMMAND ${Python3_EXECUTABLE}
  "${CMAKE_CURRENT_SOURCE_DIR}/runtime/external_corpus_manager_differential.py"
  $<TARGET_FILE:qvac_grid_external_corpus_manager_probe>)
set_tests_properties(qvac_grid_external_corpus_manager_differential PROPERTIES
  LABELS "cpu;runtime;speculative;upstream;differential" SKIP_RETURN_CODE 77 TIMEOUT 360)
qvac_grid_test(qvac_grid_ngram_corpus_probe runtime/ngram_corpus_probe.cpp LINK qvac_grid_ngram_corpus)
add_test(NAME qvac_grid_ngram_corpus_lifecycle COMMAND ${Python3_EXECUTABLE}
  "${CMAKE_CURRENT_SOURCE_DIR}/runtime/ngram_corpus_differential.py"
  $<TARGET_FILE:qvac_grid_ngram_corpus_probe> --native-only)
set_tests_properties(qvac_grid_ngram_corpus_lifecycle PROPERTIES
  LABELS "cpu;runtime;speculative" TIMEOUT 120)
add_test(NAME qvac_grid_ngram_corpus_differential COMMAND ${Python3_EXECUTABLE}
  "${CMAKE_CURRENT_SOURCE_DIR}/runtime/ngram_corpus_differential.py"
  $<TARGET_FILE:qvac_grid_ngram_corpus_probe>)
set_tests_properties(qvac_grid_ngram_corpus_differential PROPERTIES
  LABELS "cpu;runtime;speculative;upstream;differential" SKIP_RETURN_CODE 77 TIMEOUT 360)
qvac_grid_test(qvac_grid_ngram_worker_probe runtime/ngram_worker_probe.cpp LINK qvac_grid_ngram_corpus)
add_test(NAME qvac_grid_ngram_worker_lifecycle COMMAND ${Python3_EXECUTABLE}
  "${CMAKE_CURRENT_SOURCE_DIR}/runtime/ngram_worker_differential.py"
  $<TARGET_FILE:qvac_grid_ngram_worker_probe> --native-only)
set_tests_properties(qvac_grid_ngram_worker_lifecycle PROPERTIES
  LABELS "cpu;runtime;speculative" TIMEOUT 120)
add_test(NAME qvac_grid_ngram_worker_differential COMMAND ${Python3_EXECUTABLE}
  "${CMAKE_CURRENT_SOURCE_DIR}/runtime/ngram_worker_differential.py"
  $<TARGET_FILE:qvac_grid_ngram_worker_probe>)
set_tests_properties(qvac_grid_ngram_worker_differential PROPERTIES
  LABELS "cpu;runtime;speculative;upstream;differential" SKIP_RETURN_CODE 77 TIMEOUT 360)
qvac_grid_test(qvac_grid_ngram_info_probe runtime/ngram_info_probe.cpp
  LINK ${TORCH_LIBRARIES} INCLUDES "${PROJECT_SOURCE_DIR}/include")
target_sources(qvac_grid_ngram_info_probe PRIVATE "${PROJECT_SOURCE_DIR}/src/speculative/ngram_info.cpp"
  "${PROJECT_SOURCE_DIR}/src/speculative/spec_input_lifecycle.cpp")
target_compile_options(qvac_grid_ngram_info_probe PRIVATE ${QVAC_GRID_TEST_TORCH_CXX_FLAGS})
add_test(NAME qvac_grid_ngram_info_lifecycle COMMAND ${Python3_EXECUTABLE}
  "${CMAKE_CURRENT_SOURCE_DIR}/runtime/ngram_info_differential.py"
  $<TARGET_FILE:qvac_grid_ngram_info_probe> --native-only)
set_tests_properties(qvac_grid_ngram_info_lifecycle PROPERTIES
  LABELS "cpu;runtime;speculative" TIMEOUT 120)
add_test(NAME qvac_grid_ngram_info_differential COMMAND ${Python3_EXECUTABLE}
  "${CMAKE_CURRENT_SOURCE_DIR}/runtime/ngram_info_differential.py"
  $<TARGET_FILE:qvac_grid_ngram_info_probe>)
set_tests_properties(qvac_grid_ngram_info_differential PROPERTIES
  LABELS "cpu;runtime;speculative;upstream;differential" SKIP_RETURN_CODE 77 TIMEOUT 180)
add_test(NAME qvac_grid_ngram_attention_lifecycle COMMAND ${Python3_EXECUTABLE}
  "${CMAKE_CURRENT_SOURCE_DIR}/runtime/ngram_attention_differential.py"
  $<TARGET_FILE:qvac_grid_ngram_info_probe> --native-only)
set_tests_properties(qvac_grid_ngram_attention_lifecycle PROPERTIES
  LABELS "cpu;runtime;speculative;attention" TIMEOUT 180)
add_test(NAME qvac_grid_ngram_attention_differential COMMAND ${Python3_EXECUTABLE}
  "${CMAKE_CURRENT_SOURCE_DIR}/runtime/ngram_attention_differential.py"
  $<TARGET_FILE:qvac_grid_ngram_info_probe>)
set_tests_properties(qvac_grid_ngram_attention_differential PROPERTIES
  LABELS "cpu;runtime;speculative;attention;upstream;differential" SKIP_RETURN_CODE 77 TIMEOUT 180)
qvac_grid_test(qvac_grid_ngram_verify_replay runtime/ngram_verify_replay.cpp LINK ${R})
qvac_grid_test(qvac_grid_ngram_target_graph_smoke runtime/ngram_target_graph_smoke.cpp LINK ${R})
add_test(NAME qvac_grid_ngram_target_graph_smoke COMMAND qvac_grid_ngram_target_graph_smoke)
set_tests_properties(qvac_grid_ngram_target_graph_smoke PROPERTIES
  LABELS "gpu;runtime;speculative;cuda_graph" SKIP_RETURN_CODE 77 TIMEOUT 300)
qvac_grid_test(qvac_grid_eagle_sample_replay runtime/eagle_sample_replay.cpp LINK ${R})
qvac_grid_test(qvac_grid_ngram_generation_replay runtime/ngram_generation_replay.cpp LINK ${R})
qvac_grid_test(qvac_grid_spec_logprobs_replay runtime/spec_logprobs_replay.cpp LINK ${R})
add_test(NAME qvac_grid_spec_logprobs_differential COMMAND ${Python3_EXECUTABLE}
  "${PROJECT_SOURCE_DIR}/tests/runtime/spec_logprobs_differential.py" $<TARGET_FILE:qvac_grid_spec_logprobs_replay>)
set_tests_properties(qvac_grid_spec_logprobs_differential PROPERTIES
  LABELS "cpu;runtime;speculative;differential;upstream" SKIP_RETURN_CODE 77 TIMEOUT 180)
qvac_grid_test(qvac_grid_ngram_target_commit_replay runtime/ngram_target_commit_replay.cpp LINK ${R})
add_test(NAME qvac_grid_ngram_target_commit_differential COMMAND ${Python3_EXECUTABLE}
  "${PROJECT_SOURCE_DIR}/tests/runtime/ngram_target_commit_differential.py" $<TARGET_FILE:qvac_grid_ngram_target_commit_replay>)
set_tests_properties(qvac_grid_ngram_target_commit_differential PROPERTIES
  LABELS "gpu;runtime;speculative;differential;upstream" SKIP_RETURN_CODE 77 TIMEOUT 300)
qvac_grid_test(qvac_grid_speculative_target_metadata_smoke runtime/speculative_target_metadata_smoke.cpp LINK ${R})
add_test(NAME qvac_grid_speculative_target_metadata_smoke COMMAND qvac_grid_speculative_target_metadata_smoke)
set_tests_properties(qvac_grid_speculative_target_metadata_smoke PROPERTIES LABELS "cpu;runtime;speculative" TIMEOUT 60)
add_test(NAME qvac_grid_ngram_generation_differential COMMAND ${Python3_EXECUTABLE}
  "${PROJECT_SOURCE_DIR}/tests/runtime/ngram_generation_differential.py" $<TARGET_FILE:qvac_grid_ngram_generation_replay>)
set_tests_properties(qvac_grid_ngram_generation_differential PROPERTIES
  LABELS "gpu;runtime;speculative;differential;upstream" SKIP_RETURN_CODE 77 TIMEOUT 300)
add_test(NAME qvac_grid_eagle_sample_differential COMMAND ${Python3_EXECUTABLE}
  "${PROJECT_SOURCE_DIR}/tests/runtime/eagle_sample_differential.py"
  $<TARGET_FILE:qvac_grid_eagle_sample_replay> $<TARGET_FILE:qvac_grid_eagle_worker_smoke>)
set_tests_properties(qvac_grid_eagle_sample_differential PROPERTIES
  LABELS "gpu;runtime;speculative;differential;upstream" SKIP_RETURN_CODE 77 TIMEOUT 300)
add_test(NAME qvac_grid_ngram_verify_differential COMMAND ${Python3_EXECUTABLE}
  "${PROJECT_SOURCE_DIR}/tests/runtime/ngram_verify_differential.py" $<TARGET_FILE:qvac_grid_ngram_verify_replay>)
set_tests_properties(qvac_grid_ngram_verify_differential PROPERTIES
  LABELS "gpu;runtime;speculative;upstream;differential" SKIP_RETURN_CODE 77 TIMEOUT 600)
qvac_grid_test(qvac_grid_multimodal_identity_probe multimodal/identity_probe.cpp LINK qvac_grid_multimodal)
add_test(NAME qvac_grid_multimodal_target_identity COMMAND ${Python3_EXECUTABLE}
  "${PROJECT_SOURCE_DIR}/tests/multimodal/identity_differential.py" $<TARGET_FILE:qvac_grid_multimodal_identity_probe>)
set_tests_properties(qvac_grid_multimodal_target_identity PROPERTIES LABELS "cpu;multimodal;upstream" SKIP_RETURN_CODE 77 TIMEOUT 180)
qvac_grid_test(qvac_grid_kernel_bundle_probe kernels/kernel_bundle_probe.cpp LINK ${R})
set(S "${PROJECT_SOURCE_DIR}")

if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  qvac_grid_test(qvac_grid_dp_scheduler_process runtime/dp_scheduler_process.cpp LINK ${R}
    INCLUDES ${QVAC_GRID_CUDA_INCLUDE_DIR} ${NCCL_INCLUDE_DIR})
  target_link_options(qvac_grid_dp_scheduler_process PRIVATE
    "LINKER:--wrap=cudaSetDevice" "LINKER:--wrap=ncclGetUniqueId")
  add_test(NAME qvac_grid_dp_scheduler_process COMMAND ${Python3_EXECUTABLE}
    "${S}/tests/runtime/dp_scheduler_process.py" $<TARGET_FILE:qvac_grid_dp_scheduler_process>)
  set_tests_properties(qvac_grid_dp_scheduler_process PROPERTIES
    LABELS "cpu;runtime;distributed;ipc" TIMEOUT 600)
endif()

qvac_grid_test(qvac_grid_dflash_geometry_probe runtime/dflash_geometry_probe.cpp LINK qvac_grid_managers)
add_test(NAME qvac_grid_dflash_geometry_differential COMMAND ${Python3_EXECUTABLE}
  "${S}/tests/runtime/dflash_geometry_differential.py" $<TARGET_FILE:qvac_grid_dflash_geometry_probe>)
set_tests_properties(qvac_grid_dflash_geometry_differential PROPERTIES
  LABELS "cpu;runtime;speculative;upstream" SKIP_RETURN_CODE 77 TIMEOUT 60)
qvac_grid_test(qvac_grid_dflash_config_probe runtime/dflash_config_probe.cpp LINK qvac_grid_managers)
qvac_grid_test(qvac_grid_dflash_tokenizer_probe runtime/dflash_tokenizer_probe.cpp LINK qvac_grid_tokenizer)
add_test(NAME qvac_grid_dflash_tokenizer_differential COMMAND ${Python3_EXECUTABLE}
  "${S}/tests/runtime/dflash_tokenizer_differential.py" $<TARGET_FILE:qvac_grid_dflash_tokenizer_probe>)
set_tests_properties(qvac_grid_dflash_tokenizer_differential PROPERTIES
  LABELS "cpu;runtime;speculative;upstream" SKIP_RETURN_CODE 77 TIMEOUT 120)
qvac_grid_test(qvac_grid_tokenizer_bpe_probe runtime/tokenizer_bpe_probe.cpp LINK qvac_grid_tokenizer)
add_test(NAME qvac_grid_tokenizer_bpe_differential COMMAND ${Python3_EXECUTABLE}
  "${S}/tests/runtime/tokenizer_bpe_differential.py" $<TARGET_FILE:qvac_grid_tokenizer_bpe_probe>)
set_tests_properties(qvac_grid_tokenizer_bpe_differential PROPERTIES
  LABELS "cpu;runtime;upstream" SKIP_RETURN_CODE 77 TIMEOUT 3000)
qvac_grid_test(qvac_grid_dflash_server_args_probe runtime/dflash_server_args_probe.cpp LINK qvac_grid_managers)
target_sources(qvac_grid_dflash_server_args_probe PRIVATE "${S}/src/managers/server_args_wire.cpp"
  "${S}/src/entrypoints/server_args.cpp" "${S}/src/entrypoints/arg_groups/hicache_hook.cpp"
  "${S}/src/model_executor/decode_graph_schedule.cpp"
  "${S}/src/layers/engram_config.cpp")
add_test(NAME qvac_grid_dflash_cli_resolution_differential COMMAND ${Python3_EXECUTABLE}
  "${S}/tests/runtime/dflash_cli_resolution_differential.py" $<TARGET_FILE:qvac_grid_dflash_server_args_probe>)
set_tests_properties(qvac_grid_dflash_cli_resolution_differential PROPERTIES
  LABELS "cpu;runtime;speculative;upstream" SKIP_RETURN_CODE 77 TIMEOUT 120)
add_test(NAME qvac_grid_dflash_server_args_differential COMMAND ${Python3_EXECUTABLE}
  "${S}/tests/runtime/dflash_server_args_differential.py" $<TARGET_FILE:qvac_grid_dflash_server_args_probe>)
set_tests_properties(qvac_grid_dflash_server_args_differential PROPERTIES
  LABELS "cpu;runtime;speculative;upstream" SKIP_RETURN_CODE 77 TIMEOUT 90)
add_test(NAME qvac_grid_speculative_server_args_differential COMMAND ${Python3_EXECUTABLE}
  "${S}/tests/runtime/dflash_server_args_differential.py" $<TARGET_FILE:qvac_grid_dflash_server_args_probe> --common)
set_tests_properties(qvac_grid_speculative_server_args_differential PROPERTIES
  LABELS "cpu;runtime;speculative;upstream" SKIP_RETURN_CODE 77 TIMEOUT 90)
add_test(NAME qvac_grid_dflash_ring_admission_differential COMMAND ${Python3_EXECUTABLE}
  "${S}/tests/runtime/dflash_ring_admission_differential.py" $<TARGET_FILE:qvac_grid_dflash_server_args_probe>)
set_tests_properties(qvac_grid_dflash_ring_admission_differential PROPERTIES
  LABELS "cpu;runtime;speculative;upstream" SKIP_RETURN_CODE 77 TIMEOUT 90)
add_test(NAME qvac_grid_dflash_draft_kv_dtype_differential COMMAND ${Python3_EXECUTABLE}
  "${S}/tests/runtime/dflash_draft_kv_dtype_differential.py" $<TARGET_FILE:qvac_grid_dflash_server_args_probe>)
set_tests_properties(qvac_grid_dflash_draft_kv_dtype_differential PROPERTIES
  LABELS "cpu;runtime;speculative;upstream" SKIP_RETURN_CODE 77 TIMEOUT 90)
add_test(NAME qvac_grid_dflash_config_differential COMMAND ${Python3_EXECUTABLE}
  "${S}/tests/runtime/dflash_config_differential.py" $<TARGET_FILE:qvac_grid_dflash_config_probe>)
set_tests_properties(qvac_grid_dflash_config_differential PROPERTIES
  LABELS "cpu;runtime;speculative;upstream" SKIP_RETURN_CODE 77 TIMEOUT 90)
add_test(NAME qvac_grid_dflash_aux_hidden_differential COMMAND ${Python3_EXECUTABLE}
  "${S}/tests/runtime/dflash_aux_hidden_differential.py" $<TARGET_FILE:qvac_grid_dflash_config_probe>)
set_tests_properties(qvac_grid_dflash_aux_hidden_differential PROPERTIES
  LABELS "cpu;runtime;speculative;upstream" SKIP_RETURN_CODE 77 TIMEOUT 90)

qvac_grid_test(qvac_grid_hicache_args_replay runtime/hicache_args_replay.cpp LINK ${R})
add_test(NAME qvac_grid_hicache_args_target COMMAND ${Python3_EXECUTABLE}
  "${S}/tests/runtime/hicache_args_differential.py" $<TARGET_FILE:qvac_grid_hicache_args_replay>)
set_tests_properties(qvac_grid_hicache_args_target PROPERTIES
  LABELS "cpu;runtime;hicache;upstream" SKIP_RETURN_CODE 77 TIMEOUT 120)

qvac_grid_test(qvac_grid_host_backing_smoke runtime/host_backing_smoke.cpp LINK qvac_grid_host_backing)
add_test(NAME qvac_grid_host_backing_smoke COMMAND qvac_grid_host_backing_smoke)
set_tests_properties(qvac_grid_host_backing_smoke PROPERTIES LABELS "cpu;memory;hicache" TIMEOUT 30)
qvac_grid_test(qvac_grid_host_backing_replay runtime/host_backing_replay.cpp LINK qvac_grid_host_backing)
add_test(NAME qvac_grid_host_backing_target COMMAND ${Python3_EXECUTABLE}
  "${S}/tests/runtime/host_backing_differential.py" $<TARGET_FILE:qvac_grid_host_backing_replay>)
set_tests_properties(qvac_grid_host_backing_target PROPERTIES
  LABELS "cpu;memory;hicache;upstream" SKIP_RETURN_CODE 77 TIMEOUT 180)

qvac_grid_test(qvac_grid_host_memory_budget_smoke runtime/host_memory_budget_smoke.cpp LINK qvac_grid_host_backing)
qvac_grid_test(qvac_grid_hicache_auto_size_smoke runtime/hicache_auto_size_smoke.cpp LINK qvac_grid_host_backing)
add_test(NAME qvac_grid_hicache_auto_size_smoke COMMAND qvac_grid_hicache_auto_size_smoke)
set_tests_properties(qvac_grid_hicache_auto_size_smoke PROPERTIES LABELS "cpu;memory;hicache" TIMEOUT 30)
qvac_grid_test(qvac_grid_hicache_auto_size_replay runtime/hicache_auto_size_replay.cpp LINK qvac_grid_host_backing)
add_test(NAME qvac_grid_hicache_auto_size_target COMMAND ${Python3_EXECUTABLE}
  "${S}/tests/runtime/hicache_auto_size_differential.py" $<TARGET_FILE:qvac_grid_hicache_auto_size_replay>)
set_tests_properties(qvac_grid_hicache_auto_size_target PROPERTIES
  LABELS "cpu;memory;hicache;upstream" SKIP_RETURN_CODE 77 TIMEOUT 120)
add_test(NAME qvac_grid_host_memory_target COMMAND ${Python3_EXECUTABLE}
  "${S}/tests/runtime/host_memory_differential.py" $<TARGET_FILE:qvac_grid_hicache_auto_size_replay>)
set_tests_properties(qvac_grid_host_memory_target PROPERTIES
  LABELS "cpu;memory;hicache;upstream" SKIP_RETURN_CODE 77 TIMEOUT 120)
add_test(NAME qvac_grid_host_memory_budget_smoke COMMAND qvac_grid_host_memory_budget_smoke)
set_tests_properties(qvac_grid_host_memory_budget_smoke PROPERTIES LABELS "cpu;memory;hicache" TIMEOUT 30)
qvac_grid_test(qvac_grid_host_memory_budget_replay runtime/host_memory_budget_replay.cpp LINK qvac_grid_host_backing)
add_test(NAME qvac_grid_host_memory_budget_target COMMAND ${Python3_EXECUTABLE}
  "${S}/tests/runtime/host_memory_budget_differential.py" $<TARGET_FILE:qvac_grid_host_memory_budget_replay>)
set_tests_properties(qvac_grid_host_memory_budget_target PROPERTIES
  LABELS "cpu;memory;hicache;upstream" SKIP_RETURN_CODE 77 TIMEOUT 60)

qvac_grid_test(qvac_grid_host_pool_smoke runtime/host_pool_smoke.cpp LINK qvac_grid_host_backing)
add_test(NAME qvac_grid_host_pool_smoke COMMAND qvac_grid_host_pool_smoke)
set_tests_properties(qvac_grid_host_pool_smoke PROPERTIES LABELS "cpu;memory;hicache" TIMEOUT 30)
qvac_grid_test(qvac_grid_host_pool_replay runtime/host_pool_replay.cpp LINK qvac_grid_host_backing)
add_test(NAME qvac_grid_host_pool_target COMMAND ${Python3_EXECUTABLE}
  "${S}/tests/runtime/host_pool_differential.py" $<TARGET_FILE:qvac_grid_host_pool_replay>)
set_tests_properties(qvac_grid_host_pool_target PROPERTIES
  LABELS "cpu;memory;hicache;upstream" SKIP_RETURN_CODE 77 TIMEOUT 180)

qvac_grid_test(qvac_grid_cache_controller_smoke runtime/cache_controller_smoke.cpp LINK qvac_grid_cache_controller)
add_test(NAME qvac_grid_cache_controller_smoke COMMAND qvac_grid_cache_controller_smoke)
set_tests_properties(qvac_grid_cache_controller_smoke PROPERTIES LABELS "cpu;memory;hicache" TIMEOUT 30)
qvac_grid_test(qvac_grid_cache_controller_replay runtime/cache_controller_replay.cpp LINK qvac_grid_cache_controller)
add_test(NAME qvac_grid_cache_controller_target COMMAND ${Python3_EXECUTABLE}
  "${S}/tests/runtime/cache_controller_differential.py" $<TARGET_FILE:qvac_grid_cache_controller_replay>)
set_tests_properties(qvac_grid_cache_controller_target PROPERTIES
  LABELS "cpu;memory;hicache;upstream" SKIP_RETURN_CODE 77 TIMEOUT 180)

qvac_grid_test(qvac_grid_host_payload_smoke runtime/host_payload_smoke.cpp LINK qvac_grid_host_pool_payload)
qvac_grid_test(qvac_grid_host_construction_replay runtime/host_construction_replay.cpp LINK qvac_grid_host_pool_payload)
qvac_grid_test(qvac_grid_host_construction_smoke runtime/host_construction_smoke.cpp LINK qvac_grid_host_pool_payload)
add_test(NAME qvac_grid_host_construction_smoke COMMAND qvac_grid_host_construction_smoke)
set_tests_properties(qvac_grid_host_construction_smoke PROPERTIES LABELS "cpu;memory;hicache" TIMEOUT 60)
add_test(NAME qvac_grid_host_construction_target COMMAND ${Python3_EXECUTABLE}
  "${S}/tests/runtime/host_construction_differential.py" $<TARGET_FILE:qvac_grid_host_construction_replay>)
set_tests_properties(qvac_grid_host_construction_target PROPERTIES
  LABELS "cpu;memory;hicache;upstream" SKIP_RETURN_CODE 77 TIMEOUT 120)
qvac_grid_test(qvac_grid_host_registration_replay runtime/host_registration_replay.cpp LINK qvac_grid_host_backing)
add_test(NAME qvac_grid_host_registration_target COMMAND ${Python3_EXECUTABLE}
  "${S}/tests/runtime/host_registration_differential.py" $<TARGET_FILE:qvac_grid_host_registration_replay>)
set_tests_properties(qvac_grid_host_registration_target PROPERTIES LABELS "cpu;memory;hicache;upstream" SKIP_RETURN_CODE 77 TIMEOUT 90)
qvac_grid_test(qvac_grid_host_allocator_cuda runtime/host_allocator_cuda.cpp LINK qvac_grid_l2_transfer)
add_test(NAME qvac_grid_host_allocator_cpu COMMAND qvac_grid_host_allocator_cuda --cpu)
set_tests_properties(qvac_grid_host_allocator_cpu PROPERTIES LABELS "cpu;memory;hicache" SKIP_RETURN_CODE 77 TIMEOUT 60)
add_test(NAME qvac_grid_host_allocator_cuda COMMAND qvac_grid_host_allocator_cuda)
set_tests_properties(qvac_grid_host_allocator_cuda PROPERTIES LABELS "gpu;memory;hicache" SKIP_RETURN_CODE 77 TIMEOUT 60)
qvac_grid_test(qvac_grid_l2_transfer_cuda runtime/l2_transfer_cuda.cpp LINK qvac_grid_l2_transfer)
qvac_grid_test(qvac_grid_host_transfer_cuda runtime/host_transfer_cuda.cpp LINK qvac_grid_libtorch_runtime qvac_grid_l2_transfer ${CMAKE_DL_LIBS})
qvac_grid_test(qvac_grid_hybrid_pool_stack_cuda runtime/hybrid_pool_stack_cuda.cpp LINK qvac_grid_l2_transfer ${CMAKE_DL_LIBS})
add_test(NAME qvac_grid_hybrid_pool_stack_target COMMAND ${Python3_EXECUTABLE}
  "${S}/tests/runtime/hybrid_pool_stack_differential.py" $<TARGET_FILE:qvac_grid_hybrid_pool_stack_cuda>)
set_tests_properties(qvac_grid_hybrid_pool_stack_target PROPERTIES LABELS "gpu;memory;hicache;upstream" SKIP_RETURN_CODE 77 TIMEOUT 300)
add_test(NAME qvac_grid_host_transfer_cuda COMMAND ${Python3_EXECUTABLE}
  "${S}/tests/runtime/host_transfer_differential.py" $<TARGET_FILE:qvac_grid_host_transfer_cuda> --native-only)
set_tests_properties(qvac_grid_host_transfer_cuda PROPERTIES LABELS "gpu;memory;hicache" SKIP_RETURN_CODE 77 TIMEOUT 300)
add_test(NAME qvac_grid_host_transfer_target COMMAND ${Python3_EXECUTABLE}
  "${S}/tests/runtime/host_transfer_differential.py" $<TARGET_FILE:qvac_grid_host_transfer_cuda>)
set_tests_properties(qvac_grid_host_transfer_target PROPERTIES LABELS "gpu;memory;hicache;upstream" SKIP_RETURN_CODE 77 TIMEOUT 300)
add_test(NAME qvac_grid_mla_index_direct_transfer_target COMMAND ${Python3_EXECUTABLE}
  "${S}/tests/runtime/host_transfer_differential.py" $<TARGET_FILE:qvac_grid_host_transfer_cuda> --mla-index-direct)
set_tests_properties(qvac_grid_mla_index_direct_transfer_target PROPERTIES LABELS "gpu;memory;hicache;upstream" SKIP_RETURN_CODE 77 TIMEOUT 600)
add_test(NAME qvac_grid_mla_index_c10_transfer_target COMMAND ${Python3_EXECUTABLE}
  "${S}/tests/runtime/host_transfer_differential.py" $<TARGET_FILE:qvac_grid_host_transfer_cuda> --mla-index-c10-kernel)
set_tests_properties(qvac_grid_mla_index_c10_transfer_target PROPERTIES LABELS "gpu;memory;hicache;upstream" SKIP_RETURN_CODE 77 TIMEOUT 600)
add_test(NAME qvac_grid_mla_index_resolved_transfer_target COMMAND ${Python3_EXECUTABLE}
  "${S}/tests/runtime/host_transfer_differential.py" $<TARGET_FILE:qvac_grid_host_transfer_cuda> --mla-index-resolved-kernel)
set_tests_properties(qvac_grid_mla_index_resolved_transfer_target PROPERTIES LABELS "gpu;memory;hicache;upstream" SKIP_RETURN_CODE 77 TIMEOUT 900)
add_test(NAME qvac_grid_mla_page_unified_transfer_target COMMAND ${Python3_EXECUTABLE}
  "${S}/tests/runtime/host_transfer_differential.py" $<TARGET_FILE:qvac_grid_host_transfer_cuda> --mla-page-unified)
set_tests_properties(qvac_grid_mla_page_unified_transfer_target PROPERTIES LABELS "gpu;memory;hicache;upstream" SKIP_RETURN_CODE 77 TIMEOUT 900)
add_test(NAME qvac_grid_mha_c10_transfer_target COMMAND ${Python3_EXECUTABLE}
  "${S}/tests/runtime/host_transfer_differential.py" $<TARGET_FILE:qvac_grid_host_transfer_cuda> --mha-c10-kernel)
set_tests_properties(qvac_grid_mha_c10_transfer_target PROPERTIES LABELS "gpu;memory;hicache;upstream" SKIP_RETURN_CODE 77 TIMEOUT 600)
add_test(NAME qvac_grid_mha_resolved_transfer_target COMMAND ${Python3_EXECUTABLE}
  "${S}/tests/runtime/host_transfer_differential.py" $<TARGET_FILE:qvac_grid_host_transfer_cuda> --mha-resolved-kernel)
set_tests_properties(qvac_grid_mha_resolved_transfer_target PROPERTIES LABELS "gpu;memory;hicache;upstream" SKIP_RETURN_CODE 77 TIMEOUT 900)
add_test(NAME qvac_grid_mha_page_unified_transfer_target COMMAND ${Python3_EXECUTABLE}
  "${S}/tests/runtime/host_transfer_differential.py" $<TARGET_FILE:qvac_grid_host_transfer_cuda> --mha-page-unified)
set_tests_properties(qvac_grid_mha_page_unified_transfer_target PROPERTIES LABELS "gpu;memory;hicache;upstream" SKIP_RETURN_CODE 77 TIMEOUT 900)
add_test(NAME qvac_grid_mamba_kernel_transfer_target COMMAND ${Python3_EXECUTABLE}
  "${S}/tests/runtime/host_transfer_differential.py" $<TARGET_FILE:qvac_grid_host_transfer_cuda> --mamba-kernel)
set_tests_properties(qvac_grid_mamba_kernel_transfer_target PROPERTIES LABELS "gpu;memory;hicache;upstream" SKIP_RETURN_CODE 77 TIMEOUT 600)
add_test(NAME qvac_grid_l2_transfer_cuda COMMAND qvac_grid_l2_transfer_cuda --smoke)
set_tests_properties(qvac_grid_l2_transfer_cuda PROPERTIES LABELS "gpu;memory;hicache" SKIP_RETURN_CODE 77 TIMEOUT 120)
add_test(NAME qvac_grid_l2_transfer_target COMMAND ${Python3_EXECUTABLE}
  "${S}/tests/runtime/l2_transfer_differential.py" $<TARGET_FILE:qvac_grid_l2_transfer_cuda>)
set_tests_properties(qvac_grid_l2_transfer_target PROPERTIES LABELS "gpu;memory;hicache;upstream" SKIP_RETURN_CODE 77 TIMEOUT 300)
qvac_grid_test(qvac_grid_hicache_storage_smoke runtime/hicache_storage_smoke.cpp
  LINK qvac_grid_hicache_storage qvac_grid_host_pool_payload)
add_test(NAME qvac_grid_hicache_storage_smoke COMMAND qvac_grid_hicache_storage_smoke)
set_tests_properties(qvac_grid_hicache_storage_smoke PROPERTIES
  LABELS "cpu;memory;hicache" SKIP_RETURN_CODE 77 TIMEOUT 60)
qvac_grid_test(qvac_grid_hicache_controller_storage_smoke runtime/hicache_controller_storage_smoke.cpp LINK ${R})
add_test(NAME qvac_grid_hicache_controller_storage_smoke COMMAND qvac_grid_hicache_controller_storage_smoke)
set_tests_properties(qvac_grid_hicache_controller_storage_smoke PROPERTIES
  LABELS "cpu;memory;hicache;ipc" TIMEOUT 120 SKIP_RETURN_CODE 77)
qvac_grid_test(qvac_grid_hicache_storage_replay runtime/hicache_storage_replay.cpp LINK qvac_grid_hicache_storage)
add_test(NAME qvac_grid_hicache_storage_target COMMAND ${Python3_EXECUTABLE}
  "${S}/tests/runtime/hicache_storage_differential.py" $<TARGET_FILE:qvac_grid_hicache_storage_replay>)
set_tests_properties(qvac_grid_hicache_storage_target PROPERTIES
  LABELS "cpu;memory;hicache;upstream" SKIP_RETURN_CODE 77 TIMEOUT 600)
add_test(NAME qvac_grid_host_payload_smoke COMMAND qvac_grid_host_payload_smoke)
set_tests_properties(qvac_grid_host_payload_smoke PROPERTIES LABELS "cpu;memory;hicache" TIMEOUT 60)
qvac_grid_test(qvac_grid_host_payload_replay runtime/host_payload_replay.cpp LINK qvac_grid_host_pool_payload)
qvac_grid_test(qvac_grid_device_pool_info_replay runtime/device_pool_info_replay.cpp LINK qvac_grid_host_pool_payload)
add_test(NAME qvac_grid_device_pool_info_target COMMAND ${Python3_EXECUTABLE}
  "${S}/tests/runtime/device_pool_info_differential.py" $<TARGET_FILE:qvac_grid_device_pool_info_replay>)
set_tests_properties(qvac_grid_device_pool_info_target PROPERTIES
  LABELS "cpu;memory;hicache;upstream" SKIP_RETURN_CODE 77 TIMEOUT 120)
add_test(NAME qvac_grid_host_payload_target COMMAND ${Python3_EXECUTABLE}
  "${S}/tests/runtime/host_payload_differential.py" $<TARGET_FILE:qvac_grid_host_payload_replay>)
set_tests_properties(qvac_grid_host_payload_target PROPERTIES
  LABELS "cpu;memory;hicache;upstream" SKIP_RETURN_CODE 77 TIMEOUT 180)

qvac_grid_test(qvac_grid_boxed_operator_smoke kernels/boxed_operator_smoke.cpp LINK ${R})
add_test(NAME qvac_grid_boxed_operator_smoke COMMAND qvac_grid_boxed_operator_smoke)
set_tests_properties(qvac_grid_boxed_operator_smoke PROPERTIES LABELS "cpu;kernels;abi")
add_test(NAME qvac_grid_deep_gemm_release_abi COMMAND ${Python3_EXECUTABLE}
  "${PROJECT_SOURCE_DIR}/tests/kernels/deep_gemm_release_abi_test.py")
set_tests_properties(qvac_grid_deep_gemm_release_abi PROPERTIES LABELS "cpu;kernels;abi")

add_test(NAME qvac_grid_target_kernel_profile COMMAND ${Python3_EXECUTABLE}
  "${PROJECT_SOURCE_DIR}/tests/kernels/target_profile_test.py")
set_tests_properties(qvac_grid_target_kernel_profile PROPERTIES LABELS "cpu;kernels;build")
add_test(NAME qvac_grid_reference_identity COMMAND ${Python3_EXECUTABLE}
  "${PROJECT_SOURCE_DIR}/tools/refactor_gate/test_reference_identity.py")
set_tests_properties(qvac_grid_reference_identity PROPERTIES LABELS "cpu;gate;reference")
add_test(NAME qvac_grid_stage_reference_data COMMAND ${Python3_EXECUTABLE}
  "${PROJECT_SOURCE_DIR}/tests/kernels/stage_reference_data_test.py")
set_tests_properties(qvac_grid_stage_reference_data PROPERTIES LABELS "cpu;kernels;reference")
add_test(NAME qvac_grid_engram_metadata_recording COMMAND ${Python3_EXECUTABLE}
  "${PROJECT_SOURCE_DIR}/tests/kernels/engram_metadata_recording_test.py")
set_tests_properties(qvac_grid_engram_metadata_recording PROPERTIES
  LABELS "cpu;kernels;reference;deepseek" SKIP_RETURN_CODE 77)

qvac_grid_test(qvac_grid_kv_cache_dtype_smoke runtime/kv_cache_dtype_smoke.cpp LINK ${R})
add_test(NAME qvac_grid_kv_cache_dtype_smoke COMMAND qvac_grid_kv_cache_dtype_smoke)
set_tests_properties(qvac_grid_kv_cache_dtype_smoke PROPERTIES LABELS "cpu;runtime;speculative")

qvac_grid_test(qvac_grid_server_environment_smoke runtime/server_environment_smoke.cpp INCLUDES "${S}/include")
add_test(NAME qvac_grid_server_environment_smoke COMMAND qvac_grid_server_environment_smoke)
set_tests_properties(qvac_grid_server_environment_smoke PROPERTIES LABELS "cpu;runtime;distributed")

qvac_grid_test(qvac_grid_gemma_norm_weights_smoke layers/gemma_norm_weights_smoke.cpp LINK ${R})
add_test(NAME qvac_grid_gemma_norm_weights_smoke COMMAND qvac_grid_gemma_norm_weights_smoke)
set_tests_properties(qvac_grid_gemma_norm_weights_smoke PROPERTIES LABELS "cpu;layers;memory")

qvac_grid_test(qvac_grid_spec_worker_factory_smoke runtime/spec_worker_factory_smoke.cpp LINK ${R})
add_test(NAME qvac_grid_spec_worker_factory_smoke COMMAND qvac_grid_spec_worker_factory_smoke)
set_tests_properties(qvac_grid_spec_worker_factory_smoke PROPERTIES LABELS "cpu;runtime;speculative")


# Fault injection is linked only into this Linux test worker. Installed rank
# workers and servers retain their unmodified production runtime.
if(QVAC_GRID_ENABLE_QSA_AOT AND CMAKE_SYSTEM_NAME STREQUAL "Linux")
  qvac_grid_test(qvac_grid_speculative_retraction_replay runtime/speculative_retraction_replay.cpp LINK ${R})
  foreach(symbol IN ITEMS
      _ZN9qvac_grid17HybridPrefixCache21check_decode_capacityEl
      _ZN9qvac_grid17HybridPrefixCache7releaseERNS_18HybridCacheRequestERKSt6vectorIlSaIlEEbb)
    target_link_options(qvac_grid_speculative_retraction_replay PRIVATE "LINKER:--wrap=${symbol}")
  endforeach()
  qvac_grid_test(qvac_grid_retraction_fixture_worker "${S}/src/entrypoints/rank_worker.cpp"
    LINK ${R} QSA)
  target_sources(qvac_grid_retraction_fixture_worker PRIVATE runtime/retraction_fault_fixture.cpp)
  foreach(symbol IN ITEMS
      _ZN9qvac_grid17HybridPrefixCache21check_decode_capacityEl
      _ZN9qvac_grid17HybridPrefixCache7releaseERNS_18HybridCacheRequestERKSt6vectorIlSaIlEEbb
      _ZN9qvac_grid17HybridPrefixCache5admitERNS_18HybridCacheRequestE
      _ZNK9qvac_grid14DeepseekAotOps18markov_sample_stepERKNS0_20MarkovSampleStepArgsE
      _ZN9qvac_grid7Sampler7uniformEN3c108ArrayRefIlEE)
    target_link_options(qvac_grid_retraction_fixture_worker PRIVATE "LINKER:--wrap=${symbol}")
  endforeach()
endif()

qvac_grid_test(qvac_grid_multimodal_processor_probe multimodal/processor_probe.cpp
  LINK qvac_grid_image_processor qvac_grid_http_frontend
  INCLUDES "${S}/src/entrypoints/openai")
qvac_grid_test(qvac_grid_video_decoder_probe multimodal/video_decoder_probe.cpp LINK qvac_grid_image_processor)
qvac_grid_test(qvac_grid_video_processor_probe multimodal/video_processor_probe.cpp LINK qvac_grid_image_processor)
qvac_grid_test(qvac_grid_video_serving_probe multimodal/video_serving_probe.cpp LINK qvac_grid_image_processor ${R})
add_test(NAME qvac_grid_video_serving_differential COMMAND ${Python3_EXECUTABLE}
  "${PROJECT_SOURCE_DIR}/tests/multimodal/video_serving_differential.py"
  $<TARGET_FILE:qvac_grid_video_serving_probe>)
set_tests_properties(qvac_grid_video_serving_differential PROPERTIES
  LABELS "cpu;multimodal;video;upstream" SKIP_RETURN_CODE 77 TIMEOUT 600)
add_test(NAME qvac_grid_video_serving_gpu_differential COMMAND ${Python3_EXECUTABLE}
  "${PROJECT_SOURCE_DIR}/tests/multimodal/video_serving_differential.py"
  $<TARGET_FILE:qvac_grid_video_serving_probe> cuda:0)
set_tests_properties(qvac_grid_video_serving_gpu_differential PROPERTIES
  LABELS "gpu;multimodal;video;upstream" SKIP_RETURN_CODE 77 TIMEOUT 600)
add_test(NAME qvac_grid_video_http_lifecycle COMMAND ${Python3_EXECUTABLE}
  "${PROJECT_SOURCE_DIR}/tests/multimodal/video_http_lifecycle.py")
set_tests_properties(qvac_grid_video_http_lifecycle PROPERTIES
  LABELS "gpu;multimodal;video;upstream;http" SKIP_RETURN_CODE 77 TIMEOUT 1800)
qvac_grid_test(qvac_grid_video_prompt_probe multimodal/video_prompt_probe.cpp LINK qvac_grid_image_processor)
add_test(NAME qvac_grid_video_prompt_differential COMMAND ${Python3_EXECUTABLE}
  "${PROJECT_SOURCE_DIR}/tests/multimodal/video_prompt_differential.py"
  $<TARGET_FILE:qvac_grid_video_prompt_probe>)
set_tests_properties(qvac_grid_video_prompt_differential PROPERTIES
  LABELS "cpu;multimodal;video;upstream" SKIP_RETURN_CODE 77 TIMEOUT 300)
if(TARGET qvac_grid_torchcodec_ops)
  add_dependencies(qvac_grid_video_decoder_probe qvac_grid_torchcodec_ops)
  add_dependencies(qvac_grid_video_processor_probe qvac_grid_torchcodec_ops)
endif()
foreach(kind sampling decoder)
  add_test(NAME qvac_grid_video_${kind}_differential COMMAND ${Python3_EXECUTABLE}
    "${PROJECT_SOURCE_DIR}/tests/multimodal/video_${kind}_differential.py"
    $<TARGET_FILE:qvac_grid_video_decoder_probe>)
  set_tests_properties(qvac_grid_video_${kind}_differential PROPERTIES
    LABELS "cpu;multimodal;video;upstream" SKIP_RETURN_CODE 77 TIMEOUT 180)
endforeach()
add_test(NAME qvac_grid_video_processor_differential COMMAND ${Python3_EXECUTABLE}
  "${PROJECT_SOURCE_DIR}/tests/multimodal/video_processor_differential.py"
  $<TARGET_FILE:qvac_grid_video_processor_probe>)
set_tests_properties(qvac_grid_video_processor_differential PROPERTIES
  LABELS "cpu;multimodal;video;upstream" SKIP_RETURN_CODE 77 TIMEOUT 300)
qvac_grid_test(qvac_grid_multimodal_vision_replay multimodal/vision_replay.cpp LINK ${R} qvac_grid_image_processor)
qvac_grid_test(qvac_grid_vision_attention_options multimodal/vision_attention_options.cpp LINK ${R})
qvac_grid_test(qvac_grid_vision_flash4_attention multimodal/vision_flash4_attention.cpp LINK ${R})
qvac_grid_test(qvac_grid_vision_triton_attention multimodal/vision_triton_attention.cpp LINK ${R})
qvac_grid_test(qvac_grid_flashinfer_ragged_attention layers/flashinfer_ragged_attention.cpp LINK ${R})
qvac_grid_test(qvac_grid_vision_attention_backend multimodal/vision_attention_backend.cpp LINK ${R})
qvac_grid_test(qvac_grid_fused_norm_gate_selection layers/fused_norm_gate_selection.cpp LINK ${R})
qvac_grid_test(qvac_grid_deepseek_v41_vision_replay deepseek/deepseek_v41_vision_replay.cpp LINK ${R})
qvac_grid_test(qvac_grid_deepseek_v41_processor_replay deepseek/deepseek_v41_processor_replay.cpp
  LINK ${R} qvac_grid_image_processor)
qvac_grid_test(qvac_grid_deepseek_v41_image_chat_probe deepseek/deepseek_v41_image_chat_probe.cpp
  LINK qvac_grid_serving)
qvac_grid_test(qvac_grid_multimodal_embedding multimodal/embedding.cpp LINK ${R} qvac_grid_image_processor)
qvac_grid_test(qvac_grid_deepseek_v41_image_dspark_flow deepseek/deepseek_v41_image_dspark_flow.cpp LINK ${R} qvac_grid_serving)
qvac_grid_test(qvac_grid_deepseek_v41_causal_swa_metadata deepseek/deepseek_v41_causal_swa_metadata.cpp LINK ${R})
qvac_grid_test(qvac_grid_deepseek_v41_auxiliary_rows deepseek/deepseek_v41_auxiliary_rows.cpp LINK ${R})
qvac_grid_test(qvac_grid_deepseek_v41_late_layer_dp deepseek/deepseek_v41_late_layer_dp.cpp LINK ${R})
qvac_grid_test(qvac_grid_deepseek_model_kernel_replay deepseek/model_kernel_replay.cpp LINK ${R})
add_test(NAME qvac_grid_deepseek_model_kernel_differential COMMAND ${Python3_EXECUTABLE}
  ${CMAKE_CURRENT_SOURCE_DIR}/deepseek/model_kernel_differential.py $<TARGET_FILE:qvac_grid_deepseek_model_kernel_replay>)
set_tests_properties(qvac_grid_deepseek_model_kernel_differential PROPERTIES
  LABELS "gpu;deepseek;upstream;differential;cuda_graph;speculative" SKIP_RETURN_CODE 77 TIMEOUT 3600)
qvac_grid_test(qvac_grid_multimodal_processor_lifecycle multimodal/processor_lifecycle.cpp
  LINK qvac_grid_multimodal Threads::Threads)
qvac_grid_test(qvac_grid_multimodal_processor_cuda_pool multimodal/processor_cuda_pool.cpp
  LINK ${R} qvac_grid_image_processor)
qvac_grid_test(qvac_grid_image_normalization multimodal/image_normalization.cpp
  LINK ${R} qvac_grid_image_processor)
qvac_grid_test(qvac_grid_multimodal_ipc_smoke multimodal/ipc_smoke.cpp
  LINK qvac_grid_multimodal "${QVAC_GRID_ZMQ_LIBRARY}"
  INCLUDES "${S}/include" "${QVAC_GRID_MSGPACK_INCLUDE_DIR}" "${QVAC_GRID_ZMQ_INCLUDE_DIR}")
target_sources(qvac_grid_multimodal_ipc_smoke PRIVATE "${S}/src/scheduler/scheduler_ipc.cpp")
qvac_grid_test(qvac_grid_multimodal_shared_memory multimodal/shared_memory.cpp
  LINK qvac_grid_multimodal)

qvac_grid_test(qvac_grid_glm5_next_config_probe glm5_next/config_probe.cpp LINK qvac_grid_checkpoint)
qvac_grid_test(qvac_grid_glm5_next_processor_probe glm5_next/processor_probe.cpp
  LINK qvac_grid_image_processor qvac_grid_checkpoint)
qvac_grid_test(qvac_grid_glm5_next_serving_config_smoke glm5_next/serving_config_smoke.cpp LINK ${R} qvac_grid_serving)
qvac_grid_test(qvac_grid_glm5_next_shared_experts_probe glm5_next/shared_experts_probe.cpp LINK ${R})
add_test(NAME qvac_grid_glm5_next_shared_experts_differential COMMAND ${Python3_EXECUTABLE}
  ${CMAKE_CURRENT_SOURCE_DIR}/glm5_next/shared_experts_differential.py $<TARGET_FILE:qvac_grid_glm5_next_shared_experts_probe>)
set_tests_properties(qvac_grid_glm5_next_shared_experts_differential PROPERTIES
  LABELS "cpu;model;glm5_next;upstream;quantization" SKIP_RETURN_CODE 77 TIMEOUT 180)
qvac_grid_test(qvac_grid_glm5_next_lazy_buffer_defaults_smoke glm5_next/lazy_buffer_defaults_smoke.cpp LINK ${R})
add_test(NAME qvac_grid_glm5_next_lazy_buffer_defaults_smoke COMMAND qvac_grid_glm5_next_lazy_buffer_defaults_smoke)
set_tests_properties(qvac_grid_glm5_next_lazy_buffer_defaults_smoke PROPERTIES LABELS "cpu;model;glm5_next;defaults")
qvac_grid_test(qvac_grid_glm5_next_kda_fused_replay glm5_next/kda_fused_replay.cpp LINK ${R})
add_test(NAME qvac_grid_glm5_next_kda_fused_differential COMMAND ${Python3_EXECUTABLE}
  ${CMAKE_CURRENT_SOURCE_DIR}/glm5_next/kda_fused_differential.py $<TARGET_FILE:qvac_grid_glm5_next_kda_fused_replay>)
set_tests_properties(qvac_grid_glm5_next_kda_fused_differential PROPERTIES
  LABELS "gpu;model;glm5_next;attention;upstream" SKIP_RETURN_CODE 77 TIMEOUT 600)
qvac_grid_test(qvac_grid_glm5_next_chat_probe glm5_next/chat_probe.cpp
  OPT -O2 LINK qvac_grid_http_frontend ${R})
qvac_grid_test(qvac_grid_glm5_next_forward_metadata_smoke glm5_next/forward_metadata_smoke.cpp LINK ${R})
qvac_grid_test(qvac_grid_glm5_next_vision_weights_probe glm5_next/vision_weights_probe.cpp LINK ${R})
qvac_grid_test(qvac_grid_glm5_next_vision_replay glm5_next/vision_replay.cpp LINK ${R})
qvac_grid_test(qvac_grid_glm5_next_model_load_smoke glm5_next/model_load_smoke.cpp LINK ${R})
add_test(NAME qvac_grid_glm5_next_rank_failure
  COMMAND ${Python3_EXECUTABLE} -B ${CMAKE_CURRENT_SOURCE_DIR}/glm5_next/model_load_tp_test.py)
set_tests_properties(qvac_grid_glm5_next_rank_failure PROPERTIES
  LABELS "cpu;runtime;distributed;glm5_next" TIMEOUT 20)
qvac_grid_test(qvac_grid_glm5_next_target_verify_tp glm5_next/target_verify_tp.cpp LINK ${R})
qvac_grid_test(qvac_grid_glm5_next_nextn_tp glm5_next/nextn_tp.cpp LINK ${R})
qvac_grid_test(qvac_grid_glm5_next_eagle_worker_tp glm5_next/eagle_worker_tp.cpp LINK ${R})
qvac_grid_test(qvac_grid_glm5_next_mla_replay glm5_next/mla_replay.cpp LINK ${R})
qvac_grid_test(qvac_grid_kda_layer_replay glm5_next/kda_layer_replay.cpp LINK ${R})
qvac_grid_test(qvac_grid_kda_replay kernels/kda_replay.cpp LINK ${R})
qvac_grid_test(qvac_grid_nvfp4_cute_linear_replay kernels/nvfp4_cute_linear_replay.cpp LINK ${R})
qvac_grid_test(qvac_grid_hc_prenorm_replay kernels/hc_prenorm_replay.cpp LINK ${R})
qvac_grid_test(qvac_grid_hc_combine_norm_bitwise kernels/hc_combine_norm_bitwise.cpp LINK ${R})
qvac_grid_test(qvac_grid_route_permute_prepare_bitwise kernels/route_permute_prepare_bitwise.cpp LINK ${R})
qvac_grid_test(qvac_grid_mqa_logits_replay kernels/mqa_logits_replay.cpp LINK ${R})
qvac_grid_test(qvac_grid_bf16_gemm_replay kernels/bf16_gemm_replay.cpp LINK ${R})
qvac_grid_test(qvac_grid_nvfp4_quantizer_replay kernels/nvfp4_quantizer_replay.cpp LINK ${R})
qvac_grid_test(qvac_grid_nvfp4_trtllm_moe_replay kernels/nvfp4_trtllm_moe_replay.cpp LINK ${R})
qvac_grid_test(qvac_grid_flashinfer_sparse_mla_replay kernels/flashinfer_sparse_mla_replay.cpp LINK ${R})
qvac_grid_test(qvac_grid_trtllm_sparse_mla_replay kernels/trtllm_sparse_mla_replay.cpp LINK ${R})
qvac_grid_test(qvac_grid_dsa_trtllm_replay glm5_next/dsa_trtllm_replay.cpp LINK ${R})
qvac_grid_test(qvac_grid_dsa_trtllm_dense_replay glm5_next/dsa_trtllm_dense_replay.cpp LINK ${R})
qvac_grid_test(qvac_grid_flashinfer_kda_prefill_replay kernels/flashinfer_kda_prefill_replay.cpp LINK ${R})

qvac_grid_test(qvac_grid_kda_verify_replay glm5_next/kda_verify_replay.cpp LINK ${R})
qvac_grid_test(qvac_grid_kda_cutedsl_verify_smoke runtime/kda_cutedsl_verify_smoke.cpp LINK ${R})
qvac_grid_test(qvac_grid_glm5_next_kda_verify_layer_replay glm5_next/kda_verify_layer_replay.cpp LINK ${R})
qvac_grid_test(qvac_grid_kda_prefill_graph_replay glm5_next/kda_prefill_graph_replay.cpp LINK ${R})
qvac_grid_test(qvac_grid_planar_causal_conv_triton glm5_next/planar_causal_conv_triton.cpp LINK ${R})
qvac_grid_test(qvac_grid_kda_state_pool_smoke runtime/kda_state_pool_smoke.cpp LINK ${R})
qvac_grid_test(qvac_grid_mamba_track_states_smoke kernels/mamba_track_states_smoke.cpp LINK ${R})
qvac_grid_test(qvac_grid_glm5_next_weights_replay glm5_next/weights_replay.cpp LINK ${R})
qvac_grid_test(qvac_grid_glm5_next_nextn_weights_replay glm5_next/nextn_weights_replay.cpp LINK ${R})
qvac_grid_test(qvac_grid_glm5_next_nextn_boundary_replay glm5_next/nextn_boundary_replay.cpp LINK ${R})
qvac_grid_test(qvac_grid_glm5_next_nextn_moe_replay glm5_next/nextn_moe_replay.cpp LINK ${R})
qvac_grid_test(qvac_grid_glm5_next_nextn_shared_stream glm5_next/nextn_shared_stream.cpp LINK ${R})
qvac_grid_test(qvac_grid_glm5_next_nextn_expert_partition glm5_next/nextn_expert_partition.cpp LINK ${R})
qvac_grid_test(qvac_grid_glm5_next_nextn_quantization_smoke glm5_next/nextn_quantization_smoke.cpp LINK ${R})
add_test(NAME qvac_grid_glm5_next_nextn_quantization_smoke COMMAND qvac_grid_glm5_next_nextn_quantization_smoke)
set_tests_properties(qvac_grid_glm5_next_nextn_quantization_smoke PROPERTIES
  LABELS "gpu;model;glm5_next;speculative;quantization" SKIP_RETURN_CODE 77 TIMEOUT 180)
qvac_grid_test(qvac_grid_glm5_next_nextn_decoder_replay glm5_next/nextn_decoder_replay.cpp LINK ${R})
qvac_grid_test(qvac_grid_glm5_next_nextn_live_replay glm5_next/nextn_live_replay.cpp LINK ${R})
qvac_grid_test(qvac_grid_glm5_next_moe_replay glm5_next/moe_replay.cpp LINK ${R})
qvac_grid_test(qvac_grid_glm5_next_marlin_replay glm5_next/marlin_replay.cpp LINK ${R})
qvac_grid_test(qvac_grid_glm5_next_checkpoint_replay glm5_next/checkpoint_replay.cpp LINK ${R})
qvac_grid_test(qvac_grid_dsa_pool_replay glm5_next/dsa_pool_replay.cpp LINK ${R})
qvac_grid_test(qvac_grid_dsa_pool_kernels_replay glm5_next/dsa_pool_kernels_replay.cpp LINK ${R})
qvac_grid_test(qvac_grid_dsa_attention_replay glm5_next/dsa_attention_replay.cpp LINK ${R})
qvac_grid_test(qvac_grid_dsa_graph_lifecycle_replay glm5_next/dsa_graph_lifecycle_replay.cpp LINK ${R})
qvac_grid_test(qvac_grid_dsa_runner_pool_smoke glm5_next/dsa_runner_pool_smoke.cpp LINK ${R})
qvac_grid_test(qvac_grid_dsa_metadata_smoke runtime/dsa_metadata_smoke.cpp LINK ${R})
qvac_grid_test(qvac_grid_dsa_kpool_replay glm5_next/dsa_kpool_replay.cpp LINK ${R})
qvac_grid_test(qvac_grid_dsa_kpool_warmup_smoke runtime/dsa_kpool_warmup_smoke.cpp LINK ${R})
qvac_grid_test(qvac_grid_triton_serving_prewarm_smoke runtime/triton_serving_prewarm_smoke.cpp LINK ${R})
qvac_grid_test(qvac_grid_dsa_indexer_replay glm5_next/dsa_indexer_replay.cpp LINK ${R})
qvac_grid_test(qvac_grid_dsa_v32_kernels glm5_next/dsa_v32_kernels_test.cpp LINK ${R})
qvac_grid_test(qvac_grid_dsa_mqa_replay glm5_next/dsa_mqa_replay.cpp LINK ${R})
qvac_grid_test(qvac_grid_dsa_mqa_schedule_replay glm5_next/dsa_mqa_schedule_replay.cpp LINK ${R})
qvac_grid_test(qvac_grid_dsa_projection_replay glm5_next/dsa_projection_replay.cpp LINK ${R})
qvac_grid_test(qvac_grid_dsa_indexer_forward_replay glm5_next/dsa_indexer_forward_replay.cpp LINK ${R})
qvac_grid_test(qvac_grid_dsa_dense_replay glm5_next/dsa_dense_replay.cpp LINK ${R})

qvac_grid_test(qvac_grid_worker_exit_status_smoke runtime/worker_exit_status_smoke.cpp
  INCLUDES "${S}/src/managers")

qvac_grid_test(qvac_grid_qsa_decode_schedule_smoke kernels/qsa_decode_schedule_smoke.cpp
  INCLUDES "${S}/include")

# ServerArgs parser and rank serialization require no CUDA, LibTorch or model.
qvac_grid_test(qvac_grid_server_args_probe runtime/server_args_probe.cpp INCLUDES "${S}/include")
add_test(NAME qvac_grid_dflash_cli_differential COMMAND ${Python3_EXECUTABLE}
  "${S}/tests/runtime/dflash_cli_differential.py" $<TARGET_FILE:qvac_grid_server_args_probe>)
set_tests_properties(qvac_grid_dflash_cli_differential PROPERTIES
  LABELS "cpu;runtime;speculative;upstream" SKIP_RETURN_CODE 77 TIMEOUT 120)
target_sources(qvac_grid_server_args_probe PRIVATE
  "${S}/src/entrypoints/server_args.cpp" "${S}/src/entrypoints/arg_groups/hicache_hook.cpp" "${S}/src/managers/server_args_wire.cpp"
  "${S}/src/model_executor/decode_graph_schedule.cpp"
  "${S}/src/layers/engram_config.cpp" "${S}/src/speculative/ngram_config.cpp")

add_test(NAME qvac_grid_hicache_cli_target COMMAND ${Python3_EXECUTABLE}
  "${S}/tests/runtime/hicache_cli_differential.py" $<TARGET_FILE:qvac_grid_server_args_probe>)
set_tests_properties(qvac_grid_hicache_cli_target PROPERTIES
  LABELS "cpu;runtime;hicache;upstream" SKIP_RETURN_CODE 77 TIMEOUT 120)
qvac_grid_test(qvac_grid_ngram_args_probe runtime/ngram_args_probe.cpp INCLUDES "${S}/include")
target_sources(qvac_grid_ngram_args_probe PRIVATE
  "${S}/src/entrypoints/server_args.cpp" "${S}/src/entrypoints/arg_groups/hicache_hook.cpp" "${S}/src/managers/server_args_wire.cpp"
  "${S}/src/model_executor/decode_graph_schedule.cpp" "${S}/src/layers/engram_config.cpp"
  "${S}/src/speculative/ngram_config.cpp")
add_test(NAME qvac_grid_ngram_args_lifecycle COMMAND ${Python3_EXECUTABLE}
  "${S}/tests/runtime/ngram_args_differential.py" $<TARGET_FILE:qvac_grid_ngram_args_probe> --native-only)
set_tests_properties(qvac_grid_ngram_args_lifecycle PROPERTIES LABELS "cpu;runtime;speculative" TIMEOUT 60)
add_test(NAME qvac_grid_ngram_args_differential COMMAND ${Python3_EXECUTABLE}
  "${S}/tests/runtime/ngram_args_differential.py" $<TARGET_FILE:qvac_grid_ngram_args_probe>)
set_tests_properties(qvac_grid_ngram_args_differential PROPERTIES
  LABELS "cpu;runtime;speculative;upstream;differential" SKIP_RETURN_CODE 77 TIMEOUT 180)

qvac_grid_test(qvac_grid_model_defaults_smoke runtime/model_defaults_smoke.cpp INCLUDES "${S}/include"
  DEFINES QVAC_GRID_MODEL_DEFAULTS_DIR="${S}/configs/model_defaults")
target_sources(qvac_grid_model_defaults_smoke PRIVATE
  "${S}/src/entrypoints/model_defaults.cpp" "${S}/src/entrypoints/server_args.cpp"
  "${S}/src/entrypoints/arg_groups/hicache_hook.cpp"
  "${S}/src/managers/server_args_wire.cpp" "${S}/src/model_executor/decode_graph_schedule.cpp"
  "${S}/src/layers/engram_config.cpp" "${S}/src/speculative/ngram_config.cpp"
  "${S}/src/speculative/adaptive_spec_params.cpp")

qvac_grid_test(qvac_grid_model_defaults_resolution_smoke runtime/model_defaults_resolution_smoke.cpp LINK ${R})
qvac_grid_test(qvac_grid_ngram_resolution_smoke runtime/ngram_resolution_smoke.cpp LINK ${R})
add_test(NAME qvac_grid_ngram_resolution_smoke COMMAND qvac_grid_ngram_resolution_smoke)
set_tests_properties(qvac_grid_ngram_resolution_smoke PROPERTIES LABELS "cpu;runtime;speculative" TIMEOUT 60)
add_test(NAME qvac_grid_ngram_serving_http
  COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/runtime/ngram_serving_http.py)
set_tests_properties(qvac_grid_ngram_serving_http PROPERTIES
  LABELS "gpu;runtime;speculative;http;upstream;differential" SKIP_RETURN_CODE 77 TIMEOUT 3600)

# Runtime: configuration, registry, scheduling, caches, IPC, HTTP, collectives.
qvac_grid_test(qvac_grid_scheduler_options_probe runtime/scheduler_options_probe.cpp LINK ${R})
qvac_grid_test(qvac_grid_eagle_worker_smoke runtime/eagle_worker_smoke.cpp LINK ${R})
add_test(NAME qvac_grid_eagle_tracking_http
  COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/qwen3_5/eagle_tracking_http.py)
set_tests_properties(qvac_grid_eagle_tracking_http PROPERTIES
  LABELS "gpu;model;qwen3_5;http;speculative" SKIP_RETURN_CODE 77 TIMEOUT 1800)
add_test(NAME qvac_grid_qwen3_5_image_speculative_http
  COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/qwen3_5/image_speculative_http.py)
set_tests_properties(qvac_grid_qwen3_5_image_speculative_http PROPERTIES
  LABELS "gpu;model;qwen3_5;http;speculative;multimodal;upstream" SKIP_RETURN_CODE 77 TIMEOUT 1800)
add_test(NAME qvac_grid_glm5_next_image_speculative_http
  COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/glm5_next/image_speculative_http.py)
set_tests_properties(qvac_grid_glm5_next_image_speculative_http PROPERTIES
  LABELS "gpu;model;glm5_next;http;speculative;multimodal;upstream" SKIP_RETURN_CODE 77 TIMEOUT 3600)
add_test(NAME qvac_grid_eagle_tree_waves_http
  COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/qwen3_5/eagle_tree_waves_http.py)
set_tests_properties(qvac_grid_eagle_tree_waves_http PROPERTIES
  LABELS "gpu;model;qwen3_5;http;speculative" SKIP_RETURN_CODE 77 TIMEOUT 1800)
qvac_grid_test(qvac_grid_upstream_storage_contract layers/upstream_storage_contract.cpp LINK ${R})
qvac_grid_test(qvac_grid_qsa_sequence_capacity_smoke runtime/qsa_sequence_capacity_smoke.cpp LINK ${R})
qvac_grid_test(qvac_grid_eagle_step_smoke runtime/eagle_step_smoke.cpp LINK ${R})
qvac_grid_test(qvac_grid_speculative_decoding_smoke runtime/speculative_decoding_smoke.cpp LINK ${R})
qvac_grid_test(qvac_grid_torch_checkpoint_smoke runtime/torch_checkpoint_smoke.cpp LINK ${R})
qvac_grid_test(qvac_grid_generation_config_smoke runtime/generation_config_smoke.cpp LINK qvac_grid_checkpoint)
qvac_grid_test(qvac_grid_model_registry_smoke runtime/model_registry_smoke.cpp LINK qvac_grid_checkpoint)
if(TARGET qvac_grid_server)
  qvac_grid_test(qvac_grid_install_registry_probe runtime/install_registry_probe.cpp LINK ${R})
endif()
qvac_grid_test(qvac_grid_kernel_manifest_selection_smoke runtime/kernel_manifest_selection_smoke.cpp
  LINK qvac_grid_checkpoint)
qvac_grid_test(qvac_grid_kernel_manifest_integrity_smoke runtime/kernel_manifest_integrity_smoke.cpp
  LINK qvac_grid_checkpoint)
qvac_grid_test(qvac_grid_parallel_config_smoke runtime/parallel_config_smoke.cpp INCLUDES "${S}/include")
qvac_grid_test(qvac_grid_parallel_topology_probe runtime/parallel_topology_probe.cpp INCLUDES "${S}/include")
qvac_grid_test(qvac_grid_data_parallel_controller_probe runtime/data_parallel_controller_probe.cpp LINK qvac_grid_managers)
add_test(NAME qvac_grid_data_parallel_controller_smoke COMMAND qvac_grid_data_parallel_controller_probe)
set_tests_properties(qvac_grid_data_parallel_controller_smoke PROPERTIES LABELS "cpu;runtime;distributed")
add_test(NAME qvac_grid_data_parallel_controller_differential COMMAND ${Python3_EXECUTABLE}
  "${S}/tests/runtime/data_parallel_controller_differential.py" $<TARGET_FILE:qvac_grid_data_parallel_controller_probe>)
set_tests_properties(qvac_grid_data_parallel_controller_differential PROPERTIES
  LABELS "cpu;runtime;distributed;upstream" SKIP_RETURN_CODE 77 TIMEOUT 180)
qvac_grid_test(qvac_grid_attention_tp_group_replay runtime/attention_tp_group_replay.cpp LINK ${R})
qvac_grid_test(qvac_grid_dp_boundary_probe runtime/dp_boundary_probe.cpp LINK ${R})
qvac_grid_test(qvac_grid_dp_residual_probe runtime/dp_residual_probe.cpp LINK ${R})
qvac_grid_test(qvac_grid_dp_transport_probe runtime/dp_transport_probe.cpp LINK ${R})
qvac_grid_test(qvac_grid_dp_prepare_probe runtime/dp_prepare_probe.cpp LINK ${R})
qvac_grid_test(qvac_grid_dp_exit_probe runtime/dp_exit_probe.cpp LINK ${R})
qvac_grid_test(qvac_grid_dp_edge_probe runtime/dp_edge_probe.cpp LINK ${R})
qvac_grid_test(qvac_grid_dp_construction_probe runtime/dp_construction_probe.cpp LINK ${R})
qvac_grid_test(qvac_grid_dp_factories_probe runtime/dp_factories_probe.cpp LINK ${R})
qvac_grid_test(qvac_grid_dp_attention_context_probe runtime/dp_attention_context_probe.cpp LINK ${R})
qvac_grid_test(qvac_grid_dp_mhc_probe runtime/dp_mhc_probe.cpp LINK ${R})
add_test(NAME qvac_grid_dp_mhc_differential COMMAND ${Python3_EXECUTABLE}
  "${S}/tests/runtime/dp_mhc_differential.py" $<TARGET_FILE:qvac_grid_dp_mhc_probe>)
set_tests_properties(qvac_grid_dp_mhc_differential PROPERTIES
  LABELS "cpu;runtime;distributed;layers;upstream" SKIP_RETURN_CODE 77 TIMEOUT 180)
add_test(NAME qvac_grid_dp_attention_context_cpu COMMAND qvac_grid_dp_attention_context_probe --lifecycle)
set_tests_properties(qvac_grid_dp_attention_context_cpu PROPERTIES LABELS "cpu;runtime;distributed;layers")
add_test(NAME qvac_grid_dp_attention_context_differential COMMAND ${Python3_EXECUTABLE}
  "${S}/tests/runtime/dp_attention_context_differential.py" $<TARGET_FILE:qvac_grid_dp_attention_context_probe>)
set_tests_properties(qvac_grid_dp_attention_context_differential PROPERTIES
  LABELS "cpu;runtime;distributed;layers;upstream" SKIP_RETURN_CODE 77 TIMEOUT 180)

add_test(NAME qvac_grid_dp_stack_differential COMMAND ${Python3_EXECUTABLE}
  "${S}/tests/runtime/dp_factories_differential.py" $<TARGET_FILE:qvac_grid_dp_factories_probe> --stack)
set_tests_properties(qvac_grid_dp_stack_differential PROPERTIES
  LABELS "cpu;runtime;distributed;layers;upstream" SKIP_RETURN_CODE 77)
add_test(NAME qvac_grid_dp_factories_cpu COMMAND qvac_grid_dp_factories_probe --ownership)
set_tests_properties(qvac_grid_dp_factories_cpu PROPERTIES LABELS "cpu;runtime;distributed;layers")
add_test(NAME qvac_grid_dp_factories_differential COMMAND ${Python3_EXECUTABLE}
  "${S}/tests/runtime/dp_factories_differential.py" $<TARGET_FILE:qvac_grid_dp_factories_probe>)
set_tests_properties(qvac_grid_dp_factories_differential PROPERTIES
  LABELS "cpu;runtime;distributed;layers;upstream" SKIP_RETURN_CODE 77 TIMEOUT 180)
add_test(NAME qvac_grid_dp_construction_differential COMMAND ${Python3_EXECUTABLE}
  "${S}/tests/runtime/dp_construction_differential.py" $<TARGET_FILE:qvac_grid_dp_construction_probe>)
set_tests_properties(qvac_grid_dp_construction_differential PROPERTIES
  LABELS "cpu;runtime;distributed;layers;upstream" SKIP_RETURN_CODE 77 TIMEOUT 180)
add_test(NAME qvac_grid_dp_edge_differential COMMAND ${Python3_EXECUTABLE}
  "${S}/tests/runtime/dp_edge_differential.py" $<TARGET_FILE:qvac_grid_dp_edge_probe>)
set_tests_properties(qvac_grid_dp_edge_differential PROPERTIES
  LABELS "cpu;runtime;distributed;layers;upstream" SKIP_RETURN_CODE 77 TIMEOUT 180)
add_test(NAME qvac_grid_dp_exit_runtime_cpu COMMAND qvac_grid_dp_exit_probe --smoke)
set_tests_properties(qvac_grid_dp_exit_runtime_cpu PROPERTIES LABELS "cpu;runtime;distributed;layers")
add_test(NAME qvac_grid_dp_exit_differential COMMAND ${Python3_EXECUTABLE}
  "${S}/tests/runtime/dp_exit_differential.py" $<TARGET_FILE:qvac_grid_dp_exit_probe>)
set_tests_properties(qvac_grid_dp_exit_differential PROPERTIES
  LABELS "cpu;runtime;distributed;layers;upstream" SKIP_RETURN_CODE 77 TIMEOUT 180)
qvac_grid_test(qvac_grid_dp_stage_probe runtime/dp_stage_probe.cpp LINK ${R})
add_test(NAME qvac_grid_dp_stage_differential COMMAND ${Python3_EXECUTABLE}
  "${S}/tests/runtime/dp_stage_differential.py" $<TARGET_FILE:qvac_grid_dp_stage_probe>)
set_tests_properties(qvac_grid_dp_stage_differential PROPERTIES
  LABELS "cpu;runtime;distributed;layers;upstream" SKIP_RETURN_CODE 77 TIMEOUT 120)
add_test(NAME qvac_grid_dp_prepare_differential COMMAND ${Python3_EXECUTABLE}
  "${S}/tests/runtime/dp_prepare_differential.py" $<TARGET_FILE:qvac_grid_dp_prepare_probe>)
set_tests_properties(qvac_grid_dp_prepare_differential PROPERTIES
  LABELS "cpu;runtime;distributed;layers;upstream" SKIP_RETURN_CODE 77 TIMEOUT 120)
add_test(NAME qvac_grid_dp_transport_differential COMMAND ${Python3_EXECUTABLE}
  "${S}/tests/runtime/dp_transport_differential.py" $<TARGET_FILE:qvac_grid_dp_transport_probe>)
set_tests_properties(qvac_grid_dp_transport_differential PROPERTIES
  LABELS "cpu;runtime;distributed;layers;upstream" SKIP_RETURN_CODE 77 TIMEOUT 120)
add_test(NAME qvac_grid_dp_residual_cpu COMMAND qvac_grid_dp_residual_probe)
set_tests_properties(qvac_grid_dp_residual_cpu PROPERTIES LABELS "cpu;runtime;distributed;layers")
add_test(NAME qvac_grid_dp_residual_differential COMMAND ${Python3_EXECUTABLE}
  "${S}/tests/runtime/dp_residual_differential.py" $<TARGET_FILE:qvac_grid_dp_residual_probe>)
set_tests_properties(qvac_grid_dp_residual_differential PROPERTIES
  LABELS "cpu;runtime;distributed;layers;upstream" SKIP_RETURN_CODE 77 TIMEOUT 120)
add_test(NAME qvac_grid_dp_boundary_cpu COMMAND qvac_grid_dp_boundary_probe)
set_tests_properties(qvac_grid_dp_boundary_cpu PROPERTIES LABELS "cpu;runtime;distributed;layers")
add_test(NAME qvac_grid_dp_boundary_differential COMMAND ${Python3_EXECUTABLE}
  "${S}/tests/runtime/dp_boundary_differential.py" $<TARGET_FILE:qvac_grid_dp_boundary_probe>)
set_tests_properties(qvac_grid_dp_boundary_differential PROPERTIES
  LABELS "cpu;runtime;distributed;layers;upstream" SKIP_RETURN_CODE 77 TIMEOUT 120)
qvac_grid_test(qvac_grid_dp_scheduler_batch_probe runtime/dp_scheduler_batch_probe.cpp LINK ${R})
add_test(NAME qvac_grid_dp_scheduler_batch_differential COMMAND ${Python3_EXECUTABLE}
  "${S}/tests/runtime/dp_scheduler_batch_differential.py" $<TARGET_FILE:qvac_grid_dp_scheduler_batch_probe>)
set_tests_properties(qvac_grid_dp_scheduler_batch_differential PROPERTIES
  LABELS "cpu;runtime;distributed;upstream" SKIP_RETURN_CODE 77 TIMEOUT 120)
add_test(NAME qvac_grid_dp_decode_to_extend_differential COMMAND ${Python3_EXECUTABLE}
  "${S}/tests/runtime/dp_decode_to_extend_differential.py" $<TARGET_FILE:qvac_grid_dp_scheduler_batch_probe>)
set_tests_properties(qvac_grid_dp_decode_to_extend_differential PROPERTIES
  LABELS "cpu;runtime;distributed;upstream" SKIP_RETURN_CODE 77 TIMEOUT 120)
add_test(NAME qvac_grid_dp_prefill_vote_differential COMMAND ${Python3_EXECUTABLE}
  "${S}/tests/runtime/dp_prefill_vote_differential.py" $<TARGET_FILE:qvac_grid_dp_scheduler_batch_probe>)
set_tests_properties(qvac_grid_dp_prefill_vote_differential PROPERTIES
  LABELS "cpu;runtime;distributed;upstream" SKIP_RETURN_CODE 77 TIMEOUT 120)
qvac_grid_test(qvac_grid_dp_scheduler_loop runtime/dp_scheduler_loop.cpp LINK ${R})
add_test(NAME qvac_grid_dp_scheduler_loop COMMAND ${Python3_EXECUTABLE}
  "${S}/tests/runtime/dp_scheduler_loop.py" $<TARGET_FILE:qvac_grid_dp_scheduler_loop>)
set_tests_properties(qvac_grid_dp_scheduler_loop PROPERTIES LABELS "cpu;runtime;distributed" TIMEOUT 120)
qvac_grid_test(qvac_grid_mlp_sync_transport runtime/mlp_sync_transport.cpp LINK ${R})
add_test(NAME qvac_grid_mlp_sync_transport_cpu COMMAND qvac_grid_mlp_sync_transport)
set_tests_properties(qvac_grid_mlp_sync_transport_cpu PROPERTIES
  LABELS "cpu;runtime;distributed" TIMEOUT 90)
add_test(NAME qvac_grid_mlp_sync_transport_differential COMMAND ${Python3_EXECUTABLE}
  "${S}/tests/runtime/mlp_sync_transport_differential.py" $<TARGET_FILE:qvac_grid_mlp_sync_transport>)
set_tests_properties(qvac_grid_mlp_sync_transport_differential PROPERTIES
  LABELS "cpu;runtime;distributed;upstream" SKIP_RETURN_CODE 77 TIMEOUT 120)
add_test(NAME qvac_grid_attention_tp_group_cpu COMMAND qvac_grid_attention_tp_group_replay --cpu)
set_tests_properties(qvac_grid_attention_tp_group_cpu PROPERTIES LABELS "cpu;runtime;distributed")
foreach(world 2 4 8)
  foreach(dp 1 2 ${world})
    if(NOT TEST qvac_grid_dp_runner_tp${world}_dp${dp})
      add_test(NAME qvac_grid_dp_runner_tp${world}_dp${dp} COMMAND ${Python3_EXECUTABLE}
        "${S}/tests/runtime/attention_tp_group_process.py" $<TARGET_FILE:qvac_grid_attention_tp_group_replay> ${world} --dp-runner ${dp})
      set_tests_properties(qvac_grid_dp_runner_tp${world}_dp${dp} PROPERTIES
        LABELS "gpu;runtime;distributed;sampling;cuda_graph" SKIP_RETURN_CODE 77 TIMEOUT 600)
    endif()
  endforeach()
  add_test(NAME qvac_grid_dp_boundary_tp${world} COMMAND ${Python3_EXECUTABLE}
    "${S}/tests/runtime/attention_tp_group_process.py" $<TARGET_FILE:qvac_grid_attention_tp_group_replay> ${world} --dp-boundary)
  set_tests_properties(qvac_grid_dp_boundary_tp${world} PROPERTIES
    LABELS "gpu;runtime;distributed;layers;cuda_graph" SKIP_RETURN_CODE 77 TIMEOUT 600)
  add_test(NAME qvac_grid_dp_linears_tp${world} COMMAND ${Python3_EXECUTABLE}
    "${S}/tests/runtime/attention_tp_group_process.py" $<TARGET_FILE:qvac_grid_attention_tp_group_replay> ${world} --dp-linears)
  set_tests_properties(qvac_grid_dp_linears_tp${world} PROPERTIES
    LABELS "gpu;runtime;distributed;layers;cuda_graph" SKIP_RETURN_CODE 77 TIMEOUT 600)
  add_test(NAME qvac_grid_dp_logits_tp${world} COMMAND ${Python3_EXECUTABLE}
    "${S}/tests/runtime/attention_tp_group_process.py" $<TARGET_FILE:qvac_grid_attention_tp_group_replay> ${world} --dp-logits)
  set_tests_properties(qvac_grid_dp_logits_tp${world} PROPERTIES
    LABELS "gpu;runtime;distributed;layers;cuda_graph" SKIP_RETURN_CODE 77 TIMEOUT 600)
  add_test(NAME qvac_grid_dp_attention_rows_tp${world} COMMAND ${Python3_EXECUTABLE}
    "${S}/tests/runtime/attention_tp_group_process.py" $<TARGET_FILE:qvac_grid_attention_tp_group_replay> ${world} --dp-rows)
  set_tests_properties(qvac_grid_dp_attention_rows_tp${world} PROPERTIES
    LABELS "gpu;runtime;distributed" SKIP_RETURN_CODE 77 TIMEOUT 600)
endforeach()
foreach(world IN ITEMS 2 4 8)
  add_test(NAME qvac_grid_attention_tp_group_tp${world} COMMAND ${Python3_EXECUTABLE}
    "${S}/tests/runtime/attention_tp_group_process.py" $<TARGET_FILE:qvac_grid_attention_tp_group_replay> ${world})
  set_tests_properties(qvac_grid_attention_tp_group_tp${world} PROPERTIES
    LABELS "gpu;multi_gpu;runtime;distributed;cuda_graph" SKIP_RETURN_CODE 77 TIMEOUT 240
    RESOURCE_LOCK gpu ENVIRONMENT "CUDA_DISABLE_PTX_JIT=1")
endforeach()
add_test(NAME qvac_grid_parallel_topology_smoke COMMAND qvac_grid_parallel_topology_probe)
set_tests_properties(qvac_grid_parallel_topology_smoke PROPERTIES LABELS "cpu;runtime;distributed")
add_test(NAME qvac_grid_dp_attention_foundation_differential COMMAND ${Python3_EXECUTABLE}
  "${S}/tests/runtime/dp_attention_foundation_differential.py" $<TARGET_FILE:qvac_grid_parallel_topology_probe>)
set_tests_properties(qvac_grid_dp_attention_foundation_differential PROPERTIES
  LABELS "cpu;runtime;distributed;upstream" SKIP_RETURN_CODE 77 TIMEOUT 180)
qvac_grid_test(qvac_grid_request_length_smoke runtime/request_length_smoke.cpp INCLUDES "${S}/include")
qvac_grid_test(qvac_grid_grammar_accept_replay runtime/grammar_accept_replay.cpp INCLUDES "${S}/include")
qvac_grid_test(qvac_grid_admission_budget_replay runtime/admission_budget_replay.cpp INCLUDES "${S}/include")

qvac_grid_test(qvac_grid_torch_sampling_replay runtime/torch_sampling_replay.cpp LINK ${R})
qvac_grid_test(qvac_grid_template_probe runtime/template_probe.cpp LINK qvac_grid_serving)
qvac_grid_test(qvac_grid_http_serving_smoke runtime/http_serving_smoke.cpp LINK qvac_grid_serving)
qvac_grid_test(qvac_grid_chat_parser_selection_smoke runtime/chat_parser_selection_smoke.cpp
  LINK qvac_grid_serving qvac_grid_jinja)
qvac_grid_test(qvac_grid_glm_tool_call_parser_smoke runtime/glm_tool_call_parser_smoke.cpp
  LINK qvac_grid_serving)
qvac_grid_test(qvac_grid_request_features_replay runtime/request_features_replay.cpp
  LINK qvac_grid_http_frontend ${R})
qvac_grid_test(qvac_grid_observability_smoke runtime/observability_smoke.cpp LINK qvac_grid_serving)
qvac_grid_test(qvac_grid_dsv4_pool_configurator_smoke runtime/dsv4_pool_configurator_smoke.cpp
  LINK qvac_grid_checkpoint)
qvac_grid_test(qvac_grid_serving_tokenize_smoke runtime/serving_tokenize_smoke.cpp LINK qvac_grid_serving)
qvac_grid_test(qvac_grid_http_auth_probe runtime/http_auth_probe.cpp LINK qvac_grid_serving)
qvac_grid_test(qvac_grid_serving_external_corpus_smoke runtime/serving_external_corpus_smoke.cpp LINK qvac_grid_serving)
add_test(NAME qvac_grid_serving_external_corpus_smoke COMMAND qvac_grid_serving_external_corpus_smoke)
set_tests_properties(qvac_grid_serving_external_corpus_smoke PROPERTIES LABELS "cpu;runtime;speculative;http")
qvac_grid_test(qvac_grid_serving_hicache_storage_smoke runtime/serving_hicache_storage_smoke.cpp LINK qvac_grid_serving)
add_test(NAME qvac_grid_serving_hicache_storage_smoke COMMAND qvac_grid_serving_hicache_storage_smoke)
set_tests_properties(qvac_grid_serving_hicache_storage_smoke PROPERTIES LABELS "cpu;runtime;hicache;http")
qvac_grid_test(qvac_grid_server_info_smoke runtime/server_info_smoke.cpp LINK qvac_grid_serving)
add_test(NAME qvac_grid_kv_capacity_http
  COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/integration/kv_capacity_http.py)
set_tests_properties(qvac_grid_kv_capacity_http PROPERTIES
  LABELS "gpu;integration" SKIP_RETURN_CODE 77)
if(TARGET qvac_grid_server)
  qvac_grid_test(qvac_grid_http_route_probe runtime/http_route_probe.cpp LINK qvac_grid_http_frontend ${R})
endif()
qvac_grid_test(qvac_grid_serving_tokenize_chat_replay runtime/serving_tokenize_chat_replay.cpp
  LINK qvac_grid_http_frontend ${R})
qvac_grid_test(qvac_grid_server_warmup_smoke runtime/server_warmup_smoke.cpp LINK qvac_grid_serving)
qvac_grid_test(qvac_grid_http_chat_serialization_smoke
  runtime/http_chat_serialization_smoke.cpp OPT -O2 LINK qvac_grid_http_frontend ${R})
qvac_grid_test(qvac_grid_http_responses_smoke
  runtime/http_responses_smoke.cpp OPT -O2 LINK qvac_grid_http_frontend qvac_grid_jinja ${R})
qvac_grid_test(qvac_grid_request_probe runtime/request_probe.cpp
  LINK qvac_grid_http_frontend ${R})
qvac_grid_test(qvac_grid_sample_cap_probe runtime/sample_cap_probe.cpp
  LINK qvac_grid_http_frontend ${R})
qvac_grid_test(qvac_grid_http_socket_smoke runtime/http_socket_smoke.cpp INCLUDES "${S}/include")
qvac_grid_test(qvac_grid_http_intake_smoke runtime/http_intake_smoke.cpp
  INCLUDES "${S}/include" LINK Threads::Threads)
qvac_grid_test(qvac_grid_http_event_signal_smoke runtime/http_event_signal_smoke.cpp
  INCLUDES "${S}/include" LINK Threads::Threads)
qvac_grid_test(qvac_grid_grammar_manager_smoke runtime/grammar_manager_smoke.cpp LINK ${R})
qvac_grid_test(qvac_grid_grammar_bitmask runtime/grammar_bitmask.cpp LINK ${R})
qvac_grid_test(qvac_grid_grammar_sync_smoke runtime/grammar_sync_smoke.cpp LINK ${R})
qvac_grid_test(qvac_grid_hicache_cpu_group_smoke runtime/hicache_cpu_group_smoke.cpp LINK ${R})
add_test(NAME qvac_grid_hicache_cpu_group_smoke COMMAND qvac_grid_hicache_cpu_group_smoke)
set_tests_properties(qvac_grid_hicache_cpu_group_smoke PROPERTIES LABELS "cpu;memory;hicache;ipc" TIMEOUT 30)
qvac_grid_test(qvac_grid_constrained_decoding_smoke runtime/constrained_decoding_smoke.cpp OPT -O2 LINK ${R})
qvac_grid_test(qvac_grid_model_adapter_smoke runtime/model_adapter_smoke.cpp LINK ${R})
qvac_grid_test(qvac_grid_model_adapter_table_smoke runtime/model_adapter_table_smoke.cpp LINK ${R})
qvac_grid_test(qvac_grid_registry_manifest_selection_smoke runtime/registry_manifest_selection_smoke.cpp LINK ${R})
qvac_grid_test(qvac_grid_deepseek_scheduler_replay deepseek/deepseek_scheduler_replay.cpp LINK ${R})
# Standalone (no LibTorch/CUDA): Req.update_finish_state, its replay driver, and the
# RequestManager.
foreach(finish_test finish_state_smoke finish_state_replay request_manager_smoke)
  qvac_grid_test(qvac_grid_${finish_test} runtime/${finish_test}.cpp LINK qvac_grid_managers)
endforeach()
qvac_grid_test(qvac_grid_stop_regex_replay runtime/stop_regex_replay.cpp LINK qvac_grid_managers)
qvac_grid_test(qvac_grid_adaptive_spec_replay runtime/adaptive_spec_replay.cpp LINK qvac_grid_managers)
qvac_grid_test(qvac_grid_forward_batch_smoke runtime/forward_batch_smoke.cpp LINK ${R})
qvac_grid_test(qvac_grid_dp_forward_batch_probe runtime/dp_forward_batch_probe.cpp LINK ${R})
add_test(NAME qvac_grid_dp_prefill_capture_differential COMMAND ${Python3_EXECUTABLE}
  "${S}/tests/runtime/dp_prefill_capture_differential.py" $<TARGET_FILE:qvac_grid_dp_forward_batch_probe>)
set_tests_properties(qvac_grid_dp_prefill_capture_differential PROPERTIES
  LABELS "cpu;runtime;distributed;cuda_graph;upstream" SKIP_RETURN_CODE 77 TIMEOUT 120)
qvac_grid_test(qvac_grid_dp_scatter_probe runtime/dp_scatter_probe.cpp LINK ${R})
add_test(NAME qvac_grid_dp_scatter_differential COMMAND ${Python3_EXECUTABLE}
  "${S}/tests/runtime/dp_scatter_differential.py" $<TARGET_FILE:qvac_grid_dp_scatter_probe>)
set_tests_properties(qvac_grid_dp_scatter_differential PROPERTIES
  LABELS "cpu;runtime;distributed;upstream" SKIP_RETURN_CODE 77 TIMEOUT 180)
add_test(NAME qvac_grid_dp_forward_batch_smoke COMMAND qvac_grid_dp_forward_batch_probe --smoke)
set_tests_properties(qvac_grid_dp_forward_batch_smoke PROPERTIES LABELS "cpu;runtime;distributed")
add_test(NAME qvac_grid_dp_forward_batch_differential COMMAND ${Python3_EXECUTABLE}
  "${S}/tests/runtime/dp_forward_batch_differential.py" $<TARGET_FILE:qvac_grid_dp_forward_batch_probe>)
set_tests_properties(qvac_grid_dp_forward_batch_differential PROPERTIES
  LABELS "cpu;runtime;distributed;upstream" SKIP_RETURN_CODE 77 TIMEOUT 180)
qvac_grid_test(qvac_grid_forward_batch_host_inputs runtime/forward_batch_host_inputs.cpp LINK ${R})
add_test(NAME qvac_grid_forward_batch_host_inputs COMMAND qvac_grid_forward_batch_host_inputs)
set_tests_properties(qvac_grid_forward_batch_host_inputs PROPERTIES LABELS "cpu;runtime;scheduler")
qvac_grid_test(qvac_grid_radix_attention_real_rows runtime/radix_attention_real_rows.cpp LINK ${R})
add_test(NAME qvac_grid_radix_attention_real_rows COMMAND qvac_grid_radix_attention_real_rows)
set_tests_properties(qvac_grid_radix_attention_real_rows PROPERTIES LABELS "cpu;runtime;attention;dp_attention")
qvac_grid_test(qvac_grid_cuda_graph_input_staging_smoke runtime/cuda_graph_input_staging_smoke.cpp LINK ${R})
add_test(NAME qvac_grid_cuda_graph_input_staging_smoke COMMAND qvac_grid_cuda_graph_input_staging_smoke)
set_tests_properties(qvac_grid_cuda_graph_input_staging_smoke PROPERTIES LABELS "cpu;runtime")
qvac_grid_test(qvac_grid_runtime_interfaces_smoke runtime/runtime_interfaces_smoke.cpp LINK ${R})
qvac_grid_test(qvac_grid_deepseek_v4_attention_backend_smoke deepseek/deepseek_v4_attention_backend_smoke.cpp LINK ${R})
qvac_grid_test(qvac_grid_attention_backend_smoke runtime/attention_backend_smoke.cpp LINK ${R} Threads::Threads)
add_test(NAME qvac_grid_dp_logical_mode_differential COMMAND ${Python3_EXECUTABLE}
  "${S}/tests/runtime/dp_logical_mode_differential.py" $<TARGET_FILE:qvac_grid_attention_backend_smoke>)
set_tests_properties(qvac_grid_dp_logical_mode_differential PROPERTIES
  LABELS "cpu;runtime;attention;distributed;upstream" SKIP_RETURN_CODE 77 TIMEOUT 180)
qvac_grid_test(qvac_grid_kv_cache_quantization_smoke runtime/kv_cache_quantization_smoke.cpp LINK ${R})
add_test(NAME qvac_grid_kv_cache_quantization_smoke COMMAND qvac_grid_kv_cache_quantization_smoke)
set_tests_properties(qvac_grid_kv_cache_quantization_smoke PROPERTIES LABELS "cpu;runtime;attention;quantization;memory")
qvac_grid_test(qvac_grid_attention_registry_smoke runtime/attention_registry_smoke.cpp LINK ${R} Threads::Threads)
qvac_grid_test(qvac_grid_attention_backend_defaults_replay runtime/attention_backend_defaults_replay.cpp
  INCLUDES "${S}/include")
qvac_grid_test(qvac_grid_kernel_backend_defaults_replay runtime/kernel_backend_defaults_replay.cpp
  LINK ${R})
qvac_grid_test(qvac_grid_model_runner_dispatch_smoke runtime/model_runner_dispatch_smoke.cpp LINK ${R})
qvac_grid_test(qvac_grid_model_runner_own_cache_smoke runtime/model_runner_own_cache_smoke.cpp
  LINK ${R})
qvac_grid_test(qvac_grid_model_runner_deferred_pool_smoke
  runtime/model_runner_deferred_pool_smoke.cpp LINK ${R})
qvac_grid_test(qvac_grid_memory_pool_build_smoke runtime/memory_pool_build_smoke.cpp LINK ${R})
qvac_grid_test(qvac_grid_request_to_token_pool_smoke runtime/request_to_token_pool_smoke.cpp LINK ${R})
qvac_grid_test(qvac_grid_request_generation_replay runtime/request_generation_replay.cpp LINK ${R})
qvac_grid_test(qvac_grid_paged_attention_kv_pool_smoke runtime/paged_attention_kv_pool_smoke.cpp LINK ${R})
qvac_grid_test(qvac_grid_kv_cache_copy_smoke runtime/kv_cache_copy_smoke.cpp LINK ${R})
add_test(NAME qvac_grid_kv_cache_copy_smoke COMMAND qvac_grid_kv_cache_copy_smoke)
set_tests_properties(qvac_grid_kv_cache_copy_smoke PROPERTIES LABELS "cpu;runtime;speculative")
qvac_grid_test(qvac_grid_spec_target_smoke runtime/spec_target_smoke.cpp LINK ${R})
add_test(NAME qvac_grid_spec_target_smoke COMMAND qvac_grid_spec_target_smoke)
set_tests_properties(qvac_grid_spec_target_smoke PROPERTIES LABELS "cpu;runtime;speculative")
qvac_grid_test(qvac_grid_mamba_state_pool_smoke runtime/mamba_state_pool_smoke.cpp LINK ${R})
qvac_grid_test(qvac_grid_replayssm_spec_smoke runtime/replayssm_spec_smoke.cpp LINK ${R})
qvac_grid_test(qvac_grid_mamba_temporal_copy_smoke runtime/mamba_temporal_copy_smoke.cpp LINK ${R})
qvac_grid_test(qvac_grid_kv_cache_configurator_smoke
  runtime/kv_cache_configurator_smoke.cpp LINK ${R})
qvac_grid_test(qvac_grid_expert_location_smoke runtime/expert_location_smoke.cpp LINK ${R})
add_test(NAME qvac_grid_expert_location_smoke COMMAND qvac_grid_expert_location_smoke)
set_tests_properties(qvac_grid_expert_location_smoke PROPERTIES LABELS "cpu;runtime;moe")
qvac_grid_test(qvac_grid_shared_experts_config_smoke runtime/shared_experts_config_smoke.cpp LINK ${R})
add_test(NAME qvac_grid_shared_experts_config_smoke COMMAND qvac_grid_shared_experts_config_smoke)
set_tests_properties(qvac_grid_shared_experts_config_smoke PROPERTIES LABELS "cpu;runtime;moe")
qvac_grid_test(qvac_grid_topk_output_lifetime layers/topk_output_lifetime.cpp LINK ${R})
add_test(NAME qvac_grid_topk_output_lifetime COMMAND qvac_grid_topk_output_lifetime)
set_tests_properties(qvac_grid_topk_output_lifetime PROPERTIES LABELS "gpu;runtime;moe" SKIP_RETURN_CODE 77)
qvac_grid_test(qvac_grid_kv_memory_profile_trace_smoke
  runtime/kv_memory_profile_trace_smoke.cpp LINK ${R})
qvac_grid_test(qvac_grid_memory_defaults_smoke
  runtime/memory_defaults_smoke.cpp LINK ${R})
qvac_grid_test(qvac_grid_decode_graph_schedule_smoke
  runtime/decode_graph_schedule_smoke.cpp INCLUDES "${S}/include")
qvac_grid_test(qvac_grid_cuda_graph_warmup_smoke
  runtime/cuda_graph_warmup_smoke.cpp INCLUDES "${S}/include")
target_sources(qvac_grid_decode_graph_schedule_smoke PRIVATE
  "${S}/src/model_executor/decode_graph_schedule.cpp"
  "${S}/src/layers/engram_config.cpp")
qvac_grid_test(qvac_grid_multi_device_cuda_graph_smoke
  runtime/multi_device_cuda_graph_smoke.cpp LINK ${R})
qvac_grid_test(qvac_grid_hicache_layer_load_smoke
  runtime/hicache_layer_load_smoke.cpp LINK ${R} qvac_grid_l2_transfer)
qvac_grid_test(qvac_grid_hicache_device_pool_smoke
  runtime/hicache_device_pool_smoke.cpp LINK ${R} qvac_grid_l2_transfer ${CMAKE_DL_LIBS})
qvac_grid_test(qvac_grid_hicache_attachment_smoke
  runtime/hicache_attachment_smoke.cpp LINK ${R} qvac_grid_l2_transfer ${CMAKE_DL_LIBS})
add_test(NAME qvac_grid_hicache_attachment_smoke COMMAND qvac_grid_hicache_attachment_smoke)
set_tests_properties(qvac_grid_hicache_attachment_smoke PROPERTIES LABELS "cpu;runtime;memory;hicache")
add_test(NAME qvac_grid_hicache_attachment_cuda COMMAND qvac_grid_hicache_attachment_smoke --cuda)
set_tests_properties(qvac_grid_hicache_attachment_cuda PROPERTIES LABELS "gpu;runtime;memory;hicache" SKIP_RETURN_CODE 77 TIMEOUT 180)
add_test(NAME qvac_grid_hicache_mla_attachment_cuda COMMAND qvac_grid_hicache_attachment_smoke --cuda-mla)
set_tests_properties(qvac_grid_hicache_mla_attachment_cuda PROPERTIES LABELS "gpu;runtime;memory;hicache" SKIP_RETURN_CODE 77 TIMEOUT 180)
add_test(NAME qvac_grid_hicache_compressed_attachment_cuda COMMAND qvac_grid_hicache_attachment_smoke --cuda-compressed)
set_tests_properties(qvac_grid_hicache_compressed_attachment_cuda PROPERTIES LABELS "gpu;runtime;memory;hicache" SKIP_RETURN_CODE 77 TIMEOUT 180)
add_test(NAME qvac_grid_hicache_qsa_attachment_cuda COMMAND qvac_grid_hicache_attachment_smoke --cuda-qsa)
set_tests_properties(qvac_grid_hicache_qsa_attachment_cuda PROPERTIES LABELS "gpu;runtime;memory;hicache" SKIP_RETURN_CODE 77 TIMEOUT 180)
add_test(NAME qvac_grid_hicache_attachment_kernel_cuda COMMAND qvac_grid_hicache_attachment_smoke --cuda-kernel)
set_tests_properties(qvac_grid_hicache_attachment_kernel_cuda PROPERTIES LABELS "gpu;runtime;memory;hicache" SKIP_RETURN_CODE 77 TIMEOUT 180)
add_test(NAME qvac_grid_hicache_storage_attachment_cuda COMMAND qvac_grid_hicache_attachment_smoke --cuda-storage)
set_tests_properties(qvac_grid_hicache_storage_attachment_cuda PROPERTIES LABELS "gpu;runtime;memory;hicache;storage" SKIP_RETURN_CODE 77 TIMEOUT 180)
add_test(NAME qvac_grid_hicache_device_pool_smoke COMMAND qvac_grid_hicache_device_pool_smoke)
set_tests_properties(qvac_grid_hicache_device_pool_smoke PROPERTIES LABELS "cpu;runtime;memory;hicache")
add_test(NAME qvac_grid_hicache_device_pool_cuda COMMAND qvac_grid_hicache_device_pool_smoke --cuda)
set_tests_properties(qvac_grid_hicache_device_pool_cuda PROPERTIES LABELS "gpu;runtime;memory;hicache" SKIP_RETURN_CODE 77 TIMEOUT 180)
add_test(NAME qvac_grid_hicache_layer_load_smoke COMMAND qvac_grid_hicache_layer_load_smoke)
set_tests_properties(qvac_grid_hicache_layer_load_smoke PROPERTIES LABELS "cpu;runtime;memory;hicache")
add_test(NAME qvac_grid_hicache_graph_events_cuda COMMAND qvac_grid_hicache_layer_load_smoke --cuda)
set_tests_properties(qvac_grid_hicache_graph_events_cuda PROPERTIES
  LABELS "gpu;runtime;memory;hicache" SKIP_RETURN_CODE 77 TIMEOUT 90)
qvac_grid_test(qvac_grid_cuda_graph_runner_smoke
  runtime/cuda_graph_runner_smoke.cpp LINK ${R})
qvac_grid_test(qvac_grid_prefill_cuda_graph_runner_smoke
  runtime/prefill_cuda_graph_runner_smoke.cpp LINK ${R})
# Standalone (no LibTorch/CUDA): the unified radix tree and its replay drivers.
# UnifiedRadixCache with its tree core and components (src/mem_cache/unified_cache/),
# and the token-to-KV allocators its SWA allocator binds.
set(QVAC_GRID_UNIFIED_RADIX_CACHE_SOURCES
  "${S}/src/mem_cache/unified_radix_cache.cpp"
  "${S}/src/mem_cache/unified_radix_cache_prefetch.cpp"
  "${S}/src/mem_cache/unified_cache/storage_attachment.cpp"
  "${S}/src/mem_cache/unified_cache/full_component.cpp"
  "${S}/src/mem_cache/unified_cache/mamba_component.cpp"
  "${S}/src/mem_cache/unified_cache/swa_component.cpp"
  "${S}/src/mem_cache/unified_cache/tree_component.cpp"
  "${S}/src/mem_cache/unified_cache/unified_tree_core.cpp"
  "${S}/src/mem_cache/swa_token_to_kv_pool_allocator.cpp"
  "${S}/src/mem_cache/paged_token_to_kv_pool_allocator.cpp"
  "${S}/src/mem_cache/token_to_kv_pool_allocator.cpp"
  "${S}/src/distributed/rank_consensus_checker.cpp")
foreach(radix_test unified_radix_cache_smoke unified_radix_cache_replay swa_radix_cache_replay hicache_tree_replay hicache_cache_smoke hicache_sidecar_replay storage_hash_replay)
  qvac_grid_test(qvac_grid_${radix_test} runtime/${radix_test}.cpp INCLUDES "${S}/include")
  target_sources(qvac_grid_${radix_test} PRIVATE ${QVAC_GRID_UNIFIED_RADIX_CACHE_SOURCES})
  target_link_libraries(qvac_grid_${radix_test} PRIVATE qvac_grid_cache_controller)
endforeach()
target_sources(qvac_grid_hybrid_pool_stack_cuda PRIVATE ${QVAC_GRID_UNIFIED_RADIX_CACHE_SOURCES})
qvac_grid_test(qvac_grid_hicache_storage_tree_smoke runtime/hicache_storage_tree_smoke.cpp INCLUDES "${S}/include")
target_sources(qvac_grid_hicache_storage_tree_smoke PRIVATE ${QVAC_GRID_UNIFIED_RADIX_CACHE_SOURCES})
target_link_libraries(qvac_grid_hicache_storage_tree_smoke PRIVATE qvac_grid_cache_controller qvac_grid_host_pool_payload)
add_test(NAME qvac_grid_hicache_storage_tree_smoke COMMAND qvac_grid_hicache_storage_tree_smoke)
set_tests_properties(qvac_grid_hicache_storage_tree_smoke PROPERTIES
  LABELS "cpu;memory;hicache" TIMEOUT 60 SKIP_RETURN_CODE 77)
add_test(NAME qvac_grid_storage_hash_smoke COMMAND qvac_grid_storage_hash_replay --smoke)
set_tests_properties(qvac_grid_storage_hash_smoke PROPERTIES LABELS "cpu;memory;hicache" TIMEOUT 30)
add_test(NAME qvac_grid_storage_hash_target COMMAND ${Python3_EXECUTABLE}
  "${S}/tests/runtime/storage_hash_differential.py" $<TARGET_FILE:qvac_grid_storage_hash_replay>)
set_tests_properties(qvac_grid_storage_hash_target PROPERTIES
  LABELS "cpu;memory;hicache;upstream" SKIP_RETURN_CODE 77 TIMEOUT 600)
add_test(NAME qvac_grid_hicache_sidecar_target COMMAND ${Python3_EXECUTABLE}
  "${S}/tests/runtime/hicache_sidecar_differential.py" $<TARGET_FILE:qvac_grid_hicache_sidecar_replay>)
set_tests_properties(qvac_grid_hicache_sidecar_target PROPERTIES
  LABELS "cpu;memory;hicache;upstream" SKIP_RETURN_CODE 77 TIMEOUT 60)
add_test(NAME qvac_grid_hicache_cache_smoke COMMAND qvac_grid_hicache_cache_smoke)
set_tests_properties(qvac_grid_hicache_cache_smoke PROPERTIES LABELS "cpu;memory;hicache" TIMEOUT 30)
add_test(NAME qvac_grid_hicache_request_target COMMAND ${Python3_EXECUTABLE}
  "${S}/tests/runtime/hicache_request_differential.py" $<TARGET_FILE:qvac_grid_hicache_cache_smoke>)
set_tests_properties(qvac_grid_hicache_request_target PROPERTIES
  LABELS "cpu;memory;hicache;upstream" SKIP_RETURN_CODE 77 TIMEOUT 30)
target_link_libraries(qvac_grid_hicache_cache_smoke PRIVATE Threads::Threads)
add_test(NAME qvac_grid_hicache_events_target COMMAND ${Python3_EXECUTABLE}
  "${S}/tests/runtime/hicache_events_differential.py" $<TARGET_FILE:qvac_grid_hicache_cache_smoke>)
set_tests_properties(qvac_grid_hicache_events_target PROPERTIES
  LABELS "cpu;memory;hicache;upstream" SKIP_RETURN_CODE 77 TIMEOUT 60)
qvac_grid_test(qvac_grid_hicache_cache_cuda runtime/hicache_cache_smoke.cpp LINK qvac_grid_l2_transfer ${CMAKE_DL_LIBS})
target_sources(qvac_grid_hicache_cache_cuda PRIVATE ${QVAC_GRID_UNIFIED_RADIX_CACHE_SOURCES})
target_link_libraries(qvac_grid_hicache_cache_cuda PRIVATE qvac_grid_cache_controller)
target_compile_definitions(qvac_grid_hicache_cache_cuda PRIVATE QVAC_GRID_HICACHE_TEST_CUDA=1)
add_test(NAME qvac_grid_hicache_cache_cuda COMMAND qvac_grid_hicache_cache_cuda)
set_tests_properties(qvac_grid_hicache_cache_cuda PROPERTIES LABELS "gpu;memory;hicache" SKIP_RETURN_CODE 77 TIMEOUT 180)
add_test(NAME qvac_grid_hicache_tree_target COMMAND ${Python3_EXECUTABLE}
  "${S}/tests/runtime/hicache_tree_differential.py" $<TARGET_FILE:qvac_grid_hicache_tree_replay>)
set_tests_properties(qvac_grid_hicache_tree_target PROPERTIES
  LABELS "cpu;memory;hicache;upstream" SKIP_RETURN_CODE 77 TIMEOUT 180)
add_test(NAME qvac_grid_hicache_match_target COMMAND ${Python3_EXECUTABLE}
  "${S}/tests/runtime/hicache_tree_differential.py" $<TARGET_FILE:qvac_grid_hicache_tree_replay> --match)
set_tests_properties(qvac_grid_hicache_match_target PROPERTIES
  LABELS "cpu;memory;hicache;upstream" SKIP_RETURN_CODE 77 TIMEOUT 180)
add_test(NAME qvac_grid_hicache_transfer_plan_target COMMAND ${Python3_EXECUTABLE}
  "${S}/tests/runtime/hicache_tree_differential.py" $<TARGET_FILE:qvac_grid_hicache_tree_replay> --transfer)
set_tests_properties(qvac_grid_hicache_transfer_plan_target PROPERTIES
  LABELS "cpu;memory;hicache;upstream" SKIP_RETURN_CODE 77 TIMEOUT 180)
add_test(NAME qvac_grid_hicache_transfer_commit_target COMMAND ${Python3_EXECUTABLE}
  "${S}/tests/runtime/hicache_tree_differential.py" $<TARGET_FILE:qvac_grid_hicache_tree_replay> --commit)
set_tests_properties(qvac_grid_hicache_transfer_commit_target PROPERTIES
  LABELS "cpu;memory;hicache;upstream" SKIP_RETURN_CODE 77 TIMEOUT 180)
add_test(NAME qvac_grid_hicache_host_eviction_target COMMAND ${Python3_EXECUTABLE}
  "${S}/tests/runtime/hicache_tree_differential.py" $<TARGET_FILE:qvac_grid_hicache_tree_replay> --evict)
set_tests_properties(qvac_grid_hicache_host_eviction_target PROPERTIES
  LABELS "cpu;memory;hicache;upstream" SKIP_RETURN_CODE 77 TIMEOUT 180)
add_test(NAME qvac_grid_hicache_writeback_target COMMAND ${Python3_EXECUTABLE}
  "${S}/tests/runtime/hicache_tree_differential.py" $<TARGET_FILE:qvac_grid_hicache_tree_replay> --writeback)
set_tests_properties(qvac_grid_hicache_writeback_target PROPERTIES
  LABELS "cpu;memory;hicache;upstream" SKIP_RETURN_CODE 77 TIMEOUT 180)
add_test(NAME qvac_grid_hicache_fresh_insert_target COMMAND ${Python3_EXECUTABLE}
  "${S}/tests/runtime/hicache_tree_differential.py" $<TARGET_FILE:qvac_grid_hicache_tree_replay> --insert)
set_tests_properties(qvac_grid_hicache_fresh_insert_target PROPERTIES
  LABELS "cpu;memory;hicache;upstream" SKIP_RETURN_CODE 77 TIMEOUT 180)
add_test(NAME qvac_grid_hicache_insert_host_target COMMAND ${Python3_EXECUTABLE}
  "${S}/tests/runtime/hicache_tree_differential.py" $<TARGET_FILE:qvac_grid_hicache_tree_replay> --prefetch)
set_tests_properties(qvac_grid_hicache_insert_host_target PROPERTIES
  LABELS "cpu;memory;hicache;upstream" SKIP_RETURN_CODE 77 TIMEOUT 180)
add_test(NAME qvac_grid_hicache_insert_backup_smoke COMMAND qvac_grid_hicache_tree_replay --insert-smoke)
set_tests_properties(qvac_grid_hicache_insert_backup_smoke PROPERTIES LABELS "cpu;memory;hicache" TIMEOUT 30)
add_test(NAME qvac_grid_hicache_backup_policy_target COMMAND ${Python3_EXECUTABLE}
  "${S}/tests/runtime/hicache_tree_differential.py" $<TARGET_FILE:qvac_grid_hicache_tree_replay> --backup)
set_tests_properties(qvac_grid_hicache_backup_policy_target PROPERTIES
  LABELS "cpu;memory;hicache;upstream" SKIP_RETURN_CODE 77 TIMEOUT 180)
qvac_grid_test(qvac_grid_kv_demand_smoke runtime/kv_demand_smoke.cpp INCLUDES "${S}/include")
target_sources(qvac_grid_kv_demand_smoke PRIVATE ${QVAC_GRID_UNIFIED_RADIX_CACHE_SOURCES}
  "${S}/src/mem_cache/allocation_sizing.cpp"
  "${S}/src/mem_cache/hybrid_prefix_cache.cpp")
target_link_libraries(qvac_grid_kv_demand_smoke PRIVATE qvac_grid_cache_controller)
add_test(NAME qvac_grid_kv_demand_smoke COMMAND qvac_grid_kv_demand_smoke)
set_tests_properties(qvac_grid_kv_demand_smoke PROPERTIES LABELS "cpu;runtime;memory;cache")
add_test(NAME qvac_grid_kv_demand_differential
  COMMAND "${Python3_EXECUTABLE}" "${S}/tests/runtime/kv_demand_differential.py"
          $<TARGET_FILE:qvac_grid_kv_demand_smoke>)
set_tests_properties(qvac_grid_kv_demand_differential PROPERTIES
  LABELS "cpu;runtime;memory;cache;differential" SKIP_RETURN_CODE 77)
add_test(NAME qvac_grid_hybrid_checkpoint_selection_differential
  COMMAND "${Python3_EXECUTABLE}" "${S}/tests/runtime/hybrid_checkpoint_selection_differential.py"
          $<TARGET_FILE:qvac_grid_kv_demand_smoke>)
set_tests_properties(qvac_grid_hybrid_checkpoint_selection_differential PROPERTIES
  LABELS "cpu;runtime;memory;cache;differential" SKIP_RETURN_CODE 77)
add_test(NAME qvac_grid_hybrid_checkpoint_args
  COMMAND "${Python3_EXECUTABLE}" "${S}/tests/runtime/hybrid_checkpoint_args.py"
          $<TARGET_FILE:qvac_grid_server_args_probe>)
set_tests_properties(qvac_grid_hybrid_checkpoint_args PROPERTIES LABELS "cpu;runtime;memory;args")
qvac_grid_test(qvac_grid_paged_token_to_kv_pool_allocator_replay
  runtime/paged_token_to_kv_pool_allocator_replay.cpp INCLUDES "${S}/include")
target_sources(qvac_grid_paged_token_to_kv_pool_allocator_replay PRIVATE
  "${S}/src/mem_cache/paged_token_to_kv_pool_allocator.cpp"
  "${S}/src/mem_cache/token_to_kv_pool_allocator.cpp")
# Standalone (no LibTorch/CUDA): the SWA allocator, its replay driver and smoke.
foreach(swa_test swa_token_to_kv_pool_allocator_replay swa_token_to_kv_pool_allocator_smoke)
  qvac_grid_test(qvac_grid_${swa_test} runtime/${swa_test}.cpp INCLUDES "${S}/include")
  target_sources(qvac_grid_${swa_test} PRIVATE
    "${S}/src/mem_cache/swa_token_to_kv_pool_allocator.cpp"
    "${S}/src/mem_cache/paged_token_to_kv_pool_allocator.cpp"
    "${S}/src/mem_cache/token_to_kv_pool_allocator.cpp")
endforeach()
qvac_grid_test(qvac_grid_hybrid_prefix_cache_replay runtime/hybrid_prefix_cache_replay.cpp
  INCLUDES "${S}/include")
target_sources(qvac_grid_hybrid_prefix_cache_replay PRIVATE
  "${S}/src/mem_cache/allocation_sizing.cpp"
  "${S}/src/mem_cache/hybrid_prefix_cache.cpp"
  "${S}/src/scheduler/scheduler.cpp"
  ${QVAC_GRID_UNIFIED_RADIX_CACHE_SOURCES})
target_link_libraries(qvac_grid_hybrid_prefix_cache_replay PRIVATE qvac_grid_cache_controller)
qvac_grid_test(qvac_grid_full_prefix_cache_smoke runtime/full_prefix_cache_smoke.cpp
  INCLUDES "${S}/include")
target_sources(qvac_grid_full_prefix_cache_smoke PRIVATE
  "${S}/src/mem_cache/allocation_sizing.cpp"
  "${S}/src/mem_cache/hybrid_prefix_cache.cpp" ${QVAC_GRID_UNIFIED_RADIX_CACHE_SOURCES})
target_link_libraries(qvac_grid_full_prefix_cache_smoke PRIVATE qvac_grid_cache_controller)
qvac_grid_test(qvac_grid_hybrid_prefix_cache_smoke runtime/hybrid_prefix_cache_smoke.cpp
  INCLUDES "${S}/include")
target_sources(qvac_grid_hybrid_prefix_cache_smoke PRIVATE
  "${PROJECT_SOURCE_DIR}/src/mem_cache/allocation_sizing.cpp"
  "${S}/src/mem_cache/hybrid_prefix_cache.cpp"
  "${S}/src/scheduler/scheduler.cpp"
  ${QVAC_GRID_UNIFIED_RADIX_CACHE_SOURCES})
target_link_libraries(qvac_grid_hybrid_prefix_cache_smoke PRIVATE qvac_grid_cache_controller)
qvac_grid_test(qvac_grid_swa_prefix_cache_replay runtime/swa_prefix_cache_replay.cpp
  INCLUDES "${S}/include")
target_sources(qvac_grid_swa_prefix_cache_replay PRIVATE
  "${S}/src/mem_cache/allocation_sizing.cpp"
  "${S}/src/mem_cache/hybrid_prefix_cache.cpp"
  "${S}/src/scheduler/scheduler.cpp"
  ${QVAC_GRID_UNIFIED_RADIX_CACHE_SOURCES})
target_link_libraries(qvac_grid_swa_prefix_cache_replay PRIVATE qvac_grid_cache_controller)
qvac_grid_test(qvac_grid_schedule_policy_replay runtime/schedule_policy_replay.cpp
  INCLUDES "${S}/include")
target_sources(qvac_grid_schedule_policy_replay PRIVATE "${S}/src/scheduler/scheduler.cpp"
  ${QVAC_GRID_UNIFIED_RADIX_CACHE_SOURCES})
target_link_libraries(qvac_grid_schedule_policy_replay PRIVATE qvac_grid_cache_controller)
qvac_grid_test(qvac_grid_prefill_reservation_replay runtime/prefill_reservation_replay.cpp
  INCLUDES "${S}/include")
target_sources(qvac_grid_prefill_reservation_replay PRIVATE "${S}/src/scheduler/scheduler.cpp")
qvac_grid_test(qvac_grid_prefill_delayer runtime/prefill_delayer_test.cpp
  INCLUDES "${S}/include")
qvac_grid_test(qvac_grid_prefill_delayer_replay runtime/prefill_delayer_replay.cpp
  INCLUDES "${S}/include")
qvac_grid_test(qvac_grid_hicache_admission_replay runtime/hicache_admission_replay.cpp
  INCLUDES "${S}/include")
target_sources(qvac_grid_hicache_admission_replay PRIVATE "${S}/src/scheduler/scheduler.cpp")
add_test(NAME qvac_grid_hicache_admission_target COMMAND ${Python3_EXECUTABLE}
  "${S}/tests/runtime/hicache_admission_differential.py" $<TARGET_FILE:qvac_grid_hicache_admission_replay>)
set_tests_properties(qvac_grid_hicache_admission_target PROPERTIES
  LABELS "cpu;scheduler;memory;hicache;upstream" SKIP_RETURN_CODE 77 TIMEOUT 60)
qvac_grid_test(qvac_grid_hicache_request_row_smoke runtime/hicache_request_row_smoke.cpp
  INCLUDES "${S}/include" LINK qvac_grid_cache_controller)
target_sources(qvac_grid_hicache_request_row_smoke PRIVATE
  "${S}/src/mem_cache/allocation_sizing.cpp"
  "${S}/src/mem_cache/hybrid_prefix_cache.cpp" ${QVAC_GRID_UNIFIED_RADIX_CACHE_SOURCES})
add_test(NAME qvac_grid_hicache_request_row_smoke COMMAND qvac_grid_hicache_request_row_smoke)
set_tests_properties(qvac_grid_hicache_request_row_smoke PROPERTIES
  LABELS "cpu;scheduler;memory;hicache" TIMEOUT 30)
qvac_grid_test(qvac_grid_hicache_batch_smoke runtime/hicache_batch_smoke.cpp
  INCLUDES "${S}/include" LINK qvac_grid_cache_controller)
target_sources(qvac_grid_hicache_batch_smoke PRIVATE
  "${S}/src/scheduler/scheduler.cpp" "${S}/src/mem_cache/allocation_sizing.cpp"
  "${S}/src/mem_cache/hybrid_prefix_cache.cpp"
  ${QVAC_GRID_UNIFIED_RADIX_CACHE_SOURCES})
add_test(NAME qvac_grid_hicache_batch_smoke COMMAND qvac_grid_hicache_batch_smoke)
set_tests_properties(qvac_grid_hicache_batch_smoke PROPERTIES
  LABELS "cpu;scheduler;memory;hicache" TIMEOUT 30)
qvac_grid_test(qvac_grid_inflight_finish_replay runtime/inflight_finish_replay.cpp
  INCLUDES "${S}/include")
target_sources(qvac_grid_inflight_finish_replay PRIVATE "${S}/src/scheduler/scheduler.cpp")
qvac_grid_test(qvac_grid_decode_capacity_replay runtime/decode_capacity_replay.cpp
  INCLUDES "${S}/include")
target_sources(qvac_grid_decode_capacity_replay PRIVATE "${S}/src/scheduler/scheduler.cpp")
qvac_grid_test(qvac_grid_prefill_admission_blocked_smoke
  runtime/prefill_admission_blocked_smoke.cpp INCLUDES "${S}/include")
target_sources(qvac_grid_prefill_admission_blocked_smoke PRIVATE
  "${S}/src/scheduler/scheduler.cpp")
qvac_grid_test(qvac_grid_mamba_extend_capacity_smoke runtime/mamba_extend_capacity_smoke.cpp
  INCLUDES "${S}/include")
target_sources(qvac_grid_mamba_extend_capacity_smoke PRIVATE
  "${S}/src/mem_cache/allocation_sizing.cpp"
  "${S}/src/mem_cache/hybrid_prefix_cache.cpp"
  ${QVAC_GRID_UNIFIED_RADIX_CACHE_SOURCES})
target_link_libraries(qvac_grid_mamba_extend_capacity_smoke PRIVATE qvac_grid_cache_controller)
qvac_grid_test(qvac_grid_scheduler_smoke runtime/scheduler_smoke.cpp LINK ${R}
  DEFINES QVAC_GRID_FORWARD_BATCH_HEADER="${S}/include/qvac_grid/model_executor/forward_batch.h")
qvac_grid_test(qvac_grid_request_ownership_smoke runtime/request_ownership_smoke.cpp LINK ${R})
qvac_grid_test(qvac_grid_scheduler_loop_smoke runtime/scheduler_loop_smoke.cpp LINK ${R})
qvac_grid_test(qvac_grid_retraction_protocol_smoke runtime/retraction_protocol_smoke.cpp
  LINK qvac_grid_http_frontend ${R} INCLUDES "${S}/src/entrypoints/openai")
add_test(NAME qvac_grid_retraction_protocol_smoke COMMAND qvac_grid_retraction_protocol_smoke)
set_tests_properties(qvac_grid_retraction_protocol_smoke PROPERTIES LABELS "cpu;runtime;http;scheduler")
qvac_grid_test(qvac_grid_multimodal_validation_smoke runtime/multimodal_validation_smoke.cpp
  LINK qvac_grid_http_frontend ${R} INCLUDES "${S}/src/entrypoints/openai")
add_test(NAME qvac_grid_multimodal_validation_smoke COMMAND qvac_grid_multimodal_validation_smoke
  "${CMAKE_CURRENT_SOURCE_DIR}/deepseek/data/deepseek_v4_chat_golden.json")
set_tests_properties(qvac_grid_multimodal_validation_smoke PROPERTIES LABELS "cpu;runtime;http;multimodal")
qvac_grid_test(qvac_grid_scheduler_overlap_order_replay
  runtime/scheduler_overlap_order_replay.cpp LINK ${R})
qvac_grid_test(qvac_grid_scheduler_loop_release_smoke runtime/scheduler_loop_release_smoke.cpp
  LINK ${R} ${CMAKE_DL_LIBS})
add_test(NAME qvac_grid_hicache_scheduler_cuda
  COMMAND qvac_grid_scheduler_loop_release_smoke --hicache)
set_tests_properties(qvac_grid_hicache_scheduler_cuda PROPERTIES
  LABELS "gpu;runtime;scheduler;memory;hicache" SKIP_RETURN_CODE 77)
add_test(NAME qvac_grid_hicache_serving_stress
  COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/integration/hicache_serving_stress.py)
set_tests_properties(qvac_grid_hicache_serving_stress PROPERTIES
  LABELS "gpu;runtime;http;memory;hicache;upstream" SKIP_RETURN_CODE 77 TIMEOUT 3600)
qvac_grid_test(qvac_grid_scheduler_ipc_smoke runtime/scheduler_ipc_smoke.cpp LINK ${R}
  INCLUDES ${QVAC_GRID_MSGPACK_INCLUDE_DIR})
qvac_grid_test(qvac_grid_rank_consensus_checker_smoke runtime/rank_consensus_checker_smoke.cpp
  LINK ${R})
qvac_grid_test(qvac_grid_linear_collectives_process_smoke runtime/nccl_process_rank_smoke.cpp LINK ${R}
  DEFINES QVAC_GRID_TEST_LINEAR_COLLECTIVES=1
  INCLUDES ${QVAC_GRID_CUDA_INCLUDE_DIR} ${NCCL_INCLUDE_DIR})
qvac_grid_test(qvac_grid_nccl_process_rank_smoke runtime/nccl_process_rank_smoke.cpp LINK ${R}
  INCLUDES ${QVAC_GRID_CUDA_INCLUDE_DIR} ${NCCL_INCLUDE_DIR})
qvac_grid_test(qvac_grid_spec_tp_sync_process_smoke runtime/nccl_process_rank_smoke.cpp LINK ${R}
  DEFINES QVAC_GRID_TEST_SPEC_TP_SYNC=1
  INCLUDES ${QVAC_GRID_CUDA_INCLUDE_DIR} ${NCCL_INCLUDE_DIR})
qvac_grid_test(qvac_grid_model_runner_collectives_smoke runtime/model_runner_collectives_smoke.cpp LINK ${R})
qvac_grid_test(qvac_grid_model_runner_memory_profile_smoke
  runtime/model_runner_memory_profile_smoke.cpp LINK ${R}
  INCLUDES ${QVAC_GRID_CUDA_INCLUDE_DIR} ${NCCL_INCLUDE_DIR})
qvac_grid_test(qvac_grid_flashinfer_allreduce_process_smoke runtime/nccl_process_rank_smoke.cpp LINK ${R}
  INCLUDES ${QVAC_GRID_CUDA_INCLUDE_DIR} ${NCCL_INCLUDE_DIR})
qvac_grid_test(qvac_grid_custom_all_reduce_v2_process_smoke runtime/nccl_process_rank_smoke.cpp
  LINK ${R} INCLUDES ${QVAC_GRID_CUDA_INCLUDE_DIR} ${NCCL_INCLUDE_DIR})
qvac_grid_test(qvac_grid_symm_mem_process_smoke runtime/symm_mem_process_smoke.cpp
  LINK ${R} INCLUDES ${QVAC_GRID_CUDA_INCLUDE_DIR} ${NCCL_INCLUDE_DIR})
qvac_grid_test(qvac_grid_symmetric_all_to_all_process_smoke runtime/symmetric_all_to_all_process_smoke.cpp
  LINK ${R} INCLUDES ${QVAC_GRID_CUDA_INCLUDE_DIR} ${NCCL_INCLUDE_DIR})
qvac_grid_test(qvac_grid_expert_layout_peer_process_smoke runtime/expert_layout_peer_process_smoke.cpp
  LINK ${R} INCLUDES ${QVAC_GRID_CUDA_INCLUDE_DIR} ${NCCL_INCLUDE_DIR})
qvac_grid_test(qvac_grid_symm_workspace_config_smoke runtime/symm_workspace_config_smoke.cpp LINK ${R})
add_test(NAME qvac_grid_symm_workspace_config_smoke COMMAND qvac_grid_symm_workspace_config_smoke)
set_tests_properties(qvac_grid_symm_workspace_config_smoke PROPERTIES LABELS "cpu;distributed")
add_test(NAME qvac_grid_custom_all_reduce_v2_abi COMMAND ${Python3_EXECUTABLE}
  "${PROJECT_SOURCE_DIR}/tests/kernels/custom_all_reduce_v2_abi_test.py")
set_tests_properties(qvac_grid_custom_all_reduce_v2_abi PROPERTIES LABELS "cpu;distributed;kernels;abi")
qvac_grid_test(qvac_grid_custom_all_reduce_v2_dispatch_smoke
  runtime/custom_all_reduce_v2_dispatch_smoke.cpp
  LINK ${R} INCLUDES ${QVAC_GRID_CUDA_INCLUDE_DIR} ${NCCL_INCLUDE_DIR})

# Kernels: loading and launching the packaged AOT modules and cubins.
qvac_grid_test(qvac_grid_activation_math_smoke kernels/activation_math_smoke.cpp LINK ${R})
qvac_grid_test(qvac_grid_aot_bridge_smoke kernels/aot_bridge_smoke.cpp LINK ${R})
qvac_grid_test(qvac_grid_aot_kernel_package_smoke kernels/aot_kernel_package_smoke.cpp LINK ${R})
qvac_grid_test(qvac_grid_deep_gemm_aot_smoke kernels/deep_gemm_aot_smoke.cpp LINK ${R})
qvac_grid_test(qvac_grid_deep_gemm_bf16_config_smoke kernels/deep_gemm_bf16_config_smoke.cpp LINK ${R})
qvac_grid_test(qvac_grid_deep_gemm_fp8_config_smoke kernels/deep_gemm_fp8_config_smoke.cpp LINK ${R})
qvac_grid_test(qvac_grid_deep_gemm_sm100_fp8_config_smoke kernels/deep_gemm_sm100_fp8_config_smoke.cpp LINK ${R})
qvac_grid_test(qvac_grid_deep_gemm_bf16_smoke kernels/deep_gemm_bf16_smoke.cpp LINK ${R})
qvac_grid_test(qvac_grid_flash_mla_aot_smoke kernels/flash_mla_aot_smoke.cpp LINK ${R})
qvac_grid_test(qvac_grid_deepseek_aot_ops_smoke kernels/deepseek_aot_ops_smoke.cpp LINK ${R})
qvac_grid_test(qvac_grid_deepseek_dspark_markov_replay kernels/deepseek_dspark_markov_replay.cpp LINK ${R})
qvac_grid_test(qvac_grid_deepseek_dspark_stage_boundary_replay kernels/deepseek_dspark_stage_boundary_replay.cpp LINK ${R})
qvac_grid_test(qvac_grid_deepseek_dspark_swa_indices_replay kernels/deepseek_dspark_swa_indices_replay.cpp LINK ${R})
qvac_grid_test(qvac_grid_deepseek_indexer_gather_smoke kernels/deepseek_indexer_gather_smoke.cpp LINK ${R})
qvac_grid_test(qvac_grid_deepseek_compress_decode_metadata_smoke kernels/deepseek_compress_decode_metadata_smoke.cpp LINK ${R})
qvac_grid_test(qvac_grid_deepseek_moe_align_smoke kernels/deepseek_moe_align_smoke.cpp LINK ${R})
qvac_grid_test(qvac_grid_fp8_ue8m0_linear_smoke kernels/fp8_ue8m0_linear_smoke.cpp LINK ${R})
qvac_grid_test(qvac_grid_fp8_ue8m0_mn_major_bitwise kernels/fp8_ue8m0_mn_major_bitwise.cpp LINK ${R})
qvac_grid_test(qvac_grid_fp8_ue8m0_deepgemm_sm100_smoke kernels/fp8_ue8m0_deepgemm_sm100_smoke.cpp LINK ${R})
qvac_grid_test(qvac_grid_fp8_deepgemm_sm100_layout_bench kernels/fp8_deepgemm_sm100_layout_bench.cpp LINK ${R})
qvac_grid_test(qvac_grid_dsv4_topk_v2_dual_smoke kernels/dsv4_topk_v2_dual_smoke.cpp LINK ${R})
qvac_grid_test(qvac_grid_flash_mla_legacy_smoke kernels/flash_mla_legacy_smoke.cpp LINK ${R})
qvac_grid_test(qvac_grid_rounded_swiglu_smoke kernels/rounded_swiglu_smoke.cpp LINK ${R})
qvac_grid_test(qvac_grid_marlin_moe_align_smoke kernels/marlin_moe_align_smoke.cpp LINK ${R})
qvac_grid_test(qvac_grid_nvfp4_humming_moe kernels/nvfp4_humming_moe.cpp LINK ${R})
qvac_grid_test(qvac_grid_humming_moe_smoke kernels/humming_moe_smoke.cpp LINK ${R})
qvac_grid_test(qvac_grid_humming_launcher_smoke runtime/humming_launcher_smoke.cpp LINK ${R})
qvac_grid_test(qvac_grid_gdn_rmsnorm_gate_smoke kernels/gdn_rmsnorm_gate_smoke.cpp LINK ${R})
qvac_grid_test(qvac_grid_triton_specialization_smoke kernels/triton_specialization_smoke.cpp LINK ${R})
qvac_grid_test(qvac_grid_flashinfer_allreduce_tuning_smoke runtime/flashinfer_allreduce_tuning_smoke.cpp LINK ${R}
  DEFINES QVAC_GRID_FLASHINFER_ALLREDUCE_TABLE="${S}/kernels/packages/sm90/deepseek_v41_tp8/flashinfer_allreduce.json"
          QVAC_GRID_FLASHINFER_ALLREDUCE_TABLE_TP4="${S}/kernels/packages/sm90/deepseek_v4_tp4/flashinfer_allreduce.json")
qvac_grid_test(qvac_grid_marlin_packed_rows_cpu layers/marlin_packed_rows.cpp LINK ${R})
add_test(NAME qvac_grid_marlin_packed_rows_cpu COMMAND qvac_grid_marlin_packed_rows_cpu)
set_tests_properties(qvac_grid_marlin_packed_rows_cpu PROPERTIES LABELS "cpu;layers;moe")
qvac_grid_test(qvac_grid_marlin_moe_block_size_smoke runtime/marlin_moe_block_size_smoke.cpp LINK ${R}
  DEFINES QVAC_GRID_MARLIN_MOE_TABLE="${S}/kernels/packages/sm90/deepseek_v41_tp8/marlin_moe.json")
qvac_grid_test(qvac_grid_dp_token_counts_replay kernels/dp_token_counts_replay.cpp LINK ${R})
add_test(NAME qvac_grid_dp_token_counts_replay COMMAND qvac_grid_dp_token_counts_replay)
set_tests_properties(qvac_grid_dp_token_counts_replay PROPERTIES
  LABELS "gpu;runtime;distributed;kernels" SKIP_RETURN_CODE 77 TIMEOUT 300)
qvac_grid_test(qvac_grid_aot_package_load_smoke kernels/aot_package_load_smoke.cpp LINK ${R})
qvac_grid_test(qvac_grid_aot_library_isolation_smoke kernels/aot_library_isolation_smoke.cpp LINK ${R})
foreach(kind 1 2)
  add_library(qvac_grid_aot_library_isolation_${kind} MODULE kernels/aot_library_isolation/module.cpp)
  target_compile_definitions(qvac_grid_aot_library_isolation_${kind} PRIVATE QVAC_GRID_ISOLATION_KIND=${kind})
  # Keep calls between exported functions interposable, as in the FlashInfer
  # modules, so the test fails when the loader lets one module bind another's.
  target_compile_options(qvac_grid_aot_library_isolation_${kind} PRIVATE -O2 -fsemantic-interposition)
  set_target_properties(qvac_grid_aot_library_isolation_${kind} PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}/aot_library_isolation")
  add_dependencies(qvac_grid_aot_library_isolation_smoke qvac_grid_aot_library_isolation_${kind})
endforeach()
if(QVAC_GRID_ENABLE_QSA_AOT)
  qvac_grid_test(qvac_grid_flashinfer_gdn_prefill_smoke kernels/flashinfer_gdn_prefill_smoke.cpp
    NO_OPT LINK ${R} qvac_grid_checkpoint)
endif()

# Qwen4Exp model components and serving path.
qvac_grid_test(qvac_grid_qwen_model_config_smoke qwen4_exp/qwen_model_config_smoke.cpp LINK qvac_grid_checkpoint)
qvac_grid_test(qvac_grid_qwen_runtime_topology_smoke qwen4_exp/qwen_runtime_topology_smoke.cpp
  DEFINES
    QVAC_GRID_QWEN_GENERATION_SOURCE="${S}/src/models/qwen4_exp/qwen_generation.cpp"
    QVAC_GRID_SCHEDULER_PROCESS_SOURCE="${S}/src/managers/scheduler_process.cpp"
    QVAC_GRID_SCHEDULER_ENGINE_SOURCE="${S}/src/managers/scheduler_engine.cpp"
    QVAC_GRID_SCHEDULER_LOOP_SOURCE="${S}/src/managers/scheduler_loop.cpp"
    QVAC_GRID_QWEN_DECODE_GRAPH_SOURCE="${S}/src/models/qwen4_exp/qwen_decode_cuda_graph.cpp"
    QVAC_GRID_CUDA_GRAPH_RUNNER_SOURCE="${S}/src/model_executor/cuda_graph_runner.cpp"
    QVAC_GRID_RANK_WORKER_SOURCE="${S}/src/entrypoints/rank_worker.cpp"
    QVAC_GRID_QWEN_RANK_WORKER_HEADER="${S}/include/qvac_grid/models/qwen4_exp/qwen_rank_worker.h"
    QVAC_GRID_MODEL_RUNNER_SOURCE="${S}/src/model_executor/model_runner.cpp"
    QVAC_GRID_MODEL_RUNNER_HEADER="${S}/include/qvac_grid/model_executor/model_runner.h"
    QVAC_GRID_QWEN_EXECUTABLE_MODEL_HEADER="${S}/include/qvac_grid/models/qwen4_exp/qwen_executable_model.h"
    QVAC_GRID_EAGLE_WORKER_SOURCE="${S}/src/speculative/eagle_worker.cpp"
    QVAC_GRID_EAGLE_SAMPLE_SOURCE="${S}/src/speculative/eagle_sample.cpp"
    QVAC_GRID_QWEN_EXECUTABLE_MODEL_SOURCE="${S}/src/models/qwen4_exp/qwen_executable_model.cpp"
    QVAC_GRID_NCCL_GROUP_SOURCE="${S}/src/distributed/nccl_group.cpp"
    QVAC_GRID_PROJECT_CMAKE_SOURCE="${S}/CMakeLists.txt")
qvac_grid_test(qvac_grid_qwen_tp_model_worker_smoke qwen4_exp/qwen_tp_model_worker_smoke.cpp LINK ${R})
qvac_grid_test(qvac_grid_qwen_dp_attention_smoke qwen4_exp/qwen_dp_attention_smoke.cpp LINK ${R})
qvac_grid_test(qvac_grid_qwen_router_smoke qwen4_exp/qwen_router_smoke.cpp LINK ${R})
qvac_grid_test(qvac_grid_qwen_positions_smoke qwen4_exp/qwen_positions_smoke.cpp
  LINK ${TORCH_LIBRARIES} INCLUDES "${PROJECT_SOURCE_DIR}/include")
qvac_grid_test(qvac_grid_qwen_hyperconnection_smoke qwen4_exp/qwen_hyperconnection_smoke.cpp LINK ${R})
qvac_grid_test(qvac_grid_hc_fused_kernels_bitwise qwen4_exp/hc_fused_kernels_bitwise.cpp LINK ${R})
qvac_grid_test(qvac_grid_qwen_gated_delta_smoke qwen4_exp/qwen_gated_delta_smoke.cpp LINK ${R})
qvac_grid_test(qvac_grid_qwen_gated_delta_prefill_smoke qwen4_exp/qwen_gated_delta_prefill_smoke.cpp LINK ${R})
qvac_grid_test(qvac_grid_qwen_extend_track_smoke qwen4_exp/qwen_extend_track_smoke.cpp LINK ${R})
qvac_grid_test(qvac_grid_qwen_speculative_commit_smoke
  qwen4_exp/qwen_speculative_commit_smoke.cpp LINK ${R})
qvac_grid_test(qvac_grid_gdn_tuple_verify_replay
  kernels/gdn_tuple_verify_replay.cpp LINK ${R})
qvac_grid_test(qvac_grid_qwen_full_attention_prepare_smoke qwen4_exp/qwen_full_attention_prepare_smoke.cpp
  LINK ${R})
qvac_grid_test(qvac_grid_qwen_cutlass_moe_smoke qwen4_exp/qwen_cutlass_moe_smoke.cpp LINK ${R})
qvac_grid_test(qvac_grid_qwen_moe_graph_smoke qwen4_exp/qwen_moe_graph_smoke.cpp LINK ${R})
qvac_grid_test(qvac_grid_qwen_filtered_activation_smoke qwen4_exp/qwen_filtered_activation_smoke.cpp LINK ${R})
qvac_grid_test(qvac_grid_qwen_tp_qsa_graph_smoke qwen4_exp/qwen_tp_qsa_graph_smoke.cpp LINK ${R})
qvac_grid_test(qvac_grid_qwen_shared_expert_smoke qwen4_exp/qwen_shared_expert_smoke.cpp LINK ${R})
qvac_grid_test(qvac_grid_qwen_ple_smoke qwen4_exp/qwen_ple_smoke.cpp LINK ${R})

# DeepSeek V4 model components and serving path.
qvac_grid_test(qvac_grid_deepseek_v4_model_config_smoke deepseek/deepseek_v4_model_config_smoke.cpp
  LINK qvac_grid_checkpoint)
qvac_grid_test(qvac_grid_deepseek_v4_weight_schema_smoke deepseek/deepseek_v4_weight_schema_smoke.cpp
  LINK qvac_grid_checkpoint)
qvac_grid_test(qvac_grid_deepseek_v4_cache_layout_smoke deepseek/deepseek_v4_cache_layout_smoke.cpp
  LINK qvac_grid_checkpoint)
qvac_grid_test(qvac_grid_deepseek_v4_weights_smoke deepseek/deepseek_v4_weights_smoke.cpp LINK ${R})
qvac_grid_test(qvac_grid_deepseek_v4_linear_smoke deepseek/deepseek_v4_linear_smoke.cpp LINK ${R})
qvac_grid_test(qvac_grid_fp8_block32_replay deepseek/fp8_block32_replay.cpp LINK ${R})
qvac_grid_test(qvac_grid_fp8_linear_method_smoke deepseek/fp8_linear_method_smoke.cpp LINK ${R})
qvac_grid_test(qvac_grid_deepseek_v4_hyperconnection_smoke deepseek/deepseek_v4_hyperconnection_smoke.cpp
  LINK ${R})
qvac_grid_test(qvac_grid_deepseek_v4_mhc_prewarm_smoke deepseek/deepseek_v4_mhc_prewarm_smoke.cpp
  LINK ${R})
qvac_grid_test(qvac_grid_deepseek_v4_model_boundary_smoke deepseek/deepseek_v4_model_boundary_smoke.cpp
  LINK ${R})
qvac_grid_test(qvac_grid_deepseek_v4_attention_smoke deepseek/deepseek_v4_attention_smoke.cpp LINK ${R})
qvac_grid_test(qvac_grid_deepseek_v4_moe_smoke deepseek/deepseek_v4_moe_smoke.cpp LINK ${R})
qvac_grid_test(qvac_grid_deepseek_v4_nonhash_route_smoke deepseek/deepseek_v4_nonhash_route_smoke.cpp
  LINK ${R})
qvac_grid_test(qvac_grid_deepseek_v4_model_tp4_process_smoke
  deepseek/deepseek_v4_model_tp4_process_smoke.cpp LINK ${R})
qvac_grid_test(qvac_grid_deepseek_v4_dspark_smoke deepseek/deepseek_v4_dspark_smoke.cpp LINK ${R})
qvac_grid_test(qvac_grid_deepseek_v4_graph_metadata_smoke deepseek/deepseek_v4_graph_metadata_smoke.cpp
  LINK ${R})
qvac_grid_test(qvac_grid_deepseek_v4_kv_pool_smoke deepseek/deepseek_v4_kv_pool_smoke.cpp LINK ${R})
qvac_grid_test(qvac_grid_deepseek_v4_request_cache_smoke deepseek/deepseek_v4_request_cache_smoke.cpp
  LINK ${R})
qvac_grid_test(qvac_grid_deepseek_v4_weight_loader_smoke deepseek/deepseek_v4_weight_loader_smoke.cpp
  LINK ${R} ${CMAKE_DL_LIBS})
qvac_grid_test(qvac_grid_deepseek_tool_prompt_parity deepseek/deepseek_tool_prompt_parity.cpp LINK ${R})

# Tests that need the packaged QSA indexer and tvm-ffi modules.
if(QVAC_GRID_ENABLE_QSA_AOT)
  qvac_grid_test(qvac_grid_qwen_generation_smoke qwen4_exp/qwen_generation_smoke.cpp LINK ${R} QSA
    DEPENDS qvac_grid_rank_worker)
  qvac_grid_test(qvac_grid_model_runner_smoke runtime/model_runner_smoke.cpp LINK ${R} QSA)
  qvac_grid_test(qvac_grid_http_response_shape_smoke runtime/http_response_shape_smoke.cpp OPT -O2
    LINK qvac_grid_http_frontend ${R})
  qvac_grid_test(qvac_grid_http_tool_schema_smoke runtime/http_tool_schema_smoke.cpp OPT -O2
    LINK qvac_grid_http_frontend ${R})
  qvac_grid_test(qvac_grid_http_backpressure_smoke runtime/http_backpressure_smoke.cpp OPT -O2
    LINK qvac_grid_http_frontend ${R})
  qvac_grid_test(qvac_grid_server_memory_args_smoke runtime/server_memory_args_smoke.cpp
    LINK ${R})
  qvac_grid_test(qvac_grid_deepseek_chat_recipe_parity deepseek/deepseek_chat_recipe_parity.cpp
    OPT -O2 LINK qvac_grid_http_frontend ${R})
  qvac_grid_test(qvac_grid_qsa_attn_backend_smoke runtime/qsa_attn_backend_smoke.cpp LINK ${R})
  qvac_grid_test(qvac_grid_qwen_qsa_indexer_smoke qwen4_exp/qwen_qsa_indexer_smoke.cpp LINK ${R} QSA)
  qvac_grid_test(qvac_grid_qwen_qsa_attention_decode_smoke qwen4_exp/qwen_qsa_attention_decode_smoke.cpp
    LINK ${R} QSA)
  qvac_grid_test(qvac_grid_qsa_compact_cubin_smoke kernels/qsa_compact_cubin_smoke.cpp LINK ${R} QSA)
  qvac_grid_test(qvac_grid_qsa_decode_graph_metadata_smoke
    kernels/qsa_decode_graph_metadata_smoke.cpp LINK ${R} QSA)
  qvac_grid_test(qvac_grid_qsa_deterministic_topk_smoke runtime/qsa_deterministic_topk_smoke.cpp
    LINK ${R} ${CMAKE_DL_LIBS})
  qvac_grid_test(qvac_grid_qsa_attention_graph_pack_smoke kernels/qsa_attention_graph_pack_smoke.cpp
    LINK ${R} QSA)
  qvac_grid_test(qvac_grid_qsa_batch_decode_smoke kernels/qsa_batch_decode_smoke.cpp LINK ${R} QSA)
  qvac_grid_test(qvac_grid_qsa_split_k_decode_smoke kernels/qsa_split_k_decode_smoke.cpp LINK ${R} QSA)
  qvac_grid_test(qvac_grid_qwen_qsa_attention_prefill_smoke qwen4_exp/qwen_qsa_attention_prefill_smoke.cpp
    LINK ${R} QSA)
  qvac_grid_test(qvac_grid_qsa_deferred_workspace_smoke kernels/qsa_deferred_workspace_smoke.cpp
    LINK ${R} QSA)
endif()

qvac_grid_test(qvac_grid_local_collectives_smoke qwen3_5/local_collectives_smoke.cpp LINK ${R})
qvac_grid_test(qvac_grid_autotune_tp_smoke qwen3_5/autotune_tp_smoke.cpp LINK ${R})
qvac_grid_test(qvac_grid_autotune_device_tables_smoke kernels/autotune_device_tables_smoke.cpp LINK ${R})
qvac_grid_test(qvac_grid_qwen3_5_tp_config_smoke
  qwen3_5/qwen3_5_tp_config_smoke.cpp LINK qvac_grid_checkpoint)
qvac_grid_test(qvac_grid_linear_partition_smoke
  qwen3_5/linear_partition_smoke.cpp LINK ${R})
qvac_grid_test(qvac_grid_linear_weight_loader_replay
  layers/linear_weight_loader_replay.cpp LINK ${R})
qvac_grid_test(qvac_grid_quant_method_selection_replay
  layers/quant_method_selection_replay.cpp LINK ${R})
qvac_grid_test(qvac_grid_glm5_next_quant_mapper_probe
  glm5_next/quant_mapper_probe.cpp LINK ${R})
add_test(NAME qvac_grid_weight_name_mapper_differential COMMAND ${Python3_EXECUTABLE}
  "${CMAKE_CURRENT_SOURCE_DIR}/layers/weight_name_mapper_differential.py"
  $<TARGET_FILE:qvac_grid_quant_method_selection_replay>
  $<TARGET_FILE:qvac_grid_glm5_next_quant_mapper_probe>)
set_tests_properties(qvac_grid_weight_name_mapper_differential PROPERTIES
  LABELS "cpu;layers;quantization;upstream;differential" SKIP_RETURN_CODE 77 TIMEOUT 180)
qvac_grid_test(qvac_grid_vocab_parallel_replay
  layers/vocab_parallel_replay.cpp LINK ${R})

# Qwen3.5 (Qwen3_5ForConditionalGeneration / Qwen3_5ForCausalLM) components and serving path.
qvac_grid_test(qvac_grid_qwen3_5_attention_selection_smoke
  qwen3_5/qwen3_5_attention_selection_smoke.cpp LINK qvac_grid_checkpoint)
qvac_grid_test(qvac_grid_qwen3_5_config_smoke qwen3_5/qwen3_5_config_smoke.cpp LINK ${R})
qvac_grid_test(qvac_grid_modelopt_fp8_linear_fixture_smoke qwen3_5/modelopt_fp8_linear_fixture_smoke.cpp LINK ${R})
qvac_grid_test(qvac_grid_qwen3_5_decoder_layer_smoke qwen3_5/qwen3_5_decoder_layer_smoke.cpp LINK ${R})
qvac_grid_test(qvac_grid_dense_gated_mlp_graph_smoke qwen3_5/dense_gated_mlp_graph_smoke.cpp LINK ${R})
qvac_grid_test(qvac_grid_dense_gated_mlp_fixture_smoke qwen3_5/dense_gated_mlp_fixture_smoke.cpp LINK ${R})
qvac_grid_test(qvac_grid_gemma_rms_norm_fixture_smoke qwen3_5/gemma_rms_norm_fixture_smoke.cpp LINK ${R})
qvac_grid_test(qvac_grid_qwen3_5_boundary_fixture_smoke qwen3_5/qwen3_5_boundary_fixture_smoke.cpp LINK ${R})
qvac_grid_test(qvac_grid_gated_full_attention_fixture_smoke qwen3_5/gated_full_attention_fixture_smoke.cpp LINK ${R})
qvac_grid_test(qvac_grid_gdn_recurrent_extend_smoke kernels/gdn_recurrent_extend_smoke.cpp LINK ${R})
qvac_grid_test(qvac_grid_gdn_replayssm_spec_replay kernels/gdn_replayssm_spec_replay.cpp LINK ${R})
qvac_grid_test(qvac_grid_qwen_mtp_input_fusion_smoke layers/qwen_mtp_input_fusion_smoke.cpp LINK ${R})
qvac_grid_test(qvac_grid_gated_delta_layer_smoke layers/gated_delta_layer_smoke.cpp LINK ${R})
qvac_grid_test(qvac_grid_gated_delta_parameters_smoke
  layers/gated_delta_parameters_smoke.cpp LINK ${R})
qvac_grid_test(qvac_grid_gated_delta_input_projection_smoke
  qwen3_5/gated_delta_input_projection_smoke.cpp LINK ${R})
qvac_grid_test(qvac_grid_gated_delta_net_fixture_smoke qwen3_5/gated_delta_net_fixture_smoke.cpp LINK ${R})
qvac_grid_test(qvac_grid_qwen3_5_greedy_smoke qwen3_5/qwen3_5_greedy_smoke.cpp LINK ${R})

qvac_grid_test(qvac_grid_fixed_shape_native ../tools/benchmark/fixed_shape_native.cpp LINK ${R})
qvac_grid_test(qvac_grid_piecewise_graph_pool_smoke runtime/piecewise_graph_pool_smoke.cpp LINK ${R})
qvac_grid_test(qvac_grid_graph_memory_pool runtime/graph_memory_pool_test.cpp LINK ${R})
qvac_grid_test(qvac_grid_breakable_cuda_graph_smoke runtime/breakable_cuda_graph_smoke.cpp LINK ${R})
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  qvac_grid_test(qvac_grid_cuda_graph_instantiate_failure
    runtime/cuda_graph_instantiate_failure.cpp LINK ${R} ${CMAKE_DL_LIBS})
  set_target_properties(qvac_grid_cuda_graph_instantiate_failure PROPERTIES ENABLE_EXPORTS ON)
endif()
qvac_grid_test(qvac_grid_optimized_collectives_smoke qwen3_5/optimized_collectives_smoke.cpp LINK ${R})
qvac_grid_test(qvac_grid_custom_all_reduce_v2_smoke qwen3_5/custom_all_reduce_v2_smoke.cpp LINK ${R})
# The SM10x CustomAllReduceV2 table (target sm103), generated from the SGLang
# source as tools/aot/build_package.py generates a package's.
if(Python3_FOUND)
  if(NOT DEFINED QVAC_GRID_SGLANG_SOURCE_DIR)
    qvac_grid_fetch_sglang(QVAC_GRID_SGLANG_SOURCE_DIR)
  endif()
  set(QVAC_GRID_TEST_CAR_V2_TABLE "${CMAKE_CURRENT_BINARY_DIR}/custom_all_reduce_v2_sm103.json")
  add_custom_command(OUTPUT "${QVAC_GRID_TEST_CAR_V2_TABLE}"
    COMMAND "${Python3_EXECUTABLE}" "${S}/tools/aot/custom_all_reduce_v2_config.py"
      --sglang-source "${QVAC_GRID_SGLANG_SOURCE_DIR}" --target sm103
      --output "${QVAC_GRID_TEST_CAR_V2_TABLE}"
    DEPENDS "${S}/tools/aot/custom_all_reduce_v2_config.py"
    VERBATIM)
  add_custom_target(qvac_grid_custom_all_reduce_v2_sm103_table
    DEPENDS "${QVAC_GRID_TEST_CAR_V2_TABLE}")
  qvac_grid_test(qvac_grid_custom_all_reduce_v2_config_smoke runtime/custom_all_reduce_v2_config_smoke.cpp
    LINK ${R} DEPENDS qvac_grid_custom_all_reduce_v2_sm103_table
    DEFINES QVAC_GRID_CUSTOM_ALL_REDUCE_V2_TABLE="${QVAC_GRID_TEST_CAR_V2_TABLE}")
endif()

qvac_grid_test(qvac_grid_controlled_sampling_native ../tools/benchmark/controlled_sampling_native.cpp LINK ${R})
qvac_grid_test(qvac_grid_fp8_expert_layout_contract layers/fp8_expert_layout_contract.cpp LINK ${R})
qvac_grid_test(qvac_grid_mxfp8_layout_contract layers/mxfp8_layout_contract.cpp LINK ${R})
qvac_grid_test(qvac_grid_sampler_replay runtime/sampler_replay.cpp LINK ${R})
qvac_grid_test(qvac_grid_sampling_replay runtime/sampling_replay.cpp LINK ${R})
qvac_grid_test(qvac_grid_backend_replay layers/backend_replay.cpp LINK ${R})
qvac_grid_test(qvac_grid_verify_coins_replay runtime/verify_coins_replay.cpp LINK ${R})

qvac_grid_test(qvac_grid_triton_large_kv_index_smoke qwen3_5/triton_large_kv_index_smoke.cpp LINK ${R})

qvac_grid_test(qvac_grid_flashinfer_runtime_smoke runtime/flashinfer_runtime_smoke.cpp LINK ${R})
qvac_grid_test(qvac_grid_gpu_timer_span_smoke runtime/gpu_timer_span_smoke.cpp LINK ${R})

qvac_grid_test(qvac_grid_batch_invariant_smoke kernels/batch_invariant_smoke.cpp LINK ${R})

qvac_grid_test(qvac_grid_logits_processor_replay
  layers/logits_processor_replay.cpp LINK ${R})
qvac_grid_test(qvac_grid_dp_logits_probe runtime/dp_logits_probe.cpp LINK ${R})
add_test(NAME qvac_grid_dp_logits_metadata_smoke COMMAND qvac_grid_dp_logits_probe)
set_tests_properties(qvac_grid_dp_logits_metadata_smoke PROPERTIES LABELS "cpu;runtime;layers;distributed")
add_test(NAME qvac_grid_dp_logits_differential COMMAND ${Python3_EXECUTABLE}
  "${S}/tests/runtime/dp_logits_differential.py" $<TARGET_FILE:qvac_grid_dp_logits_probe>)
set_tests_properties(qvac_grid_dp_logits_differential PROPERTIES
  LABELS "cpu;runtime;layers;distributed;upstream" SKIP_RETURN_CODE 77 TIMEOUT 120)
add_test(NAME qvac_grid_dp_vocab_differential COMMAND ${Python3_EXECUTABLE}
  "${S}/tests/runtime/dp_vocab_differential.py" $<TARGET_FILE:qvac_grid_dp_logits_probe>)
set_tests_properties(qvac_grid_dp_vocab_differential PROPERTIES
  LABELS "cpu;runtime;layers;distributed;upstream" SKIP_RETURN_CODE 77 TIMEOUT 120)
qvac_grid_test(qvac_grid_logits_output_rows_smoke
  layers/logits_output_rows_smoke.cpp LINK ${R})
add_test(NAME qvac_grid_logits_output_rows_smoke COMMAND qvac_grid_logits_output_rows_smoke)
set_tests_properties(qvac_grid_logits_output_rows_smoke PROPERTIES LABELS "cpu;runtime;layers")
qvac_grid_test(qvac_grid_graph_shared_output_smoke
  layers/graph_shared_output_smoke.cpp LINK ${R})
add_test(NAME qvac_grid_graph_shared_output_smoke COMMAND qvac_grid_graph_shared_output_smoke)
set_tests_properties(qvac_grid_graph_shared_output_smoke PROPERTIES LABELS "cpu;runtime;layers")

qvac_grid_test(qvac_grid_gdn_extend_plan_smoke layers/gdn_extend_plan_smoke.cpp LINK ${R})
add_test(NAME qvac_grid_gdn_extend_plan_smoke COMMAND qvac_grid_gdn_extend_plan_smoke)
set_tests_properties(qvac_grid_gdn_extend_plan_smoke PROPERTIES LABELS "cpu;runtime;attention")

qvac_grid_test(qvac_grid_qsa_extend_plan_smoke layers/qsa_extend_plan_smoke.cpp LINK ${R})
add_test(NAME qvac_grid_qsa_extend_plan_smoke COMMAND qvac_grid_qsa_extend_plan_smoke)
set_tests_properties(qvac_grid_qsa_extend_plan_smoke PROPERTIES LABELS "cpu;runtime;attention")

qvac_grid_test(qvac_grid_packed_ngram_plan_smoke layers/packed_ngram_plan_smoke.cpp LINK ${R})
add_test(NAME qvac_grid_packed_ngram_plan_smoke COMMAND qvac_grid_packed_ngram_plan_smoke)
set_tests_properties(qvac_grid_packed_ngram_plan_smoke PROPERTIES LABELS "cpu;runtime;layers")

qvac_grid_test(qvac_grid_rotary_embedding_replay
  layers/rotary_embedding_replay.cpp LINK ${R})

qvac_grid_test(qvac_grid_qwen3_5_weight_loader_replay
  layers/qwen3_5_weight_loader_replay.cpp LINK ${R})
qvac_grid_test(qvac_grid_json_array_tools_smoke runtime/json_array_tools_smoke.cpp
  INCLUDES "${S}/include")


qvac_grid_test(qvac_grid_deepseek_v41_cpu_replay
  deepseek/deepseek_v41_cpu_replay.cpp LINK qvac_grid_checkpoint)
qvac_grid_test(qvac_grid_deepseek_v4_device_pool_replay
  deepseek/deepseek_v4_device_pool_replay.cpp LINK ${R})
add_test(NAME qvac_grid_deepseek_v4_device_pool_target
  COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/deepseek/deepseek_v4_device_pool_differential.py
    $<TARGET_FILE:qvac_grid_deepseek_v4_device_pool_replay>)
set_tests_properties(qvac_grid_deepseek_v4_device_pool_target PROPERTIES
  LABELS "cpu;memory;hicache;upstream" SKIP_RETURN_CODE 77 TIMEOUT 180)
add_test(NAME qvac_grid_deepseek_v41_device_pool_target
  COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/deepseek/deepseek_v4_device_pool_differential.py
    $<TARGET_FILE:qvac_grid_deepseek_v4_device_pool_replay> --low-ratio)
set_tests_properties(qvac_grid_deepseek_v41_device_pool_target PROPERTIES
  LABELS "cpu;memory;hicache;upstream" SKIP_RETURN_CODE 77 TIMEOUT 180)
qvac_grid_test(qvac_grid_deepseek_v41_pool_replay
  deepseek/deepseek_v41_pool_replay.cpp LINK qvac_grid_checkpoint)
add_test(NAME qvac_grid_deepseek_v41_pool_differential
  COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/deepseek/deepseek_v41_pool_differential.py
    $<TARGET_FILE:qvac_grid_deepseek_v41_pool_replay>)
set_tests_properties(qvac_grid_deepseek_v41_pool_differential PROPERTIES
  LABELS "cpu;deepseek;reference" SKIP_RETURN_CODE 77)
qvac_grid_test(qvac_grid_deepseek_v41_nvfp4_weights
  deepseek/deepseek_v41_nvfp4_weights.cpp LINK ${R})
add_test(NAME qvac_grid_deepseek_v41_nvfp4_weights COMMAND qvac_grid_deepseek_v41_nvfp4_weights)
set_tests_properties(qvac_grid_deepseek_v41_nvfp4_weights PROPERTIES LABELS "cpu;deepseek;quantization")

qvac_grid_test(qvac_grid_deepseek_v41_tensor_replay
  deepseek/deepseek_v41_tensor_replay.cpp LINK ${R})

qvac_grid_test(qvac_grid_deepseek_v41_parameters_smoke
  deepseek/deepseek_v41_parameters_smoke.cpp LINK ${R})
add_test(NAME qvac_grid_deepseek_v41_parameters_checkpoint
  COMMAND qvac_grid_deepseek_v41_parameters_smoke)
set_tests_properties(qvac_grid_deepseek_v41_parameters_checkpoint PROPERTIES
  LABELS "cpu;deepseek;reference" SKIP_RETURN_CODE 77)
add_test(NAME qvac_grid_deepseek_v41_parameter_headers
  COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/deepseek/deepseek_v41_parameter_headers.py
    $<TARGET_FILE:qvac_grid_deepseek_v41_parameters_smoke>)
set_tests_properties(qvac_grid_deepseek_v41_parameter_headers PROPERTIES
  LABELS "cpu;deepseek;reference" SKIP_RETURN_CODE 77)
qvac_grid_test(qvac_grid_sqrtsoftplus_router_replay
  layers/sqrtsoftplus_router_replay.cpp LINK ${R})
add_test(NAME qvac_grid_sqrtsoftplus_router_differential
  COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/layers/sqrtsoftplus_router_differential.py
    $<TARGET_FILE:qvac_grid_sqrtsoftplus_router_replay>)
set_tests_properties(qvac_grid_sqrtsoftplus_router_differential PROPERTIES
  LABELS "gpu;layers;reference" SKIP_RETURN_CODE 77)
qvac_grid_test(qvac_grid_deepseek_v41_router_replay
  deepseek/deepseek_v41_router_replay.cpp LINK ${R})
add_test(NAME qvac_grid_deepseek_v41_router_differential
  COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/deepseek/deepseek_v41_router_differential.py
    $<TARGET_FILE:qvac_grid_deepseek_v41_router_replay>)
set_tests_properties(qvac_grid_deepseek_v41_router_differential PROPERTIES
  LABELS "gpu;deepseek;reference" SKIP_RETURN_CODE 77)
qvac_grid_test(qvac_grid_deepseek_v41_parameters_load
  deepseek/deepseek_v41_parameters_load.cpp LINK ${R})
qvac_grid_test(qvac_grid_deepseek_v41_engram_replay
  deepseek/deepseek_v41_engram_replay.cpp LINK ${R})
add_test(NAME qvac_grid_deepseek_v41_engram_differential
  COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/deepseek/deepseek_v41_engram_differential.py
    $<TARGET_FILE:qvac_grid_deepseek_v41_engram_replay>)
set_tests_properties(qvac_grid_deepseek_v41_engram_differential PROPERTIES
  LABELS "gpu;deepseek;reference" SKIP_RETURN_CODE 77)
add_test(NAME qvac_grid_deepseek_v41_checkpoint_load
  COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/deepseek/deepseek_v41_checkpoint_load.py
    $<TARGET_FILE:qvac_grid_deepseek_v41_parameters_load>)
set_tests_properties(qvac_grid_deepseek_v41_checkpoint_load PROPERTIES
  LABELS "gpu;deepseek;integration" SKIP_RETURN_CODE 77)

qvac_grid_test(qvac_grid_deepseek_v41_hc_replay
  deepseek/deepseek_v41_hc_replay.cpp LINK ${R})
add_test(NAME qvac_grid_deepseek_v41_hc_differential
  COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/deepseek/deepseek_v41_hc_differential.py
    $<TARGET_FILE:qvac_grid_deepseek_v41_hc_replay>)
set_tests_properties(qvac_grid_deepseek_v41_hc_differential PROPERTIES
  LABELS "gpu;deepseek;reference" SKIP_RETURN_CODE 77)

qvac_grid_test(qvac_grid_deepseek_v41_compressor_replay
  deepseek/deepseek_v41_compressor_replay.cpp LINK ${R})
add_test(NAME qvac_grid_deepseek_v41_compressor_differential
  COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/deepseek/deepseek_v41_compressor_differential.py
    $<TARGET_FILE:qvac_grid_deepseek_v41_compressor_replay>)
set_tests_properties(qvac_grid_deepseek_v41_compressor_differential PROPERTIES
  LABELS "gpu;deepseek;reference" SKIP_RETURN_CODE 77)

qvac_grid_test(qvac_grid_deepseek_v41_moe_replay
  deepseek/deepseek_v41_moe_replay.cpp LINK ${R})
add_test(NAME qvac_grid_deepseek_v41_moe_differential
  COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/deepseek/deepseek_v41_moe_differential.py
    $<TARGET_FILE:qvac_grid_deepseek_v41_moe_replay>)
set_tests_properties(qvac_grid_deepseek_v41_moe_differential PROPERTIES
  LABELS "gpu;deepseek;reference" SKIP_RETURN_CODE 77)

qvac_grid_test(qvac_grid_deepseek_v41_two_batch_tail
  deepseek/deepseek_v41_two_batch_tail.cpp LINK ${R})
add_test(NAME qvac_grid_deepseek_v41_two_batch_tail COMMAND qvac_grid_deepseek_v41_two_batch_tail)
set_tests_properties(qvac_grid_deepseek_v41_two_batch_tail PROPERTIES
  LABELS "gpu;deepseek;reference" SKIP_RETURN_CODE 77 TIMEOUT 600)

qvac_grid_test(qvac_grid_deepseek_v41_wo_a_token_major
  deepseek/deepseek_v41_wo_a_token_major.cpp LINK ${R})
add_test(NAME qvac_grid_deepseek_v41_wo_a_token_major COMMAND qvac_grid_deepseek_v41_wo_a_token_major)
set_tests_properties(qvac_grid_deepseek_v41_wo_a_token_major PROPERTIES
  LABELS "gpu;deepseek" SKIP_RETURN_CODE 77 TIMEOUT 300)

qvac_grid_test(qvac_grid_deepseek_v41_projection_replay
  deepseek/deepseek_v41_projection_replay.cpp LINK ${R})
add_test(NAME qvac_grid_deepseek_v41_projection_differential
  COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/deepseek/deepseek_v41_projection_differential.py
    $<TARGET_FILE:qvac_grid_deepseek_v41_projection_replay>)
set_tests_properties(qvac_grid_deepseek_v41_projection_differential PROPERTIES
  LABELS "gpu;deepseek;reference" SKIP_RETURN_CODE 77)

qvac_grid_test(qvac_grid_deepseek_v41_norm_trace_replay
  deepseek/deepseek_v41_norm_trace_replay.cpp LINK ${R})
add_test(NAME qvac_grid_deepseek_v41_norm_trace_differential
  COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/deepseek/deepseek_v41_norm_trace_differential.py
    $<TARGET_FILE:qvac_grid_deepseek_v41_norm_trace_replay>)
set_tests_properties(qvac_grid_deepseek_v41_norm_trace_differential PROPERTIES
  LABELS "gpu;deepseek;reference" SKIP_RETURN_CODE 77)
qvac_grid_test(qvac_grid_deepseek_v41_attention_trace_replay
  deepseek/deepseek_v41_attention_trace_replay.cpp LINK ${R})
qvac_grid_test(qvac_grid_deepseek_v41_late_layer_smoke
  deepseek/deepseek_v41_late_layer_smoke.cpp LINK qvac_grid_checkpoint)
add_test(NAME qvac_grid_deepseek_v41_late_layer_smoke COMMAND qvac_grid_deepseek_v41_late_layer_smoke)
set_tests_properties(qvac_grid_deepseek_v41_late_layer_smoke PROPERTIES LABELS "cpu;deepseek")
add_test(NAME qvac_grid_deepseek_v41_tail_http
  COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/integration/deepseek_v41_tail_integration.py)
set_tests_properties(qvac_grid_deepseek_v41_tail_http PROPERTIES
  LABELS "gpu;integration;deepseek" SKIP_RETURN_CODE 77 TIMEOUT 1200)
add_test(NAME qvac_grid_deepseek_v41_chat_http
  COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/integration/deepseek_v41_chat_http.py)
set_tests_properties(qvac_grid_deepseek_v41_chat_http PROPERTIES
  LABELS "gpu;integration;deepseek" SKIP_RETURN_CODE 77 TIMEOUT 1200)
add_test(NAME qvac_grid_deepseek_v41_attention_graph_captured
  COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/deepseek/deepseek_v41_captured_component.py
    attention $<TARGET_FILE:qvac_grid_deepseek_v41_attention_trace_replay>)
set_tests_properties(qvac_grid_deepseek_v41_attention_graph_captured PROPERTIES
  ENVIRONMENT "QVAC_GRID_TEST_V41_ATTENTION_GRAPHS=1"
  LABELS "gpu;deepseek;reference" SKIP_RETURN_CODE 77)
foreach(component hc marlin linears compressor flash indexer engram projection attention)
  if(component STREQUAL "linears")
    set(replay_target qvac_grid_fp8_block32_replay)
  elseif(component STREQUAL "marlin")
    set(replay_target qvac_grid_deepseek_v41_moe_replay)
  elseif(component STREQUAL "hc")
    set(replay_target qvac_grid_deepseek_v41_hc_replay)
  elseif(component STREQUAL "compressor")
    set(replay_target qvac_grid_deepseek_v41_compressor_replay)
  elseif(component STREQUAL "flash")
    set(replay_target qvac_grid_deepseek_v41_sparse_attention_replay)
  elseif(component STREQUAL "projection")
    set(replay_target qvac_grid_deepseek_v41_projection_replay)
  elseif(component STREQUAL "attention")
    set(replay_target qvac_grid_deepseek_v41_attention_trace_replay)
  elseif(component STREQUAL "indexer")
    set(replay_target qvac_grid_deepseek_v41_indexer_replay)
  else()
    set(replay_target qvac_grid_deepseek_v41_engram_replay)
  endif()
  add_test(NAME qvac_grid_deepseek_v41_captured_${component}
    COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/deepseek/deepseek_v41_captured_component.py
      ${component} $<TARGET_FILE:${replay_target}>)
  set_tests_properties(qvac_grid_deepseek_v41_captured_${component} PROPERTIES
    LABELS "gpu;deepseek;reference" SKIP_RETURN_CODE 77)
endforeach()

qvac_grid_test(qvac_grid_deepseek_v4_compression_locations
  deepseek/deepseek_v4_compression_locations.cpp LINK ${R})
add_test(NAME qvac_grid_deepseek_v4_compression_locations COMMAND qvac_grid_deepseek_v4_compression_locations)
set_tests_properties(qvac_grid_deepseek_v4_compression_locations PROPERTIES LABELS "cpu;deepseek")
add_test(NAME qvac_grid_deepseek_v4_compression_padding_guard
  COMMAND qvac_grid_deepseek_v4_compression_locations --cuda)
set_tests_properties(qvac_grid_deepseek_v4_compression_padding_guard PROPERTIES
  LABELS "gpu;deepseek;kernels" SKIP_RETURN_CODE 77)

qvac_grid_test(qvac_grid_deepseek_v41_cache_smoke
  deepseek/deepseek_v41_cache_smoke.cpp LINK ${R})
add_test(NAME qvac_grid_deepseek_v41_cache_smoke COMMAND qvac_grid_deepseek_v41_cache_smoke)
set_tests_properties(qvac_grid_deepseek_v41_cache_smoke PROPERTIES LABELS "cpu;deepseek")

qvac_grid_test(qvac_grid_deepseek_v41_index_selection_replay
  deepseek/deepseek_v41_index_selection_replay.cpp LINK ${R})
foreach(device cpu cuda)
  add_test(NAME qvac_grid_deepseek_v41_index_selection_${device}
    COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/deepseek/deepseek_v41_index_selection_differential.py
      $<TARGET_FILE:qvac_grid_deepseek_v41_index_selection_replay> ${device} "${QVAC_GRID_DEP_SGLANG_COMMIT}")
  if(device STREQUAL "cpu")
    set(labels "cpu;deepseek;reference")
  else()
    set(labels "gpu;deepseek;reference")
  endif()
  set_tests_properties(qvac_grid_deepseek_v41_index_selection_${device} PROPERTIES
    LABELS "${labels}" SKIP_RETURN_CODE 77)
endforeach()

qvac_grid_test(qvac_grid_deepseek_v41_indexer_replay
  deepseek/deepseek_v41_indexer_replay.cpp LINK ${R})
add_test(NAME qvac_grid_deepseek_v41_indexer_differential
  COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/deepseek/deepseek_v41_indexer_differential.py
    $<TARGET_FILE:qvac_grid_deepseek_v41_indexer_replay>)
set_tests_properties(qvac_grid_deepseek_v41_indexer_differential PROPERTIES
  LABELS "gpu;deepseek;reference" SKIP_RETURN_CODE 77)

qvac_grid_test(qvac_grid_deepseek_v41_paged_indexer_replay
  deepseek/deepseek_v41_paged_indexer_replay.cpp LINK ${R})
add_test(NAME qvac_grid_deepseek_v41_paged_indexer_differential
  COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/deepseek/deepseek_v41_paged_indexer_differential.py
    $<TARGET_FILE:qvac_grid_deepseek_v41_paged_indexer_replay>)
set_tests_properties(qvac_grid_deepseek_v41_paged_indexer_differential PROPERTIES
  LABELS "gpu;deepseek;reference" SKIP_RETURN_CODE 77)

qvac_grid_test(qvac_grid_deepseek_v41_cache_ops_replay
  deepseek/deepseek_v41_cache_ops_replay.cpp LINK ${R})
add_test(NAME qvac_grid_deepseek_v41_cache_ops_differential
  COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/deepseek/deepseek_v41_cache_ops_differential.py
    $<TARGET_FILE:qvac_grid_deepseek_v41_cache_ops_replay>)
set_tests_properties(qvac_grid_deepseek_v41_cache_ops_differential PROPERTIES
  LABELS "gpu;deepseek;reference" SKIP_RETURN_CODE 77)

qvac_grid_test(qvac_grid_deepseek_v41_source_replay
  deepseek/deepseek_v41_source_replay.cpp LINK ${R})
add_test(NAME qvac_grid_deepseek_v41_source_differential
  COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/deepseek/deepseek_v41_source_differential.py
    $<TARGET_FILE:qvac_grid_deepseek_v41_source_replay>)
set_tests_properties(qvac_grid_deepseek_v41_source_differential PROPERTIES
  LABELS "gpu;deepseek;reference" SKIP_RETURN_CODE 77)

qvac_grid_test(qvac_grid_deepseek_v41_sparse_attention_replay
  deepseek/deepseek_v41_sparse_attention_replay.cpp LINK ${R})
add_test(NAME qvac_grid_deepseek_v41_sparse_attention_differential
  COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/deepseek/deepseek_v41_sparse_attention_differential.py
    $<TARGET_FILE:qvac_grid_deepseek_v41_sparse_attention_replay>)
set_tests_properties(qvac_grid_deepseek_v41_sparse_attention_differential PROPERTIES
  LABELS "gpu;deepseek;reference" SKIP_RETURN_CODE 77)

qvac_grid_test(qvac_grid_deepseek_v41_backend_replay
  deepseek/deepseek_v41_backend_replay.cpp LINK ${R})
add_test(NAME qvac_grid_deepseek_v41_backend_differential
  COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/deepseek/deepseek_v41_backend_differential.py
    $<TARGET_FILE:qvac_grid_deepseek_v41_backend_replay>)
set_tests_properties(qvac_grid_deepseek_v41_backend_differential PROPERTIES
  LABELS "gpu;deepseek;reference" SKIP_RETURN_CODE 77)

qvac_grid_test(qvac_grid_deepseek_v41_engram_metadata_replay
  deepseek/deepseek_v41_engram_metadata_replay.cpp LINK ${R})
add_test(NAME qvac_grid_deepseek_v41_engram_metadata_differential
  COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/deepseek/deepseek_v41_engram_metadata_differential.py
    $<TARGET_FILE:qvac_grid_deepseek_v41_engram_metadata_replay>)
set_tests_properties(qvac_grid_deepseek_v41_engram_metadata_differential PROPERTIES
  LABELS "gpu;deepseek;reference" SKIP_RETURN_CODE 77)

qvac_grid_test(qvac_grid_engram_history_smoke runtime/engram_history_smoke.cpp LINK ${R})
qvac_grid_test(qvac_grid_prefix_cache_coverage runtime/prefix_cache_coverage.cpp
  INCLUDES "${PROJECT_SOURCE_DIR}/include")
add_test(NAME qvac_grid_prefix_cache_coverage
  COMMAND qvac_grid_prefix_cache_coverage --self-test)
set_tests_properties(qvac_grid_prefix_cache_coverage PROPERTIES LABELS "cpu;runtime;cache")
add_test(NAME qvac_grid_engram_history_smoke COMMAND qvac_grid_engram_history_smoke)
set_tests_properties(qvac_grid_engram_history_smoke PROPERTIES LABELS "cpu;runtime;deepseek")
qvac_grid_test(qvac_grid_deepseek_v41_mapping_smoke deepseek/deepseek_v41_mapping_smoke.cpp LINK ${R})
add_test(NAME qvac_grid_deepseek_v41_mapping_smoke COMMAND qvac_grid_deepseek_v41_mapping_smoke)
set_tests_properties(qvac_grid_deepseek_v41_mapping_smoke PROPERTIES LABELS "cpu;deepseek")
add_test(NAME qvac_grid_deepseek_v41_mapping_cuda COMMAND qvac_grid_deepseek_v41_mapping_smoke --cuda)
set_tests_properties(qvac_grid_deepseek_v41_mapping_cuda PROPERTIES LABELS "gpu;deepseek" SKIP_RETURN_CODE 77)
qvac_grid_test(qvac_grid_deepseek_v41_index_key_width_smoke deepseek/deepseek_v41_index_key_width_smoke.cpp LINK ${R})
add_test(NAME qvac_grid_deepseek_v41_index_key_width_smoke COMMAND qvac_grid_deepseek_v41_index_key_width_smoke)
set_tests_properties(qvac_grid_deepseek_v41_index_key_width_smoke PROPERTIES LABELS "cpu;deepseek")
qvac_grid_test(qvac_grid_deepseek_v41_request_cache_smoke deepseek/deepseek_v41_request_cache_smoke.cpp LINK ${R})
add_test(NAME qvac_grid_deepseek_v41_request_cache_smoke COMMAND qvac_grid_deepseek_v41_request_cache_smoke)
set_tests_properties(qvac_grid_deepseek_v41_request_cache_smoke PROPERTIES LABELS "cpu;deepseek")
qvac_grid_test(qvac_grid_overlap_future_map runtime/overlap_future_map.cpp LINK ${R})
qvac_grid_test(qvac_grid_future_seq_lens_probe runtime/future_seq_lens_probe.cpp LINK ${R})
foreach(mode IN ITEMS cpu gpu)
  set(extra_args)
  if(mode STREQUAL "gpu")
    set(extra_args --gpu)
  endif()
  add_test(NAME qvac_grid_future_seq_lens_${mode}_differential COMMAND ${Python3_EXECUTABLE}
    "${PROJECT_SOURCE_DIR}/tests/runtime/future_seq_lens_differential.py" $<TARGET_FILE:qvac_grid_future_seq_lens_probe> ${extra_args})
  set_tests_properties(qvac_grid_future_seq_lens_${mode}_differential PROPERTIES
    LABELS "${mode};runtime;scheduler;speculative;differential" SKIP_RETURN_CODE 77 TIMEOUT 120)
endforeach()
qvac_grid_test(qvac_grid_overlap_decode_relay runtime/overlap_decode_relay.cpp LINK ${R})
qvac_grid_test(qvac_grid_model_runner_device_decode runtime/model_runner_device_decode.cpp LINK ${R})
qvac_grid_test(qvac_grid_deepseek_v41_stream_policy deepseek/deepseek_v41_stream_policy.cpp LINK ${R})
qvac_grid_test(qvac_grid_deepseek_v4_attention_stream_policy_smoke deepseek/deepseek_v4_attention_stream_policy_smoke.cpp LINK ${R})
qvac_grid_test(qvac_grid_deepseek_v41_low_ratio_stream_policy_smoke deepseek/deepseek_v41_low_ratio_stream_policy_smoke.cpp LINK ${R})
qvac_grid_test(qvac_grid_deepseek_v41_hc_projection_policy deepseek/deepseek_v41_hc_projection_policy.cpp LINK ${R})
qvac_grid_test(qvac_grid_deepseek_v41_draft_attention_stream_policy deepseek/deepseek_v41_draft_attention_stream_policy.cpp LINK ${R})
qvac_grid_test(qvac_grid_deepseek_v41_draft_attention_stream_replay deepseek/deepseek_v41_draft_attention_stream_replay.cpp LINK ${R})
qvac_grid_test(qvac_grid_deepseek_v41_worker_contract_smoke deepseek/deepseek_v41_worker_contract_smoke.cpp LINK ${R})
add_test(NAME qvac_grid_deepseek_v41_worker_contract_smoke COMMAND qvac_grid_deepseek_v41_worker_contract_smoke)
set_tests_properties(qvac_grid_deepseek_v41_worker_contract_smoke PROPERTIES LABELS "cpu;deepseek")
qvac_grid_test(qvac_grid_deepseek_v41_package_smoke deepseek/deepseek_v41_package_smoke.cpp LINK ${R})
add_test(NAME qvac_grid_deepseek_v41_package_smoke COMMAND qvac_grid_deepseek_v41_package_smoke)
set_tests_properties(qvac_grid_deepseek_v41_package_smoke PROPERTIES LABELS "cpu;deepseek;aot" SKIP_RETURN_CODE 77 WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}")

add_test(NAME qvac_grid_deepseek_v41_gemm_coverage
  COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/deepseek/deepseek_v41_gemm_coverage.py)
set_tests_properties(qvac_grid_deepseek_v41_gemm_coverage PROPERTIES
  LABELS "cpu;deepseek;aot" SKIP_RETURN_CODE 77)

add_test(NAME qvac_grid_deepseek_v41_corpus_compare
  COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/deepseek/deepseek_v41_corpus_compare_test.py)
set_tests_properties(qvac_grid_deepseek_v41_corpus_compare PROPERTIES LABELS "cpu;deepseek")

add_test(NAME qvac_grid_deepseek_v41_trace_compare
  COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/deepseek/deepseek_v41_trace_compare_test.py)
set_tests_properties(qvac_grid_deepseek_v41_trace_compare PROPERTIES
  LABELS "cpu;reference;deepseek" SKIP_RETURN_CODE 77)

qvac_grid_test(qvac_grid_deepseek_v41_rope_replay deepseek/deepseek_v41_rope_replay.cpp LINK ${R})
add_test(NAME qvac_grid_deepseek_v41_rope_differential
  COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/deepseek/deepseek_v41_rope_differential.py
    $<TARGET_FILE:qvac_grid_deepseek_v41_rope_replay>)
set_tests_properties(qvac_grid_deepseek_v41_rope_differential PROPERTIES
  LABELS "gpu;deepseek;reference" SKIP_RETURN_CODE 77)
qvac_grid_test(qvac_grid_linear_attn_backend_smoke runtime/linear_attn_backend_smoke.cpp
  INCLUDES "${S}/include")
target_sources(qvac_grid_linear_attn_backend_smoke PRIVATE
  "${S}/src/layers/attention/linear_attn_backend.cpp")

if(QVAC_GRID_ENABLE_QSA_AOT)
  qvac_grid_test(qvac_grid_flashinfer_gdn_decode_smoke kernels/flashinfer_gdn_decode_smoke.cpp LINK ${R})
  qvac_grid_test(qvac_grid_flashinfer_gdn_mtp_smoke kernels/flashinfer_gdn_mtp_smoke.cpp LINK ${R})
endif()

qvac_grid_test(qvac_grid_gated_delta_config_smoke qwen4_exp/gated_delta_config_smoke.cpp LINK qvac_grid_checkpoint)

qvac_grid_test(qvac_grid_mamba_no_buffer_smoke runtime/mamba_no_buffer_smoke.cpp
  INCLUDES "${S}/include")
target_sources(qvac_grid_mamba_no_buffer_smoke PRIVATE
  "${S}/src/mem_cache/allocation_sizing.cpp"
  "${S}/src/mem_cache/hybrid_prefix_cache.cpp" ${QVAC_GRID_UNIFIED_RADIX_CACHE_SOURCES})
target_link_libraries(qvac_grid_mamba_no_buffer_smoke PRIVATE qvac_grid_cache_controller)
qvac_grid_test(qvac_grid_mamba_radix_cache_strategy_smoke
  runtime/mamba_radix_cache_strategy_smoke.cpp INCLUDES "${S}/include")
target_sources(qvac_grid_mamba_radix_cache_strategy_smoke PRIVATE
  "${S}/src/mem_cache/mamba_radix_cache_strategy.cpp"
  "${S}/src/mem_cache/allocation_sizing.cpp"
  "${S}/src/mem_cache/hybrid_prefix_cache.cpp" ${QVAC_GRID_UNIFIED_RADIX_CACHE_SOURCES})
target_link_libraries(qvac_grid_mamba_radix_cache_strategy_smoke PRIVATE qvac_grid_cache_controller)

qvac_grid_test(qvac_grid_shared_vocab_rope_gpu_smoke
  layers/shared_vocab_rope_gpu_smoke.cpp LINK ${R})

qvac_grid_test(qvac_grid_deepseek_shared_boundary_smoke
  deepseek/shared_model_boundary_smoke.cpp LINK ${R})

qvac_grid_test(qvac_grid_mhc_dispatch_smoke layers/mhc_dispatch_smoke.cpp LINK ${R})

qvac_grid_test(qvac_grid_deepseek_v4_mhc_dispatch_replay deepseek/deepseek_v4_mhc_dispatch_replay.cpp LINK ${R})

qvac_grid_test(qvac_grid_flashattention_backend_replay runtime/flashattention_backend_replay.cpp LINK ${R})

qvac_grid_test(qvac_grid_moe_replay layers/moe_replay.cpp LINK ${R})
qvac_grid_test(qvac_grid_nvfp4_marlin_contract layers/nvfp4_marlin_contract.cpp LINK ${R})
qvac_grid_test(qvac_grid_nvfp4_marlin_source_binding layers/nvfp4_marlin_source_binding.cpp LINK ${R})
qvac_grid_test(qvac_grid_marlin_topk_sum_replay layers/marlin_topk_sum_replay.cpp LINK ${R})
add_test(NAME qvac_grid_marlin_topk_sum_differential COMMAND ${Python3_EXECUTABLE}
  ${CMAKE_CURRENT_SOURCE_DIR}/layers/marlin_topk_sum_differential.py $<TARGET_FILE:qvac_grid_marlin_topk_sum_replay>)
set_tests_properties(qvac_grid_marlin_topk_sum_differential PROPERTIES
  LABELS "gpu;layers;moe;upstream;differential;cuda_graph" SKIP_RETURN_CODE 77 TIMEOUT 600)

qvac_grid_test(qvac_grid_deepseek_non_expert_weights_smoke layers/deepseek_non_expert_weights_smoke.cpp LINK ${R})
qvac_grid_test(qvac_grid_deepseek_weights_cpu_replay layers/deepseek_weights_cpu_replay.cpp LINK ${R})
qvac_grid_test(qvac_grid_qwen4_exp_weights_cpu_replay layers/qwen4_exp_weights_cpu_replay.cpp LINK ${R})
qvac_grid_test(qvac_grid_expert_weight_loader_smoke layers/expert_weight_loader_smoke.cpp LINK ${R})
qvac_grid_test(qvac_grid_kv_indices_smoke runtime/kv_indices_smoke.cpp LINK ${R})
qvac_grid_test(qvac_grid_kv_indices_capacity runtime/kv_indices_capacity.cpp LINK ${R})
add_test(NAME qvac_grid_decode_kv_capacity_http
  COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/integration/decode_kv_capacity_http.py)
set_tests_properties(qvac_grid_decode_kv_capacity_http PROPERTIES
  LABELS "gpu;integration;runtime;attention;cuda_graph;multimodal" SKIP_RETURN_CODE 77 TIMEOUT 1800)
qvac_grid_test(qvac_grid_mxfp4_flashinfer_scales layers/mxfp4_flashinfer_scales.cpp LINK ${R})
qvac_grid_test(qvac_grid_flashinfer_moe_tactics layers/flashinfer_moe_tactics.cpp LINK ${R})
qvac_grid_test(qvac_grid_autotune_table kernels/autotune_table_test.cpp LINK ${R})
qvac_grid_test(qvac_grid_package_bf16_gemm_identity layers/package_bf16_gemm_identity.cpp LINK ${R})
qvac_grid_test(qvac_grid_moe_trtllm_bf16_layout layers/moe_trtllm_bf16_layout.cpp LINK ${R})
qvac_grid_test(qvac_grid_moe_trtllm_bf16_replay layers/moe_trtllm_bf16_replay.cpp LINK ${R})
qvac_grid_test(qvac_grid_mxfp4_flashinfer_replay layers/mxfp4_flashinfer_replay.cpp LINK ${R})
qvac_grid_test(qvac_grid_deepseek_v41_draft_hc_replay deepseek/deepseek_v41_draft_hc_replay.cpp LINK ${R})
qvac_grid_test(qvac_grid_fp8_block_trtllm_moe_replay layers/fp8_block_trtllm_moe_replay.cpp LINK ${R})
# Before the registrations, which also run it on the sm103 packages.
qvac_grid_test(qvac_grid_dp_row_transport_process_smoke runtime/dp_row_transport_process_smoke.cpp LINK ${R})
include(ctest_registration.cmake)

qvac_grid_test(qvac_grid_attention_head_padding runtime/attention_head_padding.cpp LINK ${R})
qvac_grid_test(qvac_grid_complex_rope_out layers/complex_rope_out.cpp LINK ${R})
qvac_grid_ctest(qvac_grid_complex_rope_out GPUS 1 LABELS gpu runtime attention cuda_graph
  REQUIRES QVAC_GRID_TEST_DEEPSEEK_V41_PACKAGE)
qvac_grid_ctest(qvac_grid_attention_head_padding LABELS cpu runtime attention)
qvac_grid_ctest(qvac_grid_attention_head_padding NAME qvac_grid_attention_head_padding_graph
  GPUS 1 LABELS gpu runtime attention cuda_graph ARGS gpu)

qvac_grid_test(qvac_grid_eagle_round_worker_smoke runtime/eagle_round_worker_smoke.cpp LINK ${R})
qvac_grid_ctest(qvac_grid_eagle_round_worker_smoke LABELS cpu runtime speculative)
qvac_grid_test(qvac_grid_eagle_device_attention_smoke runtime/eagle_device_attention_smoke.cpp LINK ${R})
qvac_grid_ctest(qvac_grid_eagle_device_attention_smoke LABELS cpu runtime speculative attention)
qvac_grid_test(qvac_grid_speculative_graph_runner_smoke runtime/speculative_graph_runner_smoke.cpp LINK ${R})
qvac_grid_ctest(qvac_grid_speculative_graph_runner_smoke GPUS 1 LABELS gpu runtime speculative)
qvac_grid_test(qvac_grid_draft_chain_metadata_replay runtime/draft_chain_metadata_replay.cpp LINK ${R})
qvac_grid_ctest(qvac_grid_draft_chain_metadata_replay GPUS 1 LABELS gpu runtime speculative)
qvac_grid_test(qvac_grid_small_graph_copy_smoke runtime/small_graph_copy_smoke.cpp LINK ${R})
qvac_grid_ctest(qvac_grid_small_graph_copy_smoke GPUS 1 LABELS gpu runtime kernels)
qvac_grid_test(qvac_grid_async_d2h_copy_lifetime runtime/async_d2h_copy_lifetime.cpp LINK ${R})
qvac_grid_ctest(qvac_grid_async_d2h_copy_lifetime GPUS 1 LABELS gpu runtime scheduler TIMEOUT 60)

if(Python3_EXECUTABLE)
  add_test(NAME qvac_grid_glm5_next_speculative_ownership
    COMMAND "${Python3_EXECUTABLE}" "${S}/tests/glm5_next/speculative_ownership_test.py")
  set_tests_properties(qvac_grid_glm5_next_speculative_ownership
    PROPERTIES LABELS "cpu;runtime;speculative;glm5_next" TIMEOUT 60)
endif()

qvac_grid_test(qvac_grid_draft_model_runner_smoke runtime/draft_model_runner_smoke.cpp LINK ${R})
qvac_grid_ctest(qvac_grid_draft_model_runner_smoke LABELS cpu runtime speculative)
qvac_grid_ctest(qvac_grid_draft_model_runner_smoke NAME qvac_grid_draft_paged_pool_smoke
  GPUS 1 LABELS gpu runtime speculative ARGS paged)
qvac_grid_test(qvac_grid_prepared_model_runner_smoke runtime/prepared_model_runner_smoke.cpp LINK ${R})
qvac_grid_ctest(qvac_grid_prepared_model_runner_smoke LABELS cpu runtime speculative)

qvac_grid_test(qvac_grid_dspark_runner_ownership_smoke deepseek/dspark_runner_ownership_smoke.cpp LINK ${R})
qvac_grid_ctest(qvac_grid_dspark_runner_ownership_smoke LABELS cpu runtime speculative deepseek
  ARGS @DS_MODEL@)
qvac_grid_ctest(qvac_grid_deepseek_v4_kv_pool_smoke LABELS cpu model deepseek memory hicache
  ARGS @DS_MODEL@ @DS_PKG@/manifest.json)

qvac_grid_ctest(qvac_grid_server NAME qvac_grid_dspark_runner_lifecycle GPUS 4
  LABELS model gpu multi_gpu deepseek speculative cuda_graph slow TIMEOUT 7200
  EXE "${QVAC_GRID_TEST_PYTHON}"
  ARGS ${CMAKE_CURRENT_SOURCE_DIR}/deepseek/dspark_mixed_stress.py
    $<TARGET_FILE:qvac_grid_server> @DS_MODEL@ @ARTIFACTS@ --lifecycle)

qvac_grid_test(qvac_grid_deepseek_v41_dspark_config_smoke deepseek/deepseek_v41_dspark_config_smoke.cpp LINK ${R})
add_test(NAME qvac_grid_deepseek_v41_dspark_config_smoke COMMAND qvac_grid_deepseek_v41_dspark_config_smoke)
set_tests_properties(qvac_grid_deepseek_v41_dspark_config_smoke PROPERTIES LABELS "cpu;deepseek;speculative" WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}")
qvac_grid_test(qvac_grid_deepseek_v41_dspark_argmax_replay deepseek/deepseek_v41_dspark_argmax_replay.cpp LINK ${R})
add_test(NAME qvac_grid_deepseek_v41_dspark_argmax_differential COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/deepseek/deepseek_v41_dspark_argmax_differential.py $<TARGET_FILE:qvac_grid_deepseek_v41_dspark_argmax_replay>)
set_tests_properties(qvac_grid_deepseek_v41_dspark_argmax_differential PROPERTIES LABELS "gpu;deepseek;reference;speculative" SKIP_RETURN_CODE 77)
add_test(NAME qvac_grid_dspark_ownership COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/runtime/dspark_ownership_test.py)
set_tests_properties(qvac_grid_dspark_ownership PROPERTIES LABELS "cpu;policy;speculative")
add_test(NAME qvac_grid_humming_tuning_override COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/runtime/humming_tuning_override_test.py)
set_tests_properties(qvac_grid_humming_tuning_override PROPERTIES LABELS "cpu;policy;kernels")
add_test(NAME qvac_grid_humming_row_tile_bitwise COMMAND ${Python3_EXECUTABLE}
  -B "${CMAKE_CURRENT_SOURCE_DIR}/kernels/humming_row_tile_bitwise.py")
set_tests_properties(qvac_grid_humming_row_tile_bitwise PROPERTIES LABELS "gpu;kernels;moe" SKIP_RETURN_CODE 77)
qvac_grid_test(qvac_grid_humming_packed_reshard layers/humming_packed_reshard.cpp LINK ${R})
add_test(NAME qvac_grid_humming_packed_reshard COMMAND qvac_grid_humming_packed_reshard)
set_tests_properties(qvac_grid_humming_packed_reshard PROPERTIES LABELS "cpu;moe")
qvac_grid_test(qvac_grid_humming_grouped_rows layers/humming_grouped_rows.cpp LINK ${R})
add_test(NAME qvac_grid_humming_grouped_rows COMMAND qvac_grid_humming_grouped_rows)
set_tests_properties(qvac_grid_humming_grouped_rows PROPERTIES LABELS "cpu;moe")
add_test(NAME qvac_grid_humming_schedule COMMAND ${Python3_EXECUTABLE}
  -B "${CMAKE_CURRENT_SOURCE_DIR}/runtime/humming_schedule_test.py")
set_tests_properties(qvac_grid_humming_schedule PROPERTIES LABELS "cpu;moe")
add_test(NAME qvac_grid_deepseek_v41_dspark_router_differential COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/deepseek/deepseek_v41_dspark_router_differential.py $<TARGET_FILE:qvac_grid_deepseek_v41_moe_replay>)
set_tests_properties(qvac_grid_deepseek_v41_dspark_router_differential PROPERTIES LABELS "gpu;deepseek;reference;speculative" SKIP_RETURN_CODE 77)

add_test(NAME qvac_grid_deepseek_v41_dspark_pool_differential
  COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/deepseek/deepseek_v41_pool_differential.py
    $<TARGET_FILE:qvac_grid_deepseek_v41_pool_replay> --dspark-only)
set_tests_properties(qvac_grid_deepseek_v41_dspark_pool_differential PROPERTIES LABELS "cpu;deepseek;reference;speculative" SKIP_RETURN_CODE 77)
qvac_grid_test(qvac_grid_dspark_args_smoke runtime/dspark_args_smoke.cpp LINK ${R})
qvac_grid_ctest(qvac_grid_dspark_args_smoke LABELS cpu runtime speculative)
qvac_grid_test(qvac_grid_dflash_launch_args_smoke runtime/dflash_launch_args_smoke.cpp LINK ${R})
qvac_grid_ctest(qvac_grid_dflash_launch_args_smoke LABELS cpu runtime speculative)
qvac_grid_test(qvac_grid_adaptive_spec_args_smoke runtime/adaptive_spec_args_smoke.cpp LINK ${R})
qvac_grid_ctest(qvac_grid_adaptive_spec_args_smoke LABELS cpu runtime speculative)
qvac_grid_test(qvac_grid_dp_speculative_rows_smoke runtime/dp_speculative_rows_smoke.cpp LINK ${R})
qvac_grid_ctest(qvac_grid_dp_speculative_rows_smoke LABELS cpu runtime distributed dp_attention speculative)
qvac_grid_test(qvac_grid_dflash_dp_smoke runtime/dflash_dp_smoke.cpp LINK ${R})
qvac_grid_ctest(qvac_grid_dflash_dp_smoke LABELS cpu runtime distributed dp_attention speculative dflash)
add_test(NAME qvac_grid_dflash_dp_embedding_differential COMMAND ${Python3_EXECUTABLE}
  "${S}/tests/runtime/dflash_dp_embedding_differential.py" $<TARGET_FILE:qvac_grid_dflash_dp_smoke>)
set_tests_properties(qvac_grid_dflash_dp_embedding_differential PROPERTIES
  LABELS "cpu;runtime;speculative;dflash;dp_attention;differential" SKIP_RETURN_CODE 77 TIMEOUT 120)
qvac_grid_test(qvac_grid_dp_server_args_smoke runtime/dp_server_args_smoke.cpp LINK ${R})
qvac_grid_ctest(qvac_grid_dp_server_args_smoke LABELS cpu runtime distributed dp_attention)
qvac_grid_test(qvac_grid_dspark_input_snapshot runtime/dspark_input_snapshot.cpp LINK ${R})
qvac_grid_ctest(qvac_grid_dspark_input_snapshot LABELS cpu runtime speculative)
qvac_grid_test(qvac_grid_speculative_future_map runtime/speculative_future_map.cpp LINK ${R})
qvac_grid_ctest(qvac_grid_speculative_future_map LABELS gpu runtime speculative GPUS 1)
qvac_grid_ctest(qvac_grid_speculative_future_map NAME qvac_grid_speculative_future_map_async_d2h
  LABELS gpu runtime speculative GPUS 1 ENV SGLANG_FORCE_CONFIDENTIAL_COMPUTE=1)
qvac_grid_test(qvac_grid_deepseek_v41_dspark_affine_replay deepseek/deepseek_v41_dspark_affine_replay.cpp LINK ${R})
add_test(NAME qvac_grid_deepseek_v41_dspark_affine_differential COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/deepseek/deepseek_v41_dspark_affine_differential.py $<TARGET_FILE:qvac_grid_deepseek_v41_dspark_affine_replay>)
set_tests_properties(qvac_grid_deepseek_v41_dspark_affine_differential PROPERTIES LABELS "gpu;deepseek;reference;speculative" SKIP_RETURN_CODE 77)
add_test(NAME qvac_grid_deepseek_v41_dspark_pair_differential COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/deepseek/deepseek_v41_dspark_pair_differential.py $<TARGET_FILE:qvac_grid_deepseek_v41_cache_ops_replay>)
set_tests_properties(qvac_grid_deepseek_v41_dspark_pair_differential PROPERTIES LABELS "gpu;deepseek;reference;speculative" SKIP_RETURN_CODE 77)
add_test(NAME qvac_grid_deepseek_dspark_served_api COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/deepseek/deepseek_dspark_served_api_test.py)
set_tests_properties(qvac_grid_deepseek_dspark_served_api PROPERTIES LABELS "gpu;deepseek;http;speculative" SKIP_RETURN_CODE 77)
add_test(NAME qvac_grid_deepseek_dspark_engram_differential COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/deepseek/deepseek_dspark_engram_differential.py $<TARGET_FILE:qvac_grid_deepseek_v41_engram_metadata_replay>)
set_tests_properties(qvac_grid_deepseek_dspark_engram_differential PROPERTIES LABELS "gpu;deepseek;reference;speculative" SKIP_RETURN_CODE 77)

add_test(NAME qvac_grid_deepseek_dspark_graph_http COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/deepseek/deepseek_decode_graph_http_test.py)
set_tests_properties(qvac_grid_deepseek_dspark_graph_http PROPERTIES LABELS "gpu;deepseek;http;speculative" SKIP_RETURN_CODE 77)
add_test(NAME qvac_grid_deepseek_v41_prefill_graph_tail_http COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/deepseek/deepseek_v41_prefill_graph_tail_http_test.py)
set_tests_properties(qvac_grid_deepseek_v41_prefill_graph_tail_http PROPERTIES LABELS "gpu;deepseek;http;cuda_graph" SKIP_RETURN_CODE 77)
add_test(NAME qvac_grid_deepseek_v4_prefill_graph_http COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/deepseek/deepseek_v4_prefill_graph_http_test.py)
set_tests_properties(qvac_grid_deepseek_v4_prefill_graph_http PROPERTIES LABELS "gpu;deepseek;http;cuda_graph" SKIP_RETURN_CODE 77)
qvac_grid_test(qvac_grid_vocab_gather_process_smoke runtime/vocab_gather_process_smoke.cpp LINK ${R})
add_test(NAME qvac_grid_vocab_gather_process_smoke COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/runtime/vocab_gather_ctest.py $<TARGET_FILE:qvac_grid_vocab_gather_process_smoke>)
set_tests_properties(qvac_grid_vocab_gather_process_smoke PROPERTIES LABELS "gpu;distributed;reference;speculative" SKIP_RETURN_CODE 77)
add_test(NAME qvac_grid_dp_row_transport_process_smoke COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/runtime/dp_row_transport_ctest.py $<TARGET_FILE:qvac_grid_dp_row_transport_process_smoke>)
set_tests_properties(qvac_grid_dp_row_transport_process_smoke PROPERTIES LABELS "gpu;distributed;reference" SKIP_RETURN_CODE 77)
add_test(NAME qvac_grid_dp_row_transport_glm5_next_process_smoke COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/runtime/dp_row_transport_ctest.py $<TARGET_FILE:qvac_grid_dp_row_transport_process_smoke> QVAC_GRID_TEST_GLM5_NEXT_PACKAGE)
set_tests_properties(qvac_grid_dp_row_transport_glm5_next_process_smoke PROPERTIES LABELS "gpu;distributed;reference;glm5_next" SKIP_RETURN_CODE 77)
add_test(NAME qvac_grid_planar_causal_conv_triton COMMAND $<TARGET_FILE:qvac_grid_planar_causal_conv_triton>)
set_tests_properties(qvac_grid_planar_causal_conv_triton PROPERTIES LABELS "gpu;glm5_next;attention;reference;cuda_graph" SKIP_RETURN_CODE 77 RESOURCE_LOCK gpu TIMEOUT 1200)

qvac_grid_test(qvac_grid_eagle_utils_replay runtime/eagle_utils_replay.cpp LINK ${R})
qvac_grid_test(qvac_grid_eagle_embedding_rotation runtime/eagle_embedding_rotation.cpp LINK ${R})
qvac_grid_ctest(qvac_grid_eagle_embedding_rotation LABELS cpu speculative multimodal)
qvac_grid_ctest(qvac_grid_eagle_utils_replay NAME qvac_grid_eagle_utils_differential
  LABELS cpu upstream speculative TIMEOUT 600 EXE "${QVAC_GRID_TEST_PYTHON}"
  REQUIRES QVAC_GRID_TEST_UPSTREAM_SOURCE QVAC_GRID_TEST_UPSTREAM_VENV TMPDIR
  ARGS ${PROJECT_SOURCE_DIR}/tests/runtime/eagle_utils_differential.py
    @UPSTREAM_VENV@ $<TARGET_FILE:qvac_grid_eagle_utils_replay>)

qvac_grid_test(qvac_grid_moe_method_selection layers/moe_method_selection.cpp LINK ${R})
qvac_grid_ctest(qvac_grid_moe_method_selection NAME qvac_grid_moe_method_selection_differential
  LABELS cpu upstream moe quantization REQUIRES QVAC_GRID_TEST_UPSTREAM_SOURCE
  EXE "${QVAC_GRID_TEST_PYTHON}" ARGS ${CMAKE_CURRENT_SOURCE_DIR}/layers/moe_method_selection.py
    $<TARGET_FILE:qvac_grid_moe_method_selection>)

qvac_grid_test(qvac_grid_template_manager_smoke runtime/template_manager_smoke.cpp LINK qvac_grid_serving)
add_test(NAME qvac_grid_template_manager_smoke COMMAND qvac_grid_template_manager_smoke
  "${S}/tests/runtime/data/chat-template")
set_tests_properties(qvac_grid_template_manager_smoke PROPERTIES LABELS "cpu;runtime;http")
add_test(NAME qvac_grid_template_differential COMMAND ${Python3_EXECUTABLE}
  "${S}/tests/runtime/template_differential.py" $<TARGET_FILE:qvac_grid_template_probe>)
set_tests_properties(qvac_grid_template_differential PROPERTIES
  LABELS "cpu;runtime;http;reference" SKIP_RETURN_CODE 77 TIMEOUT 600)

qvac_grid_test(qvac_grid_engram_config_smoke runtime/engram_config_smoke.cpp LINK ${R})
add_test(NAME qvac_grid_engram_config_smoke COMMAND qvac_grid_engram_config_smoke)
set_tests_properties(qvac_grid_engram_config_smoke PROPERTIES LABELS "cpu;runtime;config")

qvac_grid_test(qvac_grid_engram_peer_smoke runtime/engram_peer_smoke.cpp LINK ${R})
add_test(NAME qvac_grid_engram_peer_smoke COMMAND qvac_grid_engram_peer_smoke)
set_tests_properties(qvac_grid_engram_peer_smoke PROPERTIES LABELS "gpu;runtime;deepseek;tp2" SKIP_RETURN_CODE 77 TIMEOUT 180)

qvac_grid_test(qvac_grid_sha256_test runtime/sha256_test.cpp LINK qvac_grid_hash)
foreach(backend auto portable sha-ni armv8)
  add_test(NAME qvac_grid_sha256_${backend} COMMAND qvac_grid_sha256_test ${backend})
  set_tests_properties(qvac_grid_sha256_${backend} PROPERTIES
    LABELS "cpu;runtime;hash" SKIP_RETURN_CODE 77)
endforeach()
if(Python3_EXECUTABLE)
  add_test(NAME qvac_grid_sha256_differential COMMAND "${Python3_EXECUTABLE}"
    "${CMAKE_CURRENT_SOURCE_DIR}/runtime/sha256_differential.py" $<TARGET_FILE:qvac_grid_sha256_test>)
  set_tests_properties(qvac_grid_sha256_differential PROPERTIES
    LABELS "cpu;runtime;hash;reference" SKIP_RETURN_CODE 77 TIMEOUT 180)
endif()

qvac_grid_test(qvac_grid_image_url_rejection multimodal/image_sources.cpp LINK qvac_grid_image_processor)
add_test(NAME qvac_grid_image_url_rejection COMMAND qvac_grid_image_url_rejection "${CMAKE_CURRENT_BINARY_DIR}")
set_tests_properties(qvac_grid_image_url_rejection PROPERTIES LABELS "cpu;multimodal;http")

# Model-free safety regressions are available in full builds as well.
add_subdirectory(safety)

# Bounded TP1 serving core; deployment inputs stay outside the test definition.
qvac_grid_ctest(qvac_grid_server NAME qvac_grid_single_gpu_http_ci GPUS 1
  LABELS gpu model qwen3_5 http integration ci_serving TIMEOUT 1800
  EXE "${QVAC_GRID_TEST_PYTHON}"
  ARGS ${PROJECT_SOURCE_DIR}/tests/integration/http_server_integration.py
    --server $<TARGET_FILE:qvac_grid_server> --model @QWEN3_5_MODEL@
    --artifacts @ARTIFACTS@ --devices @DEVICE@ --tp-size 1 --ep-size 1
    --scenario local-ci --context-length 4096 --max-total-tokens 8192
    --max-prefill-tokens 256 --startup-timeout 900)
# GlmMoeDsaForCausalLM (GLM-5.3): checkpoint index/header audit through the
# model's routes and the shared TP loaders (needs the checkpoint; skips
# without it), and the adapter/package/registry contract (CPU, always).
qvac_grid_test(qvac_grid_glm_moe_dsa_checkpoint_audit
  glm_moe_dsa/glm_moe_dsa_checkpoint_audit.cpp LINK ${R})
add_test(NAME qvac_grid_glm_moe_dsa_checkpoint_audit COMMAND qvac_grid_glm_moe_dsa_checkpoint_audit)
set_tests_properties(qvac_grid_glm_moe_dsa_checkpoint_audit PROPERTIES
  LABELS "cpu;glm_moe_dsa;reference" SKIP_RETURN_CODE 77 TIMEOUT 600)
qvac_grid_test(qvac_grid_glm_moe_dsa_adapter_smoke
  glm_moe_dsa/glm_moe_dsa_adapter_smoke.cpp LINK ${R} qvac_grid_serving)
set(glm_moe_dsa_package "")
if(QVAC_GRID_ARTIFACT_TARGET STREQUAL "sm103")
  set(glm_moe_dsa_package "${QVAC_GRID_PACKAGE_OUTPUT_DIR}/glm_moe_dsa/manifest.json")
endif()
add_test(NAME qvac_grid_glm_moe_dsa_adapter_smoke
  COMMAND qvac_grid_glm_moe_dsa_adapter_smoke ${glm_moe_dsa_package})
set_tests_properties(qvac_grid_glm_moe_dsa_adapter_smoke PROPERTIES
  LABELS "cpu;glm_moe_dsa;aot" WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}")
