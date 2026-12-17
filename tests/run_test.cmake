# Runs one registered test (see ctest_registration.cmake): fills the
# placeholders in its argument template from the environment, reports it as
# skipped when an input or enough GPUs are missing, and otherwise runs it.
#
#   -DQVAC_GRID_TEST_EXE=<test executable>
#   -DQVAC_GRID_TEST_ARGS=<arguments separated by |>
#   -DQVAC_GRID_TEST_GPUS=<GPUs required>
#   -DQVAC_GRID_TEST_BUILD_DIR=<build tree>
#   -DQVAC_GRID_TEST_ARTIFACT_TARGET=<artifact target of the build, e.g. sm121>
#   -DQVAC_GRID_TEST_ENV=<NAME=value pairs separated by |, placeholders allowed>
#   -DQVAC_GRID_TEST_REQUIRES=<environment variables that must be set, separated by |>
#
# Placeholders and the environment variables that provide them:
#   @QWEN_MODEL@  QVAC_GRID_TEST_QWEN_MODEL      Qwen3.8-Flash-Next checkpoint directory
#   @DS_MODEL@    QVAC_GRID_TEST_DEEPSEEK_MODEL  DeepSeek-V4-Flash checkpoint directory
#   @ARTIFACTS@   QVAC_GRID_TEST_ARTIFACTS       package root; default <build>/artifacts
#   @QWEN3_5_MODEL@    QVAC_GRID_TEST_QWEN3_5_MODEL     Qwen3_5 checkpoint directory
#   @QWEN3_5_FIXTURES@ QVAC_GRID_TEST_QWEN3_5_FIXTURES  module-output dump (pass<N>.safetensors,
#                      tools/upstream_reference/convert_tensor_dump.py)
#   @UPSTREAM_VENV@   QVAC_GRID_TEST_UPSTREAM_VENV     virtualenv with SGLang installed
#                      (server-level parity tests)
#   @QWEN_PKG@, @DS_PKG@, @DS41_PKG@, @QWEN3_5_PKG@, @TARGET_PKGS@, @REGISTRY@  derived from @ARTIFACTS@
#   @COMMON_OPS@  QVAC_GRID_TEST_COMMON_OPS      libsgl_kernel_common_ops_sm90a.so; default:
#                                          the Qwen package, then <build>/aot/sm90
#   @DEVICE@      QVAC_GRID_TEST_DEVICE          CUDA device index, default 0
#   @GLM_MOE_DSA_MANIFEST@ QVAC_GRID_TEST_GLM_MOE_DSA_MANIFEST  sm10x package with the glm_moe_dsa kernels
# A skipped test prints QVAC_GRID_TEST_SKIPPED, which CTest reports as "Skipped".

function(skip reason)
  message("QVAC_GRID_TEST_SKIPPED: ${reason}")
  # A normal exit: CTest marks the test skipped from the output.
  return()
endfunction()

set(artifacts "$ENV{QVAC_GRID_TEST_ARTIFACTS}")
if(NOT artifacts)
  set(artifacts "${QVAC_GRID_TEST_BUILD_DIR}/artifacts")
endif()
set(qwen_pkg "${artifacts}/sm90/qwen4_exp")
set(common_ops "$ENV{QVAC_GRID_TEST_COMMON_OPS}")
if(NOT common_ops)
  foreach(candidate
      "${qwen_pkg}/libsgl_kernel_common_ops_sm90a.so"
      "${QVAC_GRID_TEST_BUILD_DIR}/aot/sm90/libsgl_kernel_common_ops_sm90a.so")
    if(EXISTS "${candidate}")
      set(common_ops "${candidate}")
      break()
    endif()
  endforeach()
endif()
set(device "$ENV{QVAC_GRID_TEST_DEVICE}")
if(NOT device)
  set(device 0)
endif()

# placeholder -> value; an empty value means "not provided".
set(names TARGET_PKGS NVFP4_MANIFEST NVFP4_LINEAR_FIXTURE GLM5_NEXT_MODEL DFLASH_MODEL MARLIN_MANIFEST GLM5_NEXT_MARLIN_FIXTURE GLM5_NEXT_MOE_FIXTURE QWEN_MODEL DS_MODEL DS41_MODEL QWEN3_5_MODEL QWEN3_5_TP1_PROBE QWEN3_5_TP2_PROBE QWEN3_5_TRITON_FIXTURES QWEN3_5_FIXTURES UPSTREAM_VENV ARTIFACTS QWEN_PKG DS_PKG DS41_PKG QWEN3_5_PKG
  REGISTRY COMMON_OPS DEVICE GLOBALTIMER_MANIFEST GDN_MTP_MANIFEST GDN_MTP_FIXTURE GDN_DISPATCHER_FIXTURE GDN_DECODE_FIXTURE GDN_RECURRENT_FIXTURE KDA_FIXTURE KDA_LAYER_FIXTURE)
list(APPEND names QWEN3_5_C8_FIXTURES)
list(APPEND names DS_PACKAGE_CONTRACT)
set(value_DS_PACKAGE_CONTRACT "${QVAC_GRID_TEST_DS_PACKAGE_CONTRACT}")
set(value_GDN_MTP_MANIFEST "$ENV{QVAC_GRID_TEST_QWEN_MANIFEST}")
set(value_GDN_RECURRENT_FIXTURE "$ENV{QVAC_GRID_TEST_GDN_RECURRENT_FIXTURE}")
list(APPEND names GDN_REPLAYSSM_FIXTURE)
set(value_GDN_REPLAYSSM_FIXTURE "$ENV{QVAC_GRID_TEST_GDN_REPLAYSSM_FIXTURE}")
set(value_GDN_DECODE_FIXTURE "$ENV{QVAC_GRID_TEST_GDN_DECODE_FIXTURE}")
set(value_GDN_MTP_FIXTURE "$ENV{QVAC_GRID_TEST_GDN_MTP_FIXTURE}")
set(value_GDN_DISPATCHER_FIXTURE "$ENV{QVAC_GRID_TEST_GDN_DISPATCHER_FIXTURE}")
set(value_KDA_FIXTURE "$ENV{QVAC_GRID_TEST_KDA_FIXTURE}")
set(value_KDA_LAYER_FIXTURE "$ENV{QVAC_GRID_TEST_KDA_LAYER_FIXTURE}")
set(value_QWEN_MODEL "$ENV{QVAC_GRID_TEST_QWEN_MODEL}")
set(value_DFLASH_MODEL "$ENV{QVAC_GRID_TEST_DFLASH_MODEL}")
set(value_GLM5_NEXT_MODEL "$ENV{QVAC_GRID_TEST_GLM5_NEXT_MODEL}")
set(value_NVFP4_MANIFEST "$ENV{QVAC_GRID_TEST_NVFP4_MANIFEST}")
set(value_NVFP4_LINEAR_FIXTURE "$ENV{QVAC_GRID_TEST_NVFP4_LINEAR_FIXTURE}")
list(APPEND names NVFP4_TACTICS_FIXTURE)
set(value_NVFP4_TACTICS_FIXTURE "$ENV{QVAC_GRID_TEST_NVFP4_TACTICS_FIXTURE}")
list(APPEND names MQA_LOGITS_FIXTURE)
set(value_MQA_LOGITS_FIXTURE "$ENV{QVAC_GRID_TEST_MQA_LOGITS_FIXTURE}")
list(APPEND names HC_PRENORM_FIXTURE)
set(value_HC_PRENORM_FIXTURE "$ENV{QVAC_GRID_TEST_HC_PRENORM_FIXTURE}")
list(APPEND names BF16_GEMM_FIXTURE)
set(value_BF16_GEMM_FIXTURE "$ENV{QVAC_GRID_TEST_BF16_GEMM_FIXTURE}")
list(APPEND names NVFP4_QUANTIZER_FIXTURE)
set(value_NVFP4_QUANTIZER_FIXTURE "$ENV{QVAC_GRID_TEST_NVFP4_QUANTIZER_FIXTURE}")
list(APPEND names GLM53_MODEL FP8_TRTLLM_MOE_MANIFEST)
set(value_GLM53_MODEL "$ENV{QVAC_GRID_TEST_GLM53_MODEL}")
set(value_FP8_TRTLLM_MOE_MANIFEST "$ENV{QVAC_GRID_TEST_FP8_TRTLLM_MOE_MANIFEST}")
list(APPEND names NVFP4_TRTLLM_MOE_FIXTURE)
set(value_NVFP4_TRTLLM_MOE_FIXTURE "$ENV{QVAC_GRID_TEST_NVFP4_TRTLLM_MOE_FIXTURE}")
list(APPEND names NVFP4_TRTLLM_BYPASSED_MOE_FIXTURE)
set(value_NVFP4_TRTLLM_BYPASSED_MOE_FIXTURE "$ENV{QVAC_GRID_TEST_NVFP4_TRTLLM_BYPASSED_MOE_FIXTURE}")
list(APPEND names TRTLLM_SPARSE_MLA_FIXTURE)
set(value_TRTLLM_SPARSE_MLA_FIXTURE "$ENV{QVAC_GRID_TEST_TRTLLM_SPARSE_MLA_FIXTURE}")
list(APPEND names GLM_MOE_DSA_MANIFEST)
set(value_GLM_MOE_DSA_MANIFEST "$ENV{QVAC_GRID_TEST_GLM_MOE_DSA_MANIFEST}")
list(APPEND names DSA_TRTLLM_FIXTURE)
set(value_DSA_TRTLLM_FIXTURE "$ENV{QVAC_GRID_TEST_DSA_TRTLLM_FIXTURE}")
list(APPEND names DSA_TRTLLM_DENSE_FIXTURE)
set(value_DSA_TRTLLM_DENSE_FIXTURE "$ENV{QVAC_GRID_TEST_DSA_TRTLLM_DENSE_FIXTURE}")
list(APPEND names FLASHINFER_KDA_PREFILL_FIXTURE)
set(value_FLASHINFER_KDA_PREFILL_FIXTURE "$ENV{QVAC_GRID_TEST_FLASHINFER_KDA_PREFILL_FIXTURE}")
list(APPEND names FLASHINFER_KDA_GRAPH_FIXTURE)
set(value_FLASHINFER_KDA_GRAPH_FIXTURE "$ENV{QVAC_GRID_TEST_FLASHINFER_KDA_GRAPH_FIXTURE}")
set(value_MARLIN_MANIFEST "$ENV{QVAC_GRID_TEST_MARLIN_MANIFEST}")
set(value_GLM5_NEXT_MARLIN_FIXTURE "$ENV{QVAC_GRID_TEST_GLM5_NEXT_MARLIN_FIXTURE}")
set(value_GLM5_NEXT_MOE_FIXTURE "$ENV{QVAC_GRID_TEST_GLM5_NEXT_MOE_FIXTURE}")
set(value_DS41_MODEL "$ENV{QVAC_GRID_TEST_DEEPSEEK_V41_MODEL}")
set(value_DS_MODEL "$ENV{QVAC_GRID_TEST_DEEPSEEK_MODEL}")
set(value_QWEN3_5_MODEL "$ENV{QVAC_GRID_TEST_QWEN3_5_MODEL}")
set(value_QWEN3_5_TP1_PROBE "$ENV{QVAC_GRID_TEST_QWEN3_5_TP1_PROBE}")
set(value_QWEN3_5_TP2_PROBE "$ENV{QVAC_GRID_TEST_QWEN3_5_TP2_PROBE}")
set(value_QWEN3_5_TRITON_FIXTURES "$ENV{QVAC_GRID_TEST_QWEN3_5_TRITON_FIXTURES}")
set(value_QWEN3_5_FIXTURES "$ENV{QVAC_GRID_TEST_QWEN3_5_FIXTURES}")
set(value_QWEN3_5_C8_FIXTURES "$ENV{QVAC_GRID_TEST_QWEN3_5_C8_FIXTURES}")
set(value_QWEN3_5_PKG "${artifacts}/${QVAC_GRID_TEST_ARTIFACT_TARGET}/qwen3_5")
set(value_TARGET_PKGS "${artifacts}/${QVAC_GRID_TEST_ARTIFACT_TARGET}")
set(value_UPSTREAM_VENV "$ENV{QVAC_GRID_TEST_UPSTREAM_VENV}")
set(value_ARTIFACTS "${artifacts}")
set(value_QWEN_PKG "${qwen_pkg}")
set(value_DS_PKG "${artifacts}/sm90/deepseek_v4_tp4")
set(value_DS41_PKG "${artifacts}/sm90/deepseek_v41_tp8")
set(value_REGISTRY "${artifacts}/registry/models.json")
set(value_COMMON_OPS "${common_ops}")
set(value_DEVICE "${device}")
set(value_GLOBALTIMER_MANIFEST "$ENV{QVAC_GRID_TEST_GLOBALTIMER_MANIFEST}")
set(hint_QWEN_MODEL "set QVAC_GRID_TEST_QWEN_MODEL to the Qwen3.8-Flash-Next checkpoint")
set(hint_DS41_MODEL "set QVAC_GRID_TEST_DEEPSEEK_V41_MODEL to the original V4.1 checkpoint")
set(hint_DS_MODEL "set QVAC_GRID_TEST_DEEPSEEK_MODEL to the DeepSeek-V4-Flash checkpoint")
set(hint_QWEN3_5_TRITON_FIXTURES "set QVAC_GRID_TEST_QWEN3_5_TRITON_FIXTURES to the matching checkpoint Triton upstream passes 0 and 1")
set(hint_QWEN3_5_TP1_PROBE "set QVAC_GRID_TEST_QWEN3_5_TP1_PROBE to the matching checkpoint upstream TP1 probe")
set(hint_QWEN3_5_TP2_PROBE "set QVAC_GRID_TEST_QWEN3_5_TP2_PROBE to the matching checkpoint upstream TP2 probe")
set(hint_QWEN3_5_MODEL "set QVAC_GRID_TEST_QWEN3_5_MODEL to the Qwen3_5 checkpoint")
set(hint_QWEN3_5_FIXTURES "set QVAC_GRID_TEST_QWEN3_5_FIXTURES to the upstream tensor-dump fixtures")
set(hint_QWEN3_5_C8_FIXTURES "set QVAC_GRID_TEST_QWEN3_5_C8_FIXTURES to upstream ordered-C8 512-token prefill fixtures")
set(hint_UPSTREAM_VENV "set QVAC_GRID_TEST_UPSTREAM_VENV to a virtualenv with the pinned upstream SGLang")
set(hint_COMMON_OPS "build the kernels (QVAC_GRID_BUILD_AOT_KERNELS) or set QVAC_GRID_TEST_COMMON_OPS")

string(REPLACE "|" ";" required "${QVAC_GRID_TEST_REQUIRES}")
foreach(variable IN LISTS required)
  if("$ENV{${variable}}" STREQUAL "")
    skip("set ${variable}")
    return()
  endif()
endforeach()

# Substitutes placeholders in `text`; sets `missing` to a hint when a
# placeholder has no value.
macro(fill text)
  set(missing "")
  foreach(name IN LISTS names)
    if("${${text}}" MATCHES "@${name}@")
      if("${value_${name}}" STREQUAL "")
        set(missing "${hint_${name}}")
      elseif(NOT name STREQUAL "DEVICE" AND NOT EXISTS "${value_${name}}")
        set(missing "input ${name} does not exist: ${value_${name}}")
      endif()
      string(REPLACE "@${name}@" "${value_${name}}" ${text} "${${text}}")
    endif()
  endforeach()
endmacro()

string(REPLACE "|" ";" template "${QVAC_GRID_TEST_ARGS}")
set(arguments)
foreach(argument IN LISTS template)
  set(placeholder_path FALSE)
  if(argument MATCHES "^@" AND NOT argument MATCHES "^@DEVICE@")
    set(placeholder_path TRUE)
  endif()
  fill(argument)
  if(missing)
    skip("${missing}")
    return()
  endif()
  # Check input placeholder suffixes such as /manifest.json too. Literal
  # paths can also name outputs (for example --out), so leave those alone.
  if(placeholder_path AND NOT EXISTS "${argument}")
    skip("input does not exist: ${argument}")
    return()
  endif()
  list(APPEND arguments "${argument}")
endforeach()

string(REPLACE "|" ";" environment "${QVAC_GRID_TEST_ENV}")
foreach(assignment IN LISTS environment)
  fill(assignment)
  if(missing)
    skip("${missing}")
    return()
  endif()
  string(FIND "${assignment}" "=" split)
  string(SUBSTRING "${assignment}" 0 ${split} variable)
  math(EXPR split "${split} + 1")
  string(SUBSTRING "${assignment}" ${split} -1 variable_value)
  set(ENV{${variable}} "${variable_value}")
endforeach()

if(QVAC_GRID_TEST_GPUS GREATER 0)
  set(visible "$ENV{CUDA_VISIBLE_DEVICES}")
  if(DEFINED ENV{CUDA_VISIBLE_DEVICES})
    string(REPLACE "," ";" visible_list "${visible}")
    list(LENGTH visible_list available)
    if(visible STREQUAL "")
      set(available 0)
    endif()
  else()
    execute_process(COMMAND nvidia-smi -L OUTPUT_VARIABLE gpus
      RESULT_VARIABLE smi ERROR_QUIET)
    set(available 0)
    if(smi EQUAL 0)
      string(REGEX MATCHALL "GPU [0-9]+:" gpu_lines "${gpus}")
      list(LENGTH gpu_lines available)
    endif()
  endif()
  if(available LESS QVAC_GRID_TEST_GPUS)
    skip("needs ${QVAC_GRID_TEST_GPUS} GPU(s), ${available} visible")
    return()
  endif()
endif()

execute_process(COMMAND "${QVAC_GRID_TEST_EXE}" ${arguments} RESULT_VARIABLE result)
if(NOT result EQUAL 0)
  message(FATAL_ERROR "${QVAC_GRID_TEST_EXE} exited with ${result}")
endif()
