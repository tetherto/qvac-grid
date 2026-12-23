# Checks cmake/QvacGridStagePackages.cmake, which mirrors prebuilt packages
# (QVAC_GRID_PACKAGE_DIR) into <build>/artifacts/<target>: their files are
# copied and updated, and files or packages no longer among them are removed.
#
#   cmake -DQVAC_GRID_STAGE_SCRIPT=<script> -DQVAC_GRID_TEST_DIR=<scratch> -P stage_packages_test.cmake

cmake_minimum_required(VERSION 3.22)

set(src "${QVAC_GRID_TEST_DIR}/prebuilt")
set(dst "${QVAC_GRID_TEST_DIR}/staged")
file(REMOVE_RECURSE "${QVAC_GRID_TEST_DIR}")
file(WRITE "${src}/pkg_a/manifest.json" "a-v2")
file(WRITE "${src}/pkg_a/kernels/k.cubin" "k")
file(WRITE "${src}/pkg_b/manifest.json" "b")
# Kernels several packages list: <target>/_shared/<sha256>/<file>.
file(WRITE "${src}/_shared/0000000000000000000000000000000000000000000000000000000000000000/s.so" "s")
file(WRITE "${dst}/_shared/1111111111111111111111111111111111111111111111111111111111111111/old.so" "stale")
file(WRITE "${dst}/pkg_a/manifest.json" "a-v1")
file(WRITE "${dst}/pkg_a/removed.cubin" "stale")
file(WRITE "${dst}/pkg_gone/manifest.json" "gone")
file(WRITE "${dst}/loose.txt" "stale")

function(stage)
  execute_process(
    COMMAND "${CMAKE_COMMAND}"
      "-DQVAC_GRID_PACKAGE_SOURCE_DIR=${src}"
      "-DQVAC_GRID_PACKAGE_BUILD_DIR=${dst}"
      -P "${QVAC_GRID_STAGE_SCRIPT}"
    RESULT_VARIABLE result)
  if(NOT result EQUAL 0)
    message(FATAL_ERROR "staging failed: ${result}")
  endif()
endfunction()

function(expect_tree)
  file(GLOB_RECURSE got RELATIVE "${dst}" "${dst}/*")
  list(SORT got)
  set(want _shared/0000000000000000000000000000000000000000000000000000000000000000/s.so pkg_a/kernels/k.cubin pkg_a/manifest.json
    pkg_b/manifest.json)
  if(NOT got STREQUAL want)
    message(FATAL_ERROR "staged tree\n  got  ${got}\n  want ${want}")
  endif()
  if(EXISTS "${dst}/pkg_gone")
    message(FATAL_ERROR "stale package directory pkg_gone was kept")
  endif()
  foreach(path IN LISTS want)
    file(READ "${src}/${path}" a)
    file(READ "${dst}/${path}" b)
    if(NOT a STREQUAL b)
      message(FATAL_ERROR "${path}: staged copy differs from the prebuilt file")
    endif()
  endforeach()
endfunction()

stage()
expect_tree()

# A deleted package is restored by the next build.
file(REMOVE_RECURSE "${dst}/pkg_b")
stage()
expect_tree()

message(STATUS "component=stage_packages\nstatus=pass")
