# Mirrors prebuilt kernel packages (QVAC_GRID_PACKAGE_DIR, for example another
# build's artifacts/<target>) into the build tree.
#
#   cmake -DQVAC_GRID_PACKAGE_SOURCE_DIR=<prebuilt packages of one target>
#         -DQVAC_GRID_PACKAGE_BUILD_DIR=<build>/artifacts/<target>
#         -P cmake/QvacGridStagePackages.cmake
#
# Runs on every build when QVAC_GRID_BUILD_AOT_KERNELS is OFF. Each package is
# one directory with its own manifest.json; files missing from the build tree
# are copied, files whose content changed are replaced, and files no longer in
# any prebuilt package are removed, so the build tree never serves a stale
# kernel. The server verifies every file against its manifest at startup.

cmake_minimum_required(VERSION 3.22)

foreach(var QVAC_GRID_PACKAGE_SOURCE_DIR QVAC_GRID_PACKAGE_BUILD_DIR)
  if(NOT DEFINED ${var})
    message(FATAL_ERROR "QvacGridStagePackages.cmake: ${var} is not set")
  endif()
endforeach()

file(GLOB_RECURSE prebuilt RELATIVE "${QVAC_GRID_PACKAGE_SOURCE_DIR}"
  "${QVAC_GRID_PACKAGE_SOURCE_DIR}/*/*")
# The build directory belongs to this step: anything in it that is not a
# prebuilt package file is stale, including loose top-level files.
file(GLOB_RECURSE staged RELATIVE "${QVAC_GRID_PACKAGE_BUILD_DIR}"
  "${QVAC_GRID_PACKAGE_BUILD_DIR}/*")

foreach(path IN LISTS staged)
  if(NOT path IN_LIST prebuilt)
    file(REMOVE "${QVAC_GRID_PACKAGE_BUILD_DIR}/${path}")
    message(STATUS "Removed stale package file ${path}")
  endif()
endforeach()

foreach(path IN LISTS prebuilt)
  get_filename_component(dir "${path}" DIRECTORY)
  file(MAKE_DIRECTORY "${QVAC_GRID_PACKAGE_BUILD_DIR}/${dir}")
  file(COPY_FILE "${QVAC_GRID_PACKAGE_SOURCE_DIR}/${path}"
    "${QVAC_GRID_PACKAGE_BUILD_DIR}/${path}" ONLY_IF_DIFFERENT)
endforeach()

# Drop package directories that no longer exist among the prebuilt ones.
file(GLOB staged_dirs LIST_DIRECTORIES true RELATIVE "${QVAC_GRID_PACKAGE_BUILD_DIR}"
  "${QVAC_GRID_PACKAGE_BUILD_DIR}/*")
foreach(dir IN LISTS staged_dirs)
  if(IS_DIRECTORY "${QVAC_GRID_PACKAGE_BUILD_DIR}/${dir}"
     AND NOT IS_DIRECTORY "${QVAC_GRID_PACKAGE_SOURCE_DIR}/${dir}")
    file(REMOVE_RECURSE "${QVAC_GRID_PACKAGE_BUILD_DIR}/${dir}")
    message(STATUS "Removed stale package ${dir}")
  endif()
endforeach()
