# Kernel packages of the selected target in the build tree: target
# `qvac_grid_packages` (part of `all`) writes
# ${QVAC_GRID_PACKAGE_OUTPUT_DIR}/<package>, where the server finds them
# (--artifacts <build>/artifacts). Exactly one source applies:
#
# * QVAC_GRID_BUILD_AOT_KERNELS=ON: every template in
#   ${QVAC_GRID_PACKAGE_TEMPLATE_DIR} (kernels/packages/<target>) is built from
#   this build's kernels (tools/aot/build_package.py, after `artifacts`). A
#   kernel the template lists but the build lacks fails the build; kernels
#   that differ from the template's validated hashes are reported.
#   `qvac_grid_refresh_packages` records a validated build's hashes in the
#   templates.
# * QVAC_GRID_PACKAGE_DIR: a directory of prebuilt packages of the target is
#   mirrored into the build tree (cmake/QvacGridStagePackages.cmake).
# * neither: no packages; the server cannot start until one of the above is
#   configured.

set(QVAC_GRID_REPO_ROOT "${CMAKE_CURRENT_LIST_DIR}/..")

if(QVAC_GRID_BUILD_AOT_KERNELS)
  if(QVAC_GRID_PACKAGE_DIR)
    message(WARNING "QVAC_GRID_PACKAGE_DIR is ignored: QVAC_GRID_BUILD_AOT_KERNELS "
      "builds the packages from kernels/packages/${QVAC_GRID_ARTIFACT_TARGET}")
  endif()
  file(GLOB QVAC_GRID_PACKAGE_TEMPLATES CONFIGURE_DEPENDS
    "${QVAC_GRID_PACKAGE_TEMPLATE_DIR}/*/manifest.json")
  if(NOT QVAC_GRID_PACKAGE_TEMPLATES)
    message(STATUS "No package templates in ${QVAC_GRID_PACKAGE_TEMPLATE_DIR}: "
      "`artifacts` builds the ${QVAC_GRID_ARTIFACT_TARGET} kernels, but no package")
    add_custom_target(qvac_grid_packages)
    return()
  endif()
  find_package(Python3 COMPONENTS Interpreter REQUIRED)
  add_custom_target(qvac_grid_packages ALL
    COMMAND "${Python3_EXECUTABLE}"
      "${QVAC_GRID_REPO_ROOT}/tools/aot/build_package.py"
      --template "${QVAC_GRID_PACKAGE_TEMPLATE_DIR}"
      --built "${QVAC_GRID_AOT_OUTPUT_DIR}"
      --output "${QVAC_GRID_PACKAGE_OUTPUT_DIR}"
      --sglang-source "${QVAC_GRID_SGLANG_SOURCE_DIR}"
      --upstream-revision "${QVAC_GRID_DEP_SGLANG_COMMIT}"
    COMMENT "Building kernel packages into ${QVAC_GRID_PACKAGE_OUTPUT_DIR}"
    VERBATIM)
  add_dependencies(qvac_grid_packages artifacts)

  # Records this build's hashes as the validated ones in the templates
  # (kernel records and generated data files; no binaries are copied) and
  # regenerates kernels/LICENSE_INVENTORY.md. Run explicitly, after validating
  # the build on the target GPU; never part of `all`.
  add_custom_target(qvac_grid_refresh_packages
    COMMAND "${Python3_EXECUTABLE}"
      "${QVAC_GRID_REPO_ROOT}/tools/aot/refresh_package.py"
      --built "${QVAC_GRID_AOT_OUTPUT_DIR}"
      --packages "${QVAC_GRID_PACKAGE_TEMPLATE_DIR}"
      --records-only --data-from "${QVAC_GRID_PACKAGE_OUTPUT_DIR}"
    COMMAND "${Python3_EXECUTABLE}"
      "${QVAC_GRID_REPO_ROOT}/tools/aot/license_inventory.py"
    USES_TERMINAL
    VERBATIM)
  add_dependencies(qvac_grid_refresh_packages qvac_grid_packages)
elseif(QVAC_GRID_PACKAGE_DIR)
  file(GLOB QVAC_GRID_PREBUILT_MANIFESTS "${QVAC_GRID_PACKAGE_DIR}/*/manifest.json")
  if(NOT QVAC_GRID_PREBUILT_MANIFESTS)
    message(FATAL_ERROR "QVAC_GRID_PACKAGE_DIR=${QVAC_GRID_PACKAGE_DIR} holds no "
      "<package>/manifest.json; point it at prebuilt ${QVAC_GRID_ARTIFACT_TARGET} "
      "packages (for example another build's artifacts/${QVAC_GRID_ARTIFACT_TARGET})")
  endif()
  add_custom_target(qvac_grid_packages ALL
    COMMAND "${CMAKE_COMMAND}"
      "-DQVAC_GRID_PACKAGE_SOURCE_DIR=${QVAC_GRID_PACKAGE_DIR}"
      "-DQVAC_GRID_PACKAGE_BUILD_DIR=${QVAC_GRID_PACKAGE_OUTPUT_DIR}"
      -P "${QVAC_GRID_REPO_ROOT}/cmake/QvacGridStagePackages.cmake"
    COMMENT "Staging prebuilt kernel packages into ${QVAC_GRID_PACKAGE_OUTPUT_DIR}"
    VERBATIM)
else()
  message(STATUS "No kernel packages: the server needs the "
    "${QVAC_GRID_ARTIFACT_TARGET} packages in ${QVAC_GRID_PACKAGE_OUTPUT_DIR}. "
    "Configure with -DQVAC_GRID_BUILD_AOT_KERNELS=ON to build them from "
    "kernels/packages/${QVAC_GRID_ARTIFACT_TARGET}, or with "
    "-DQVAC_GRID_PACKAGE_DIR=<dir> to stage prebuilt ones.")
  add_custom_target(qvac_grid_packages)
endif()
