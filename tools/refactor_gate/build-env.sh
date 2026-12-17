#!/usr/bin/env bash
# Shared build/runtime dependency locations; never modify the toolchain.
qvac_grid_deps_config="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/build-deps-prefix"
if [[ -z ${QVAC_GRID_BUILD_DEPS_PREFIX:-} && -f $qvac_grid_deps_config ]]; then
  IFS= read -r QVAC_GRID_BUILD_DEPS_PREFIX < "$qvac_grid_deps_config"
fi
if [[ -n ${QVAC_GRID_BUILD_DEPS_PREFIX:-} ]]; then
  if [[ ! -d $QVAC_GRID_BUILD_DEPS_PREFIX/include || ! -d $QVAC_GRID_BUILD_DEPS_PREFIX/lib ]]; then
    echo "Missing build dependencies at $QVAC_GRID_BUILD_DEPS_PREFIX (expected include/ and lib/)" >&2
    return 1
  fi
  export QVAC_GRID_BUILD_DEPS_PREFIX
  for qvac_grid_dir in "$QVAC_GRID_BUILD_DEPS_PREFIX"/include{,/*-linux-gnu}; do
    [[ -d $qvac_grid_dir ]] || continue
    export CMAKE_INCLUDE_PATH="$qvac_grid_dir${CMAKE_INCLUDE_PATH:+:$CMAKE_INCLUDE_PATH}"
  done
  for qvac_grid_dir in "$QVAC_GRID_BUILD_DEPS_PREFIX"/lib{,64,/*-linux-gnu}; do
    [[ -d $qvac_grid_dir ]] || continue
    export CMAKE_LIBRARY_PATH="$qvac_grid_dir${CMAKE_LIBRARY_PATH:+:$CMAKE_LIBRARY_PATH}"
    export LD_LIBRARY_PATH="$qvac_grid_dir${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
  done
fi
unset qvac_grid_deps_config qvac_grid_dir
