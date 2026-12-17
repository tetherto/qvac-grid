#pragma once

#include "qvac_grid/kernels/package_kernels.h"

#include <filesystem>
#include <memory>

namespace qvac_grid {

// The Qwen4Exp kernel package's PackageKernels for one device, shared by the
// process's layers. The package compiles its Python-DSL kernels (Triton,
// TileLang, CuTe DSL) at run time (manifest triton_runtime_compile), so every
// Triton launch goes through PackageKernels::launch_triton with the key its
// arguments produce. The manifest is the one install_qwen_artifact_package
// exports to the coordinator and the rank workers
// (QVAC_GRID_KERNEL_MANIFEST), unless `manifest` names one. The first call
// for a device fixes its manifest; a later call naming a different manifest
// throws. The lookup takes a process-wide lock: layers resolve it once, when
// they are built, and keep the reference.
[[nodiscard]] PackageKernels& qwen_package_kernels(int device_index,
                                                   const std::filesystem::path& manifest = {});

// The same per-device PackageKernels as an owning reference, for consumers
// that retain package code beyond a call (HiCache transfer bindings).
[[nodiscard]] std::shared_ptr<const PackageKernels> qwen_package_kernels_owner(int device_index);

// is_arch_support_pdl() for `device_index`: compute capability major >= 9.
// Layers query it once and gate the launch_pdl option and the USE_GDC /
// USE_PDL / ENABLE_PDL constexprs of their launches on it.
[[nodiscard]] bool qwen_is_arch_support_pdl(int device_index);

}  // namespace qvac_grid
