#pragma once
#include "qvac_grid/layers/hyperconnection/mhc.h"
#include "qvac_grid/kernels/package_kernels.h"

namespace qvac_grid {
// mHC kernels: DeepGEMM prenorm, TileLang mix/post and fused post+prenorm.
// The serving process loads modules compiled by PackageKernels' sidecar.
std::shared_ptr<const MhcKernels> make_package_mhc_kernels(const PackageKernels&);
}  // namespace qvac_grid
