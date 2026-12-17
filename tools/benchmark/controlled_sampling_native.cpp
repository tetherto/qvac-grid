#include "controlled_sampling_native.h"
int main(int argc,char** argv) {
  if(argc!=4) {std::cerr<<"usage: MANIFEST FIXTURE OUTPUT_JSON\n";return 2;}
  try {
    auto package=std::make_shared<qvac_grid::AotKernelPackage>(
      qvac_grid::KernelManifest::from_file(argv[1]),std::filesystem::path(argv[1]).parent_path());
    qvac_grid::PackageKernels kernels(package,0);
    validate_controlled_sampling(kernels,argv[2],argv[3]);return 0;
  }catch(const std::exception& error){std::cerr<<error.what()<<'\n';return 1;}
}
