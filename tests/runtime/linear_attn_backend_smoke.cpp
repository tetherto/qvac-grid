#include "qvac_grid/layers/attention/linear_attn_backend.h"
#include <iostream>
#include <stdexcept>
#include <string>

int main(int argc, char** argv) {
  using namespace qvac_grid;
  try {
    if (argc == 7 && std::string(argv[1]) == "resolve") {
      const auto b = resolve_linear_attn_backends({argv[2], argv[3], argv[4], argv[5]}, argv[6]);
      std::cout << b.decode << ' ' << b.prefill << ' ' << b.verify << '\n';
    } else if (argc == 9 && std::string(argv[1]) == "kernels") {
      const auto b = resolve_gdn_kernels({argv[2], argv[3], argv[4]},
          {std::stoi(argv[5]) != 0, std::stoi(argv[6]) != 0,
           std::stoi(argv[7]) != 0, std::stoi(argv[8]) != 0});
      std::cout << b.decode << ' ' << b.extend << ' ' << b.verify << ' '
                << b.target_verify(true) << '\n';
    } else if (argc == 12 && std::string(argv[1]) == "kda-default") {
      KDAPrefillDomain d{std::stoi(argv[3]),std::stoi(argv[4]),std::stoi(argv[5])!=0,
          std::stoi(argv[6])!=0,std::stoi(argv[7])!=0,std::stoi(argv[8])!=0,std::stoi(argv[9])!=0};
      if(std::stoi(argv[11])) validate_flashinfer_kda_prefill(std::stoll(argv[10]),
          d.two_batch_overlap,d.full_prefill_graph);
      std::cout << flashinfer_kda_prefill_default({argv[2]},d) << '\n';
    } else if (argc == 14 && std::string(argv[1]) == "default") {
      GDNPrefillDomain d;
      d.device_major = std::stoi(argv[4]); d.cuda_major = std::stoi(argv[5]);
      d.deterministic = std::stoi(argv[6]); d.dynamic_chunking = std::stoi(argv[7]);
      d.chunk_size = std::stoll(argv[8]); d.key_dim = std::stoll(argv[9]);
      d.value_dim = std::stoll(argv[10]);
      d.state_dtype = static_cast<GDNPrefillDomain::StateDtype>(std::stoi(argv[11]));
      d.flashinfer_available = std::stoi(argv[12]);
      const auto automatic = flashinfer_gdn_prefill_default({argv[2], {}, argv[3], {}}, d);
      validate_gdn_linear_attn_backends({"triton", argv[13], "triton"}, d.deterministic);
      std::cout << automatic << '\n';
    } else throw std::invalid_argument("expected resolve, kernels or default arguments");
  } catch (const std::exception& error) {
    std::cout << "ERROR " << error.what() << '\n';
  }
}
