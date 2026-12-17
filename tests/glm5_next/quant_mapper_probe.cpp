#include "qvac_grid/models/glm5_next/glm5_next_weight_loader.h"
#include <iostream>

int main(int argc, char** argv) {
  if (argc != 2) return 2;
  const auto mapper = std::string(argv[1]) == "target" ? qvac_grid::glm5_next_hf_to_native_mapper()
      : qvac_grid::glm5_next_nextn_hf_to_native_mapper(std::stoll(argv[1]));
  std::string name;
  while (std::getline(std::cin, name)) {
    const auto mapped = mapper.map_name(name);
    std::cout << (mapped ? *mapped : "<dropped>") << '\n';
  }
}
