#include "qvac_grid/models/glm5_next/glm5_next_config.h"
#include <iostream>
#include <iterator>
using namespace qvac_grid;
namespace {
void print(const json::Value& v) {
  if (v.is_null()) std::cout << "null";
  else if (v.is_integer()) std::cout << v.integer();
  else if (v.is_number()) std::cout << v.number();
  else if (v.is_boolean()) std::cout << (v.boolean() ? "true" : "false");
  else if (v.is_string()) std::cout << json::quote_string(v.string());
  else if (v.is_array()) {
    std::cout << '[';
    bool first = true;
    for (const auto& x : v.array()) { if (!first) std::cout << ','; first = false; print(x); }
    std::cout << ']';
  } else {
    std::cout << '{';
    bool first = true;
    for (const auto& [key, x] : v.object()) {
      if (!first) std::cout << ',';
      first = false; std::cout << json::quote_string(key) << ':'; print(x);
    }
    std::cout << '}';
  }
}
}
int main(int argc, char** argv) {
  try {
    const auto config = argc == 2 ? Glm5NextConfig::from_model_directory(argv[1]) :
        Glm5NextConfig::from_json(std::string(std::istreambuf_iterator<char>(std::cin), {}));
    config.validate_tensor_parallel_size(4);
    print(config.text_config()); std::cout << '\n';
    return 0;
  } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
