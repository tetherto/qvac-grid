#include "qvac_grid/models/deepseek_v41/deepseek_v41_parameters.h"
#include <fstream>
#include <iostream>
#include <sstream>
using namespace qvac_grid;
int main(int argc,char** argv) {
  const char* model = std::getenv("QVAC_GRID_TEST_DEEPSEEK_V41_MODEL");
  // argv: config.json tp [attn_dp_size [enable_dp_lm_head]]
  const auto path = argc >= 3 ? std::filesystem::path(argv[1]) :
      model ? std::filesystem::path(model)/"config.json" : std::filesystem::path{};
  if (path.empty() || !std::filesystem::exists(path)) return 77;
  try {
    std::ifstream input(path); std::ostringstream text; text << input.rdbuf();
    auto config = json::parse(text.str());
    const auto tp = argc >= 3 ? std::stoll(argv[2]) : 8;
    const auto dp = argc >= 4 ? std::stoll(argv[3]) : 1;
    DeepseekV41AttentionParallel attention;
    if (dp > 1) attention = {LinearParallelGroup{0,tp/dp}, argc >= 5 && std::string(argv[4]) == "1"};
    DeepseekV41Parameters parameters(config,{0,tp},at::Device(at::kMeta),nullptr,false,{},nullptr,attention);
    std::cout << "{";
    bool first=true;
    for (const auto& [name,param] : parameters.bindings().parameters) {
      if (!first) std::cout << ','; first=false;
      std::cout << json::quote_string(name) << ": [";
      for (int i=0;i<param->data.dim();++i) {
        if (i) std::cout << ',';
        std::cout << param->data.size(i);
      }
      std::cout << ']';
    }
    std::cout << "}\n";
  } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
