#include "qvac_grid/models/glm5_next/glm5_next_vision_weights.h"
#include "qvac_grid/models/glm5_next/glm5_next_weight_loader.h"
#include "qvac_grid/layers/quantization/modelopt_quant.h"
#include "qvac_grid/model_loader/kernel_manifest.h"
#include <iostream>

using namespace qvac_grid;
int main(int argc, char** argv) {
  try {
    if (argc != 4) throw std::invalid_argument("usage: vision_weights_probe MODEL TP RANK");
    const auto config = Glm5NextConfig::from_model_directory(argv[1]);
    auto quant = get_quant_config(argv[1], glm5_next_packed_modules_mapping(), &glm5_next_hf_to_native_mapper());
    ModelWeights weights;
    Glm5NextVisionWeights vision(weights, config, quant.get(), at::Device(at::kCPU),
        {std::stoi(argv[3]), std::stoi(argv[2])});
    TorchCheckpoint checkpoint(argv[1]);
    glm5_next_load_weights(weights, [&](auto&& visit) {
      for (const auto& name : checkpoint.tensor_names())
        if (name.starts_with("model.visual.") || name.starts_with("visual."))
          visit(name, [&] { return checkpoint.view(name); });
    }, config.integer("num_hidden_layers"), false);
    for (const auto& [name, parameter] : weights.parameters) {
      const auto t = parameter->data.contiguous();
      std::cout << name << ' ' << t.nbytes() << ' '
          << sha256_hex(std::string_view(static_cast<const char*>(t.const_data_ptr()), t.nbytes()))
          << ' ' << c10::toString(t.scalar_type());
      for (auto dim : t.sizes()) std::cout << ' ' << dim;
      std::cout << '\n';
    }
  } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
