#include "qvac_grid/layers/norm/gemma_rms_norm.h"

#include <iostream>
#include <stdexcept>

int main() {
  try {
    qvac_grid::ModelWeights weights;
    const auto options = at::TensorOptions().dtype(at::kBFloat16);
    auto weight = at::empty({4}, options);
    auto gemma = qvac_grid::register_shifted_norm_weight(weights, "norm.weight", weight);
    if (!at::equal(weight, at::zeros({4}, options)) ||
        !at::equal(gemma, at::ones({4}, options)))
      throw std::runtime_error("Gemma buffers are not resident at construction");
    auto* raw_ptr = weight.data_ptr();
    auto* gemma_ptr = gemma.data_ptr();
    auto& param = *weights.parameters.at("norm.weight");
    param.weight_loader(param, at::tensor({-1., 0., .5, 2.}, at::kFloat).to(at::kBFloat16), {});
    if (!at::equal(gemma, at::tensor({0., 1., 1.5, 3.}, at::kFloat).to(at::kBFloat16)))
      throw std::runtime_error("checkpoint load did not refresh Gemma buffer");
    param.weight_loader(param, at::tensor({2., .5, 0., -1.}, at::kFloat).to(at::kBFloat16), {});
    if (!at::equal(gemma, at::tensor({3., 1.5, 1., 0.}, at::kFloat).to(at::kBFloat16)) ||
        weight.data_ptr() != raw_ptr || gemma.data_ptr() != gemma_ptr)
      throw std::runtime_error("checkpoint reload replaced or left stale storage");
    bool rejected = false;
    try { param.weight_loader(param, at::zeros({2}, options), {}); }
    catch (const std::invalid_argument&) { rejected = true; }
    if (!rejected) throw std::runtime_error("mismatched weight shape accepted");
    std::cout << "resident Gemma buffers and stable checkpoint refresh passed\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
