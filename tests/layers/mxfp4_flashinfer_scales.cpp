#include "qvac_grid/layers/moe/mxfp4_flashinfer.h"
#include "qvac_grid/model_executor/model_adapter.h"
#include <iostream>
#include <stdexcept>

int main() {
  try {
    for (const auto* name : {"DeepseekV4ForCausalLM", "DeepseekV41ForCausalLM"}) {
      auto adapter = qvac_grid::make_model_adapter(name);
      for (const auto* runner : {"", "auto", "marlin", "flashinfer_mxfp4"}) {
        qvac_grid::RuntimeBackendArgs args;
        args.moe_runner_backend = runner;
        adapter->validate_backend_args(args);
      }
      bool rejected = false;
      try {
        qvac_grid::RuntimeBackendArgs args;
        args.moe_runner_backend = "missing";
        adapter->validate_backend_args(args);
      } catch (const std::invalid_argument&) { rejected = true; }
      if (!rejected) throw std::runtime_error("unknown MoE runner accepted");
    }
    qvac_grid::validate_mxfp4_flashinfer_dimensions(4096, 512);
    bool dimension_rejected = false;
    try { qvac_grid::validate_mxfp4_flashinfer_dimensions(5120, 288); }
    catch (const std::invalid_argument& e) {
      dimension_rejected = std::string(e.what()).find("hidden=5120, intermediate=288") != std::string::npos;
    }
    if (!dimension_rejected) throw std::runtime_error("pinned TP-local dimension rejection differs");
    // Independent index oracle for the folded 64x128 scale blocks.
    for (int64_t e : {1, 3}) for (int64_t n : {64, 256})
      for (int64_t k : {4, 16}) {
        auto bytes = at::arange(e*n*k, at::kLong).remainder(251)
                         .to(at::kByte).reshape({e,n,k});
        auto out = qvac_grid::interleave_mxfp4_scales(bytes.view(at::kFloat8_e8m0fnu));
        if (out.sizes() != at::IntArrayRef({e,n/64,k/4,16,16}))
          throw std::runtime_error("scale shape mismatch");
        const auto* src = bytes.const_data_ptr<uint8_t>();
        const auto* dst = out.const_data_ptr<uint8_t>();
        for (int64_t expert=0; expert<e; ++expert)
          for (int64_t row=0; row<n; ++row)
            for (int64_t col=0; col<k; ++col) {
              const auto index = ((((expert*(n/64)+row/64)*(k/4)+col/4)*16+
                                    row%16)*16 + (row%64)/16*4+col%4);
              if (dst[index] != src[(expert*n+row)*k+col])
                throw std::runtime_error("scale byte mismatch");
            }
      }
    for (auto shape : {std::vector<int64_t>{1,63,4}, {1,64,5}}) {
      bool rejected = false;
      try { qvac_grid::interleave_mxfp4_scales(at::zeros(shape, at::kByte)
                                                .view(at::kFloat8_e8m0fnu)); }
      catch (const std::invalid_argument&) { rejected = true; }
      if (!rejected) throw std::runtime_error("invalid scale layout accepted");
    }
    std::cout << "8 scale layouts byte-exact; invalid layouts rejected\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n'; return 1;
  }
}
