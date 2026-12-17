#pragma once

// Reads module-output fixtures written by
// tools/upstream_reference/convert_tensor_dump.py (one safetensors file per
// SGLang forward pass) and compares native results against them.

#include "qvac_grid/model_loader/safetensors.h"

#include <ATen/ATen.h>

#include <cstring>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>

namespace qvac_grid::test {

inline at::ScalarType fixture_dtype(const std::string& dtype) {
  if (dtype == "BF16") return at::kBFloat16;
  if (dtype == "F16") return at::kHalf;
  if (dtype == "F32") return at::kFloat;
  if (dtype == "I64") return at::kLong;
  if (dtype == "I32") return at::kInt;
  if (dtype == "U8") return at::kByte;
  if (dtype == "BOOL") return at::kBool;
  if (dtype == "F8_E4M3") return at::kFloat8_e4m3fn;
  throw std::runtime_error("unsupported fixture dtype " + dtype);
}

class FixturePass final {
 public:
  FixturePass(const std::filesystem::path& directory, int pass)
      : file_(directory / ("pass" + std::to_string(pass) + ".safetensors")) {}

  FixturePass(const std::filesystem::path& directory, const std::string& selector)
      : FixturePass(directory, resolve_pass(directory, selector)) {}

  [[nodiscard]] bool has(const std::string& name) const {
    return file_.tensors().count(name) != 0;
  }
  [[nodiscard]] at::Tensor get(const std::string& name, const at::Device& device) const {
    const auto key = has(name) ? name : name + ".0";
    const auto& info = file_.tensor(key);
    const auto bytes = file_.data(key);
    at::Tensor host = at::empty(info.shape, at::TensorOptions().dtype(fixture_dtype(info.dtype)));
    std::memcpy(host.data_ptr(), bytes.data(), bytes.size());
    return host.to(device);
  }

 private:
  static int resolve_pass(const std::filesystem::path& directory,
                          const std::string& selector) {
    const auto colon = selector.find(':');
    if (colon == std::string::npos) return std::stoi(selector);
    const auto kind = selector.substr(0, colon);
    const auto tokens = std::stoll(selector.substr(colon + 1));
    if ((kind != "prefill" && kind != "decode") || tokens <= 1)
      throw std::invalid_argument("invalid fixture selector " + selector);
    std::map<int, std::filesystem::path> passes;
    for (const auto& entry : std::filesystem::directory_iterator(directory)) {
      const auto name = entry.path().stem().string();
      if (entry.path().extension() == ".safetensors" && name.starts_with("pass"))
        passes.emplace(std::stoi(name.substr(4)), entry.path());
    }
    // Autotune/health forwards change the pass numbers between runs. Select
    // the completed request prefill by its row count, then its first decode.
    int prefill = -1;
    for (const auto& [number, path] : passes) {
      SafetensorsFile file(path);
      const auto& tensors = file.tensors();
      auto embed = tensors.find("model.embed_tokens");
      if (embed == tensors.end()) embed = tensors.find("model.embed_tokens.0");
      const bool complete = tensors.contains("logits_processor") ||
                            tensors.contains("logits_processor.0");
      if (!complete || embed == tensors.end() || embed->second.shape.empty()) continue;
      if (prefill < 0 && embed->second.shape[0] == tokens) {
        if (kind == "prefill") return number;
        prefill = number;
      } else if (prefill >= 0 && embed->second.shape[0] == 1) return number;
    }
    throw std::runtime_error("no completed request fixture for " + selector);
  }

  SafetensorsFile file_;
};

struct Comparison {
  double max_abs = 0.0;
  double max_ref = 0.0;
  std::int64_t mismatched = 0;
  std::int64_t total = 0;
  [[nodiscard]] bool exact() const { return mismatched == 0; }
};

inline Comparison compare(const at::Tensor& got, const at::Tensor& want) {
  if (got.sizes() != want.sizes())
    throw std::runtime_error("fixture shape mismatch");
  const at::Tensor a = got.to(at::kFloat).cpu();
  const at::Tensor b = want.to(at::kFloat).cpu();
  Comparison result;
  result.total = a.numel();
  result.mismatched = a.ne(b).sum().item<std::int64_t>();
  result.max_abs = (a - b).abs().max().item<double>();
  result.max_ref = b.abs().max().item<double>();
  return result;
}

inline bool report(const std::string& name, const Comparison& result) {
  std::cout << name << ": " << (result.exact() ? "EXACT" : "DIFF")
            << " mismatched=" << result.mismatched << "/" << result.total
            << " max_abs=" << result.max_abs << " max_ref=" << result.max_ref << '\n';
  return result.exact();
}

}  // namespace qvac_grid::test
