#include "qvac_grid/mem_cache/device_pool_info.h"
#include "qvac_grid/utils/json.h"
#include <ATen/Parallel.h>
#include <iostream>
#include <sstream>

using namespace qvac_grid;
using I = std::int64_t;
namespace {
std::vector<I> ints(const json::Value& v) {
  std::vector<I> result;
  for (const auto& x : v.array()) result.push_back(x.integer());
  return result;
}
at::ScalarType dtype(const std::string& s) {
  if (s == "uint8") return at::kByte;
  if (s == "bfloat16") return at::kBFloat16;
  if (s == "float32") return at::kFloat;
  if (s == "float8_e4m3fn") return at::kFloat8_e4m3fn;
  throw std::invalid_argument("test dtype");
}
at::Tensor tensor(const json::Value& spec) {
  auto dims = ints(spec.at("shape"));
  const bool strided = spec.at("strided").boolean();
  if (strided) dims.back() *= 2;
  auto t = at::empty(dims, at::TensorOptions().dtype(dtype(spec.at("dtype").string())));
  return strided ? t.slice(-1, 0, dims.back(), 2) : t;
}
template<class Range> void write_ints(std::ostream& out, const Range& values) {
  out << '[';
  bool first = true;
  for (const auto x : values) { out << (first ? "" : ",") << x; first = false; }
  out << ']';
}
void run(const json::Value& op, std::ostream& out) {
  std::vector<I> layers;
  DevicePoolLayerIds ids;
  if (!op.at("layers").is_null()) { layers = ints(op.at("layers")); ids = layers; }
  const auto kind = op.at("kind").string();
  if (kind == "pool") {
    DevicePoolInfo info{"indexer", "kv", layers, IndexKeyBufferInfo{}};
    info.validate();
    out << "{\"valid\":true}";
  } else if (kind == "index") {
    IndexKeyBufferInfo info;
    info.page_size = op.at("page").integer();
    info.compress_ratio = op.at("ratio").integer();
    info.key_layout = static_cast<IndexKeyLayout>(op.at("layout").integer());
    if (!op.at("kernel_page").is_null()) info.kernel_page_size = op.at("kernel_page").integer();
    for (const auto& b : op.at("buffers").array()) info.buffers.push_back(tensor(b));
    info.validate(ids);
    out << "{\"valid\":true,\"page_bytes\":" << info.page_bytes()
        << ",\"kernel_bytes\":" << info.kernel_page_bytes() << ",\"views\":[";
    const auto views = info.page_views();
    for (std::size_t i = 0; i < views.size(); ++i) {
      out << (i ? "," : "") << "{\"shape\":"; write_ints(out, views[i].sizes());
      out << ",\"bytes\":" << views[i].nbytes() << ",\"alias\":"
          << (views[i].data_ptr() == info.buffers[i].data_ptr() ? "true" : "false") << '}';
    }
    out << "]}";
  } else if (kind == "paged") {
    std::vector<at::Tensor> buffers;
    for (const auto& b : op.at("buffers").array()) buffers.push_back(tensor(b));
    auto info = PagedBufferInfo::from_buffers(buffers, op.at("slots").integer(),
                                            op.at("layout").string());
    out << "{\"valid\":true,\"page_bytes\":" << info.page_bytes
        << ",\"slots\":" << info.page_slots << ",\"layout\":\"" << info.layout
        << "\",\"views\":[";
    for (std::size_t i = 0; i < buffers.size(); ++i) {
      out << (i ? "," : "") << "{\"shape\":"; write_ints(out, info.buffers[i].sizes());
      out << ",\"stride\":"; write_ints(out, info.buffers[i].strides());
      out << ",\"alias\":" << (info.buffers[i].is_same(buffers[i]) ? "true" : "false") << '}';
    }
    // A provider's destruction must not invalidate the retained storage.
    buffers.clear();
    for (auto& buffer : info.buffers) buffer.fill_(1);
    out << "],\"retained\":" << (info.buffers.front()[0].to(at::kFloat).sum().item<float>() ==
        info.buffers.front()[0].numel() ? "true" : "false") << '}';
  } else if (kind == "checkpoint") {
    CheckpointBufferInfo info;
    for (const auto& b : op.at("buffers").array())
      info.states.push_back({tensor(b), op.at("ring").integer(), dtype(op.at("dtype").string())});
    DevicePoolInfo pool{"state", "swa", layers, info};
    pool.validate();
    out << "{\"valid\":true,\"states\":[";
    const auto& retained = std::get<CheckpointBufferInfo>(pool.buffer_info).states;
    for (std::size_t i = 0; i < retained.size(); ++i) {
      out << (i ? "," : "") << "{\"shape\":"; write_ints(out, retained[i].pages.sizes());
      out << ",\"ring\":" << retained[i].ring_size << ",\"alias\":"
          << (retained[i].pages.is_same(info.states[i].pages) ? "true" : "false")
          << ",\"dtype_matches\":"
          << (retained[i].dtype == dtype(op.at("dtype").string()) ? "true" : "false") << '}';
    }
    out << "]}";
  } else if (kind == "mla") {
    MLABufferInfo info;
    info.layer_indices = ints(op.at("slots"));
    info.device_layer_num = op.at("device_layers").integer();
    info.dtype = dtype(op.at("dtype").string());
    if (op.at("split").boolean()) {
      MLASplitBuffers split;
      split.index_layer_indices = ints(op.at("index_slots"));
      if (!op.at("index_buffer").is_null()) split.index_k = tensor(op.at("index_buffer"));
      info.buffers = split;
    } else {
      std::vector<at::Tensor> buffers;
      for (const auto& b : op.at("buffers").array()) buffers.push_back(tensor(b));
      info.buffers = buffers;
    }
    info.validate(ids);
    out << "{\"valid\":true}";
  } else throw std::invalid_argument("test kind");
}
}  // namespace
int main() {
  at::set_num_threads(1);
  std::string line;
  while (std::getline(std::cin, line)) {
    std::ostringstream out;
    try { run(json::parse(line), out); std::cout << out.str() << '\n'; }
    catch (const std::exception&) { std::cout << "{\"valid\":false}\n"; }
  }
}
