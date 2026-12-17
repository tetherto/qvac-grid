#include "qvac_grid/model_executor/debug_tensor_dump.h"

#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <map>
#include <mutex>
#include <string>

namespace qvac_grid {

namespace {

const char* dump_directory() {
  static const char* directory = std::getenv("QVAC_GRID_TENSOR_DUMP_DIR");
  return directory != nullptr && *directory != '\0' ? directory : nullptr;
}

}  // namespace

bool debug_tensor_dump_enabled() { return dump_directory() != nullptr; }

void debug_tensor_dump(std::string_view name, const at::Tensor& tensor) {
  const char* directory = dump_directory();
  if (directory == nullptr || !tensor.defined()) return;
  // Optional row filter (QVAC_GRID_TENSOR_DUMP_MAX_ROWS): skip tensors whose
  // leading dimension exceeds it, e.g. long prefills when dumping decode.
  static const std::int64_t max_rows = [] {
    const char* value = std::getenv("QVAC_GRID_TENSOR_DUMP_MAX_ROWS");
    return value != nullptr && *value != '\0' ? std::stoll(value) : std::int64_t{0};
  }();
  if (max_rows > 0 && tensor.dim() > 0 && tensor.size(0) > max_rows) return;
  static std::mutex mutex;
  static std::map<std::string, int, std::less<>> calls;
  const char* rank = std::getenv("QVAC_GRID_TP_RANK");
  const std::string rank_name =
      rank != nullptr && *rank != '\0'
          ? std::string(rank)
          : std::to_string(tensor.is_cuda() ? tensor.get_device() : 0);
  const at::Tensor host = tensor.detach().contiguous().to(at::kCPU);
  std::lock_guard lock(mutex);
  const std::filesystem::path root =
      std::filesystem::path(directory) / ("rank" + rank_name);
  std::filesystem::create_directories(root);
  const int call = calls[std::string(name)]++;
  const std::string file = std::string(name) + "." + std::to_string(call) + ".bin";
  std::ofstream(root / file, std::ios::binary)
      .write(static_cast<const char*>(host.const_data_ptr()),
             static_cast<std::streamsize>(host.nbytes()));
  std::string shape;
  for (const auto size : host.sizes())
    shape += (shape.empty() ? "" : ",") + std::to_string(size);
  std::ofstream(root / "index.jsonl", std::ios::app)
      << "{\"name\":\"" << name << "\",\"call\":" << call << ",\"dtype\":\""
      << c10::toString(host.scalar_type()) << "\",\"shape\":[" << shape
      << "],\"file\":\"" << file << "\"}\n";
}

}  // namespace qvac_grid
