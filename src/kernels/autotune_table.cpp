#include "qvac_grid/kernels/autotune_table.h"

#include <ATen/detail/CUDAHooksInterface.h>
#include <cublasLt.h>
#include <cuda_runtime.h>
#include <dlfcn.h>

#include <array>
#include <sstream>
#include <stdexcept>

namespace qvac_grid {
namespace {
// The formats of a TRT-LLM MoE row normalized without the runner's extras.
constexpr AutotuneTable::TrtllmMoeFormats kUnrecordedMoeFormats{-1, -1};

// The stamp fields compared here. Of the recorded metadata fields,
// cudnn_version and cudnn_frontend_version are not: no native FlashInfer
// runner takes a cuDNN plan index. The FlashInfer release is fixed by the
// same build dependency as the sidecar recipes.
constexpr std::array<std::string_view, 4> kStampFields = {
    "gpu", "cuda_version", "cublas_version", "flashinfer_version"};

const std::string& field(const AutotuneEnvironment& environment, std::string_view name) {
  if (name == "gpu") return environment.gpu;
  if (name == "cuda_version") return environment.cuda_version;
  if (name == "flashinfer_version") return environment.flashinfer_version;
  return environment.cublas_version;
}

std::string cublas_lt_version() {
  // cublasLtGetProperty of the library this process loaded (LibTorch's), not
  // of the toolkit it was built with.
  using GetProperty = cublasStatus_t (*)(libraryPropertyType, int*);
  void* symbol = dlsym(RTLD_DEFAULT, "cublasLtGetProperty");
  if (symbol == nullptr) {
    static void* library = dlopen(
        ("libcublasLt.so." + std::to_string(CUBLAS_VER_MAJOR)).c_str(), RTLD_NOW | RTLD_LOCAL);
    if (library != nullptr) symbol = dlsym(library, "cublasLtGetProperty");
  }
  if (symbol == nullptr) return "unknown";
  const auto get_property = reinterpret_cast<GetProperty>(symbol);
  int major = 0, minor = 0, patch = 0;
  if (get_property(MAJOR_VERSION, &major) != CUBLAS_STATUS_SUCCESS ||
      get_property(MINOR_VERSION, &minor) != CUBLAS_STATUS_SUCCESS ||
      get_property(PATCH_LEVEL, &patch) != CUBLAS_STATUS_SUCCESS)
    return "unknown";
  return std::to_string(major) + '.' + std::to_string(minor) + '.' + std::to_string(patch);
}

std::string describe(const AutotuneEnvironment& environment) {
  std::string text;
  for (const auto name : kStampFields)
    text += (text.empty() ? "" : ", ") + std::string(name) + "=\"" +
            field(environment, name) + '"';
  return text;
}

// Empty when `stamp` (a table's "_metadata") admits `environment`: each field
// equal or "*". A field the stamp does not record is not compared, except
// "gpu".
std::string stamp_mismatch(const json::Value::Object& stamp,
                           const AutotuneEnvironment& environment) {
  std::string mismatch;
  for (const auto name : kStampFields) {
    const auto saved = stamp.find(name);
    if (saved == stamp.end() && name != "gpu") continue;
    const std::string recorded =
        saved == stamp.end() || !saved->second.is_string() ? "(none)" : saved->second.string();
    if (recorded == "*" || recorded == field(environment, name)) continue;
    mismatch += (mismatch.empty() ? "" : ", ") + std::string(name) + ": table \"" + recorded +
                "\" vs device \"" + field(environment, name) + '"';
  }
  return mismatch;
}

// Sections whose entries mean something only for the stamped GPU and
// libraries: FlashInfer tactics and BF16 GEMM modules matched to cuBLAS.
bool has_flashinfer_tactics(const json::Value::Object& table) {
  for (const auto name : {"flashinfer", "flashinfer_trtllm_moe", "flashinfer_moe", "bf16_gemm_modules"}) {
    const auto found = table.find(name);
    if (found != table.end() && !found->second.array().empty()) return true;
  }
  return false;
}

// Equal Triton launch configs: same fields with the same scalar values.
bool same_config(const json::Value::Object& a, const json::Value::Object& b) {
  if (a.size() != b.size()) return false;
  for (const auto& [name, value] : a) {
    const auto other = b.find(name);
    if (other == b.end()) return false;
    const auto& x = value;
    const auto& y = other->second;
    if (x.is_number() && y.is_number() ? x.number() != y.number()
        : x.is_string() && y.is_string() ? x.string() != y.string()
        : x.is_boolean() && y.is_boolean() ? x.boolean() != y.boolean()
        : !(x.is_null() && y.is_null()))
      return false;
  }
  return true;
}

std::int64_t next_positive_power_of_2(std::int64_t x) {
  if (x < 1) return 1;
  std::int64_t n = 1;
  while (n < x) n <<= 1;
  return n;
}

std::int64_t ceil_to_step(std::int64_t x, std::int64_t step) {
  return ((x + step - 1) / step) * step;
}

}  // namespace

AutotuneEnvironment AutotuneEnvironment::current(int device) {
  cudaDeviceProp properties{};
  if (const auto status = cudaGetDeviceProperties(&properties, device); status != cudaSuccess)
    throw std::runtime_error("cannot read the properties of CUDA device " +
                             std::to_string(device) + ": " + cudaGetErrorString(status));
  const long cudart = at::detail::getCUDAHooks().versionCUDART();
  return {properties.name,
          std::to_string(cudart / 1000) + '.' + std::to_string(cudart % 1000 / 10),
          cublas_lt_version(), QVAC_GRID_FLASHINFER_VERSION};
}

AutotuneTable::AutotuneTable(const json::Value& tuning)
    : AutotuneTable(tuning, Environments([] {
        int device = 0;
        if (const auto status = cudaGetDevice(&device); status != cudaSuccess)
          throw std::runtime_error(std::string("cannot read the current CUDA device: ") +
                                   cudaGetErrorString(status));
        return std::vector<AutotuneEnvironment>{AutotuneEnvironment::current(device)};
      })) {}

AutotuneTable::AutotuneTable(const json::Value& tuning,
                             const std::vector<AutotuneEnvironment>& devices)
    : AutotuneTable(tuning, Environments([&devices] { return devices; })) {}

AutotuneTable::AutotuneTable(const json::Value& tuning, const std::vector<int>& devices)
    : AutotuneTable(tuning, Environments([&devices] {
        std::vector<AutotuneEnvironment> environments;
        for (const int device : devices) environments.push_back(AutotuneEnvironment::current(device));
        return environments;
      })) {}

AutotuneTable::AutotuneTable(const json::Value& tuning, const Environments& devices) {
  const auto& root = tuning.object();
  std::vector<const json::Value::Object*> tables;
  const auto per_gpu = root.find("tables");
  if (per_gpu != root.end())
    for (const auto& table : per_gpu->second.array()) tables.push_back(&table.object());
  else
    tables.push_back(&root);
  // Triton rows beside per-GPU "tables" are device-independent launch
  // parameters: they apply on every GPU of the target, and a GPU without a
  // table of its own can still run every path that reads no FlashInfer tactic.
  const auto shared_triton = per_gpu != root.end() ? root.find("triton") : root.end();
  if (shared_triton != root.end()) load_triton(shared_triton->second);

  // An unstamped table holding only Triton configs (explicit launch
  // parameters, which mean the same kernel on any GPU of the target) needs
  // no device, so CPU-only callers never touch CUDA.
  const json::Value::Object* selected = nullptr;
  if (tables.size() == 1 && !tables.front()->contains("_metadata") &&
      !has_flashinfer_tactics(*tables.front())) {
    selected = tables.front();
  } else {
    const auto environments = devices();
    if (environments.empty()) throw std::invalid_argument("AutotuneTable needs a device");
    for (const auto& environment : environments)
      if (environment.gpu != environments.front().gpu)
        throw std::runtime_error("kernel package tuning has no autotune table for this GPU: "
                                 "mixed GPU models across local ranks");
    std::string rejected;
    for (const auto* table : tables) {
      std::string mismatch;
      if (const auto stamp = table->find("_metadata"); stamp == table->end()) {
        mismatch = has_flashinfer_tactics(*table)
                       ? "FlashInfer tactics without a \"_metadata\" stamp"
                       : "a table in \"tables\" without a \"_metadata\" stamp";
      } else {
        for (const auto& environment : environments)
          if (mismatch = stamp_mismatch(stamp->second.object(), environment); !mismatch.empty())
            break;
      }
      if (mismatch.empty()) {
        if (selected != nullptr)
          throw std::runtime_error("kernel package tuning has more than one autotune table for " +
                                   describe(environments.front()));
        selected = table;
      } else {
        rejected += "\n  " + mismatch;
      }
    }
    if (selected == nullptr) {
      std::string devices_text;
      for (const auto& environment : environments)
        devices_text += "\n  " + describe(environment);
      std::string message =
          "kernel package tuning has no autotune table for this GPU. FlashInfer tactics index "
          "GPU- and library-specific kernel lists, so choices recorded on one GPU do not "
          "carry over to another. Devices:" + devices_text + "\nPackaged tables:" + rejected +
          "\nRecord this GPU's table and add it to the package "
          "(kernels/BUILD.md, \"Per-GPU autotune tables\").";
      if (shared_triton == root.end()) throw std::runtime_error(message);
      // Only a FlashInfer lookup needs the missing table; it fails with this.
      missing_table_ = std::move(message);
      return;
    }
  }

  if (const auto found = selected->find("_metadata"); found != selected->end())
    metadata_ = found->second;
  if (const auto found = selected->find("_source"); found != selected->end())
    source_ = found->second;
  const auto& table = *selected;
  if (const auto found = table.find("flashinfer"); found != table.end()) {
    for (const auto& row_value : found->second.array()) {
      const auto& row = row_value.object();
      const auto& tactic = row.at("tactic");
      if (tactic.is_integer()) {
        flashinfer_[{row.at("op").string(), row.at("m_bucket").integer(),
                     row.at("n").integer(), row.at("k").integer()}] = tactic.integer();
        continue;
      }
      // Structured tactics (CuTe DSL tuples) are runner-specific: the cache key
      // carries the runner name.
      if (!tactic.is_array())
        throw std::runtime_error("FlashInfer tuning: tactic must be an integer or a tuple");
      flashinfer_values_[{row.at("op").string(), row.at("runner").string(),
                          row.at("m_bucket").integer(), row.at("n").integer(),
                          row.at("k").integer()}] = tactic;
    }
  }
  if (const auto found = table.find("flashinfer_trtllm_moe"); found != table.end()) {
    for (const auto& row_value : found->second.array()) {
      const auto& row = row_value.object();
      const TrtllmMoeShape shape{row.at("hidden_size").integer(),
          row.at("intermediate_size").integer(), row.at("num_experts").integer(),
          row.at("num_local_experts").integer(), row.at("top_k").integer()};
      const auto& tactic = row.at("tactic").array();
      const auto bucket = row.at("m_bucket").integer();
      // Rows normalized before output_width was recorded all came from
      // finalized calls (output [rows, hidden_size]).
      const auto width = row.contains("output_width") ? row.at("output_width").integer()
                                                      : shape.hidden_size;
      if (tactic.size() != 2 || bucket <= 0)
        throw std::runtime_error("TRT-LLM MoE tuning: expected [tile_N, config] per positive bucket");
      const auto op = row.contains("op") ? row.at("op").string() : std::string(kTrtllmFp4MoeOp);
      // extras: the runner's cache key options, as strings; dtype_act and
      // dtype_weights follow the op type, top_k and three expert counts.
      auto formats = kUnrecordedMoeFormats;
      if (row.contains("extras")) {
        const auto& extras = row.at("extras").array();
        if (extras.size() < 7)
          throw std::runtime_error("TRT-LLM MoE tuning: extras do not hold the runner's formats");
        formats = {std::stoll(extras[5].string()), std::stoll(extras[6].string())};
      }
      if (!trtllm_moe_.emplace(std::tuple{op, shape, formats, width, bucket},
              std::array<std::int64_t, 2>{tactic[0].integer(), tactic[1].integer()}).second)
        throw std::runtime_error("TRT-LLM MoE tuning: duplicate shape/bucket");
    }
  }
  if (const auto found = table.find("triton"); found != table.end()) load_triton(found->second);
  if (const auto found = table.find("bf16_gemm_modules"); found != table.end()) {
    for (const auto& row_value : found->second.array()) {
      const auto& row = row_value.object();
      const auto m = row.at("m").integer(), n = row.at("n").integer(), k = row.at("k").integer();
      const auto& module = row.at("module").string();
      if (m <= 0 || n <= 0 || k <= 0 || module.empty())
        throw std::runtime_error("BF16 GEMM tuning: expected positive m, n, k and a module id");
      if (!bf16_gemm_modules_.emplace(std::tuple{m, n, k}, module).second)
        throw std::runtime_error("BF16 GEMM tuning: duplicate (m, n, k) (" + std::to_string(m) +
                                 ", " + std::to_string(n) + ", " + std::to_string(k) + ")");
    }
  }
}

void AutotuneTable::load_triton(const json::Value& rows) {
  for (const auto& row_value : rows.array()) {
    const auto& row = row_value.object();
    std::vector<std::int64_t> key;
    if (const auto found = row.find("key"); found != row.end())
      for (const auto& value : found->second.array()) {
        if (!value.is_number()) break;  // pointer dtypes follow constexpr dimensions
        key.push_back(value.integer());
      }
    const auto& config = row.at("config").object();
    const auto [entry, added] = triton_.try_emplace({row.at("kernel").string(), key}, config);
    if (!added && !same_config(entry->second, config))
      throw std::runtime_error("conflicting Triton autotune results for " +
                               row.at("kernel").string());
  }
}

void AutotuneTable::require_table() const {
  if (!missing_table_.empty()) throw std::runtime_error(missing_table_);
}

std::vector<AutotuneTable::Bf16GemmModule> AutotuneTable::bf16_gemm_modules() const {
  std::vector<Bf16GemmModule> rows;
  for (const auto& [key, module] : bf16_gemm_modules_)
    rows.push_back({std::get<0>(key), std::get<1>(key), std::get<2>(key), module});
  return rows;
}

const std::string* AutotuneTable::bf16_gemm_module(std::int64_t m, std::int64_t n,
                                                   std::int64_t k) const {
  const auto found = bf16_gemm_modules_.find({m, n, k});
  return found == bf16_gemm_modules_.end() ? nullptr : &found->second;
}

std::int64_t AutotuneTable::hybrid_bucket(std::int64_t m) {
  // _PHASE1_END 256 (powers of two), then steps of 256 to 2048 and 512 to
  // 4096, then powers of two again; no upper clamp.
  if (m <= 0) return 1;
  if (m <= 256) return next_positive_power_of_2(m);
  if (m <= 2048) return ceil_to_step(m, 256);
  if (m <= 4096) return ceil_to_step(m, 512);
  return next_positive_power_of_2(m);
}

std::int64_t AutotuneTable::flashinfer_tactic(std::string_view op, std::int64_t m,
                                              std::int64_t n, std::int64_t k) const {
  require_table();
  const auto found =
      flashinfer_.find({std::string(op), hybrid_bucket(m), n, k});
  return found == flashinfer_.end() ? -1 : found->second;
}

const json::Value* AutotuneTable::flashinfer_tactic_value(std::string_view op,
    std::string_view runner, std::int64_t m, std::int64_t n, std::int64_t k) const {
  require_table();
  const auto found = flashinfer_values_.find(
      {std::string(op), std::string(runner), hybrid_bucket(m), n, k});
  return found == flashinfer_values_.end() ? nullptr : &found->second;
}

std::vector<std::int64_t> AutotuneTable::flashinfer_value_buckets(std::string_view op,
    std::string_view runner, std::int64_t n, std::int64_t k) const {
  require_table();
  std::vector<std::int64_t> buckets;
  for (const auto& [key, value] : flashinfer_values_) {
    (void)value;
    const auto& [key_op, key_runner, bucket, key_n, key_k] = key;
    if (key_op == op && key_runner == runner && key_n == n && key_k == k)
      buckets.push_back(bucket);
  }
  return buckets;
}

std::array<std::int64_t, 2> AutotuneTable::trtllm_moe_tactic(const TrtllmMoeShape& shape,
                                                             std::int64_t rows,
                                                             std::int64_t output_width,
                                                             const TrtllmMoeFormats& formats,
                                                             std::string_view op) const {
  require_table();
  const auto bucket = hybrid_bucket(rows);
  for (const auto& recorded : {formats, kUnrecordedMoeFormats}) {
    const auto found = trtllm_moe_.find({std::string(op), shape, recorded, output_width, bucket});
    if (found != trtllm_moe_.end()) return found->second;
  }
  return {-1, -1};
}

std::int64_t AutotuneTable::triton_config(std::string_view kernel,
                                          std::string_view field,
                                          const std::vector<std::int64_t>& key) const {
  auto found = triton_.find({std::string(kernel), key});
  if (key.empty()) {
    found = triton_.end();
    // Compatibility for existing single-specialization packages. A kernel
    // with more than one key must be resolved with its actual dimensions.
    for (auto candidate = triton_.begin(); candidate != triton_.end(); ++candidate) {
      if (candidate->first.first != kernel) continue;
      if (found != triton_.end())
        throw std::runtime_error("ambiguous Triton autotune result for " + std::string(kernel));
      found = candidate;
    }
  }
  if (found == triton_.end())
    throw std::runtime_error("no Triton autotune result packaged for " +
                             std::string(kernel) + " with the requested rank-local dimensions");
  const auto value = found->second.find(field);
  if (value == found->second.end())
    throw std::runtime_error("Triton autotune result for " + std::string(kernel) +
                             " has no " + std::string(field));
  return value->second.integer();
}

}  // namespace qvac_grid
