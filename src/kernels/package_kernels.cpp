#include "qvac_grid/kernels/package_kernels.h"

#include "qvac_grid/kernels/cute_dsl_runtime.h"
#include "qvac_grid/kernels/deep_gemm_aot.h"

#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>

namespace qvac_grid {

struct PackageKernels::InductorPlan {
  json::Value description;
  std::vector<std::unique_ptr<TritonCubin>> kernels;
};

PackageKernels::PackageKernels(std::shared_ptr<const AotKernelPackage> package,
                               int device_index)
    : package_(std::move(package)), device_index_(device_index) {
  if (!package_) throw std::invalid_argument("PackageKernels needs a package");
  // Packaged modules hold SASS for exactly one architecture.
  cudaDeviceProp properties{};
  if (const cudaError_t status = cudaGetDeviceProperties(&properties, device_index_);
      status != cudaSuccess)
    throw std::runtime_error(std::string("cudaGetDeviceProperties: ") +
                             cudaGetErrorString(status));
  const std::string device_target =
      AotKernelPackage::compute_capability_target(properties.major, properties.minor);
  if (package_->manifest().target() != device_target)
    throw std::runtime_error("AOT package " + package_->manifest().manifest_id() +
                             " is built for " + package_->manifest().target() +
                             ", but device " + std::to_string(device_index_) + " (" +
                             properties.name + ") is " + device_target +
                             "; use the " + device_target + " package");
  // Triton and DeepGEMM kernels are compiled at run time only; a package
  // that still lists prebuilt Triton or DeepGEMM cubins predates that and is
  // rejected rather than half used.
  for (const auto& artifact : package_->manifest().artifacts())
    if (artifact.abi_kind == "triton_cuda_driver" ||
        artifact.abi_kind == "deep_gemm_cuda_driver")
      throw std::runtime_error(
          "AOT package " + package_->manifest().manifest_id() + " ships the " +
          (artifact.abi_kind == "triton_cuda_driver" ? "Triton" : "DeepGEMM") + " cubin " +
          artifact.file + "; Triton, CuTe DSL, TileLang and DeepGEMM kernels are compiled at "
          "run time only (manifest triton_runtime_compile). Use a current package");
  compile_device_.index = device_index_;
  compile_device_.multiprocessors = properties.multiProcessorCount;
  // The sidecar takes its settings from TritonCompileOptions::defaults()
  // (the server's --triton-compile-* flags reach it through the environment)
  // and starts on the first compile.
  if (package_->manifest().triton_runtime_compile()) {
    TritonCompileOptions options = TritonCompileOptions::defaults();
    if (!options.bundle.directory.empty() || !options.bundle.record_directory.empty())
      options.package_sha256 = sha256_file(package_->directory() / "manifest.json");
    options.arch = properties.major * 10 + properties.minor;
    const auto cache = std::filesystem::weakly_canonical(options.cache_dir);
    const auto directory = std::filesystem::weakly_canonical(package_->directory());
    const auto relative = cache.lexically_relative(directory);
    if (!relative.empty() && *relative.begin() != "..")
      throw std::runtime_error("--triton-compile-cache-dir must be outside the kernel artifact package");
    compiler_ = std::make_shared<TritonCompileSidecar>(std::move(options));
  }
}

PackageKernels::~PackageKernels() = default;

CompiledFlashinferModule PackageKernels::flashinfer_module(std::string_view operation) const {
  const auto& recipe = manifest().flashinfer_module(operation);
  std::lock_guard lock(compile_mutex_);
  if (const auto found = compiled_flashinfer_.find(operation); found != compiled_flashinfer_.end())
    return found->second;
  const c10::cuda::CUDAGuard guard(device_index_);
  require_not_capturing(current_stream(), "FlashInfer " + std::string(operation));
  auto compiled = compiler("FlashInfer " + std::string(operation)).compile_flashinfer(
      std::string(operation), recipe.recipe_sha256);
  if (compiled.abi_kind != recipe.abi_kind || compiled.sha256.size() != 64 ||
      sha256_file(compiled.path) != compiled.sha256)
    throw std::runtime_error("FlashInfer runtime binary integrity/ABI mismatch: " + std::string(operation));
  for (const auto& symbol : recipe.entrypoints)
    if (std::find(compiled.symbols.begin(), compiled.symbols.end(), symbol) == compiled.symbols.end())
      throw std::runtime_error("FlashInfer runtime binary missing " + symbol);
  std::cerr << "FlashInfer runtime compile: " << operation << " -> " << compiled.path
            << (compiled.cached ? " (cached)" : "") << " in " << compiled.seconds << " s\n";
  return compiled_flashinfer_.emplace(std::string(operation), std::move(compiled)).first->second;
}

CompiledFlashinferModule compile_flashinfer_module(const AotKernelPackage& package,
                                                   int device, std::string_view operation) {
  PackageKernels kernels(std::shared_ptr<const AotKernelPackage>(&package, [](const auto*) {}), device);
  return kernels.flashinfer_module(operation);
}

DeepGemmAot& PackageKernels::deep_gemm() const {
  std::lock_guard lock(mutex_);
  if (!deep_gemm_) deep_gemm_ = std::make_unique<DeepGemmAot>(*this);
  return *deep_gemm_;
}

TritonCompileSidecar& PackageKernels::compiler(const std::string& what) const {
  if (!compiler_)
    throw std::runtime_error("AOT package " + package_->manifest().manifest_id() +
                             " does not declare triton_runtime_compile, so it cannot serve " +
                             what + ": Triton, CuTe DSL and TileLang kernels are compiled "
                             "at run time only. Use a package whose manifest sets it");
  return *compiler_;
}

void PackageKernels::require_not_capturing(cudaStream_t stream, const std::string& what) {
  cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
  const cudaError_t status = cudaStreamIsCapturing(stream, &capture);
  if (status != cudaSuccess) {
    (void)cudaGetLastError();  // the query's error is not sticky; do not leak it
    throw std::runtime_error(what + " is not built yet, and whether its stream is in a CUDA "
                             "graph capture cannot be determined (" +
                             cudaGetErrorString(status) + "); resolve it before capture");
  }
  if (capture != cudaStreamCaptureStatusNone)
    throw std::runtime_error(what + " is not built yet and cannot be compiled during CUDA "
                             "graph capture; resolve it before capture");
}

cudaStream_t PackageKernels::current_stream() const {
  return c10::cuda::getCurrentCUDAStream(static_cast<c10::DeviceIndex>(device_index_)).stream();
}

const KernelArtifactRecord& PackageKernels::module_record(
    std::string_view operation) const {
  for (const auto& artifact : package_->manifest().artifacts()) {
    if (artifact.abi_kind == "tvm_ffi_safe_call" && artifact.operation == operation)
      return artifact;
  }
  throw std::runtime_error("AOT package " + package_->manifest().manifest_id() +
                           " has no TVM-FFI module " + std::string(operation));
}

std::string PackageKernels::find_jit_module(const std::string& id) const {
  const auto prefixed = "sgl_kernel_jit_" + id;
  const bool bare = has_module(id), recorded = has_module(prefixed);
  if (bare && recorded)
    throw std::runtime_error("kernel package " + manifest().manifest_id() +
                             " has both " + id + " and " + prefixed);
  return bare ? id : recorded ? prefixed : std::string();
}
bool PackageKernels::has_module(std::string_view operation) const {
  if (const auto* module = manifest().find_flashinfer_module(operation))
    return module->abi_kind == "tvm_ffi_safe_call";
  for (const auto& artifact : package_->manifest().artifacts()) {
    if (artifact.abi_kind == "tvm_ffi_safe_call" && artifact.operation == operation)
      return true;
  }
  return false;
}

void PackageKernels::require_c10_operator(std::string_view entrypoint) const {
  const KernelArtifactRecord* record = nullptr;
  for (const auto& artifact : manifest().artifacts()) {
    if (artifact.abi_kind == "c10_dispatcher" &&
        std::find(artifact.entrypoints.begin(), artifact.entrypoints.end(), entrypoint) !=
            artifact.entrypoints.end()) {
      if (record) throw std::invalid_argument("Ambiguous C10 package operator: " + std::string(entrypoint));
      record = &artifact;
    }
  }
  if (!record) throw std::invalid_argument("AOT package " + manifest().manifest_id() +
      " has no C10 operator " + std::string(entrypoint));
  std::lock_guard lock(mutex_);
  auto& library = libraries_[record->operation];
  if (!library) {
    const c10::cuda::CUDAGuard guard(device_index_);
    require_not_capturing(current_stream(), "C10 " + std::string(entrypoint));
    library = package_->load_c10_dispatcher(*record);
  }
}

TVMFFISafeCallType PackageKernels::tvm_function(std::string_view operation,
                                                std::string_view entrypoint) const {
  if (const auto* recipe = manifest().find_flashinfer_module(operation)) {
    const std::string symbol = "__tvm_ffi_" + std::string(entrypoint);
    if (recipe->abi_kind != "tvm_ffi_safe_call" ||
        std::find(recipe->entrypoints.begin(), recipe->entrypoints.end(), symbol) == recipe->entrypoints.end())
      throw std::runtime_error("FlashInfer recipe does not export " + symbol);
    {
      std::lock_guard lock(mutex_);
      const auto found = libraries_.find(operation);
      if (found != libraries_.end() && found->second)
        return reinterpret_cast<TVMFFISafeCallType>(found->second->symbol(symbol));
    }
    const auto compiled = flashinfer_module(operation);
    std::lock_guard lock(mutex_);
    auto& library = libraries_[std::string(operation)];
    if (!library) {
      require_not_capturing(current_stream(), "FlashInfer module " + std::string(operation));
      library = std::make_unique<AotLibrary>(compiled.path);
      library->set_cubin_resolver([sidecar = compiler_](const char* name, const char* hash) {
        const auto stream = c10::cuda::getCurrentCUDAStream().stream();
        require_not_capturing(stream, "FlashInfer cubin " + std::string(name));
        const auto path = sidecar->fetch_flashinfer_cubin(name, hash);
        if (sha256_file(path) != hash)
          throw std::runtime_error("FlashInfer cubin integrity mismatch: " + std::string(name));
        std::ifstream file(path, std::ios::binary);
        if (!file) throw std::runtime_error("cannot read FlashInfer cubin: " + path);
        return std::string(std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>());
      });
    }
    return reinterpret_cast<TVMFFISafeCallType>(library->symbol(symbol));
  }
  const KernelArtifactRecord& record = module_record(operation);
  const std::string symbol = "__tvm_ffi_" + std::string(entrypoint);
  bool listed = false;
  for (const auto& name : record.entrypoints) listed |= name == symbol;
  if (!listed)
    throw std::runtime_error("TVM-FFI module " + std::string(operation) +
                             " does not export " + symbol);
  std::lock_guard lock(mutex_);
  auto found = libraries_.find(operation);
  if (found == libraries_.end())
    found = libraries_
                .emplace(std::string(operation), package_->load_tvm_ffi(record))
                .first;
  return reinterpret_cast<TVMFFISafeCallType>(found->second->symbol(symbol));
}

TVMFFISafeCallType PackageKernels::cute_dsl_function(std::string_view operation,
                                                    const std::string& entry_json,
                                                    std::string_view entrypoint,
                                                    json::Value* metadata) const {
  const std::string what = "CuTe DSL module " + std::string(operation);
  TritonCompileSidecar& sidecar = compiler(what);
  const std::string symbol = entrypoint.empty() ? "" : "__tvm_ffi_" + std::string(entrypoint);
  std::lock_guard lock(compile_mutex_);
  auto found = compiled_cute_.find(entry_json);
  if (found == compiled_cute_.end()) {
    require_not_capturing(current_stream(), what);
    const CompiledCuteModule compiled = sidecar.compile_cute_dsl(entry_json, compile_device_);
    if (compiled.library.empty()) {
      // Resolved recipes: no module is selected for this call (ATen).
      found = compiled_cute_.emplace(entry_json, compiled).first;
    } else {
      std::cerr << "CuTe DSL runtime compile: " << operation << " -> " << compiled.library
                << (compiled.cached ? " (cached)" : "") << " in " << compiled.seconds << " s\n";
      if (!symbol.empty() && std::find(compiled.symbols.begin(), compiled.symbols.end(), symbol) ==
          compiled.symbols.end())
        throw std::runtime_error(what + " (" + compiled.library + ") does not export " + symbol);
      // Calls resolved to the same kernel identity share one library: one
      // compiled kernel serves every M.
      auto& library = compiled_modules_[compiled.library];
      if (!library) {
        // The module links NVIDIA's runtime by SONAME: the deployment's
        // verified copy (QVAC_GRID_CUTE_DSL_RUNTIME), else the installed
        // release's copy the sidecar reports; either is SHA-256 checked.
        (void)load_cute_dsl_runtime(compiled.cute_dsl_runtime);
        library = std::make_unique<AotLibrary>(compiled.library);
      }
      found = compiled_cute_.emplace(entry_json, compiled).first;
    }
  }
  if (metadata) *metadata = found->second.metadata;
  if (symbol.empty()) return nullptr;
  if (found->second.library.empty())
    throw std::runtime_error(what + ": no package module matches " + entry_json);
  return reinterpret_cast<TVMFFISafeCallType>(
      compiled_modules_.at(found->second.library)->symbol(symbol));
}

void PackageKernels::prepare_cute_dsl(std::string_view operation,
                                      const std::vector<std::string>& entries_json) const {
  const std::string what = "CuTe DSL module " + std::string(operation);
  TritonCompileSidecar& sidecar = compiler(what);
  std::lock_guard lock(compile_mutex_);
  std::vector<std::string> missing;
  for (const auto& entry : entries_json)
    if (!compiled_cute_.contains(entry)) missing.push_back(entry);
  // One entry gains nothing over its own request.
  if (missing.size() < 2) return;
  require_not_capturing(current_stream(), what);
  sidecar.prepare_cute_dsl(missing, compile_device_);
}

at::Tensor PackageKernels::inductor_operation(std::string_view operation,
                                            const std::vector<at::Tensor>& inputs) const {
  TORCH_CHECK(!inputs.empty(), "Inductor operation requires tensor inputs");
  const c10::cuda::CUDAGuard guard(device_index_);
  std::ostringstream descriptions;
  descriptions << '[';
  for (std::size_t i = 0; i < inputs.size(); ++i) {
    const auto& tensor = inputs[i];
    TORCH_CHECK(tensor.is_cuda() && tensor.get_device() == device_index_ &&
        tensor.scalar_type() == at::kFloat && tensor.storage_offset() == 0,
        "Inductor tensor program requires device-local FP32 inputs without storage offsets");
    if (i) descriptions << ',';
    descriptions << "{\"dtype\":\"float32\",\"shape\":[";
    for (int j = 0; j < tensor.dim(); ++j) {
      if (j) descriptions << ',';
      descriptions << tensor.size(j);
    }
    descriptions << "],\"stride\":[";
    for (int j = 0; j < tensor.dim(); ++j) {
      if (j) descriptions << ',';
      descriptions << tensor.stride(j);
    }
    descriptions << "]}";
  }
  descriptions << ']';
  const std::string shape = descriptions.str(), name(operation), key = name + shape;
  std::lock_guard lock(compile_mutex_);
  auto found = inductor_plans_.find(key);
  if (found == inductor_plans_.end()) {
    require_not_capturing(current_stream(), "Inductor " + name);
    auto& history = inductor_history_[name];
    std::string entry = "{\"operation\":" + json::quote_string(name) +
        ",\"inputs\":" + shape + ",\"history\":[";
    for (std::size_t i = 0; i < history.size(); ++i) {
      if (i) entry += ',';
      entry += history[i];
    }
    entry += "]}";
    auto plan = std::make_unique<InductorPlan>();
    plan->description = compiler("Inductor " + name).compile_inductor(entry, compile_device_);
    for (const auto& launch : plan->description.at("launches").array()) {
      const auto path = launch.at("cubin").string();
      if (sha256_file(path) != launch.at("sha256").string())
        throw std::runtime_error("Inductor cubin integrity mismatch: " + path);
      plan->kernels.push_back(std::make_unique<TritonCubin>(path,
          launch.at("symbol").string(), launch.at("threads").integer(),
          launch.at("shared").integer(), device_index_));
    }
    history.push_back(shape);
    found = inductor_plans_.emplace(key, std::move(plan)).first;
  }
  const auto& plan = *found->second;
  const auto& spec = plan.description;
  std::vector<at::Tensor> buffers;
  for (const auto& buffer : spec.at("buffers").array()) {
    const auto input = buffer.object().find("input");
    if (input != buffer.object().end()) buffers.push_back(inputs.at(input->second.integer()));
    else buffers.push_back(at::empty({buffer.at("bytes").integer()}, inputs.front().options().dtype(at::kByte)));
  }
  const auto& launches = spec.at("launches").array();
  for (std::size_t i = 0; i < launches.size(); ++i) {
    const auto& launch = launches[i];
    const auto& arguments = launch.at("arguments").array();
    std::vector<std::uint64_t> values(arguments.size());
    std::vector<void*> addresses(arguments.size());
    for (std::size_t j = 0; j < arguments.size(); ++j) {
      const auto& arg = arguments[j];
      const auto& type = arg.at("type").string();
      if (type == "pointer") {
        values[j] = reinterpret_cast<std::uint64_t>(buffers.at(arg.at("buffer").integer()).data_ptr()) +
                    arg.at("offset").integer();
      } else if (type == "i32" || type == "i64") {
        values[j] = static_cast<std::uint64_t>(arg.at("value").integer());
      } else if (type == "fp32") {
        const auto value = static_cast<float>(arg.at("value").number());
        std::memcpy(&values[j], &value, sizeof(value));
      } else throw std::runtime_error("unsupported Inductor CUDA parameter: " + type);
      addresses[j] = &values[j];
    }
    const auto& grid = launch.at("grid").array();
    plan.kernels[i]->launch(grid[0].integer(), grid[1].integer(), grid[2].integer(),
                           std::move(addresses), reinterpret_cast<CUstream>(current_stream()));
  }
  const auto& output = spec.at("output");
  TORCH_CHECK(output.at("dtype").string() == "float32", "Inductor output must be FP32");
  std::vector<std::int64_t> sizes, strides;
  for (const auto& size : output.at("shape").array()) sizes.push_back(size.integer());
  for (const auto& stride : output.at("stride").array()) strides.push_back(stride.integer());
  return at::empty({0}, inputs.front().options()).set_(
      buffers.at(output.at("buffer").integer()).storage(),
      output.at("offset").integer() / sizeof(float), sizes, strides);
}

CompiledTileLangModule PackageKernels::tilelang_module(const std::string& entry_json) const {
  const std::string what = "TileLang module " + entry_json;
  TritonCompileSidecar& sidecar = compiler(what);
  std::lock_guard lock(compile_mutex_);
  if (const auto found = compiled_tilelang_.find(entry_json); found != compiled_tilelang_.end())
    return found->second;
  require_not_capturing(current_stream(), what);
  const CompiledTileLangModule compiled = sidecar.compile_tilelang(entry_json, compile_device_);
  std::cerr << "TileLang runtime compile: " << entry_json << " -> " << compiled.library
            << compiled.cubin << (compiled.cached ? " (cached)" : "") << " in "
            << compiled.seconds << " s\n";
  return compiled_tilelang_.emplace(entry_json, compiled).first->second;
}

const TritonCubin& PackageKernels::tilelang_cubin(const std::string& entry_json) const {
  const CompiledTileLangModule compiled = tilelang_module(entry_json);
  if (compiled.cubin.empty())
    throw std::runtime_error("TileLang entry " + entry_json + " is not a cubin entry");
  std::lock_guard lock(compile_mutex_);
  auto& slot = tilelang_cubins_[entry_json];
  if (!slot) {
    // Loading a module is not allowed inside a capture either.
    require_not_capturing(current_stream(), "TileLang cubin " + entry_json);
    slot = std::make_unique<TritonCubin>(compiled.cubin, compiled.symbol, compiled.threads,
                                         compiled.shared, device_index_);
  }
  return *slot;
}

TritonCubin& PackageKernels::deep_gemm_cubin(const std::string& entry_json,
                                             std::uint32_t threads_per_block,
                                             std::uint32_t cluster_size) const {
  const std::string what = "DeepGEMM kernel " + entry_json;
  TritonCompileSidecar& sidecar = compiler(what);
  std::lock_guard lock(compile_mutex_);
  auto& slot = deep_gemm_cubins_[entry_json];
  if (!slot) {
    require_not_capturing(current_stream(), what);
    const CompiledDeepGemmKernel compiled = sidecar.compile_deep_gemm(entry_json);
    std::cerr << "DeepGEMM runtime compile: " << compiled.symbol << " -> " << compiled.cubin
              << (compiled.cached ? " (cached)" : "") << " in " << compiled.seconds << " s\n";
    // DeepGEMM kernels take no Triton scratch arguments. Every DeepGEMM kernel
    // is launched with programmatic dependent launch on; each waits on
    // cudaGridDependencySynchronize before reading its inputs.
    slot = std::make_unique<TritonCubin>(compiled.cubin, compiled.symbol, threads_per_block,
                                         /*dynamic_shared_bytes=*/0, device_index_,
                                         /*launch_pdl=*/true,
                                         /*append_triton_scratch=*/false, cluster_size);
  }
  return *slot;
}

const json::Value& PackageKernels::humming_plan(const std::string& entry_json) const {
  const std::string what = "humming MoE GEMM " + entry_json;
  TritonCompileSidecar& sidecar = compiler(what);
  std::lock_guard lock(compile_mutex_);
  if (const auto found = humming_plans_.find(entry_json); found != humming_plans_.end())
    return found->second;
  require_not_capturing(current_stream(), what);
  json::Value plan = sidecar.compile_humming(entry_json, compile_device_);
  std::cerr << "humming runtime compile: " << entry_json << " -> "
            << plan.at("intervals").array().size() << " interval kernels\n";
  return humming_plans_.emplace(entry_json, std::move(plan)).first->second;
}

void PackageKernels::prepare_triton(std::string_view kernel, const std::string& key) const {
  (void)compiled_cubin(kernel, key, reinterpret_cast<CUstream>(current_stream()));
}

void PackageKernels::launch_triton(std::string_view kernel, TritonLaunchArgs& args,
                                   std::string_view options_repr,
                                   std::array<std::uint32_t, 3> grid,
                                   CUstream stream) const {
  const std::string key = args.key(options_repr);
  compiled_cubin(kernel, key, stream)
      .launch(grid[0], grid[1], grid[2], args.launch_arguments(), stream);
}

const TritonCubin& PackageKernels::compiled_cubin(std::string_view kernel,
                                                  const std::string& key,
                                                  CUstream stream) const {
  const std::string what =
      "Triton specialization of " + std::string(kernel) + " for key " + key;
  TritonCompileSidecar& sidecar = compiler(what);
  std::lock_guard lock(compile_mutex_);
  auto& slot = compiled_[std::make_pair(std::string(kernel), key)];
  if (slot) return *slot;
  // A compile (and the module load after it) cannot run inside a stream
  // capture; the warm-up runs before every capture launch the same kernels.
  require_not_capturing(reinterpret_cast<cudaStream_t>(stream), what);
  // The sidecar qualifies a bare kernel name from
  // kernels/specs/python_kernel_modules.json.
  const CompiledTritonKernel compiled = sidecar.compile(std::string(kernel), key);
  std::cerr << "Triton runtime compile: " << kernel << ' ' << key << " -> "
            << compiled.cubin_path << (compiled.cached ? " (cached)" : "") << " in "
            << compiled.seconds << " s\n";
  slot = std::make_unique<TritonCubin>(compiled.cubin_path, compiled.symbol,
                                       compiled.threads_per_block,
                                       compiled.dynamic_shared_bytes, device_index_,
                                       compiled.launch_pdl, /*append_triton_scratch=*/true,
                                       compiled.cluster_size);
  return *slot;
}

const json::Value& PackageKernels::data(std::string_view name) const {
  std::lock_guard lock(mutex_);
  if (const auto found = data_.find(name); found != data_.end())
    return found->second;
  const PackageDataFile& file = package_->manifest().data_file(name);
  std::ifstream input(package_->artifact_path_for_data(file), std::ios::binary);
  if (!input)
    throw std::runtime_error("cannot read AOT package data file " + file.file);
  std::ostringstream contents;
  contents << input.rdbuf();
  return data_.emplace(std::string(name), json::parse(contents.str()))
      .first->second;
}

}  // namespace qvac_grid
