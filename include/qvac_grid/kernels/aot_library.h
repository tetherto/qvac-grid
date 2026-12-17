#pragma once

#include <ATen/core/dispatch/Dispatcher.h>

#include <string>
#include <string_view>
#include <functional>
#include <memory>

namespace qvac_grid {

// FlashInfer's C cubin callback has no context argument. Preserve the active
// entrypoint per thread, including nested FFI calls, to select its own loader.
class AotCallScope final {
 public:
  explicit AotCallScope(void* entry);
  ~AotCallScope();
  AotCallScope(const AotCallScope&) = delete;
  AotCallScope& operator=(const AotCallScope&) = delete;
 private:
  void* previous_;
};

struct AotCubinLoader;

// Owns a native AOT shared object. SGL JIT and FlashInfer packages export
// TVM-FFI safe-call symbols; older Qwen packages may additionally register C10
// operators from static constructors.
class AotLibrary final {
 public:
  explicit AotLibrary(std::string path);

  AotLibrary(const AotLibrary&) = delete;
  AotLibrary& operator=(const AotLibrary&) = delete;
  AotLibrary(AotLibrary&&) = delete;
  AotLibrary& operator=(AotLibrary&&) = delete;

  [[nodiscard]] const std::string& path() const noexcept { return path_; }
  [[nodiscard]] bool has_operator(
      const char* qualified_name,
      const char* overload_name = "") const;
  [[nodiscard]] void* symbol(std::string_view name) const;

  // Returns false for modules without FlashInfer's dynamic cubin API.
  // Resolver returns verified cubin bytes, fetched by the compile sidecar.
  bool set_cubin_resolver(std::function<std::string(const char*, const char*)> resolver);

 private:
  std::string path_;
  void* handle_{nullptr};
  std::shared_ptr<AotCubinLoader> cubin_loader_;
};

}  // namespace qvac_grid
