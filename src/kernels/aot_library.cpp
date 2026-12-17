#include "qvac_grid/kernels/aot_library.h"

#include <dlfcn.h>

#include <stdexcept>
#include <string_view>
#include <utility>
#include <mutex>
#include <unordered_map>
#include <limits>
#include <vector>
#include <algorithm>

namespace qvac_grid {

struct AotCubinLoader {
  void (*set_current)(const char*, int);
  std::function<std::string(const char*, const char*)> resolve;
};
namespace {
thread_local void* current_entry = nullptr;
std::mutex cubin_mutex;
// dlopen may return one module for multiple package owners. Their artifact
// resolvers are interchangeable (name + hash); retain live owners.
std::unordered_map<void*, std::vector<std::weak_ptr<AotCubinLoader>>> cubin_loaders;

void load_cubin(const char* name, const char* hash) {
  std::shared_ptr<AotCubinLoader> loader;
  {
    std::lock_guard lock(cubin_mutex);
    const auto it = cubin_loaders.find(current_entry);
    if (it != cubin_loaders.end())
      for (auto owner = it->second.rbegin(); owner != it->second.rend() && !loader; ++owner)
        loader = owner->lock();
  }
  if (!loader) throw std::runtime_error("FlashInfer cubin callback requires an active module call");
  const auto bytes = loader->resolve(name, hash);
  if (bytes.empty() || bytes.size() > std::numeric_limits<int>::max())
    throw std::runtime_error("FlashInfer cubin has invalid size: " + std::string(name));
  loader->set_current(bytes.data(), static_cast<int>(bytes.size()));
}
}  // namespace

AotCallScope::AotCallScope(void* entry) : previous_(current_entry) { current_entry = entry; }
AotCallScope::~AotCallScope() { current_entry = previous_; }

bool AotLibrary::set_cubin_resolver(
    std::function<std::string(const char*, const char*)> resolver) {
  auto set_callback = reinterpret_cast<void (*)(void (*)(const char*, const char*))>(
      dlsym(handle_, "FlashInferSetCubinCallback"));
  if (!set_callback) return false;
  auto set_current = reinterpret_cast<void (*)(const char*, int)>(symbol("FlashInferSetCurrentCubin"));
  cubin_loader_ = std::make_shared<AotCubinLoader>(AotCubinLoader{set_current, std::move(resolver)});
  set_callback(load_cubin);
  return true;
}

AotLibrary::AotLibrary(std::string path) : path_(std::move(path)) {
  // The wheel's binding translation unit exports an unused Python initializer,
  // while its Torch registrations are static constructors. Lazy relocation
  // lets a pure C++ process use the registrations without libpython.
  // RTLD_LOCAL: JIT modules built from the same sources export the same names
  // (FlashInfer's batch_prefill for bf16 and e4m3 KV), and a global load would
  // bind a later module to an earlier one's code.
  handle_ = dlopen(path_.c_str(), RTLD_LAZY | RTLD_LOCAL);
  if (handle_ == nullptr) {
    throw std::runtime_error(
        "failed to load AOT kernel library '" + path_ + "': " + dlerror());
  }
}

bool AotLibrary::has_operator(
    const char* qualified_name,
    const char* overload_name) const {
  return c10::Dispatcher::singleton()
      .findSchema({qualified_name, overload_name})
      .has_value();
}

void* AotLibrary::symbol(std::string_view name) const {
  dlerror();
  void* result = dlsym(handle_, std::string(name).c_str());
  if (const char* error = dlerror(); error != nullptr) {
    throw std::runtime_error(
        "AOT library '" + path_ + "' is missing symbol '" +
        std::string(name) + "': " + error);
  }
  if (cubin_loader_) {
    std::lock_guard lock(cubin_mutex);
    auto& owners = cubin_loaders[result];
    std::erase_if(owners, [](const auto& owner) { return owner.expired(); });
    if (std::none_of(owners.begin(), owners.end(), [&](const auto& owner) {
          return owner.lock() == cubin_loader_;
        })) owners.push_back(cubin_loader_);
  }
  return result;
}

}  // namespace qvac_grid
