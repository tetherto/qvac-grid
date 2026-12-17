#pragma once

#include <dlfcn.h>

#include <cstddef>
#include <cstdint>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <string>

struct XXH3_state_s;
using XXH3_state_t = XXH3_state_s;

struct XXH128_hash_t {
  std::uint64_t low64;
  std::uint64_t high64;
};

class Xxh3TestDigest final {
 public:
  Xxh3TestDigest() : state_(api().create()) {
    if (state_ == nullptr || api().reset(state_) != 0)
      throw std::runtime_error("could not initialize XXH3-128");
  }

  ~Xxh3TestDigest() {
    if (state_ != nullptr) (void)api().free(state_);
  }

  Xxh3TestDigest(const Xxh3TestDigest&) = delete;
  Xxh3TestDigest& operator=(const Xxh3TestDigest&) = delete;

  void update(const void* data, std::size_t size) {
    if (api().update(state_, data, size) != 0)
      throw std::runtime_error("XXH3-128 update failed");
  }

  [[nodiscard]] std::string hex() const {
    const XXH128_hash_t value = api().digest(state_);
    std::ostringstream output;
    output << std::hex << std::setfill('0')
           << std::setw(16) << value.high64
           << std::setw(16) << value.low64;
    return output.str();
  }

 private:
  struct Api {
    using Create = XXH3_state_t* (*)();
    using Free = int (*)(XXH3_state_t*);
    using Reset = int (*)(XXH3_state_t*);
    using Update = int (*)(XXH3_state_t*, const void*, std::size_t);
    using Digest = XXH128_hash_t (*)(const XXH3_state_t*);

    void* library{};
    Create create{};
    Free free{};
    Reset reset{};
    Update update{};
    Digest digest{};

    Api() {
      library = dlopen("libxxhash.so.0", RTLD_NOW | RTLD_LOCAL);
      if (library == nullptr)
        throw std::runtime_error(
            "libxxhash.so.0 is required for exhaustive weight fixtures");
      create = symbol<Create>("XXH3_createState");
      free = symbol<Free>("XXH3_freeState");
      reset = symbol<Reset>("XXH3_128bits_reset");
      update = symbol<Update>("XXH3_128bits_update");
      digest = symbol<Digest>("XXH3_128bits_digest");
    }

    ~Api() {
      if (library != nullptr) (void)dlclose(library);
    }

    template <typename Function>
    Function symbol(const char* name) {
      void* value = dlsym(library, name);
      if (value == nullptr)
        throw std::runtime_error(
            std::string("libxxhash is missing symbol ") + name);
      return reinterpret_cast<Function>(value);
    }
  };

  static const Api& api() {
    static const Api instance;
    return instance;
  }

  XXH3_state_t* state_{};
};
