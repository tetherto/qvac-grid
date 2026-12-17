#include "qvac_grid/common/sha256.h"
#include "qvac_grid/common/constant_time.h"

#include <algorithm>
#include <array>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using qvac_grid::Sha256;
using qvac_grid::Sha256Backend;
namespace {
void require(bool value, const char* message) {
  if (!value) throw std::runtime_error(message);
}
Sha256Backend backend(std::string_view name) {
  if (name == "auto") return Sha256Backend::Auto;
  if (name == "portable") return Sha256Backend::Portable;
  if (name == "sha-ni") return Sha256Backend::ShaNi;
  if (name == "armv8") return Sha256Backend::Armv8;
  throw std::invalid_argument("unknown backend");
}
void check(std::string_view bytes, std::string_view expected, Sha256Backend path) {
  for (const std::size_t chunk : {1,7,55,56,63,64,65,127,128,129,1023,1048576}) {
    Sha256 hash(path);
    hash.update(nullptr, 0);
    for (std::size_t offset=0; offset<bytes.size(); offset+=chunk)
      hash.update(bytes.substr(offset, chunk));
    require(hash.finish() == expected, "SHA-256 vector/chunk mismatch");
    require(hash.finish() == expected, "SHA-256 finish must preserve snapshot");
  }
}
void compare_test() {
  using qvac_grid::constant_time_equal;
  require(constant_time_equal({}, {}), "empty comparison");
  for (std::size_t n=1; n<=256; ++n) {
    std::string a(n, '\0');
    for (std::size_t i=0; i<n; ++i) a[i] = static_cast<char>(i);
    require(constant_time_equal(a,a), "equal comparison");
    require(!constant_time_equal(a,std::string_view(a).substr(1)), "length comparison");
    require(!constant_time_equal(std::string_view(a).substr(1),a), "reverse length comparison");
    for (std::size_t i=0; i<n; ++i) {
      auto b=a; b[i]^=static_cast<char>(0xff);
      require(!constant_time_equal(a,b), "different byte comparison");
    }
  }
}
}
int main(int argc, char** argv) {
  try {
    const auto path = backend(argc>1 ? argv[1] : "auto");
    if (!qvac_grid::sha256_backend_available(path)) {
      bool rejected=false;
      try { Sha256 hash(path); } catch (const std::invalid_argument&) { rejected=true; }
      require(rejected, "unsupported backend did not reject");
      std::cout << "SKIP: CPU/build does not support " << argv[1] << '\n';
      return 77;
    }
    if (argc == 4) {
      const auto chunk = std::stoull(argv[2]);
      require(chunk>0 && chunk<=4*1024*1024, "invalid chunk size");
      std::ifstream input(argv[3], std::ios::binary);
      require(bool(input), "open differential input");
      std::vector<unsigned char> buffer(chunk);
      Sha256 hash(path);
      while (input) {
        input.read(reinterpret_cast<char*>(buffer.data()), buffer.size());
        hash.update(buffer.data(), static_cast<std::size_t>(input.gcount()));
      }
      require(input.eof(), "read differential input");
      std::cout << hash.finish() << '\n' << qvac_grid::sha256_file(argv[3]) << '\n';
      return 0;
    }
    check("", "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855", path);
    check("abc", "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad", path);
    check("abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq",
          "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1", path);
    check(std::string(1000000,'a'),
          "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0", path);
    Sha256 continued(path); continued.update("a");
    require(continued.finish() == qvac_grid::sha256_hex("a"), "snapshot digest");
    continued.update("bc");
    require(continued.finish() == qvac_grid::sha256_hex("abc"), "update after finish");
    compare_test();
    std::cout << "PASS " << (argc>1 ? argv[1] : "auto") << '\n';
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n'; return 1;
  }
}
