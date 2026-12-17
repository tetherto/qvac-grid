// The humming launcher's host logic: the tuning-interval selection
// (min < M <= max, a non-positive max is unbounded), the cubin reader
// (kernel entry names and KernelData symbols) on a synthetic ELF, and the
// per-device module registry keyed by cubin path. CPU only.

#include "qvac_grid/layers/moe/humming_launcher.h"

#include <cstdint>
#include <cstring>
#include <unistd.h>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

void expect(bool condition, const std::string& what) {
  if (!condition) throw std::runtime_error("check failed: " + what);
}

template <typename F>
void expect_throws(F&& call, const std::string& what) {
  try {
    call();
  } catch (const std::exception&) {
    return;
  }
  throw std::runtime_error("expected an exception: " + what);
}

template <typename T>
void put(std::vector<char>& out, const T& value) {
  const auto* bytes = reinterpret_cast<const char*>(&value);
  out.insert(out.end(), bytes, bytes + sizeof(T));
}

#pragma pack(push, 1)
struct Ehdr {
  unsigned char ident[16];
  std::uint16_t type, machine;
  std::uint32_t version;
  std::uint64_t entry, phoff, shoff;
  std::uint32_t flags;
  std::uint16_t ehsize, phentsize, phnum, shentsize, shnum, shstrndx;
};
struct Shdr {
  std::uint32_t name, type;
  std::uint64_t flags, addr, offset, size;
  std::uint32_t link, info;
  std::uint64_t addralign, entsize;
};
struct Sym {
  std::uint32_t name;
  unsigned char info, other;
  std::uint16_t shndx;
  std::uint64_t value, size;
};
#pragma pack(pop)

// A cubin-shaped ELF: section 1 holds the uint32 values, 2 the symbol table,
// 3 its strings; one function symbol carries the CUDA entry flag 0x10.
std::filesystem::path write_cubin(const std::vector<std::pair<std::string, std::uint32_t>>& values,
                                  const std::string& kernel) {
  std::vector<char> data, strings(1, '\0');
  std::vector<Sym> symbols(1, Sym{});
  for (const auto& [name, value] : values) {
    symbols.push_back(Sym{static_cast<std::uint32_t>(strings.size()), 1, 0, 1,
                          static_cast<std::uint64_t>(data.size()), 4});
    strings.insert(strings.end(), name.begin(), name.end());
    strings.push_back('\0');
    put(data, value);
  }
  symbols.push_back(Sym{static_cast<std::uint32_t>(strings.size()), 2, 0x10, 1, 0, 0});
  strings.insert(strings.end(), kernel.begin(), kernel.end());
  strings.push_back('\0');
  std::vector<char> symbol_bytes;
  for (const auto& symbol : symbols) put(symbol_bytes, symbol);
  const std::uint64_t data_offset = sizeof(Ehdr);
  const std::uint64_t symbols_offset = data_offset + data.size();
  const std::uint64_t strings_offset = symbols_offset + symbol_bytes.size();
  const std::uint64_t sections_offset = strings_offset + strings.size();
  Ehdr header{};
  std::memcpy(header.ident, "\x7f" "ELF\x02\x01\x01", 7);
  header.machine = 190;
  header.shoff = sections_offset;
  header.ehsize = sizeof(Ehdr);
  header.shentsize = sizeof(Shdr);
  header.shnum = 4;
  std::vector<char> file;
  put(file, header);
  file.insert(file.end(), data.begin(), data.end());
  file.insert(file.end(), symbol_bytes.begin(), symbol_bytes.end());
  file.insert(file.end(), strings.begin(), strings.end());
  put(file, Shdr{});
  put(file, Shdr{0, 1, 0, 0, data_offset, data.size(), 0, 0, 4, 0});
  put(file, Shdr{0, 2, 0, 0, symbols_offset, symbol_bytes.size(), 3, 1, 8, sizeof(Sym)});
  put(file, Shdr{0, 3, 0, 0, strings_offset, strings.size(), 0, 0, 1, 0});
  const auto path = std::filesystem::temp_directory_path() /
                    ("qvac_grid_humming_" + std::to_string(::getpid()) + ".cubin");
  std::ofstream(path, std::ios::binary).write(file.data(), static_cast<std::streamsize>(file.size()));
  return path;
}

const char* const kUint32Symbols[] = {
    "SMEM_SIZE", "NUM_THREADS", "A_DTYPE_ID", "B_DTYPE_ID", "C_DTYPE_ID", "BS_DTYPE_ID",
    "PROBLEM_SHAPE_N", "PROBLEM_SHAPE_K", "BLOCK_SHAPE_M", "BLOCK_SHAPE_N", "BLOCK_SHAPE_K",
    "WARP_SHAPE_N", "PAD_SHAPE_N", "PAD_SHAPE_K", "NUM_EXPERTS", "INPUT_SCALE_GROUP_SIZE",
    "WEIGHT_SCALE_GROUP_SIZE", "WEIGHT_SCALE_GROUP_SIZE_N", "NUM_CTAS_PER_SM", "UMMA_CTA_GROUP_SIZE",
    "OUTPUT_CHUNK_ROWS", "OUTPUT_TILE_ROWS", "OUTPUT_TILE_COLUMNS", "NUM_STREAM_K_LOCKS_PER_TILE",
    "MULTI_CAST_SIZE_A", "MULTI_CAST_SIZE_B", "GEMM_TYPE_ID", "MMA_TYPE_ID"};
const char* const kFlagSymbols[] = {
    "USE_STREAM_K", "IS_FP_ZERO_POINT", "IS_CHANNEL_WEIGHT_SCALE", "IS_GROUP_WEIGHT_SCALE",
    "IS_BLOCK_WEIGHT_SCALE", "IS_TENSOR_WEIGHT_SCALE", "IS_CHANNEL_WEIGHT_SCALE_2",
    "IS_TENSOR_WEIGHT_SCALE_2", "HAS_ZERO_POINT", "HAS_BIAS", "HAS_INPUT_SCALE_2",
    "IS_TENSOR_INPUT_SCALE", "IS_TENSOR_INPUT_SCALE_2", "USE_M_MAJOR_INPUT_SCALE", "USE_TMA_A",
    "USE_TMA_AS", "USE_TMA_AS2", "USE_TMA_B", "USE_TMA_C", "USE_TMA_BS", "USE_TMA_BS2",
    "USE_TMA_BZP", "USE_TMA_BIAS", "USE_PDL", "USE_PACKED_K_LAYOUT", "USE_UMMA_SS",
    "USE_RAW_WEIGHT", "USE_FLAT_WEIGHT", "USE_LDMATRIX_DEQUANT", "USE_BLOCK_SCALED_MMA"};

}  // namespace

int main() {
  try {
    using qvac_grid::humming::find_interval;
    // Interval tables: [min, max] pairs; (0, 16], (16, 128], (128, inf).
    const std::vector<std::int64_t> bounds{0, 16, 16, 128, 128, 0};
    expect(find_interval(bounds, 1) == 0 && find_interval(bounds, 16) == 0, "first interval");
    expect(find_interval(bounds, 17) == 1 && find_interval(bounds, 128) == 1, "second interval");
    expect(find_interval(bounds, 129) == 2 && find_interval(bounds, 1 << 29) == 2, "unbounded tail");
    expect_throws([&] { (void)find_interval(bounds, 0); }, "M outside every interval");
    expect_throws([&] { (void)find_interval({0, 16}, 17); }, "M above a bounded table");
    expect_throws([&] { (void)find_interval({}, 1); }, "empty table");

    std::vector<std::pair<std::string, std::uint32_t>> values;
    std::uint32_t next = 1;
    for (const char* name : kUint32Symbols) values.emplace_back(name, next++);
    for (const char* name : kFlagSymbols) values.emplace_back(name, next++ % 2);
    const auto path = write_cubin(values, "_Z7hummingILi1EEvv");
    const auto metadata = qvac_grid::humming::read_cubin_metadata(path.string());
    expect(metadata.kernel_names.size() == 1 && metadata.kernel_names[0] == "_Z7hummingILi1EEvv",
           "kernel entry name");
    expect(metadata.data.smem_size == 1 && metadata.data.num_threads == 2, "first symbols");
    expect(metadata.data.problem_shape_n == 7 && metadata.data.block_shape_m == 9, "shape symbols");
    expect(metadata.data.gemm_type_id == 27 &&
               metadata.data.mma_type == static_cast<qvac_grid::humming::MmaType>(28),
           "type symbols");
    expect(metadata.data.use_stream_k == (29 % 2 == 1) && metadata.data.use_block_scaled_mma == (58 % 2 == 1),
           "flag symbols");
    expect(qvac_grid::humming::cubin_kernel_names(path.string()).size() == 1, "kernel names");
    values.pop_back();  // drop USE_BLOCK_SCALED_MMA
    const auto partial = write_cubin(values, "_Z7hummingILi2EEvv");
    expect_throws([&] { (void)qvac_grid::humming::read_cubin_metadata(partial.string()); },
                  "a missing KernelData symbol");
    const auto other = write_cubin({}, "_Z6unrelatedv");
    expect_throws([&] { (void)qvac_grid::humming::read_cubin_metadata(other.string()); },
                  "a cubin without a humming kernel");
    std::filesystem::remove(path);
    std::filesystem::remove(partial);
    std::filesystem::remove(other);

    // Sublayers running the same cubin on one device share one module, as
    // the release's registry keyed by cubin path; it unloads with its last
    // holder and another device loads its own.
    struct Module { int id; };
    qvac_grid::humming::SharedCubinRegistry<Module> registry;
    int loads = 0;
    const auto make = [&] { return std::make_shared<const Module>(Module{++loads}); };
    auto first = registry.get(0, "w13.cubin", make);
    auto second = registry.get(0, "w13.cubin", make);
    expect(first == second && loads == 1, "one module per device and cubin");
    auto other_cubin = registry.get(0, "w2.cubin", make);
    auto other_device = registry.get(1, "w13.cubin", make);
    expect(loads == 3 && other_cubin != first && other_device != first,
           "distinct cubins and devices load separately");
    first.reset();
    second.reset();
    expect(registry.get(0, "w13.cubin", make)->id == 4, "reloaded after its last holder");
    std::cout << "humming launcher: interval selection, cubin metadata and module sharing checks passed\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
