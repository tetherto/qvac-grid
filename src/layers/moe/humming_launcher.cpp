// Host launcher of humming GEMM kernels. Ported from the humming-kernels
// release the build uses (kernels/specs/humming_kernels.json), csrc/launcher
// {launcher.cpp, tensor.h, tma.h, elf.h, utils.h}: Copyright the Humming
// contributors, Apache-2.0 (kernels/licenses/humming.txt). Changes: ATen
// tensors instead of the release's torch API shim, a per-sublayer kernel table
// filled at construction from a per-device module registry keyed by cubin
// path (the release's global registry), grid's error messages; the checks,
// TMA descriptors, grid sizes and launch arguments are the release's.
#include "qvac_grid/layers/moe/humming_launcher.h"

#include <ATen/ATen.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime_api.h>

#include <algorithm>
#include <cstring>
#include <fstream>
#include <map>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace qvac_grid::humming {
namespace {

#define HUMMING_CEIL_DIV(a, b) (((a) + (b) - 1) / (b))

template <typename... Args>
[[noreturn]] void fail(const Args&... args) {
  std::ostringstream message;
  message << "humming: ";
  (message << ... << args);
  throw std::runtime_error(message.str());
}

template <typename... Args>
void check(bool condition, const Args&... args) {
  if (!condition) fail(args...);
}

void check_curesult(CUresult result, const char* operation) {
  if (result == CUDA_SUCCESS) return;
  const char* name = nullptr;
  const char* message = nullptr;
  cuGetErrorName(result, &name);
  cuGetErrorString(result, &message);
  fail(operation, " failed with error: ", name ? name : "?", " (", message ? message : "?", ")");
}

// ---- elf.h ---------------------------------------------------------------
constexpr std::uint32_t kShtNobits = 8;
#pragma pack(push, 1)
struct Elf64Ehdr {
  unsigned char e_ident[16];
  std::uint16_t e_type, e_machine;
  std::uint32_t e_version;
  std::uint64_t e_entry, e_phoff, e_shoff;
  std::uint32_t e_flags;
  std::uint16_t e_ehsize, e_phentsize, e_phnum, e_shentsize, e_shnum, e_shstrndx;
};
struct Elf64Shdr {
  std::uint32_t sh_name, sh_type;
  std::uint64_t sh_flags, sh_addr, sh_offset, sh_size;
  std::uint32_t sh_link, sh_info;
  std::uint64_t sh_addralign, sh_entsize;
};
struct Elf64Sym {
  std::uint32_t st_name;
  unsigned char st_info, st_other;
  std::uint16_t st_shndx;
  std::uint64_t st_value, st_size;
};
#pragma pack(pop)

class CubinReader {
 public:
  explicit CubinReader(const std::string& path) {
    std::ifstream stream(path, std::ios::binary);
    check(static_cast<bool>(stream), "cannot open cubin ", path);
    stream.seekg(0, std::ios::end);
    data_.resize(static_cast<std::size_t>(stream.tellg()));
    stream.seekg(0);
    stream.read(data_.data(), static_cast<std::streamsize>(data_.size()));
    check(data_.size() >= sizeof(Elf64Ehdr) && std::memcmp(data_.data(), "\x7f" "ELF", 4) == 0 &&
              data_[4] == 2,
          path, " is not a 64-bit ELF cubin");
    const auto* header = reinterpret_cast<const Elf64Ehdr*>(data_.data());
    check(header->e_shoff + std::uint64_t(header->e_shnum) * sizeof(Elf64Shdr) <= data_.size(),
          path, ": truncated section table");
    const auto* sections = reinterpret_cast<const Elf64Shdr*>(data_.data() + header->e_shoff);
    for (int i = 0; i < header->e_shnum; ++i)
      if (sections[i].sh_type == 2)
        // PPU marks kernel entry points with 0x20; CUDA uses 0x10.
        read_symbols(sections, header->e_shnum, i, header->e_machine == 0x10E ? 0x20 : 0x10);
  }

  std::uint32_t u32(const std::string& name) const {
    const auto found = offsets_.find(name);
    check(found != offsets_.end(), "cubin symbol not found: ", name);
    if (found->second == 0) return 0;
    check(found->second + sizeof(std::uint32_t) <= data_.size(), "cubin symbol out of range: ", name);
    std::uint32_t value = 0;
    std::memcpy(&value, data_.data() + found->second, sizeof(value));
    return value;
  }
  bool flag(const std::string& name) const { return u32(name) > 0; }
  const std::vector<std::string>& kernel_names() const { return kernels_; }

 private:
  void read_symbols(const Elf64Shdr* sections, int count, int index, unsigned char kernel_flag) {
    const Elf64Shdr& table = sections[index];
    check(table.sh_entsize == sizeof(Elf64Sym) && table.sh_link < std::uint32_t(count),
          "malformed cubin symbol table");
    const Elf64Shdr& strings = sections[table.sh_link];
    const char* names = data_.data() + strings.sh_offset;
    const auto symbols = table.sh_size / table.sh_entsize;
    const auto* entries = reinterpret_cast<const Elf64Sym*>(data_.data() + table.sh_offset);
    for (std::uint64_t i = 0; i < symbols; ++i) {
      const Elf64Sym& symbol = entries[i];
      if (symbol.st_name == 0 || symbol.st_name >= strings.sh_size) continue;
      if (symbol.st_shndx >= count) continue;
      std::string name = names + symbol.st_name;
      if ((symbol.st_info & 0xF) == 2 && (symbol.st_other & kernel_flag) != 0) kernels_.push_back(name);
      const auto& section = sections[symbol.st_shndx];
      offsets_[name] = section.sh_type == kShtNobits ? 0 : section.sh_offset + symbol.st_value;
    }
  }

  std::vector<char> data_;
  std::map<std::string, std::uint64_t> offsets_;
  std::vector<std::string> kernels_;
};

// ---- utils.h -------------------------------------------------------------
std::uint32_t dtype_bits(std::uint32_t dtype_id) { return (dtype_id / 10000) % 100; }

at::ScalarType dtype_of(std::uint32_t dtype_id) {
  switch (dtype_id) {
    case 10080000: return at::kByte;
    case 11080000: return at::kChar;
    case 21080403: return at::kFloat8_e4m3fn;
    case 21080502: return at::kFloat8_e5m2;
    case 20080800: return at::kFloat8_e8m0fnu;
    case 21160510: return at::kHalf;
    case 21160807: return at::kBFloat16;
    case 21320823: return at::kFloat;
    default: {
      const auto bits = dtype_bits(dtype_id);
      if (bits == 4 || bits == 8) return at::kByte;
      fail("invalid dtype_id: ", dtype_id);
    }
  }
}

// ---- tma.h ---------------------------------------------------------------
CUtensorMapDataType tma_dtype(at::ScalarType type) {
  switch (type) {
    case at::kFloat: return CU_TENSOR_MAP_DATA_TYPE_FLOAT32;
    case at::kHalf: return CU_TENSOR_MAP_DATA_TYPE_FLOAT16;
    case at::kBFloat16: return CU_TENSOR_MAP_DATA_TYPE_BFLOAT16;
    case at::kInt: return CU_TENSOR_MAP_DATA_TYPE_INT32;
    case at::kLong: return CU_TENSOR_MAP_DATA_TYPE_INT64;
    case at::kShort: return CU_TENSOR_MAP_DATA_TYPE_UINT16;
    case at::kChar:
    case at::kByte:
    case at::kFloat8_e8m0fnu:
    case at::kFloat8_e5m2:
    case at::kFloat8_e4m3fn:
    case at::kFloat8_e4m3fnuz: return CU_TENSOR_MAP_DATA_TYPE_UINT8;
    default: fail("unsupported dtype for TMA: ", c10::toString(type));
  }
}

CUtensorMapSwizzle swizzle(std::uint32_t bytes) {
  switch (bytes) {
    case 0: return CU_TENSOR_MAP_SWIZZLE_NONE;
    case 32: return CU_TENSOR_MAP_SWIZZLE_32B;
    case 64: return CU_TENSOR_MAP_SWIZZLE_64B;
    case 128: return CU_TENSOR_MAP_SWIZZLE_128B;
    default: fail("unsupported swizzle bytes ", bytes);
  }
}

CUtensorMap make_tma_desc(const at::Tensor& tensor, std::vector<std::uint32_t> smem_dims,
                          std::uint32_t swizzle_bytes, const char* name) {
  CUtensorMap map{};
  if (!tensor.defined() || smem_dims.empty()) return map;
  const auto ndim = static_cast<std::uint32_t>(tensor.dim());
  const auto element = static_cast<std::uint64_t>(tensor.element_size());
  std::vector<std::uint64_t> dims(ndim), strides(ndim > 1 ? ndim - 1 : 1);
  for (std::uint32_t i = 0; i < ndim; ++i) dims[i] = std::uint64_t(tensor.size(ndim - 1 - i));
  for (std::uint32_t i = 0; i + 1 < ndim; ++i)
    strides[i] = std::uint64_t(tensor.stride(ndim - 2 - i)) * element;
  std::vector<std::uint32_t> element_strides(ndim, 1);
  const CUresult result = cuTensorMapEncodeTiled(
      &map, tma_dtype(tensor.scalar_type()), ndim, tensor.data_ptr(), dims.data(), strides.data(),
      smem_dims.data(), element_strides.data(), CU_TENSOR_MAP_INTERLEAVE_NONE, swizzle(swizzle_bytes),
      CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  if (result != CUDA_SUCCESS) {
    const char* message = nullptr;
    cuGetErrorString(result, &message);
    fail("TMA Encode Failed for ", name, ": ", message ? message : "?");
  }
  return map;
}

// ---- tensor.h ------------------------------------------------------------
void check_tensor_common(const at::Tensor& tensor, const char* name, int device,
                         at::ScalarType dtype,
                         const std::optional<std::vector<std::int64_t>>& shape = std::nullopt,
                         bool require_alignment = true) {
  check(tensor.is_contiguous(), name, " must be contiguous");
  check(tensor.is_cuda() && tensor.get_device() == device, name, " must be on the launch device");
  if (require_alignment)
    check(reinterpret_cast<std::uintptr_t>(tensor.data_ptr()) % 16 == 0, name,
          ".data_ptr() must be 16-byte aligned");
  if (shape) {
    const auto& expected = *shape;
    if (expected.size() == 1 && expected[0] == 1) {
      check(tensor.dim() == 0 || (tensor.dim() == 1 && tensor.size(0) == 1), name,
            " must hold one element");
    } else {
      check(tensor.dim() == std::int64_t(expected.size()), name, ".dim() ", tensor.dim(), " != ",
            expected.size());
      for (std::int64_t i = 0; i < tensor.dim(); ++i)
        check(tensor.size(i) == expected[i], name, ".size(", i, ") ", tensor.size(i), " != ", expected[i]);
    }
  }
  check(tensor.scalar_type() == dtype, name, ".dtype ", c10::toString(tensor.scalar_type()), " != ",
        c10::toString(dtype));
}

void check_tensor_a(const at::Tensor& a, const KernelData& k, int device) {
  const std::int64_t shape_k = k.problem_shape_k - k.pad_shape_k;
  check_tensor_common(a, "a", device, dtype_of(k.a_dtype_id),
                      std::vector<std::int64_t>{a.size(0), dtype_bits(k.a_dtype_id) == 4 ? shape_k / 2 : shape_k});
}

void check_tensor_b(const at::Tensor& b, const KernelData& k, int device) {
  std::uint32_t shape_k = k.problem_shape_k;
  const std::uint32_t bits = dtype_bits(k.b_dtype_id);
  std::uint32_t pack_k = 256 / dtype_bits(k.a_dtype_id);
  if (k.use_packed_k_layout) pack_k = 64;
  std::vector<std::int64_t> shape;
  if (k.gemm_type_id != 0) shape.push_back(k.num_experts);
  if (k.use_raw_weight || k.use_flat_weight) {
    if (!k.use_ldmatrix_dequant && dtype_bits(k.a_dtype_id) == 8 && bits < 8)
      shape_k = HUMMING_CEIL_DIV(shape_k, 128) * 128;
    shape.push_back(k.problem_shape_n);
    shape.push_back(std::int64_t(shape_k) * bits / 32);
  } else {
    shape.push_back(shape_k / pack_k);
    shape.push_back(std::int64_t(k.problem_shape_n) * pack_k * bits / 32);
  }
  check_tensor_common(b, "b", device, at::kInt, shape);
}

void check_tensor_c(const at::Tensor& c, const KernelData& k, int device, std::int64_t m,
                    std::int64_t top_k) {
  check_tensor_common(c, "c", device, dtype_of(k.c_dtype_id),
                      std::vector<std::int64_t>{m * (k.gemm_type_id == 1 ? top_k : 1),
                                                std::int64_t(k.problem_shape_n - k.pad_shape_n)});
}

void check_tensor_as(const std::optional<at::Tensor>& t, const KernelData& k, int device,
                     std::int64_t m) {
  if (dtype_bits(k.a_dtype_id) == 16) {
    check(!t, "as must be none when input quantization is disabled");
    return;
  }
  check(t.has_value(), "as must not be none for 4b or 8b activation");
  const std::uint32_t group = k.input_scale_group_size;
  const std::uint32_t groups = group == 0 ? 1 : HUMMING_CEIL_DIV(k.problem_shape_k, group);
  const std::int64_t m_pad = (m + 3) / 4 * 4;
  if (k.use_block_scaled_mma && group > 0) {
    check_tensor_common(*t, "as", device, at::kInt,
                        k.use_m_major_input_scale
                            ? std::vector<std::int64_t>{HUMMING_CEIL_DIV(groups, 4), m_pad}
                            : std::vector<std::int64_t>{m, HUMMING_CEIL_DIV(groups, 4)});
  } else if (k.is_tensor_input_scale) {
    check_tensor_common(*t, "as", device, at::kFloat, std::vector<std::int64_t>{1});
  } else {
    std::vector<std::int64_t> shape;
    if (k.use_m_major_input_scale && group > 0) shape = {std::int64_t(groups), m_pad};
    else if (k.use_m_major_input_scale) shape = {1, m};
    else shape = {m, std::int64_t(groups)};
    check_tensor_common(*t, "as", device, at::kFloat, shape);
  }
}

void check_tensor_as2(const std::optional<at::Tensor>& t, const KernelData& k, int device,
                      std::int64_t m) {
  if (!k.has_input_scale_2) {
    check(!t, "as2 is not used by input_quant_mode");
    return;
  }
  check(t.has_value(), "as2 must not be none for the configured input_quant_mode");
  std::vector<std::int64_t> shape;
  if (k.is_tensor_input_scale_2) shape = {1};
  else if (k.use_m_major_input_scale) shape = {1, m};
  else shape = {m, 1};
  check_tensor_common(*t, "as2", device, at::kFloat, shape);
}

void check_tensor_bs(const at::Tensor& t, const KernelData& k, int device) {
  if (k.is_tensor_weight_scale) {
    check_tensor_common(t, "bs", device, at::kFloat,
                        std::vector<std::int64_t>{k.gemm_type_id != 0 ? std::int64_t(k.num_experts) : 1});
    return;
  }
  const std::uint32_t group = k.weight_scale_group_size, group_n = k.weight_scale_group_size_n;
  const std::uint32_t groups = group == 0 ? 1 : HUMMING_CEIL_DIV(k.problem_shape_k, group);
  const std::uint32_t groups_n = group_n == 0 ? 1 : HUMMING_CEIL_DIV(k.problem_shape_n, group_n);
  std::vector<std::int64_t> shape;
  auto dtype = dtype_of(k.bs_dtype_id);
  if (k.gemm_type_id != 0) shape.push_back(k.num_experts);
  if (k.use_block_scaled_mma && group > 0) {
    dtype = at::kInt;
    const std::uint32_t vec = 256 / dtype_bits(k.a_dtype_id) / group;
    if (k.mma_type == MmaType::UMMA) {
      shape.push_back(HUMMING_CEIL_DIV(groups, 4));
      shape.push_back(HUMMING_CEIL_DIV(k.problem_shape_n, 128) * 128);
    } else {
      shape.push_back(groups / (vec == 1 ? 2 : 4));
      shape.push_back(k.problem_shape_n / (vec == 1 ? 2 : 1));
    }
  } else {
    shape.push_back(groups);
    shape.push_back(k.is_block_weight_scale ? groups_n : k.problem_shape_n);
  }
  check_tensor_common(t, "bs", device, dtype, shape);
}

void check_tensor_bzp(const std::optional<at::Tensor>& t, const KernelData& k, int device) {
  if (!k.has_zero_point) return;
  check(t.has_value(), "bzp must not be none if has_zero_point");
  const std::uint32_t bits = dtype_bits(k.b_dtype_id) <= 4 ? 4 : 8;
  const std::uint32_t group = k.weight_scale_group_size;
  const std::uint32_t groups = group == 0 ? 1 : HUMMING_CEIL_DIV(k.problem_shape_k, group);
  std::vector<std::int64_t> shape;
  if (k.gemm_type_id != 0) shape.push_back(k.num_experts);
  at::ScalarType dtype;
  if (k.is_fp_zero_point) {
    shape.push_back(groups);
    shape.push_back(k.problem_shape_n);
    dtype = dtype_of(k.c_dtype_id);
  } else {
    std::uint32_t vec = 1;
    if (k.use_block_scaled_mma && dtype_bits(k.a_dtype_id) == 4 && group > 0) vec = 256 / 4 / group;
    shape.push_back(groups / vec);
    shape.push_back(std::int64_t(k.problem_shape_n) * bits * vec / 32);
    dtype = at::kInt;
  }
  check_tensor_common(*t, "bzp", device, dtype, shape);
}

void check_tensor_bias(const std::optional<at::Tensor>& t, const KernelData& k, int device) {
  if (!k.has_bias) return;
  check(t.has_value(), "bias must not be none if has_bias");
  std::vector<std::int64_t> shape;
  if (k.gemm_type_id != 0) shape.push_back(k.num_experts);
  shape.push_back(k.problem_shape_n);
  check_tensor_common(*t, "bias", device, dtype_of(k.c_dtype_id), shape);
}

void check_tensor_bs2(const std::optional<at::Tensor>& t, const KernelData& k, int device) {
  if (k.is_channel_weight_scale_2) {
    check(t.has_value(), "bs2 must not be none if is_channel_weight_scale_2");
    std::vector<std::int64_t> shape;
    if (k.gemm_type_id != 0) shape.push_back(k.num_experts);
    shape.push_back(k.problem_shape_n);
    check_tensor_common(*t, "bs2", device, dtype_of(k.c_dtype_id), shape);
  } else if (k.is_tensor_weight_scale_2) {
    check(t.has_value(), "bs2 must not be none if is_tensor_weight_scale_2");
    check_tensor_common(*t, "bs2", device, at::kFloat,
                        std::vector<std::int64_t>{k.gemm_type_id != 0 ? std::int64_t(k.num_experts) : 1});
  }
}

void check_tensor_locks(const std::optional<at::Tensor>& t, const KernelData& k, int device,
                        std::uint32_t num_ctas) {
  if (!k.use_stream_k) return;
  check(t.has_value(), "locks must not be none if use_stream_k");
  check_tensor_common(*t, "locks", device, at::kInt);
  const std::uint32_t cluster = k.multi_cast_size_a * k.multi_cast_size_b * k.umma_cta_group_size;
  const std::uint32_t groups = num_ctas / cluster;
  const std::uint64_t tiles = std::uint64_t(groups + groups / 10) * cluster;
  const std::uint64_t required = tiles * k.num_stream_k_locks_per_tile;
  check(std::uint64_t(t->numel()) >= required, "locks requires at least ", required,
        " int32 elements, got ", t->numel());
}

void check_tensor_moe(const GemmOperands& o, const KernelData& k, int device, std::int64_t m) {
  if (k.gemm_type_id == 1) {
    check(o.sorted_ids && o.expert_ids && o.num_tokens_padded,
          "sorted_ids, expert_ids and num_tokens_padded are required by the indexed GEMM");
    check_tensor_common(*o.sorted_ids, "sorted_ids", device, at::kInt, std::nullopt, false);
    check_tensor_common(*o.expert_ids, "expert_ids", device, at::kInt, std::nullopt, false);
    check_tensor_common(*o.num_tokens_padded, "num_tokens_padded", device, at::kInt, std::nullopt, false);
  }
  if (k.gemm_type_id == 2 || k.gemm_type_id == 3) {
    check(o.expert_layout.has_value(), "expert_layout must not be none for grouped gemm");
    const auto dtype = o.expert_layout->scalar_type();
    check(dtype == at::kInt || dtype == at::kLong, "expert_layout must be int32 or int64");
    if (k.gemm_type_id == 3) {
      check(k.num_experts > 0 && m % k.num_experts == 0,
            "grouped masked input rows must divide evenly by experts");
      check_tensor_common(*o.expert_layout, "expert_num_tokens", device, dtype,
                          std::vector<std::int64_t>{k.num_experts}, false);
    } else {
      check_tensor_common(*o.expert_layout, "expert_token_offset", device, dtype,
                          std::vector<std::int64_t>{std::int64_t(k.num_experts) + 1}, false);
    }
  }
}

CUtensorMap tma_a(at::Tensor t, const KernelData& k) {
  if (!k.use_tma_a) return CUtensorMap{};
  const std::uint32_t block_m = k.block_shape_m / k.umma_cta_group_size;
  std::uint32_t block_k = k.block_shape_k, swizzle_bytes = 128;
  const std::uint32_t bits = dtype_bits(k.a_dtype_id);
  if (k.block_shape_k * bits == 512) swizzle_bytes = 64;
  else block_k = 1024 / bits;
  const std::uint32_t block_k_packed = bits < 8 ? block_k * bits / 8 : block_k;
  t = t.view({-1, t.size(-1)});
  if (k.mma_type == MmaType::WGMMA && bits >= 8 && t.size(1) * bits % 1024 == 0 &&
      k.block_shape_k * bits > 1024) {
    CUtensorMap map{};
    const std::uint32_t slab = 1024 / bits;
    std::uint64_t dims[] = {slab, std::uint64_t(t.size(0)), std::uint64_t(t.size(1)) / slab};
    std::uint64_t strides[] = {std::uint64_t(t.size(1)) * bits / 8, 128};
    std::uint32_t box[] = {slab, block_m, k.block_shape_k / slab};
    std::uint32_t element_strides[] = {1, 1, 1};
    const CUresult result = cuTensorMapEncodeTiled(&map, tma_dtype(t.scalar_type()), 3, t.data_ptr(), dims,
        strides, box, element_strides, CU_TENSOR_MAP_INTERLEAVE_NONE, swizzle(128),
        CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    check(result == CUDA_SUCCESS, "TMA Encode Failed for A K slabs: ", int(result));
    return map;
  }
  return make_tma_desc(t, {block_k_packed, block_m}, swizzle_bytes, "a");
}

CUtensorMap tma_as(const std::optional<at::Tensor>& t_, const KernelData& k) {
  if (!t_ || !k.use_tma_as) return CUtensorMap{};
  std::uint32_t block_m = k.block_shape_m;
  if (k.gemm_type_id == 2 || k.gemm_type_id == 3) block_m += 4;
  const std::uint32_t group = k.input_scale_group_size;
  const std::uint32_t groups = group == 0 ? 1 : HUMMING_CEIL_DIV(k.block_shape_k, group);
  at::Tensor t = *t_;
  if (k.use_block_scaled_mma && group > 0) {
    t = t.view({-1, t.size(-1)});
    const std::uint32_t words = HUMMING_CEIL_DIV(groups, 4);
    if (!k.use_m_major_input_scale)
      return make_tma_desc(t, {std::max(words, 4u), k.block_shape_m}, 0, "as");
    if (block_m <= 256) return make_tma_desc(t, {block_m, words}, 0, "as");
    CUtensorMap map{};
    std::uint64_t dims[] = {std::uint64_t(t.size(1)) / 2, std::uint64_t(t.size(0))};
    std::uint64_t strides[] = {std::uint64_t(t.stride(0)) * t.element_size()};
    std::uint32_t box[] = {block_m / 2, words};
    std::uint32_t element_strides[] = {1, 1};
    const CUresult result = cuTensorMapEncodeTiled(&map, CU_TENSOR_MAP_DATA_TYPE_UINT64, 2, t.data_ptr(), dims,
        strides, box, element_strides, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE,
        CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    check(result == CUDA_SUCCESS, "TMA Encode Failed for wide M-major AS: ", int(result));
    return map;
  }
  if (group == 0) return make_tma_desc(t.view({-1}), {block_m}, 0, "as");
  return make_tma_desc(t.view({-1, t.size(-1)}), {block_m, groups}, 0, "as");
}

CUtensorMap tma_as2(const std::optional<at::Tensor>& t, const KernelData& k) {
  if (!t || !k.use_tma_as2) return CUtensorMap{};
  std::uint32_t block_m = k.block_shape_m;
  if (k.gemm_type_id == 2 || k.gemm_type_id == 3) block_m += 4;
  return make_tma_desc(t->view({-1}), {block_m}, 0, "as2");
}

CUtensorMap tma_b(at::Tensor t, const KernelData& k) {
  if (!k.use_tma_b) return CUtensorMap{};
  const std::uint32_t bits = dtype_bits(k.b_dtype_id), block_n = k.block_shape_n, block_k = k.block_shape_k;
  if (k.use_flat_weight) {
    CUtensorMap map{};
    const bool wgmma_ss = k.mma_type == MmaType::WGMMA && !k.use_ldmatrix_dequant;
    const std::uint64_t warp_n = wgmma_ss ? k.warp_shape_n : 16;
    const std::uint64_t shape_n = k.problem_shape_n;
    const std::uint64_t experts = std::max(1u, k.num_experts);
    const std::uint64_t row_bytes = std::uint64_t(t.size(-1)) * 4;
    std::uint64_t dims[] = {64, 64 / warp_n, shape_n / 64, warp_n / 16, row_bytes / 16 * experts};
    std::uint64_t strides[] = {warp_n * 16, 1024, 256, shape_n * 16};
    std::uint32_t box[] = {64, std::uint32_t(std::min(64u, block_n) / warp_n), (block_n + 63) / 64,
                           std::uint32_t(warp_n / 16), block_k * bits / 128};
    std::uint32_t element_strides[] = {1, 1, 1, 1, 1};
    const CUresult result = cuTensorMapEncodeTiled(&map, CU_TENSOR_MAP_DATA_TYPE_INT32, 5, t.data_ptr(), dims,
        strides, box, element_strides, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE,
        CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    check(result == CUDA_SUCCESS, "TMA Encode Failed for flat weights: ", int(result));
    return map;
  }
  if (k.use_raw_weight) {
    const bool expand = bits < 8 && dtype_bits(k.a_dtype_id) == 8;
    const std::uint32_t smem_bits = expand ? 8 : bits;
    const std::uint32_t swizzle_bytes = expand ? 128 : std::min(128u, block_k * smem_bits / 8);
    const std::uint32_t box_n =
        std::min(256u, k.use_umma_ss ? std::max(128u, block_n) : block_n);
    if (expand) {
      CUtensorMap map{};
      std::uint64_t dims[] = {std::uint64_t(t.size(-1)) * 32 / bits,
                              std::uint64_t(k.problem_shape_n) * std::max(1u, k.num_experts)};
      std::uint64_t strides[] = {std::uint64_t(t.size(-1)) * 4};
      std::uint32_t box[] = {swizzle_bytes, box_n};
      std::uint32_t element_strides[] = {1, 1};
      const CUresult result = cuTensorMapEncodeTiled(&map,
          bits == 4 ? CU_TENSOR_MAP_DATA_TYPE_16U4_ALIGN16B : CU_TENSOR_MAP_DATA_TYPE_16U6_ALIGN16B, 2,
          t.data_ptr(), dims, strides, box, element_strides, CU_TENSOR_MAP_INTERLEAVE_NONE,
          swizzle(swizzle_bytes), CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
      check(result == CUDA_SUCCESS, "TMA Encode Failed for expanded low-bit weights");
      return map;
    }
    return make_tma_desc(t.view({-1, t.size(-1)}), {swizzle_bytes / 4, box_n}, swizzle_bytes, "b");
  }
  std::uint32_t pack_k = 256 / dtype_bits(k.a_dtype_id);
  if (k.use_packed_k_layout) pack_k = 64;
  t = t.view({-1, t.size(-1)});
  t = t.view({t.size(0), -1, std::int64_t(pack_k)});
  return make_tma_desc(t, {pack_k, block_n * bits / 32, block_k / pack_k}, 0, "b");
}

CUtensorMap tma_c(at::Tensor t, const KernelData& k) {
  if (!k.use_tma_c) return CUtensorMap{};
  t = t.view({-1, t.size(-1)});
  const std::uint32_t rows = k.output_tile_rows;
  if (t.size(-1) % 64 != 0) return make_tma_desc(t, {64, rows}, 128, "c");
  CUtensorMap map{};
  std::uint64_t dims[] = {64, std::uint64_t(t.size(0)), std::uint64_t(t.size(1) / 64)};
  std::uint64_t strides[] = {std::uint64_t(t.size(1) * 2), 128};
  std::uint32_t box[] = {64, rows, k.output_tile_columns / 64};
  std::uint32_t element_strides[] = {1, 1, 1};
  const CUresult result = cuTensorMapEncodeTiled(&map, tma_dtype(t.scalar_type()), 3, t.data_ptr(), dims,
      strides, box, element_strides, CU_TENSOR_MAP_INTERLEAVE_NONE, swizzle(128),
      CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  check(result == CUDA_SUCCESS, "TMA Encode Failed for C N slabs: ", int(result));
  return map;
}

CUtensorMap tma_bs(at::Tensor t, const KernelData& k) {
  if (!k.use_tma_bs) return CUtensorMap{};
  const std::uint32_t block_n = k.block_shape_n, group = k.weight_scale_group_size;
  const std::uint32_t groups = group == 0 ? 1 : HUMMING_CEIL_DIV(k.block_shape_k, group);
  t = t.view({-1, t.size(-1)});
  if (k.use_block_scaled_mma && k.is_group_weight_scale) {
    const std::uint32_t vec = 256 / dtype_bits(k.a_dtype_id) / group;
    std::uint32_t packed_n = block_n / (vec == 1 ? 2 : 1);
    std::uint32_t packed_groups = groups / (vec == 1 ? 2 : 4);
    if (k.mma_type == MmaType::UMMA) {
      packed_n = std::max(block_n, 128u);
      packed_groups = HUMMING_CEIL_DIV(groups, 4);
    }
    if (packed_n > 256) {
      check(packed_n % 256 == 0 && t.size(-1) % 256 == 0, "MXMMA BS TMA width must be divisible by 256");
      t = t.view({-1, t.size(-1) / 256, 256});
      return make_tma_desc(t, {256, packed_n / 256, packed_groups}, 0, "bs");
    }
    return make_tma_desc(t, {packed_n, packed_groups}, 0, "bs");
  }
  t = t.view({t.size(0), -1, 16});
  return make_tma_desc(t, {16, block_n / 16, groups}, 0, "bs");
}

CUtensorMap tma_bzp(const std::optional<at::Tensor>& t_, const KernelData& k) {
  if (!t_ || !k.use_tma_bzp) return CUtensorMap{};
  const std::uint32_t block_n = k.block_shape_n, group = k.weight_scale_group_size;
  const std::uint32_t groups = group == 0 ? 1 : HUMMING_CEIL_DIV(k.block_shape_k, group);
  at::Tensor t = t_->view({-1, t_->size(-1)});
  if (k.is_fp_zero_point) return make_tma_desc(t, {block_n, groups}, 0, "bzp");
  const std::uint32_t bits = dtype_bits(k.b_dtype_id) <= 4 ? 4 : 8;
  if (k.use_block_scaled_mma && dtype_bits(k.a_dtype_id) == 4 && group > 0) {
    const std::uint32_t vec = 256 / 4 / group;
    if (vec > 1) return make_tma_desc(t, {block_n * bits * vec / 32, groups / vec}, 0, "bzp");
  }
  return make_tma_desc(t, {block_n * bits / 32, groups}, 0, "bzp");
}

CUtensorMap tma_row64(const std::optional<at::Tensor>& t, bool enabled, const KernelData& k,
                      const char* name) {
  if (!t || !enabled) return CUtensorMap{};
  return make_tma_desc(t->view({-1, 64}), {64, k.block_shape_n / 64}, 0, name);
}

KernelData kernel_data(const CubinReader& reader) {
  KernelData d;
  d.smem_size = reader.u32("SMEM_SIZE");
  d.num_threads = reader.u32("NUM_THREADS");
  d.a_dtype_id = reader.u32("A_DTYPE_ID");
  d.b_dtype_id = reader.u32("B_DTYPE_ID");
  d.c_dtype_id = reader.u32("C_DTYPE_ID");
  d.bs_dtype_id = reader.u32("BS_DTYPE_ID");
  d.problem_shape_n = reader.u32("PROBLEM_SHAPE_N");
  d.problem_shape_k = reader.u32("PROBLEM_SHAPE_K");
  d.block_shape_m = reader.u32("BLOCK_SHAPE_M");
  d.block_shape_n = reader.u32("BLOCK_SHAPE_N");
  d.block_shape_k = reader.u32("BLOCK_SHAPE_K");
  d.warp_shape_n = reader.u32("WARP_SHAPE_N");
  d.pad_shape_n = reader.u32("PAD_SHAPE_N");
  d.pad_shape_k = reader.u32("PAD_SHAPE_K");
  d.num_experts = reader.u32("NUM_EXPERTS");
  d.input_scale_group_size = reader.u32("INPUT_SCALE_GROUP_SIZE");
  d.weight_scale_group_size = reader.u32("WEIGHT_SCALE_GROUP_SIZE");
  d.weight_scale_group_size_n = reader.u32("WEIGHT_SCALE_GROUP_SIZE_N");
  d.num_ctas_per_sm = reader.u32("NUM_CTAS_PER_SM");
  d.umma_cta_group_size = reader.u32("UMMA_CTA_GROUP_SIZE");
  d.output_chunk_rows = reader.u32("OUTPUT_CHUNK_ROWS");
  d.output_tile_rows = reader.u32("OUTPUT_TILE_ROWS");
  d.output_tile_columns = reader.u32("OUTPUT_TILE_COLUMNS");
  d.num_stream_k_locks_per_tile = reader.u32("NUM_STREAM_K_LOCKS_PER_TILE");
  d.multi_cast_size_a = reader.u32("MULTI_CAST_SIZE_A");
  d.multi_cast_size_b = reader.u32("MULTI_CAST_SIZE_B");
  d.gemm_type_id = reader.u32("GEMM_TYPE_ID");
  d.mma_type = static_cast<MmaType>(reader.u32("MMA_TYPE_ID"));
  d.use_stream_k = reader.flag("USE_STREAM_K");
  d.is_fp_zero_point = reader.flag("IS_FP_ZERO_POINT");
  d.is_channel_weight_scale = reader.flag("IS_CHANNEL_WEIGHT_SCALE");
  d.is_group_weight_scale = reader.flag("IS_GROUP_WEIGHT_SCALE");
  d.is_block_weight_scale = reader.flag("IS_BLOCK_WEIGHT_SCALE");
  d.is_tensor_weight_scale = reader.flag("IS_TENSOR_WEIGHT_SCALE");
  d.is_channel_weight_scale_2 = reader.flag("IS_CHANNEL_WEIGHT_SCALE_2");
  d.is_tensor_weight_scale_2 = reader.flag("IS_TENSOR_WEIGHT_SCALE_2");
  d.has_zero_point = reader.flag("HAS_ZERO_POINT");
  d.has_bias = reader.flag("HAS_BIAS");
  d.has_input_scale_2 = reader.flag("HAS_INPUT_SCALE_2");
  d.is_tensor_input_scale = reader.flag("IS_TENSOR_INPUT_SCALE");
  d.is_tensor_input_scale_2 = reader.flag("IS_TENSOR_INPUT_SCALE_2");
  d.use_m_major_input_scale = reader.flag("USE_M_MAJOR_INPUT_SCALE");
  d.use_tma_a = reader.flag("USE_TMA_A");
  d.use_tma_as = reader.flag("USE_TMA_AS");
  d.use_tma_as2 = reader.flag("USE_TMA_AS2");
  d.use_tma_b = reader.flag("USE_TMA_B");
  d.use_tma_c = reader.flag("USE_TMA_C");
  d.use_tma_bs = reader.flag("USE_TMA_BS");
  d.use_tma_bs2 = reader.flag("USE_TMA_BS2");
  d.use_tma_bzp = reader.flag("USE_TMA_BZP");
  d.use_tma_bias = reader.flag("USE_TMA_BIAS");
  d.use_pdl = reader.flag("USE_PDL");
  d.use_packed_k_layout = reader.flag("USE_PACKED_K_LAYOUT");
  d.use_umma_ss = reader.flag("USE_UMMA_SS");
  d.use_raw_weight = reader.flag("USE_RAW_WEIGHT");
  d.use_flat_weight = reader.flag("USE_FLAT_WEIGHT");
  d.use_ldmatrix_dequant = reader.flag("USE_LDMATRIX_DEQUANT");
  d.use_block_scaled_mma = reader.flag("USE_BLOCK_SCALED_MMA");
  return d;
}

class DeviceScope final {
 public:
  explicit DeviceScope(int target) {
    if (cudaGetDevice(&previous_) != cudaSuccess) fail("cudaGetDevice");
    if (previous_ != target) {
      if (cudaSetDevice(target) != cudaSuccess) fail("cudaSetDevice ", target);
      changed_ = true;
    }
  }
  ~DeviceScope() {
    if (changed_) cudaSetDevice(previous_);
  }

 private:
  int previous_ = 0;
  bool changed_ = false;
};

}  // namespace

class LoadedCubin final {
 public:
  explicit LoadedCubin(const std::string& cubin) {
    check_curesult(cuModuleLoad(&module_, cubin.c_str()), "cuModuleLoad");
  }
  ~LoadedCubin() { cuModuleUnload(module_); }
  LoadedCubin(const LoadedCubin&) = delete;
  LoadedCubin& operator=(const LoadedCubin&) = delete;
  [[nodiscard]] CUmodule get() const noexcept { return module_; }

 private:
  CUmodule module_ = nullptr;
};

namespace {

void load(int device, const std::string& cubin, const std::string& symbol,
          std::shared_ptr<const LoadedCubin>& module, CUfunction& function) {
  static SharedCubinRegistry<LoadedCubin> modules;
  module = modules.get(device, cubin, [&] { return std::make_shared<const LoadedCubin>(cubin); });
  check_curesult(cuModuleGetFunction(&function, module->get(), symbol.c_str()), "cuModuleGetFunction");
}

}  // namespace

std::vector<std::string> cubin_kernel_names(const std::string& cubin_path) {
  return CubinReader(cubin_path).kernel_names();
}

CubinMetadata read_cubin_metadata(const std::string& cubin_path) {
  const CubinReader reader(cubin_path);
  CubinMetadata result;
  for (const auto& name : reader.kernel_names())
    if (name.find("humming") != std::string::npos) result.kernel_names.push_back(name);
  check(result.kernel_names.size() == 1, cubin_path, " must hold exactly one humming kernel, has ",
        result.kernel_names.size());
  result.data = kernel_data(reader);
  return result;
}

std::size_t find_interval(const std::vector<std::int64_t>& bounds, std::int64_t shape_m) {
  check(!bounds.empty() && bounds.size() % 2 == 0, "humming interval table must hold [min, max] pairs");
  for (std::size_t i = 0; i < bounds.size(); i += 2) {
    const std::int64_t max = bounds[i + 1] > 0 ? bounds[i + 1] : (std::int64_t(1) << 30);
    if (shape_m > bounds[i] && shape_m <= max) return i / 2;
  }
  fail("shape_m ", shape_m, " is not within any range defined in configs.");
}

HummingGemm::HummingGemm(const json::Value& plan, int device) : device_(device) {
  shape_n_ = plan.at("shape_n").integer();
  shape_k_ = plan.at("shape_k").integer();
  pad_shape_n_ = plan.at("pad_shape_n").integer();
  pad_shape_k_ = plan.at("pad_shape_k").integer();
  group_size_ = plan.at("weight_scale_group_size").integer();
  weight_bits_ = plan.at("weight_bits").integer();
  activation_bits_ = plan.at("activation_bits").integer();
  layer_config_ = plan.at("layer_config").string();
  check_curesult(cuInit(0), "cuInit");
  DeviceScope scope(device_);
  if (cudaFree(nullptr) != cudaSuccess) fail("CUDA context initialization");
  int sms = 0;
  if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device_) != cudaSuccess)
    fail("cudaDeviceGetAttribute(multiprocessors)");
  device_sms_ = sms;
  for (const auto& interval : plan.at("intervals").array()) {
    Kernel kernel;
    kernel.min = interval.at("min").integer();
    kernel.max = interval.at("max").integer();
    kernel.num_sms = interval.at("num_sms").integer();
    kernel.cubin = interval.at("cubin").string();
    const CubinMetadata metadata = read_cubin_metadata(kernel.cubin);
    kernel.symbol = metadata.kernel_names.front();
    check(kernel.symbol == interval.at("symbol").string(), kernel.cubin, ": kernel ", kernel.symbol,
          " differs from the plan's ", interval.at("symbol").string());
    kernel.data = metadata.data;
    check(std::int64_t(kernel.data.problem_shape_n) == shape_n_ &&
              std::int64_t(kernel.data.problem_shape_k) == shape_k_,
          kernel.cubin, " was compiled for another shape");
    load(device_, kernel.cubin, kernel.symbol, kernel.module, kernel.function);
    check_curesult(cuFuncSetAttribute(kernel.function, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                                      int(kernel.data.smem_size)),
                   "cuFuncSetAttribute");
    bounds_.push_back(kernel.min);
    bounds_.push_back(kernel.max);
    kernels_.push_back(std::move(kernel));
  }
  check(!kernels_.empty(), "humming plan has no tuning intervals");
  if (activation_bits_ == 8) {
    for(const auto& interval:plan.at("quant_intervals").array()){
      QuantKernel k{};
      k.threads=interval.at("threads").integer();k.tokens=interval.at("tokens").integer();
      k.cols=interval.at("cols").integer();k.tile=interval.at("tile").boolean();k.separate=interval.at("separate").boolean();
      load(device_,interval.at("cubin").string(),interval.at("symbol").string(),k.module,k.fn);
      quant_bounds_.push_back(interval.at("lo").integer());
      quant_bounds_.push_back(interval.at("hi").integer());
      quant_.push_back(k);
    }
    const auto& process = plan.at("process_mxfp4");
    load(device_,process.at("cubin").string(),process.at("symbol").string(),process_module_,process_function_);
  }
  const auto& repack = plan.at("repack");
  interleave_mode_ = repack.at("interleave_mode").integer();
  load(device_, repack.at("cubin").string(), repack.at("symbol").string(), repack_module_, repack_function_);
}

HummingGemm::~HummingGemm() = default;

const HummingGemm::Kernel& HummingGemm::select(std::int64_t valid_shape_m) const {
  return kernels_.at(find_interval(bounds_, valid_shape_m));
}

const KernelData& HummingGemm::kernel_data(std::int64_t valid_shape_m) const {
  return select(valid_shape_m).data;
}

at::Tensor HummingGemm::launch(GemmOperands o) const {
  if (o.locks && o.locks->numel() == 0) o.locks.reset();
  check(o.a.defined() && o.a.is_cuda() && o.a.get_device() == device_, "a must be on the GEMM's device");
  c10::cuda::CUDAGuard guard(device_);
  // launch_kernel_impl: the interval of shape 1 fixes the GEMM type.
  const KernelData& base = select(1).data;
  const std::int64_t shape_m = o.a.size(0);
  std::int64_t valid_shape_m = o.valid_shape_m;
  if (valid_shape_m <= 0) valid_shape_m = shape_m * (base.gemm_type_id == 1 ? o.top_k : 1);
  const Kernel& kernel = select(valid_shape_m);
  const KernelData& k = kernel.data;
  at::Tensor c;
  if (o.c) {
    c = *o.c;
  } else {
    c = at::empty({shape_m * (k.gemm_type_id == 1 ? o.top_k : 1),
                   std::int64_t(k.problem_shape_n - k.pad_shape_n)},
                  o.a.options().dtype(dtype_of(k.c_dtype_id)));
  }
  const std::int64_t sms = kernel.num_sms > 0 ? kernel.num_sms : device_sms_;
  const auto num_ctas = static_cast<std::uint32_t>(k.num_ctas_per_sm * sms);
  // make_tensor_map_buffer
  std::int64_t map_words = 0;
  const std::uint32_t rows =
      k.output_chunk_rows ? std::min(k.output_chunk_rows, k.block_shape_m) : k.block_shape_m;
  if (k.use_tma_c && (k.gemm_type_id == 2 || k.gemm_type_id == 3 || k.block_shape_m % rows != 0))
    map_words = 32;
  at::Tensor map_buffer = at::empty({map_words * num_ctas}, o.a.options().dtype(at::kInt));
  at::Tensor a = o.a.contiguous();

  check_tensor_a(a, k, device_);
  check_tensor_b(o.b, k, device_);
  check_tensor_c(c, k, device_, shape_m, o.top_k);
  check_tensor_as(o.as, k, device_, shape_m);
  check_tensor_as2(o.as2, k, device_, shape_m);
  check_tensor_bs(o.bs, k, device_);
  check_tensor_bzp(o.bzp, k, device_);
  check_tensor_bias(o.bias, k, device_);
  check_tensor_bs2(o.bs2, k, device_);
  check_tensor_locks(o.locks, k, device_, num_ctas);
  check_tensor_moe(o, k, device_, shape_m);

  auto pointer = [](const std::optional<at::Tensor>& t) -> void* { return t ? t->data_ptr() : nullptr; };
  void* a_ptr = a.data_ptr();
  void* b_ptr = o.b.data_ptr();
  void* c_ptr = c.data_ptr();
  void* as_ptr = pointer(o.as);
  void* as2_ptr = pointer(o.as2);
  void* bs_ptr = o.bs.data_ptr();
  void* bzp_ptr = pointer(o.bzp);
  void* bias_ptr = pointer(o.bias);
  void* bs2_ptr = pointer(o.bs2);
  void* sorted_ids_ptr = pointer(o.sorted_ids);
  void* expert_ids_ptr = pointer(o.expert_ids);
  void* num_tokens_padded_ptr = pointer(o.num_tokens_padded);
  void* expert_layout_ptr = pointer(o.expert_layout);
  void* locks_ptr = pointer(o.locks);
  void* map_buffer_ptr = map_buffer.data_ptr();

  CUtensorMap map_a = tma_a(a, k);
  CUtensorMap map_as = tma_as(o.as, k);
  CUtensorMap map_as2 = tma_as2(o.as2, k);
  CUtensorMap map_b = tma_b(o.b, k);
  CUtensorMap map_c = tma_c(c, k);
  CUtensorMap map_bs = tma_bs(o.bs, k);
  CUtensorMap map_bzp = tma_bzp(o.bzp, k);
  CUtensorMap map_bias = tma_row64(o.bias, k.use_tma_bias, k, "bias");
  CUtensorMap map_bs2 = tma_row64(o.bs2, k.use_tma_bs2, k, "bs2");
  bool int64_layout = o.expert_layout && o.expert_layout->scalar_type() == at::kLong;
  auto shape_m_u32 = static_cast<std::uint32_t>(shape_m);
  auto top_k_u32 = static_cast<std::uint32_t>(o.top_k);
  check(std::int64_t(shape_m_u32) == shape_m, "shape_m overflows uint32_t: ", shape_m);
  check(std::int64_t(top_k_u32) == o.top_k, "top_k overflows uint32_t: ", o.top_k);

  void* args[] = {
      k.use_tma_a ? static_cast<void*>(&map_a) : static_cast<void*>(&a_ptr),
      k.use_tma_b ? static_cast<void*>(&map_b) : static_cast<void*>(&b_ptr),
      k.use_tma_c ? static_cast<void*>(&map_c) : static_cast<void*>(&c_ptr),
      k.use_tma_as ? static_cast<void*>(&map_as) : static_cast<void*>(&as_ptr),
      k.use_tma_as2 ? static_cast<void*>(&map_as2) : static_cast<void*>(&as2_ptr),
      k.use_tma_bs ? static_cast<void*>(&map_bs) : static_cast<void*>(&bs_ptr),
      k.use_tma_bzp ? static_cast<void*>(&map_bzp) : static_cast<void*>(&bzp_ptr),
      k.use_tma_bias ? static_cast<void*>(&map_bias) : static_cast<void*>(&bias_ptr),
      k.use_tma_bs2 ? static_cast<void*>(&map_bs2) : static_cast<void*>(&bs2_ptr),
      &sorted_ids_ptr,
      &expert_ids_ptr,
      &num_tokens_padded_ptr,
      &expert_layout_ptr,
      &map_buffer_ptr,
      &locks_ptr,
      &shape_m_u32,
      &top_k_u32,
      &int64_layout};

  CUlaunchConfig config{};
  const std::uint32_t cluster = k.multi_cast_size_a * k.multi_cast_size_b * k.umma_cta_group_size;
  check(cluster > 0, "invalid CTA cluster size");
  config.gridDimX = (num_ctas / cluster) * cluster;
  check(config.gridDimX > 0, "not enough SMs for the requested CTA cluster");
  config.gridDimY = config.gridDimZ = 1;
  config.blockDimX = k.num_threads;
  config.blockDimY = config.blockDimZ = 1;
  CUlaunchAttribute attrs[2];
  unsigned attributes = 0;
  if (cluster > 1) {
    attrs[attributes].id = CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION;
    attrs[attributes].value.clusterDim.x = cluster;
    attrs[attributes].value.clusterDim.y = 1;
    attrs[attributes].value.clusterDim.z = 1;
    ++attributes;
  }
  if (k.use_pdl) {
    attrs[attributes].id = CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION;
    attrs[attributes].value.programmaticStreamSerializationAllowed = 1;
    ++attributes;
  }
  if (attributes) {
    config.attrs = attrs;
    config.numAttrs = attributes;
  }
  config.sharedMemBytes = k.smem_size;
  config.hStream = c10::cuda::getCurrentCUDAStream(device_).stream();
  check_curesult(cuLaunchKernelEx(&config, kernel.function, args, nullptr), "cuLaunchKernelEx");
  return c;
}

std::pair<at::Tensor,at::Tensor> HummingGemm::quantize_input(
    const at::Tensor& input,const at::Tensor& valid,const at::Tensor& scatter, std::int64_t out_rows) const {
  check(input.is_contiguous() && input.scalar_type()==at::kBFloat16 &&
        (input.size(1)==shape_k_ || input.size(1)==2*shape_k_),"invalid Humming process input");
  check(!valid.defined() || (valid.numel()==1 && valid.scalar_type()==at::kInt),"invalid Humming valid route count");
  const auto m=input.size(0);
  const auto routes = scatter.defined() ? scatter.numel() : m;
  check(out_rows > 0 && out_rows <= routes && (scatter.defined() || out_rows == m),
        "invalid Humming packed route capacity");
  auto output=at::empty({out_rows,shape_k_},input.options().dtype(at::kFloat8_e4m3fn));
  auto scales=at::empty({out_rows,shape_k_/128},input.options().dtype(at::kFloat));
  const auto& k=quant_.at(find_interval(quant_bounds_,m));
  void *src=input.data_ptr(),*dst=output.data_ptr(),*scale=scales.data_ptr(),*none=nullptr;
  void *map=scatter.defined()?scatter.data_ptr():nullptr,*count=valid.defined()?valid.data_ptr():nullptr;
  std::uint64_t rows=m,capacity=out_rows,stride=out_rows;
  std::uint32_t max_rows=1;
  bool i64=false;
  void* args[]={&src,&dst,&none,&scale,&none,&none,&map,&count,&rows,&capacity,&max_rows,&stride,&i64,&i64,&i64};
  // Separate-output scatter visits every source route, even when only a
  // fraction of those routes has a destination on this EP rank.
  const auto tasks=k.separate?routes:m;
  auto grid=k.tile?tasks*((shape_k_+k.cols-1)/k.cols):(tasks+k.tokens-1)/k.tokens;
  check_curesult(cuLaunchKernel(k.fn,grid,1,1,k.threads,1,1,0,c10::cuda::getCurrentCUDAStream(device_).stream(),args,nullptr),"humming process_input");
  return {output,scales};
}

void HummingGemm::preprocess_weight(const at::Tensor& packed,const at::Tensor& delta) const {
  check(delta.scalar_type()==at::kByte && packed.scalar_type()==at::kInt && delta.is_contiguous() &&
        packed.is_contiguous() && packed.numel()==delta.numel()*4,"invalid Humming W4A8 groups");
  void* words=packed.data_ptr();
  void* offsets=delta.data_ptr();
  auto groups=static_cast<std::uint32_t>(delta.numel());
  void* args[]={&words,&words,&offsets,&groups};
  check_curesult(cuLaunchKernel(process_function_,(groups+127)/128,1,1,128,1,1,0,
      c10::cuda::getCurrentCUDAStream(device_).stream(),args,nullptr),"process_mxfp4_w4a8");
}

at::Tensor HummingGemm::repack_weight(const at::Tensor& packed) const {
  check(packed.dim() == 3 && packed.scalar_type() == at::kInt && packed.is_contiguous() &&
            packed.is_cuda() && packed.get_device() == device_,
        "repack_weight takes a contiguous int32 [E, N, K * bits / 32] weight on the GEMM's device");
  const std::int64_t experts = packed.size(0), shape_n = packed.size(1);
  check(packed.size(2) * 32 % weight_bits_ == 0, "packed weight K is not whole");
  const std::int64_t shape_k = packed.size(2) * 32 / weight_bits_;
  check(shape_n == shape_n_ && shape_k == shape_k_, "repack_weight input is ", shape_n, "x", shape_k,
        ", the plan's padded shape is ", shape_n_, "x", shape_k_);
  const std::int64_t pack_k = kernel_data(1).use_packed_k_layout ? 64 : 256 / activation_bits_;
  at::Tensor out = at::empty({experts, shape_k / pack_k, shape_n * pack_k * weight_bits_ / 32},
                             packed.options());
  c10::cuda::CUDAGuard guard(device_);
  void* input = packed.data_ptr();
  void* output = out.data_ptr();
  void* zero_point = nullptr;
  auto n = static_cast<std::uint32_t>(shape_n), kk = static_cast<std::uint32_t>(shape_k);
  auto padded_n = n, padded_k = kk;
  auto interleave = static_cast<std::uint32_t>(interleave_mode_);
  void* args[] = {&input, &output, &zero_point, &n, &kk, &padded_n, &padded_k, &interleave};
  CUlaunchConfig config{};
  config.gridDimX = static_cast<unsigned>(HUMMING_CEIL_DIV(shape_n, 64));
  config.gridDimY = static_cast<unsigned>(HUMMING_CEIL_DIV(shape_k, 64));
  config.gridDimZ = static_cast<unsigned>(experts);
  config.blockDimX = 32;
  config.blockDimY = config.blockDimZ = 1;
  config.hStream = c10::cuda::getCurrentCUDAStream(device_).stream();
  check_curesult(cuLaunchKernelEx(&config, repack_function_, args, nullptr), "cuLaunchKernelEx(repack)");
  return out;
}

}  // namespace qvac_grid::humming
