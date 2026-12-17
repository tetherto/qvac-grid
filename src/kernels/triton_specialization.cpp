#include "qvac_grid/kernels/triton_specialization.h"

#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <limits>
#include <set>
#include <stdexcept>
#include <system_error>

namespace qvac_grid {
namespace {

std::string single_quoted(std::string_view text) {
  return "'" + std::string(text) + "'";
}

bool fits_i32(std::int64_t value) {
  return value >= std::numeric_limits<std::int32_t>::min() &&
         value <= std::numeric_limits<std::int32_t>::max();
}

}  // namespace

at::Tensor triton_key_tensor(at::ScalarType dtype, at::IntArrayRef sizes, bool aligned) {
  alignas(64) static std::byte storage[64]{};
  const std::size_t offset = aligned ? 0 : c10::elementSize(dtype);
  if (!aligned && offset % 16 == 0)
    throw std::invalid_argument("dtype has no unaligned Triton pointer class");
  return at::from_blob(storage + offset, sizes, at::TensorOptions().dtype(dtype));
}

std::vector<std::int64_t> triton_integer_class_values(std::int64_t max_value) {
  std::vector<std::int64_t> values;
  for (const std::int64_t value : {1, 2, 16})
    if (value <= max_value) values.push_back(value);
  return values;
}

std::vector<std::int64_t> triton_count_class_values(std::int64_t max_value) {
  if (max_value < 1) return {};
  // Each power-of-two interval holds a multiple of 16 (its power, or the
  // largest one up to max_value in the last) and a count that is not.
  std::set<std::int64_t> values{1, max_value};
  for (std::int64_t power = 2; power <= max_value; power *= 2) {
    values.insert(power);
    if (power < max_value) values.insert(power + 1);
  }
  if (max_value >= 16) values.insert(max_value - max_value % 16);
  return {values.begin(), values.end()};
}

std::string python_float_repr(double value) {
  if (std::isnan(value)) return "nan";
  if (std::isinf(value)) return value > 0 ? "inf" : "-inf";
  if (value == 0.0) return std::signbit(value) ? "-0.0" : "0.0";
  // Shortest round-trip digits and decimal exponent, then CPython's
  // float_repr_style 'short' layout: fixed notation for -4 <= exp < 16,
  // otherwise d.ddde[+-]XX.
  char buffer[64];
  const auto result = std::to_chars(buffer, buffer + sizeof(buffer), value,
                                    std::chars_format::scientific);
  if (result.ec != std::errc{})
    throw std::runtime_error("float formatting failed");
  std::string text(buffer, result.ptr);
  const bool negative = text.front() == '-';
  if (negative) text.erase(0, 1);
  const auto e = text.find('e');
  std::string mantissa = text.substr(0, e);
  const int exponent = std::stoi(text.substr(e + 1));
  std::string digits;
  for (char c : mantissa)
    if (c != '.') digits.push_back(c);
  std::string out;
  if (exponent >= -4 && exponent < 16) {
    if (exponent < 0) {
      out = "0." + std::string(static_cast<std::size_t>(-exponent - 1), '0') +
            digits;
    } else {
      const std::size_t integer_digits = static_cast<std::size_t>(exponent) + 1;
      if (digits.size() <= integer_digits) {
        out = digits + std::string(integer_digits - digits.size(), '0') + ".0";
      } else {
        out = digits.substr(0, integer_digits) + "." +
              digits.substr(integer_digits);
      }
    }
  } else {
    out = digits.substr(0, 1);
    if (digits.size() > 1) out += "." + digits.substr(1);
    char exp_text[16];
    std::snprintf(exp_text, sizeof(exp_text), "e%c%02d", exponent < 0 ? '-' : '+',
                  std::abs(exponent));
    out += exp_text;
  }
  return negative ? "-" + out : out;
}

std::string triton_dtype_name(at::ScalarType type) {
  switch (type) {
    case at::kBFloat16: return "bf16";
    case at::kHalf: return "fp16";
    case at::kFloat: return "fp32";
    case at::kDouble: return "fp64";
    case at::kInt: return "i32";
    case at::kLong: return "i64";
    case at::kShort: return "i16";
    case at::kChar: return "i8";
    case at::kByte: return "u8";
    case at::kUInt32: return "u32";
    case at::kUInt64: return "u64";
    case at::kBool: return "u1";
    case at::kFloat8_e4m3fn: return "fp8e4nv";
    case at::kFloat8_e5m2: return "fp8e5";
    default:
      throw std::invalid_argument("no Triton pointer type for tensor dtype");
  }
}

void TritonLaunchArgs::add(std::string type, std::string specialization) {
  entries_.push_back({single_quoted(type), std::move(specialization)});
}

TritonLaunchArgs& TritonLaunchArgs::pointer(const at::Tensor& tensor,
                                            bool specialize, bool align) {
  const auto address = reinterpret_cast<std::uintptr_t>(tensor.data_ptr());
  std::string spec = "None";
  if (specialize) spec = align && address % 16 == 0 ? "'D'" : "''";
  add("*" + triton_dtype_name(tensor.scalar_type()), spec);
  values_.push_back({Value::Kind::Pointer, static_cast<std::uint64_t>(address)});
  return *this;
}

TritonLaunchArgs& TritonLaunchArgs::none() {
  add("constexpr", "None");
  return *this;
}

TritonLaunchArgs& TritonLaunchArgs::annotated_int(std::int32_t value) {
  add("i32", value == 1 ? "1" : value % 16 == 0 ? "'D'" : "''");
  Value stored{Value::Kind::I32, 0};
  std::memcpy(&stored.bits, &value, sizeof(value));
  values_.push_back(stored);
  return *this;
}

TritonLaunchArgs& TritonLaunchArgs::integer(std::int64_t value, bool specialize) {
  if (specialize && value == 1) {
    add("constexpr", "1");
    return *this;
  }
  const bool narrow = fits_i32(value);
  std::string spec = "None";
  if (specialize) spec = value % 16 == 0 ? "'D'" : "''";
  add(narrow ? "i32" : "i64", spec);
  Value stored{narrow ? Value::Kind::I32 : Value::Kind::I64, 0};
  if (narrow) {
    const std::int32_t narrowed = static_cast<std::int32_t>(value);
    std::memcpy(&stored.bits, &narrowed, sizeof(narrowed));
  } else {
    std::memcpy(&stored.bits, &value, sizeof(value));
  }
  values_.push_back(stored);
  return *this;
}

TritonLaunchArgs& TritonLaunchArgs::annotated_int32(std::int64_t value) {
  if (!fits_i32(value)) throw std::invalid_argument("tl.int32 argument out of range");
  const std::string spec = value == 1 ? "1" : value % 16 == 0 ? "'D'" : "''";
  add("i32", spec);
  Value stored{Value::Kind::I32, 0};
  const std::int32_t narrowed = static_cast<std::int32_t>(value);
  std::memcpy(&stored.bits, &narrowed, sizeof(narrowed));
  values_.push_back(stored);
  return *this;
}

TritonLaunchArgs& TritonLaunchArgs::constexpr_string(std::string_view value) {
  add("constexpr", "'" + std::string(value) + "'");
  return *this;
}

TritonLaunchArgs& TritonLaunchArgs::float32(float value) {
  add("fp32", "None");
  Value stored{Value::Kind::F32, 0};
  std::memcpy(&stored.bits, &value, sizeof(value));
  values_.push_back(stored);
  return *this;
}

TritonLaunchArgs& TritonLaunchArgs::boolean(bool value) {
  add("u1", "None");
  Value stored{Value::Kind::U1, 0};
  const std::uint8_t byte = value ? 1 : 0;
  std::memcpy(&stored.bits, &byte, sizeof(byte));
  values_.push_back(stored);
  return *this;
}

TritonLaunchArgs& TritonLaunchArgs::constexpr_int(std::int64_t value) {
  add("constexpr", std::to_string(value));
  return *this;
}

TritonLaunchArgs& TritonLaunchArgs::constexpr_float(double value) {
  add("constexpr", python_float_repr(value));
  return *this;
}

TritonLaunchArgs& TritonLaunchArgs::constexpr_bool(bool value) {
  add("constexpr", value ? "True" : "False");
  return *this;
}

TritonLaunchArgs& TritonLaunchArgs::constexpr_none() { return none(); }

TritonLaunchArgs& TritonLaunchArgs::constexpr_dtype(std::string_view triton_dtype) {
  add("constexpr", "triton.language." + std::string(triton_dtype));
  return *this;
}

TritonLaunchArgs& TritonLaunchArgs::tuple(const std::vector<TritonLaunchArgs>& items) {
  for (const auto& item : items)
    if (item.entries_.size() != 1)
      throw std::invalid_argument("Triton tuple items must describe exactly one argument");
  std::string types = "(", specs = "(";
  for (std::size_t i = 0; i < items.size(); ++i) {
    if (i) { types += ", "; specs += ", "; }
    types += items[i].entries_[0].type;
    specs += items[i].entries_[0].specialization;
    values_.insert(values_.end(), items[i].values_.begin(), items[i].values_.end());
  }
  if (items.size() == 1) { types += ","; specs += ","; }
  entries_.push_back({types + ")", specs + ")"});
  return *this;
}

TritonLaunchArgs& TritonLaunchArgs::constexpr_int_tuple(const std::vector<std::int64_t>& items) {
  std::string value = "(";
  for (std::size_t i = 0; i < items.size(); ++i) {
    if (i) value += ", ";
    value += std::to_string(items[i]);
  }
  if (items.size() == 1) value += ",";
  add("constexpr", value + ")");
  return *this;
}

std::string TritonLaunchArgs::signature_key() const {
  std::string key = "[";
  for (std::size_t i = 0; i < entries_.size(); ++i) {
    if (i != 0) key += ", ";
    key += "(" + entries_[i].type + ", " + entries_[i].specialization + ")";
  }
  return key + "]";
}

std::string TritonLaunchArgs::key(std::string_view options_repr) const {
  return signature_key() + std::string(options_repr);
}

std::vector<void*> TritonLaunchArgs::launch_arguments() {
  std::vector<void*> arguments;
  arguments.reserve(values_.size());
  for (Value& value : values_) arguments.push_back(&value.bits);
  return arguments;
}

}  // namespace qvac_grid
