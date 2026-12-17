#pragma once

// Argument values for the tool-call parsers that decode argument text with
// Python semantics: json.loads, json.dumps(ensure_ascii=False),
// ast.literal_eval of literal expressions, str(), int() and float() of a
// string, and ==.

#include "qvac_grid/utils/json.h"

#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace qvac_grid::detail {

// Input the decoder rejects (Python's ValueError or SyntaxError). Callers
// that fall back to another decoding catch this type only.
struct PyValueError : std::runtime_error {
  using std::runtime_error::runtime_error;
};

// A value an operation cannot handle (Python's TypeError or KeyError):
// json.dumps of a value JSON cannot represent, an unhashable dictionary key,
// the JSON type name of a tuple. It is not a decoding failure.
struct PyTypeError : std::runtime_error {
  using std::runtime_error::runtime_error;
};

struct PyValue {
  // Opaque covers literals JSON cannot represent (bytes, complex, Ellipsis).
  enum class Kind { None, Bool, Int, Float, Str, List, Tuple, Dict, Set, Opaque };
  Kind kind = Kind::None;
  bool boolean = false;
  // Int: canonical decimal digits with an optional '-'. Str: UTF-8 text.
  std::string text;
  double number = 0.0;
  // List, Tuple and Set elements.
  std::vector<PyValue> items;
  // Dict entries in insertion order; keys are unique under ==.
  std::vector<std::pair<PyValue, PyValue>> members;

  [[nodiscard]] static PyValue none() { return {}; }
  [[nodiscard]] static PyValue of_bool(bool value);
  [[nodiscard]] static PyValue of_int(std::string decimal);
  [[nodiscard]] static PyValue of_float(double value);
  [[nodiscard]] static PyValue of_str(std::string value);
  [[nodiscard]] bool is_str() const noexcept { return kind == Kind::Str; }
  // Dict lookup by a string key; nullptr when absent.
  [[nodiscard]] const PyValue *find(std::string_view key) const;
  // Dict assignment: an existing equal key keeps its position.
  void set(PyValue key, PyValue value);
};

// json.loads(text). Throws PyValueError.
[[nodiscard]] PyValue py_json_loads(std::string_view text);
// json.dumps(value, ensure_ascii=False). Throws PyTypeError.
[[nodiscard]] std::string py_json_dumps(const PyValue &value);
// ast.literal_eval(text). Throws PyValueError for anything that is not a
// literal expression (escapes \N{...} are rejected), PyTypeError for an
// unhashable dictionary key or set element.
[[nodiscard]] PyValue py_literal_eval(std::string_view text);
// str(value) of a scalar.
[[nodiscard]] std::string py_str(const PyValue &value);
// int(text) and float(text) of a string; nullopt where Python raises.
[[nodiscard]] std::optional<PyValue> py_int_of(std::string_view text);
[[nodiscard]] std::optional<PyValue> py_float_of(std::string_view text);
// value1 == value2.
[[nodiscard]] bool py_equal(const PyValue &left, const PyValue &right);
// The value json.loads gives for a parsed JSON document value.
[[nodiscard]] PyValue py_of_json(const json::Value &value);

}  // namespace qvac_grid::detail
