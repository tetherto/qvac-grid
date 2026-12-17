#include "qvac_grid/models/glm4_moe/glm4_moe_detector.h"

#include "qvac_grid/common/sha256.h"
#include "qvac_grid/entrypoints/http_json.h"
#include "qvac_grid/function_call/python_value.h"
#include "qvac_grid/utils/python_json.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <deque>
#include <functional>
#include <iterator>
#include <map>
#include <optional>
#include <set>
#include <stdexcept>

namespace qvac_grid {
namespace {

using detail::PyTypeError;
using detail::PyValue;
using detail::PyValueError;

constexpr std::string_view kToolCallOpen = "<tool_call>";
constexpr std::string_view kToolCallClose = "</tool_call>";
constexpr std::string_view kKeyOpen = "<arg_key>";
constexpr std::string_view kKeyClose = "</arg_key>";
constexpr std::string_view kValueOpen = "<arg_value>";
constexpr std::string_view kValueClose = "</arg_value>";

// An attribute lookup on a value of the wrong JSON type (for example a
// non-object "properties"). Unlike PyTypeError, the schema walks do not
// skip it.
struct SchemaShapeError : std::runtime_error {
  using std::runtime_error::runtime_error;
};

std::string stripped(std::string_view text) { return std::string(detail::python_strip(text)); }

PyValue empty_dict() {
  PyValue dict;
  dict.kind = PyValue::Kind::Dict;
  return dict;
}

// A request tool's name and its parameters schema (JSON null when absent).
struct ToolSchema {
  std::string name;
  json::Value parameters;
};

std::vector<ToolSchema> tool_schemas(const std::vector<FunctionTool> &tools) {
  std::vector<ToolSchema> result;
  for (const auto &tool : tools) {
    ToolSchema schema{tool.name, json::Value()};
    if (!tool.function_schema_json.empty()) {
      const json::Value function = json::parse(tool.function_schema_json);
      if (function.is_object())
        if (const auto found = function.object().find("parameters"); found != function.object().end())
          schema.parameters = found->second;
    }
    result.push_back(std::move(schema));
  }
  return result;
}

bool forward_unknown_tools() {
  const char *value = std::getenv("SGLANG_FORWARD_UNKNOWN_TOOLS");
  std::string flag = value ? value : "";
  std::transform(flag.begin(), flag.end(), flag.begin(),
                 [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  return flag == "true" || flag == "1";
}

bool known_tool(const std::vector<ToolSchema> &tools, const std::string &name) {
  return std::any_of(tools.begin(), tools.end(), [&](const auto &tool) { return tool.name == name; });
}

const json::Value *member(const json::Value &object, std::string_view key) {
  if (!object.is_object()) return nullptr;
  const auto found = object.object().find(key);
  return found == object.object().end() ? nullptr : &found->second;
}

std::string remove_all(std::string text, std::string_view token) {
  for (std::size_t at = text.find(token); at != std::string::npos; at = text.find(token, at))
    text.erase(at, token.size());
  return text;
}

// Whether the end of `text` could begin the tool-call opening tag.
bool potential_open(std::string_view text) {
  for (std::size_t i = 1; i <= std::min(text.size(), kToolCallOpen.size()); ++i)
    if (kToolCallOpen.starts_with(text.substr(text.size() - i))) return true;
  return false;
}

// Complete <tool_call>...</tool_call> blocks: [begin, end) offsets.
std::vector<std::pair<std::size_t, std::size_t>> tool_call_blocks(std::string_view text) {
  std::vector<std::pair<std::size_t, std::size_t>> blocks;
  std::size_t at = 0;
  while (true) {
    const std::size_t open = text.find(kToolCallOpen, at);
    if (open == std::string_view::npos) break;
    const std::size_t close = text.find(kToolCallClose, open + kToolCallOpen.size());
    if (close == std::string_view::npos) break;
    blocks.emplace_back(open, close + kToolCallClose.size());
    at = close + kToolCallClose.size();
  }
  return blocks;
}

// Separators between a key and its value: literal "\n" pairs and whitespace.
std::size_t skip_separators(std::string_view text, std::size_t at) {
  while (at < text.size()) {
    if (text.substr(at).starts_with("\\n")) {
      at += 2;
    } else if (const std::size_t length = detail::python_space_length(text, at)) {
      at += length;
    } else {
      break;
    }
  }
  return at;
}

using ArgumentPairs = std::vector<std::pair<std::string, std::string>>;

// The <arg_key>K</arg_key> <arg_value>V</arg_value> pairs of a call's
// arguments, in order. A key extends to the first closing tag that a value
// follows.
ArgumentPairs argument_pairs(std::string_view args) {
  ArgumentPairs pairs;
  std::size_t at = 0;
  while (true) {
    const std::size_t key = args.find(kKeyOpen, at);
    if (key == std::string_view::npos) break;
    bool matched = false;
    for (std::size_t key_end = args.find(kKeyClose, key + kKeyOpen.size());
         key_end != std::string_view::npos; key_end = args.find(kKeyClose, key_end + 1)) {
      const std::size_t value = skip_separators(args, key_end + kKeyClose.size());
      if (!args.substr(value).starts_with(kValueOpen)) continue;
      const std::size_t value_end = args.find(kValueClose, value + kValueOpen.size());
      if (value_end == std::string_view::npos) break;
      pairs.emplace_back(
          std::string(args.substr(key + kKeyOpen.size(), key_end - key - kKeyOpen.size())),
          std::string(args.substr(value + kValueOpen.size(),
                                  value_end - value - kValueOpen.size())));
      at = value_end + kValueClose.size();
      matched = true;
      break;
    }
    if (!matched) at = key + 1;
  }
  return pairs;
}

// The first closing tag at or after `at`, else the end of the text (before a
// final newline): its offset and whether the tag was found.
std::pair<std::size_t, bool> call_end(std::string_view text, std::size_t at) {
  const std::size_t close = text.find(kToolCallClose, at);
  if (close != std::string_view::npos) return {close, true};
  if (!text.empty() && text.back() == '\n' && text.size() - 1 >= at) return {text.size() - 1, false};
  return {text.size(), false};
}

// float() for text with '.' or 'e', else int(); the text itself when
// neither applies.
PyValue convert_to_number(const std::string &value) {
  const bool fractional = value.find('.') != std::string::npos ||
                          value.find_first_of("eE") != std::string::npos;
  if (fractional) {
    if (auto number = detail::py_float_of(value)) return *number;
  } else if (auto number = detail::py_int_of(value)) {
    return *number;
  }
  return PyValue::of_str(value);
}

std::optional<PyValue> try_json(std::string_view text) {
  try {
    return detail::py_json_loads(text);
  } catch (const PyValueError &) {
    return std::nullopt;
  }
}

// The value decoded as the body of a JSON string, then as JSON.
std::optional<PyValue> try_unescaped_json(const std::string &raw) {
  PyValue wrapped;
  try {
    wrapped = detail::py_json_loads("{\"tmp\": \"" + raw + "\"}");
  } catch (const PyValueError &) {
    return std::nullopt;
  }
  const PyValue *inner = wrapped.find("tmp");
  if (inner == nullptr) return std::nullopt;
  if (!inner->is_str()) throw PyTypeError("the JSON object must be str");
  return try_json(inner->text);
}

std::optional<PyValue> quoted_string(const std::string &raw, std::string_view type) {
  if (type != "string") return std::nullopt;
  if (raw.size() >= 2 && raw.front() == raw.back() && (raw.front() == '"' || raw.front() == '\''))
    return PyValue::of_str(raw.substr(1, raw.size() - 2));
  return PyValue::of_str(raw);
}

std::optional<PyValue> try_literal(const std::string &raw) {
  try {
    return detail::py_literal_eval(raw);
  } catch (const PyValueError &) {
    return std::nullopt;
  }
}

// ---- glm45 argument typing --------------------------------------------------

// A type name from a schema "type" value; other JSON values get a name no
// JSON type has.
std::string type_entry(const json::Value &value) {
  if (value.is_string()) return value.string();
  if (value.is_array() || value.is_object()) throw PyTypeError("unhashable type");
  if (value.is_null()) return "\x01None";
  return "\x01" + http_json::serialize_json(value);
}

// The top-level properties of a parameters schema, descending into
// anyOf/oneOf/allOf branches when it declares none; the first branch that
// declares a name wins.
void schema_properties(const json::Value &schema, std::map<std::string, const json::Value *> &out) {
  if (!schema.is_object()) return;
  if (const auto *properties = member(schema, "properties"); properties && properties->is_object()) {
    for (const auto &[key, value] : properties->object()) out.emplace(key, &value);
    return;
  }
  for (const char *keyword : {"anyOf", "oneOf", "allOf"}) {
    const auto *branches = member(schema, keyword);
    if (branches == nullptr || !branches->is_array()) continue;
    for (const auto &branch : branches->array()) {
      std::map<std::string, const json::Value *> merged;
      schema_properties(branch, merged);
      for (const auto &[key, value] : merged) out.emplace(key, value);
    }
  }
}

bool truthy(const json::Value &value) {
  if (value.is_null()) return false;
  if (value.is_boolean()) return value.boolean();
  if (value.is_string()) return !value.string().empty();
  if (value.is_array()) return !value.array().empty();
  if (value.is_object()) return !value.object().empty();
  return value.number() != 0.0;
}

// The primary type of a property schema: type, then anyOf/oneOf, enum,
// allOf, properties, items.
std::optional<std::string> infer_type(const json::Value &schema) {
  if (!schema.is_object()) return std::nullopt;
  if (const auto *type = member(schema, "type")) {
    if (type->is_string()) return type->string();
    if (type->is_array() && !type->array().empty()) {
      for (const auto &entry : type->array())
        if (!(entry.is_string() && entry.string() == "null")) return type_entry(entry);
      return "string";
    }
  }
  if (member(schema, "anyOf") || member(schema, "oneOf")) {
    const json::Value *alternatives = member(schema, "anyOf");
    if (alternatives == nullptr || !truthy(*alternatives)) alternatives = member(schema, "oneOf");
    if (alternatives != nullptr && alternatives->is_array()) {
      std::vector<std::string> types;
      for (const auto &alternative : alternatives->array())
        if (auto type = infer_type(alternative); type && !type->empty()) types.push_back(*type);
      if (!types.empty()) {
        const std::set<std::string> distinct(types.begin(), types.end());
        if (distinct.size() == 1) return types.front();
        if (distinct.size() == 2 && distinct.count("null"))
          for (const auto &type : types)
            if (type != "null") return type;
        if (distinct.count("string")) return "string";
        return types.front();
      }
    }
  }
  if (const auto *values = member(schema, "enum"); values && values->is_array()) {
    if (values->array().empty()) return "string";
    std::set<std::string> types;
    for (const auto &value : values->array()) {
      if (value.is_null()) types.insert("null");
      else if (value.is_boolean()) types.insert("boolean");
      else if (value.is_integer_literal()) types.insert("integer");
      else if (value.is_number()) types.insert("number");
      else if (value.is_string()) types.insert("string");
      else if (value.is_array()) types.insert("array");
      else types.insert("object");
    }
    return types.size() == 1 ? *types.begin() : std::string("string");
  }
  if (const auto *branches = member(schema, "allOf"); branches && branches->is_array()) {
    for (const auto &branch : branches->array())
      if (auto type = infer_type(branch); type && !type->empty() && *type != "string") return type;
    return "string";
  }
  if (member(schema, "properties")) return "object";
  if (member(schema, "items")) return "array";
  return std::nullopt;
}

// The argument's type from the last tool with this name.
std::optional<std::string> glm45_argument_type(const std::string &function, const std::string &key,
                                               const std::vector<ToolSchema> &tools) {
  const ToolSchema *tool = nullptr;
  for (const auto &candidate : tools)
    if (candidate.name == function) tool = &candidate;
  if (tool == nullptr) return std::nullopt;
  std::map<std::string, const json::Value *> properties;
  schema_properties(tool->parameters, properties);
  const auto found = properties.find(key);
  if (found == properties.end()) return std::nullopt;
  return infer_type(*found->second);
}

// JSON, then the JSON of an escaped string, then the quoted text of a
// string-typed value, then a Python literal, then the text itself.
PyValue glm45_parse_value(const std::string &raw, const std::optional<std::string> &type) {
  const auto coerce = [&](PyValue value) {
    if (type == "number" && value.is_str()) return convert_to_number(value.text);
    return value;
  };
  if (auto value = try_json(raw)) return coerce(std::move(*value));
  if (auto value = try_unescaped_json(raw)) return coerce(std::move(*value));
  if (auto value = quoted_string(raw, type.value_or(""))) return *value;
  if (auto value = try_literal(raw)) return *value;
  return PyValue::of_str(raw);
}

PyValue glm45_arguments(const ArgumentPairs &pairs, const std::string &function,
                        const std::vector<ToolSchema> &tools) {
  PyValue arguments = empty_dict();
  for (const auto &[raw_key, raw_value] : pairs) {
    const std::string key = stripped(raw_key);
    const auto type = glm45_argument_type(function, key, tools);
    PyValue parsed = glm45_parse_value(raw_value, type);
    if (type == "string" && !parsed.is_str())
      parsed = PyValue::of_str(parsed.kind == PyValue::Kind::List || parsed.kind == PyValue::Kind::Dict
                                   ? detail::py_json_dumps(parsed)
                                   : detail::py_str(parsed));
    arguments.set(PyValue::of_str(key), std::move(parsed));
  }
  return arguments;
}

// ---- glm47 argument typing --------------------------------------------------

using TypeSet = std::set<std::string>;
using Seen = std::vector<const json::Value *>;

// The JSON type name of a decoded value; an integral float is "integer".
std::string json_type(const PyValue &value) {
  switch (value.kind) {
    case PyValue::Kind::None: return "null";
    case PyValue::Kind::Bool: return "boolean";
    case PyValue::Kind::Int: return "integer";
    case PyValue::Kind::Float:
      return std::isfinite(value.number) && std::floor(value.number) == value.number ? "integer" : "number";
    case PyValue::Kind::Str: return "string";
    case PyValue::Kind::List: return "array";
    case PyValue::Kind::Dict: return "object";
    default: throw PyTypeError("no JSON type");
  }
}

bool json_equal(const PyValue &left, const PyValue &right) {
  if (json_type(left) != json_type(right)) return false;
  if (left.kind == PyValue::Kind::Dict) {
    if (left.members.size() != right.members.size()) return false;
    for (const auto &[key, value] : left.members) {
      const PyValue *other = nullptr;
      for (const auto &[k, v] : right.members)
        if (detail::py_equal(k, key)) other = &v;
      if (other == nullptr) return false;
    }
    for (const auto &[key, value] : left.members)
      for (const auto &[k, v] : right.members)
        if (detail::py_equal(k, key) && !json_equal(value, v)) return false;
    return true;
  }
  if (left.kind == PyValue::Kind::List) {
    if (left.items.size() != right.items.size()) return false;
    for (std::size_t i = 0; i < left.items.size(); ++i)
      if (!json_equal(left.items[i], right.items[i])) return false;
    return true;
  }
  return detail::py_equal(left, right);
}

// A local JSON pointer ("#" or "#/..."); nullptr when it does not resolve.
const json::Value *resolve_ref(const json::Value &root, const std::string &ref) {
  const json::Value *target = &root;
  if (ref == "#") return target;
  std::string_view rest = std::string_view(ref).substr(2);
  while (true) {
    const std::size_t slash = rest.find('/');
    std::string part(rest.substr(0, slash));
    for (std::size_t at = part.find("~1"); at != std::string::npos; at = part.find("~1", at + 1))
      part.replace(at, 2, "/");
    for (std::size_t at = part.find("~0"); at != std::string::npos; at = part.find("~0", at + 1))
      part.replace(at, 2, "~");
    if (target->is_array()) {
      const auto index = detail::py_int_of(part);
      if (!index || index->text.size() > 18) return nullptr;
      long long i = std::stoll(index->text);
      const auto size = static_cast<long long>(target->array().size());
      if (i < 0) i += size;
      if (i < 0 || i >= size) return nullptr;
      target = &target->array()[static_cast<std::size_t>(i)];
    } else if (target->is_object()) {
      target = member(*target, part);
      if (target == nullptr) return nullptr;
    } else {
      return nullptr;
    }
    if (slash == std::string_view::npos) return target;
    rest.remove_prefix(slash + 1);
  }
}

std::optional<TypeSet> argument_types(const json::Value *schema, const json::Value &root,
                                      const std::string *key, Seen seen, const PyValue *arguments,
                                      const PyValue *value);

// Whether the decoded sibling arguments fit this union branch's types.
bool matches_discriminators(const json::Value &branch, const json::Value &root, const PyValue &arguments) {
  for (const auto &[name, value] : arguments.members) {
    const auto types = argument_types(&branch, root, &name.text, {}, nullptr, &value);
    if (types && !types->count(json_type(value))) return false;
  }
  return true;
}

// Every type the argument `key` (or, without a key, the schema itself) may
// have, narrowed by enum/const values equal to `value` and by union branches
// whose discriminators fit `arguments`; nullopt when the schema says nothing.
std::optional<TypeSet> argument_types(const json::Value *schema, const json::Value &root,
                                      const std::string *key, Seen seen, const PyValue *arguments,
                                      const PyValue *value) {
  if (schema == nullptr || !schema->is_object()) return std::nullopt;
  if (std::find(seen.begin(), seen.end(), schema) != seen.end()) return std::nullopt;
  seen.push_back(schema);
  std::vector<TypeSet> constraints;
  if (const auto *ref = member(*schema, "$ref");
      ref && ref->is_string() && (ref->string() == "#" || ref->string().starts_with("#/"))) {
    if (const json::Value *target = resolve_ref(root, ref->string())) {
      try {
        if (auto types = argument_types(target, root, key, seen, arguments, value))
          constraints.push_back(std::move(*types));
      } catch (const PyTypeError &) {
      } catch (const PyValueError &) {
      }
    }
  }
  if (key != nullptr) {
    const json::Value *field = nullptr;
    if (const auto *properties = member(*schema, "properties")) {
      if (!properties->is_object()) throw SchemaShapeError("properties is not an object");
      field = member(*properties, *key);
    }
    if (auto types = argument_types(field, root, nullptr, seen, nullptr, value))
      constraints.push_back(std::move(*types));
  } else {
    if (const auto *type = member(*schema, "type")) {
      if (type->is_string()) {
        constraints.push_back(type->string() == "number" ? TypeSet{"number", "integer"}
                                                         : TypeSet{type->string()});
      } else if (type->is_array()) {
        TypeSet types;
        for (const auto &entry : type->array()) types.insert(type_entry(entry));
        if (types.count("number")) types.insert("integer");
        constraints.push_back(std::move(types));
      }
    }
    json::Value::Array constant;
    const json::Value::Array *values = nullptr;
    if (const auto *constant_value = member(*schema, "const")) {
      constant.push_back(*constant_value);
      values = &constant;
    } else if (const auto *listed = member(*schema, "enum"); listed && listed->is_array()) {
      values = &listed->array();
    }
    if (values != nullptr) {
      TypeSet types;
      for (const auto &allowed : *values) {
        const PyValue candidate = detail::py_of_json(allowed);
        if (value == nullptr || json_equal(*value, candidate)) types.insert(json_type(candidate));
      }
      constraints.push_back(std::move(types));
    }
  }
  for (const char *keyword : {"anyOf", "oneOf"}) {
    const auto *branches = member(*schema, keyword);
    if (branches == nullptr || !branches->is_array()) continue;
    const PyValue no_arguments = empty_dict();
    std::vector<std::optional<TypeSet>> alternatives;
    for (const auto &branch : branches->array())
      if (key == nullptr || matches_discriminators(branch, root, arguments ? *arguments : no_arguments))
        alternatives.push_back(argument_types(&branch, root, key, seen, arguments, value));
    if (!alternatives.empty() &&
        std::all_of(alternatives.begin(), alternatives.end(), [](const auto &t) { return t.has_value(); })) {
      TypeSet merged;
      for (const auto &types : alternatives) merged.insert(types->begin(), types->end());
      constraints.push_back(std::move(merged));
    }
  }
  if (const auto *branches = member(*schema, "allOf"); branches && branches->is_array())
    for (const auto &branch : branches->array())
      if (auto types = argument_types(&branch, root, key, seen, arguments, value))
        constraints.push_back(std::move(*types));
  if (constraints.empty()) return std::nullopt;
  TypeSet result = constraints.front();
  for (std::size_t i = 1; i < constraints.size(); ++i) {
    TypeSet next;
    std::set_intersection(result.begin(), result.end(), constraints[i].begin(), constraints[i].end(),
                          std::inserter(next, next.begin()));
    result = std::move(next);
  }
  return result;
}

// The types from the first tool with this name.
std::optional<TypeSet> tool_argument_types(const std::string &function, const std::string &key,
                                           const std::vector<ToolSchema> &tools,
                                           const PyValue *arguments, const PyValue *value) {
  for (const auto &tool : tools)
    if (tool.name == function)
      return argument_types(&tool.parameters, tool.parameters, &key, {}, arguments, value);
  return std::nullopt;
}

// The argument's single type ("number" also covers integers), or nullopt.
std::optional<std::string> glm47_argument_type(const std::string &function, const std::string &key,
                                               const std::vector<ToolSchema> &tools,
                                               const PyValue *arguments) {
  const auto types = tool_argument_types(function, key, tools, arguments, nullptr);
  if (!types) return std::nullopt;
  if (*types == TypeSet{"integer", "number"}) return "number";
  if (types->size() == 1 && *types->begin() != "\x01None") return *types->begin();
  return std::nullopt;
}

// Whether a property's type depends on its sibling arguments: a union
// leaves some property with several possible types.
bool needs_argument_context(const json::Value &schema) {
  std::set<std::string> keys;
  Seen seen;
  bool has_union = false;
  std::function<void(const json::Value &)> visit = [&](const json::Value &node) {
    if (!node.is_object() || std::find(seen.begin(), seen.end(), &node) != seen.end()) return;
    seen.push_back(&node);
    if (const auto *properties = member(node, "properties")) {
      if (properties->is_object()) {
        for (const auto &[key, value] : properties->object()) keys.insert(key);
      } else if (properties->is_array()) {
        for (const auto &entry : properties->array()) keys.insert(type_entry(entry));
      } else if (properties->is_string()) {
        const std::string &text = properties->string();
        for (std::size_t at = 0; at < text.size();) {
          std::size_t length = 1;
          const auto lead = static_cast<unsigned char>(text[at]);
          if (lead >= 0xf0) length = 4;
          else if (lead >= 0xe0) length = 3;
          else if (lead >= 0xc0) length = 2;
          keys.insert(text.substr(at, length));
          at += length;
        }
      } else {
        throw PyTypeError("properties is not iterable");
      }
    }
    if (const auto *ref = member(node, "$ref");
        ref && ref->is_string() && (ref->string() == "#" || ref->string().starts_with("#/"))) {
      if (const json::Value *target = resolve_ref(schema, ref->string())) {
        try {
          visit(*target);
        } catch (const PyTypeError &) {
        } catch (const PyValueError &) {
        }
      }
    }
    for (const char *keyword : {"anyOf", "oneOf", "allOf"}) {
      const auto *branches = member(node, keyword);
      if (branches == nullptr || !branches->is_array()) continue;
      has_union |= std::string_view(keyword) != "allOf";
      for (const auto &branch : branches->array()) visit(branch);
    }
  };
  visit(schema);
  if (!has_union) return false;
  for (const auto &key : keys) {
    const auto types = argument_types(&schema, schema, &key, {}, nullptr, nullptr);
    if (!types || (types->size() > 1 && *types != TypeSet{"integer", "number"})) return true;
  }
  return false;
}

bool needs_argument_context(const std::string &function, const std::vector<ToolSchema> &tools) {
  return std::any_of(tools.begin(), tools.end(), [&](const auto &tool) {
    return tool.name == function && needs_argument_context(tool.parameters);
  });
}

// As glm45_parse_value, but a quoted number never becomes a type its schema
// forbids, and an untyped value is decoded as a string.
PyValue glm47_parse_value(const std::string &raw, const std::string &type) {
  const auto coerce = [&](PyValue value) {
    if (value.is_str()) {
      if (type == "integer") {
        if (auto integer = detail::py_int_of(value.text)) return *integer;
      } else if (type == "number") {
        return convert_to_number(value.text);
      }
    }
    return value;
  };
  if (auto value = try_json(raw)) return coerce(std::move(*value));
  if (auto value = try_unescaped_json(raw)) return coerce(std::move(*value));
  if (auto value = quoted_string(raw, type)) return *value;
  if (auto value = try_literal(raw)) return *value;
  return PyValue::of_str(raw);
}

PyValue glm47_arguments(const ArgumentPairs &pairs, const std::string &function,
                        const std::vector<ToolSchema> &tools) {
  PyValue arguments = empty_dict();
  PyValue known = empty_dict();
  // Values with a certain type are decoded first, so that sibling
  // discriminators can select a union branch.
  if (pairs.size() > 1 && needs_argument_context(function, tools)) {
    for (const auto &[raw_key, raw_value] : pairs) {
      const std::string key = stripped(raw_key);
      const PyValue parsed = *glm47_arguments({{key, raw_value}}, function, tools).find(key);
      const PyValue raw = PyValue::of_str(raw_value);
      const auto native = tool_argument_types(function, key, tools, nullptr, &raw);
      if (parsed.is_str() || !native || !native->count("string")) known.set(PyValue::of_str(key), parsed);
    }
  }
  for (const auto &[raw_key, raw_value] : pairs) {
    const std::string key = stripped(raw_key);
    const auto type = glm47_argument_type(function, key, tools, &known);
    PyValue parsed = glm47_parse_value(raw_value, type && !type->empty() ? *type : "string");
    const PyValue raw = PyValue::of_str(raw_value);
    if (type == "string") {
      if (!parsed.is_str()) parsed = raw;
    } else if (!type) {
      // A decoded value whose type the schema rules out stays the raw
      // string when the schema allows a string.
      const auto allowed = tool_argument_types(function, key, tools, &known, &parsed);
      const auto native = tool_argument_types(function, key, tools, &known, &raw);
      if (allowed && !allowed->count(json_type(parsed)) && native && native->count("string"))
        parsed = raw;
    }
    arguments.set(PyValue::of_str(key), parsed);
    known.set(PyValue::of_str(key), std::move(parsed));
  }
  return arguments;
}

// ---- one-shot parsing -------------------------------------------------------

void append_call(ParsedAssistantOutput &output, const std::string &name, const PyValue &arguments,
                 const std::vector<ToolSchema> &tools) {
  if ((name.empty() || !known_tool(tools, name)) && !forward_unknown_tools()) return;
  output.tool_calls.push_back({name, detail::py_json_dumps(arguments)});
}

// ---- streaming --------------------------------------------------------------

enum class StreamState { Init, Between, InKey, WaitingValue, InValue };

// A finished or open call's name and decoded arguments.
struct CallRecord {
  std::string name;
  PyValue arguments = empty_dict();
};

class GlmStreamParserBase : public ToolCallStreamParser {
 public:
  explicit GlmStreamParserBase(std::vector<FunctionTool> tools) : tools_(tool_schemas(tools)) {}

  // Arguments a finished stream still owes the last call: the rest of its
  // decoded arguments' JSON when the streamed text is a prefix of it.
  [[nodiscard]] ParsedToolStreamDelta finish() override {
    ParsedToolStreamDelta result;
    if (calls_.empty() || streamed_.empty()) return result;
    const std::size_t index = calls_.size() - 1;
    if (index >= streamed_.size()) return result;
    std::string expected;
    try {
      expected = detail::py_json_dumps(calls_[index].arguments);
    } catch (const std::exception &) {
      return result;
    }
    const std::string &actual = streamed_[index];
    if (expected.size() > actual.size() && expected.starts_with(actual))
      result.tool_calls.push_back({index, std::nullopt, expected.substr(actual.size())});
    return result;
  }

  [[nodiscard]] bool has_tool_calls() const noexcept override { return has_tool_calls_; }

 protected:
  struct CallMatch {
    std::string name;
    std::string args;
    bool closed = false;
    std::size_t end = 0;
  };

  // Text without the opening tag: released whole unless its end could still
  // begin one; closing tags are dropped from it.
  bool release_plain_text(const std::string &current, ParsedToolStreamDelta &result) {
    if (current.find(kToolCallOpen) != std::string::npos) return false;
    if (!potential_open(current)) {
      buffer_.clear();
      result.content = remove_all(current, kToolCallClose);
    }
    return true;
  }

  void start_calls() {
    if (current_tool_id_ == -1) {
      current_tool_id_ = 0;
      calls_.clear();
      streamed_ = {""};
      streamed_raw_length_ = 0;
      name_sent_ = false;
      reset_state();
    }
    const auto id = static_cast<std::size_t>(current_tool_id_);
    while (calls_.size() <= id) calls_.emplace_back();
    while (streamed_.size() <= id) streamed_.emplace_back();
  }

  ParsedToolCallDelta name_delta(const std::string &name) {
    name_sent_ = true;
    streamed_raw_length_ = 0;
    reset_state();
    calls_[id()] = CallRecord{name, empty_dict()};
    return {id(), name, ""};
  }

  void record_arguments(std::string text) { streamed_[id()] += text; }

  void end_call(const std::string &current, std::size_t match_end) {
    buffer_ = current.substr(match_end);
    ++current_tool_id_;
    name_sent_ = false;
    streamed_raw_length_ = 0;
    reset_state();
  }

  virtual void reset_state() {
    state_ = StreamState::Init;
    key_.clear();
    value_.clear();
    tag_.clear();
    first_param_ = true;
    value_started_ = false;
    value_type_.reset();
  }

  // The key/value tags of one increment as JSON text. `value_type` gives a
  // value's type when its opening tag completes; `close_value` formats a
  // value at its closing tag; `buffered` types are held back until then.
  template <class TypeOf, class CloseValue, class Buffered>
  std::string arguments_json(std::string_view increment, TypeOf value_type, CloseValue close_value,
                             Buffered buffered) {
    std::string out;
    for (const char c : increment) {
      tag_.push_back(c);
      switch (state_) {
        case StreamState::Init:
        case StreamState::Between:
          if (std::string_view(tag_).ends_with(kKeyOpen)) {
            state_ = StreamState::InKey;
            key_.clear();
            tag_.clear();
            out += first_param_ ? "{" : ", ";
            first_param_ = false;
          }
          break;
        case StreamState::InKey:
          if (std::string_view(tag_).ends_with(kKeyClose)) {
            key_ = stripped(std::string_view(tag_).substr(0, tag_.size() - kKeyClose.size()));
            tag_.clear();
            state_ = StreamState::WaitingValue;
            out += json::quote_string(key_) + ": ";
          }
          break;
        case StreamState::WaitingValue:
          if (std::string_view(tag_).ends_with(kValueOpen)) {
            state_ = StreamState::InValue;
            value_.clear();
            tag_.clear();
            value_started_ = false;
            value_type_ = value_type(key_);
          }
          break;
        case StreamState::InValue: {
          const std::string type = value_type_ && !value_type_->empty() ? *value_type_ : "string";
          if (std::string_view(tag_).ends_with(kValueClose)) {
            const std::string final_part = tag_.substr(0, tag_.size() - kValueClose.size());
            value_ += final_part;
            out += close_value(type, final_part);
            tag_.clear();
            state_ = StreamState::Between;
            value_.clear();
            value_started_ = false;
            value_type_.reset();
          } else if (!(tag_.size() <= kValueClose.size() && kValueClose.starts_with(tag_))) {
            const std::string content = tag_;
            if (buffered(type)) {
              value_ += content;
              tag_.clear();
            } else if (type == "string") {
              if (!value_started_) {
                out += '"';
                value_started_ = true;
              }
              if (!content.empty()) {
                const std::string quoted = json::quote_string(content);
                out += quoted.substr(1, quoted.size() - 2);
                value_ += content;
                tag_.clear();
              }
            } else if (!content.empty()) {
              value_started_ = true;
              out += content;
              value_ += content;
              tag_.clear();
            }
          }
          break;
        }
      }
    }
    return out;
  }

  // The streamed tail of a value: escaped for strings, which then close.
  std::string close_started_value(const std::string &type, const std::string &final_part) const {
    std::string out;
    if (!final_part.empty()) {
      if (type == "string") {
        const std::string quoted = json::quote_string(final_part);
        out += quoted.substr(1, quoted.size() - 2);
      } else {
        out += final_part;
      }
    }
    if (type == "string") out += '"';
    return out;
  }

  [[nodiscard]] std::size_t id() const { return static_cast<std::size_t>(current_tool_id_); }

  std::vector<ToolSchema> tools_;
  std::string buffer_;
  std::vector<CallRecord> calls_;
  std::vector<std::string> streamed_;
  std::int64_t current_tool_id_ = -1;
  bool name_sent_ = false;
  std::size_t streamed_raw_length_ = 0;
  bool has_tool_calls_ = false;
  // An open call's stripped name and argument offset, kept while its text
  // only grows at the end.
  std::optional<std::pair<std::string, std::size_t>> open_call_;
  std::size_t end_scan_ = 0;

  StreamState state_ = StreamState::Init;
  std::string key_, value_, tag_;
  bool first_param_ = true;
  bool value_started_ = false;
  std::optional<std::string> value_type_;
};

// Where to rescan for the closing tag next time: just before the current end.
std::size_t next_end_scan(std::size_t args_start, std::size_t text_size) {
  const auto tail = static_cast<long long>(text_size) - static_cast<long long>(kToolCallClose.size()) + 1;
  return std::max<long long>(static_cast<long long>(args_start), tail);
}

class Glm45StreamParser final : public GlmStreamParserBase {
 public:
  using GlmStreamParserBase::GlmStreamParserBase;

  [[nodiscard]] ParsedToolStreamDelta parse_streaming_increment(std::string_view new_text) override {
    buffer_ += new_text;
    const std::string current = buffer_;
    ParsedToolStreamDelta result;
    if (release_plain_text(current, result)) return result;
    std::vector<ParsedToolCallDelta> calls;
    try {
      if (const auto match = match_call(current)) {
        const std::string name = stripped(match->name);
        if (name.empty()) return result;
        const std::string args = stripped(match->args);
        start_calls();
        if (!name_sent_) calls.push_back(name_delta(name));
        if (args.size() > streamed_raw_length_) {
          std::string json = arguments_json(
              std::string_view(args).substr(streamed_raw_length_),
              [&](const std::string &key) {
                const auto type = glm45_argument_type(name, key, tools_);
                return type && !type->empty() ? *type : std::string("string");
              },
              [&](const std::string &type, const std::string &final_part) {
                if (value_started_) return close_started_value(type, final_part);
                if (type == "string") return json::quote_string(value_);
                if (type == "number") return detail::py_str(convert_to_number(stripped(value_)));
                return value_;
              },
              [](const std::string &) { return false; });
          streamed_raw_length_ = args.size();
          if (!json.empty()) {
            record_arguments(json);
            calls.push_back({id(), std::nullopt, std::move(json)});
          }
        }
        if (match->closed) {
          std::string closing = first_param_ ? "{}" : "}";
          record_arguments(closing);
          calls.push_back({id(), std::nullopt, std::move(closing)});
          try {
            const auto pairs = argument_pairs(args);
            if (!pairs.empty()) calls_[id()].arguments = glm45_arguments(pairs, name, tools_);
          } catch (const std::exception &) {
          }
          end_call(current, match->end);
        }
      }
    } catch (const std::exception &) {
      ParsedToolStreamDelta failed;
      failed.content = current;
      return failed;
    }
    has_tool_calls_ |= !calls.empty();
    result.tool_calls = std::move(calls);
    return result;
  }

 private:
  // The first opening tag followed somewhere by a newline (or a literal
  // "\n"): the name before it, the arguments after it up to the closing tag
  // or the end of the text.
  std::optional<CallMatch> match_call(const std::string &text) {
    if (!open_call_) {
      const std::size_t open = text.find(kToolCallOpen);
      if (open == std::string::npos) return std::nullopt;
      const std::size_t name_begin = open + kToolCallOpen.size();
      std::size_t separator = std::string::npos, separator_length = 0;
      for (std::size_t at = name_begin; at < text.size(); ++at) {
        if (std::string_view(text).substr(at).starts_with("\\n")) {
          separator = at;
          separator_length = 2;
          break;
        }
        if (text[at] == '\n') {
          separator = at;
          separator_length = 1;
          break;
        }
      }
      if (separator == std::string::npos) return std::nullopt;
      open_call_ = {text.substr(name_begin, separator - name_begin), separator + separator_length};
      end_scan_ = separator + separator_length;
    }
    const auto [name, args_start] = *open_call_;
    const auto [end, closed] = call_end(text, end_scan_);
    if (closed) open_call_.reset();
    else end_scan_ = next_end_scan(args_start, text.size());
    return CallMatch{name, text.substr(args_start, end - args_start), closed,
                     closed ? end + kToolCallClose.size() : end};
  }
};

class Glm47StreamParser final : public GlmStreamParserBase {
 public:
  using GlmStreamParserBase::GlmStreamParserBase;

  [[nodiscard]] ParsedToolStreamDelta parse_streaming_increment(std::string_view new_text) override {
    buffer_ += new_text;
    std::string current = buffer_;
    ParsedToolStreamDelta result;
    if (release_plain_text(current, result)) return result;
    std::string normal;
    if (const std::size_t first = current.find(kToolCallOpen); first > 0) {
      normal = current.substr(0, first);
      current = current.substr(first);
      buffer_ = current;
    }
    std::vector<ParsedToolCallDelta> calls;
    try {
      const auto match = match_call(current);
      start_calls();
      const bool has_arg_key = current.find("<arg_key") != std::string::npos;
      if (!name_sent_ && (has_arg_key || match.closed) && !match.name.empty())
        calls.push_back(name_delta(match.name));
      if (name_sent_) {
        if (auto delta = stream_arguments(match.name, match.args)) calls.push_back(std::move(*delta));
        if (match.closed && !completed_) finalize(match, current, calls);
      }
    } catch (const std::exception &) {
      ParsedToolStreamDelta failed;
      failed.content = current;
      return failed;
    }
    has_tool_calls_ |= !calls.empty();
    result.content = std::move(normal);
    result.tool_calls = std::move(calls);
    return result;
  }

 private:
  void reset_state() override {
    GlmStreamParserBase::reset_state();
    completed_ = false;
    sent_arguments_ = false;
    buffer_arguments_.reset();
  }

  // The first opening tag: the name up to the first <arg_key, closing tag or
  // end of text; the arguments from <arg_key up to the closing tag or end.
  CallMatch match_call(const std::string &text) {
    if (!open_call_) {
      const std::size_t open = text.find(kToolCallOpen);
      const std::size_t name_begin = open + kToolCallOpen.size();
      const std::size_t size = text.size();
      const std::size_t early_end = size > 0 && text[size - 1] == '\n' ? size - 1 : size;
      for (std::size_t at = name_begin;; ++at) {
        const std::string_view rest = std::string_view(text).substr(at);
        if (rest.starts_with("<arg_key")) {
          const std::size_t close = text.find(kToolCallClose, at + 8);
          const std::size_t end = early_end >= at + 8 ? early_end : size;
          const std::string name = stripped(std::string_view(text).substr(name_begin, at - name_begin));
          if (close != std::string::npos && close < end)
            return {name, stripped(std::string_view(text).substr(at, close - at)), true,
                    close + kToolCallClose.size()};
          open_call_ = {name, at};
          end_scan_ = at;
          break;
        }
        if (rest.starts_with(kToolCallClose))
          return {stripped(std::string_view(text).substr(name_begin, at - name_begin)), "", true,
                  at + kToolCallClose.size()};
        if (at == early_end || at == size)
          return {stripped(std::string_view(text).substr(name_begin, at - name_begin)), "", false, at};
      }
    }
    const auto [name, args_start] = *open_call_;
    const auto [end, closed] = call_end(text, end_scan_);
    if (closed) open_call_.reset();
    else end_scan_ = next_end_scan(args_start, text.size());
    return {name, stripped(std::string_view(text).substr(args_start, end - args_start)), closed,
            closed ? end + kToolCallClose.size() : end};
  }

  std::optional<ParsedToolCallDelta> stream_arguments(const std::string &name, const std::string &args) {
    if (!buffer_arguments_) buffer_arguments_ = needs_argument_context(name, tools_);
    if (*buffer_arguments_ || args.size() <= streamed_raw_length_) return std::nullopt;
    std::string json = arguments_json(
        std::string_view(args).substr(streamed_raw_length_),
        [&](const std::string &key) {
          const auto type = glm47_argument_type(name, key, tools_, nullptr);
          return type && !type->empty() ? *type : std::string("auto");
        },
        [&](const std::string &type, const std::string &final_part) {
          if (type == "auto" || type == "number" || type == "integer")
            return detail::py_json_dumps(*glm47_arguments({{key_, value_}}, name, tools_).find(key_));
          if (value_started_) return close_started_value(type, final_part);
          if (type == "string") return json::quote_string(value_);
          return value_;
        },
        [](const std::string &type) { return type == "auto" || type == "number" || type == "integer"; });
    streamed_raw_length_ = args.size();
    if (json.empty()) return std::nullopt;
    record_arguments(json);
    return ParsedToolCallDelta{id(), std::nullopt, std::move(json)};
  }

  void finalize(const CallMatch &match, const std::string &current, std::vector<ParsedToolCallDelta> &calls) {
    if (buffer_arguments_.value_or(false)) {
      std::string json = detail::py_json_dumps(glm47_arguments(argument_pairs(match.args), match.name, tools_));
      record_arguments(json);
      calls.push_back({id(), std::nullopt, std::move(json)});
      sent_arguments_ = true;
    }
    if (!sent_arguments_) {
      std::string closing = first_param_ ? "{}" : "}";
      record_arguments(closing);
      calls.push_back({id(), std::nullopt, std::move(closing)});
      sent_arguments_ = true;
    }
    if (!match.args.empty()) {
      try {
        const auto pairs = argument_pairs(match.args);
        if (!pairs.empty()) calls_[id()].arguments = glm47_arguments(pairs, match.name, tools_);
      } catch (const std::exception &) {
      }
    }
    completed_ = true;
    end_call(current, match.end);
  }

  bool completed_ = false;
  bool sent_arguments_ = false;
  std::optional<bool> buffer_arguments_;
};

// ---- full-assistant grammar -------------------------------------------------

constexpr std::string_view kThinkOpen = "<think>";
constexpr std::string_view kThinkClose = "</think>";
constexpr std::string_view kAssistant = "<|assistant|>";
constexpr std::string_view kText = "text_without_special_tokens";

std::string short_hash(std::string_view text) { return sha256_hex(text).substr(0, 16); }

std::string hex_escape(unsigned char c) {
  constexpr char kDigits[] = "0123456789ABCDEF";
  return {'\\', 'x', kDigits[c >> 4], kDigits[c & 15]};
}

std::string escape_char_class(std::string_view chars) {
  std::string out;
  for (const char c : chars) {
    const auto byte = static_cast<unsigned char>(c);
    if (c == '\\' || c == ']' || c == '^' || c == '-') out += {'\\', c};
    else if (c == '\n') out += "\\n";
    else if (c == '\t') out += "\\t";
    else if (c == '\r') out += "\\r";
    else if (byte < 32 || byte > 126) out += hex_escape(byte);
    else out.push_back(c);
  }
  return out;
}

std::string escape_literal_char(char c) {
  const auto byte = static_cast<unsigned char>(c);
  if (c == '"') return "\\\"";
  if (c == '\\') return "\\\\";
  if (c == '\n') return "\\n";
  if (c == '\t') return "\\t";
  if (c == '\r') return "\\r";
  if (byte < 32 || byte > 126) return hex_escape(byte);
  return std::string(1, c);
}

// The body of an EBNF string literal for `text` (JSON string escapes).
std::string escape_literal(std::string_view text) {
  const std::string quoted = json::quote_string(text);
  return quoted.substr(1, quoted.size() - 2);
}

// Rules for `rule`: any text that contains none of `forbidden`. Each state
// of an Aho-Corasick automaton over the forbidden strings is a rule that
// accepts one more character unless it completes a forbidden string.
std::vector<std::string> exclusion_rules(std::string_view rule,
                                         std::initializer_list<std::string_view> forbidden) {
  std::set<std::string> unique;
  for (const auto text : forbidden)
    if (!text.empty()) unique.emplace(text);
  if (unique.empty()) return {std::string(rule) + " ::= [^]*"};
  std::string joined;
  for (const auto &text : unique) {
    if (!joined.empty()) joined.push_back('\0');
    joined += text;
  }
  const std::string prefix = short_hash(joined);
  const auto state = [&](std::size_t node) { return "s_" + prefix + "_" + std::to_string(node); };

  struct Node {
    std::vector<std::pair<char, std::size_t>> children;
    bool end = false;
    std::size_t fail = 0;
  };
  std::vector<Node> nodes(1);
  const auto child = [&](std::size_t node, char c) -> std::optional<std::size_t> {
    for (const auto &[label, next] : nodes[node].children)
      if (label == c) return next;
    return std::nullopt;
  };
  std::set<unsigned char> alphabet;
  for (const auto &text : unique) {
    std::size_t node = 0;
    for (const char c : text) {
      alphabet.insert(static_cast<unsigned char>(c));
      if (!child(node, c)) {
        nodes.emplace_back();
        nodes[node].children.emplace_back(c, nodes.size() - 1);
      }
      node = *child(node, c);
    }
    nodes[node].end = true;
  }
  std::deque<std::size_t> queue;
  for (const auto &[c, next] : nodes[0].children) queue.push_back(next);
  while (!queue.empty()) {
    const std::size_t node = queue.front();
    queue.pop_front();
    for (const auto &[c, next] : nodes[node].children) {
      queue.push_back(next);
      std::size_t fail = nodes[node].fail;
      while (fail != 0 && !child(fail, c)) fail = nodes[fail].fail;
      const auto target = child(fail, c);
      nodes[next].fail = target && *target != next ? *target : 0;
      // A suffix match also completes a forbidden string.
      if (nodes[nodes[next].fail].end) nodes[next].end = true;
    }
  }
  const auto transition = [&](std::size_t node, char c) {
    while (true) {
      if (const auto next = child(node, c)) return *next;
      if (node == 0) return std::size_t{0};
      node = nodes[node].fail;
    }
  };

  std::vector<std::string> rules{std::string(rule) + " ::= " + state(0)};
  for (std::size_t node = 0; node < nodes.size(); ++node) {
    if (nodes[node].end) continue;
    std::map<std::size_t, std::string> by_target;
    std::string explicit_chars;
    for (const unsigned char byte : alphabet) {
      const char c = static_cast<char>(byte);
      explicit_chars.push_back(c);
      const std::size_t target = transition(node, c);
      if (!nodes[target].end) by_target[target].push_back(c);
    }
    std::string line = state(node) + " ::= [^" + escape_char_class(explicit_chars) + "] " + state(0);
    for (const auto &[target, chars] : by_target)
      for (const char c : chars) line += " | \"" + escape_literal_char(c) + "\" " + state(target);
    rules.push_back(line + " | \"\"");
  }
  return rules;
}

// Python iteration of a decoded value: elements, dictionary keys or
// characters.
std::vector<PyValue> py_iterate(const PyValue &value) {
  switch (value.kind) {
    case PyValue::Kind::List:
    case PyValue::Kind::Tuple:
    case PyValue::Kind::Set:
      return value.items;
    case PyValue::Kind::Dict: {
      std::vector<PyValue> keys;
      for (const auto &[key, member_value] : value.members) keys.push_back(key);
      return keys;
    }
    case PyValue::Kind::Str: {
      std::vector<PyValue> chars;
      for (std::size_t at = 0; at < value.text.size();) {
        const auto lead = static_cast<unsigned char>(value.text[at]);
        const std::size_t length = lead >= 0xf0 ? 4 : lead >= 0xe0 ? 3 : lead >= 0xc0 ? 2 : 1;
        chars.push_back(PyValue::of_str(value.text.substr(at, length)));
        at += length;
      }
      return chars;
    }
    default:
      throw PyTypeError("object is not iterable");
  }
}

bool py_truthy(const PyValue &value) {
  switch (value.kind) {
    case PyValue::Kind::None: return false;
    case PyValue::Kind::Bool: return value.boolean;
    case PyValue::Kind::Int: return value.text != "0";
    case PyValue::Kind::Float: return value.number != 0.0;
    case PyValue::Kind::Str: return !value.text.empty();
    case PyValue::Kind::List:
    case PyValue::Kind::Tuple:
    case PyValue::Kind::Set: return !value.items.empty();
    case PyValue::Kind::Dict: return !value.members.empty();
    default: return true;
  }
}

bool is_false(const PyValue *value) {
  return value != nullptr && value->kind == PyValue::Kind::Bool && !value->boolean;
}

void require_hashable(const PyValue &value) {
  if (value.kind == PyValue::Kind::List || value.kind == PyValue::Kind::Dict ||
      value.kind == PyValue::Kind::Set)
    throw PyTypeError("unhashable type");
}

using OrderedProperties = std::vector<std::pair<std::string, const PyValue *>>;

// The schema's top-level properties in declaration order, descending into
// anyOf/oneOf/allOf branches when it declares none; the first branch that
// declares a name wins.
OrderedProperties ordered_properties(const PyValue &schema) {
  if (schema.kind != PyValue::Kind::Dict) return {};
  if (const PyValue *properties = schema.find("properties");
      properties && properties->kind == PyValue::Kind::Dict) {
    OrderedProperties result;
    for (const auto &[key, value] : properties->members) result.emplace_back(key.text, &value);
    return result;
  }
  OrderedProperties merged;
  for (const char *keyword : {"anyOf", "oneOf", "allOf"}) {
    const PyValue *branches = schema.find(keyword);
    if (branches == nullptr || branches->kind != PyValue::Kind::List) continue;
    for (const auto &branch : branches->items)
      for (auto &[key, value] : ordered_properties(branch))
        if (std::none_of(merged.begin(), merged.end(), [&](const auto &entry) { return entry.first == key; }))
          merged.emplace_back(key, value);
  }
  return merged;
}

// Whether the schema names every argument a call may pass: its properties
// are listed and nothing (additional properties, references, conditionals)
// admits other names.
bool complete_properties(const PyValue &schema) {
  if (schema.kind != PyValue::Kind::Dict) return is_false(&schema);
  for (const char *keyword : {"$ref", "$dynamicRef", "patternProperties", "dependentSchemas", "if", "then", "else"})
    if (schema.find(keyword)) return false;
  for (const char *keyword : {"additionalProperties", "unevaluatedProperties"})
    if (const PyValue *value = schema.find(keyword); value && !is_false(value)) return false;
  std::vector<PyValue> branches;
  for (const char *keyword : {"allOf", "anyOf", "oneOf"})
    if (const PyValue *value = schema.find(keyword))
      for (auto &branch : py_iterate(*value)) branches.push_back(std::move(branch));
  const bool closed = is_false(schema.find("additionalProperties"));
  if (const PyValue *properties = schema.find("properties"); properties && properties->kind == PyValue::Kind::Dict)
    return branches.empty() && (!properties->members.empty() || closed);
  if (!branches.empty())
    return std::all_of(branches.begin(), branches.end(), [](const auto &branch) { return complete_properties(branch); });
  return closed;
}

std::string type_rule_of(const PyValue &type) {
  static const std::map<std::string, std::string, std::less<>> kRules{
      {"string", std::string(kText)}, {"number", "basic_number"}, {"integer", "basic_number"},
      {"boolean", "basic_boolean"},   {"null", "basic_null"},     {"array", "basic_array"},
      {"object", "basic_object"}};
  require_hashable(type);
  if (type.is_str())
    if (const auto found = kRules.find(type.text); found != kRules.end()) return found->second;
  return std::string(kText);
}

// The shallow value rule of one property: its enum literals, its JSON type
// (a type list gives alternatives), else free text.
std::string value_rule(const PyValue &property) {
  if (property.kind != PyValue::Kind::Dict) return std::string(kText);
  if (const PyValue *values = property.find("enum")) {
    std::vector<std::string> literals;
    for (const auto &value : py_iterate(*values))
      literals.push_back("\"" + escape_literal(value.is_str() ? value.text : detail::py_json_dumps(value)) + "\"");
    if (literals.empty()) return std::string(kText);
    std::string rule;
    for (const auto &literal : literals) rule += (rule.empty() ? "" : " | ") + literal;
    return literals.size() > 1 ? "(" + rule + ")" : rule;
  }
  if (const PyValue *type = property.find("type")) {
    if (type->kind != PyValue::Kind::List) return type_rule_of(*type);
    std::string rule;
    for (const auto &entry : type->items) rule += (rule.empty() ? "" : " | ") + type_rule_of(entry);
    return rule.empty() ? std::string(kText) : rule;
  }
  return std::string(kText);
}

const std::vector<std::string> &json_value_rules() {
  static const std::vector<std::string> kRules{
      R"g(basic_string ::= (([\"] basic_string_1 [\"])))g",
      R"g(basic_string_1 ::= "" | [^"\\\x00-\x1F] basic_string_1 | "\\" escape basic_string_1)g",
      R"g(escape ::= ["\\//bfnrt] | "u" [A-Fa-f0-9]{4})g",
      R"g(basic_integer ::= "-"? ("0" | [1-9] [0-9]*) ".0"?)g",
      R"g(basic_number ::= "-"? ("0" | [1-9] [0-9]*) ("." [0-9]+)? ([eE] [+-]? [0-9]+)?)g",
      R"g(basic_array ::= "[" ("" | ws basic_any (ws "," ws basic_any)*) ws "]")g",
      R"g(basic_object ::= "{" ("" | ws basic_string ws ":" ws basic_any ( ws "," ws basic_string ws ":" ws basic_any)*) ws "}")g",
      R"g(ws ::= [ \n\t]*)g",
      R"g(basic_any ::= basic_number | basic_string | basic_boolean | basic_null | basic_array | basic_object)g",
      R"g(basic_boolean ::= "true" | "false")g",
      R"g(basic_null ::= "null")g",
  };
  return kRules;
}

// tool_call_blocks: the calls a request allows (at least one for a required
// or named choice, at most one without parallel calls), each a named tool
// whose arguments are the tool's properties in any order.
std::vector<std::string> tool_call_rules(const std::vector<const FunctionTool *> &functions, bool required,
                                         bool parallel) {
  const std::string repetition = parallel ? (required ? "+" : "*") : (required ? "" : "?");
  std::vector<std::string> rules{
      "tool_call_blocks ::= (  tool_call_unit )" + repetition,
      "tool_call_unit ::= \"" + std::string(kToolCallOpen) + "\" single_tool_call \"" +
          std::string(kToolCallClose) + "\""};
  std::vector<std::string> hashes;
  std::string alternatives;
  for (std::size_t index = 0; index < functions.size(); ++index) {
    // The index tells duplicate names apart.
    hashes.push_back(short_hash(functions[index]->name + std::to_string(index)));
    alternatives += (alternatives.empty() ? "call_" : " | call_") + hashes.back();
  }
  rules.push_back("single_tool_call ::= " + alternatives);
  for (std::size_t index = 0; index < functions.size(); ++index) {
    const FunctionTool &function = *functions[index];
    PyValue parameters = empty_dict();
    if (!function.function_schema_json.empty()) {
      const PyValue schema = detail::py_json_loads(function.function_schema_json);
      if (const PyValue *found = schema.find("parameters"); found && py_truthy(*found)) parameters = *found;
    }
    OrderedProperties properties = ordered_properties(parameters);
    if (!complete_properties(parameters)) properties.clear();
    // Composition branches can disagree on a property's value schema.
    const bool composed = parameters.kind == PyValue::Kind::Dict &&
                          (parameters.find("allOf") || parameters.find("anyOf") || parameters.find("oneOf"));
    std::string choices;
    for (const auto &[key, schema] : properties)
      choices += (choices.empty() ? "" : " | ") + ("\"" + std::string(kKeyOpen) + escape_literal(key) +
                                                   std::string(kKeyClose) + "\"  \"" + std::string(kValueOpen) +
                                                   "\" (" + (composed ? std::string(kText) : value_rule(*schema)) +
                                                   ") \"" + std::string(kValueClose) + "\"");
    const std::string arguments =
        choices.empty()
            ? "( \"" + std::string(kKeyOpen) + "\" " + std::string(kText) + " \"" + std::string(kKeyClose) +
                  "\"  \"" + std::string(kValueOpen) + "\" " + std::string(kText) + " \"" +
                  std::string(kValueClose) + "\"  )*"
            : "( ( " + choices + " ) (  ( " + choices + " ) )* )?";
    const std::string &hash = hashes[index];
    rules.push_back("call_" + hash + " ::= \"" + escape_literal(function.name) + "\"  ( arguments_" + hash +
                    "  )?");
    rules.push_back("arguments_" + hash + " ::= " + arguments);
  }
  rules.insert(rules.end(), json_value_rules().begin(), json_value_rules().end());
  return rules;
}

}  // namespace

// ---- glm45 ------------------------------------------------------------------

ParsedAssistantOutput Glm4MoeDetector::detect_and_parse(std::string_view text,
                                                        const std::vector<FunctionTool> &tools) const {
  const std::size_t first = text.find(kToolCallOpen);
  if (first == std::string_view::npos) return {std::string(text), {}, {}};
  ParsedAssistantOutput output{stripped(text.substr(0, first)), {}, {}};
  try {
    const auto schemas = tool_schemas(tools);
    for (const auto &[begin, end] : tool_call_blocks(text)) {
      const std::string_view content =
          text.substr(begin + kToolCallOpen.size(), end - begin - kToolCallOpen.size() - kToolCallClose.size());
      // The name ends at the first newline or literal "\n".
      std::size_t separator = std::string_view::npos, separator_length = 0;
      for (std::size_t at = 0; at < content.size(); ++at) {
        if (content.substr(at).starts_with("\\n")) {
          separator = at;
          separator_length = 2;
          break;
        }
        if (content[at] == '\n') {
          separator = at;
          separator_length = 1;
          break;
        }
      }
      if (separator == std::string_view::npos) continue;
      const std::string name = stripped(content.substr(0, separator));
      const auto arguments = glm45_arguments(argument_pairs(content.substr(separator + separator_length)),
                                             name, schemas);
      append_call(output, name, arguments, schemas);
    }
  } catch (const std::exception &) {
    return {std::string(text), {}, {}};
  }
  return output;
}

std::unique_ptr<ToolCallStreamParser> Glm4MoeDetector::make_stream_parser(std::vector<FunctionTool> tools) const {
  return std::make_unique<Glm45StreamParser>(std::move(tools));
}

std::string Glm4MoeDetector::structure_constraint(const ToolCallConstraint &) const {
  throw std::logic_error("the glm45 tool-call format has no structural tag");
}

// ---- glm47 ------------------------------------------------------------------

ParsedAssistantOutput Glm47MoeDetector::detect_and_parse(std::string_view text,
                                                         const std::vector<FunctionTool> &tools) const {
  if (text.find(kToolCallOpen) == std::string_view::npos) return {std::string(text), {}, {}};
  const auto blocks = tool_call_blocks(text);
  std::string normal;
  std::size_t last = 0;
  for (const auto &[begin, end] : blocks) {
    if (begin > last) normal += text.substr(last, begin - last);
    last = end;
  }
  if (last < text.size()) normal += text.substr(last);
  ParsedAssistantOutput output{stripped(normal), {}, {}};
  try {
    const auto schemas = tool_schemas(tools);
    for (const auto &[begin, end] : blocks) {
      const std::string_view content =
          text.substr(begin + kToolCallOpen.size(), end - begin - kToolCallOpen.size() - kToolCallClose.size());
      const std::size_t args = content.find(kKeyOpen);
      const std::string name = stripped(content.substr(0, args));
      const PyValue arguments = args == std::string_view::npos
                                    ? empty_dict()
                                    : glm47_arguments(argument_pairs(content.substr(args)), name, schemas);
      append_call(output, name, arguments, schemas);
    }
  } catch (const std::exception &) {
    return {std::string(text), {}, {}};
  }
  return output;
}

std::unique_ptr<ToolCallStreamParser> Glm47MoeDetector::make_stream_parser(std::vector<FunctionTool> tools) const {
  return std::make_unique<Glm47StreamParser>(std::move(tools));
}

// Each eligible tool is a tag "<tool_call>NAME" ... "</tool_call>" whose
// arguments follow the tool's schema in glm_xml style (any arguments for a
// tool that is not strict or has no parameters). Required and automatic choices
// trigger on <tool_call> and keep the format's control tokens out of free
// text; a named choice is that tool's tag alone.
std::string Glm47MoeDetector::structure_constraint(const ToolCallConstraint &constraint) const {
  using namespace http_json;
  std::string tags = "[";
  bool first = true;
  for (const auto &tool : constraint.tools) {
    if (constraint.tool_choice == ToolChoice::Named && tool.name != constraint.named_tool) continue;
    const auto raw_parameters = raw_json_member(tool.function_schema_json, "parameters");
    const bool strict = constraint.force_strict || tool.strict.value_or(false);
    const std::string schema =
        !strict || !raw_parameters || *raw_parameters == "null" ? "true" : std::string(*raw_parameters);
    if (!first) tags.push_back(',');
    first = false;
    tags += "{\"type\":\"tag\",\"begin\":\"" + json_escape(std::string(kToolCallOpen) + tool.name) +
            "\",\"content\":{\"type\":\"json_schema\",\"json_schema\":" + schema +
            ",\"style\":\"glm_xml\",\"any_order\":false,\"max_whitespace_cnt\":null},\"end\":\"" +
            json_escape(kToolCallClose) + "\"}";
    if (constraint.tool_choice == ToolChoice::Named) break;
  }
  tags.push_back(']');
  if (first) throw std::invalid_argument("tool constraint has no eligible functions");
  if (constraint.tool_choice == ToolChoice::Named)
    return "{\"type\":\"structural_tag\",\"format\":" + tags.substr(1, tags.size() - 2) + "}";
  return "{\"type\":\"structural_tag\",\"format\":{\"type\":\"triggered_tags\",\"triggers\":[\"" +
         json_escape(kToolCallOpen) + "\"],\"tags\":" + tags + ",\"at_least_one\":" +
         (constraint.tool_choice == ToolChoice::Required ? "true" : "false") +
         ",\"stop_after_first\":" + (constraint.parallel_tool_calls ? "false" : "true") +
         ",\"excludes\":" +
         structural_tag_excludes(constraint, {"<think>", "</think>", kToolCallClose, kKeyOpen, kKeyClose,
                                              kValueOpen, kValueClose}) +
         "}}";
}

bool Glm47MoeDetector::uses_full_assistant_grammar(const ToolCallConstraint &constraint) const {
  return !constraint.tools.empty() && constraint.tool_choice != ToolChoice::None &&
         std::none_of(constraint.tools.begin(), constraint.tools.end(),
                      [](const auto &tool) { return tool.strict.value_or(false); });
}

std::string Glm47MoeDetector::full_assistant_grammar(const ToolCallConstraint &constraint, bool thinking) const {
  std::vector<std::string> lines{"root ::= assistant_turn",
                                 "assistant_turn ::= thinking_block text_block tool_call_blocks"};
  const auto append = [&](const std::vector<std::string> &rules) { lines.insert(lines.end(), rules.begin(), rules.end()); };
  if (thinking) {
    // The generation prompt opens the reasoning block.
    lines.push_back("thinking_block ::= thinking_block_content \"" + std::string(kThinkClose) + "\"");
    append(exclusion_rules("thinking_block_content", {kToolCallOpen, kToolCallClose, kKeyOpen, kKeyClose, kValueOpen,
                                                      kValueClose, kThinkClose}));
  } else {
    lines.push_back("thinking_block ::= \"\"");
  }
  append(exclusion_rules(kText, {kThinkOpen, kThinkClose, kToolCallOpen, kToolCallClose, kKeyOpen, kKeyClose,
                                 kValueOpen, kValueClose, kAssistant}));
  lines.push_back("text_block ::= (  " + std::string(kText) + " )?");
  std::vector<const FunctionTool *> functions;
  for (const auto &tool : constraint.tools)
    if (constraint.tool_choice != ToolChoice::Named || tool.name == constraint.named_tool) functions.push_back(&tool);
  if (functions.empty()) {
    lines.push_back("tool_call_blocks ::= \"\"");
  } else {
    append(tool_call_rules(functions,
                           constraint.tool_choice == ToolChoice::Required || constraint.tool_choice == ToolChoice::Named,
                           constraint.parallel_tool_calls));
  }
  std::map<std::string, std::string, std::less<>> rules;
  std::string grammar;
  for (const auto &line : lines) {
    const std::string name = stripped(std::string_view(line).substr(0, line.find("::=")));
    if (const auto found = rules.find(name); found != rules.end()) {
      if (found->second == line) continue;
      throw std::invalid_argument("duplicate grammar rule " + name);
    }
    rules.emplace(name, line);
    if (!grammar.empty()) grammar.push_back('\n');
    grammar += line;
  }
  return grammar;
}

}  // namespace qvac_grid
