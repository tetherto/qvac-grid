#include "qvac_grid/entrypoints/http_json.h"
#include <cstdlib>

extern "C" int LLVMFuzzerTestOneInput(const std::uint8_t* data, std::size_t size) {
  const std::string_view input(reinterpret_cast<const char*>(data), size);
  using namespace qvac_grid;
  // Any byte sequence must be safely escaped into valid UTF-8 JSON text.
  const auto escaped = "\"" + http_json::json_escape(input) + "\"";
  if (json::parse(escaped).string() != http_json::utf8_lossy(input)) std::abort();
  for (const bool python : {false, true}) {
    try {
      const auto value = json::Parser(input, python).parse();
      (void)http_json::serialize_json(value);
    } catch (const json::ParseError&) {
    } catch (const std::runtime_error&) { // non-finite serialization rejection
    }
  }
  for (const bool array : {false, true}) {
    try {
      if (array) (void)http_json::raw_json_array(input);
      else (void)http_json::raw_json_member(input, "arguments");
    } catch (const std::invalid_argument&) {
    } catch (const json::ParseError&) {
    } catch (const std::runtime_error& error) {
      // raw_json_member rejects a parsed non-string object key through the
      // Value accessor. Other unexpected runtime failures remain visible.
      if (std::string_view(error.what()) != "Expected JSON string") throw;
    }
  }
  return 0;
}
