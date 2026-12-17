#include "qvac_grid/entrypoints/http_json.h"
#include <iostream>

int main() {
  using namespace qvac_grid;
  const auto require = [](bool ok, const char* why) { if (!ok) throw std::logic_error(why); };
  try {
    for (const auto text : {"null", "true", "-9223372036854775808", "18446744073709551615",
        R"({"text":"a\u0000\n\"","items":[null,false,1.25]})"}) {
      const auto parsed = json::parse(text);
      require(!http_json::serialize_json(parsed).empty(), "serialization failed");
    }
    for (const auto text : {"", "[", "{", "[1,]", R"({"a":})", "01", "true false", R"("\uZZZZ")"}) {
      bool rejected = false;
      try { (void)json::parse(text); } catch (const json::ParseError&) { rejected = true; }
      require(rejected, "invalid JSON accepted");
    }
    const std::string wire = R"({"b":[{"x":"a\"b"}],"a":2})";
    require(http_json::raw_json_member(wire, "a") == "2", "raw member lookup");
    require(http_json::raw_json_array(*http_json::raw_json_member(wire, "b")).size() == 1,
      "raw nested array lookup");
    for (const auto malformed : {"[}", "{]", "[1,}", "{\"arguments\":[}"}) {
      bool rejected = false;
      try { (void)http_json::raw_json_value_end(malformed, 0); }
      catch (const std::invalid_argument&) { rejected = true; }
      require(rejected, "mismatched raw JSON delimiter must reject without looping");
    }
    for (int byte = 0; byte < 256; ++byte) {
      const std::string raw(1, static_cast<char>(byte));
      require(json::parse("\"" + http_json::json_escape(raw) + "\"").string() ==
        http_json::utf8_lossy(raw), "escaped byte failed UTF-8 round trip");
    }
    require(http_json::utf8_lossy("\xf0\x9f") == "\xef\xbf\xbd", "truncated UTF-8 maximal subpart");
    std::cout << "JSON malformed inputs, raw slices and every byte's escaping pass\n";
  } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
