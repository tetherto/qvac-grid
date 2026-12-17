#include "qvac_grid/parser/template_manager.h"
#include "qvac_grid/entrypoints/http_serving.h"
#include "qvac_grid/utils/json.h"
#include <future>
#include <iostream>
#include <stdexcept>

void check(bool condition, const char* message) {
  if (!condition) throw std::runtime_error(message);
}
int main(int argc, char** argv) {
  try {
    if (argc != 2) return 2;
    const std::filesystem::path directory = argv[1];
    qvac_grid::TemplateManager manager(directory, "", R"({"greeting":"default","suffix":"!"})");
    const auto request = R"({"messages":[{"role":"user","content":" x "}],"chat_template_kwargs":{"greeting":"request"}})";
    const auto expected = "BOSrequest:user=x!EOS";
    check(manager.render(request) == expected, "checkpoint render or request precedence");
    const auto resolved = qvac_grid::json::parse(manager.apply_defaults(request));
    check(resolved.at("chat_template_kwargs").at("suffix").string() == "!" &&
          resolved.at("chat_template_kwargs").at("greeting").string() == "request", "merge defaults");
    std::vector<std::future<std::string>> renders;
    for (int i = 0; i < 8; ++i) renders.push_back(std::async(std::launch::async, [&] { return manager.render(request); }));
    for (auto& result : renders) check(result.get() == expected, "namespace leaked across requests");
    qvac_grid::TemplateManager override(directory, (directory / "override.jinja").string());
    check(override.render(R"({"messages":[],"chat_template_kwargs":{"value":null}})") == "defined:None", "none differs from undefined");
    check(override.render(R"({"messages":[]})") == "missing", "undefined handling");
    qvac_grid::TemplateManager escaped(directory, (directory / "escaped.jinja").string());
    check(escaped.render(R"({"messages":[]})") == "alpha\nbeta", "override file newline normalization");
    qvac_grid::TemplateManager video(directory, (directory / "video.jinja").string());
    const auto video_request = R"({"messages":[{"role":"user","content":[{"type":"text","text":"before "},{"type":"video_url","video_url":{"url":"data:video/mp4;base64,AAAA","fps":2}},{"type":"text","text":" after"},{"type":"video_url","video_url":{"url":"clip.mp4"}}]}]})";
    const auto video_expected = "before <video> after<video>";
    check(video.render(video_request) == video_expected, "video transport envelope leaked into checkpoint template");
    qvac_grid::ChatTemplateOptions video_options;
    video_options.request_json = video_request;
    check(video.render_chat({}, video_options) == video_expected, "HTTP chat video normalization differs from direct rendering");
    bool rejected = false;
    try { qvac_grid::TemplateManager invalid(directory, (directory / "invalid.jinja").string()); }
    catch (const std::invalid_argument&) { rejected = true; }
    check(rejected, "invalid syntax must fail at startup");
    // A ** argument unpacks a mapping into keyword arguments, as in Jinja2:
    // last in the call, string keys, each keyword once.
    qvac_grid::TemplateManager unpack(directory, (directory / "unpack.jinja").string());
    const std::string unpack_kwargs = R"("fn":{"name":"f","namespace":"skip","parameters":{"type":"object"}})";
    check(unpack.render(R"({"messages":[],"chat_template_kwargs":{)" + unpack_kwargs + R"(,"extra":{"y":2}}})") ==
          R"({"name": "f", "parameters": {"type": "object"}}|{"a": 9, "b": 2, "c": 3}|1-5|{"x": 1, "y": 2})",
          "keyword unpacking differs from Jinja2");
    for (const char* extra : {R"({"x":3})", "5"}) {
      rejected = false;
      try { unpack.render(R"({"messages":[],"chat_template_kwargs":{)" + unpack_kwargs + R"(,"extra":)" + extra + "}}"); }
      catch (const std::invalid_argument&) { rejected = true; }
      check(rejected, "a repeated keyword or a non-mapping after ** must be refused");
    }
    rejected = false;
    try { qvac_grid::TemplateManager invalid(directory, (directory / "unpack_invalid.jinja").string()); }
    catch (const std::invalid_argument&) { rejected = true; }
    check(rejected, "an argument after ** must fail at startup");
    rejected = false;
    try { qvac_grid::TemplateManager invalid(directory, "", "[]"); }
    catch (const std::invalid_argument&) { rejected = true; }
    check(rejected, "kwargs must be an object");
    rejected = false;
    try { manager.render(R"({"messages":[],"chat_template_kwargs":{"fail":"template refusal"}})"); }
    catch (const std::invalid_argument& error) { rejected = std::string(error.what()) == "template refusal"; }
    check(rejected, "template refusal must preserve the upstream message");
    std::cout << "PASS shared checkpoint templates, kwargs, override, concurrent isolation\n";
  } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
