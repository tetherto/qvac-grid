#include "qvac_grid/parser/template_manager.h"
#include "qvac_grid/entrypoints/http_serving.h"

#include <jinja/parser.h>
#include <nlohmann/json.hpp>
#include <mutex>
#include <fstream>
#include <cctype>

namespace qvac_grid {
namespace {
using Ordered = nlohmann::ordered_json;
std::string read_file(const std::filesystem::path& path) {
  std::ifstream stream(path);
  if (!stream) throw std::invalid_argument("cannot read chat template input: " + path.string());
  return {std::istreambuf_iterator<char>(stream), {}};
}
std::string load_override(const std::filesystem::path& path) {
  auto source = read_file(path);
  // Read the text, strip edge newlines, then expand literal backslash-n pairs
  // before installing the source.
  for (std::size_t at = 0; (at = source.find('\r', at)) != std::string::npos;) {
    source.replace(at, source.compare(at, 2, "\r\n") == 0 ? 2 : 1, "\n");
    ++at;
  }
  const auto first = source.find_first_not_of('\n');
  if (first == std::string::npos) return {};
  source = source.substr(first, source.find_last_not_of('\n') - first + 1);
  for (std::size_t at = 0; (at = source.find("\\n", at)) != std::string::npos; ++at)
    source.replace(at, 2, "\n");
  return source;
}
std::string select_template(const Ordered& value, bool tools) {
  if (value.is_string()) return value.get<std::string>();
  Ordered choices = value;
  if (value.is_array()) {
    choices = Ordered::object();
    for (const auto& row : value) choices[row.at("name").get<std::string>()] = row.at("template");
  }
  if (choices.is_object()) {
    const auto name = tools && choices.contains("tool_use") ? "tool_use" : "default";
    if (choices.contains(name)) return choices.at(name).get<std::string>();
  }
  throw std::invalid_argument("checkpoint chat_template has no default template");
}
// Port detect_jinja_template_content_format: the same multimodal shortcut,
// then inspect For iterables through filters, tests and slices.
bool content_access(const jinja::statement* node) {
  if (const auto* filter = dynamic_cast<const jinja::filter_expression*>(node))
    return content_access(filter->operand.get());
  if (const auto* test = dynamic_cast<const jinja::test_expression*>(node))
    return content_access(test->operand.get());
  const auto* member = dynamic_cast<const jinja::member_expression*>(node);
  if (!member) return false;
  if (dynamic_cast<const jinja::slice_expression*>(member->property.get()))
    return content_access(member->object.get());
  const auto* name = dynamic_cast<const jinja::identifier*>(member->object.get());
  if (!name || (name->val != "message" && name->val != "msg" && name->val != "m")) return false;
  if (const auto* key = dynamic_cast<const jinja::identifier*>(member->property.get()))
    return !member->computed && key->val == "content";
  if (const auto* key = dynamic_cast<const jinja::string_literal*>(member->property.get()))
    return member->computed && key->val == "content";
  return false;
}
bool structured_content(jinja::program& program, const std::string& source) {
  for (const auto keyword : {"image", "audio", "video", "vision"})
    if (source.find(keyword) != std::string::npos) return true;
  bool found = false;
  jinja::context inspection;
  inspection.visitor = [&](bool, const jinja::statement* node, std::vector<jinja::visitor_pair> fields) {
    if (const auto* loop = dynamic_cast<const jinja::for_statement*>(node))
      found = found || content_access(loop->iterable.get());
    for (const auto& field : fields)
      for (const auto* child : field.second)
        if (child && !found) const_cast<jinja::statement*>(child)->visit(inspection);
  };
  for (auto& statement : program.body) if (!found) statement->visit(inspection);
  return found;
}
Ordered typed_messages(const std::vector<ChatMessage>& messages) {
  auto rows = Ordered::array();
  for (const auto& message : messages) {
    Ordered row{{"role", message.role}, {"content", message.content}};
    if (!message.reasoning_content.empty()) row["reasoning_content"] = message.reasoning_content;
    if (!message.tool_call_id.empty()) row["tool_call_id"] = message.tool_call_id;
    if (!message.tool_calls.empty()) {
      row["tool_calls"] = Ordered::array();
      for (const auto& call : message.tool_calls) {
        auto arguments = Ordered::object();
        for (const auto& arg : call.arguments) {
          if (arg.is_string) arguments[arg.name] = arg.rendered_value;
          else {
            try { arguments[arg.name] = Ordered::parse(arg.rendered_value); }
            catch (const Ordered::exception&) { arguments[arg.name] = arg.rendered_value; }
          }
        }
        row["tool_calls"].push_back(Ordered{{"id", call.id}, {"type", "function"},
            {"function", {{"name", call.name}, {"arguments", arguments}}}});
      }
    }
    rows.push_back(std::move(row));
  }
  return rows;
}
}
struct TemplateManager::Impl {
  Ordered templates;
  Ordered specials = Ordered::object();
  Ordered defaults;
  struct Compiled {
    jinja::program node;
    bool structured_content;
  };
  mutable std::map<std::string, Compiled> compiled;
  mutable std::mutex mutex;

  std::string render(Ordered request) const {
    if (templates.is_null())
      throw std::invalid_argument("checkpoint has no chat_template; supply --chat-template <file.jinja>");
    auto tools = request.value("tools", Ordered::array());
    if (tools.is_null() || request.value("tool_choice", Ordered("auto")) == "none") tools = Ordered::array();
    const auto source = select_template(templates, !tools.empty());
    auto& program = compiled.at(source);
    Ordered context = specials;
    context["messages"] = request.at("messages");
    context["tools"] = tools;
    context["add_generation_prompt"] = request.value("add_generation_prompt", true);
    if (request.contains("reasoning_effort") && !request["reasoning_effort"].is_null())
      context["reasoning_effort"] = request["reasoning_effort"];
    auto kwargs = defaults;
    if (request.contains("chat_template_kwargs") && !request["chat_template_kwargs"].is_null())
      kwargs.update(request["chat_template_kwargs"]);
    if (kwargs.contains("chat_template"))
      throw std::invalid_argument("Request-supplied chat_template is not allowed. Start the server with --trust-request-chat-template to permit it.");
    context.update(kwargs);
    for (auto& message : context["messages"]) {
      if (!message.contains("content") || message["content"].is_null()) message["content"] = "";
      if (program.structured_content && message["content"].is_array())
        for (auto& part : message["content"])
          // A video_url part reaches the template as its type only; the URL
          // is transport data. Media ownership stays with the HTTP intake,
          // before rendering.
          if (part.is_object() && part.value("type", "") == "video_url")
            part = Ordered{{"type", "video"}};
      if (!program.structured_content && message["content"].is_array()) {
        std::string content;
        for (const auto& part : message["content"]) {
          if (part.is_string()) content += part.get<std::string>();
          else if (part.value("type", "") == "text") content += part.at("text").get<std::string>();
          else throw std::invalid_argument("selected chat template requires string content; non-text parts unsupported");
        }
        message["content"] = content;
      }
      if (message.contains("tool_calls") && message["tool_calls"].is_array())
        for (auto& call : message["tool_calls"]) {
          auto& function = call.contains("function") ? call["function"] : call;
          if (function.contains("arguments") && function["arguments"].is_string())
            function["arguments"] = Ordered::parse(function["arguments"].get<std::string>());
        }
    }
    std::lock_guard lock(mutex);
    try {
      jinja::context environment(source);
      jinja::global_from_json(environment, context, false);
      jinja::runtime runtime(environment);
      return jinja::render_string_parts(jinja::runtime::gather_string_parts(runtime.execute(program.node)));
    } catch (const jinja::raised_exception& e) {
      throw std::invalid_argument(e.what());
    } catch (const std::exception& e) {
      throw std::invalid_argument("chat template: " + std::string(e.what()));
    }
  }
};
TemplateManager::TemplateManager(const std::filesystem::path& directory,
    std::string_view override, std::string_view default_kwargs) : impl_(std::make_unique<Impl>()) {
  impl_->defaults = Ordered::parse(default_kwargs.empty() ? "{}" : default_kwargs);
  if (!impl_->defaults.is_object()) throw std::invalid_argument("--default-chat-template-kwargs must be a JSON object");
  const auto config_path = directory / "tokenizer_config.json";
  if (std::filesystem::is_regular_file(config_path)) {
    const auto config = Ordered::parse(read_file(config_path));
    if (config.contains("chat_template") && !config["chat_template"].is_null()) impl_->templates = config["chat_template"];
    for (auto it = config.begin(); it != config.end(); ++it)
      if (it.key().ends_with("_token") || it.key().ends_with("_tokens")) {
        if (it.value().is_string() || it.value().is_array()) impl_->specials[it.key()] = it.value();
        else if (it.value().is_object() && it.value().contains("content")) impl_->specials[it.key()] = it.value()["content"];
      }
  }
  if (const auto path = directory / "chat_template.jinja"; std::filesystem::is_regular_file(path))
    impl_->templates = read_file(path);
  else if (const auto path = directory / "chat_template.json"; std::filesystem::is_regular_file(path))
    impl_->templates = Ordered::parse(read_file(path));
  if (!override.empty()) {
    const std::filesystem::path path{override};
    if (path.extension() != ".jinja" || !std::filesystem::is_regular_file(path))
      throw std::invalid_argument("--chat-template requires a valid .jinja file; named conversation and Python templates are unsupported");
    impl_->templates = load_override(path);
  }
  if (impl_->defaults.contains("chat_template")) {
    impl_->templates = impl_->defaults.at("chat_template");
    impl_->defaults.erase("chat_template");
  }
  if (!impl_->templates.is_null()) {
    for (bool tools : {false, true}) {
      const auto source = select_template(impl_->templates, tools);
      if (impl_->compiled.contains(source)) continue;
      try {
        auto program = jinja::parse_from_tokens(jinja::lexer{}.tokenize(source));
        const auto structured = structured_content(program, source);
        impl_->compiled.emplace(source, Impl::Compiled{std::move(program), structured});
      }
      catch (const std::exception& e) { throw std::invalid_argument("unsupported chat template: " + std::string(e.what())); }
    }
  }
}
TemplateManager::~TemplateManager() = default;
bool TemplateManager::available() const noexcept { return !impl_->templates.is_null(); }
std::optional<std::string> TemplateManager::template_source() const {
  if (impl_->templates.is_null()) return std::nullopt;
  try {
    return select_template(impl_->templates, false);
  } catch (const std::exception&) {
    return std::nullopt;
  }
}
std::string TemplateManager::render(std::string_view request) const {
  return impl_->render(Ordered::parse(request));
}
std::string TemplateManager::apply_defaults(std::string_view input) const {
  if (impl_->defaults.empty()) return std::string(input);
  auto request = Ordered::parse(input);
  auto kwargs = impl_->defaults;
  if (request.contains("chat_template_kwargs") && !request["chat_template_kwargs"].is_null()) kwargs.update(request["chat_template_kwargs"]);
  request["chat_template_kwargs"] = kwargs;
  return request.dump();
}
std::string TemplateManager::render_chat(const std::vector<ChatMessage>& messages,
    const ChatTemplateOptions& options) const {
  Ordered request;
  if (!options.request_json.empty()) {
    request = Ordered::parse(options.request_json);
    auto& rows = request["messages"];
    for (auto& row : rows) {
      auto role = row.at("role").get<std::string>();
      if (options.tokenize_only)
        for (char& c : role) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
      else if (role == "developer") role = "system";
      row["role"] = std::move(role);
    }
    // Only apply the explicit HTTP continuation transform. The checkpoint
    // sees the original roles and structured content.
    if (options.remove_final_message && !rows.empty()) rows.erase(rows.end() - 1);
    if (options.convert_final_message_to_user && !rows.empty())
      rows.back() = Ordered{{"role", "user"}, {"content", rows.back().at("content")}};
  } else {
    request = Ordered{{"messages", typed_messages(messages)}, {"chat_template_kwargs", {
        {"enable_thinking", options.enable_thinking}, {"preserve_thinking", options.preserve_thinking},
        {"reasoning_effort", options.reasoning_effort}}}};
  }
  request["add_generation_prompt"] = options.add_generation_prompt;
  request["tools"] = Ordered::array();
  for (const auto& tool : options.tools) request["tools"].push_back(Ordered::parse(tool.serialized_json));
  return impl_->render(std::move(request));
}
}
