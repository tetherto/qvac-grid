#pragma once

#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace qvac_grid {
struct ChatMessage;
struct ChatTemplateOptions;

// The checkpoint owns the template; every architecture uses the same compiled
// Jinja subset.
class TemplateManager final {
public:
  explicit TemplateManager(const std::filesystem::path& model_directory,
                           std::string_view chat_template = {},
                           std::string_view default_kwargs = "{}");
  ~TemplateManager();
  [[nodiscard]] std::string render_chat(const std::vector<ChatMessage>&,
                                        const ChatTemplateOptions&) const;
  [[nodiscard]] std::string render(std::string_view request_json) const;
  [[nodiscard]] std::string apply_defaults(std::string_view request) const;
  [[nodiscard]] bool available() const noexcept;
  // The default template's source (what parser auto-detection reads), or
  // nullopt without a template.
  [[nodiscard]] std::optional<std::string> template_source() const;
private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};
}
