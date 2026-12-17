#include "qvac_grid/models/glm_moe_dsa/glm_moe_dsa_serving_model_adapter.h"

#include <stdexcept>

namespace qvac_grid {
namespace {
class GlmMoeDsaServingModelAdapter final : public ServingModelAdapter {
 public:
  std::string_view architecture() const noexcept override { return "GlmMoeDsaForCausalLM"; }
  std::optional<ProcessedChatRequest> process_chat_request(const ChatRequestView& request) const override {
    if (!request.tools.empty())
      throw std::invalid_argument("GlmMoeDsaForCausalLM tool chat is not implemented");
    return std::nullopt;
  }
  void validate_parsers(std::string_view reasoning, std::string_view tools) const override {
    if (!reasoning.empty() && reasoning != "glm45")
      throw std::invalid_argument("GlmMoeDsaForCausalLM supports --reasoning-parser glm45");
    // Unset parsers are auto-detected from the chat template (glm47/glm45);
    // requests with tools are refused above.
    if (!tools.empty() && tools != "glm47" && tools != "glm45" && tools != "glm")
      throw std::invalid_argument("GlmMoeDsaForCausalLM supports --tool-call-parser glm47, glm45 or glm");
  }
};
}  // namespace

std::unique_ptr<ServingModelAdapter> make_glm_moe_dsa_serving_adapter() {
  return std::make_unique<GlmMoeDsaServingModelAdapter>();
}

}  // namespace qvac_grid
