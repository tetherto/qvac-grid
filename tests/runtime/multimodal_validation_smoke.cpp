// No checkpoint/GPU: replay text-only media admission against the unchanged
// DeepSeek V4 request golden, including both parser configurations.
#define main qvac_grid_http_server_main
#include "../../src/entrypoints/http_server.cpp"
#undef main
#include <fstream>
#include <iostream>
#include <iterator>

using namespace qvac_grid;
int main(int argc, char** argv) {
  try {
    if (argc != 2) throw std::runtime_error("expected frozen golden path");
    std::ifstream input(argv[1]);
    if (!input) throw std::runtime_error("missing committed golden");
    const std::string text((std::istreambuf_iterator<char>(input)), {});
    const auto golden = json::parse(text);
    std::size_t checked = 0;
    for (const auto& item : golden.at("render").array()) {
      if (item.at("name").string() != "content_part_image") continue;
      const auto& messages = item.at("request").at("messages");
      std::string message;
      try { validate_chat_media_content(messages, false); }
      catch (const std::invalid_argument& error) { message = error.what(); }
      for (const auto& [server, expected] : item.at("servers").object()) {
        if (expected.at("error").string() != "request" ||
            message != expected.at("message").string())
          throw std::runtime_error("frozen 400 message mismatch: " + server);
        const auto body = json::parse(http::openai_error_json(400, message, "BadRequestError"));
        if (body.at("code").integer() != 400 ||
            body.at("type").string() != "BadRequestError" ||
            body.at("message").string() != message)
          throw std::runtime_error("400 body mismatch");
        ++checked;
      }
      validate_chat_media_content(messages, true); // VLMs keep their media path.
    }
    if (checked != 2) throw std::runtime_error("expected two pinned rejected-image cases");
    for (const auto* type : {"image_url", "video_url", "audio_url"}) {
      auto messages = json::parse(std::string("[{\"role\":\"user\",\"content\":[{\"type\":\"") + type + "\"}]}]");
      std::string message;
      try { validate_chat_media_content(messages, false); }
      catch (const std::invalid_argument& e) { message = e.what(); }
      if (message != std::string("Model only supports text input; received unsupported content type '") + type + "'.")
        throw std::runtime_error("media type/validation precedence mismatch");
    }
    std::cout << "frozen_rejections=2 status=400 body=exact media_types=3\n";
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n'; return 1;
  }
}
