#include "qvac_grid/parser/template_manager.h"
#include "qvac_grid/tokenization/tokenizer.h"
#include "qvac_grid/utils/json.h"
#include <iostream>

int main(int argc, char** argv) {
  if (argc < 2) return 2;
  try {
    qvac_grid::TemplateManager templates(argv[1], argc > 2 ? argv[2] : "",
                                        argc > 3 ? argv[3] : "{}");
    qvac_grid::Tokenizer tokenizer(argv[1]);
    for (std::string line; std::getline(std::cin, line);) {
      try {
        auto text = templates.render(line);
        std::cout << "{\"text\":" << qvac_grid::json::quote_string(text) << ",\"ids\":[";
        const auto ids = tokenizer.encode(text);
        for (std::size_t i = 0; i < ids.size(); ++i) {
          if (i) std::cout << ',';
          std::cout << ids[i];
        }
        std::cout << "]}\n";
      } catch (const std::exception& error) {
        std::cout << "{\"error\":" << qvac_grid::json::quote_string(error.what()) << "}\n";
      }
    }
  } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
