#include "qvac_grid/models/qwen3_vl/qwen_vl_processor.h"
#include <iostream>

using namespace qvac_grid;
namespace {
void array(const auto& values) {
  std::cout << '[';bool comma=false;
  for(const auto& value:values) {std::cout << (comma?",":"") << value;comma=true;}
  std::cout << ']';
}
std::vector<MRopeGrid> grids(const json::Value& value) {
  std::vector<MRopeGrid> out;
  for(const auto& row:value.array()) out.push_back({row.array().at(0).integer(),row.array().at(1).integer(),row.array().at(2).integer()});
  return out;
}
}
int main(int argc,char** argv) {
  try {
    if(argc!=2) throw std::invalid_argument("video_prompt_probe CHECKPOINT");
    std::cout << std::unitbuf;
    Tokenizer tokenizer(argv[1]);
    const auto config=QwenVLProcessorConfig::load(argv[1]);
    QwenVLImageProcessor processor(config);
    const auto video_id=tokenizer.added_token_id("<|video_pad|>");
    if(!video_id) throw std::invalid_argument("checkpoint video token missing");
    for(std::string line;std::getline(std::cin,line);) try {
      const auto r=json::parse(line);
      std::vector<std::uint32_t> prompt;
      for(const auto& id:r.at("input_ids").array()) prompt.push_back(id.integer());
      const auto images=grids(r.at("images")),videos=grids(r.at("videos"));
      std::vector<std::vector<double>> times;
      for(const auto& row:r.at("timestamps").array()) {
        times.emplace_back();for(const auto& value:row.array()) times.back().push_back(value.number());
      }
      auto expanded=processor.build_input_ids_with_timestamps(prompt,tokenizer,images,videos,times,*video_id);
      const auto rope=processor.compute_mrope_positions(expanded.input_ids,images,videos,*video_id);
      std::cout << "{\"input_ids\":";array(expanded.input_ids);
      std::cout << ",\"offsets\":[";
      bool comma=false;
      for(auto offset:expanded.offsets) {std::cout << (comma?",":"");array(offset);comma=true;}
      std::cout << "],\"modalities\":[";comma=false;
      for(const auto& modality:expanded.modalities) {std::cout << (comma?",":"") << json::quote_string(modality);comma=true;}
      std::cout << "],\"positions\":";array(rope.positions);
      std::cout << ",\"delta\":" << rope.delta << "}\n";
    } catch(const std::exception& error) {
      std::cout << "{\"error\":" << json::quote_string(error.what()) << "}\n";
    }
    return 0;
  } catch(const std::exception& error) {std::cerr << error.what() << '\n';return 1;}
}
