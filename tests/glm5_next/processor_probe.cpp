#include "qvac_grid/models/glm5_next/glm5_next_processor.h"
#include "qvac_grid/multimodal/image_media.h"
#include "qvac_grid/model_loader/kernel_manifest.h"
#include <cstring>
#include <iostream>

using namespace qvac_grid;
namespace {
std::string list(const auto& values) {
  std::string out="[";for(const auto& v:values){if(out.size()>1)out+=',';out+=std::to_string(v);}return out+"]";
}
std::string sha(const MultimodalTensor& t) {
  return sha256_hex({reinterpret_cast<const char*>(t.data.data()),t.data.size()});
}
}
int main(int argc,char** argv) {
  try {
    if(argc!=2 && (argc!=4 || std::string_view(argv[2])!="--device"))
      throw std::invalid_argument("glm_processor_probe CHECKPOINT [--device cpu|cuda:N]");
    Glm5NextImageProcessor processor(Glm5NextProcessorConfig::load(argv[1]),
        argc==4?at::Device(argv[3]):at::Device(at::kCPU));
    for(std::string line;std::getline(std::cin,line);)try {
      const auto request=json::parse(line);std::vector<std::uint32_t> ids;std::vector<at::Tensor> images;
      for(const auto& v:request.at("input_ids").array())ids.push_back(v.integer());
      for(const auto& v:request.at("images").array())images.push_back(decode_image_rgb(load_image_bytes(v.string())));
      auto out=processor.process(ids,images,request.at("kwargs").object());
      std::cout<<"{\"input_ids\":"<<list(out.input_ids)<<",\"padded_input_ids\":"<<list(out.padded_input_ids)
          <<",\"positions\":"<<list(out.mrope_positions)<<",\"delta\":"<<out.mrope_position_delta<<",\"items\":[";
      bool first=true;for(const auto& item:out.mm_items) {
        if(!first)std::cout<<',';first=false;std::array<std::int64_t,3> grid;
        std::memcpy(grid.data(),item.model_specific_data.at("image_grid_thw").data.data(),sizeof(grid));
        auto pixels=at::from_blob(const_cast<std::byte*>(item.feature.data.data()),item.feature.shape,
            at::TensorOptions().dtype(at::kFloat)).to(at::kBFloat16).contiguous();
        const auto bf16_sha=sha256_hex({static_cast<const char*>(pixels.const_data_ptr()),pixels.nbytes()});
        std::cout<<"{\"grid\":"<<list(grid)<<",\"shape\":"<<list(item.feature.shape)<<",\"sha256\":"<<json::quote_string(sha(item.feature))
            <<",\"bf16_sha256\":"<<json::quote_string(bf16_sha)
            <<",\"hash\":"<<item.hash<<",\"pad_values\":"<<list(item.pad_values)<<",\"offsets\":[";
        bool initial=true;for(auto offset:item.offsets){if(!initial)std::cout<<',';initial=false;std::cout<<list(offset);}std::cout<<"]}";
      }
      std::cout<<"]}"<<std::endl;
    }catch(const std::exception& e){std::cout<<"{\"error\":"<<json::quote_string(e.what())<<"}"<<std::endl;}
  }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}
