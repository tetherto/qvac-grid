#include "qvac_grid/models/deepseek_v41/deepseek_v41_processor.h"
#include "qvac_grid/multimodal/image_media.h"
#include "qvac_grid/model_loader/torch_checkpoint.h"
#include <cstdlib>
#include <fstream>
#include <iostream>
using namespace qvac_grid;
int main(int argc,char** argv) {
  try {
    const auto* model=std::getenv("QVAC_GRID_TEST_DEEPSEEK_V41_MODEL");
    const auto* fixture=std::getenv("QVAC_GRID_TEST_DEEPSEEK_V41_VISION_FIXTURE");
    const auto* corpus=std::getenv("QVAC_GRID_TEST_DEEPSEEK_V41_IMAGE_CORPUS");
    if(!model){std::cout<<"QVAC_GRID_TEST_SKIPPED: V4.1 checkpoint required\n";return 77;}
    if(argc==2 && std::string_view(argv[1])=="--fingerprint") {
      auto input=json::parse(std::string(std::istreambuf_iterator<char>(std::cin),{}));
      std::cout<<json::quote_string(deepseek_v41_processor_fingerprint(model,input.at("config"),
          input.at("backend").string(),input.at("disable_fast").boolean()))<<'\n';return 0;
    }
    if(!fixture || !corpus){std::cout<<"QVAC_GRID_TEST_SKIPPED: V4.1 image fixture/corpus required\n";return 77;}
    const auto config=DeepseekV41ImageConfig::load(model);DeepseekV41ImageProcessor processor(config);
    TorchCheckpoint reference(fixture);std::vector<MultimodalDataItem> artifacts;std::size_t cases=0;
    for(;reference.contains("case"+std::to_string(cases)+".patches");++cases) {
      std::ifstream file(std::filesystem::path(corpus)/("image-"+std::to_string(cases)+".png"),std::ios::binary);
      if(!file)throw std::runtime_error("missing corpus image");
      auto image=decode_image_rgb(std::string(std::istreambuf_iterator<char>(file),{}));
      auto batch=processor.prepare_artifact_batch({image});auto& feature=batch[0].feature;
      auto actual=at::from_blob(const_cast<std::byte*>(feature.data.data()),feature.shape,at::TensorOptions().dtype(at::kBFloat16));
      auto expected=reference.load("case"+std::to_string(cases)+".patches");
      if(actual.sizes()!=expected.sizes() || !at::equal(actual.view(at::kByte),expected.view(at::kByte))) {
        if(actual.sizes()==expected.sizes())std::cerr<<"case"<<cases<<" max_abs="<<(actual.to(at::kFloat)-expected.to(at::kFloat)).abs().max().item<float>()<<'\n';
        throw std::runtime_error("pinned V4.1 image patch bytes differ");
      }
      auto grid=reference.load("case"+std::to_string(cases)+".grid");
      auto tokens=deepseek_v41_image_token_types(grid[2].item<std::int64_t>(),grid[3].item<std::int64_t>());
      auto output=processor.compose({7,static_cast<std::uint32_t>(config.image_token_id),9},batch);
      if(output.input_ids.size()!=tokens.size()+2 || output.mm_items[0].offsets!=
          std::vector<std::array<std::int64_t,2>>{{1,static_cast<std::int64_t>(tokens.size())}})
        throw std::runtime_error("V4.1 image token budget/offset mismatch");
      for(std::size_t i=1;i<output.input_ids.size()-1;++i)
        if(output.input_ids[i]!=config.image_token_id)throw std::runtime_error("V4.1 raw image IDs were not preserved");
      artifacts.push_back(std::move(batch[0]));
    }
    if(!cases)throw std::runtime_error("empty V4.1 processor corpus");
    std::vector<std::uint32_t> ids;for(std::size_t i=0;i<artifacts.size();++i){ids.push_back(7+i);ids.push_back(config.image_token_id);}
    auto result=processor.compose(ids,artifacts);result.validate();
    bool rejected=false;try{processor.compose({7},artifacts);}catch(const std::invalid_argument&){rejected=true;}
    if(!rejected)throw std::runtime_error("V4.1 placeholder/image mismatch accepted");
    std::cout<<"PASS "<<cases<<" byte-exact V4.1 image patches, budgets, ordered offsets/raw IDs and errors\n";
  } catch(const std::exception& error){std::cerr<<error.what()<<'\n';return 1;}
}
