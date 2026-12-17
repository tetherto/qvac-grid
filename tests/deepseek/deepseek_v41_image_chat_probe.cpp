#include "qvac_grid/models/deepseek_v41/deepseek_v41_serving_model_adapter.h"
#include "qvac_grid/entrypoints/http_json.h"
#include <iostream>
using namespace qvac_grid;
int main(int argc,char** argv) {
  if(argc!=2)return 77;
  try {
    auto body=std::string(std::istreambuf_iterator<char>(std::cin),{});auto parsed=json::parse(body);
    detail::DeepseekV41ServingModelAdapter adapter(argv[1]);std::vector<std::uint32_t> ids;
    std::vector<ImageData> images;
    if(auto it=parsed.object().find("warmup");it!=parsed.object().end()) {
      NativeTokenizerManager manager(argv[1]);auto request=adapter.process_server_warmup_request(argv[1],manager,it->second.boolean());
      ids=std::move(request.prompt_token_ids);images=std::move(request.image_data);
    } else {
      Tokenizer tokenizer(argv[1]);auto result=adapter.process_chat_request(
          {.root=&parsed.object(),.raw_body=body,.tokenizer=&tokenizer});
      ids=*result->prompt_token_ids;
    }
    std::cout<<"{\"ids\":[";
    for(std::size_t i=0;i<ids.size();++i){if(i)std::cout<<',';std::cout<<ids[i];}
    std::cout<<"],\"images\":[";
    for(std::size_t i=0;i<images.size();++i){if(i)std::cout<<',';std::cout<<json::quote_string(images[i].url);}
    std::cout<<"]}\n";
  } catch(const std::exception& error){std::cerr<<error.what()<<'\n';return 1;}
}
