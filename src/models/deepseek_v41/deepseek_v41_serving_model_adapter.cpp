#include "qvac_grid/models/deepseek_v41/deepseek_v41_serving_model_adapter.h"
#include "qvac_grid/models/deepseek_v41/deepseek_v41_processor.h"
#include "qvac_grid/entrypoints/server_args.h"
namespace qvac_grid::detail {
std::unique_ptr<MultimodalProcessor> DeepseekV41ServingModelAdapter::create_multimodal_processor(
    const ServerArgs& args) const {return make_deepseek_v41_processor(args);}
ServingWarmupRequest DeepseekV41ServingModelAdapter::process_server_warmup_request(
    const std::filesystem::path& directory,NativeTokenizerManager& manager,bool image_serving) const {
  if(!image_serving)return {process_warmup_request(directory,manager),{}};
  const auto body=std::string("{\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"image_url\",\"image_url\":{\"url\":")+
      json::quote_string(kServerWarmupImage)+"}},{\"type\":\"text\",\"text\":\"Describe the image.\"}]}],"
      // The warmup prompt has no reasoning block.
      "\"chat_template_kwargs\":{\"thinking\":false}}";
  auto parsed=json::parse(body);Tokenizer tokenizer(directory);
  ChatRequestView request{.root=&parsed.object(),.raw_body=body,.tokenizer=&tokenizer};
  const auto prompt=process_chat_request(request);
  if(!prompt || !prompt->prompt_token_ids)throw std::logic_error("V4.1 typed image warmup requires recipe token IDs");
  return {*prompt->prompt_token_ids,{ImageData{std::string(kServerWarmupImage)}}};
}
} // namespace qvac_grid::detail
