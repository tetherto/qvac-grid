#include "qvac_grid/models/qwen3_vl/qwen_vl_processor_factory.h"
#include "qvac_grid/models/qwen3_vl/qwen_vl_processor.h"
#include "qvac_grid/multimodal/multimodal_embedding.h"
#include "qvac_grid/model_loader/kernel_manifest.h"
#include "qvac_grid/entrypoints/server_args.h"
#include <algorithm>
#include <cstring>
#include <iostream>

using namespace qvac_grid;
namespace {
void array(const auto& values) {
  std::cout << '[';bool comma=false;
  for(const auto& value:values) {std::cout << (comma?",":"") << value;comma=true;}
  std::cout << ']';
}
}
int main(int argc,char** argv) {
  if(argc<2 || argc>3) return 1;
  try {
    std::cout << std::unitbuf;
    const at::Device device(argc==3?argv[2]:"cpu");
    Tokenizer tokenizer(argv[1]);
    for(std::string line;std::getline(std::cin,line);) try {
      const auto r=json::parse(line);
      ServerArgs args;args.model_path=argv[1];args.mm_preprocess_cache_size_mb=8;
      if(auto it=r.object().find("config");it!=r.object().end()) args.mm_process_config=it->second;
      auto processor=make_qwen_vl_processor_on_device(args,device);
      const auto media=collect_generate_media(r);
      const auto ids=tokenizer.encode(r.at("prompt").string());
      if(auto it=r.object().find("cancel");it!=r.object().end() && it->second.boolean()) {
        (void)processor->process(ids,media,[]{return true;});
        throw std::logic_error("cancelled request completed");
      }
      auto output=processor->process(ids,media);output.finalize();
      auto repeat=processor->process(ids,media);repeat.finalize();
      if(output!=repeat) throw std::logic_error("repeat changed media output");
      const bool video=std::any_of(media.begin(),media.end(),[](const auto& item){return item.modality=="video";});
      if(video && processor->cache_stats().entries) throw std::logic_error("video request used artifact cache");
      auto wire=serialize_multimodal(output);
      if(deserialize_multimodal(wire)!=output) throw std::logic_error("video transport changed output");
      auto received=deserialize_multimodal(wire);wire.clear();output=received;
      for(std::int64_t begin=0;begin<static_cast<std::int64_t>(output.input_ids.size());begin+=13) {
        const auto count=std::min<std::int64_t>(13,output.input_ids.size()-begin);
        const auto slice=multimodal_mrope_slice(&output,begin,count);
        for(std::int64_t axis=0;axis<3;++axis) for(std::int64_t i=0;i<count;++i)
          if(slice[axis*count+i]!=output.mrope_positions[axis*output.input_ids.size()+begin+i])
            throw std::logic_error("chunked mRoPE changed positions");
      }
      std::cout << "{\"input_ids\":";array(output.input_ids);
      std::cout << ",\"padded_input_ids\":";array(output.padded_input_ids);
      std::cout << ",\"positions\":";array(output.mrope_positions);
      std::cout << ",\"delta\":" << output.mrope_position_delta << ",\"items\":[";
      bool comma=false;
      for(const auto& item:output.mm_items) {
        const auto& grid=item.model_specific_data.at(item.modality=="video"?"video_grid_thw":"image_grid_thw");
        std::vector<std::int64_t> values(3);std::memcpy(values.data(),grid.data.data(),grid.data.size());
        std::cout << (comma?",":"") << "{\"modality\":" << json::quote_string(item.modality)
          << ",\"hash\":" << item.hash << ",\"pad_values\":";array(item.pad_values);
        std::cout << ",\"sha256\":" << json::quote_string(sha256_hex({reinterpret_cast<const char*>(item.feature.data.data()),item.feature.data.size()}))
          << ",\"shape\":";array(item.feature.shape);
        std::cout << ",\"dtype\":" << json::quote_string(item.feature.dtype) << ",\"grid\":";array(values);
        std::cout << ",\"offsets\":[";bool next=false;
        for(auto span:item.offsets) {std::cout << (next?",":"");array(span);next=true;}
        std::cout << "]}";comma=true;
      }
      std::cout << "]}\n";
    } catch(const std::exception& error) {std::cout << "{\"error\":" << json::quote_string(error.what()) << "}\n";}
    return 0;
  } catch(const std::exception& error) {std::cerr << error.what() << '\n';return 1;}
}
