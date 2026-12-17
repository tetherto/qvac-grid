#include "qvac_grid/models/qwen3_vl/qwen_vl_processor.h"
#include "qvac_grid/multimodal/image_media.h"
#include "qvac_grid/model_loader/kernel_manifest.h"
#include "qvac_grid/entrypoints/server_args.h"
#include "protocol.h"
#include <algorithm>
#include <cstring>
#include <iostream>

// The CPU chat parser shares its object file with SSE serialization. This
// probe exercises no socket; accidentally reaching transport must fail.
namespace qvac_grid::http {
void write_sse(int,std::string_view) { throw std::logic_error("unexpected SSE in processor probe"); }
}

namespace {
using namespace qvac_grid;
std::string list(const auto& values) {
  std::string out="[";
  for(const auto& value:values) { if(out.size()>1) out+=','; out+=std::to_string(value); }
  return out+"]";
}
std::string digest(const MultimodalTensor& value) {
  return sha256_hex({reinterpret_cast<const char*>(value.data.data()),value.data.size()});
}
std::string result_json(const MultimodalProcessorOutput& output) {
  std::string result="{\"input_ids\":"+list(output.input_ids)+",\"padded_input_ids\":"+list(output.padded_input_ids)+
    ",\"mrope_positions\":"+list(output.mrope_positions)+",\"mrope_position_delta\":"+std::to_string(output.mrope_position_delta)+",\"items\":[";
  for(const auto& item:output.mm_items) {
    if(result.back()!='[') result+=',';
    const auto& grid=item.model_specific_data.at("image_grid_thw");
    std::vector<std::int64_t> values(grid.data.size()/8); std::memcpy(values.data(),grid.data.data(),grid.data.size());
    result+="{\"hash\":"+std::to_string(item.hash)+",\"pad_values\":"+list(item.pad_values)+
      ",\"feature_sha256\":"+json::quote_string(digest(item.feature))+",\"shape\":"+list(item.feature.shape)+
      ",\"grid\":"+list(values)+",\"offsets\":[";
    for(auto offset:item.offsets) { if(result.back()!='[') result+=','; result+=list(offset); }
    result+="]}";
  }
  return result+"]}";
}
void check(bool condition,const char* message) { if(!condition) throw std::runtime_error(message); }
// Python's str(int.from_bytes(value, "big")).
std::string big_decimal(std::span<const std::byte> value) {
  std::vector<unsigned> number(value.size());
  for(std::size_t i=0;i<value.size();++i) number[i]=std::to_integer<unsigned>(value[i]);
  std::string digits;
  while(std::any_of(number.begin(),number.end(),[](unsigned b){return b!=0;})) {
    unsigned remainder=0;
    for(auto& byte:number) { const unsigned current=remainder*256+byte; byte=current/10; remainder=current%10; }
    digits.push_back(static_cast<char>('0'+remainder));
  }
  if(digits.empty()) digits="0";
  return {digits.rbegin(),digits.rend()};
}
void self_test() {
  auto first=json::parse("{\"size\":1,\"flag\":true,\"x\":1.0}");
  auto second=json::parse("{\"x\":1.0,\"flag\":true,\"size\":1}");
  check(canonical_mm_json(first)==canonical_mm_json(second),"mapping order changed identity");
  check(canonical_mm_json(json::parse("1"))!=canonical_mm_json(json::parse("1.0")),"integer collapsed into float");
  MultimodalDataItem item; item.set_hash(UINT64_MAX);
  item.feature={"float32",{1},{std::byte{0},std::byte{0},std::byte{0},std::byte{0}}}; item.offsets={{1,7}};
  const std::vector<std::int64_t> ids{1,2,2,2,2,2,2,2,3};
  auto padded=pad_mm_tokens(ids,std::span(&item,1));
  check(padded[0]==1 && padded.back()==3 && padded[1]==padded[5] && padded[1]>(1LL<<32),"wide padding pattern lost");
  const auto truncated=pad_mm_tokens(std::span(ids).first(4),std::span(&item,1));
  check(truncated.size()==4 && truncated[3]==padded[3],"truncated image padding changed");
  MultimodalProcessorOutput output{{item},ids,padded,2,1,3,std::vector<std::int64_t>(27),0};
  auto encoded=serialize_multimodal(output);
  check(deserialize_multimodal(encoded)==output,"CPU transport round trip changed output");
  auto scalar=output;scalar.mrope_positions.clear();scalar.validate();
  check(deserialize_multimodal(serialize_multimodal(scalar))==scalar,
        "scalar-position transport fabricated M-RoPE metadata");
  auto malformed_axes=scalar;malformed_axes.mrope_positions={0};
  bool malformed_rejected=false;
  try{malformed_axes.validate();}catch(const std::invalid_argument&){malformed_rejected=true;}
  check(malformed_rejected,"partial M-RoPE axes accepted");
  auto copy=deserialize_multimodal(encoded); output.mm_items.clear(); encoded.clear();
  check(copy.mm_items[0].feature.data.size()==4,"request cancellation freed receiver memory");
  copy.mm_items[0].feature.data.push_back(std::byte{0});
  bool failed=false; try { copy.validate(); } catch(const std::invalid_argument&) { failed=true; }
  check(failed,"malformed feature shape accepted");
  failed=false; try { (void)load_image_bytes("bad!base64"); } catch(const std::invalid_argument&) { failed=true; }
  check(failed,"invalid base64 accepted");
  const auto media=collect_chat_images(json::parse(R"([{"role":"user","content":[
    {"type":"image_url","image_url":{"url":"first","detail":"default"}},
    {"type":"text","text":"between"},{"type":"image_url","image_url":{"url":"second"}}]}])"));
  check(media.size()==2 && media[0].url=="first" && media[0].detail=="auto" && media[1].url=="second","chat image order/detail changed");
  check(collect_generate_images(json::parse(R"({"image_data":["first","second"]})")).size()==2,"generate image list changed");
  failed=false;try {collect_generate_images(json::parse(R"({"video_data":"video"})"));} catch(const std::invalid_argument&) {failed=true;}
  check(failed,"unqualified video request accepted");
  std::cout << "multimodal identity/transport ownership: pass\n";
}
} // namespace

int main(int argc,char** argv) {
  try {
    std::cout << std::unitbuf;
    if(argc==2 && std::string_view(argv[1])=="--self-test") { self_test(); return 0; }
    if(argc!=2 && argc!=3) throw std::invalid_argument("processor_probe CHECKPOINT [DEVICE] | --self-test");
    const auto device=argc==3?at::Device(argv[2]):at::Device(at::kCPU);
    qvac_grid::Tokenizer tokenizer(argv[1]);
    qvac_grid::QwenVLImageProcessor processor(qvac_grid::QwenVLProcessorConfig::load(argv[1]),device);
    for(std::string line;std::getline(std::cin,line);) {
      try {
        const auto request=qvac_grid::json::parse(line);
        const auto& object=request.object();
        auto get=[&](std::string_view key)->const qvac_grid::json::Value* {auto i=object.find(key);return i==object.end()?nullptr:&i->second;};
        const auto* op=get("op");
        if(op && op->string()=="fingerprint") {
          std::cout << "{\"fingerprint\":" << qvac_grid::json::quote_string(qvac_grid::qwen_vl_processor_fingerprint(argv[1],request.at("config"))) << "}\n";
          continue;
        }
        if(op && op->string()=="chat") {
          bool has_image=false;
          const auto messages=qvac_grid::http::parse_chat_messages(request.at("messages"),has_image);
          qvac_grid::ChatTemplateOptions options;
          if(const auto* v=get("enable_thinking")) options.enable_thinking=v->boolean();
          options.request_json = line;
          const auto adapter=qvac_grid::make_serving_model_adapter("Qwen3_5ForConditionalGeneration",argv[1]);
          const auto text=adapter->render_chat(messages,options);
          std::cout << "{\"text\":" << qvac_grid::json::quote_string(text) << ",\"ids\":" << list(tokenizer.encode(text)) << "}\n";
          continue;
        }
        if(op && op->string()=="identity") {
          auto key=qvac_grid::build_mm_artifact_key(request.at("digest").string(),"image",request.at("fingerprint").string(),request.at("kwargs"));
          auto h=std::stoull(request.at("hash").string());
          qvac_grid::MultimodalDataItem item;item.set_hash(h);
          std::cout << "{\"canonical\":" << qvac_grid::json::quote_string(qvac_grid::canonical_mm_json(request.at("kwargs")))
            << ",\"key\":" << qvac_grid::json::quote_string(key) << ",\"namespaced\":" << big_decimal(qvac_grid::resolve_mm_item_identity(h,key))
            << ",\"pad_values\":" << list(item.pad_values) << "}\n";
          continue;
        }
        if(op && op->string()=="request") {
          auto images=get("messages")?qvac_grid::collect_chat_images(*get("messages")):qvac_grid::collect_generate_images(request);
          std::cout << "{\"images\":[";
          bool comma=false;
          for(const auto& image:images) {
            if(comma) std::cout << ','; comma=true;
            std::cout << "{\"url\":" << qvac_grid::json::quote_string(image.url) << ",\"detail\":" << qvac_grid::json::quote_string(image.detail)
              << ",\"content_hash\":" << (image.content_hash?qvac_grid::json::quote_string(*image.content_hash):"null") << '}';
          }
          std::cout << "]}\n";continue;
        }
        qvac_grid::MediaPolicy policy;
        if(auto* p=get("max_mb")) policy.media_url_max_file_size_mb=p->integer();
        if(auto* p=get("domains")) for(const auto& d:p->array()) policy.allowed_media_domains.push_back(d.string());
        if(op && op->string()=="media") {
          const auto bytes=qvac_grid::load_image_bytes(request.at("image").string(),policy);
          const auto decoded=qvac_grid::decode_image_rgb(bytes).contiguous();
          std::cout << "{\"digest\":" << qvac_grid::json::quote_string(qvac_grid::mm_content_digest(bytes))
            << ",\"rgb_sha256\":" << qvac_grid::json::quote_string(qvac_grid::sha256_hex({static_cast<const char*>(decoded.const_data_ptr()),decoded.nbytes()}))
            << ",\"shape\":" << list(decoded.sizes()) << "}\n";
          continue;
        }
        std::vector<at::Tensor> images;
        if(op && op->string()=="pipeline") {
          qvac_grid::ServerArgs args; args.model_path=argv[1];
          args.mm_preprocess_cache_size_mb=64;
          if(const auto* size=get("cache_mb")) args.mm_preprocess_cache_size_mb=size->integer();
          if(const auto* kwargs=get("kwargs"))
            args.mm_process_config=qvac_grid::json::Value(qvac_grid::json::Value::Object{{"image",*kwargs}});
          auto adapter=qvac_grid::make_serving_model_adapter("Qwen3_5ForConditionalGeneration",argv[1]);
          auto pipeline=qvac_grid::make_qwen_vl_processor_on_device(args,device);
          check(static_cast<bool>(pipeline),"serving adapter did not select its processor");
          std::vector<qvac_grid::ImageData> sources;
          for(const auto& image:request.at("images").array()) sources.push_back(qvac_grid::ImageData{image.string()});
          auto ids=tokenizer.encode(request.at("prompt").string());
          auto first=pipeline->process(ids,sources);
          auto second=pipeline->process(ids,sources);
          first.finalize();second.finalize();
          check(first==second,"cached composition changed request output");
          if(args.mm_preprocess_cache_size_mb.value_or(0)>0)
            check(pipeline->cache_stats().hits>=sources.size(),"serving processor did not retain artifacts");
          else check(pipeline->cache_stats().entries==0,"disabled cache retained artifacts");
          pipeline->clear_preprocess_cache();
          check(pipeline->cache_stats().entries==0,"serving processor flush retained artifacts");
          std::cout << result_json(second) << '\n';continue;
        }
        for(const auto& image:request.at("images").array()) images.push_back(qvac_grid::decode_image_rgb(qvac_grid::load_image_bytes(image.string(),policy)));
        std::vector<std::uint32_t> ids;
        if(const auto* values=get("input_ids")) for(const auto& value:values->array()) ids.push_back(value.integer());
        else ids=tokenizer.encode(request.at("prompt").string());
        const auto* kwargs=get("kwargs");
        auto output=processor.process(ids,images,kwargs?kwargs->object():qvac_grid::json::Value::Object{});
        auto roundtrip=qvac_grid::deserialize_multimodal(qvac_grid::serialize_multimodal(output));
        check(roundtrip==output,"feature transport round trip changed output");
        std::cout << result_json(roundtrip) << '\n';
      } catch(const std::exception& error) {
        std::cout << "{\"error\":" << qvac_grid::json::quote_string(error.what()) << "}\n";
      }
    }
    return 0;
  } catch(const std::exception& error) {std::cerr << error.what() << '\n';return 1;}
}
