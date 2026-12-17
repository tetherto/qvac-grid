#include "qvac_grid/multimodal/video_decoder.h"
#include "qvac_grid/models/qwen3_vl/qwen_vl_video_sampling.h"
#include "qvac_grid/utils/json.h"
#include "qvac_grid/common/sha256.h"
#include <fstream>
#include <iomanip>
#include <iostream>

using namespace qvac_grid;
namespace {
std::string read(const std::string& path) {
  std::ifstream input(path,std::ios::binary);
  if(!input) throw std::invalid_argument("cannot read fixture: "+path);
  return {std::istreambuf_iterator<char>(input),{}};
}
template<class F> void rejects(F f) {
  try { f(); } catch(const std::exception&) { return; }
  throw std::runtime_error("invalid video operation was accepted");
}
void array(std::span<const std::int64_t> values) {
  std::cout << '[';
  for(std::size_t i=0;i<values.size();++i) std::cout << (i?",":"") << values[i];
  std::cout << ']';
}
void doubles(at::Tensor values) {
  values=values.to(at::kCPU).to(at::kDouble).contiguous();
  std::cout << '[';
  for(std::int64_t i=0;i<values.numel();++i) std::cout << (i?",":"") << values.const_data_ptr<double>()[i];
  std::cout << ']';
}
}
int main(int argc,char** argv) {
  try {
    std::cout << std::setprecision(17) << std::unitbuf;
    rejects([] {VideoDecoder("unavailable");});
    rejects([] {video_frame_indices(0,1);});
    rejects([] {video_frame_indices(2,3);});
    rejects([] {qwen_vl_smart_nframes({},1,25);});
    if(argc==2) {
      const auto m=json::parse(read(argv[1]));
      VideoDecoderLibraries libraries{m.at("core").string(),m.at("custom_ops").string(),
        m.at("core_sha256").string(),m.at("custom_ops_sha256").string()};
      auto invalid=libraries;invalid.core_sha256=std::string(64,'0');
      rejects([&] {load_video_decoder_libraries(invalid);});
      load_video_decoder_libraries(libraries);
      load_video_decoder_libraries(libraries); // idempotent startup.
    }
    for(std::string line;std::getline(std::cin,line);) {
      try {
        const auto request=json::parse(line);
        const auto op=request.at("op").string();
        if(op=="qwen") {
          const auto total=request.at("total").integer();
          const auto count=qwen_vl_smart_nframes(request.at("options").object(),total,request.at("fps").number());
          std::cout << "{\"count\":" << count << ",\"indices\":";
          array(video_frame_indices(total,count));std::cout << "}\n";
        } else if(op=="sample") {
          std::cout << "{\"indices\":";
          array(sample_video_frames(request.at("total").integer(),request.at("fps").number(),
              request.at("desired").number(),request.at("maximum").integer()));
          std::cout << "}\n";
        } else if(op=="decode") {
          auto bytes=read(request.at("path").string());
          VideoDecoder decoder(bytes);
          // Constructor owns its encoded bytes independently of the caller.
          bytes.assign(bytes.size(),'x');bytes.clear();bytes.shrink_to_fit();
          std::vector<std::int64_t> indices;
          for(const auto& i:request.at("indices").array()) indices.push_back(i.integer());
          if(request.object().contains("cancel")) {
            const auto when=request.at("cancel").integer();int checks=0;
            (void)decoder.get_frames_at(indices,[&] {return ++checks>=when;});
            throw std::runtime_error("cancelled video decode succeeded");
          }
          auto frames=decoder.get_frames_at(indices);
          auto data=frames.data.to(at::kCPU).contiguous();
          const auto& m=decoder.metadata();
          std::cout << "{\"total\":" << m.total_frames << ",\"height\":" << m.height << ",\"width\":" << m.width
            << ",\"fps\":" << m.average_fps << ",\"duration\":" << m.duration_seconds << ",\"shape\":";
          array(data.sizes());
          std::cout << ",\"sha256\":" << json::quote_string(sha256_hex(std::string_view(static_cast<const char*>(data.const_data_ptr()),data.nbytes())))
            << ",\"pts\":";doubles(frames.pts_seconds);
          std::cout << ",\"durations\":";doubles(frames.duration_seconds);
          std::cout << "}\n";
        } else throw std::invalid_argument("unknown probe operation");
      } catch(const std::exception& error) {
        std::cout << "{\"error\":" << json::quote_string(error.what()) << "}\n";
      }
    }
    return 0;
  } catch(const std::exception& error) {std::cerr << error.what() << '\n';return 1;}
}
