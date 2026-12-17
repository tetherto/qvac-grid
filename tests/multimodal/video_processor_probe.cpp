#include "qvac_grid/multimodal/video_processor.h"
#include "qvac_grid/models/qwen3_vl/qwen_vl_video_processor.h"
#include "qvac_grid/common/sha256.h"
#include <ATen/Parallel.h>
#include <fstream>
#include <iomanip>
#include <iostream>

using namespace qvac_grid;
namespace {
std::string read(const std::string& path) {
  std::ifstream file(path,std::ios::binary);
  if(!file) throw std::invalid_argument("missing fixture: "+path);
  return {std::istreambuf_iterator<char>(file),{}};
}
void array(const auto& values) {
  std::cout << '[';bool comma=false;
  for(auto value:values) {std::cout << (comma?",":"") << value;comma=true;}
  std::cout << ']';
}
std::string digest(at::Tensor value) {
  value=value.to(at::kCPU).contiguous();
  return sha256_hex({static_cast<const char*>(value.const_data_ptr()),value.nbytes()});
}
VideoProcessorConfig config(const json::Value& c) {
  std::vector<float> mean,std;
  for(const auto& x:c.at("mean").array()) mean.push_back(x.number());
  for(const auto& x:c.at("std").array()) std.push_back(x.number());
  return {c.at("patch_size").integer(),c.at("temporal_patch_size").integer(),c.at("merge_size").integer(),
    c.at("do_resize").boolean(),c.at("do_rescale").boolean(),c.at("do_normalize").boolean(),
    c.at("resample").integer(),c.at("rescale_factor").number(),std::move(mean),std::move(std)};
}
} // namespace
int main(int argc,char** argv) {
  try {
    std::cout << std::unitbuf << std::setprecision(17);
    at::set_num_threads(1);
    if(argc==2) {
      const auto m=json::parse(read(argv[1]));
      load_video_decoder_libraries({m.at("core").string(),m.at("custom_ops").string(),
        m.at("core_sha256").string(),m.at("custom_ops_sha256").string()});
    }
    for(std::string line;std::getline(std::cin,line);) {
      try {
        const auto request=json::parse(line);
        const auto c=config(request.at("config"));
        auto policy=[&](std::int64_t n,std::int64_t h,std::int64_t w) {
          return qwen_vl_video_smart_resize(n,h,w,c,request.at("min_pixels").integer(),
            request.at("max_pixels").integer(),request.at("cap").boolean(),request.at("max_video_tokens").integer());
        };
        if(request.at("op").string()=="resize") {
          auto [h,w]=policy(request.at("frames").integer(),request.at("height").integer(),request.at("width").integer());
          std::cout << "{\"height\":" << h << ",\"width\":" << w << "}\n";continue;
        }
        PreprocessedVideo video;
        if(request.at("op").string()=="decode") {
          VideoDecoder decoder(read(request.at("path").string()));
          video=preprocess_video(decoder,qwen_vl_video_preprocess_options(decoder.metadata(),request.at("options").object()));
        } else {
          const auto n=request.at("frames").integer(),h=request.at("height").integer(),w=request.at("width").integer();
          video.frames=at::arange(n*3*h*w,at::kLong).remainder(256).to(at::kByte).reshape({n,3,h,w});
          for(const auto& i:request.at("indices").array()) video.frames_indices.push_back(i.integer());
          video.fps=request.at("fps").number();video.duration=100/video.fps;video.total_num_frames=100;
        }
        const auto before=digest(video.frames);
        int checks=0;
        auto cancelled=[&] {return request.object().contains("cancel") && ++checks>=request.at("cancel").integer();};
        auto output=VideoProcessor(c).preprocess(video,policy,cancelled);
        if(before!=digest(video.frames)) throw std::logic_error("processor mutated source video");
        std::cout << "{\"shape\":";array(output.pixel_values_videos.sizes());
        std::cout << ",\"dtype\":" << json::quote_string(output.pixel_values_videos.scalar_type()==at::kByte?"uint8":"float32");
        std::cout << ",\"sha256\":" << json::quote_string(digest(output.pixel_values_videos)) << ",\"grid\":";array(output.video_grid_thw);
        std::cout << ",\"timestamps\":";array(output.timestamps);
        std::cout << ",\"preprocess_shape\":";array(video.frames.sizes());
        std::cout << ",\"preprocess_sha256\":" << json::quote_string(before) << ",\"indices\":";array(video.frames_indices);
        std::cout << ",\"fps\":" << video.fps << ",\"duration\":" << video.duration
          << ",\"total_num_frames\":" << video.total_num_frames << "}\n";
      } catch(const std::exception& error) {
        std::cout << "{\"error\":" << json::quote_string(error.what()) << "}\n";
      }
    }
    return 0;
  } catch(const std::exception& e) {std::cerr << e.what() << '\n';return 1;}
}
