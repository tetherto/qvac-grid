#include "qvac_grid/multimodal/image_media.h"
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sys/stat.h>

using namespace qvac_grid;
namespace {
void check(bool ok) { if(!ok) throw std::runtime_error("image source regression"); }
template<class F> void rejected(F&& f) {
  try { f(); } catch(const std::invalid_argument& e) {
    check(std::string_view(e.what())=="image URLs are not supported; send the image inline as base64 data");
    return;
  }
  throw std::runtime_error("image URL accepted");
}
}
int main(int argc,char** argv) {
  try {
    for(const auto* source : {"http://example.invalid/a.png", "https://example.invalid/a",
                              "HTTP://example.invalid/a", "https://", "http://127.0.0.1:1/"}) {
      rejected([&] { load_image_bytes(source); });
      const auto value=json::quote_string(source);
      rejected([&] { collect_generate_images(json::parse("{\"image_data\":"+value+"}")); });
      rejected([&] { collect_generate_images(json::parse("{\"image_data\":[{\"url\":"+value+"}]}")); });
      rejected([&] { collect_generate_images(json::parse("{\"image_data\":{\"image\":"+value+"}}")); });
      rejected([&] { collect_chat_images(json::parse("[{\"role\":\"user\",\"content\":[{\"type\":\"image_url\",\"image_url\":{\"url\":"+value+"}}]}]")); });
    }
    check(load_image_bytes("YWJj")=="abc");
    check(load_image_bytes("data:image/png;base64,YWJj")=="abc");
    check(argc==2);
    const auto path=std::filesystem::absolute(std::filesystem::path(argv[1])/"image source #%.png");
    struct Cleanup { std::filesystem::path path; ~Cleanup() { std::filesystem::remove(path); } } cleanup{path};
    { std::ofstream out(path,std::ios::binary);out<<"abc";check(bool(out)); }
    check(load_image_bytes(path.string())=="abc");
    std::string escaped;
    for(char c:path.string()) {
      if(c==' ') escaped+="%20"; else if(c=='#') escaped+="%23";
      else if(c=='%') escaped+="%25"; else escaped+=c;
    }
    check(load_image_bytes("file://"+escaped)=="abc");
    check(load_image_bytes("file://localhost"+escaped+"?ignored#ignored")=="abc");
    check(load_image_bytes("/w==")==std::string(1,static_cast<char>(255)));
    auto invalid=[&](auto&& fn) {
      bool failed=false;try {fn();} catch(const std::invalid_argument&) {failed=true;}
      check(failed);
    };
    MediaPolicy policy;policy.media_url_max_file_size_mb=1;
    std::filesystem::resize_file(path,1024*1024+1);
    invalid([&] {load_image_bytes(path.string(),policy);});
    policy.media_url_max_file_size_mb=0;
    check(load_image_bytes(path.string(),policy).size()==1024*1024+1);
    invalid([&] {load_image_bytes("file://"+std::filesystem::absolute(argv[1]).string());});
    std::filesystem::remove(path);
    check(mkfifo(path.c_str(),0600)==0);
    invalid([&] {load_image_bytes(path.string());});
    std::cout<<"image URL refusal and inline/local sources: pass\n";
    return 0;
  } catch(const std::exception& e) { std::cerr<<e.what()<<'\n';return 1; }
}
