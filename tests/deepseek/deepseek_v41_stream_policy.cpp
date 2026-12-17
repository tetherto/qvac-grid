#include "qvac_grid/model_loader/kernel_manifest.h"
#include "qvac_grid/models/deepseek_v4/deepseek_v4_hyperconnection.h"
#include <fstream>
#include <sstream>
#include <iostream>
using namespace qvac_grid;
int main(int argc,char** argv) {
  try {
    if(argc<2)return 77;
    std::ifstream file(argv[1]);std::ostringstream text;text<<file.rdbuf();
    const auto pin=KernelManifest::runtime_sglang_commit();
    const auto policy=deepseek_parse_hc_stream_policy(text.str(),pin,true);
    if(argc>2 && std::string_view(argv[2])=="--probe") {
      std::int64_t rows;std::string mode;int enabled;
      while(std::cin>>enabled>>mode>>rows) {
        auto selected=enabled?policy:DeepseekHcStreamPolicy{};
        const auto value=mode=="decode"?ForwardMode::DECODE:mode=="verify"?ForwardMode::TARGET_VERIFY:
            mode=="draft"?ForwardMode::DRAFT_EXTEND_V2:mode=="idle"?ForwardMode::IDLE:ForwardMode::EXTEND;
        std::cout<<selected.allows(value,rows)<<'\n';
      }
      return 0;
    }
    if(!policy.enabled() || policy.allows(ForwardMode::EXTEND,1) ||
       policy.allows(ForwardMode::DECODE,0) || !policy.allows(ForwardMode::DECODE,64) ||
       policy.allows(ForwardMode::DECODE,65) || !policy.allows(ForwardMode::TARGET_VERIFY,1) ||
       !policy.allows(ForwardMode::TARGET_VERIFY,2) || !policy.allows(ForwardMode::TARGET_VERIFY,512) ||
       policy.allows(ForwardMode::TARGET_VERIFY,513) || DeepseekHcStreamPolicy{}.enabled() ||
       deepseek_parse_hc_stream_policy(text.str(),pin,false).enabled())
      throw std::runtime_error("HC policy default/backend/row boundary differs");
    int refused=0;
    try{(void)deepseek_parse_hc_stream_policy(text.str(),"other-pin",true);}catch(const std::exception&){++refused;}
    for(const auto invalid:{R"({"format_version":2,"upstream_commit":"x","backend":"unknown"})",
                            R"({"format_version":1})"})
      try{(void)deepseek_parse_hc_stream_policy(invalid,pin,true);}catch(const std::exception&){++refused;}
    if(refused!=3)throw std::runtime_error("invalid HC policy was accepted");
    std::cout<<"PASS HC default-unsupported/backend/rows and three policy refusals\n";
  }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}
