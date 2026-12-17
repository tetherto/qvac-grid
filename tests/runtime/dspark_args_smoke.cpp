#include "qvac_grid/entrypoints/server_args.h"
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <iostream>
#include <unistd.h>
using namespace qvac_grid;
int main() {
  const auto dir=std::filesystem::temp_directory_path()/("qvac-grid-dspark-args-"+std::to_string(getpid()));
  std::filesystem::create_directories(dir);
  struct Cleanup {std::filesystem::path p;~Cleanup(){std::filesystem::remove_all(p);}} cleanup{dir};
  std::ofstream(dir/"config.json") << R"({"model_type":"test","architectures":[],"max_position_embeddings":128,"dspark_block_size":5})";
  auto make=[&] {ServerArgs a;a.model_path=dir;a.speculative_algorithm="DSPARK";return a;};
  auto require=[](bool b){if(!b)throw std::runtime_error("DSpark args assertion");};
  auto a=make();resolve_server_args(a);require(a.speculative_num_draft_tokens==6 && a.speculative_num_steps==1 && a.speculative_eagle_topk==1);
  a=make();a.speculative_num_draft_tokens=10;a.speculative_draft_model_path=dir/".";resolve_server_args(a);require(a.speculative_num_draft_tokens==10);
  require(deserialize_server_args(serialize_server_args(a)).speculative_draft_model_path==a.speculative_draft_model_path);
  for(int bad=0;bad<3;++bad){auto b=make();if(bad==0)b.speculative_num_draft_tokens=1;if(bad==1)b.speculative_draft_model_path=dir/"other";if(bad==2){b.speculative_algorithm="none";b.speculative_draft_model_path=dir;}bool rejected=false;try{resolve_server_args(b);}catch(const std::invalid_argument&){rejected=true;}require(rejected);}
  a=make();a.speculative_algorithm="none";resolve_server_args(a);require(a.speculative_num_draft_tokens==0);
  std::cout << "DSpark default/override/path/wire/invalid args pass\n";
}
