#include "qvac_grid/layers/engram_config.h"
#include "qvac_grid/entrypoints/server_args.h"
#include <iostream>
#include <stdexcept>
#include <string>
#include <tuple>
using namespace qvac_grid;
int main() {
  try {
    const auto check=[](bool b){if(!b)throw std::runtime_error("Engram config mismatch");};
    const auto defaults=EngramConfig::from_json({});
    check(defaults.placement=="gpu" && defaults.replication=="none" && defaults.lookup=="auto");
    check(defaults.resolve(8,true).lookup=="peer_read");
    check(defaults.resolve(8,false).lookup=="all_reduce");
    check(defaults.resolve(1,true).lookup=="all_reduce");
    check(EngramConfig::from_json(json::parse(R"({"lookup":"peer_read"})")).resolve(8,false).lookup=="peer_read");
    const auto host=EngramConfig::from_json(json::parse(R"({"placement":"cpu"})"));
    check(host.resolve(8,true).placement=="cpu" && host.resolve(8,true).lookup=="all_reduce");
    check(EngramConfig::from_json(json::parse(R"({"lookup":"collective"})")).lookup=="auto");
    // resolve_engram_config under attention DP (columns = heads * (n - 1)):
    // peer reads still win inside an NVLink domain; attn_dp == tp with whole
    // columns per rank selects all_to_all; any other DP layout keeps the
    // all_reduce lookup (the DP global-buffer path).
    check(defaults.resolve(8,true,8,16).lookup=="peer_read");
    check(host.resolve(8,true,2,16).lookup=="all_reduce");
    check(host.resolve(8,true,4,16).lookup=="all_reduce");
    check(host.resolve(8,true,8,12).lookup=="all_reduce");
    check(defaults.resolve(8,false,8,0).lookup=="all_reduce");
    check(host.resolve(8,true,8,16).lookup=="all_to_all");
    check(defaults.resolve(8,false,8,16).lookup=="all_to_all");
    // Explicit exchange lookups (DeepSeek V4 defaults): DP attention only;
    // all_to_all needs whole columns per TP rank.
    const auto exchange=[](const char* lookup){
      return EngramConfig::from_json(json::parse(std::string(R"({"placement":"cpu","lookup":")")+lookup+"\"}"));};
    check(exchange("all_to_all").resolve(8,true,4,16).lookup=="all_to_all");
    check(exchange("reduce_scatter").resolve(8,true,8,12).lookup=="reduce_scatter");
    for(const auto& [lookup,dp,columns]:{std::tuple{"all_to_all",1,16},std::tuple{"reduce_scatter",1,16},
                                         std::tuple{"all_to_all",8,12}}) {
      bool rejected=false;try{(void)exchange(lookup).resolve(8,true,dp,columns);}
      catch(const std::invalid_argument&){rejected=true;}
      check(rejected);
    }
    {
      bool rejected=false;try{(void)host.resolve(8,true,3,16);}catch(const std::invalid_argument&){rejected=true;}
      check(rejected);
    }
    for(const auto* invalid:{R"({"placement":"disk"})",R"({"lookup":"peer_read","placement":"cpu"})",
        R"({"replication":"per_node"})",R"({"unknown":"gpu"})",R"({"lookup":"scatter"})"}) {
      bool rejected=false;try{(void)EngramConfig::from_json(json::parse(invalid));}catch(const std::invalid_argument&){rejected=true;}
      check(rejected);
    }
    ServerArgs args;args.engram_config=host.to_json();
    check(EngramConfig::from_json(deserialize_server_args(serialize_server_args(args)).engram_config).placement=="cpu");
    // --[no-]enable-decoder-swa-bounded-replay crosses the rank wire tri-state.
    check(!deserialize_server_args(serialize_server_args(args)).enable_decoder_swa_bounded_replay);
    for(const bool value:{true,false}) {
      args.enable_decoder_swa_bounded_replay=value;
      check(deserialize_server_args(serialize_server_args(args)).enable_decoder_swa_bounded_replay==value);
    }
    std::cout<<"Engram GPU defaults, topology/DP resolution, host override, rejection and wire round trips pass\n";
  } catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}
