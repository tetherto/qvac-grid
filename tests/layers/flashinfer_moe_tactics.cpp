#include "qvac_grid/layers/moe/flashinfer_moe_tactics.h"

#include <iostream>

int main() {
  try {
    using qvac_grid::FlashinferMoeTactics;
    const auto data = qvac_grid::json::parse(R"({"flashinfer_moe":[
      {"op":"trtllm::fused_moe::gemm1","runner":"MoERunner","shapes":[[128],[4,256,64],[0],[4,128,64],[0]],"extras":["tp1"],"m_bucket":16,"tactic":7},
      {"op":"trtllm::fused_moe::gemm2","runner":"MoERunner","shapes":[[128],[4,256,64],[0],[4,128,64],[0]],"extras":["tp1"],"m_bucket":16,"tactic":12},
      {"op":"trtllm::fused_moe::gemm1","runner":"MoERunner","shapes":[[128],[4,256,64],[0],[4,128,64],[0]],"extras":["tp2"],"m_bucket":16,"tactic":8},
      {"op":"trtllm::fused_moe::gemm2","runner":"MoERunner","shapes":[[128],[4,256,64],[0],[4,128,64],[0]],"extras":["tp2"],"m_bucket":16,"tactic":13},
      {"op":"trtllm::fused_moe::gemm1","runner":"MoERunner","shapes":[[128],[8,256,64],[0],[8,128,64],[0]],"extras":["tp1"],"m_bucket":16,"tactic":9},
      {"op":"trtllm::fused_moe::gemm2","runner":"MoERunner","shapes":[[128],[8,256,64],[0],[8,128,64],[0]],"extras":["tp1"],"m_bucket":16,"tactic":14}
    ]})");
    FlashinferMoeTactics::Shapes shape{{128},{4,256,64},{0},{4,128,64},{0}};
    FlashinferMoeTactics first(data, shape, {"tp1"});
    FlashinferMoeTactics second(data, shape, {"tp2"});
    auto expect = [](auto actual, std::array<std::int64_t,2> wanted) {
      if (actual != wanted) throw std::runtime_error("wrong FlashInfer MoE tactic selection");
    };
    expect(first(10), {7,12});
    expect(first(16), {7,12});
    expect(first(17), {7,12});  // clamps to the tuning ceiling
    expect(first(8), {-1,-1});  // untuned bucket, not a nearest-smaller match
    expect(second(10), {8,13});
    shape[1][0] = shape[3][0] = 8;
    expect(FlashinferMoeTactics(data, shape, {"tp1"})(10), {9,14});
    expect(FlashinferMoeTactics(data, shape, {"other"})(10), {-1,-1});
    auto incomplete_rows = data.object().at("flashinfer_moe").array();
    incomplete_rows.pop_back();
    auto incomplete_root = data.object();
    incomplete_root["flashinfer_moe"] = qvac_grid::json::Value(std::move(incomplete_rows));
    const qvac_grid::json::Value incomplete(std::move(incomplete_root));
    bool rejected = false;
    try { FlashinferMoeTactics broken(incomplete, shape, {"tp1"}); }
    catch (const std::runtime_error&) { rejected = true; }
    if (!rejected) throw std::runtime_error("incomplete stage pair accepted");
    std::cout << "FlashInfer MoE shapes/options/buckets pass\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
