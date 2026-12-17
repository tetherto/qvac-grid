#include "qvac_grid/models/deepseek_v41/deepseek_v41_late_layer.h"
#include <iostream>
#include <string_view>
using namespace qvac_grid;
int main(int argc,char** argv) {
  try {
    if(argc>1 && std::string_view(argv[1])=="--probe") {
      int full,dspark,logprobs;std::size_t count;
      while(std::cin>>full>>dspark>>logprobs>>count) {
        std::vector<std::int64_t> lengths(count);for(auto& n:lengths)std::cin>>n;
        std::optional<std::vector<std::int64_t>> starts;
        if(logprobs){starts.emplace(count);for(auto& n:*starts)std::cin>>n;}
        const auto whole=deepseek_v41_late_layer_whole_extend(lengths,full,dspark,starts);
        for(bool value:whole)std::cout<<value<<' ';std::cout<<'|';
        for(auto n:deepseek_v41_late_layer_layout(lengths,lengths,128,whole).lengths)std::cout<<n<<' ';
        std::cout<<'\n';
      }
      return 0;
    }
    const auto check = [](bool condition) {
      if (!condition) throw std::runtime_error("V4.1 late-layer layout mismatch");
    };
    auto tail = deepseek_v41_late_layer_layout({7, 15, 20}, {7, 3, 6}, 4);
    check(tail.lengths == std::vector<std::int64_t>({4, 3, 4}));
    check(tail.rows == std::vector<std::int64_t>({3,4,5,6,7,8,9,12,13,14,15}));
    check(tail.floors == std::vector<std::int64_t>({3,3,3,3,11,11,11,16,16,16,16}));
    auto whole = deepseek_v41_late_layer_layout({7,15,20}, {7,3,6}, 4, {true,false,true});
    check(whole.lengths == std::vector<std::int64_t>({7,3,6}));
    check(whole.rows == std::vector<std::int64_t>({0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15}));
    check(whole.floors == std::vector<std::int64_t>({0,0,0,0,0,0,0,11,11,11,10,10,10,10,10,10}));
    auto small = deepseek_v41_late_layer_layout({3}, {3}, 4);
    check(small.rows == std::vector<std::int64_t>({0,1,2}) &&
          small.floors == std::vector<std::int64_t>({0,0,0}));
    auto dspark=deepseek_v41_late_layer_whole_extend({2048},true,true);
    check(dspark.empty() && deepseek_v41_late_layer_layout({4096},{2048},128,dspark).lengths==std::vector<std::int64_t>{128});
    check(deepseek_v41_late_layer_whole_extend({2048},true,false)==std::vector<bool>{true});
    check(deepseek_v41_late_layer_whole_extend({2048,256},true,true,std::vector<std::int64_t>{0,256})==std::vector<bool>({true,false}));
    for (const auto& invalid : std::vector<std::vector<std::int64_t>>{{}, {0}, {4,3}}) {
      bool rejected = false;
      try { (void)deepseek_v41_late_layer_layout({3}, invalid, 4); }
      catch (const std::invalid_argument&) { rejected = true; }
      check(rejected);
    }
    std::cout << "V4.1 mixed/chunked tail, whole-extend readers and invalid extents pass\n";
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n'; return 1;
  }
}
