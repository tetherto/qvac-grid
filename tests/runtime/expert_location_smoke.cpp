#include "qvac_grid/eplb/expert_location.h"
#include <iostream>
#include <stdexcept>
using namespace qvac_grid;
int main() {
  try {
    auto trivial = ExpertLocationMetadata::init_trivial({2, 4, 2}, at::kCPU);
    if (trivial.logical_to_all_physical_map.sizes() != at::IntArrayRef{2,4,4} ||
        !trivial.logical_to_all_physical_map.select(2,0).eq(trivial.physical_to_logical_map).all().item<bool>() ||
        !trivial.logical_to_all_physical_map.slice(2,1).eq(-1).all().item<bool>() ||
        !trivial.logical_to_all_physical_map_num_valid.eq(1).all().item<bool>())
      throw std::runtime_error("trivial expert map/inverse differs");
    auto mapping = at::tensor({2,0,2,1,1,1,0,2}, at::kLong).view({2,4});
    auto repeated = ExpertLocationMetadata::init_by_mapping(mapping,3,2,at::kCPU);
    auto expected = at::tensor({1,-1,-1,-1,3,-1,-1,-1,0,2,-1,-1,
        2,-1,-1,-1,0,1,-1,-1,3,-1,-1,-1}, at::kLong).view({2,3,4});
    if (!at::equal(repeated.logical_to_all_physical_map,expected) ||
        !at::equal(repeated.logical_to_all_physical_map_num_valid,
          at::tensor({1,1,2,1,2,1},at::kLong).view({2,3})))
      throw std::runtime_error("replicated expert inverse/count differs");
    bool rejected = false;
    try { ExpertLocationMetadata::init_by_mapping(mapping,2,2,at::kCPU); }
    catch (const std::invalid_argument&) { rejected=true; }
    if (!rejected) throw std::runtime_error("invalid logical expert accepted");
    rejected=false;
    try { ExpertLocationMetadata::init_trivial({2,4,3}, at::kCPU); }
    catch (const std::invalid_argument&) { rejected=true; }
    if (!rejected) throw std::runtime_error("invalid EP partition accepted");
    std::cout << "expert location maps, replicas, counts and rejection pass\n";
  } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
