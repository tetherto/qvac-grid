#include "qvac_grid/speculative/eagle_utils.h"
#include <iostream>
#include <stdexcept>

int main() {
  try {
    // Three requests, including a one-token chunk. Each tail must come from
    // its own next-token embedding, never the following request's image row.
    const auto source=at::arange(12,at::kFloat).reshape({6,2});
    const auto saved=source.clone();
    const auto tails=at::tensor({100.f,101.f,200.f,201.f,300.f,301.f}).reshape({3,2});
    const auto actual=qvac_grid::eagle_rotate_embeddings(source,{3,1,2},tails);
    const auto expected=at::tensor({2.f,3.f,4.f,5.f,100.f,101.f,200.f,201.f,10.f,11.f,300.f,301.f}).reshape({6,2});
    if (!at::equal(actual,expected) || !at::equal(source,saved))
      throw std::runtime_error("packed image embedding rotation or source ownership differs");
    for (const auto& lengths:std::vector<std::vector<std::int64_t>>{{3,0,3},{3,1,1},{3,1,3}}) {
      bool rejected=false;
      try { (void)qvac_grid::eagle_rotate_embeddings(source,lengths,tails); }
      catch (const std::invalid_argument&) { rejected=true; }
      if (!rejected) throw std::runtime_error("invalid request lengths accepted");
    }
    std::cout << "EAGLE image embedding rotation passed\n";
    return 0;
  } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
