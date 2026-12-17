#include "qvac_grid/layers/rotary_embedding.h"
#include <iostream>
#include <stdexcept>

using namespace qvac_grid;
namespace {
void check(bool ok, const char* message) { if (!ok) throw std::runtime_error(message); }
}
int main() {
  try {
    RotaryEmbedding rope({.head_size=64,.rotary_dim=32,.max_position=8192});
    check(rope.omitted_resident_bytes(4096)==0,"resident RoPE extent covers short contexts");
    check(rope.omitted_resident_bytes(16384)==1081344,"omitted RoPE rows use actual width/dtype");
    check(rope.omitted_resident_bytes(16384,3,4)==1097728,"speculative RoPE expansion aligns like the pin");
    std::cout << "PASS shared upstream storage accounting\n";
  } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
