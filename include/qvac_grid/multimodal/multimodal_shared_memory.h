#pragma once

#include "qvac_grid/multimodal/multimodal.h"
#include <cstring>
#include <functional>
#include <memory>
#include <vector>

namespace qvac_grid {
// Same-host CPU tensor handles. Each export has one reader per scheduler
// process, including rank zero. Its descriptor stays open until every rank has
// made a private mapping. Cancellation/failure and shutdown release unconsumed
// exports with this serving process group. Linux memfd avoids named SHM leaks
// and filesystem/cache placement policy.
class MultimodalSharedMemory {
 public:
  // Serving supplies the CPU tensor copy without making the envelope
  // library depend on LibTorch. Copies finish before handles are published.
  using Copy = std::function<void(void*, const void*, std::size_t)>;
  explicit MultimodalSharedMemory(Copy copy = std::memcpy);
  void share(MultimodalProcessorOutput& output, std::uint32_t readers);
  void collect();
  [[nodiscard]] std::size_t pending() const noexcept { return exports_.size(); }
  static MultimodalBuffer open(MultimodalBuffer::SharedHandle handle,
      std::size_t bytes);
 private:
  struct Region;
  Copy copy_;
  std::vector<std::shared_ptr<Region>> exports_;
};
} // namespace qvac_grid
