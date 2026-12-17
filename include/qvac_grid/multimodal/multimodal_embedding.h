#pragma once

#include "qvac_grid/model_executor/forward_batch.h"
#include "qvac_grid/multimodal/multimodal.h"
#include <functional>
#include <list>
#include <unordered_map>

namespace qvac_grid {
// Model callbacks borrow the resident tower, embedding and TP reduction.
// encode_images returns one full [image_tokens, hidden] tensor per item,
// in input order. Shared code owns cache selection and chunk placement only.
struct MultimodalEmbeddingHooks {
  std::int64_t vocab_size = 0;
  std::function<at::Tensor(const at::Tensor&)> embed_tokens;
  std::function<std::vector<at::Tensor>(std::span<const MultimodalDataItem* const>)> encode_images;
  // The model also merges MIXED batches (prefill chunks beside one-token
  // decode rows, whose media rows were all placed by earlier extends).
  bool mixed = false;
};

class MultimodalEmbedding {
 public:
  explicit MultimodalEmbedding(std::size_t cache_bytes);
  void prepare(ForwardBatch&, const MultimodalEmbeddingHooks&);
  void clear();
  std::size_t cache_bytes() const noexcept { return bytes_; }
  std::uint64_t hits() const noexcept { return hits_; }
  std::uint64_t misses() const noexcept { return misses_; }
 private:
  struct Entry { at::Tensor value; std::list<std::string>::iterator lru; };
  void put(std::string, at::Tensor);
  std::size_t capacity_, bytes_ = 0;
  std::uint64_t hits_ = 0, misses_ = 0;
  std::list<std::string> lru_;
  std::unordered_map<std::string,Entry> cache_;
};

// Scalar positions are always retained. A model selects this [3,T] tensor
// only when its configuration uses M-RoPE. Generated/retracted tokens extend
// from the processor's delta without mutating its prompt positions.
std::vector<std::int64_t> multimodal_mrope_slice(
    const MultimodalProcessorOutput*, std::int64_t begin, std::int64_t count);
at::Tensor multimodal_tensor(const MultimodalTensor&, const at::Device&,
    std::optional<at::ScalarType> dtype = std::nullopt);
} // namespace qvac_grid
