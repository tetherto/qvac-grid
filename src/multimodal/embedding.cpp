#include "qvac_grid/multimodal/multimodal_embedding.h"
#include <algorithm>
#include <cstring>
#include <limits>

namespace qvac_grid {
std::vector<std::int64_t> multimodal_mrope_slice(
    const MultimodalProcessorOutput* mm, std::int64_t begin, std::int64_t count) {
  if (begin<0 || count<0 || begin>std::numeric_limits<std::int64_t>::max()-count)
    throw std::invalid_argument("invalid multimodal position slice");
  if (mm) mm->validate();
  const auto length=mm ? static_cast<std::int64_t>(mm->input_ids.size()) : 0;
  std::vector<std::int64_t> result;
  for (std::int64_t axis=0; axis<3; ++axis)
    for (auto pos=begin; pos<begin+count; ++pos)
      result.push_back(mm && !mm->mrope_positions.empty() && pos<length
          ? mm->mrope_positions[axis*length+pos]
          : pos+(mm ? mm->mrope_position_delta : 0));
  return result;
}
at::Tensor multimodal_tensor(const MultimodalTensor& value, const at::Device& device,
    std::optional<at::ScalarType> dtype) {
  value.validate();
  const auto type=value.dtype=="float64" ? at::kDouble : value.dtype=="int64" ? at::kLong : value.dtype=="float32" ? at::kFloat :
      value.dtype=="bfloat16" ? at::kBFloat16 : value.dtype=="float16" ? at::kHalf :
      value.dtype=="int32" ? at::kInt : at::kByte;
  auto tensor=at::empty(value.shape,at::TensorOptions().dtype(type));
  std::memcpy(tensor.data_ptr(),value.data.data(),value.data.size());
  return tensor.to(device,dtype.value_or(type));
}
MultimodalEmbedding::MultimodalEmbedding(std::size_t bytes):capacity_(bytes) {}
void MultimodalEmbedding::clear() { cache_.clear(); lru_.clear(); bytes_=0; }
void MultimodalEmbedding::put(std::string key,at::Tensor value) {
  const auto bytes=value.nbytes();
  if (bytes>capacity_ || !capacity_) return;
  while (bytes_>capacity_-bytes && !lru_.empty()) {
    const auto last=lru_.back();bytes_-=cache_.at(last).value.nbytes();cache_.erase(last);lru_.pop_back();
  }
  lru_.push_front(key);bytes_+=bytes;cache_.emplace(key,Entry{std::move(value),lru_.begin()});
}
void MultimodalEmbedding::prepare(ForwardBatch& batch,const MultimodalEmbeddingHooks& hooks) {
  if (batch.mm_inputs.empty() || is_decode(batch.forward_mode)) return;
  if (batch.forward_mode!=ForwardMode::EXTEND && !(hooks.mixed && batch.forward_mode==ForwardMode::MIXED))
    throw std::invalid_argument("multimodal embedding supports ordinary image EXTEND only; image speculation is unsupported");
  if (hooks.vocab_size<=0 || !hooks.embed_tokens || !hooks.encode_images || !batch.extend_prefix_lens_cpu ||
      !batch.extend_seq_lens_cpu || batch.mm_inputs.size()!=static_cast<std::size_t>(batch.batch_size))
    throw std::invalid_argument("multimodal embedding requires model hooks and complete per-request extend metadata");
  struct Placement { const MultimodalDataItem* item; std::int64_t target, source, count; };
  std::vector<Placement> placements;
  std::vector<const MultimodalDataItem*> missing;
  std::unordered_map<std::string,at::Tensor> values;
  std::int64_t offset=0;
  for (std::size_t row=0; row<batch.mm_inputs.size(); ++row) {
    const auto begin=(*batch.extend_prefix_lens_cpu)[row],count=(*batch.extend_seq_lens_cpu)[row];
    if (const auto& mm=batch.mm_inputs[row]) {
      mm->validate();
      for (const auto& item:mm->mm_items) {
        if (!item.has_pad_values()) throw std::invalid_argument("multimodal embedding requires scheduler-resolved feature identities");
        if (item.modality!="image" && item.modality!="video") throw std::invalid_argument("multimodal embedding supports image/video items only");
        std::int64_t source=0;
        for (const auto& span:item.offsets) {
          const auto lo=std::max<std::int64_t>(begin,span[0]);
          const auto hi=std::min<std::int64_t>(begin+count,span[1]+1);
          if (hi>lo) placements.push_back({&item,offset+lo-begin,source+lo-span[0],hi-lo});
          source+=span[1]-span[0]+1;
        }
      }
    }
    offset+=count;
  }
  if (placements.empty()) return;
  for (const auto& p:placements) {
    const auto key=p.item->cache_key();
    if (values.contains(key)) continue;
    if (auto found=cache_.find(key); found!=cache_.end()) {
      ++hits_;lru_.splice(lru_.begin(),lru_,found->second.lru);
      values.emplace(key,found->second.value);
    } else {
      ++misses_;missing.push_back(p.item);values.emplace(key,at::Tensor{});
    }
  }
  if (!missing.empty()) {
    auto encoded=hooks.encode_images(missing);
    if (encoded.size()!=missing.size()) throw std::invalid_argument("image encoder output count differs from input items");
    for (std::size_t i=0; i<encoded.size(); ++i) {
      if (!encoded[i].defined() || encoded[i].dim()!=2 || encoded[i].device()!=batch.device)
        throw std::invalid_argument("image encoder must return device-owned [tokens, hidden] tensors");
      const auto key=missing[i]->cache_key();
      values.at(key)=encoded[i];put(key,encoded[i]);
    }
  }
  // Hashed padding IDs are clamped into the vocabulary before the embedding;
  // image rows are overwritten below after the model's normal TP reduction.
  batch.input_embeds=hooks.embed_tokens(batch.input_ids.clamp(0,hooks.vocab_size-1));
  if (batch.input_embeds.dim()!=2 || batch.input_embeds.size(0)!=batch.input_ids.numel())
    throw std::invalid_argument("text embedding must return [input_tokens, hidden]");
  for (const auto& p:placements) {
    const auto& value=values.at(p.item->cache_key());
    if (value.size(1)!=batch.input_embeds.size(1) || value.scalar_type()!=batch.input_embeds.scalar_type() ||
        p.source+p.count>value.size(0)) throw std::invalid_argument("image embeddings do not cover placeholder offsets/hidden dtype");
    batch.input_embeds.narrow(0,p.target,p.count).copy_(value.narrow(0,p.source,p.count));
  }
}
} // namespace qvac_grid
