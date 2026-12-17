#include "qvac_grid/models/deepseek_v41/deepseek_v41_multimodal.h"
#include <cstring>
namespace qvac_grid {
namespace {
// The multimodal pad shift: wire protocol, not model geometry.
constexpr std::int64_t pad_shift=1000000;
}
bool bypass_deepseek_v41_image_prefill(ForwardMode mode) {
  return is_decode_or_idle(mode) || is_target_verify(mode);
}
at::Tensor deepseek_v41_model_input_ids(const at::Tensor& ids,std::int64_t image_token_id,ForwardMode mode) {
  return bypass_deepseek_v41_image_prefill(mode)?ids:deepseek_v41_language_ids(ids,image_token_id);
}
at::Tensor deepseek_v41_language_ids(const at::Tensor& ids,std::int64_t image_token_id) {
  if(!ids.defined())return {};
  if(image_token_id<0 || (ids.scalar_type()!=at::kInt && ids.scalar_type()!=at::kLong))
    throw std::invalid_argument("V4.1 multimodal IDs must be integer token IDs");
  return ids.masked_fill(ids>=pad_shift,image_token_id);
}
std::vector<std::int64_t> deepseek_v41_language_ids(
    const std::vector<std::int64_t>& ids,std::int64_t image_token_id) {
  if(image_token_id<0)throw std::invalid_argument("invalid V4.1 image token ID");
  auto out=ids;for(auto& id:out)if(id>=pad_shift)id=image_token_id;return out;
}
std::pair<std::int64_t,std::int64_t> deepseek_v41_vision_grid(const MultimodalDataItem& item) {
  auto scalar=[&](const char* key) {
    const auto& value=item.model_specific_data.at(key);value.validate();
    if(value.dtype!="int64" || value.data.size()!=sizeof(std::int64_t))
      throw std::invalid_argument("V4.1 vision grid requires int64 scalars");
    std::int64_t out;std::memcpy(&out,value.data.data(),sizeof(out));return out;
  };
  auto h=scalar("n_vit_h"),w=scalar("n_vit_w");
  if(h<=0 || w<=0)throw std::invalid_argument("V4.1 vision grid must be positive");return {h,w};
}
} // namespace qvac_grid
