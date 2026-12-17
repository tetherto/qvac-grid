#include "qvac_grid/layers/aux_hidden_states.h"
#include <stdexcept>

namespace qvac_grid {
void AuxHiddenStateList::capture(const at::Tensor& hidden, bool owned) {
  values.push_back(owned ? hidden : hidden.clone());
}
AuxHiddenStatePacker::AuxHiddenStatePacker(std::int64_t n, at::Tensor out)
    : num_captures_(n), buffer_(std::move(out)) {}
at::Tensor AuxHiddenStatePacker::slot(const at::Tensor& like) {
  if (!feature_size_) {
    feature_size_ = like.size(-1);
    auto shape = like.sizes().vec();
    shape.back() *= num_captures_;
    if (!buffer_.defined()) buffer_ = at::empty(shape, like.options());
    else if (buffer_.sizes() != at::IntArrayRef(shape) || buffer_.scalar_type() != like.scalar_type())
      throw std::invalid_argument("aux hidden output buffer shape/dtype differs from captures");
  }
  const auto start = index_++ * *feature_size_;
  return buffer_.slice(-1, start, start + *feature_size_);
}
void AuxHiddenStatePacker::append(const at::Tensor& hidden) { slot(hidden).copy_(hidden); }
void AuxHiddenStatePacker::capture(const at::Tensor& hidden, bool) { append(hidden); }
void AuxHiddenStatePacker::extend(const std::vector<at::Tensor>& hiddens) {
  for (const auto& hidden : hiddens) append(hidden);
}
at::Tensor AuxHiddenStatePacker::finalize() const {
  if (!feature_size_ || index_ != num_captures_)
    throw std::runtime_error("captured " + std::to_string(index_) + " of " +
        std::to_string(num_captures_) + " aux hidden states");
  return buffer_;
}
bool has_aux_hidden_states(const AuxHiddenStates& aux) {
  const auto* tensor = std::get_if<at::Tensor>(&aux);
  return !tensor || tensor->defined();
}
at::Tensor pack_aux_hidden_states(const AuxHiddenStates& aux) {
  if (const auto* tensor = std::get_if<at::Tensor>(&aux)) return *tensor;
  const auto& values = std::get<std::vector<at::Tensor>>(aux);
  return values.size() == 1 ? values.front() : at::cat(values, -1);
}
}  // namespace qvac_grid
