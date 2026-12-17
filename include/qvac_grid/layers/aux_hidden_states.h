#pragma once
#include <ATen/ATen.h>
#include <optional>
#include <variant>
#include <vector>

namespace qvac_grid {
// An undefined tensor means no auxiliary capture; a list (including an empty
// list) is a supplied collection.
using AuxHiddenStates = std::variant<at::Tensor, std::vector<at::Tensor>>;
struct AuxHiddenStateList {
  std::vector<at::Tensor> values;
  void capture(const at::Tensor& hidden, bool owned = false);
};
class AuxHiddenStatePacker {
 public:
  explicit AuxHiddenStatePacker(std::int64_t num_captures, at::Tensor out = {});
  at::Tensor slot(const at::Tensor& like);
  void append(const at::Tensor& hidden);
  void capture(const at::Tensor& hidden, bool owned = false);
  void extend(const std::vector<at::Tensor>& hiddens);
  std::int64_t size() const { return index_; }
  at::Tensor finalize() const;
 private:
  std::int64_t num_captures_, index_ = 0;
  at::Tensor buffer_;
  std::optional<std::int64_t> feature_size_;
};
bool has_aux_hidden_states(const AuxHiddenStates&);
at::Tensor pack_aux_hidden_states(const AuxHiddenStates&);
}  // namespace qvac_grid
