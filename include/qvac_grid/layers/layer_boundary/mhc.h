#pragma once
#include "qvac_grid/layers/layer_boundary/prepare.h"

namespace qvac_grid::layer_boundary {
struct LayerResidualOps {
  Read attn_readout;
  Update attn_update;
  Read ffn_readout;
  Update ffn_update;
};
// Model-owned parameters enter only through callbacks; coefficients are shared
// by a layer's attention/FFN stages, never globally.
class MHCState : public std::enable_shared_from_this<MHCState> {
 public:
  struct PreOutput { at::Tensor hidden, h_res, h_post; bool norm_fused = false; };
  struct FusedOutput { PreOutput pre; at::Tensor residual; };
  using Pre = std::function<PreOutput(at::Tensor, const ReadNorm&)>;
  using Post = std::function<at::Tensor(at::Tensor, at::Tensor, at::Tensor, at::Tensor)>;
  using PostPre = std::function<std::optional<FusedOutput>(at::Tensor, at::Tensor,
      at::Tensor, at::Tensor, const ReadNorm&)>;
  MHCState(int hc_mult, Pre attn_pre, Pre ffn_pre, Post post,
      PostPre post_pre = {}, bool last = false, int attn_tp_rank = 0, int attn_tp_size = 1);
  LayerResidualOps residual_ops();
  static LayerResidualOps facts();
  ReadResult read_attn_input(at::Tensor, const ReadNorm& = {});
  ReadResult update_and_read_ffn_input(at::Tensor, at::Tensor, const ReadNorm& = {});
  at::Tensor apply_post(at::Tensor, at::Tensor);
  void clear_coefficients();
  at::Tensor slice_residual_attn_tp(at::Tensor);
  at::Tensor gather_residual_attn_tp(at::Tensor);
  at::Tensor h_res, h_post;
 private:
  at::Tensor finish_pre(PreOutput, const ReadNorm&, bool check_empty = true);
  int hc_mult_, rank_, size_;
  bool last_;
  Pre attn_pre_, ffn_pre_;
  Post post_;
  PostPre post_pre_;
};
}  // namespace qvac_grid::layer_boundary
