#include "qvac_grid/layers/layer_boundary/mhc.h"

namespace qvac_grid::layer_boundary {
namespace {
struct AttnPost {
  std::shared_ptr<MHCState> state;
  at::Tensor operator()(at::Tensor h, at::Tensor r) const { return state->apply_post(h, r); }
};
}
MHCState::MHCState(int width, Pre attn, Pre ffn, Post post, PostPre fused,
    bool last, int rank, int size)
    : hc_mult_(width), rank_(rank), size_(size), last_(last),
      attn_pre_(std::move(attn)), ffn_pre_(std::move(ffn)),
      post_(std::move(post)), post_pre_(std::move(fused)) {
  if (width <= 0 || size <= 0 || rank < 0 || rank >= size || !attn_pre_ || !ffn_pre_ || !post_)
    throw std::invalid_argument("invalid MHC residual bindings");
}
at::Tensor MHCState::finish_pre(PreOutput output, const ReadNorm& norm, bool check_empty) {
  h_res = std::move(output.h_res); h_post = std::move(output.h_post);
  if (norm && !output.norm_fused && (!check_empty || output.hidden.size(0)))
    return std::get<at::Tensor>(norm(output.hidden, {}, {}).input);
  return output.hidden;
}
ReadResult MHCState::read_attn_input(at::Tensor hidden, const ReadNorm& norm) {
  return {finish_pre(attn_pre_(hidden, norm), norm), hidden};
}
ReadResult MHCState::update_and_read_ffn_input(at::Tensor hidden, at::Tensor residual,
    const ReadNorm& norm) {
  if (post_pre_ && hidden.size(0)) {
    if (auto fused = post_pre_(hidden, residual, h_res, h_post, norm))
      return {finish_pre(std::move(fused->pre), norm, false), fused->residual};
  }
  residual = apply_post(hidden, residual);
  return {finish_pre(ffn_pre_(residual, norm), norm), residual};
}
at::Tensor MHCState::apply_post(at::Tensor hidden, at::Tensor residual) {
  return post_(hidden, residual, h_res, h_post);
}
void MHCState::clear_coefficients() { h_res = at::Tensor{}; h_post = at::Tensor{}; }
at::Tensor MHCState::slice_residual_attn_tp(at::Tensor residual) {
  const auto slice = [this](at::Tensor value) {
    auto n = value.size(0), q = n / size_, extra = n % size_;
    return value.narrow(0, rank_ * q + std::min<std::int64_t>(rank_, extra), q + (rank_ < extra));
  };
  h_res = slice(h_res); h_post = slice(h_post);
  return slice(residual);
}
at::Tensor MHCState::gather_residual_attn_tp(at::Tensor) {
  throw std::invalid_argument("Unsupported: h_res/h_post allgather not implemented.");
}
LayerResidualOps MHCState::facts() {
  auto attn = std::make_shared<ResidualUpdate>(), ffn = std::make_shared<ResidualUpdate>();
  ffn->applied_at_exit = true;
  return {std::make_shared<ResidualReadout>(), attn, std::make_shared<ResidualReadout>(), ffn};
}
LayerResidualOps MHCState::residual_ops() {
  const auto state = shared_from_this();
  auto attn = std::make_shared<ResidualUpdate>(), ffn = std::make_shared<ResidualUpdate>();
  attn->update = AttnPost{state};
  attn->slice_residual_attn_tp = [state](auto r) { return state->slice_residual_attn_tp(r); };
  attn->gather_residual_attn_tp = [state](auto r) { return state->gather_residual_attn_tp(r); };
  *ffn = *attn; ffn->applied_at_exit = true;
  ffn->update = [state](auto h, auto r) {
    auto output = state->apply_post(h, r);
    state->clear_coefficients();
    return state->last_ ? output.unflatten(-1, {state->hc_mult_, -1}).mean(-2) : output;
  };
  auto ar = std::make_shared<ResidualReadout>(), fr = std::make_shared<ResidualReadout>();
  ar->init_residual = fr->init_residual = [state](auto h) { return h.repeat({1, state->hc_mult_}); };
  ar->read = [state](auto r, const auto& norm, const auto& options) {
    if (!options.quant_format.empty()) throw std::invalid_argument("an MHC attention input in quant_format");
    return state->read_attn_input(r, norm);
  };
  ar->update_and_read = [](auto, auto, auto, const auto&, const auto&) -> ReadResult {
    throw std::invalid_argument("an MHC layer takes its input written back");
  };
  fr->read = [](auto, const auto&, const auto&) -> ReadResult {
    throw std::invalid_argument("an MHC FFN input read without its attention");
  };
  // Identify the producer operation without retaining it from the state:
  // there is no state -> operation -> state ownership cycle.
  fr->update_and_read = [state](Update update, auto h, auto r, const auto& norm, const auto&) {
    const auto* producer = update ? update->update.target<AttnPost>() : nullptr;
    if (!producer || producer->state != state)
      throw std::invalid_argument("an MHC FFN input after a different update");
    return state->update_and_read_ffn_input(h, r, norm);
  };
  return {ar, attn, fr, ffn};
}
}  // namespace qvac_grid::layer_boundary
