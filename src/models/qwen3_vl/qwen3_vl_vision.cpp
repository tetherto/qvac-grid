#include "qvac_grid/models/qwen3_vl/qwen3_vl_vision.h"
#include "qvac_grid/layers/attention/vision_attention_backend.h"
#include "qvac_grid/kernels/batch_invariant_ops.h"
#include <c10/cuda/CUDAException.h>
#include <algorithm>
#include <cmath>
#include <fstream>
#include <limits>
#include <set>
#include <sstream>

namespace qvac_grid {
namespace {
LinearOptions options(LinearOptions o, const std::string& prefix) {
  o.prefix = prefix; o.skip_bias_add = false; return o;
}
at::Tensor activation(const at::Tensor& x, const std::string& act) {
  if (act == "silu") return at::silu(x);
  return at::gelu(x, act == "gelu_pytorch_tanh" || act == "gelu_new" ? "tanh" : "none");
}
}  // namespace

std::optional<Qwen3VLVisionConfig> Qwen3VLVisionConfig::from_model_directory(
    const std::filesystem::path& directory) {
  std::ifstream file(directory / "config.json");
  if (!file) throw std::runtime_error("cannot read vision checkpoint config.json");
  std::ostringstream text; text << file.rdbuf();
  const auto root = json::parse(text.str());
  if (!root.object().contains("vision_config") || root.at("vision_config").is_null() ||
      (root.object().contains("language_model_only") && root.at("language_model_only").boolean()))
    return std::nullopt;
  const auto& c = root.at("vision_config");
  const auto n = [&](const char* key) { return c.at(key).integer(); };
  Qwen3VLVisionConfig out{n("hidden_size"), n("num_heads"), n("intermediate_size"),
      n("out_hidden_size"), n("depth"), n("patch_size"), n("temporal_patch_size"),
      n("in_channels"), n("spatial_merge_size"), n("num_position_embeddings"),
      c.at("hidden_act").string(), {}};
  if (c.object().contains("deepstack_visual_indexes"))
    for (const auto& i : c.at("deepstack_visual_indexes").array()) out.deepstack_visual_indexes.push_back(i.integer());
  if (c.object().contains("disable_merger_proj")) out.disable_merger_proj = c.at("disable_merger_proj").boolean();
  out.validate({});
  return out;
}
void Qwen3VLVisionConfig::validate(LinearParallelGroup g) const {
  if (hidden_size <= 0 || num_heads <= 0 || intermediate_size <= 0 || out_hidden_size <= 0 ||
      depth <= 0 || patch_size <= 0 || temporal_patch_size <= 0 || in_channels <= 0 ||
      spatial_merge_size <= 0 || num_position_embeddings <= 0 || g.world_size <= 0 ||
      g.rank_in_group < 0 || g.rank_in_group >= g.world_size || hidden_size % num_heads ||
      (hidden_size / num_heads) % 4 || num_heads % g.world_size ||
      intermediate_size % g.world_size || (hidden_size * spatial_merge_size * spatial_merge_size) % g.world_size)
    throw std::invalid_argument("Qwen3VL vision geometry or TP partition is unsupported");
  const auto side = std::int64_t(std::sqrt(double(num_position_embeddings)));
  if (side * side != num_position_embeddings)
    throw std::invalid_argument("Qwen3VL vision position embedding must be a square grid");
  if (hidden_act != "silu" && hidden_act != "gelu" && hidden_act != "gelu_pytorch_tanh" && hidden_act != "gelu_new")
    throw std::invalid_argument("Qwen3VL vision activation is unsupported: " + hidden_act);
  std::set<std::int64_t> seen;
  for (auto i : deepstack_visual_indexes)
    if (i < 0 || i >= depth || !seen.insert(i).second)
      throw std::invalid_argument("Qwen3VL invalid deepstack_visual_indexes");
}
Qwen3VLVisionNorm::Qwen3VLVisionNorm(ModelWeights& weights, const std::string& prefix,
    std::int64_t width, const at::Device& device, double eps) : eps_(eps) {
  weight_ = at::empty({width}, at::TensorOptions().device(device).dtype(at::kBFloat16));
  bias_ = at::empty_like(weight_);
  weights.add(prefix + ".weight", weight_); weights.add(prefix + ".bias", bias_);
}
at::Tensor Qwen3VLVisionNorm::forward(const at::Tensor& x) const {
  return at::layer_norm(x, {weight_.numel()}, weight_, bias_, eps_);
}
Qwen3VLVisionPatchEmbed::Qwen3VLVisionPatchEmbed(ModelWeights& weights,
    const Qwen3VLVisionConfig& c, const at::Device& device, const PackageKernels* kernels)
    : kernels_(kernels) {
  const auto o = at::TensorOptions().device(device).dtype(at::kBFloat16);
  weight_ = at::empty({c.hidden_size, c.in_channels, c.temporal_patch_size, c.patch_size, c.patch_size}, o);
  bias_ = at::empty({c.hidden_size}, o);
  weights.add("visual.patch_embed.proj.weight", weight_);
  weights.add("visual.patch_embed.proj.bias", bias_);
}
at::Tensor Qwen3VLVisionPatchEmbed::forward(const at::Tensor& x) const {
  // The patch Conv3d as unfold+linear; each processor row is one kernel.
  return batch_invariant::linear(
      x.reshape({-1, weight_.numel() / weight_.size(0)}).to(weight_.options()),
      weight_.flatten(1), kernels_, bias_);
}
Qwen3_VisionMLP::Qwen3_VisionMLP(ModelWeights& weights, std::int64_t dim,
    std::int64_t intermediate, const std::string& act, LinearOptions o, const std::string& prefix)
    : linear_fc1_(dim, intermediate, options(o, prefix + ".linear_fc1")),
      linear_fc2_(intermediate, dim, options(o, prefix + ".linear_fc2"), true, false), act_(act) {
  weights.add(linear_fc1_, prefix + ".linear_fc1"); weights.add(linear_fc2_, prefix + ".linear_fc2");
}
at::Tensor Qwen3_VisionMLP::forward(const at::Tensor& x, const VisionReduce& reduce) const {
  auto out = reduce(linear_fc2_.forward(activation(linear_fc1_.forward(x), act_)));
  return out;
}
Qwen3_VisionBlock::Qwen3_VisionBlock(ModelWeights& w, const Qwen3VLVisionConfig& c,
    LinearOptions o, const std::string& prefix, double eps)
    : norm1_(w, prefix + ".norm1", c.hidden_size, o.device, eps),
      norm2_(w, prefix + ".norm2", c.hidden_size, o.device, eps),
      attn_(w, c.hidden_size, c.num_heads, c.num_heads, c.hidden_size / c.num_heads, o, prefix + ".attn"),
      mlp_(w, c.hidden_size, c.intermediate_size, c.hidden_act, o, prefix + ".mlp") {}
at::Tensor Qwen3_VisionBlock::forward(at::Tensor x, const VisionAttentionMetadata& m,
    const at::Tensor& cos, const at::Tensor& sin, const VisionQkvBackend& ops,
    const VisionReduce& reduce) const {
  x.add_(attn_.forward(norm1_.forward(x).transpose(0, 1), m, cos, sin, ops, reduce).transpose(0, 1));
  x.add_(mlp_.forward(norm2_.forward(x), reduce));
  return x;
}
Qwen3VLMoeVisionPatchMerger::Qwen3VLMoeVisionPatchMerger(ModelWeights& w,
    const Qwen3VLVisionConfig& c, LinearOptions o, const std::string& prefix, bool postshuffle, double eps)
    : hidden_size_(c.hidden_size * c.spatial_merge_size * c.spatial_merge_size),
      postshuffle_(postshuffle), disabled_(c.disable_merger_proj),
      norm_(w, prefix + ".norm", postshuffle ? hidden_size_ : c.hidden_size, o.device, eps) {
  if (!disabled_) {
    linear_fc1_ = std::make_unique<ColumnParallelLinear>(hidden_size_, hidden_size_, options(o, prefix + ".linear_fc1"));
    linear_fc2_ = std::make_unique<RowParallelLinear>(hidden_size_, c.out_hidden_size,
        options(o, prefix + ".linear_fc2"), true, false);
    w.add(*linear_fc1_, prefix + ".linear_fc1"); w.add(*linear_fc2_, prefix + ".linear_fc2");
  }
}
at::Tensor Qwen3VLMoeVisionPatchMerger::forward(const at::Tensor& x, const VisionReduce& reduce) const {
  auto out = postshuffle_ ? norm_.forward(x.view({-1, hidden_size_}))
                         : norm_.forward(x).view({-1, hidden_size_});
  if (!disabled_) {
    out = reduce(linear_fc2_->forward(at::gelu(linear_fc1_->forward(out), "none")));
  }
  return out;
}
Qwen3VLMoeVisionModel::Qwen3VLMoeVisionModel(Qwen3VLVisionConfig c, const at::Device& device,
    LinearParallelGroup group, const PackageKernels* kernels, const AutotuneTable* tuning, double eps)
    : config_(std::move(c)), device_(device), group_(group) {
  config_.validate(group);
  LinearOptions o{.device = device, .tp_group = group, .kernels = kernels, .tuning = tuning};
  patch_embed_ = std::make_unique<Qwen3VLVisionPatchEmbed>(weights_, config_, device, kernels);
  pos_embed_ = std::make_unique<VocabParallelEmbedding>(config_.num_position_embeddings, config_.hidden_size,
      VocabParallelOptions{.prefix = "visual.pos_embed", .device = device, .tp_group = group,
                          .kernels = kernels, .tuning = tuning});
  weights_.add(*pos_embed_, "visual.pos_embed");
  for (std::int64_t i = 0; i < config_.depth; ++i)
    blocks_.push_back(std::make_unique<Qwen3_VisionBlock>(weights_, config_, o, "visual.blocks." + std::to_string(i), eps));
  merger_ = std::make_unique<Qwen3VLMoeVisionPatchMerger>(weights_, config_, o, "visual.merger", false, eps);
  for (std::size_t i = 0; i < config_.deepstack_visual_indexes.size(); ++i)
    deepstack_merger_list_.push_back(std::make_unique<Qwen3VLMoeVisionPatchMerger>(weights_, config_, o,
        "visual.deepstack_merger_list." + std::to_string(i), true, eps));
  const auto dim = config_.hidden_size / config_.num_heads;
  rope_ = get_rope({.head_size = dim, .rotary_dim = dim / 2, .max_position = 8192,
                    .base = 10000.0, .is_neox_style = true, .device = device});
}
void Qwen3VLMoeVisionModel::load_weights(TorchCheckpoint& checkpoint) {
  std::set<std::string> loaded;
  for (const auto& source : checkpoint.tensor_names()) {
    auto name = source;
    if (name.starts_with("model.visual.")) name.erase(0, 6);
    if (!name.starts_with("visual.")) continue;
    if (const auto p = name.find(".attn.qkv."); p != std::string::npos)
      name.replace(p, 10, ".attn.qkv_proj.");
    const auto it = weights_.parameters.find(name);
    if (it == weights_.parameters.end())
      throw std::runtime_error("Qwen3VL unsupported vision parameter: " + source);
    it->second->weight_loader(*it->second, checkpoint.view(source), {});
    weights_.note_loaded(name, {}); loaded.insert(name);
  }
  weights_.finish(loaded);
}
void Qwen3VLMoeVisionModel::prepare_attention(const AotKernelPackage& package,
    KernelSelection selection, std::string_view mm_attention_backend) {
  // The owning model keeps the package alive. Its separate view owns the
  // sidecar/loaded modules for the same lifetime as the encoder backend.
  attention_kernels_ = std::make_unique<PackageKernels>(
      std::shared_ptr<const AotKernelPackage>(std::shared_ptr<const void>(), &package), device_.index());
  int major = 0;
  C10_CUDA_CHECK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device_.index()));
  const auto heads = config_.num_heads / group_.world_size;
  const auto dim = config_.hidden_size / config_.num_heads;
  attention_ = make_vision_attention_backend(
      determine_vision_attention_backend(mm_attention_backend, {}, major),
      *attention_kernels_, std::move(selection),
      {.dtype=at::kBFloat16, .heads=heads, .kv_heads=heads, .head_dim=dim, .head_dim_v=dim});
}
void Qwen3VLMoeVisionModel::require_reduce(const VisionReduce& r) const {
  if (!r) throw std::invalid_argument("Qwen3VL requires the owning model's vision TP reduction");
}
at::Tensor Qwen3VLMoeVisionModel::position_embedding(const VisionGrid& grid, const VisionReduce& reduce) const {
  // Six or more images take the vectorized path.
  if (grid.size() >= 6) return position_embedding_vectorized(grid, reduce);
  // Per-image interpolation, including BF16 weight rounding and summation
  // order. This is the default path (also for multiple images).
  const auto side = std::int64_t(std::sqrt(double(config_.num_position_embeddings)));
  const auto merge = config_.spatial_merge_size;
  std::vector<at::Tensor> outputs;
  for (const auto& [t, h, w] : grid) {
    const auto f = at::TensorOptions().device(device_).dtype(at::kFloat);
    auto hi = at::linspace(0, side - 1, h, f), wi = at::linspace(0, side - 1, w, f);
    auto hf = hi.to(at::kLong), wf = wi.to(at::kLong);
    auto hc = (hf + 1).clamp_max(side - 1), wc = (wf + 1).clamp_max(side - 1);
    auto dh = (hi - hf).view({h, 1}).expand({h, w});
    auto dw = (wi - wf).view({1, w}).expand({h, w});
    auto w11 = dh * dw, w10 = dh - w11, w01 = dw - w11, w00 = 1 - dh - w01;
    auto indices = at::stack({hf.view({h, 1}) * side + wf, hf.view({h, 1}) * side + wc,
                             hc.view({h, 1}) * side + wf, hc.view({h, 1}) * side + wc}).reshape({4, -1});
    auto weights = at::stack({w00, w01, w10, w11}).reshape({4, -1, 1}).to(at::kBFloat16);
    auto embeds = reduce(pos_embed_->forward(indices.flatten())).view({4, h * w, config_.hidden_size});
    embeds.mul_(weights);
    auto combined = embeds.sum(0).reshape({h / merge, merge, w / merge, merge, config_.hidden_size})
        .permute({0, 2, 1, 3, 4}).reshape({1, -1, config_.hidden_size});
    outputs.push_back(combined.expand({t, -1, -1}).reshape({-1, config_.hidden_size}));
  }
  return at::cat(outputs, 0);
}
at::Tensor Qwen3VLMoeVisionModel::position_embedding_vectorized(
    const VisionGrid& grid, const VisionReduce& reduce) const {
  const auto side = std::int64_t(std::sqrt(double(config_.num_position_embeddings)));
  const auto m = config_.spatial_merge_size;
  std::vector<std::int64_t> hs, ws, hw, thw, hw_off, thw_off;
  std::int64_t total_hw = 0, total_out = 0;
  std::vector<at::Tensor> hi, wi;
  // The vectorized LUT linspace uses the model's default parameter dtype
  // (unlike the per-image FP32 linspace path).
  const auto f = pos_embed_->param("weight").data.options();
  for (const auto& [t, h, w] : grid) {
    hs.push_back(h); ws.push_back(w); hw.push_back(h * w); thw.push_back(t * h * w);
    hw_off.push_back(total_hw); thw_off.push_back(total_out);
    total_hw += h * w; total_out += t * h * w;
    hi.push_back(at::linspace(0, side - 1, h, f).view({h, 1}).expand({h, w}).reshape({-1}));
    wi.push_back(at::linspace(0, side - 1, w, f).view({1, w}).expand({h, w}).reshape({-1}));
  }
  auto h_idxs = at::cat(hi), w_idxs = at::cat(wi);
  auto hf = h_idxs.to(at::kLong), wf = w_idxs.to(at::kLong);
  auto hc = (hf + 1).clamp_max(side - 1), wc = (wf + 1).clamp_max(side - 1);
  auto dh = h_idxs - hf, dw = w_idxs - wf;
  auto w11 = dh * dw, w10 = dh - w11, w01 = dw - w11, w00 = 1 - dh - w01;
  auto indices = at::stack({hf * side + wf, hf * side + wc, hc * side + wf, hc * side + wc});
  auto weights = at::stack({w00, w01, w10, w11}).to(at::kBFloat16);
  auto embeds = reduce(pos_embed_->forward(indices.flatten())).view({4, total_hw, config_.hidden_size});
  auto base = (embeds * weights.unsqueeze(-1)).sum(0);
  const auto long_tensor = [&](const std::vector<std::int64_t>& v) { return at::tensor(v, at::kLong).to(device_); };
  const auto images = at::arange(std::int64_t(grid.size()), at::TensorOptions().device(device_).dtype(at::kLong));
  const auto out_image_id = at::repeat_interleave(images, long_tensor(thw), 0, total_out);
  const auto offsets = long_tensor(thw_off).index_select(0, out_image_id);
  const auto pos_in_image = at::arange(total_out, images.options()) - offsets;
  const auto hw_of_out = long_tensor(hw).index_select(0, out_image_id);
  const auto frame_idx = at::floor_divide(pos_in_image, hw_of_out);
  const auto local_idx = pos_in_image.remainder(hw_of_out);
  auto patch = base.index_select(0, long_tensor(hw_off).index_select(0, out_image_id) + local_idx);
  auto all_w = long_tensor(ws).index_select(0, out_image_id);
  auto rows = at::floor_divide(local_idx, all_w), cols = local_idx.remainder(all_w);
  auto out_within = frame_idx * hw_of_out +
      (at::floor_divide(rows, m) * at::floor_divide(all_w, m) + at::floor_divide(cols, m)) * m * m +
      rows.remainder(m) * m + cols.remainder(m);
  auto merged = at::empty_like(patch);
  merged.index_copy_(0, out_within + offsets, patch);
  return merged;
}
std::pair<at::Tensor, at::Tensor> Qwen3VLMoeVisionModel::rotary_positions(const VisionGrid& grid) const {
  std::vector<std::int64_t> ids;
  const auto m = config_.spatial_merge_size;
  for (const auto& [t, h, w] : grid)
    for (std::int64_t frame = 0; frame < t; ++frame)
      for (std::int64_t row = 0; row < h; row += m)
        for (std::int64_t col = 0; col < w; col += m)
          for (std::int64_t y = 0; y < m; ++y)
            for (std::int64_t x = 0; x < m; ++x) { ids.push_back(row + y); ids.push_back(col + x); }
  const auto positions = at::tensor(ids, at::TensorOptions().dtype(at::kLong)).to(device_);
  const auto cache = rope_->cos_sin_cache;
  const auto half = cache.size(-1) / 2;
  const auto selected = cache.index_select(0, positions);
  return {selected.slice(-1, 0, half).reshape({-1, 2 * half}),
          selected.slice(-1, half).reshape({-1, 2 * half})};
}
Qwen3VLMoeVisionModel::PreparedInput Qwen3VLMoeVisionModel::prepare(const at::Tensor& pixels,
    const VisionGrid& grid, const VisionReduce& reduce) const {
  require_reduce(reduce);
  if (grid.empty()) throw std::invalid_argument("Qwen3VL image grid is empty");
  std::int64_t tokens = 0;
  std::vector<std::int32_t> cu{0};
  for (const auto& [t, h, w] : grid) {
    if (t <= 0 || h <= 0 || w <= 0 || h % config_.spatial_merge_size || w % config_.spatial_merge_size ||
        h > rope_->options.max_position || w > rope_->options.max_position ||
        h > std::numeric_limits<std::int32_t>::max() / w ||
        t > (std::numeric_limits<std::int32_t>::max() - tokens) / (h * w))
      throw std::invalid_argument("Qwen3VL invalid or unsupported image grid");
    for (std::int64_t i = 0; i < t; ++i) { tokens += h * w; cu.push_back(tokens); }
  }
  const auto width = config_.in_channels * config_.temporal_patch_size * config_.patch_size * config_.patch_size;
  if (pixels.dim() != 2 || pixels.size(0) != tokens || pixels.size(1) != width)
    throw std::invalid_argument("Qwen3VL pixel_values and image_grid_thw disagree");
  auto [cos, sin] = rotary_positions(grid);
  return {pixels.to(device_, at::kBFloat16), position_embedding(grid, reduce), cos, sin,
          prepare_vision_attention_metadata(cu, device_)};
}
at::Tensor Qwen3VLMoeVisionModel::block(std::size_t i, at::Tensor x, const PreparedInput& p,
    const VisionReduce& reduce) const {
  require_reduce(reduce);
  if (!attention_) throw std::runtime_error("Qwen3VL vision attention must be prepared before forward/capture");
  return blocks_.at(i)->forward(std::move(x), p.attention, p.cos, p.sin, *attention_, reduce);
}
at::Tensor Qwen3VLMoeVisionModel::forward(const PreparedInput& p, const VisionReduce& reduce) const {
  auto x = (patch_embed_->forward(p.patches) + p.positions).unsqueeze(1);
  std::vector<at::Tensor> deepstack;
  for (std::size_t i = 0; i < blocks_.size(); ++i) {
    x = block(i, x, p, reduce);
    if (std::find(config_.deepstack_visual_indexes.begin(), config_.deepstack_visual_indexes.end(), i) !=
        config_.deepstack_visual_indexes.end())
      deepstack.push_back(deepstack_merger_list_.at(deepstack.size())->forward(x, reduce));
  }
  std::vector<at::Tensor> features{merger_->forward(x, reduce)};
  features.insert(features.end(), deepstack.begin(), deepstack.end());
  return at::cat(features, 1);
}
}  // namespace qvac_grid
