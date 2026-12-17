#include "qvac_grid/layers/rotary_embedding.h"
#include "qvac_grid/model_executor/memory_defaults.h"
#include <limits>

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <map>
#include <mutex>
#include <numeric>
#include <sstream>
#include <iomanip>
#include <stdexcept>

namespace qvac_grid {
void RotaryEmbedding::ensure_cos_sin_cache_length(std::int64_t needed_max_pos) {
  extend_cache(needed_max_pos, 1.0);
}

void RotaryEmbedding::extend_cache(std::int64_t needed_max_pos, double magnitude) {
  if (needed_max_pos < 0)
    throw std::invalid_argument("RoPE position must be nonnegative");
  const auto current = cos_sin_cache.size(0);
  if (needed_max_pos < current) return;
  const __int128 aligned = (static_cast<__int128>(needed_max_pos) + 128) / 128 * 128;
  if (aligned > std::numeric_limits<std::int64_t>::max())
    throw std::overflow_error("RoPE extension exceeds int64 rows");
  const auto inv_freq = _compute_inv_freq();
  const auto positions = at::arange(current, static_cast<std::int64_t>(aligned), inv_freq.options());
  const auto freqs = at::einsum("i,j -> ij", {positions, inv_freq});
  auto cos = freqs.cos();
  auto sin = freqs.sin();
  if (magnitude != 1.0) { cos = cos * magnitude; sin = sin * magnitude; }
  const auto rows = at::cat({cos, sin}, -1).to(cos_sin_cache.scalar_type());
  cos_sin_cache = at::cat({cos_sin_cache, rows}, 0);
}

void YaRNScalingRotaryEmbedding::ensure_cos_sin_cache_length(std::int64_t needed_max_pos) {
  extend_cache(needed_max_pos, mscale_);
}

void ComplexRotaryEmbedding::ensure_cos_sin_cache_length(std::int64_t needed_max_pos) {
  if (needed_max_pos >= cos_sin_cache.size(0))
    throw std::invalid_argument("complex RoPE expansion requires rebuilding its complex cache");
}

std::int64_t RotaryEmbedding::omitted_resident_bytes(std::int64_t context,
    std::int64_t steps, std::int64_t drafts) const {
  const auto rows = rope_cache_reserve_tokens(context, steps, drafts);
  const __int128 bytes = static_cast<__int128>(std::max<std::int64_t>(0,
      rows - cos_sin_cache.size(0))) * (cos_sin_cache.numel() / cos_sin_cache.size(0)) *
      cos_sin_cache.element_size();
  if (bytes > std::numeric_limits<std::int64_t>::max())
    throw std::overflow_error("RoPE reservation exceeds int64 storage");
  return static_cast<std::int64_t>(bytes);
}
namespace {
template <typename T>
T value(const json::Value& s, const char* key, T fallback) {
  if (!s.object().contains(key)) return fallback;
  if constexpr (std::is_same_v<T, bool>) return s.at(key).boolean();
  else return s.at(key).number();
}
void key_json(std::ostream& out, const json::Value& v) {
  if (v.is_null()) out << "null";
  else if (v.is_boolean()) out << (v.boolean() ? "true" : "false");
  else if (v.is_number()) out << v.number();
  else if (v.is_string()) out << json::quote_string(v.string());
  else if (v.is_array()) {
    out << '['; for (const auto& x : v.array()) { key_json(out, x); out << ','; } out << ']';
  } else {
    out << '{'; for (const auto& [k, x] : v.object()) {
      out << json::quote_string(k) << ':'; key_json(out, x); out << ',';
    } out << '}';
  }
}
double param(const json::Value& scaling, const char* name, double fallback) {
  if (scaling.object().contains(name)) return scaling.at(name).number();
  std::clog << "rope_scaling missing " << name << ", defaulting to " << fallback << '\n';
  return fallback;
}
double magnitude(double scale, double mscale) {
  return scale <= 1 ? 1.0 : 0.1 * mscale * std::log(scale) + 1.0;
}
void refuse(std::string_view name) {
  throw std::invalid_argument("Unsupported RoPE type: " + std::string(name));
}
}  // namespace

RotaryEmbedding::RotaryEmbedding(RotaryEmbeddingOptions o, bool) : options(std::move(o)) {}
RotaryEmbedding::RotaryEmbedding(RotaryEmbeddingOptions o)
    : RotaryEmbedding(std::move(o), true) { initialize(); }
void RotaryEmbedding::initialize() {
  cos_sin_cache = _compute_cos_sin_cache();
  if (options.device.is_cpu()) cos_sin_cache = cos_sin_cache.to(options.dtype);
}
at::Tensor RotaryEmbedding::_compute_inv_freq() const {
  const auto f32 = at::TensorOptions().device(options.device).dtype(at::kFloat);
  return 1.0 / at::pow(options.base, at::arange(0, options.rotary_dim, 2, f32) /
                                        static_cast<double>(options.rotary_dim));
}
at::Tensor RotaryEmbedding::_compute_cos_sin_cache() const {
  const auto t = at::arange(options.max_position,
      at::TensorOptions().device(options.device).dtype(at::kFloat));
  const auto freqs = at::einsum("i,j -> ij", {t, _compute_inv_freq()});
  return at::cat({freqs.cos(), freqs.sin()}, -1);
}

MRotaryEmbedding::MRotaryEmbedding(RotaryEmbeddingOptions o) : RotaryEmbedding(std::move(o)) {
  const auto& s = options.rope_scaling;
  if (!s.at("mrope_section").is_null())
    for (const auto& x : s.at("mrope_section").array()) mrope_section.push_back(x.integer());
  mrope_interleaved = value(s, "mrope_interleaved", false);
  mrope_interleaved_glm = value(s, "mrope_interleaved_glm", false);
  if (!mrope_section.empty()) {
    const auto expected = options.rotary_dim / 2;
    const auto actual = std::accumulate(mrope_section.begin(), mrope_section.end(), std::int64_t{0});
    if (actual != expected) {
      if (actual > 0) {
        for (auto& n : mrope_section)
          n = std::max<std::int64_t>(1, static_cast<std::int64_t>(n * (double(expected) / actual)));
        mrope_section.back() += expected - std::accumulate(mrope_section.begin(), mrope_section.end(), std::int64_t{0});
      } else {
        std::fill(mrope_section.begin(), mrope_section.end(), expected / mrope_section.size());
        for (std::int64_t i = 0; i < expected % static_cast<std::int64_t>(mrope_section.size()); ++i)
          ++mrope_section[i];
      }
    }
  }
  axis_map = _build_axis_map();
}
at::Tensor MRotaryEmbedding::_build_axis_map() const {
  if (mrope_section.empty()) return {};
  const auto pairs = options.rotary_dim / 2;
  if (mrope_section.size() != 3 ||
      std::accumulate(mrope_section.begin(), mrope_section.end(), std::int64_t{0}) != pairs)
    throw std::invalid_argument("mrope_section must be three axes summing to rotary_dim / 2");
  std::vector<std::int64_t> axes(pairs, 0);
  if (mrope_interleaved_glm) {
    std::int64_t spent[3] = {};
    for (std::int64_t lane = 0; lane < pairs; ++lane) {
      auto axis = lane % 3;
      int attempts = 0;
      while (spent[axis] >= mrope_section[axis]) {
        axis = (axis + 1) % 3;
        if (++attempts == 3) throw std::invalid_argument("invalid mrope_section");
      }
      ++spent[axis]; axes[lane] = axis;
    }
  } else if (mrope_interleaved) {
    for (std::int64_t axis : {1, 2})
      for (std::int64_t lane = axis; lane < std::min(3 * mrope_section[axis], pairs); lane += 3)
        axes[lane] = axis;
  } else {
    axes.clear();
    for (std::int64_t axis = 0; axis < 3; ++axis)
      for (std::int64_t i = 0; i < mrope_section[axis]; ++i) axes.push_back(axis);
  }
  return at::tensor(axes, at::kLong).to(options.device);
}

YaRNScalingRotaryEmbedding::YaRNScalingRotaryEmbedding(RotaryEmbeddingOptions o)
    : YaRNScalingRotaryEmbedding(std::move(o), false) {}
YaRNScalingRotaryEmbedding::YaRNScalingRotaryEmbedding(RotaryEmbeddingOptions o, bool legacy_magnitude_ratio)
    : RotaryEmbedding(std::move(o), true) {
  const auto& s = options.rope_scaling;
  scaling_factor_ = param(s, "factor", 1.0);
  extrapolation_factor_ = value(s, "extrapolation_factor", 1.0);
  beta_fast_ = value(s, "beta_fast", 32.0);
  beta_slow_ = value(s, "beta_slow", 1.0);
  truncate_ = legacy_magnitude_ratio || value(s, "truncate", true);
  if (legacy_magnitude_ratio || (s.object().contains("mscale") && !s.at("mscale").is_null() &&
                   s.object().contains("mscale_all_dim") && !s.at("mscale_all_dim").is_null()))
    mscale_ = magnitude(scaling_factor_, value(s, "mscale", 1.0)) /
              magnitude(scaling_factor_, value(s, "mscale_all_dim", 0.0));
  else mscale_ = magnitude(scaling_factor_, 1.0);
  mscale_ *= value(s, "attn_factor", 1.0);
  initialize();
}
at::Tensor YaRNScalingRotaryEmbedding::_compute_inv_freq() const {
  const auto f32 = at::TensorOptions().device(options.device).dtype(at::kFloat);
  const auto pos_freqs = at::pow(options.base, at::arange(0, options.rotary_dim, 2, f32) /
                                               static_cast<double>(options.rotary_dim));
  const auto extrapolation = 1.0 / pos_freqs;
  const auto interpolation = 1.0 / (scaling_factor_ * pos_freqs);
  const auto correction = [&](double rotations) {
    return options.rotary_dim * std::log(options.max_position / (rotations * 2 * M_PI)) /
           (2 * std::log(options.base));
  };
  double low = correction(beta_fast_), high = correction(beta_slow_);
  if (truncate_) { low = std::floor(low); high = std::ceil(high); }
  low = std::max(low, 0.0); high = std::min(high, double(options.rotary_dim - 1));
  if (low == high) high += 0.001;
  const auto ramp = at::clamp((at::arange(options.rotary_dim / 2, f32) - low) / (high - low), 0, 1);
  const auto mask = (1 - ramp) * extrapolation_factor_;
  return interpolation * (1 - mask) + extrapolation * mask;
}
at::Tensor YaRNScalingRotaryEmbedding::_compute_cos_sin_cache() const {
  const auto t = at::arange(options.max_position * scaling_factor_,
      at::TensorOptions().device(options.device).dtype(at::kFloat));
  const auto freqs = at::einsum("i,j -> ij", {t, _compute_inv_freq()});
  return at::cat({freqs.cos() * mscale_, freqs.sin() * mscale_}, -1);
}
DeepseekScalingRotaryEmbedding::DeepseekScalingRotaryEmbedding(RotaryEmbeddingOptions o)
    : YaRNScalingRotaryEmbedding(std::move(o), true) {}

ComplexRotaryEmbedding::ComplexRotaryEmbedding(RotaryEmbeddingOptions o)
    : RotaryEmbedding(std::move(o), true) {
  if (options.dtype != at::kFloat || options.is_neox_style ||
      options.rotary_dim <= 0 || options.rotary_dim % 2 || options.max_position <= 0)
    throw std::invalid_argument("Complex RoPE requires interleaved FP32 pairs");
  initialize();
  freqs_cis = at::view_as_complex(cos_sin_cache.view(
      {options.max_position, options.rotary_dim / 2, 2}));
  // No real cos/sin cache (deepseek_yarn when compressed) is built: only an
  // NPU path would read it, and no CUDA kernel here does.
  if (std::getenv("QVAC_GRID_MEMORY_PROFILE_TRACE"))
    std::cerr << "RoPE storage: device=" << options.device
        << " rows=" << options.max_position << " rotary_dim=" << options.rotary_dim
        << " complex_bytes=" << freqs_cis.storage().nbytes() << '\n';
}
at::Tensor ComplexRotaryEmbedding::_compute_cos_sin_cache() const {
  const auto& s = options.rope_scaling;
  const auto original_length = value<std::int64_t>(s, "original_max_position_embeddings", 0);
  const double base = options.base;
  const double factor = value(s, "factor", 1.0);
  const double beta_fast = value(s, "beta_fast", 32.0);
  const double beta_slow = value(s, "beta_slow", 1.0);
  // Construct these tensors on the model-loading device. CPU pow/polar differ
  // from CUDA and can cross BF16 rounding boundaries.
  const auto f32 = at::TensorOptions().device(options.device).dtype(at::kFloat);
  at::Tensor frequency =
      1.0 / at::pow(base, at::arange(0, options.rotary_dim, 2, f32) /
                              static_cast<double>(options.rotary_dim));
  if (original_length > 0) {
    const auto correction = [&](double rotations) {
      return options.rotary_dim *
             std::log(original_length / (rotations * 2.0 * M_PI)) /
             (2.0 * std::log(base));
    };
    const auto low = std::max<std::int64_t>(
        static_cast<std::int64_t>(std::floor(correction(beta_fast))), 0);
    const auto high = std::min<std::int64_t>(
        static_cast<std::int64_t>(std::ceil(correction(beta_slow))),
        options.rotary_dim - 1);
    const double denominator = low == high ? 0.001 : high - low;
    at::Tensor ramp = at::clamp(
        (at::arange(options.rotary_dim / 2, f32) - low) / denominator, 0.0,
        1.0);
    at::Tensor smooth = 1.0 - ramp;
    frequency = frequency / factor * (1.0 - smooth) + frequency * smooth;
  }
  const at::Tensor phase =
      at::outer(at::arange(options.max_position, f32), frequency);
  const at::Tensor complex = at::polar(at::ones_like(phase), phase);
  return at::view_as_real(complex).flatten(-2).contiguous().to(options.device,
                                                               at::kFloat);
}

std::shared_ptr<RotaryEmbedding> get_rope(RotaryEmbeddingOptions o) {
  if (o.partial_rotary_factor < 1.0)
    o.rotary_dim = static_cast<std::int64_t>(o.rotary_dim * o.partial_rotary_factor);
  // The key includes the device because C++ callers use explicit devices.
  std::ostringstream key_stream;
  key_stream << std::setprecision(17) << o.head_size << ':' << o.rotary_dim << ':'
             << o.max_position << ':' << o.base << ':' << o.is_neox_style << ':'
             << static_cast<int>(o.dtype) << ':' << o.device.str() << ':';
  key_json(key_stream, o.rope_scaling);
  key_json(key_stream, o.dual_chunk_attention_config);
  const auto key = key_stream.str();
  static std::recursive_mutex mutex;
  static std::map<std::string, std::shared_ptr<RotaryEmbedding>> cache;
  const std::lock_guard lock(mutex);
  if (auto it = cache.find(key); it != cache.end()) {
    const auto live = [&](const at::Tensor& t) {
      return t.defined() && (o.device.is_meta() || (!t.is_meta() && t.storage().nbytes() != 0));
    };
    const auto complex = std::dynamic_pointer_cast<ComplexRotaryEmbedding>(it->second);
    if (live(it->second->cos_sin_cache) && (!complex || live(complex->freqs_cis)) &&
        (!it->second->axis_map.defined() || live(it->second->axis_map))) return it->second;
    cache.erase(it);
  }
  if (!o.dual_chunk_attention_config.is_null()) refuse("DualChunkRotaryEmbedding");
  std::shared_ptr<RotaryEmbedding> result;
  const auto& s = o.rope_scaling;
  if (s.is_null()) result = std::make_shared<RotaryEmbedding>(o);
  else {
    if (!s.object().contains("rope_type") && !s.object().contains("type")) refuse("missing rope_type/type");
    const auto type = s.at(s.object().contains("rope_type") ? "rope_type" : "type").string();
    if (type == "default") {
      if (s.object().contains("mrope_section")) {
        if (value(s, "video_rope", false)) refuse("BailingMRotaryEmbedding");
        result = std::make_shared<MRotaryEmbedding>(o);
      } else {
        if (value(s, "use_fope", false)) refuse("FourierRotaryEmbedding");
        result = std::make_shared<RotaryEmbedding>(o);
      }
    } else if (type == "complex") {
      result = std::make_shared<ComplexRotaryEmbedding>(o);
    } else if (type == "yarn" || type == "deepseek_yarn") {
      if (type == "yarn" && s.object().contains("mrope_section"))
        refuse(value(s, "video_rope", false) ? "BailingMRotaryEmbedding" : "YaRNScalingMRotaryEmbedding");
      o.max_position = static_cast<std::int64_t>(param(s, "original_max_position_embeddings", o.max_position));
      if (type == "yarn") result = std::make_shared<YaRNScalingRotaryEmbedding>(o);
      else result = std::make_shared<DeepseekScalingRotaryEmbedding>(o);
    } else refuse(type);
  }
  cache[key] = result;
  return result;
}
}  // namespace qvac_grid
