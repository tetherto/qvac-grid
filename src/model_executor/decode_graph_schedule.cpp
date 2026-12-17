#include "qvac_grid/model_executor/decode_graph_schedule.h"

#include <algorithm>
#include <charconv>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>

namespace qvac_grid {
namespace {

void append_range(std::vector<std::int64_t>& sizes, std::int64_t begin,
                  std::int64_t end, std::int64_t step) {
  for (std::int64_t size = begin; size < end; size += step) sizes.push_back(size);
}

}  // namespace

std::vector<std::int64_t> generate_decode_cuda_graph_batch_sizes(
    std::int64_t max_bs, bool speculative, bool disable_padding) {
  if (max_bs <= 0)
    throw std::invalid_argument("decode CUDA graph max_bs must be positive");
  std::vector<std::int64_t> sizes;
  if (disable_padding) {
    append_range(sizes, 1, max_bs + 1, 1);
  } else if (!speculative) {
    sizes = {1, 2, 4, 8, 12};
    append_range(sizes, 16, 257, 8);
    append_range(sizes, 272, 512, 16);
    append_range(sizes, 512, max_bs + 1, 32);
  } else {
    append_range(sizes, 1, 9, 1);
    append_range(sizes, 10, 33, 2);
    append_range(sizes, 40, 65, 4);
    append_range(sizes, 72, 257, 8);
    append_range(sizes, 272, max_bs + 1, 16);
  }
  std::erase_if(sizes, [&](auto size) { return size > max_bs; });
  if (std::find(sizes.begin(), sizes.end(), max_bs) == sizes.end())
    sizes.push_back(max_bs);
  return sizes;
}

std::vector<std::int64_t> generate_prefill_cuda_graph_batch_sizes(
    std::int64_t max_tokens) {
  std::vector<std::int64_t> sizes;
  append_range(sizes, 4, 33, 4);
  append_range(sizes, 48, 257, 16);
  append_range(sizes, 288, 513, 32);
  append_range(sizes, 576, 1024 + 1, 64);
  append_range(sizes, 1280, 4096 + 1, 256);
  append_range(sizes, 4608, max_tokens + 1, 512);
  std::erase_if(sizes, [&](auto size) { return size > max_tokens; });
  return sizes;
}

DecodeCudaGraphResolution resolve_decode_cuda_graph_config(
    const DecodeCudaGraphInputs& inputs) {
  DecodeCudaGraphResolution result;
  result.max_bs = inputs.max_bs.value_or(inputs.tier_max_bs);
  if (result.max_bs <= 0)
    throw std::invalid_argument("decode CUDA graph max_bs must be positive");
  if (!inputs.max_bs && inputs.max_running_requests &&
      result.max_bs > *inputs.max_running_requests)
    result.max_bs = *inputs.max_running_requests;
  if (inputs.bs.empty()) {
    result.bs = generate_decode_cuda_graph_batch_sizes(
        result.max_bs, inputs.speculative, inputs.disable_padding);
  } else {
    result.bs = inputs.bs;
    result.max_bs = *std::max_element(result.bs.begin(), result.bs.end());
  }
  return result;
}

std::vector<std::int64_t> resolve_prefill_cuda_graph_bs(
    std::optional<std::int64_t> max_bs, std::int64_t chunked_prefill_size,
    bool use_mla, std::optional<std::int64_t> max_total_tokens) {
  std::int64_t resolved = 0;
  if (max_bs) {
    resolved = *max_bs;
  } else {
    resolved = use_mla ? std::min<std::int64_t>(8192, chunked_prefill_size)
                       : chunked_prefill_size;
    if (max_total_tokens) resolved = std::min(resolved, *max_total_tokens);
  }
  return generate_prefill_cuda_graph_batch_sizes(resolved);
}

std::int64_t aligned_cuda_graph_request_capacity(
    std::int64_t request_pool_size, std::int64_t alignment) {
  if (request_pool_size <= 0 || alignment <= 0)
    throw std::invalid_argument("CUDA graph request capacity and alignment must be positive");
  const auto padding = (alignment - request_pool_size % alignment) % alignment;
  if (request_pool_size > std::numeric_limits<std::int64_t>::max() - padding)
    throw std::overflow_error("aligned CUDA graph request capacity exceeds int64");
  return request_pool_size + padding;
}

std::vector<std::int64_t> get_batch_sizes_to_capture(
    const std::vector<std::int64_t>& decode_bs, std::int64_t request_pool_size,
    std::int64_t alignment, std::int64_t captured_req_width) {
  if (decode_bs.empty() || captured_req_width <= 0)
    throw std::invalid_argument(
        "decode CUDA graph capture needs batch sizes and a request pool");
  request_pool_size = aligned_cuda_graph_request_capacity(request_pool_size, alignment);
  auto sizes = decode_bs;
  if (*std::max_element(sizes.begin(), sizes.end()) > request_pool_size)
    sizes.push_back(request_pool_size);
  // Equivalent to (bs * captured_req_width) % alignment without overflow.
  const auto request_alignment = alignment / std::gcd(alignment, captured_req_width);
  std::erase_if(sizes, [&](auto size) { return size > request_pool_size || size % request_alignment != 0; });
  std::sort(sizes.begin(), sizes.end());
  sizes.erase(std::unique(sizes.begin(), sizes.end()), sizes.end());
  if (sizes.empty() || sizes.front() <= 0)
    throw std::invalid_argument("decode CUDA graph batch sizes must be positive");
  return sizes;
}

std::vector<std::int64_t> parse_cuda_graph_batch_sizes(std::string_view csv) {
  std::vector<std::int64_t> sizes;
  std::size_t begin = 0;
  while (begin < csv.size()) {
    const std::size_t comma = csv.find(',', begin);
    const std::size_t end = comma == std::string_view::npos ? csv.size() : comma;
    std::string_view field = csv.substr(begin, end - begin);
    while (!field.empty() && field.front() == ' ') field.remove_prefix(1);
    while (!field.empty() && field.back() == ' ') field.remove_suffix(1);
    std::int64_t size = 0;
    const auto parsed = std::from_chars(field.data(), field.data() + field.size(), size);
    if (field.empty() || parsed.ec != std::errc{} ||
        parsed.ptr != field.data() + field.size() || size <= 0)
      throw std::invalid_argument("CUDA graph batch sizes must be positive integers");
    sizes.push_back(size);
    if (comma == std::string_view::npos) break;
    begin = comma + 1;
  }
  return sizes;
}

std::string format_cuda_graph_batch_sizes(const std::vector<std::int64_t>& sizes) {
  std::string csv;
  for (const auto size : sizes) {
    if (!csv.empty()) csv += ',';
    csv += std::to_string(size);
  }
  return csv;
}

std::int64_t pad_decode_graph_batch(
    std::int64_t raw_batch, const std::vector<std::int64_t>& buckets) {
  if (raw_batch <= 0) return 0;
  const auto found =
      std::lower_bound(buckets.begin(), buckets.end(), raw_batch);
  if (found == buckets.end()) return 0;
  return *found;
}

}  // namespace qvac_grid
