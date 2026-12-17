#include "qvac_grid/speculative/eagle_utils.h"
#include "qvac_grid/kernels/tvm_ffi_call.h"
#include "qvac_grid/kernels/package_kernels.h"
#include <c10/cuda/CUDAStream.h>
#include <stdexcept>

namespace qvac_grid {
ForwardBatch eagle_draft_extend_batch(const PackageKernels& kernels, const ForwardBatch& verify) {
  const auto n=verify.batch_size;
  if (!is_target_verify(verify.forward_mode) || n<=0 || !verify.seq_lens.is_cuda() ||
      verify.seq_lens.sizes()!=at::IntArrayRef({n}) ||
      (verify.seq_lens.scalar_type()!=at::kInt && verify.seq_lens.scalar_type()!=at::kLong) ||
      verify.req_pool_indices.sizes()!=at::IntArrayRef({n}) ||
      verify.positions.dim()!=1 || verify.positions.numel()<=0 || verify.positions.numel()%n ||
      verify.out_cache_loc.sizes()!=verify.positions.sizes() ||
      verify.positions.device()!=verify.seq_lens.device() ||
      verify.out_cache_loc.device()!=verify.seq_lens.device() ||
      verify.req_pool_indices.device()!=verify.seq_lens.device())
    throw std::invalid_argument("draft extend requires a device verify window and committed prefix lengths");
  const auto width=verify.positions.numel()/n;
  ForwardBatch b;
  b.forward_mode=ForwardMode::DRAFT_EXTEND_V2;b.device=verify.device;b.batch_size=n;
  b.input_ids=verify.input_ids;b.positions=verify.positions;
  b.req_pool_indices=verify.req_pool_indices;b.out_cache_loc=verify.out_cache_loc;
  b.req_pool_indices_cpu=verify.req_pool_indices_cpu;b.seq_lens_cpu.assign(n,width);
  b.can_run_decode_cuda_graph=verify.can_run_decode_cuda_graph;
  b.extend_prefix_lens=at::empty({n},verify.seq_lens.options().dtype(at::kInt));
  b.extend_seq_lens=at::empty_like(b.extend_prefix_lens);
  b.seq_lens=at::empty_like(verify.seq_lens);
  b.extend_num_tokens=n*width;b.extend_seq_lens_cpu=std::vector<std::int32_t>(n,width);
  TritonLaunchArgs args;
  args.pointer(verify.seq_lens).pointer(b.extend_prefix_lens).pointer(b.extend_seq_lens).pointer(b.seq_lens)
      .integer(n,false).constexpr_int(verify.seq_lens.stride(0)).constexpr_int(width)
      .constexpr_int(0).constexpr_int(128).constexpr_none().constexpr_none().constexpr_none()
      .constexpr_bool(false).constexpr_bool(false);
  kernels.launch_triton("sglang.kernels.ops.speculative.eagle._prepare_draft_extend_lengths_kernel",
      args,"{'debug': False, 'instrumentation_mode': ''}",
      {static_cast<std::uint32_t>((n+127)/128),1,1},
      reinterpret_cast<CUstream>(c10::cuda::getCurrentCUDAStream(verify.seq_lens.get_device()).stream()));
  return b;
}
std::vector<ForwardBatch> eagle_draft_decode_batches(const PackageKernels& kernels,
    const at::Tensor& table, const at::Tensor& bases, const at::Tensor& slots,
    std::int64_t steps) {
  if (table.dim()!=2 || !table.is_cuda() || !table.is_contiguous() ||
      table.scalar_type()!=at::kInt || bases.dim()!=1 || slots.sizes()!=bases.sizes() ||
      bases.numel()<=0 || bases.scalar_type()!=at::kLong ||
      (slots.scalar_type()!=at::kInt && slots.scalar_type()!=at::kLong) ||
      bases.device()!=table.device() || slots.device()!=table.device() ||
      !bases.is_contiguous() || !slots.is_contiguous() || steps<=0 || steps>table.size(1))
    throw std::invalid_argument("draft chain requires contiguous device request rows and committed lengths");
  const auto n=bases.numel();
  auto locations=at::empty({n,steps},bases.options());
  TritonLaunchArgs args;
  args.pointer(slots).pointer(table).pointer(bases).pointer(locations)
      .constexpr_int(table.size(1)).constexpr_int(1).constexpr_int(steps)
      .constexpr_none().constexpr_none().integer(n,false)
      .constexpr_bool(false).constexpr_bool(false);
  kernels.launch_triton("sglang.kernels.ops.speculative.cache_locs.assign_draft_cache_locs_contiguous",
      args,"{'debug': False, 'instrumentation_mode': ''}",
      {static_cast<std::uint32_t>(n),1,1},
      reinterpret_cast<CUstream>(c10::cuda::getCurrentCUDAStream(table.get_device()).stream()));
  // Native cache writers require contiguous per-step location vectors.
  // Repack the whole window once rather than gathering it once per step.
  locations=locations.transpose(0,1).contiguous();
  auto requests=slots.to(at::kLong), prefix=bases.to(at::kInt);
  std::vector<ForwardBatch> batches;
  for (std::int64_t i=0;i<steps;++i) {
    ForwardBatch b;
    b.forward_mode=ForwardMode::DECODE;b.device=table.device();b.batch_size=n;
    b.positions=i?bases+i:bases;
    // Typed draft forward supplies token IDs separately; this shape-only
    // field must not launch a zero-fill kernel per step.
    b.input_ids=at::empty_like(b.positions);
    b.req_pool_indices=requests;b.seq_lens=prefix;
    b.out_cache_loc=locations.select(0,i);
    b.req_pool_indices_cpu.assign(n,0);b.seq_lens_cpu.assign(n,1);
    b.can_run_decode_cuda_graph=true;
    batches.push_back(std::move(b));
  }
  return batches;
}
at::Tensor eagle_rotate_embeddings(const at::Tensor& embeddings,
    const std::vector<std::int64_t>& lengths, const at::Tensor& tails) {
  if (embeddings.dim()!=2 || tails.dim()!=2 || tails.size(0)!=static_cast<std::int64_t>(lengths.size()) ||
      tails.size(1)!=embeddings.size(1) || tails.device()!=embeddings.device() ||
      tails.scalar_type()!=embeddings.scalar_type())
    throw std::invalid_argument("EAGLE embedding rotation requires matching packed embeddings and request tails");
  std::int64_t total=0;
  for (const auto length:lengths) {
    if (length<=0 || length>embeddings.size(0)-total)
      throw std::invalid_argument("EAGLE embedding rotation has invalid request lengths");
    total+=length;
  }
  if (total!=embeddings.size(0)) throw std::invalid_argument("EAGLE embedding lengths do not cover inputs");
  auto result=at::empty_like(embeddings);
  std::int64_t offset=0;
  for (std::size_t row=0; row<lengths.size(); ++row) {
    const auto length=lengths[row];
    result.narrow(0,offset,length-1).copy_(embeddings.narrow(0,offset+1,length-1));
    result.select(0,offset+length-1).copy_(tails.select(0,row));
    offset+=length;
  }
  return result;
}
EagleKvMoveLocations eagle_kv_move_locations(const at::Tensor& accept_index,
    const at::Tensor& verify_loc, std::int64_t draft_tokens) {
  if (accept_index.dim() != 2 || draft_tokens < 1 || accept_index.size(1) > draft_tokens ||
      verify_loc.dim() != 1 || verify_loc.numel() != accept_index.size(0) * draft_tokens ||
      verify_loc.device() != accept_index.device() || verify_loc.scalar_type() != at::kLong)
    throw std::invalid_argument("EAGLE KV move locations differ from the verify layout");
  const auto options = accept_index.options().dtype(at::kLong);
  const auto bs = accept_index.size(0), width = accept_index.size(1), size = bs * width;
  const auto index = accept_index.to(at::kLong).reshape({-1});
  const auto valid = index.ge(0);
  const auto packed = at::where(valid, at::cumsum(valid.to(at::kLong), 0) - 1,
                               at::full({}, size, options));
  const auto node = at::arange(bs, options).repeat_interleave(width) * draft_tokens +
                    at::arange(width, options).repeat({bs});
  auto target = at::zeros({size + 1}, options), source = at::zeros({size + 1}, options);
  target.scatter_(0, packed, verify_loc.index_select(0, node));
  source.scatter_(0, packed, verify_loc.index_select(0, index.clamp_min(0)));
  return {target.narrow(0, 0, size), source.narrow(0, 0, size)};
}
EagleDeviceAttention eagle_device_attention(const at::Tensor& req_to_token,
    const at::Tensor& requests, const at::Tensor& bases, const at::Tensor& position_offsets,
    std::int64_t live, std::int64_t first, std::int64_t tokens, std::int64_t pad_kv,
    std::int64_t pad_position) {
  const auto rows = requests.numel();
  const auto device = req_to_token.device();
  if (req_to_token.dim() != 2 || requests.dim() != 1 || bases.dim() != 1 ||
      bases.numel() != rows || requests.scalar_type() != at::kLong ||
      bases.scalar_type() != at::kLong || requests.device() != device ||
      bases.device() != device || live < 0 || live > rows || first < 0 || tokens < 1 ||
      pad_kv < 1 || (position_offsets.defined() &&
          (position_offsets.dim() != 1 || position_offsets.numel() != rows ||
           position_offsets.scalar_type() != at::kLong || position_offsets.device() != device)))
    throw std::invalid_argument("EAGLE device attention requires device int64 request rows and lengths");
  const auto columns = bases.unsqueeze(1) + at::arange(first, first + tokens, bases.options()).unsqueeze(0);
  auto cache_loc = req_to_token.index({requests.unsqueeze(1), columns}).to(at::kLong).reshape({-1});
  auto positions = (position_offsets.defined() ? columns + position_offsets.unsqueeze(1)
                                               : columns.clone()).reshape({-1});
  auto kv_lens = bases + (first + tokens);
  if (live < rows) {
    const auto pad = rows - live;
    positions.narrow(0, live * tokens, pad * tokens).fill_(pad_position);
    cache_loc.narrow(0, live * tokens, pad * tokens).zero_();
    kv_lens.narrow(0, live, pad).fill_(pad_kv);
  }
  return {positions, cache_loc, kv_lens};
}
EagleTopKSelection select_top_k_tokens(std::int64_t step, const at::Tensor& topk_p,
    const at::Tensor& topk_index, const at::Tensor& hidden_states,
    const at::Tensor& scores, std::int64_t topk) {
  if (step == 0) {
    return {topk_index.flatten(), hidden_states.defined()
        ? hidden_states.repeat_interleave(topk, 0) : at::Tensor{}, topk_p,
        {topk_p.unsqueeze(1), topk_index,
         at::arange(-1, topk, topk_index.options().dtype(at::kLong))
             .expand({topk_p.size(0), topk + 1})}};
  }
  const auto topk_sq = topk * topk;
  const auto expand_scores = scores.unsqueeze(2) * topk_p.view({-1, topk, topk});
  const auto [cs_p, cs_index] = at::topk(expand_scores.flatten(1), topk, -1);
  const auto index = topk_index.view({-1, topk_sq});
  auto hidden = hidden_states;
  if (hidden.defined() && hidden.size(0) > 0) {
    const auto selected = at::floor_divide(cs_index.flatten(), topk) +
        at::arange(0, hidden.size(0), topk, cs_index.options()).repeat_interleave(topk);
    hidden = hidden.index_select(0, selected);
  }
  return {at::gather(index, 1, cs_index).flatten(), hidden, cs_p,
      {expand_scores, index, cs_index + (topk_sq * (step - 1) + topk)}};
}
EagleDraftResults organize_draft_results(const std::vector<at::Tensor>& scores,
    const std::vector<at::Tensor>& tokens, const std::vector<at::Tensor>& parents,
    std::int64_t num_draft_tokens) {
  const auto score_cat = at::cat(scores, 1).flatten(1);
  const auto token_cat = at::cat(tokens, 1);
  const auto selected = std::get<0>(at::sort(
      std::get<1>(at::topk(score_cat, num_draft_tokens - 1, -1)), -1));
  return {parents.size() > 1
      ? at::cat(std::vector<at::Tensor>(parents.begin(), parents.end() - 1), 1)
      : at::empty({parents.front().size(0), 0}, parents.front().options().dtype(at::kLong)),
      selected, at::gather(token_cat, 1, selected)};
}
EagleTree build_tree_kernel_efficient(const EagleTreeKernel& kernel,
    const at::Tensor& bonus_tokens, const at::Tensor& parent_list,
    const at::Tensor& top_scores_index, const at::Tensor& draft_tokens,
    const at::Tensor& seq_lens, std::int64_t seq_lens_sum, std::int64_t topk,
    std::int64_t spec_steps, std::int64_t num_verify_tokens, TreeMaskMode mode,
    at::Tensor tree_mask_buf, bool fill_prefix_mask) {
  EagleTree out;
  out.draft_tokens = at::cat({bonus_tokens.unsqueeze(1), draft_tokens}, 1).flatten();
  const auto bs = seq_lens.numel();
  const auto options = seq_lens.options().dtype(at::kLong);
  const auto mask_dtype = [&] {
    const auto bytes = (num_verify_tokens + 7) / 8;
    if (bytes <= 1) return at::kByte;
    if (bytes <= 2) return at::kUInt16;
    if (bytes <= 4) return at::kUInt32;
    throw std::invalid_argument("bitpacked tree mask supports at most 32 verify tokens");
  };
  switch (mode) {
    case TreeMaskMode::FULL_MASK:
      out.tree_mask = tree_mask_buf.defined() ? tree_mask_buf :
          at::empty({seq_lens_sum * num_verify_tokens + num_verify_tokens * num_verify_tokens * bs},
                    options.dtype(at::kBool));
      if (fill_prefix_mask) out.tree_mask.fill_(true);
      break;
    case TreeMaskMode::QLEN_ONLY:
      out.tree_mask = tree_mask_buf.defined() ? tree_mask_buf :
          at::empty({num_verify_tokens * bs * num_verify_tokens}, options.dtype(at::kBool));
      out.tree_mask.fill_(true);
      break;
    case TreeMaskMode::QLEN_ONLY_BITPACKING:
      out.tree_mask = tree_mask_buf.defined() ? tree_mask_buf :
          at::empty({num_verify_tokens * bs}, options.dtype(mask_dtype()));
      out.tree_mask.zero_();
      break;
    default: throw std::invalid_argument("invalid tree mask mode");
  }
  const auto retrieve = at::full({3, bs, num_verify_tokens}, -1, options);
  out.retrieve_index = retrieve.select(0, 0);
  out.retrieve_next_token = retrieve.select(0, 1);
  out.retrieve_next_sibling = retrieve.select(0, 2);
  out.positions = at::empty({bs * num_verify_tokens}, options);
  kernel(parent_list, top_scores_index, seq_lens, out, topk, spec_steps, num_verify_tokens, mode);
  return out;
}
EagleTree build_tree_kernel_efficient(const PackageKernels& kernels,
    const at::Tensor& bonus_tokens, const at::Tensor& parent_list,
    const at::Tensor& top_scores_index, const at::Tensor& draft_tokens,
    const at::Tensor& seq_lens, std::int64_t seq_lens_sum, std::int64_t topk,
    std::int64_t spec_steps, std::int64_t num_verify_tokens, TreeMaskMode mode,
    at::Tensor tree_mask_buf, bool fill_prefix_mask) {
  return build_tree_kernel_efficient([&](const at::Tensor& parents, const at::Tensor& indices,
      const at::Tensor& lengths, EagleTree& out, std::int64_t k, std::int64_t steps,
      std::int64_t width, TreeMaskMode mask_mode) {
    tvm_ffi_call(kernels.tvm_function("speculative_tree", "build_tree_kernel_efficient"),
        lengths.device(), parents, indices, lengths, out.tree_mask, out.positions,
        out.retrieve_index, out.retrieve_next_token, out.retrieve_next_sibling,
        k, steps, width, static_cast<std::int64_t>(mask_mode));
  }, bonus_tokens, parent_list, top_scores_index, draft_tokens, seq_lens,
     seq_lens_sum, topk, spec_steps, num_verify_tokens, mode, tree_mask_buf, fill_prefix_mask);
}
} // namespace qvac_grid
