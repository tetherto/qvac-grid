#include "qvac_grid/models/deepseek_v41/deepseek_v41_index_selection.h"
#include <limits>
#include <stdexcept>
namespace qvac_grid {
namespace {
constexpr double inf=std::numeric_limits<double>::infinity();
void validate(const at::Tensor& s,const at::Tensor& lens) {
  if(s.dim()!=2 || (s.scalar_type()!=at::kFloat && s.scalar_type()!=at::kBFloat16) || lens.dim()!=1 || lens.size(0)!=s.size(0) ||
     lens.device()!=s.device() || (lens.scalar_type()!=at::kInt && lens.scalar_type()!=at::kLong))
    throw std::invalid_argument("V4.1 index selection expects FP32 or BF16 scores and integer row lengths");
}
// Candidate top-k over masked candidate columns, with the prefill write's
// substitution of `width` (the request's lc) for unfilled picks.
at::Tensor candidate_topk(const at::Tensor& flat,const at::Tensor& blocks,std::int64_t k,
                          std::int64_t width,std::int64_t block_size) {
  auto [top,picks]=flat.topk(std::min(k,flat.size(1)),-1,true,false);
  auto block_of_pick=at::floor_divide(picks,block_size);
  auto idx=blocks.gather(1,block_of_pick)*block_size+(picks-block_of_pick*block_size);
  idx=idx.masked_fill(top==-inf,width);
  if(idx.size(1)<k) idx=at::constant_pad_nd(idx,{0,k-idx.size(1)},width);
  return idx;
}
// Prefill write: ascending positions, -1 past each row's length.
DeepseekV41IndexSelection write_selection(at::Tensor idx,const at::Tensor& lengths,
                                          const at::Tensor& slots,std::int64_t width) {
  idx=std::get<0>(idx.sort(-1));
  auto reach=idx<lengths.unsqueeze(1);
  auto table=slots.dim()==1?slots.unsqueeze(0).expand({idx.size(0),width}):slots;
  return {at::where(reach,table.gather(1,idx.clamp_max(width-1)),-1).to(at::kInt),
          at::where(reach,idx,-1).to(at::kInt)};
}
}
at::Tensor deepseek_v41_candidate_blocks(const at::Tensor& scores,const at::Tensor& lengths,
    std::int64_t topk_blocks,std::int64_t block_size) {
  validate(scores,lengths);
  if(topk_blocks<=0 || block_size<=0) throw std::invalid_argument("V4.1 candidate block dimensions must be positive");
  const auto width=scores.size(1);
  if(!width) return at::empty({scores.size(0),0},scores.options().dtype(at::kInt));
  const auto pad=(block_size-width%block_size)%block_size;
  auto blocks=(pad?at::constant_pad_nd(scores,{0,pad},-inf):scores).reshape({scores.size(0),-1,block_size}).amax(-1);
  const auto n=blocks.size(1);
  auto last=at::floor_divide(lengths-1,block_size).unsqueeze(1);
  blocks=blocks.masked_fill(at::arange(n,lengths.options()).unsqueeze(0)==last,inf);
  auto [values,indices]=blocks.topk(std::min(topk_blocks,n),-1);
  return indices.to(at::kInt).masked_fill(~(values>-inf),-1);
}
DeepseekV41IndexSelection deepseek_v41_select_indices(const at::Tensor& scores,
    const at::Tensor& lengths,const at::Tensor& slots,std::int64_t topk,const at::Tensor& candidates,std::int64_t block_size) {
  validate(scores,lengths);
  if(topk<=0 || slots.device()!=scores.device() || slots.scalar_type()!=at::kLong ||
     (slots.dim()!=1 && slots.dim()!=2) || slots.size(-1)!=scores.size(1) ||
     (slots.dim()==2 && slots.size(0)!=scores.size(0)))
    throw std::invalid_argument("invalid V4.1 index selection slots or topk");
  auto s=scores;
  const auto width=s.size(1),k=std::min(topk,width);
  if(!width) {
    auto empty=at::empty({scores.size(0),0},slots.options().dtype(at::kInt));
    return {empty,empty.clone()};
  }
  at::Tensor idx;
  if(candidates.defined()) {
    if(block_size<=0 || candidates.dim()!=2 || candidates.size(0)!=s.size(0) ||
       candidates.scalar_type()!=at::kInt || candidates.device()!=s.device())
      throw std::invalid_argument("V4.1 candidate block IDs missing or shape mismatch");
    const auto n=candidates.size(1);
    if(!n) idx=at::full({s.size(0),k},width,slots.options());
    else {
      auto padded=width%block_size?at::constant_pad_nd(s,{0,block_size-width%block_size},-inf):s;
      const auto num_blocks=padded.size(1)/block_size;
      auto blocks=candidates.to(at::kLong);
      auto ids=blocks.clamp(0,num_blocks-1);
      auto values=padded.reshape({s.size(0),num_blocks,block_size}).gather(1,ids.unsqueeze(-1).expand({s.size(0),n,block_size}));
      auto room=lengths.unsqueeze(1)-blocks*block_size;
      auto drop=(at::arange(block_size,lengths.options()).view({1,1,-1})>=room.unsqueeze(-1)) | (blocks<0).unsqueeze(-1);
      auto flat=values.masked_fill(drop,-inf).flatten(1);
      idx=candidate_topk(flat,blocks,k,width,block_size);
    }
  } else idx=std::get<1>(s.topk(k,-1,true,false));
  return write_selection(idx,lengths,slots,width);
}
DeepseekV41IndexSelection deepseek_v41_select_candidate_columns(const at::Tensor& columns,
    const at::Tensor& lengths,const at::Tensor& slots,std::int64_t topk,std::int64_t width,
    const at::Tensor& candidates,std::int64_t block_size) {
  validate(columns,lengths);
  if(topk<=0 || width<=0 || block_size<=0 || slots.device()!=columns.device() ||
     slots.scalar_type()!=at::kLong || (slots.dim()!=1 && slots.dim()!=2) || slots.size(-1)!=width ||
     (slots.dim()==2 && slots.size(0)!=columns.size(0)) || candidates.dim()!=2 ||
     candidates.size(0)!=columns.size(0) || candidates.scalar_type()!=at::kInt ||
     candidates.device()!=columns.device() || columns.size(1)!=candidates.size(1)*block_size)
    throw std::invalid_argument("invalid V4.1 candidate-column selection");
  return write_selection(candidate_topk(columns,candidates.to(at::kLong),std::min(topk,width),width,block_size),
                         lengths,slots,width);
}

DeepseekV41IndexSelection deepseek_v41_select_all_indices(
    const at::Tensor& lengths, const at::Tensor& page_table, std::int64_t max_keys,
    std::int64_t compressed_page_size, std::int64_t topk) {
  if (lengths.dim() != 1 || lengths.scalar_type() != at::kInt ||
      page_table.dim() != 2 || page_table.scalar_type() != at::kInt ||
      lengths.device() != page_table.device() || lengths.size(0) != page_table.size(0) ||
      topk <= 0 || max_keys < 0 || max_keys > topk || compressed_page_size <= 0 ||
      (max_keys > 0 && (max_keys - 1) / compressed_page_size >= page_table.size(1))) {
    throw std::invalid_argument("invalid V4.1 full selection geometry");
  }
  const auto rows = lengths.size(0);
  const auto slot_width = (topk + 63) / 64 * 64;
  if (max_keys == 0) {
    return {at::full({rows, slot_width}, -1, lengths.options()),
            at::full({rows, topk}, -1, lengths.options())};
  }
  const auto keys = at::arange(max_keys, lengths.options());
  const auto pages = page_table.index_select(1, at::floor_divide(keys, compressed_page_size));
  const auto invisible = keys.unsqueeze(0) >= lengths.unsqueeze(1);
  const auto slots = (pages * compressed_page_size + at::remainder(keys, compressed_page_size))
                         .masked_fill_(invisible, -1);
  const auto positions = keys.unsqueeze(0).expand({rows, max_keys}).masked_fill(invisible, -1);
  return {at::constant_pad_nd(slots, {0, slot_width - max_keys}, -1),
          at::constant_pad_nd(positions, {0, topk - max_keys}, -1)};
}
}  // namespace qvac_grid
