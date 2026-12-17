#include "qvac_grid/models/qwen3_vl/qwen_vl_processor.h"
#include <charconv>
#include <algorithm>
#include <cstring>

namespace qvac_grid {
TimestampedVideoPrompt QwenVLImageProcessor::build_input_ids_with_timestamps(
    std::span<const std::uint32_t> prompt,const Tokenizer& tokenizer,
    std::span<const MRopeGrid> images,std::span<const MRopeGrid> videos,
    const std::vector<std::vector<double>>& timestamps,std::int64_t video_id) const {
  TimestampedVideoPrompt out;
  std::size_t cur=0,image_index=0,video_index=0;
  const auto& c=config_;
  for(std::size_t i=0;i+1<prompt.size();++i) {
    const bool image=prompt[i+1]==c.image_token_id,video=prompt[i+1]==video_id;
    if(!image && !video) continue;
    // Detect the placeholder by its following token, not by requiring a
    // particular preceding ID; retain the original vision delimiters.
    if(cur>i) throw std::invalid_argument("overlapping multimodal placeholders");
    out.input_ids.insert(out.input_ids.end(),prompt.begin()+cur,prompt.begin()+i+1);
    auto span=[&](std::int64_t n,std::int64_t token,const char* modality) {
      if(n<=0) throw std::invalid_argument("empty multimodal grid");
      const auto start=static_cast<std::int64_t>(out.input_ids.size());
      out.input_ids.insert(out.input_ids.end(),n,token);
      out.offsets.push_back({start,start+n-1});out.modalities.emplace_back(modality);
    };
    if(image) {
      if(image_index>=images.size()) throw std::invalid_argument("missing image grid");
      const auto [t,h,w]=images[image_index++];
      span(t*h*w/(c.merge_size*c.merge_size),c.image_token_id,"image");
    } else {
      if(video_index>=videos.size() || video_index>=timestamps.size())
        throw std::invalid_argument("missing video grid or timestamps");
      const auto [t,h,w]=videos[video_index];
      const auto& times=timestamps[video_index++];
      if(t<0 || static_cast<std::size_t>(t)>times.size()) throw std::invalid_argument("missing frame timestamps");
      for(std::int64_t frame=0;frame<t;++frame) {
        // Locale-independent fixed formatting uses nearest/ties-even, like
        // Python's f"<{time:.1f} seconds>" (including signed zero).
        char buffer[512];
        const auto value=std::to_chars(buffer,buffer+sizeof(buffer),times[frame],std::chars_format::fixed,1);
        if(value.ec!=std::errc{}) throw std::invalid_argument("invalid video timestamp");
        const auto text="<"+std::string(buffer,value.ptr)+" seconds>";
        const auto tokens=tokenizer.encode(text,false);
        out.input_ids.insert(out.input_ids.end(),tokens.begin(),tokens.end());
        out.input_ids.push_back(c.vision_start_token_id);
        span(h*w/(c.merge_size*c.merge_size),video_id,"video");
        out.input_ids.push_back(c.vision_end_token_id);
      }
    }
    cur=i+2;
  }
  out.input_ids.insert(out.input_ids.end(),prompt.begin()+cur,prompt.end());
  return out;
}

MRopePositions QwenVLImageProcessor::compute_mrope_positions(
    std::span<const std::int64_t> ids,std::span<const MRopeGrid> images,
    std::span<const MRopeGrid> videos,std::int64_t video_id) const {
  return get_rope_index(ids,images,videos,config_.merge_size,config_.image_token_id,
      video_id,config_.vision_start_token_id,true);
}
MultimodalProcessorOutput QwenVLImageProcessor::compose_video(
    const std::vector<std::uint32_t>& ids,std::vector<MultimodalDataItem> artifacts,
    const Tokenizer& tokenizer,std::int64_t video_id) const {
  std::vector<MRopeGrid> images,videos;
  std::vector<std::vector<double>> timestamps;
  // Expand one item per image/video, with all temporal offsets on a video.
  std::stable_partition(artifacts.begin(),artifacts.end(),[](const auto& item) {return item.modality=="image";});
  std::vector<std::size_t> image_items,video_items;
  for(std::size_t i=0;i<artifacts.size();++i) {
    auto& item=artifacts[i];item.offsets.clear();
    const bool video=item.modality=="video";
    const auto& grid=item.model_specific_data.at(video?"video_grid_thw":"image_grid_thw");
    grid.validate();
    if(grid.dtype!="int64" || grid.shape!=std::vector<std::int64_t>{1,3})
      throw std::invalid_argument("multimodal artifact requires one temporal/spatial grid");
    MRopeGrid shape;std::memcpy(shape.data(),grid.data.data(),sizeof(shape));
    if(video) {
      videos.push_back(shape);video_items.push_back(i);
      const auto& times=item.model_specific_data.at("video_timestamps");times.validate();
      if(times.dtype!="float64" || times.shape!=std::vector<std::int64_t>{shape[0]})
        throw std::invalid_argument("video timestamps do not match temporal grid");
      timestamps.emplace_back(shape[0]);
      std::memcpy(timestamps.back().data(),times.data.data(),times.data.size());
      item.model_specific_data.erase("video_timestamps");
    } else {images.push_back(shape);image_items.push_back(i);}
  }
  auto prompt=build_input_ids_with_timestamps(ids,tokenizer,images,videos,timestamps,video_id);
  std::size_t image_index=0,video_index=0,frame=0;
  for(std::size_t i=0;i<prompt.offsets.size();++i) {
    if(prompt.modalities[i]=="image") artifacts.at(image_items.at(image_index++)).offsets.push_back(prompt.offsets[i]);
    else {
      artifacts.at(video_items.at(video_index)).offsets.push_back(prompt.offsets[i]);
      if(++frame==static_cast<std::size_t>(videos.at(video_index)[0])) {++video_index;frame=0;}
    }
  }
  if(image_index!=images.size() || video_index!=videos.size() || frame)
    throw std::invalid_argument("media placeholders do not match media inputs");
  auto rope=compute_mrope_positions(prompt.input_ids,images,videos,video_id);
  MultimodalProcessorOutput result;
  result.im_token_id=config_.image_token_id;result.im_start_id=config_.vision_start_token_id;
  result.im_end_id=config_.vision_end_token_id;result.input_ids=std::move(prompt.input_ids);
  result.mm_items=std::move(artifacts);result.mrope_positions=std::move(rope.positions);
  result.mrope_position_delta=rope.delta;
  result.padded_input_ids=pad_mm_tokens(result.input_ids,result.mm_items);
  result.validate();return result;
}
} // namespace qvac_grid
