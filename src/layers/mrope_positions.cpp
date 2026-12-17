#include "qvac_grid/layers/mrope_positions.h"
#include <algorithm>
#include <stdexcept>

namespace qvac_grid {
MRopePositions get_rope_index(std::span<const std::int64_t> ids,
    std::span<const MRopeGrid> images, std::span<const MRopeGrid> videos,
    std::int64_t merge, std::int64_t image_id, std::int64_t video_id,
    std::int64_t start_id, bool split_video_frames) {
  if(merge<=0) throw std::invalid_argument("spatial_merge_size must be positive");
  std::vector<MRopeGrid> frame_grids;
  if(split_video_frames) {
    for(auto grid:videos) for(std::int64_t i=0;i<grid[0];++i)
      frame_grids.push_back({1,grid[1],grid[2]});
    videos=frame_grids;
  }
  std::size_t remaining_images=0,remaining_videos=0;
  for(std::size_t i=0;(!images.empty() || !videos.empty()) && i<ids.size();++i) if(ids[i]==start_id) {
    if(i+1==ids.size()) throw std::invalid_argument("vision start has no following token");
    remaining_images+=ids[i+1]==image_id;remaining_videos+=ids[i+1]==video_id;
  }
  std::array<std::vector<std::int64_t>,3> axes;
  std::int64_t next=0;
  std::size_t st=0,image_index=0,video_index=0;
  auto text=[&](std::size_t end) {
    for(;st<end;++st,++next) for(auto& axis:axes) axis.push_back(next);
  };
  auto find=[&](std::int64_t token) {
    auto it=std::find(ids.begin()+st,ids.end(),token);
    if(it==ids.end()) throw std::invalid_argument("missing multimodal token span");
    return static_cast<std::size_t>(it-ids.begin());
  };
  if(!images.empty() || !videos.empty()) while(remaining_images+remaining_videos) {
    const auto image_end=remaining_images?find(image_id):ids.size()+1;
    const auto video_end=remaining_videos?find(video_id):ids.size()+1;
    MRopeGrid grid;
    const auto end=std::min(image_end,video_end);
    if(image_end<video_end) {
      if(image_index>=images.size()) throw std::invalid_argument("missing image grid");
      grid=images[image_index++];--remaining_images;
    } else {
      if(video_index>=videos.size()) throw std::invalid_argument("missing video grid");
      grid=videos[video_index++];--remaining_videos;
    }
    const auto [t,gh,gw]=grid;
    const auto h=gh/merge,w=gw/merge;
    if(t<=0 || h<=0 || w<=0 ||
        t>static_cast<std::int64_t>(ids.size()-end)/h/w)
      throw std::invalid_argument("vision grid exceeds input token span");
    text(end);
    for(std::int64_t a=0;a<t;++a) for(std::int64_t b=0;b<h;++b) for(std::int64_t c=0;c<w;++c) {
      axes[0].push_back(next+a);axes[1].push_back(next+b);axes[2].push_back(next+c);
    }
    next+=std::max({t,h,w});st=end+t*h*w;
  }
  text(ids.size());
  MRopePositions result;
  result.delta=next-static_cast<std::int64_t>(ids.size());
  for(auto& axis:axes) result.positions.insert(result.positions.end(),axis.begin(),axis.end());
  return result;
}
} // namespace qvac_grid
