#pragma once
#include "qvac_grid/model_executor/graph_replay_preparation.h"
#include "qvac_grid/layers/moe/expert_scale_image.h"
#include "qvac_grid/layers/moe/humming_packed_reshard.h"
#include "qvac_grid/distributed/nccl_group.h"
#include "qvac_grid/distributed/peer_device_memory.h"
#include "qvac_grid/distributed/symmetric_all_to_all.h"
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <ATen/cuda/CUDAEvent.h>
#include "qvac_grid/layers/moe/expert_layout_readers.h"
#include "qvac_grid/layers/moe/adaptive_expert_layout.h"
#include <array>
#include <cstring>
#include <memory>
#include <optional>
#include <vector>

namespace qvac_grid {
class ExpertLayoutStorage : public std::enable_shared_from_this<ExpertLayoutStorage> {
 public:
  using Weights = std::array<at::Tensor,4>;
  // With `barrier`, the slab is a peer-mapped allocation (PeerDeviceMemory)
  // and a layout switch copies packed experts straight between the ranks'
  // slabs (HummingPackedReshard::exchange_in_place). Without it, the switch
  // runs NCCL all_to_all_single, whose point-to-point connections hold
  // staging buffers per channel and peer for the life of the communicator.
  // `prefill_policy`, shared by a model's layers, decides when an eager
  // prefill moves the experts; without it every preference moves them.
  ExpertLayoutStorage(Weights ep, Weights tp, NcclGroup& group, int64_t intermediate, int64_t rotation,
                      std::shared_ptr<SymmetricBarrier> barrier = nullptr,
                      HummingPackedReshard::Layout layout = HummingPackedReshard::Layout::W4A8,
                      std::shared_ptr<ExpertLayoutPrefillPolicy> prefill_policy = nullptr)
      : group_(group), barrier_(std::move(barrier)), prefill_policy_(std::move(prefill_policy)) {
    // Keep long-lived graph weights out of the allocator segments used
    // to reconstruct and compare one projection during initialization.
    const auto device=ep[0].device();
    const c10::cuda::CUDAGuard guard(device);
    std::array<int64_t,4> starts{};
    int64_t total=0;
    for (size_t i=0; i<ep.size(); ++i) {
      starts[i]=(total+255)/256*256;
      total=starts[i]+static_cast<int64_t>(std::max(ep[i].nbytes(),tp[i].nbytes()));
    }
    c10::cuda::CUDACachingAllocator::emptyCache();
    at::Tensor slab;
    if (barrier_) {
      peer_slab_ = std::make_unique<PeerDeviceMemory>(total, device.index());
      slab = peer_slab_->bytes();
      connect_peer_fields(slab, starts, tp);
    } else {
      void* allocation=nullptr;
      C10_CUDA_CHECK(cudaMalloc(&allocation,total));
      slab=at::from_blob(allocation,{total},[device](void* address){
        const c10::cuda::CUDAGuard guard(device);
        (void)cudaFree(address);
      },ep[0].options().dtype(at::kByte));
    }
    scale_stream_ = c10::cuda::getStreamFromPool(false, device.index());
    for (int layout = 0; layout < 2; ++layout) {
      const auto& weights = layout ? tp : ep;
      scale_images_[layout] = pack_expert_scale_image(weights[2], weights[3],
                                                       starts[3] - starts[2], true);
      scale_views_[layout] = slab.narrow(0, starts[2], scale_images_[layout].numel());
    }
    for (size_t i=0; i<ep.size(); ++i) {
      auto& field = fields_[i];
      if (i<2) {
        // Humming resolves physical padding on each rank. Exchange the two
        // packed dimensions here so both directions use the actual pitches.
        auto local_dims = at::tensor({tp[i].size(1), tp[i].size(2)}, at::kLong).to(device);
        auto dims = group_.all_gather(local_dims).reshape({group_.world_size(), 2}).cpu().contiguous();
        std::vector<std::array<int64_t, 2>> shapes(group_.world_size());
        for (int64_t peer = 0; peer < group_.world_size(); ++peer)
          shapes[peer] = {dims.data_ptr<int64_t>()[2*peer], dims.data_ptr<int64_t>()[2*peer+1]};
        field.map.emplace(ep[i],tp[i],intermediate,i==0,group_.rank(),rotation,shapes,layout);
        if (barrier_) {
          // Project each loaded layout through the slabs, as activate() will.
          auto ep_view=slab.narrow(0,starts[i],ep[i].nbytes()).view(at::kInt).view(ep[i].sizes());
          auto tp_view=slab.narrow(0,starts[i],tp[i].nbytes()).view(at::kInt).view(tp[i].sizes());
          ep_view.copy_(ep[i]);
          exchange_in_place(field,ep_view,true);
          field.patch[1] = difference(tp_view,tp[i]);
          tp_view.copy_(tp[i]);
          exchange_in_place(field,ep_view,false);
          field.patch[0] = difference(ep_view,ep[i]);
        } else {
          field.patch[1] = difference(convert(field,ep[i],true),tp[i]);
          field.patch[0] = difference(convert(field,tp[i],false),ep[i]);
        }
      }
      for (int layout=0; layout<2; ++layout) {
        auto& t = layout ? tp[i] : ep[i];
        auto fixed = slab.narrow(0,starts[i],t.nbytes()).view(t.scalar_type()).view(t.sizes());
        if (!layout) fixed.copy_(t);
        t.set_(fixed);
        field.view[layout] = fixed;
      }
    }
    ready_.record(c10::cuda::getCurrentCUDAStream(device.index()));
    c10::cuda::CUDACachingAllocator::emptyCache();
  }

  void select(bool tp) {
    if (auto* list = recording_replay_preparations) {
      TORCH_CHECK(tp == tp_active_, "capture warmup did not prepare the expert layout");
      list->emplace_back([self=shared_from_this(),tp]{
        self->end_prefill_streak();
        self->activate(tp);
      });
      return;
    }
    activate(tp);
  }
  // A step other than an eager prefill is about to select its layout.
  void end_prefill_streak() const noexcept {
    if (prefill_policy_) prefill_policy_->end_streak();
  }
  // The layout of an eager prefill that prefers `preferred_tp`.
  [[nodiscard]] bool prefill_layout(bool preferred_tp) const noexcept {
    return prefill_policy_ ? prefill_policy_->use_tensor_parallel(preferred_tp, tp_active_) : preferred_tp;
  }
 private:
  struct Patch { at::Tensor indices, values, full; };
  struct Field {
    std::array<at::Tensor,2> view;
    std::array<Patch,2> patch;
    std::optional<HummingPackedReshard> map;
    // Every rank's field as mapped on this device (peer-mapped slabs only).
    std::vector<at::Tensor> peers;
  };

  // Only expert-local W4A8 exponent normalization and padding can differ
  // after redistribution. Keep exactly the words of the loader's image
  // that differ. Dense corrections can also be represented verbatim.
  static Patch difference(const at::Tensor& projected,const at::Tensor& expected) {
    auto flat=expected.flatten();
    auto mask=projected.flatten().ne(flat);
    const auto count=mask.sum().item<int64_t>();
    Patch patch;
    if (count==0) return patch;
    if (count*2 >= flat.numel() || flat.numel()>INT32_MAX) {
      patch.full=expected.cpu();
    } else {
      auto indices=at::nonzero(mask).flatten();
      patch.values=flat.index_select(0,indices).cpu();
      patch.indices=indices.to(at::kInt).cpu();
    }
    return patch;
  }

  at::Tensor convert(const Field& field,const at::Tensor& source,bool tp) const {
    return field.map->convert(source,tp,[&](at::Tensor& recv,const at::Tensor& send, const auto& recv_counts, const auto& send_counts) {
      group_.all_to_all_single(recv,send,recv_counts,send_counts);
    });
  }

  void exchange_in_place(const Field& field,const at::Tensor& ep,bool tp) const {
    field.map->exchange_in_place(ep,tp,field.peers,[this]{ barrier_->wait(); });
  }

  // Maps every rank's slab, then records each rank's view of fields 0 and 1
  // (the packed experts, the only exchanged fields) from its offset and TP
  // word count, which differ by rank.
  void connect_peer_fields(const at::Tensor& slab,const std::array<int64_t,4>& starts,const Weights& tp) {
    const auto bases=peer_slab_->connect(group_);
    const int64_t local[]{starts[0],starts[1],tp[0].numel(),tp[1].numel()};
    std::vector<std::uint8_t> bytes(sizeof(local));
    std::memcpy(bytes.data(),local,sizeof(local));
    const auto gathered=group_.all_gather_bytes(bytes);
    TORCH_CHECK(gathered.size()==bases.size(),"expert slab metadata does not match the group");
    for (size_t peer=0; peer<bases.size(); ++peer) {
      int64_t meta[4];
      TORCH_CHECK(gathered[peer].size()==sizeof(meta),"invalid expert slab metadata");
      std::memcpy(meta,gathered[peer].data(),sizeof(meta));
      for (int i=0; i<2; ++i) {
        auto* address=reinterpret_cast<void*>(bases[peer]+meta[i]);
        // A peer's mapping belongs to the peer's device: name this device as
        // its target, as symm_mem's get_buffer does.
        fields_[i].peers.push_back(peer==static_cast<size_t>(group_.rank())
            ? slab.narrow(0,starts[i],meta[2+i]*4).view(at::kInt)
            : at::for_blob(address,{meta[2+i]}).options(slab.options().dtype(at::kInt))
                  .target_device(slab.device()).make_tensor());
      }
    }
  }

  void activate(bool tp) {
    const auto stream = c10::cuda::getCurrentCUDAStream(fields_.front().view[0].get_device());
    if (tp_active_ == tp) {
      if (readers_.add(stream)) ready_.block(stream);
      return;
    }
    cudaStreamCaptureStatus status{};
    C10_CUDA_CHECK(cudaStreamIsCapturing(stream,&status));
    TORCH_CHECK(status==cudaStreamCaptureStatusNone, "expert layout must be prepared before capture");
    // Wait on each stream that used this image before overwriting its slab.
    // Recording here also covers GEMMs submitted by earlier graph replays.
    readers_.before_write(stream, [&](auto reader) {
      handoff_.record(reader);
      handoff_.block(stream);
    });
    ready_.block(stream);
    // The copy writes disjoint bytes from both NCCL projections. Wait for
    // readers of the old scale image before launching the single host DMA.
    scales_writable_.record(stream);
    scales_writable_.block(*scale_stream_);
    {
      const c10::cuda::CUDAStreamGuard copy_guard(*scale_stream_);
      scale_views_[tp].copy_(scale_images_[tp], true);
      scales_copied_.record(*scale_stream_);
    }
    for (size_t i = 0; i < 2; ++i) {
      auto& field = fields_[i];
      const auto& patch=field.patch[tp];
      auto& dest=field.view[tp];
      // Every peer participates, including peers whose correction is dense.
      if (field.map) {
        if (barrier_) {
          exchange_in_place(field, field.view[0], tp);
        } else {
          field.map->convert_into(field.view[!tp], dest, tp,
              [&](at::Tensor& recv, const at::Tensor& send, const auto& recv_counts, const auto& send_counts) {
                group_.all_to_all_single(recv, send, recv_counts, send_counts);
              });
        }
        if (patch.indices.defined()) {
          auto indices = patch.indices.to(dest.device(), at::kLong, true);
          auto values = patch.values.to(dest.device(), dest.scalar_type(), true);
          dest.flatten().index_copy_(0, indices, values);
        }
      }
      if (patch.full.defined()) dest.copy_(patch.full, true);
    }
    scales_copied_.block(stream);
    ready_.record(stream);
    tp_active_ = tp;
  }

  NcclGroup& group_;
  std::shared_ptr<SymmetricBarrier> barrier_;
  std::shared_ptr<ExpertLayoutPrefillPolicy> prefill_policy_;
  // Declared before fields_: their views of this slab and the peers' slabs
  // are released first.
  std::unique_ptr<PeerDeviceMemory> peer_slab_;
  std::array<Field,4> fields_;
  ExpertLayoutReaders<c10::cuda::CUDAStream> readers_;
  std::array<at::Tensor, 2> scale_images_, scale_views_;
  std::optional<c10::cuda::CUDAStream> scale_stream_;
  at::cuda::CUDAEvent scales_writable_, scales_copied_, handoff_, ready_;
  bool tp_active_ = false;
};
}  // namespace qvac_grid
