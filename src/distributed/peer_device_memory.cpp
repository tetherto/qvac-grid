#include "qvac_grid/distributed/peer_device_memory.h"
#include "qvac_grid/distributed/nccl_group.h"
#include <cuda.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAFunctions.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>
#include <atomic>
#include <cstring>
#include <limits>
#include <random>
#include <stdexcept>

namespace qvac_grid {
namespace {
void check(CUresult status, const char* operation) {
  if (status != CUDA_SUCCESS) {
    const char* error=nullptr; cuGetErrorString(status,&error);
    throw std::runtime_error(std::string(operation)+": "+(error ? error : "CUDA error"));
  }
}
struct Fd {
  int value=-1;
  ~Fd(){if(value>=0)close(value);}
};
struct Mapping { CUdeviceptr base=0; std::size_t size=0; };
void access(CUdeviceptr base, std::size_t size, int device) {
  CUmemAccessDesc desc{};desc.location={CU_MEM_LOCATION_TYPE_DEVICE,device};
  desc.flags=CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
  check(cuMemSetAccess(base,size,&desc,1),"cuMemSetAccess(peer allocation)");
}
}
struct PeerDeviceMemory::Impl {
  int device;
  CUmemGenericAllocationHandle handle=0;
  Mapping local;
  std::vector<Mapping> peers;
  std::int64_t logical_bytes;
  ~Impl() {
    for(auto m:peers){cuMemUnmap(m.base,m.size);cuMemAddressFree(m.base,m.size);}
    if(local.base){cuMemUnmap(local.base,local.size);cuMemAddressFree(local.base,local.size);}
    if(handle)cuMemRelease(handle);
  }
};
PeerDeviceMemory::PeerDeviceMemory(std::int64_t bytes,int device):impl_(std::make_shared<Impl>()) {
  if(bytes<=0)throw std::invalid_argument("peer allocation size must be positive");
  c10::cuda::CUDAGuard guard(device);impl_->device=device;impl_->logical_bytes=bytes;
  CUmemAllocationProp prop{};prop.type=CU_MEM_ALLOCATION_TYPE_PINNED;
  prop.location={CU_MEM_LOCATION_TYPE_DEVICE,device};
  prop.requestedHandleTypes=CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR;
  std::size_t gran=0;check(cuMemGetAllocationGranularity(&gran,&prop,CU_MEM_ALLOC_GRANULARITY_MINIMUM),"cuMemGetAllocationGranularity");
  if(static_cast<std::uint64_t>(bytes)>std::numeric_limits<std::size_t>::max()-gran)
    throw std::overflow_error("peer allocation size overflow");
  auto& m=impl_->local;m.size=(bytes+gran-1)/gran*gran;
  check(cuMemCreate(&impl_->handle,m.size,&prop,0),"cuMemCreate(peer allocation)");
  check(cuMemAddressReserve(&m.base,m.size,gran,0,0),"cuMemAddressReserve(peer allocation)");
  check(cuMemMap(m.base,m.size,0,impl_->handle,0),"cuMemMap(peer allocation)");
  access(m.base,m.size,device);

}
PeerDeviceMemory::~PeerDeviceMemory()=default;
at::Tensor PeerDeviceMemory::bytes() const {
  auto state=impl_;
  return at::from_blob(reinterpret_cast<void*>(state->local.base),{state->logical_bytes},
      [state](void*){},at::TensorOptions().device(at::Device(at::kCUDA,state->device)).dtype(at::kByte));
}
std::size_t PeerDeviceMemory::allocated_bytes() const { return impl_->local.size; }
std::vector<std::int64_t> PeerDeviceMemory::connect(NcclGroup& group) {
  c10::cuda::CUDAGuard guard(impl_->device);
  if(!impl_->peers.empty())throw std::logic_error("peer allocation already connected");
  Fd exported;
  check(cuMemExportToShareableHandle(&exported.value,impl_->handle,CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR,0),"cuMemExportToShareableHandle");
  static std::atomic<unsigned> sequence{0};
  struct Record {std::uint64_t size; sockaddr_un address;};
  Record record{};record.size=impl_->local.size;record.address.sun_family=AF_UNIX;
  // Abstract socket names are per network namespace and PIDs per PID namespace:
  // containers on the host network can share the first but not the second.
  std::random_device random;
  const auto name="qvac_grid_vmm_"+std::to_string(getpid())+"_"+std::to_string(sequence++)+"_"+
      std::to_string(random())+"_"+std::to_string(random());
  if(name.size()+1>=sizeof(record.address.sun_path))throw std::runtime_error("peer socket name too long");
  std::memcpy(record.address.sun_path+1,name.data(),name.size()); // abstract: no filesystem entry
  Fd listener{socket(AF_UNIX,SOCK_STREAM|SOCK_CLOEXEC,0)};
  if(listener.value<0 || bind(listener.value,reinterpret_cast<sockaddr*>(&record.address),sizeof(record.address)) ||
      listen(listener.value,group.world_size()))throw std::runtime_error("peer handle rendezvous socket failed");
  std::vector<std::uint8_t> payload(sizeof(record));std::memcpy(payload.data(),&record,sizeof(record));
  const auto records=group.all_gather_bytes(payload);
  std::vector<std::int64_t> bases(records.size());
  // Each owner sends its FD to every other rank. All ranks visit owners in
  // the same order, so no listener thread or out-of-band process is needed.
  for(std::size_t owner=0;owner<records.size();++owner) {
    Record peer{};
    if(records[owner].size()!=sizeof(peer))throw std::runtime_error("invalid peer allocation metadata");
    std::memcpy(&peer,records[owner].data(),sizeof(peer));
    if(owner==static_cast<std::size_t>(group.rank())) {
      bases[owner]=impl_->local.base;
      for(std::size_t n=1;n<records.size();++n) {
        Fd connection{accept4(listener.value,nullptr,nullptr,SOCK_CLOEXEC)};
        if(connection.value<0)throw std::runtime_error("peer handle accept failed");
        char byte=0; iovec io{&byte,1};alignas(cmsghdr) char control[CMSG_SPACE(sizeof(int))]{};
        msghdr message{};message.msg_iov=&io;message.msg_iovlen=1;message.msg_control=control;message.msg_controllen=sizeof(control);
        auto* c=CMSG_FIRSTHDR(&message);c->cmsg_level=SOL_SOCKET;c->cmsg_type=SCM_RIGHTS;c->cmsg_len=CMSG_LEN(sizeof(int));
        std::memcpy(CMSG_DATA(c),&exported.value,sizeof(int));
        if(sendmsg(connection.value,&message,MSG_NOSIGNAL)!=1)throw std::runtime_error("peer handle send failed");
      }
    } else {
      Fd connection{socket(AF_UNIX,SOCK_STREAM|SOCK_CLOEXEC,0)};
      if(connection.value<0 || ::connect(connection.value,reinterpret_cast<sockaddr*>(&peer.address),sizeof(peer.address)))
        throw std::runtime_error("peer handle connect failed");
      char byte=0;iovec io{&byte,1};alignas(cmsghdr) char control[CMSG_SPACE(sizeof(int))]{};
      msghdr message{};message.msg_iov=&io;message.msg_iovlen=1;message.msg_control=control;message.msg_controllen=sizeof(control);
      if(recvmsg(connection.value,&message,MSG_CMSG_CLOEXEC)!=1 || (message.msg_flags&MSG_CTRUNC))
        throw std::runtime_error("peer handle receive failed");
      auto* c=CMSG_FIRSTHDR(&message);
      if(!c || c->cmsg_level!=SOL_SOCKET || c->cmsg_type!=SCM_RIGHTS || c->cmsg_len!=CMSG_LEN(sizeof(int)))
        throw std::runtime_error("invalid peer handle message");
      Fd imported;std::memcpy(&imported.value,CMSG_DATA(c),sizeof(int));
      CUmemGenericAllocationHandle handle=0;
      check(cuMemImportFromShareableHandle(&handle,reinterpret_cast<void*>(static_cast<std::intptr_t>(imported.value)),CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR),"cuMemImportFromShareableHandle");
      Mapping mapping{};mapping.size=peer.size;
      auto status=cuMemAddressReserve(&mapping.base,mapping.size,0,0,0);
      if(status==CUDA_SUCCESS)status=cuMemMap(mapping.base,mapping.size,0,handle,0);
      cuMemRelease(handle);check(status,"map peer allocation");
      impl_->peers.push_back(mapping);access(mapping.base,mapping.size,impl_->device);
      bases[owner]=mapping.base;
    }
  }
  group.barrier();return bases;
}
} // namespace qvac_grid
