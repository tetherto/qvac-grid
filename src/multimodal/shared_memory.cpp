#include "qvac_grid/multimodal/multimodal_shared_memory.h"

#include <atomic>
#include <chrono>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <new>
#include <stdexcept>
#include <string_view>
#include <system_error>
#include <syncstream>
#include <unistd.h>
#ifdef __linux__
#include <fcntl.h>
#include <linux/memfd.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#endif

namespace qvac_grid {
namespace {
void trace_transport(const char* phase,std::size_t bytes) {
  static const bool enabled=[] {
    const auto* value=std::getenv("QVAC_GRID_SCHEDULER_TRACE");
    return value && std::string_view(value)!="0";
  }();
  if(!enabled) return;
  std::osyncstream(std::cerr) << "mm_transport phase=" << phase
      << " bytes=" << bytes << " time_ns="
      << std::chrono::duration_cast<std::chrono::nanoseconds>(
          std::chrono::steady_clock::now().time_since_epoch()).count() << '\n';
}
constexpr std::uint64_t kMagic=0x515641434d4d0001ULL;
struct alignas(64) Header {
  std::uint64_t magic=kMagic, bytes=0;
  std::atomic<std::uint32_t> remaining{0};
};
static_assert(std::atomic<std::uint32_t>::is_always_lock_free);
[[noreturn]] void fail(const char* operation) {
  throw std::system_error(errno,std::generic_category(),operation);
}
std::size_t mapping_size(std::size_t bytes) {
  if (bytes==0 || bytes>static_cast<std::size_t>(std::numeric_limits<std::int64_t>::max())-sizeof(Header))
    throw std::invalid_argument("invalid multimodal shared-memory length");
  return bytes+sizeof(Header);
}
} // namespace
struct MultimodalSharedMemory::Region {
  int fd=-1;
  void* mapping=nullptr;
  std::size_t size=0;
  ~Region() {
#ifdef __linux__
    if(mapping) ::munmap(mapping,size);
#endif
    if(fd>=0) ::close(fd);
  }
};
MultimodalSharedMemory::MultimodalSharedMemory(Copy copy):copy_(std::move(copy)) {
  if(!copy_) throw std::invalid_argument("multimodal shared-memory export needs a copy operation");
}
void MultimodalSharedMemory::collect() {
  std::erase_if(exports_,[](const auto& region) {
    return static_cast<Header*>(region->mapping)->remaining.load(std::memory_order_acquire)==0;
  });
}
void MultimodalSharedMemory::share(MultimodalProcessorOutput& output,
    std::uint32_t readers) {
  if(!readers) throw std::invalid_argument("multimodal shared-memory export needs readers");
  trace_transport("validate_begin",0);
  output.validate();
  trace_transport("collect_begin",0);
  collect();
  trace_transport("collect_end",0);
  const auto first=exports_.size();
  // Stage everything before replacing input buffers: failed allocation must
  // leave a request's original features usable and release all partial work.
  std::vector<MultimodalBuffer> staged;
  try {
    for(const auto& item:output.mm_items) {
      const auto& source=item.feature.data;
      if(source.empty()) { staged.emplace_back(); continue; }
#ifdef __linux__
      trace_transport("allocate_begin",source.size());
      auto region=std::make_shared<Region>();
      region->size=mapping_size(source.size());
      region->fd=static_cast<int>(::syscall(SYS_memfd_create,"qvac-grid-mm",
          MFD_CLOEXEC|MFD_ALLOW_SEALING));
      if(region->fd<0) fail("create multimodal shared-memory descriptor");
      if(::ftruncate(region->fd,static_cast<off_t>(region->size))<0)
        fail("size multimodal shared-memory descriptor");
      const int allocation=::posix_fallocate(region->fd,0,static_cast<off_t>(region->size));
      if(allocation) { errno=allocation; fail("reserve multimodal shared-memory pages"); }
      region->mapping=::mmap(nullptr,region->size,PROT_READ|PROT_WRITE,MAP_SHARED,region->fd,0);
      if(region->mapping==MAP_FAILED) { region->mapping=nullptr; fail("map multimodal shared memory"); }
      auto* header=new(region->mapping) Header;
      header->bytes=source.size();
      trace_transport("copy_begin",source.size());
      copy_(static_cast<char*>(region->mapping)+sizeof(Header),source.data(),source.size());
      trace_transport("copy_end",source.size());
      header->remaining.store(readers,std::memory_order_release);
      if(::fcntl(region->fd,F_ADD_SEALS,F_SEAL_GROW|F_SEAL_SHRINK|F_SEAL_SEAL)<0)
        fail("seal multimodal shared-memory size");
      MultimodalBuffer buffer;
      buffer.mapping_=region;
      buffer.mapped_data_=reinterpret_cast<const std::byte*>(region->mapping)+sizeof(Header);
      buffer.mapped_size_=source.size();
      buffer.handle_={static_cast<std::uint64_t>(::getpid()),static_cast<std::uint64_t>(region->fd)};
      staged.push_back(std::move(buffer));
      exports_.push_back(std::move(region));
#else
      throw std::runtime_error("multimodal shared-memory transport requires Linux memfd");
#endif
    }
  } catch(...) { exports_.resize(first); throw; }
  for(std::size_t i=0;i<staged.size();++i) output.mm_items[i].feature.data=std::move(staged[i]);
  trace_transport("share_end",0);
}
MultimodalBuffer MultimodalSharedMemory::open(MultimodalBuffer::SharedHandle handle,
    std::size_t bytes) {
#ifdef __linux__
  if(!handle.process_id || handle.process_id>std::numeric_limits<pid_t>::max() ||
      handle.descriptor>std::numeric_limits<int>::max())
    throw std::invalid_argument("invalid multimodal shared-memory handle");
  auto region=std::make_shared<Region>();
  region->size=mapping_size(bytes);
  const auto path="/proc/"+std::to_string(handle.process_id)+"/fd/"+std::to_string(handle.descriptor);
  region->fd=::open(path.c_str(),O_RDWR|O_CLOEXEC);
  if(region->fd<0) fail("open multimodal shared-memory handle");
  struct stat info{};
  if(::fstat(region->fd,&info)<0) fail("stat multimodal shared-memory handle");
  const int seals=::fcntl(region->fd,F_GET_SEALS);
  if(!S_ISREG(info.st_mode) || info.st_size!=static_cast<off_t>(region->size) ||
      seals<0 || (seals&(F_SEAL_GROW|F_SEAL_SHRINK))!=(F_SEAL_GROW|F_SEAL_SHRINK))
    throw std::invalid_argument("invalid multimodal shared-memory storage/size");
  region->mapping=::mmap(nullptr,region->size,PROT_READ|PROT_WRITE,MAP_PRIVATE,region->fd,0);
  if(region->mapping==MAP_FAILED) { region->mapping=nullptr; fail("map private multimodal feature"); }
  auto* header=static_cast<Header*>(region->mapping);
  if(header->magic!=kMagic || header->bytes!=bytes)
    throw std::invalid_argument("invalid multimodal shared-memory header");
  void* shared=::mmap(nullptr,sizeof(Header),PROT_READ|PROT_WRITE,MAP_SHARED,region->fd,0);
  if(shared==MAP_FAILED) fail("map multimodal shared-memory reader counter");
  auto& remaining=static_cast<Header*>(shared)->remaining;
  auto count=remaining.load(std::memory_order_acquire);
  while(count && !remaining.compare_exchange_weak(count,count-1,
      std::memory_order_acq_rel,std::memory_order_acquire)) {}
  ::munmap(shared,sizeof(Header));
  if(!count) throw std::invalid_argument("multimodal shared-memory handle already consumed");
  MultimodalBuffer buffer;
  buffer.mapped_data_=reinterpret_cast<const std::byte*>(region->mapping)+sizeof(Header);
  buffer.mapping_=std::move(region);
  buffer.mapped_size_=bytes;
  buffer.handle_=handle;
  return buffer;
#else
  throw std::runtime_error("multimodal shared-memory transport requires Linux memfd");
#endif
}
} // namespace qvac_grid
