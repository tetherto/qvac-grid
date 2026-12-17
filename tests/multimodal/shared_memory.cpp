#include "qvac_grid/multimodal/multimodal_shared_memory.h"
#include <cerrno>
#include <fcntl.h>
#include <iostream>
#include <sys/wait.h>
#include <unistd.h>

using namespace qvac_grid;
void check(bool value,const char* message) {
  if(!value) throw std::runtime_error(message);
}
template<class F> void rejects(F&& call,const char* message) {
  bool failed=false;
  try { call(); } catch(const std::exception&) { failed=true; }
  check(failed,message);
}
int main() {
#ifndef __linux__
  std::cout<<"QVAC_GRID_TEST_SKIPPED: Linux memfd required\n"; return 0;
#else
  try {
    MultimodalDataItem item;
    item.set_hash(123);
    item.feature={"float32",{262144},std::vector<std::byte>(1048576,std::byte{21})};
    item.offsets={{1,4}};
    MultimodalProcessorOutput source{{item},{1,2,2,2,2,3},{},2,1,3,{},0};
    source.padded_input_ids=pad_mm_tokens(source.input_ids,source.mm_items);
    std::size_t copied=0;
    MultimodalSharedMemory sender([&](void* destination,const void* source,std::size_t bytes) {
      copied+=bytes;
      std::memcpy(destination,source,bytes);
    });
    auto exported=source;
    rejects([&]{ sender.share(exported,0); },"zero-reader export accepted");
    sender.share(exported,3);
    check(copied==item.feature.data.size(),"export bypassed supplied tensor copy");
    auto handle=exported.mm_items[0].feature.data.shared_handle();
    const auto wire=serialize_multimodal(exported);
    check(wire.size()<1024,"shared frame contains feature bytes");
    check(write_multimodal(exported)==wire.size(),"shared size pass changed length");
    check(sender.pending()==1,"sender lost outstanding export");
    rejects([&]{ MultimodalSharedMemory::open(handle,item.feature.data.size()+1); },
        "malformed shared size accepted");
    // No request or caller buffer keeps the sender's descriptor alive now.
    exported={};
    for(int reader=0;reader<2;++reader) {
      const auto pid=::fork();
      check(pid>=0,"fork failed");
      if(!pid) {
        // Prove this is cross-process handle opening, not fork inheritance.
        ::close(static_cast<int>(handle.descriptor));
        try {
          auto owned=deserialize_multimodal(wire);
          check(owned==source,"cross-process shared feature changed");
          auto copy=owned;
          copy.mm_items[0].feature.data.set(0,std::byte{99});
          check(owned==source,"receiver mutation changed another handle");
          check(!copy.mm_items[0].feature.data.shared_handle().process_id,
              "mutated feature retained stale transport handle");
          copy={};
          check(owned==source,"cancelled alias freed live receiver storage");
          ::_exit(0);
        } catch(const std::exception& e) { std::cerr<<e.what()<<'\n'; ::_exit(1); }
      }
      int status=0;
      check(::waitpid(pid,&status,0)==pid && WIFEXITED(status) && WEXITSTATUS(status)==0,
          "cross-process shared-memory reader failed");
      sender.collect();
      check(sender.pending()==1,"sender closed before every rank opened");
    }
    auto owned=deserialize_multimodal(wire);
    rejects([&]{ deserialize_multimodal(wire); },"shared handle consumed too many times");
    sender.collect();
    check(sender.pending()==0,"completed shared export not reclaimed");
    check(::fcntl(static_cast<int>(handle.descriptor),F_GETFD)==-1 && errno==EBADF,
        "completed sender descriptor leaked");
    check(owned==source,"sender cleanup invalidated private mapping");
    auto detached=owned;
    detached.mm_items[0].feature.data.resize(8);
    check(owned==source && detached.mm_items[0].feature.data.size()==8,
        "mapped buffer resize did not detach");
    owned.mm_items[0].feature.data.assign(owned.mm_items[0].feature.data.begin(),
        owned.mm_items[0].feature.data.end());
    check(owned==source && !owned.mm_items[0].feature.data.shared_handle().process_id,
        "assign from mapped storage failed");
    MultimodalBuffer::SharedHandle cancelled;
    {
      MultimodalSharedMemory session;
      auto abandoned=source;
      session.share(abandoned,4);
      cancelled=abandoned.mm_items[0].feature.data.shared_handle();
      abandoned={};
      check(session.pending()==1,"unconsumed feature not owned by session");
    }
    check(::fcntl(static_cast<int>(cancelled.descriptor),F_GETFD)==-1 && errno==EBADF,
        "shutdown leaked cancelled/unconsumed export");
    rejects([&]{ MultimodalSharedMemory::open({},4); },"invalid shared handle accepted");
    rejects([&]{ MultimodalSharedMemory invalid(nullptr); },"missing copy operation accepted");
    MultimodalSharedMemory failed([](void*,const void*,std::size_t) {
      throw std::runtime_error("copy failed");
    });
    auto unchanged=source;
    rejects([&]{ failed.share(unchanged,1); },"copy failure ignored");
    check(failed.pending()==0 && unchanged==source &&
        !unchanged.mm_items[0].feature.data.shared_handle().process_id,
        "failed copy retained export or changed caller features");
    std::cout<<"multimodal shared-memory handles/COW/reclamation: pass\n";
    return 0;
  } catch(const std::exception& e) { std::cerr<<e.what()<<'\n'; return 1; }
#endif
}
