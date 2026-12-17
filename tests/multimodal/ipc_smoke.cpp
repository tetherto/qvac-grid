#include "qvac_grid/scheduler/scheduler_ipc.h"
#include "qvac_grid/multimodal/multimodal_preprocess_cache.h"
#include "qvac_grid/multimodal/multimodal_shared_memory.h"
#include <iostream>
#include <chrono>
#include <thread>
#include <unistd.h>
#define MSGPACK_NO_BOOST
#include <msgpack.hpp>
#include <tuple>

namespace ipc=qvac_grid::scheduler_ipc;
void check(bool value,const char* message) { if(!value) throw std::runtime_error(message); }
int main() {
  try {
    qvac_grid::MultimodalDataItem item;item.set_hash(UINT64_MAX);
    item.feature={"float32",{1},{std::byte{0},std::byte{0},std::byte{0},std::byte{0}}};item.offsets={{1,4}};
    qvac_grid::MultimodalProcessorOutput mm{{item},{1,2,2,2,2,3},{},2,1,3,std::vector<std::int64_t>(18),0};
    mm.padded_input_ids=qvac_grid::pad_mm_tokens(mm.input_ids,mm.mm_items);
    const auto& original=mm.mm_items[0].feature.data;
    auto shared=mm;
    const auto& alias=shared.mm_items[0].feature.data;
    check(original.data()==alias.data(),"request copy cloned CPU feature storage");
    shared.mm_items[0].feature.data.set(0,std::byte{23});
    check(original[0]==std::byte{0} && alias[0]==std::byte{23},
        "request mutation changed shared artifact bytes");
    check(original.data()!=alias.data(),"mutable feature access did not detach");
    shared.mm_items[0].feature.data.clear();
    check(original.size()==4,"cancelled request freed cached feature storage");
    // The optimized codec must retain v1's byte-for-byte wire format.
    using TensorWire=std::tuple<std::string,std::vector<std::int64_t>,std::string>;
    using ItemWire=std::tuple<std::string,std::uint64_t,std::string,
        std::array<std::int64_t,4>,std::vector<std::array<std::int64_t,2>>,
        TensorWire,std::map<std::string,TensorWire>>;
    using OutputWire=std::tuple<unsigned,std::vector<ItemWire>,
        std::vector<std::int64_t>,std::vector<std::int64_t>,
        std::int64_t,std::int64_t,std::int64_t,std::vector<std::int64_t>,std::int64_t>;
    msgpack::sbuffer legacy;
    msgpack::pack(legacy,OutputWire{1,{{item.modality,item.hash,"",item.pad_values,
        item.offsets,{"float32",{1},std::string(4,'\0')},{}}},mm.input_ids,
        mm.padded_input_ids,2,1,3,mm.mrope_positions,0});
    auto packed=qvac_grid::serialize_multimodal(mm);
    check(packed.size()==legacy.size() && std::memcmp(packed.data(),legacy.data(),packed.size())==0,
        "multimodal v1 wire format changed");
    check(qvac_grid::write_multimodal(mm)==packed.size(),"multimodal size pass changed wire length");
    std::vector<std::byte> streamed;
    qvac_grid::write_multimodal(mm,[&](std::span<const std::byte> bytes) {
      streamed.insert(streamed.end(),bytes.begin(),bytes.end());
    });
    check(streamed==packed,"enclosing-frame writer changed v1 bytes");
    auto owned=qvac_grid::deserialize_multimodal(packed);
    std::fill(packed.begin(),packed.end(),std::byte{255});
    check(owned==mm,"multimodal decode retained borrowed wire bytes");
    // Raw processor outputs cross IPC without hashing; each scheduler resolves
    // the same bytes before prefix lookup, preserving supplied cache identities.
    auto raw=mm;
    raw.mm_items[0].hash=0;raw.mm_items[0].pad_values={};
    raw.padded_input_ids=raw.input_ids;
    auto unresolved=qvac_grid::deserialize_multimodal(qvac_grid::serialize_multimodal(raw));
    check(unresolved==raw && !unresolved.mm_items[0].has_pad_values(),
        "transport eagerly hashed raw multimodal features");
    unresolved.finalize();
    check(unresolved.mm_items[0].identity.has_value() &&
        unresolved.padded_input_ids==qvac_grid::pad_mm_tokens(unresolved.input_ids,unresolved.mm_items),
        "scheduler feature hash/padding differs from eager identity");
    const auto resolved=unresolved;unresolved.finalize();
    check(unresolved==resolved,"scheduler finalized a feature twice");
    auto supplied=mm;supplied.mm_items[0].set_hash(0);
    supplied.padded_input_ids=qvac_grid::pad_mm_tokens(supplied.input_ids,supplied.mm_items);
    supplied.finalize();
    check(supplied.mm_items[0].hash==0 && supplied.mm_items[0].has_pad_values(),
        "resolved zero feature hash was recomputed");
    auto partial=raw;partial.mm_items[0].pad_values[1]=7;
    bool partial_rejected=false;
    try {partial.finalize();} catch(const std::invalid_argument&) {partial_rejected=true;}
    check(partial_rejected,"partially initialized feature identity accepted");
    ipc::TokenizedGenerateReqInput request;request.request_id="image";request.prompt_token_ids={1,2,2,2,2,3};request.mm_inputs=mm;
    auto text=request;text.request_id="text";text.mm_inputs.reset();
    ipc::SchedulerStep step{7,{ipc::BatchTokenizedGenerateReqInput{{request,text}},ipc::AbortReq{"image"}}};
    check(std::get<ipc::SchedulerStep>(ipc::decode(ipc::encode(step)))==step,"rank broadcast changed mixed image/text batch");
#ifdef __linux__
    qvac_grid::MultimodalSharedMemory transport;
    auto shared_request=request;
    transport.share(*shared_request.mm_inputs,2);
    auto rank_zero=std::get<ipc::TokenizedGenerateReqInput>(ipc::decode(ipc::encode(shared_request)));
    check(rank_zero==request,"shared frontend ingress changed request");
    // Rank zero forwards the original handle, without another feature copy.
    ipc::SchedulerStep shared_step{7,{ipc::BatchTokenizedGenerateReqInput{{rank_zero,text}},ipc::AbortReq{"image"}}};
    check(std::get<ipc::SchedulerStep>(ipc::decode(ipc::encode(shared_step)))==step,
        "nested shared handle changed follower request/abort");
    transport.collect();
    check(transport.pending()==0,"nested shared readers were not reclaimed");
    transport.share(raw,2);
    const auto shared_raw=qvac_grid::serialize_multimodal(raw);
    auto raw_rank0=qvac_grid::deserialize_multimodal(shared_raw);
    auto raw_rank1=qvac_grid::deserialize_multimodal(shared_raw);
    raw_rank0.finalize();raw_rank1.finalize();
    check(raw_rank0==resolved && raw_rank1==resolved,
        "rank-local shared feature finalization changed identity");
    transport.collect();
    check(transport.pending()==0,"unresolved shared feature readers leaked");
#endif
    ipc::Context context;
    ipc::Socket receiver(context,ipc::SocketType::Pull),sender(context,ipc::SocketType::Push);
    const char* scratch=std::getenv("TMPDIR");
    if(!scratch) {std::cout<<"QVAC_GRID_TEST_SKIPPED: TMPDIR required\n";return 0;}
    const auto endpoint="ipc://"+(std::filesystem::path(scratch)/("mm-"+std::to_string(getpid())+".sock")).string();
    const auto encoded_step=ipc::encode(step);
    ipc::Socket disconnected(context,ipc::SocketType::Push);
    check(!disconnected.try_send_encoded(encoded_step),"disconnected nonblocking send accepted a message");
    auto send_encoded=[&](const auto& bytes) {
      const auto deadline=std::chrono::steady_clock::now()+std::chrono::seconds(3);
      while(!sender.try_send_encoded(bytes)) {
        check(std::chrono::steady_clock::now()<deadline,"encoded send retry timed out");
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
      }
    };
    receiver.bind(endpoint);sender.connect(endpoint);send_encoded(encoded_step);
    step.inputs.clear();request.mm_inputs.reset();mm.mm_items.clear();
    auto copied=std::get<ipc::SchedulerStep>(receiver.receive());
    send_encoded(encoded_step);
    check(std::get<ipc::SchedulerStep>(receiver.receive())==copied,"reused encoded step changed frame/epoch/ownership");
    auto batch=std::get<ipc::BatchTokenizedGenerateReqInput>(copied.inputs[0]);
    check(batch.batch[0].mm_inputs->mm_items[0].hash==UINT64_MAX,"cancelled producer changed follower memory");
    auto bad=batch.batch[0];bad.prompt_token_ids[0]=99;
    bool rejected=false;try {ipc::validate(bad);} catch(const std::invalid_argument&) {rejected=true;}
    check(rejected,"original and padded token namespaces conflated");
    // A normal large image can exceed the old control-frame ceiling. Its
    // bytes are fragmented for transport and still delivered atomically.
    auto large=batch.batch[0];
    auto& feature=large.mm_inputs->mm_items[0].feature;
    feature.data.resize(ipc::kMaximumFrameBytes+64);
    feature.shape={static_cast<std::int64_t>(feature.data.size()/4)};
    feature.data.set(feature.data.size()-1,std::byte{127});
    const auto encoded_large=ipc::encode(large);send_encoded(encoded_large);
    auto received=std::get<ipc::TokenizedGenerateReqInput>(receiver.receive());
    check(received==large,"large multimodal feature fragments changed content");
    send_encoded(encoded_large);
    check(std::get<ipc::TokenizedGenerateReqInput>(receiver.receive())==large,"reused multipart payload changed content");
    ipc::SchedulerStep nested_large{8,{ipc::BatchTokenizedGenerateReqInput{{large,text}}}};
    const auto nested_wire=ipc::encode(nested_large);
    send_encoded(nested_wire);
    check(std::get<ipc::SchedulerStep>(receiver.receive())==nested_large,
        "direct nested feature writer changed multipart batch");

    qvac_grid::MultimodalPreprocessCache cache(8,2);
    auto value=std::make_shared<const qvac_grid::MultimodalDataItem>(item);
    auto miss=cache.lookup_or_claim("a"),joined=cache.lookup_or_claim("a");
    check(miss.should_compute() && joined.joined && !joined.should_compute(),"duplicate cache miss not joined");
    cache.complete_miss(miss,value,4);
    check(joined.future.get()==value && cache.get("a")==value,"shared cache result lost");
    auto stale=cache.lookup_or_claim("stale");cache.clear();
    auto fresh=cache.lookup_or_claim("stale");cache.complete_miss(stale,value,4);
    check(cache.stats().entries==0,"pre-flush work repopulated cache");
    auto again=cache.lookup_or_claim("stale");check(again.joined,"old completion removed new generation miss");
    cache.complete_miss(fresh,value,4);check(again.future.get()==value,"new generation result lost");
    for(auto key:{"b","c"}) {auto m=cache.lookup_or_claim(key);cache.complete_miss(m,value,4);}
    check(!cache.get("stale") && cache.stats().evictions==1 && cache.stats().size_bytes==8,"cache LRU budget changed");
    auto fail=cache.lookup_or_claim("failure"),wait=cache.lookup_or_claim("failure");
    cache.fail_miss(fail,std::make_exception_ptr(std::invalid_argument("bad media")));
    rejected=false;try {(void)wait.future.get();} catch(const std::invalid_argument&) {rejected=true;}
    check(rejected && cache.lookup_or_claim("failure").should_compute(),"failed media poisoned cache");
    qvac_grid::MultimodalPreprocessCache disabled(0);
    auto d=disabled.lookup_or_claim("a");disabled.complete_miss(d,value,4);check(!disabled.get("a"),"disabled cache retained artifact");
    std::cout << "multimodal rank IPC/cache lifecycle: pass\n";return 0;
  } catch(const std::exception& e) {std::cerr<<e.what()<<'\n';return 1;}
}
