#include "qvac_grid/multimodal/multimodal_processor.h"
#include <atomic>
#include <iostream>
#include <thread>

namespace {
using namespace qvac_grid;
void check(bool condition,const char* message) { if (!condition) throw std::runtime_error(message); }
class Model final : public MultimodalProcessorModel {
 public:
  mutable std::atomic<int> decodes=0,prepares=0;
  mutable std::atomic<bool> block=false,entered=false;
  std::any decode(std::string_view bytes) const override { ++decodes; return std::string(bytes); }
  std::any decode_media(const ImageData&,std::string_view bytes) const override { return decode(bytes); }
  std::vector<MultimodalDataItem> prepare_artifact_batch(const std::vector<std::any>& media) const override {
    ++prepares; entered=true;
    while (block) std::this_thread::yield();
    std::vector<MultimodalDataItem> items;
    for (const auto& m:media) {
      const auto bytes=std::any_cast<std::string>(m);
      if (bytes=="error") throw std::invalid_argument("decode failure");
      MultimodalDataItem item;
      item.feature={"uint8",{static_cast<std::int64_t>(bytes.size())},{}};
      for (char c:bytes) item.feature.data.push_back(static_cast<std::byte>(c));
      items.push_back(std::move(item));
    }
    return items;
  }
  MultimodalProcessorOutput compose(const std::vector<std::uint32_t>& ids,
      std::vector<MultimodalDataItem> items) const override {
    MultimodalProcessorOutput out;
    out.input_ids.assign(ids.begin(),ids.end()); out.mm_items=std::move(items);
    for (std::size_t i=0; i<out.mm_items.size(); ++i) out.mm_items[i].offsets={{{static_cast<std::int64_t>(i),static_cast<std::int64_t>(i)}}};
    out.padded_input_ids=pad_mm_tokens(out.input_ids,out.mm_items);
    return out;
  }
};
template<class F> void until(F predicate) {
  const auto deadline=std::chrono::steady_clock::now()+std::chrono::seconds(10);
  while (!predicate()) {
    if (std::chrono::steady_clock::now()>deadline) throw std::runtime_error("worker synchronization timed out");
    std::this_thread::yield();
  }
}
} // namespace
int main() {
  try {
    auto model=std::make_shared<Model>();
    std::atomic<int> loads=0;
    std::string current="old";
    MultimodalProcessorOptions options;
    options.processor_workers=2; options.io_workers=4; options.cache_bytes=4096;
    options.fingerprint=mm_content_digest("processor");
    options.load=[&](std::string_view url) { ++loads; return url=="mutable"?current:std::string(url); };
    MultimodalProcessor processor(options,model);
    const std::vector<ImageData> images{{"first"},{"second"},{"first"}};
    auto first=processor.process({1,2,3},images);
    check(model->decodes==2 && model->prepares==1,"duplicate misses not batched/deduplicated");
    auto reordered=processor.process({7,8,9},{{"second"},{"first"},{"first"}});
    check(model->decodes==2 && loads==6,"untrusted cache hit did not reload source bytes");
    check(first.mm_items[0].hash==reordered.mm_items[1].hash &&
        first.mm_items[1].hash==reordered.mm_items[0].hash,"artifact identity depends on prompt/order");
    check(reordered.mm_items[1].offsets.front()[0]==1,"cache retained request offsets");
    auto wrong=images; wrong[0].content_hash=mm_content_digest("different");
    bool rejected=false;
    try { processor.process({1,2,3},wrong); } catch (const std::invalid_argument&) { rejected=true; }
    check(rejected,"untrusted content hash was not verified");
    auto original=processor.process({1},{{"mutable"}});
    current="new";
    auto changed=processor.process({1},{{"mutable"}});
    check(original.mm_items[0].hash!=changed.mm_items[0].hash,"changed bytes at one URL reused identity");
    ImageData option{"first"}; option.options.emplace("unknown",json::parse("1"));
    auto integer=processor.process({1},{option});
    option.options.at("unknown")=json::parse("1.0");
    auto floating=processor.process({1},{option});
    check(integer.mm_items[0].identity==floating.mm_items[0].identity,
        "media identity does not follow the source-config/actual-feature contract");
    model->block=true; model->entered=false;
    const auto joins=processor.cache_stats().singleflight_joins;
    std::atomic<bool> cancel=false;
    auto producer=std::async(std::launch::async,[&] {
      try { processor.process({1},{{"shared"}},[&] { return cancel.load(); }); return false; }
      catch (const std::runtime_error&) { return true; }
    });
    until([&] { return model->entered.load(); });
    auto waiter=std::async(std::launch::async,[&] { return processor.process({9},{{"shared"}}); });
    until([&] { return processor.cache_stats().singleflight_joins>joins; });
    cancel=true; check(producer.get(),"caller cancellation did not return");
    processor.clear_preprocess_cache(); model->block=false;
    auto result=waiter.get();
    check(result.mm_items.size()==1 && processor.cache_stats().entries==0,"cancel/flush lost waiter or retained stale work");
    model->entered=false;
    processor.process({1},{{"shared"}});
    check(model->entered,"flush did not require fresh preprocessing");
    for (int i=0; i<2; ++i) {
      rejected=false;
      try { processor.process({1},{{"error"}}); } catch (const std::invalid_argument&) { rejected=true; }
      check(rejected,"failed producer did not propagate its exception");
    }
    options.trust_content_hashes=true;
    MultimodalProcessor trusted(options,model);
    trusted.process({1},{{"trusted"}});
    const int before=loads;
    ImageData alias{"unavailable"}; alias.content_hash=mm_content_digest("trusted");
    trusted.process({1},{alias}); check(loads==before,"trusted hash hit fetched media");
    options.cache_bytes=0; options.image_limit=1;
    MultimodalProcessor disabled(options,model);
    const int prior=model->decodes;
    auto raw=disabled.process({1},{{"first"}}); disabled.process({1},{{"first"}});
    check(!raw.mm_items[0].has_pad_values() && raw.padded_input_ids==raw.input_ids,
        "uncached processor hashed raw features before scheduler admission");
    raw.finalize();
    check(raw.mm_items[0].has_pad_values() && raw.mm_items[0].identity.has_value(),
        "scheduler did not resolve uncached feature identity");
    check(model->decodes==prior+2 && !disabled.cache_stats().entries,"disabled cache retained artifacts");
    rejected=false;
    try { disabled.process({1,2},{{"first"},{"second"}}); } catch (const std::invalid_argument&) { rejected=true; }
    check(rejected,"image limit was not enforced");
    options.cache_bytes=4096;options.image_limit=1;options.video_limit=1;
    MultimodalProcessor videos(options,model);
    ImageData video{"clip"};video.modality="video";
    const auto video_decodes=model->decodes.load();
    videos.process({1,2},{{"image"},video});videos.process({3,4},{{"image"},video});
    check(model->decodes==video_decodes+4 && videos.cache_stats().entries==0,
        "mixed video request reused the image artifact cache");
    rejected=false;
    try {videos.process({1,2},{video,video});} catch(const std::invalid_argument&) {rejected=true;}
    check(rejected,"video limit was not enforced independently of image limit");
    model->block=true;model->entered=false;cancel=false;
    auto cancelled_video=std::async(std::launch::async,[&] {
      try {videos.process({1},{video},[&]{return cancel.load();});return false;}
      catch(const std::runtime_error&) {return true;}
    });
    until([&]{return model->entered.load();});cancel=true;
    check(cancelled_video.get(),"video waiter cancellation did not return");
    model->block=false;videos.clear_preprocess_cache();
    check(videos.process({1},{video}).mm_items.size()==1,"video cancellation poisoned a later request");
    std::cout << "multimodal executor/cache lifecycle: pass\n";
    return 0;
  } catch (const std::exception& error) { std::cerr << error.what() << '\n'; return 1; }
}
