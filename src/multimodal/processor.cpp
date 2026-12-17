#include "qvac_grid/multimodal/multimodal_processor.h"

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <thread>
#include <cstdlib>
#include <iostream>
#include <syncstream>

namespace qvac_grid {
namespace {
// Native callbacks own their inputs and are thread safe. Unlike Python's
// decode process pool, these workers need no interpreter/process isolation.
class Executor {
 public:
  explicit Executor(std::size_t count) {
    if (!count) throw std::invalid_argument("multimodal worker count must be positive");
    try {
      for (std::size_t i=0; i<count; ++i) workers_.emplace_back([this] {
        for (;;) {
          std::function<void()> job;
          {
            std::unique_lock lock(mutex_);
            changed_.wait(lock,[&] { return stopping_ || !jobs_.empty(); });
            if (jobs_.empty()) return;
            job=std::move(jobs_.front()); jobs_.pop_front();
          }
          job();
        }
      });
    } catch (...) { shutdown(); throw; }
  }
  ~Executor() { shutdown(); }
  template<class F> auto submit(F job) {
    using Result=std::invoke_result_t<F>;
    auto task=std::make_shared<std::packaged_task<Result()>>(std::move(job));
    auto future=task->get_future().share();
    {
      std::lock_guard lock(mutex_);
      if (stopping_) throw std::runtime_error("multimodal processor is shutting down");
      jobs_.emplace_back([task] { (*task)(); });
    }
    changed_.notify_one(); return future;
  }
 private:
  void shutdown() {
    { std::lock_guard lock(mutex_); stopping_=true; }
    changed_.notify_all();
    for (auto& worker:workers_) if (worker.joinable()) worker.join();
  }
  std::mutex mutex_;
  std::condition_variable changed_;
  bool stopping_=false;
  std::deque<std::function<void()>> jobs_;
  std::vector<std::thread> workers_;
};
template<class T> T await(const std::shared_future<T>& future,
    const std::function<bool()>& cancelled) {
  if (!cancelled) return future.get();
  do {
    if (cancelled()) throw std::runtime_error("multimodal request cancelled");
  } while (future.wait_for(std::chrono::milliseconds(5))!=std::future_status::ready);
  return future.get();
}
std::size_t artifact_bytes(const MultimodalDataItem& item,
    const std::string& key,const std::string& digest) {
  std::size_t bytes=item.feature.data.size()+key.size()+digest.size()+sizeof(item.hash);
  for (const auto& [name,tensor]:item.model_specific_data) bytes+=name.size()+tensor.data.size();
  return bytes;
}
std::string artifact_key(const ImageData& image,const std::string& digest,
    const std::string& fingerprint) {
  auto options=image.options;
  // ImageData.detail is normalized by OpenAI's protocol; raw /generate
  // mapping options keep their original spelling in image.options.
  if (auto it=options.find("detail"); it!=options.end() &&
      it->second.is_string() && it->second.string()=="auto") options.erase(it);
  return build_mm_artifact_key(digest,"image",fingerprint,json::Value(std::move(options)));
}
} // namespace

struct MultimodalProcessor::Impl {
  MultimodalProcessorOptions options;
  std::shared_ptr<const MultimodalProcessorModel> model;
  MultimodalPreprocessCache cache;
  // Destruction drains processors (which may await IO) before IO/cache/model.
  Executor io, processors;
  Impl(MultimodalProcessorOptions o,std::shared_ptr<const MultimodalProcessorModel> m)
      :options(std::move(o)),model(std::move(m)),cache(options.cache_bytes),
       io(options.io_workers),processors(options.processor_workers) {
    if (!model || !options.load) throw std::invalid_argument("multimodal processor requires model and media loader");
    if (cache.enabled() && options.fingerprint.empty())
      throw std::invalid_argument("multimodal cache requires processor fingerprint");
  }
};
MultimodalProcessor::MultimodalProcessor(MultimodalProcessorOptions options,
    std::shared_ptr<const MultimodalProcessorModel> model)
    :impl_(std::make_unique<Impl>(std::move(options),std::move(model))) {}
MultimodalProcessor::~MultimodalProcessor() = default;
void MultimodalProcessor::clear_preprocess_cache() { impl_->cache.clear(); }
MultimodalPreprocessCache::Stats MultimodalProcessor::cache_stats() const { return impl_->cache.stats(); }

MultimodalProcessorOutput MultimodalProcessor::process(
    const std::vector<std::uint32_t>& ids,const std::vector<ImageData>& images,
    const std::function<bool()>& cancelled) {
  auto& p=*impl_;
  const bool tracing=std::getenv("QVAC_GRID_SCHEDULER_TRACE")!=nullptr;
  auto trace=[&](const char* phase) {
    if (tracing) std::osyncstream(std::cerr) << "mm_ingress phase=" << phase
        << " thread=" << std::this_thread::get_id() << " time_ns="
        << std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count() << '\n';
  };
  trace("processor_begin");
  const auto image_count=std::count_if(images.begin(),images.end(),[](const auto& item) { return item.modality=="image"; });
  const auto video_count=std::count_if(images.begin(),images.end(),[](const auto& item) { return item.modality=="video"; });
  if (p.options.image_limit && image_count>*p.options.image_limit)
    throw std::invalid_argument("Too many image items in the request");
  if (p.options.video_limit && video_count>*p.options.video_limit)
    throw std::invalid_argument("Too many video items in the request");
  if (video_count) {
    // Requests containing video take the uncached path. Keep the existing
    // worker/pool/lifetime boundary, including cancellation of a waiter without
    // abandoning worker-owned media or CUDA allocations.
    std::vector<std::shared_future<std::any>> decoded;
    for (const auto& media:images) decoded.push_back(p.io.submit([model=p.model,load=p.options.load,media] {
      return model->decode_media(media,load(media.url));
    }));
    auto computed=p.processors.submit([model=p.model,decoded] {
      std::vector<std::any> media;
      for (const auto& future:decoded) media.push_back(future.get());
      return model->prepare_artifact_batch(media);
    });
    auto items=await(computed,cancelled);
    for (auto& item:items) if (!p.options.fingerprint.empty())
      item.bind_processor_fingerprint(p.options.fingerprint);
    auto result=p.model->compose(ids,std::move(items));
    trace("processor_end");
    return result;
  }
  using Value=MultimodalPreprocessCache::Value;
  std::vector<Value> artifacts(images.size());
  std::vector<std::shared_future<std::string>> snapshots(images.size());
  for (std::size_t i=0; i<images.size(); ++i) {
    if (p.cache.enabled() && p.options.trust_content_hashes && images[i].content_hash)
      artifacts[i]=p.cache.get_if_present(artifact_key(images[i],*images[i].content_hash,p.options.fingerprint));
    if (!artifacts[i]) snapshots[i]=p.io.submit([load=p.options.load,url=images[i].url] { return load(url); });
  }
  std::vector<MultimodalPreprocessCache::Lookup> lookups(images.size());
  std::vector<std::size_t> misses;
  std::vector<std::shared_future<std::any>> decoded;
  std::vector<std::string> digests,bytes(images.size()),keys(images.size()),source_digests(images.size());
  // Finish snapshots/hash validation before claiming any miss.
  // Cancelling here cannot poison another request's single-flight producer.
  for (std::size_t i=0; i<images.size(); ++i) {
    if (artifacts[i]) continue;
    bytes[i]=await(snapshots[i],cancelled);
    if (p.cache.enabled()) {
      source_digests[i]=mm_content_digest(bytes[i]);
      if (images[i].content_hash && *images[i].content_hash!=source_digests[i])
        throw std::invalid_argument("content hash mismatch for media_data["+std::to_string(i)+"]");
      keys[i]=artifact_key(images[i],source_digests[i],p.options.fingerprint);
    }
  }
  trace("snapshots_end");
  try {
    for (std::size_t i=0; i<images.size(); ++i) {
      if (artifacts[i]) continue;
      if (p.cache.enabled()) {
        lookups[i]=p.cache.lookup_or_claim(keys[i]);
        if (!lookups[i].should_compute()) continue;
        digests.push_back(source_digests[i]);
      } else {
        // Qwen3.5's uncached branch hashes features, without artifact-key or
        // caller-hash work. The model decides that branch's feature identity.
        digests.emplace_back();
      }
      misses.push_back(i);
      decoded.push_back(p.io.submit([model=p.model,bytes=std::move(bytes[i])] { return model->decode(bytes); }));
    }
  } catch (...) {
    for (auto& miss:lookups) if (miss.should_compute()) p.cache.fail_miss(miss,std::current_exception());
    throw;
  }
  std::shared_future<std::vector<Value>> computed;
  if (!misses.empty()) {
    // Own the miss handles and decoded futures independently of this caller.
    try { computed=p.processors.submit([&p,lookups,misses,decoded,digests] {
      std::size_t completed=0;
      try {
        std::vector<std::any> media;
        for (const auto& future:decoded) media.push_back(future.get());
        auto items=p.model->prepare_artifact_batch(media);
        if (items.size()!=misses.size()) throw std::runtime_error("processor artifact count does not match media");
        std::vector<Value> values;
        for (std::size_t j=0; j<items.size(); ++j) {
          if (!items[j].offsets.empty()) throw std::runtime_error("preprocess artifact contains prompt offsets");
          if(p.cache.enabled()) p.model->identify_artifact(items[j],lookups[misses[j]].key);
          if(!p.options.fingerprint.empty()) items[j].bind_processor_fingerprint(p.options.fingerprint);
          if(p.cache.enabled() && !items[j].identity) items[j].resolve_input_identity();
          values.push_back(std::make_shared<const MultimodalDataItem>(std::move(items[j])));
        }
        for (std::size_t j=0; j<values.size(); ++j) if (p.cache.enabled()) {
          const auto& miss=lookups[misses[j]];
          p.cache.complete_miss(miss,values[j],artifact_bytes(*values[j],miss.key,digests[j]));
          ++completed;
        }
        return values;
      } catch (...) {
        for (std::size_t j=completed; j<misses.size(); ++j) {
          const auto& miss=lookups[misses[j]];
          if (miss.should_compute()) p.cache.fail_miss(miss,std::current_exception());
        }
        throw;
      }
    }); } catch (...) {
      for (auto i:misses) if (lookups[i].should_compute()) p.cache.fail_miss(lookups[i],std::current_exception());
      throw;
    }
  }
  if (computed.valid()) {
    auto values=await(computed,cancelled);
    for (std::size_t j=0; j<misses.size(); ++j) artifacts[misses[j]]=std::move(values[j]);
  }
  for (std::size_t i=0; i<artifacts.size(); ++i)
    if (!artifacts[i]) artifacts[i]=await(lookups[i].future,cancelled);
  std::vector<MultimodalDataItem> items;
  for (const auto& artifact:artifacts) items.push_back(*artifact);
  auto result=p.model->compose(ids,std::move(items));
  trace("processor_end");
  return result;
}
} // namespace qvac_grid
