#pragma once

#include "qvac_grid/multimodal/multimodal.h"
#include <future>
#include <list>
#include <memory>
#include <mutex>
#include <unordered_map>

namespace qvac_grid {
// Prompt-independent, CPU-only storage of preprocessed multimodal items.
// A miss handle owns the shared result. Cancelling a caller drops only its
// handle; the producer and other waiters retain the computation's lifetime.
class MultimodalPreprocessCache {
 public:
  using Value = std::shared_ptr<const MultimodalDataItem>;
  struct Lookup {
    std::string key;
    std::shared_future<Value> future;
    std::shared_ptr<std::promise<Value>> producer;
    std::uint64_t generation = 0;
    bool hit = false, joined = false;
    bool should_compute() const { return static_cast<bool>(producer); }
  };
  struct Stats {
    std::size_t entries=0, size_bytes=0, hits=0, misses=0, evictions=0, singleflight_joins=0;
  };
  explicit MultimodalPreprocessCache(std::size_t max_size_bytes,std::size_t max_entries=8192)
      :max_size_bytes_(max_size_bytes),max_entries_(max_entries) {
    if(!max_entries) throw std::invalid_argument("max_entries must be positive");
  }
  bool enabled() const { return max_size_bytes_>0; }
  Value get(const std::string& key) {
    std::lock_guard lock(mutex_);
    auto it=entries_.find(key);
    if(it==entries_.end()) { ++stats_.misses; return {}; }
    ++stats_.hits; lru_.splice(lru_.end(),lru_,it->second.position);
    return it->second.value;
  }
  Value get_if_present(const std::string& key) {
    std::lock_guard lock(mutex_);
    auto it=entries_.find(key);
    if(it==entries_.end()) return {};
    ++stats_.hits; lru_.splice(lru_.end(),lru_,it->second.position);
    return it->second.value;
  }
  Lookup lookup_or_claim(const std::string& key) {
    std::lock_guard lock(mutex_);
    if(enabled()) {
      if(auto it=entries_.find(key);it!=entries_.end()) {
        ++stats_.hits; lru_.splice(lru_.end(),lru_,it->second.position);
        std::promise<Value> promise; promise.set_value(it->second.value);
        return {key,promise.get_future().share(),{},generation_,true,false};
      }
      ++stats_.misses;
      if(auto it=inflight_.find(key);it!=inflight_.end() && it->second.generation==generation_) {
        ++stats_.singleflight_joins;
        auto result=it->second; result.producer.reset(); result.joined=true; return result;
      }
    }
    Lookup result{key,{},std::make_shared<std::promise<Value>>(),generation_};
    result.future=result.producer->get_future().share();
    if(enabled()) inflight_[key]=result;
    return result;
  }
  void complete_miss(const Lookup& miss,Value value,std::size_t size_bytes) {
    if(!miss.producer) throw std::invalid_argument("only the computing caller can complete a cache miss");
    {
      std::lock_guard lock(mutex_);
      if(enabled() && miss.generation==generation_ && size_bytes<=max_size_bytes_) {
        erase(miss.key);
        while(!entries_.empty() && (stats_.size_bytes>max_size_bytes_-size_bytes || entries_.size()>=max_entries_)) {
          erase(lru_.front()); ++stats_.evictions;
        }
        lru_.push_back(miss.key);
        entries_.emplace(miss.key,Entry{value,size_bytes,std::prev(lru_.end())});
        stats_.size_bytes+=size_bytes;
      }
      release(miss);
    }
    miss.producer->set_value(std::move(value));
  }
  void fail_miss(const Lookup& miss,std::exception_ptr error) {
    if(!miss.producer) throw std::invalid_argument("only the computing caller can fail a cache miss");
    { std::lock_guard lock(mutex_); release(miss); }
    miss.producer->set_exception(error);
  }
  void clear() {
    std::lock_guard lock(mutex_); entries_.clear(); lru_.clear(); stats_.size_bytes=0; ++generation_;
  }
  Stats stats() const {
    std::lock_guard lock(mutex_); auto result=stats_; result.entries=entries_.size(); return result;
  }
 private:
  struct Entry { Value value; std::size_t size_bytes; std::list<std::string>::iterator position; };
  void erase(const std::string& key) {
    auto it=entries_.find(key);
    if(it!=entries_.end()) { stats_.size_bytes-=it->second.size_bytes; lru_.erase(it->second.position); entries_.erase(it); }
  }
  void release(const Lookup& miss) {
    auto it=inflight_.find(miss.key);
    if(it!=inflight_.end() && it->second.producer==miss.producer) inflight_.erase(it);
  }
  const std::size_t max_size_bytes_,max_entries_;
  mutable std::mutex mutex_;
  std::uint64_t generation_=0;
  Stats stats_;
  std::list<std::string> lru_;
  std::unordered_map<std::string,Entry> entries_;
  std::unordered_map<std::string,Lookup> inflight_;
};
} // namespace qvac_grid
