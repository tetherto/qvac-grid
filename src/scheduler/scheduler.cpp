#include "qvac_grid/scheduler/scheduler.h"
#include "qvac_grid/managers/admission_budget.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace qvac_grid {

ReqList::~ReqList() {
  for (const auto& req : items_)
    if (req->owner_list == this) req->owner_list = nullptr;
}

void ReqList::compact() const {
  if (!num_left_) return;
  std::erase_if(items_, [this](const auto& req) { return req->owner_list != this; });
  num_left_ = 0;
}

const ReqList::Items& ReqList::items() const {
  compact();
  return items_;
}

bool ReqList::contains(const ReqPtr& req) const noexcept {
  return req && req->owner_list == this;
}

void ReqList::leave(const ReqPtr& req) noexcept {
  if (contains(req)) {
    req->owner_list = nullptr;
    ++num_left_;
  }
}

void ReqList::reorder(Items items) {
  compact();
  std::unordered_set<const Req*> seen;
  for (const auto& req : items)
    if (!contains(req) || !seen.insert(req.get()).second)
      throw std::logic_error("request-list reorder changed its requests");
  if (items.size() != items_.size())
    throw std::logic_error("request-list reorder changed its size");
  items_ = std::move(items);
}

void move_requests(const ReqList::Items& input, ReqList& destination,
                   std::optional<std::size_t> at) {
  // Copy before compacting: callers may pass the source's own items().
  auto reqs = input;
  if (reqs.empty()) return;
  std::unordered_set<const Req*> seen;
  for (const auto& req : reqs) {
    if (!req || !seen.insert(req.get()).second)
      throw std::logic_error("request-list move contains a null or duplicate request");
    if (destination.contains(req))
      throw std::logic_error("request " + req->rid + " is already in destination list");
  }
  destination.compact();
  const auto position = at.value_or(destination.items_.size());
  if (position > destination.items_.size())
    throw std::out_of_range("request-list insertion position");
  // Allocate before dropping any owner, including when a row rejoins after
  // a lazy leave. No partially moved list if allocation throws.
  destination.items_.reserve(destination.items_.size() + reqs.size());
  for (const auto& req : reqs)
    if (req->owner_list) req->owner_list->leave(req);
  destination.items_.insert(destination.items_.begin() + position, reqs.begin(), reqs.end());
  for (const auto& req : reqs) req->owner_list = &destination;
}

void RequestRetirer::settle_output(const ReqPtr& req) noexcept {
  if (req && req->owner_list) req->owner_list->leave(req);
}

ResourceRelease RequestRetirer::retract(const ReqPtr& req) {
  if (!req) return {};
  ResourceRelease release{
      .rid = req->rid,
      .kv_tokens = req->kv.kv_allocated_len,
      .request_slots = req->kv.holds_kv() ? 1 : 0,
      .recurrent_slots = req->kv.holds_recurrent() ? 1 : 0,
  };
  req->kv.mark_released();
  return release;
}

ResourceRelease RequestRetirer::release(const ReqPtr& req) {
  settle_output(req);
  return retract(req);
}

std::chrono::duration<double> request_timeout_from_environment(const char *name) {
  const char *value = std::getenv(name);
  if (value == nullptr || *value == '\0') {
    return std::chrono::duration<double>::zero();
  }
  std::size_t consumed = 0;
  const std::string text(value);
  const double seconds = std::stod(text, &consumed);
  if (consumed != text.size() || !std::isfinite(seconds)) {
    throw std::invalid_argument(std::string(name) +
                                " must be a finite number of seconds");
  }
  return seconds > 0.0 ? std::chrono::duration<double>(seconds)
                       : std::chrono::duration<double>::zero();
}
namespace {

void require_page_size(std::int64_t page_size) {
  if (page_size <= 0) {
    throw std::invalid_argument("scheduler page_size must be positive");
  }
}

std::int64_t ceil_page(std::int64_t value, std::int64_t page_size) {
  if (value <= 0) {
    return 0;
  }
  return ((value + page_size - 1) / page_size) * page_size;
}

bool same_req(const ReqPtr &lhs, const ReqPtr &rhs) {
  return lhs && rhs && lhs.get() == rhs.get();
}

bool rid_matches(const ReqPtr &req, const std::string &rid, bool all) {
  return req && (all || req->rid.starts_with(rid));
}

template <typename Result>
std::unordered_map<std::string, Result>
index_results(const std::vector<Result> &results) {
  std::unordered_map<std::string, Result> indexed;
  for (const Result &result : results) {
    if (!indexed.emplace(result.rid, result).second) {
      throw std::invalid_argument("duplicate scheduler result id");
    }
  }
  return indexed;
}

} // namespace

void ReqKvInfo::mark_released() noexcept {
  req_pool_idx.reset();
  recurrent_pool_idx.reset();
  request_slot_reserved = false;
  recurrent_slot_reserved = false;
  cache_protected_len = 0;
  kv_committed_len = 0;
  kv_allocated_len = 0;
}

Req::Req(std::string request_id, std::vector<SchedulerTokenId> input_ids,
         std::int64_t requested_new_tokens)
    : rid(std::move(request_id)), origin_input_ids(std::move(input_ids)),
      max_new_tokens(requested_new_tokens) {
  if (rid.empty() || origin_input_ids.empty() || max_new_tokens < 0) {
    throw std::invalid_argument("invalid scheduler request");
  }
}

std::int64_t Req::prompt_length() const noexcept {
  return static_cast<std::int64_t>(origin_input_ids.size());
}

std::int64_t Req::sequence_length() const noexcept {
  return prompt_length() + static_cast<std::int64_t>(output_ids.size());
}

std::int64_t Req::remaining_new_tokens() const noexcept {
  return std::max<std::int64_t>(
      max_new_tokens - static_cast<std::int64_t>(output_ids.size()), 0);
}

bool Req::next_output_finishes_by_length() const noexcept {
  return max_new_tokens <= 0 ||
         output_ids.size() >= static_cast<std::uint64_t>(max_new_tokens - 1);
}

void Req::set_extend_range(std::int64_t begin, std::int64_t end) {
  if (begin < 0 || end < begin || end > sequence_length()) {
    throw std::invalid_argument("invalid scheduler extend range");
  }
  extend_range = ExtendRange{begin, end};
}

bool Req::needs_host_load_back() const noexcept {
  return host_hit_length > 0 || mamba_host_hit_length > 0 ||
      std::any_of(window_host_hit_lengths.begin(), window_host_hit_lengths.end(),
                  [](const auto& hit) { return hit.second > 0; });
}

std::int64_t Req::fulfilled_storage_hit_len(std::int64_t prefix_len) const noexcept {
  if (!storage_hit_start) return std::min(prefix_len, storage_hit_length);
  return std::max<std::int64_t>(
      0, std::min(prefix_len, *storage_hit_start + storage_hit_length) - *storage_hit_start);
}

CachedPrefixTiers split_cached_prefix_by_tier(std::int64_t prefix_len, std::int64_t host_hit_len,
                                              std::int64_t storage_hit_len,
                                              std::optional<std::int64_t> storage_hit_start,
                                              bool host_hit_is_storage) {
  host_hit_len = std::min(prefix_len, host_hit_len);
  const auto host_start = prefix_len - host_hit_len;
  CachedPrefixTiers tiers;
  if (!storage_hit_start) {
    if (host_hit_is_storage) {
      tiers.storage = host_hit_len;
    } else {
      tiers.storage = std::min(host_hit_len, storage_hit_len);
      tiers.host = host_hit_len - tiers.storage;
    }
  } else {
    const auto storage_end = *storage_hit_start + storage_hit_len;
    tiers.storage = std::max<std::int64_t>(
        0, std::min(prefix_len, storage_end) - std::max<std::int64_t>(0, *storage_hit_start));
    const auto storage_in_host = std::max<std::int64_t>(
        0, std::min(prefix_len, storage_end) - std::max(host_start, *storage_hit_start));
    tiers.host = host_hit_is_storage ? 0 : host_hit_len - storage_in_host;
  }
  tiers.device = prefix_len - tiers.host - tiers.storage;
  return tiers;
}

void Req::reset_for_retract() noexcept {
  ++retraction_count;
  kv.mark_released();
  num_matched_prefix_tokens = 0;
  host_hit_length = mamba_host_hit_length = host_loaded_length = 0;
  // Re-queued after retraction: the storage prefetch state starts over.
  storage_prefetch_retry_attempts = 0;
  storage_prefetch_last_match_len.reset();
  window_host_hit_lengths.clear();
  extend_range.reset();
  retracted_stain = true;
}

std::int64_t ScheduleBatch::compute_extend_num_tokens() const noexcept {
  std::int64_t total = 0;
  for (const std::int64_t length : extend_lens) {
    total += length;
  }
  return total;
}

void ScheduleBatch::convert_decode_to_extend() {
  const auto bs = batch_size();
  if (forward_mode != ForwardMode::DECODE || seq_lens.size() < bs)
    throw std::invalid_argument("decode-to-extend requires prepared decode sequence lengths");
  std::vector<std::int64_t> prefixes;
  std::vector<std::int32_t> worker_prefixes;
  prefixes.reserve(bs); worker_prefixes.reserve(bs);
  for (std::size_t i = 0; i < bs; ++i) {
    if (seq_lens[i] <= 0 || seq_lens[i] - 1 > std::numeric_limits<std::int32_t>::max())
      throw std::invalid_argument("decode-to-extend prefix exceeds worker metadata range");
    prefixes.push_back(seq_lens[i] - 1);
    worker_prefixes.push_back(static_cast<std::int32_t>(seq_lens[i] - 1));
  }
  // Request fill IDs are not refreshed here: this prepared worker view already
  // owns the decode tokens/slots; the original plan owns request results.
  forward_mode = ForwardMode::EXTEND;
  chunked_req.reset();
  prefix_lens = std::move(prefixes);
  extend_lens.assign(bs, 1);
  extend_prefix_lens = std::move(worker_prefixes);
  extend_seq_lens = std::vector<std::int32_t>(bs, 1);
  extend_num_tokens = static_cast<std::int64_t>(bs);
  extend_logprob_start_lens = std::vector<std::int32_t>(bs, 0);
  is_prefill_only = false;
}

std::int64_t decode_kv_tokens_required(
    std::int64_t committed_len, std::int64_t allocated_len,
    std::int64_t page_size, std::int64_t reserve_tokens) {
  require_page_size(page_size);
  if (reserve_tokens <= 0 || committed_len < 0 || allocated_len < 0)
    throw std::invalid_argument("decode reserve must be positive and KV lengths nonnegative");
  if (reserve_tokens == 1)
    return committed_len % page_size == 0 ? page_size : 0;
  return std::max(ceil_page(committed_len + reserve_tokens, page_size) -
                      ceil_page(allocated_len, page_size),
                  std::int64_t{0});
}

std::int64_t
ScheduleBatch::new_tokens_required_next_decode(
    std::int64_t page_size, std::int64_t reserve_tokens) const {
  require_page_size(page_size);
  if (reserve_tokens <= 0)
    throw std::invalid_argument("decode reserve must be positive");
  std::int64_t required = 0;
  for (const ReqPtr &req : reqs) {
    if (!req) {
      continue;
    }
    required += decode_kv_tokens_required(
        req->kv.kv_committed_len,
        req->kv.cache_protected_len + req->kv.kv_allocated_len,
        page_size, reserve_tokens);
  }
  return required;
}

void ScheduleBatch::filter_finished(const ReqPtr &excluded) {
  if (spec_info) {
    std::vector<std::int64_t> keep;
    for (std::size_t i = 0; i < reqs.size(); ++i)
      if (reqs[i] && !reqs[i]->finished() && !same_req(reqs[i], excluded))
        keep.push_back(static_cast<std::int64_t>(i));
    filter_batch(keep);
    return;
  }
  reqs.erase(std::remove_if(reqs.begin(), reqs.end(),
                            [&](const ReqPtr &req) {
                              return !req || req->finished() ||
                                     same_req(req, excluded);
                            }),
             reqs.end());
}

void ScheduleBatch::filter_finished(const std::vector<ReqPtr> &excluded) {
  std::unordered_set<const Req*> removed;
  for (const auto &req : excluded) removed.insert(req.get());
  if (spec_info) {
    std::vector<std::int64_t> keep;
    for (std::size_t i = 0; i < reqs.size(); ++i)
      if (reqs[i] && !reqs[i]->finished() && !removed.contains(reqs[i].get()))
        keep.push_back(static_cast<std::int64_t>(i));
    filter_batch(keep);
    return;
  }
  std::erase_if(reqs, [&](const ReqPtr &req) {
    return !req || req->finished() || removed.contains(req.get());
  });
}

void ScheduleBatch::filter_batch(std::span<const std::int64_t> keep) {
  // Deliberately leaves stale tensors when all rows are dropped, and skips
  // even reordered indices when their count equals the batch size.
  if (keep.empty()) {
    reqs.clear();
    return;
  }
  if (keep.size() == reqs.size()) return;
  std::vector<ReqPtr> retained;
  retained.reserve(keep.size());
  for (auto i : keep) retained.push_back(reqs.at(i));
  reqs = std::move(retained);
  if (spec_info) spec_info->filter_batch(keep);
}

std::vector<ReqPtr> reqs_finishing_inflight(
    const ScheduleBatch &batch, const ScheduleBatch &queued_batch) {
  std::unordered_set<const Req*> queued;
  for (const auto &req : queued_batch.reqs) queued.insert(req.get());
  std::vector<ReqPtr> finishing;
  for (const auto &req : batch.reqs)
    if (req && queued.contains(req.get()) && req->next_output_finishes_by_length())
      finishing.push_back(req);
  return finishing;
}

bool prefill_admission_blocked(const ScheduleBatch &running,
                               const SchedulerConfig &config) {
  if (config.enable_priority_preemption) return false;
  const auto unfinished = static_cast<std::size_t>(std::count_if(
      running.reqs.begin(), running.reqs.end(),
      [](const ReqPtr &req) { return req && !req->finished(); }));
  const bool batch_is_full =
      running.batch_is_full && unfinished == running.reqs.size();
  return unfinished >= config.max_running_requests ||
         (batch_is_full && !config.prefill.sliding_window_size.has_value());
}

std::vector<ReqPtr> Scheduler::filter_finishing_inflight(
    const ScheduleBatch &queued_batch) {
  auto finishing = reqs_finishing_inflight(running_batch_, queued_batch);
  if (!finishing.empty()) {
    move_requests(finishing, deferred_);
    running_batch_.filter_finished(finishing);
    running_batch_.batch_is_full = false;
  }
  return finishing;
}

bool Scheduler::drop_finished_planned_decode_rows(ScheduleBatch &planned) {
  if (planned.forward_mode != ForwardMode::DECODE) return false;
  std::unordered_set<std::string> dropped;
  for (const ReqPtr &req : planned.reqs)
    if (req && req->finished()) dropped.insert(req->rid);
  if (dropped.empty()) return false;
  const auto prune = [&](ScheduleBatch &batch) {
    // filter_batch keeps speculative metadata aligned with the kept rows.
    std::vector<std::int64_t> keep;
    for (std::size_t i = 0; i < batch.reqs.size(); ++i)
      if (!batch.reqs[i] || !dropped.contains(batch.reqs[i]->rid))
        keep.push_back(static_cast<std::int64_t>(i));
    batch.filter_batch(keep);
    std::erase_if(batch.reservations, [&](const ResourceReservation &reservation) {
      return dropped.contains(reservation.rid);
    });
  };
  prune(planned);
  if (inflight_batch_ && inflight_batch_->forward_mode == ForwardMode::DECODE) {
    prune(*inflight_batch_);
    if (inflight_batch_->reqs.empty()) inflight_batch_.reset();
  }
  std::erase_if(running_batch_.reqs, [&](const ReqPtr &req) {
    return req && dropped.contains(req->rid);
  });
  running_batch_.batch_is_full = false;
  return planned.reqs.empty();
}

void ScheduleBatch::merge_batch(const ScheduleBatch &other) {
  reqs.insert(reqs.end(), other.reqs.begin(), other.reqs.end());
  prefix_lens.insert(prefix_lens.end(), other.prefix_lens.begin(),
                     other.prefix_lens.end());
  extend_lens.insert(extend_lens.end(), other.extend_lens.begin(),
                     other.extend_lens.end());
  reservations.insert(reservations.end(), other.reservations.begin(),
                      other.reservations.end());
  num_prefill_reqs += other.num_prefill_reqs;
  batch_is_full = batch_is_full || other.batch_is_full;
  contains_last_prefill_chunk =
      contains_last_prefill_chunk && other.contains_last_prefill_chunk;
  if (spec_info) {
    if (!other.spec_info)
      throw std::logic_error("speculative batch merge requires both inputs");
    spec_info->merge_batch(*other.spec_info);
  }
}

SchedulePolicy::SchedulePolicy(SchedulePolicyKind policy,
                               bool enable_priority_scheduling,
                               bool schedule_low_priority_values_first,
                               std::uint64_t random_seed)
    : random_(random_seed), policy_(policy), enable_priority_scheduling_(enable_priority_scheduling),
      low_priority_values_first_(schedule_low_priority_values_first) {}

void SchedulePolicy::calc_priority(
    std::vector<ReqPtr> &queue, const PrefixObserver &observe,
    const ScheduleBatch *running, std::uint64_t processed,
    const DfsOrder &dfs_order) const {
  auto active = policy_;
  if (queue.size() > 128 && (active == SchedulePolicyKind::kLongestPrefixMatch ||
                            active == SchedulePolicyKind::kHrrn))
    active = SchedulePolicyKind::kFcfs;
  const bool aware = active == SchedulePolicyKind::kLongestPrefixMatch ||
                     active == SchedulePolicyKind::kHrrn || active == SchedulePolicyKind::kDfsWeight;
  std::unordered_set<std::string> deferred;
  if (aware) {
    std::vector<std::pair<std::string, std::vector<SchedulerTokenId>>> inserted;
    for (const auto &req : queue) {
      auto device_prefix_len = req->num_matched_prefix_tokens;
      if (observe) {
        const auto hit = observe(*req);
        req->num_matched_prefix_tokens = hit.matched_tokens;
        req->last_node = hit.last_node;
        device_prefix_len = hit.device_prefix_len.value_or(hit.matched_tokens);
      }
      if (device_prefix_len > 32) continue;
      auto tokens = req->origin_input_ids;
      tokens.insert(tokens.end(), req->output_ids.begin(), req->output_ids.end());
      bool duplicate = false;
      for (const auto &[key, prefix] : inserted) {
        if (key != req->extra_key) continue;
        std::size_t length = 0;
        while (length < std::min(tokens.size(), prefix.size()) && tokens[length] == prefix[length]) ++length;
        if (length >= 32) { duplicate = true; break; }
      }
      if (duplicate) deferred.insert(req->rid);
      else inserted.emplace_back(req->extra_key, std::move(tokens));
    }
  }
  const auto priority_less = [&](const ReqPtr &a, const ReqPtr &b) {
    if (!a->priority) return false;
    if (!b->priority) return true;
    return low_priority_values_first_ ? *a->priority < *b->priority : *a->priority > *b->priority;
  };
  if (active == SchedulePolicyKind::kRandom) {
    for (std::size_t i = queue.size(); i > 1; --i) std::swap(queue[i-1], queue[random_.below(i)]);
  } else if (active == SchedulePolicyKind::kDfsWeight) {
    if (!dfs_order) throw std::logic_error("dfs-weight requires prefix cache traversal");
    const auto order = dfs_order(queue);
    const auto original = queue;
    if (order.size() != queue.size()) throw std::logic_error("invalid dfs-weight order");
    for (std::size_t i = 0; i < order.size(); ++i) queue[i] = original.at(order[i]);
  } else if (active == SchedulePolicyKind::kRoutingKey) {
    std::unordered_map<std::string, std::size_t> counts;
    if (running) for (const auto &req : running->reqs) if (!req->routing_key.empty()) ++counts[req->routing_key];
    if (counts.empty()) return;
    std::stable_sort(queue.begin(), queue.end(), [&](const auto &a, const auto &b) {
      const auto ac = counts.contains(a->routing_key) ? counts.at(a->routing_key) : 0;
      const auto bc = counts.contains(b->routing_key) ? counts.at(b->routing_key) : 0;
      return ac != bc ? ac > bc : a->routing_key < b->routing_key;
    });
  } else if (active == SchedulePolicyKind::kLongestPrefixMatch) {
    std::stable_sort(queue.begin(), queue.end(), [&](const auto &a, const auto &b) {
      if (deferred.contains(a->rid) != deferred.contains(b->rid)) return !deferred.contains(a->rid);
      return !deferred.contains(a->rid) && a->num_matched_prefix_tokens > b->num_matched_prefix_tokens;
    });
  } else if (active == SchedulePolicyKind::kHrrn) {
    const auto score = [&](const ReqPtr &r) {
      if (deferred.contains(r->rid)) return -std::numeric_limits<double>::infinity();
      const auto uncached = std::max<std::int64_t>(0, r->prompt_length() - r->num_matched_prefix_tokens);
      if (!uncached) return std::numeric_limits<double>::infinity();
      return double(processed > r->arrival_processed_tokens ? processed-r->arrival_processed_tokens : 0) / uncached;
    };
    std::stable_sort(queue.begin(), queue.end(), [&](const auto &a, const auto &b) {
      const auto as = score(a), bs = score(b);
      return as != bs ? as > bs : a->rid < b->rid;
    });
  } else if (active == SchedulePolicyKind::kLongestOutput) {
    std::stable_sort(queue.begin(), queue.end(), [&](const auto &a, const auto &b) {
      if (enable_priority_scheduling_ && a->priority != b->priority) return priority_less(a,b);
      return a->max_new_tokens > b->max_new_tokens;
    });
  } else if (policy_ == SchedulePolicyKind::kFcfs && enable_priority_scheduling_) {
    std::stable_sort(queue.begin(), queue.end(), [&](const auto &a, const auto &b) {
      if (a->priority != b->priority) return priority_less(a,b);
      if (a->wait_queue_entry_time != b->wait_queue_entry_time) return a->wait_queue_entry_time < b->wait_queue_entry_time;
      return a->queue_sequence < b->queue_sequence;
    });
  }
}

PrefillAdder::PrefillAdder(PrefillConfig config, ResourceObservation resources,
                           const ScheduleBatch &running_batch,
                           const AdmissionHooks *hooks,
                           PrefillDelayerPass delayer)
    : config_(std::move(config)), resources_(resources),
      running_batch_(running_batch), hooks_(hooks), delayer_(delayer),
      rem_input_tokens_(config_.max_prefill_tokens -
                        config_.mixed_decode_tokens),
      rem_prefill_workspace_tokens_(
          resources_.available_prefill_workspace_tokens -
          config_.mixed_decode_tokens),
      rem_chunk_tokens_(config_.chunked_prefill_size),
      rem_total_token_offset_(
          static_cast<double>(config_.mixed_decode_tokens)),
      cur_rem_token_offset_(config_.mixed_decode_tokens) {
  require_page_size(config_.page_size);
  if (config_.max_prefill_tokens < 0 || config_.mixed_decode_tokens < 0) {
    throw std::invalid_argument("negative prefill budget");
  }
  if (rem_chunk_tokens_) {
    *rem_chunk_tokens_ -= config_.mixed_decode_tokens;
  }
  for (const ReqPtr &req : running_batch_.reqs) {
    if (req && !req->finished()) {
      rem_total_token_offset_ += running_future_tokens(*req);
    }
  }
}

double PrefillAdder::running_future_tokens(const Req &req) const {
  // Fixed-length requests cannot benefit from an early-EOS estimate.
  const double ratio = req.ignore_eos ? 1.0 : config_.new_token_ratio;
  return static_cast<double>(
             std::min(req.remaining_new_tokens(), kClipMaxNewTokens)) * ratio;
}

ResourceObservation PrefillAdder::observed() const {
  return hooks_ && hooks_->observe_resources ? hooks_->observe_resources()
                                             : resources_;
}

double PrefillAdder::rem_total_tokens_exact() const {
  return static_cast<double>(observed().schedulable_kv_tokens()) -
         rem_total_token_offset_;
}

std::int64_t PrefillAdder::rem_total_tokens() const {
  return static_cast<std::int64_t>(rem_total_tokens_exact());
}

std::int64_t PrefillAdder::cur_rem_tokens() const {
  return observed().schedulable_kv_tokens() - cur_rem_token_offset_;
}

std::int64_t PrefillAdder::rem_swa_tokens() const {
  const ResourceObservation now = observed();
  return now.available_swa_tokens + now.evictable_swa_tokens -
         rem_swa_token_offset_;
}

std::int64_t
PrefillAdder::ceil_paged_tokens(std::int64_t tokens) const noexcept {
  return ceil_page(tokens, config_.page_size);
}

std::int64_t PrefillAdder::swa_reserved_tokens(
    std::int64_t extend_input_len, std::int64_t max_new_tokens) const {
  // A request adds extend + decode tokens to its own window, at most a
  // window, plus a page of slack.
  return std::min(extend_input_len + max_new_tokens,
                  *config_.sliding_window_size) +
         config_.page_size;
}

std::int64_t PrefillAdder::swa_budget_for_req(
    std::int64_t extend_input_len, std::int64_t max_new_tokens,
    std::int64_t host_hit) const {
  // The chunk allocation past the window that stays locked, plus the
  // reserved window.
  const std::int64_t alloc =
      rem_chunk_tokens_ ? std::min(extend_input_len, *rem_chunk_tokens_)
                        : extend_input_len;
  return std::max(alloc - *config_.sliding_window_size, std::int64_t{0}) +
         swa_reserved_tokens(extend_input_len, max_new_tokens) +
         ceil_paged_tokens(host_hit);
}

std::int64_t PrefillAdder::swa_chunk_cap(std::int64_t max_new_tokens,
                                        std::int64_t host_hit) const {
  // The largest page-aligned chunk that keeps the post-chunk window below
  // rem_swa_tokens; 0 when not even a page fits.
  const std::int64_t cap =
      rem_swa_tokens() - swa_reserved_tokens(0, max_new_tokens) -
      ceil_paged_tokens(host_hit);
  if (cap <= 0) return 0;
  return cap / config_.page_size * config_.page_size;
}

bool PrefillAdder::swa_req_never_fits(std::int64_t extend_input_len,
                                      std::int64_t max_new_tokens,
                                      std::int64_t host_hit) const {
  return swa_budget_for_req(extend_input_len, max_new_tokens, host_hit) >=
         config_.swa_pool_tokens;
}

AddReqResult PrefillAdder::budget_state() const {
  // schedule_policy.py budget_state: a waiting chunked request closes the pass.
  bool no_token = chunked_req_waits_ || rem_total_tokens_exact() <= 0 ||
                  cur_rem_tokens() <= 0;
  if (!no_token && is_hybrid_swa()) no_token = rem_swa_tokens() <= 0;
  if (no_token) {
    return AddReqResult::kNoToken;
  }
  if (rem_input_tokens_ <= 0 || rem_prefill_workspace_tokens_ <= 0 ||
      (rem_chunk_tokens_ && *rem_chunk_tokens_ <= 0)) {
    return AddReqResult::kOther;
  }
  return AddReqResult::kContinue;
}

ResourceReservation PrefillAdder::reservation_for(const Req &req,
                                                  std::int64_t extend_len,
                                                  std::int64_t end,
                                                  std::int64_t max_new_tokens,
                                                  bool continuation) const {
  const std::int64_t protected_len = req.kv.kv_allocated_len == 0
                                         ? end - extend_len
                                         : req.kv.cache_protected_len;
  const std::int64_t target_owned =
      ceil_page(end - protected_len, config_.page_size);
  const bool owns_request = req.kv.holds_kv();
  const bool owns_recurrent = req.kv.holds_recurrent();
  (void)continuation;
  const std::int64_t owned_growth =
      std::max(target_owned - req.kv.kv_allocated_len, std::int64_t{0});
  return ResourceReservation{
      .rid = req.rid,
      .budget_kv_tokens =
          ceil_page(extend_len, config_.page_size) + config_.page_size,
      .actual_kv_tokens = owned_growth,
      .budget_swa_tokens =
          is_hybrid_swa()
              ? swa_budget_for_req(ceil_page(extend_len, config_.page_size),
                                   max_new_tokens)
              : 0,
      .actual_swa_tokens = is_hybrid_swa() ? owned_growth : 0,
      .future_tokens = max_new_tokens,
      .request_slots = owns_request ? 0 : 1,
      .recurrent_slots =
          resources_.available_recurrent_slots >= 0 && !owns_recurrent ? 1 : 0,
      .prefill_workspace_tokens = extend_len,
  };
}

void PrefillAdder::account_admission(const ReqPtr &req,
                                     const ResourceReservation &reservation,
                                     std::int64_t extend_len) {
  // The prefill budget update. The SWA budget was computed with the chunk
  // budget before this admission takes from it.
  rem_total_token_offset_ += static_cast<double>(
      reservation.budget_kv_tokens + reservation.future_tokens);
  cur_rem_token_offset_ += reservation.budget_kv_tokens;
  // Compute charge: the raw extend under exact chunk fill, otherwise the
  // page-rounded extend. The KV budgets above stay page-rounded.
  const std::int64_t compute_charge =
      config_.exact_chunk_fill ? extend_len : ceil_page(extend_len, config_.page_size);
  rem_input_tokens_ -= compute_charge;
  rem_prefill_workspace_tokens_ -= extend_len;
  rem_swa_token_offset_ += reservation.budget_swa_tokens;
  if (rem_chunk_tokens_) {
    *rem_chunk_tokens_ -= compute_charge;
  }
  used_request_slots_ += reservation.request_slots;
  used_recurrent_slots_ += reservation.recurrent_slots;
  can_run_list_.push_back(req);
  reservations_.push_back(reservation);
}

bool PrefillAdder::delayer_allows_prefill() {
  return !delayer_.single_pass ||
         delayer_.single_pass->negotiate_should_allow_prefill(
             true, static_cast<std::int64_t>(running_batch_.reqs.size()),
             delayer_.max_prefill_bs, delayer_.max_running_requests,
             delayer_.waiting_queue_len);
}

AddReqResult PrefillAdder::add_one_req(const ReqPtr &req, bool has_chunked_req) {
  if (!req || req->finished() ||
      (config_.max_prefill_requests &&
       can_run_list_.size() >= *config_.max_prefill_requests)) {
    return AddReqResult::kOther;
  }
  if (chunked_req_waits_) {
    return AddReqResult::kNoToken;
  }
  std::int64_t prefix = std::clamp<std::int64_t>(
      req->num_matched_prefix_tokens, 0, req->sequence_length());
  std::int64_t candidate = req->sequence_length() - prefix;
  // A page-aligned full hit has no logits. Recompute the last page instead
  // of stalling the waiting queue. The live request then shares every
  // earlier locked page.
  if (candidate <= 0 && req->remaining_new_tokens() > 0 &&
      config_.page_size > 0 &&
      req->sequence_length() >= config_.page_size &&
      req->sequence_length() % config_.page_size == 0) {
    prefix = req->sequence_length() - config_.page_size;
    req->num_matched_prefix_tokens = prefix;
    candidate = config_.page_size;
  }
  if (candidate <= 0) {
    return AddReqResult::kOther;
  }
  const std::int64_t remaining_new =
      std::min(req->remaining_new_tokens(), kClipMaxNewTokens);
  // A strict boundary, and the first gate is not page-rounded.
  const std::int64_t total_tokens =
      candidate + remaining_new + config_.page_size;
  if (static_cast<double>(total_tokens) >= rem_total_tokens_exact()) {
    return AddReqResult::kNoToken;
  }

  // Selection counts device + promised host tokens, but the FULL budget above
  // still prices the entire unmaterialized input. Selection has no DMA or
  // ownership side effects and can run again after a declined load.
  const std::int64_t device_prefix = prefix;
  struct Selection {
    std::int64_t prefix, end, future;
    ResourceReservation reservation;
  };
  const auto select = [&](std::int64_t host_hit, std::int64_t window_hit,
                          Selection& result) -> AddReqResult {
    const auto selected_prefix = device_prefix + host_hit;
    const auto input = req->sequence_length() - selected_prefix;
    if (input <= 0) return AddReqResult::kOther;
    if (static_cast<double>(total_tokens) >= rem_total_tokens_exact())
      return AddReqResult::kNoToken;
    const auto paged_input = ceil_page(input, config_.page_size);
    std::optional<std::int64_t> chunk_limit = rem_chunk_tokens_;
    if (is_hybrid_swa() &&
        swa_budget_for_req(paged_input, remaining_new, window_hit) >= rem_swa_tokens()) {
      if (!swa_req_never_fits(paged_input, remaining_new, window_hit))
        return AddReqResult::kNoToken;
      const auto cap = swa_chunk_cap(remaining_new, window_hit);
      if (!rem_chunk_tokens_ || cap <= 0) return AddReqResult::kNoToken;
      chunk_limit = std::min(*rem_chunk_tokens_, cap);
    }
    if (!rem_chunk_tokens_ && input > rem_prefill_workspace_tokens_)
      return AddReqResult::kOther;
    if (!rem_chunk_tokens_ && !can_run_list_.empty() && paged_input >= rem_input_tokens_)
      return AddReqResult::kOther;
    auto end = req->sequence_length();
    auto future = std::min(req->max_new_tokens, kClipMaxNewTokens);
    const auto transient_limit = chunk_limit
        ? std::min(*chunk_limit, rem_prefill_workspace_tokens_)
        : rem_prefill_workspace_tokens_;
    // Whether the request fits whole, against its raw length under exact
    // chunk fill. A cut still lands on the page grid.
    const auto fit_input = config_.exact_chunk_fill ? input : paged_input;
    if (chunk_limit && fit_input > transient_limit) {
      // Only one unfinished chunked request can be tracked; a continuation
      // cut short by memory leaves chunk budget to spare.
      if (has_chunked_req) return AddReqResult::kOther;
      if (transient_limit <= 0) return AddReqResult::kOther;
      const auto trunc = transient_limit / config_.page_size * config_.page_size;
      end = std::min((selected_prefix + trunc) / config_.page_size * config_.page_size,
                     req->sequence_length());
      future = 0;
      if (end <= selected_prefix) return AddReqResult::kOther;
    }
    auto reservation = reservation_for(*req, end - selected_prefix, end, future, false);
    if (used_request_slots_ + reservation.request_slots > resources_.available_request_slots ||
        (reservation.recurrent_slots != 0 &&
         used_recurrent_slots_ + reservation.recurrent_slots > resources_.available_recurrent_slots))
      return AddReqResult::kOther;
    result = {selected_prefix, end, future, std::move(reservation)};
    return AddReqResult::kContinue;
  };
  std::int64_t window_hit = 0;
  for (const auto& [name, length] : req->window_host_hit_lengths)
    window_hit = std::max(window_hit, length);
  Selection selected{};
  // schedule_policy.py add_one_req selects under the temporary pin
  // (_lock_node around _select_prefill_admission): the matched prefix is then
  // not evictable, so the total budget is checked against what remains
  // without it, before the chunk budget.
  std::function<void()> unlock;
  if (hooks_ && hooks_->lock_prefix) unlock = hooks_->lock_prefix(*req);
  struct Unlock {
    std::function<void()>& release;
    ~Unlock() { if (release) release(); }
    void now() { if (release) std::exchange(release, nullptr)(); }
  } guard{unlock};
  const auto verdict = select(req->host_hit_length, window_hit, selected);
  if (verdict != AddReqResult::kContinue) return verdict;
  // A rejected candidate does not report prefillable or queue a load.
  if (!delayer_allows_prefill()) return AddReqResult::kOther;

  if (req->needs_host_load_back()) {
    if (!hooks_ || !hooks_->init_load_back)
      throw std::logic_error("HiCache host hit without a load-back binding");
    const auto loaded = hooks_->init_load_back(*req);
    if (!loaded) return AddReqResult::kOther;
    req->host_loaded_length = *loaded;
    if (*loaded < 0 || (0 < *loaded && *loaded < req->host_hit_length))
      throw std::runtime_error("HiCache load-back must commit all promised FULL tokens or none");
    if (*loaded > req->host_hit_length) {
      const auto extend = selected.end - selected.prefix;
      const bool was_chunked = selected.end < req->sequence_length();
      selected.prefix = device_prefix + *loaded;
      selected.end = std::min(selected.prefix + extend, req->sequence_length());
      if (selected.prefix >= req->sequence_length())
        throw std::logic_error("HiCache load-back consumed the logits token");
      if (was_chunked && selected.end == req->sequence_length())
        selected.future = std::min(req->max_new_tokens, kClipMaxNewTokens);
    } else if (*loaded < req->host_hit_length) {
      const auto fallback = select(0, 0, selected);
      if (fallback != AddReqResult::kContinue) return fallback;
    }
    req->num_matched_prefix_tokens = device_prefix + *loaded;
    // Static unified-cache loads are cache-owned; recompute pending request
    // state after the callback has bound its working recurrent slot.
    req->kv.cache_protected_len = req->num_matched_prefix_tokens;
    selected.reservation = reservation_for(*req, selected.end - selected.prefix,
                                            selected.end, selected.future, false);
  }
  prefix = selected.prefix;
  const auto end = selected.end;
  const auto& reservation = selected.reservation;
  req->set_extend_range(prefix, end);
  if (end < req->sequence_length()) {
    new_chunked_req_ = req;
  }
  // Lock the matched prefix, then update the prefill budget, inside the lock.
  if (hooks_ && hooks_->admit) hooks_->admit(*req);
  account_admission(req, reservation, end - prefix);
  guard.now();
  return budget_state();
}

ReqPtr PrefillAdder::add_chunked_req(const ReqPtr &req) {
  // schedule_policy.py add_chunked_req: returned but not added, the request
  // waits and closes this pass (chunked_req_waits).
  ReqPtr result = add_chunked_req_impl(req);
  if (same_req(result, req) &&
      std::none_of(can_run_list_.begin(), can_run_list_.end(),
                   [&](const ReqPtr &row) { return same_req(row, req); })) {
    chunked_req_waits_ = true;
  }
  return result;
}

ReqPtr PrefillAdder::add_chunked_req_impl(const ReqPtr &req) {
  if (!req || req->finished()) {
    return nullptr;
  }
  if (!rem_chunk_tokens_) {
    throw std::logic_error("chunk continuation without chunk budget");
  }
  const std::int64_t prefix = req->num_matched_prefix_tokens;
  const std::int64_t candidate = req->sequence_length() - prefix;
  std::int64_t end = 0;
  bool truncated = false;
  // A mid-chunk rank prefills this pass whatever the delayer answers: it
  // reports prefillable (below, once memory is known) and ignores the result.
  if (is_hybrid_swa()) {
    // The chunk budget, the total budget and the SWA budget less the page the
    // extend allocation may take; no progress (the request stays chunked)
    // when nothing is left.
    std::int64_t available = std::min(*rem_chunk_tokens_, rem_total_tokens());
    available = std::min(available, rem_swa_tokens() - config_.page_size);
    if (available <= 0) {
      return req;
    }
    (void)delayer_allows_prefill();
    truncated = candidate > available;
    end = prefix + std::min(candidate, available);
  } else {
    const std::int64_t available =
        std::min({*rem_chunk_tokens_, rem_total_tokens(),
                  rem_prefill_workspace_tokens_});
    if (available <= 0) {
      return req;
    }
    (void)delayer_allows_prefill();
    end = prefix + std::min(candidate, available);
    truncated = end < req->sequence_length();
    if (truncated) {
      end = end / config_.page_size * config_.page_size;
      if (end <= prefix)
        return req;
    }
  }
  const std::int64_t extend = end - prefix;
  const ResourceReservation reservation = reservation_for(
      *req, extend, end,
      truncated ? 0 : std::min(req->max_new_tokens, kClipMaxNewTokens), true);
  if (used_request_slots_ + reservation.request_slots >
          resources_.available_request_slots ||
      (reservation.recurrent_slots != 0 &&
       used_recurrent_slots_ + reservation.recurrent_slots >
           resources_.available_recurrent_slots)) {
    return req;
  }
  req->set_extend_range(prefix, end);
  account_admission(req, reservation, extend);
  return truncated ? req : nullptr;
}

bool PrefillAdder::priority_can_preempt(const Req &incoming,
                                        const Req &victim) const {
  if (!incoming.priority || !victim.priority || victim.finished()) {
    return false;
  }
  const std::int64_t difference = config_.schedule_low_priority_values_first
                                      ? *victim.priority - *incoming.priority
                                      : *incoming.priority - *victim.priority;
  return difference > config_.priority_preemption_threshold;
}

std::vector<ReqPtr>
PrefillAdder::plan_preemption(const ReqPtr &req,
                              bool require_running_slot) const {
  // preempt_to_schedule: the pass admits no one while the unfinished chunked
  // request waits, so preempting would gain the new request nothing.
  if (!req || req->finished() || chunked_req_waits_) {
    return {};
  }
  const std::int64_t prefix = std::clamp<std::int64_t>(
      req->num_matched_prefix_tokens, 0, req->sequence_length());
  const std::int64_t extend = req->sequence_length() - prefix;
  if (extend <= 0 || extend > rem_prefill_workspace_tokens_ ||
      (rem_chunk_tokens_ && *rem_chunk_tokens_ <= 0) ||
      (config_.max_prefill_requests &&
       can_run_list_.size() >= *config_.max_prefill_requests)) {
    return {};
  }
  const ResourceReservation incoming =
      reservation_for(*req, extend, req->sequence_length(),
                      std::min(req->max_new_tokens, kClipMaxNewTokens), false);

  std::vector<ReqPtr> candidates;
  for (const ReqPtr &running : running_batch_.reqs) {
    if (running && priority_can_preempt(*req, *running)) {
      candidates.push_back(running);
    }
  }
  std::stable_sort(candidates.begin(), candidates.end(),
                   [&](const ReqPtr &lhs, const ReqPtr &rhs) {
                     if (lhs->priority != rhs->priority) {
                       return config_.schedule_low_priority_values_first
                                  ? *lhs->priority > *rhs->priority
                                  : *lhs->priority < *rhs->priority;
                     }
                     return lhs->queue_sequence > rhs->queue_sequence;
                   });

  double simulated_total = rem_total_tokens_exact();
  std::int64_t simulated_request_slots =
      resources_.available_request_slots - used_request_slots_;
  std::int64_t simulated_recurrent_slots =
      resources_.available_recurrent_slots - used_recurrent_slots_;
  std::int64_t simulated_swa =
      is_hybrid_swa() ? rem_swa_tokens() : std::numeric_limits<std::int64_t>::max();
  std::vector<ReqPtr> victims;
  for (const ReqPtr &victim : candidates) {
    victims.push_back(victim);
    simulated_total += static_cast<double>(victim->kv.kv_allocated_len) +
                       running_future_tokens(*victim);
    if (is_hybrid_swa()) {
      simulated_swa += victim->kv.kv_allocated_len;
    }
    simulated_request_slots += victim->kv.holds_kv() ? 1 : 0;
    simulated_recurrent_slots += victim->kv.holds_recurrent() ? 1 : 0;
    const bool capacity_ok =
        static_cast<double>(incoming.budget_kv_tokens + incoming.future_tokens) <
        simulated_total;
    const bool slots_ok =
        incoming.request_slots <= simulated_request_slots &&
        (incoming.recurrent_slots == 0 ||
         incoming.recurrent_slots <= simulated_recurrent_slots);
    const bool swa_ok = incoming.budget_swa_tokens <= simulated_swa;
    if (capacity_ok && swa_ok && slots_ok &&
        (!require_running_slot || !victims.empty())) {
      return victims;
    }
  }
  return {};
}

void PrefillAdder::commit_preemption(const std::vector<ReqPtr> &victims) {
  for (const ReqPtr &victim : victims) {
    if (!victim || victim->finished()) {
      continue;
    }
    resources_.available_kv_tokens += victim->kv.kv_allocated_len;
    resources_.available_request_slots += victim->kv.holds_kv() ? 1 : 0;
    resources_.available_recurrent_slots +=
        victim->kv.holds_recurrent() ? 1 : 0;
    rem_total_token_offset_ -= running_future_tokens(*victim);
    running_batch_.reqs.erase(std::remove_if(running_batch_.reqs.begin(),
                                             running_batch_.reqs.end(),
                                             [&](const ReqPtr &item) {
                                               return same_req(item, victim);
                                             }),
                              running_batch_.reqs.end());
  }
}

NewTokenRatioTracker::NewTokenRatioTracker(double initial, double minimum,
                                           std::uint64_t decay_steps)
    : init(std::clamp(initial, 0.0, 1.0)), min(std::clamp(minimum, 0.0, init)),
      decay(decay_steps == 0 ? 0.0
                             : (init - min) / static_cast<double>(decay_steps)),
      current(init) {}

void NewTokenRatioTracker::decay_step() noexcept {
  current = std::max(current - decay, min);
}

double NewTokenRatioTracker::estimate_after_retract(
    const std::vector<ReqPtr> &reqs,
    std::int64_t retract_decode_steps) noexcept {
  std::int64_t decoded = 0;
  std::int64_t max_new = 0;
  for (const ReqPtr &req : reqs) {
    if (req) {
      decoded += static_cast<std::int64_t>(req->output_ids.size());
      max_new += req->max_new_tokens;
    }
  }
  return std::min(1.0,
                  static_cast<double>(
                      decoded + retract_decode_steps *
                                    static_cast<std::int64_t>(reqs.size())) /
                      static_cast<double>(max_new + 1));
}

Scheduler::Scheduler(SchedulerConfig config, PrefixObserver prefix_observer,
                     AdmissionHooks admission_hooks, RetractionHooks retraction_hooks, DfsOrder dfs_order)
    : config_(std::move(config)),
      policy_(config_.policy, config_.enable_priority_scheduling,
              config_.schedule_low_priority_values_first, config_.random_seed),
      prefix_observer_(std::move(prefix_observer)),
      dfs_order_(std::move(dfs_order)),
      admission_hooks_(std::move(admission_hooks)),
      retraction_hooks_(std::move(retraction_hooks)),
      ratio_tracker_(config_.prefill.new_token_ratio,
                     config_.min_new_token_ratio,
                     config_.new_token_ratio_decay_steps) {
  require_page_size(config_.prefill.page_size);
  if (config_.prefill_decode_interval < 0)
    throw std::invalid_argument("--prefill-decode-interval must be non-negative");
  config_.prefill.schedule_low_priority_values_first =
      config_.schedule_low_priority_values_first;
  // Unit-level schedulers without a cache use an unbounded allocator hook.
  // Serving loops replace both callbacks with their real prefix-cache
  // allocator; scheduling itself has only the hook-driven path.
  if (!retraction_hooks_.check_decode_capacity)
    retraction_hooks_.check_decode_capacity = [](std::int64_t) { return true; };
  if (!retraction_hooks_.release_req)
    retraction_hooks_.release_req = [](const ReqPtr&, std::size_t) {};
  running_batch_.forward_mode = ForwardMode::DECODE;
}

bool Scheduler::contains_req(const std::vector<ReqPtr> &reqs,
                             const ReqPtr &req) {
  return std::any_of(reqs.begin(), reqs.end(), [&](const ReqPtr &item) {
    return same_req(item, req) || (item && req && item->rid == req->rid);
  });
}

ReqPtr Scheduler::abort_on_queued_limit(const ReqPtr &recv_req) {
  if (!config_.max_queued_requests ||
      waiting_queue_.size() < *config_.max_queued_requests)
    return {};
  ReqPtr rejected = recv_req;
  std::string message = "The request queue is full.";
  if (config_.enable_priority_scheduling && !waiting_queue_.empty()) {
    const bool low_first = config_.schedule_low_priority_values_first;
    const auto better = [low_first](const ReqPtr &a, const ReqPtr &b) {
      const auto ap = a->priority.value_or(0), bp = b->priority.value_or(0);
      return low_first ? ap < bp : ap > bp;
    };
    const auto candidate = std::max_element(
        waiting_queue_.items().begin(), waiting_queue_.items().end(),
        [&](const ReqPtr &a, const ReqPtr &b) {
          if (a->priority != b->priority) return better(a, b);
          return a->wait_queue_entry_time < b->wait_queue_entry_time;
        });
    if (better(recv_req, *candidate)) {
      rejected = *candidate;
      message = "The request is aborted by a higher priority request.";
    }
  }
  rejected->finished_reason =
      FinishReason{FinishReason::Kind::kAbort, message, std::nullopt, 503};
  RequestRetirer::settle_output(rejected);
  return rejected;
}

bool Scheduler::submit(const ReqPtr &req) {
  if (!req || req->rid.empty() || req->finished() ||
      (req->owner_list && req->owner_list->kind() != ListKind::Grammar) ||
      contains_req(waiting_queue_.items(), req) ||
      contains_req(running_batch_.reqs, req) || same_req(chunked_req_, req) ||
      (inflight_batch_ && contains_req(inflight_batch_->reqs, req))) {
    return false;
  }
  if (admission_hooks_.enqueue_prefetch) admission_hooks_.enqueue_prefetch(*req);
  req->queue_sequence = next_queue_sequence_++;
  req->arrival_processed_tokens = processed_prefill_tokens_;
  req->wait_queue_entry_time = Req::Clock::now();
  move_requests({req}, waiting_queue_);
  return true;
}

ResourceRelease Scheduler::release_req(const ReqPtr &req) {
  return RequestRetirer::release(req);
}

bool Scheduler::finalize_pending_abort(const ReqPtr &req,
                                       SchedulerOutputBatch &output, bool insert) {
  if (!req || !req->abort_pending || req->finished()) {
    return false;
  }
  req->abort_pending = false;
  req->finished_reason = FinishReason{
      FinishReason::Kind::kAbort,
      req->abort_message.empty() ? "request aborted" : req->abort_message};
  if (!req->kv.is_released()) {
    // The request finishes with this step's result and its release inserts
    // its KV; a middle chunk's abort does not insert.
    ResourceRelease release = release_req(req);
    release.insert = insert;
    output.releases.push_back(std::move(release));
  } else {
    RequestRetirer::settle_output(req);
  }
  output.events.push_back(TokenOutputEvent{req->rid, {}, req->finished_reason});
  running_batch_.batch_is_full = false;
  return true;
}

void Scheduler::requeue_once(const ReqPtr &req, SchedulerOutputBatch &output,
                             std::vector<ResourceRelease> &releases) {
  if (!req || contains_req(waiting_queue_.items(), req)) {
    return;
  }
  if (auto rejected = abort_on_queued_limit(req)) {
    releases.push_back(release_req(rejected));
    output.events.push_back({rejected->rid, {}, rejected->finished_reason});
    if (rejected == req) return;
  }
  if (admission_hooks_.enqueue_prefetch) admission_hooks_.enqueue_prefetch(*req);
  req->queue_sequence = next_queue_sequence_++;
  req->arrival_processed_tokens = processed_prefill_tokens_;
  req->wait_queue_entry_time = Req::Clock::now();
  move_requests({req}, waiting_queue_);
}

std::vector<TimeoutAbort>
Scheduler::poll_timeout_aborts(Req::Clock::time_point now) const {
  std::vector<TimeoutAbort> aborts;
  const auto add = [&](const ReqPtr &req, const char *message) {
    if (!req || req->finished() ||
        std::any_of(aborts.begin(), aborts.end(),
                    [&](const TimeoutAbort &abort) {
                      return abort.rid == req->rid;
                    })) {
      return;
    }
    aborts.push_back({req->rid, message});
  };

  if (config_.request_waiting_timeout.count() > 0.0) {
    for (const ReqPtr &req : waiting_queue_.items()) {
      if (req && req->wait_queue_entry_time &&
          now - *req->wait_queue_entry_time >=
              config_.request_waiting_timeout) {
        add(req, "Request waiting timeout reached.");
      }
    }
  }

  if (config_.request_running_timeout.count() > 0.0) {
    const auto running_expired = [&](const ReqPtr &req) {
      return req && req->forward_entry_time &&
             now - *req->forward_entry_time >=
                 config_.request_running_timeout;
    };
    for (const ReqPtr &req : running_batch_.reqs) {
      if (running_expired(req)) {
        add(req, "Request running timeout reached.");
      }
    }
    if (running_expired(chunked_req_)) {
      add(chunked_req_, "Request running timeout reached.");
    }
  }
  return aborts;
}

void Scheduler::abort_timed_out_requests(NextBatchPlan &plan) {
  const std::vector<TimeoutAbort> aborts =
      poll_timeout_aborts(Req::Clock::now());
  if (aborts.empty()) {
    return;
  }
  std::vector<ReqPtr> expired;
  const auto finish = [&](const ReqPtr &req) {
    if (!req || contains_req(expired, req)) {
      return;
    }
    const auto abort =
        std::find_if(aborts.begin(), aborts.end(),
                     [&](const TimeoutAbort &value) {
                       return value.rid == req->rid;
                     });
    if (abort == aborts.end()) {
      return;
    }
    expired.push_back(req);
    req->abort_pending = false;
    req->finished_reason =
        FinishReason{FinishReason::Kind::kAbort, abort->message};
    if (!req->kv.is_released())
      plan.releases.push_back(release_req(req));
    else
      RequestRetirer::settle_output(req);
    plan.output.events.push_back(
        TokenOutputEvent{req->rid, {}, req->finished_reason});
  };
  for (const ReqPtr &req : waiting_queue_.items()) {
    finish(req);
  }
  for (const ReqPtr &req : running_batch_.reqs) {
    finish(req);
  }
  finish(chunked_req_);
  const auto erase = [&](std::vector<ReqPtr> &reqs) {
    reqs.erase(std::remove_if(reqs.begin(), reqs.end(),
                              [&](const ReqPtr &req) {
                                return contains_req(expired, req);
                              }),
               reqs.end());
  };
  // RequestRetirer already removed the lifecycle owners.
  erase(running_batch_.reqs);
  if (contains_req(expired, chunked_req_)) {
    chunked_req_.reset();
  }
  if (!expired.empty()) {
    running_batch_.batch_is_full = false;
  }
}

std::vector<std::size_t> decode_retraction_order(const std::vector<ReqPtr> &reqs,
                                                 const SchedulerConfig &config) {
  std::vector<std::size_t> indices(reqs.size());
  for (std::size_t i = 0; i < indices.size(); ++i) {
    indices[i] = i;
  }
  std::stable_sort(
      indices.begin(), indices.end(),
      [&](std::size_t lhs_index, std::size_t rhs_index) {
        const ReqPtr &lhs = reqs[lhs_index];
        const ReqPtr &rhs = reqs[rhs_index];
        if (config.retraction_policy == RetractionPolicy::kPriority) {
          // A missing priority takes the least-preferred integer; an
          // explicit priority equal to that sentinel still ties on length.
          const auto missing = config.schedule_low_priority_values_first
              ? std::numeric_limits<std::int64_t>::max()
              : std::numeric_limits<std::int64_t>::min();
          const auto lhs_priority = lhs->priority.value_or(missing);
          const auto rhs_priority = rhs->priority.value_or(missing);
          if (lhs_priority != rhs_priority)
            return config.schedule_low_priority_values_first
                       ? lhs_priority < rhs_priority
                       : lhs_priority > rhs_priority;
        }
        if (lhs->output_ids.size() != rhs->output_ids.size()) {
          return lhs->output_ids.size() > rhs->output_ids.size();
        }
        return lhs->origin_input_ids.size() < rhs->origin_input_ids.size();
      });
  return indices;
}

RetractDecodeResult retract_decode(const std::vector<ReqPtr> &reqs,
                                   const SchedulerConfig &config,
                                   const RetractionHooks &hooks) {
  // check_decode_mem(selected) asks the allocator (after evicting) for the
  // selected requests' next decode step.
  std::vector<std::size_t> sorted = decode_retraction_order(reqs, config);
  const auto check_decode_mem = [&] {
    ScheduleBatch selected;
    for (const std::size_t index : sorted) selected.reqs.push_back(reqs[index]);
    return hooks.check_decode_capacity(selected.new_tokens_required_next_decode(
        config.prefill.page_size, config.decode_reserve_tokens));
  };
  RetractDecodeResult result;
  if (sorted.empty()) return result;
  bool first_iter = true;
  while (first_iter || !check_decode_mem()) {
    if (sorted.size() == 1) break;  // always keep at least one request
    first_iter = false;
    const ReqPtr &req = reqs[sorted.back()];
    sorted.pop_back();
    // release_req: release now, without inserting, and use the space at once.
    hooks.release_req(req, sorted.size());
    result.retracted.push_back(req);
  }
  if (sorted.size() == 1 && !check_decode_mem()) {
    // Even the last remaining request does not fit: abort it.
    result.aborted = reqs[sorted.back()];
    sorted.pop_back();
    hooks.release_req(result.aborted, 0);
  }
  // Keep the remaining requests in sorted order.
  for (const std::size_t index : sorted) result.kept.push_back(reqs[index]);
  result.new_token_ratio =
      NewTokenRatioTracker::estimate_after_retract(result.kept, config.retract_decode_steps);
  return result;
}

std::optional<RetractDecodeResult>
check_decode_mem_or_retract(const std::vector<ReqPtr> &reqs, const SchedulerConfig &config,
                            const RetractionHooks &hooks, bool force_retract) {
  ScheduleBatch batch;
  batch.reqs = reqs;
  const bool fits = hooks.check_decode_capacity(batch.new_tokens_required_next_decode(
      config.prefill.page_size, config.decode_reserve_tokens));
  if (fits && !force_retract) return std::nullopt;
  if (hooks.retraction_started) hooks.retraction_started();
  RetractDecodeResult result = retract_decode(reqs, config, hooks);
  result.fitted = fits;
  return result;
}

std::vector<std::size_t> Scheduler::decode_retraction_order() const {
  return qvac_grid::decode_retraction_order(running_batch_.reqs, config_);
}

void Scheduler::set_prefill_delayer(PrefillDelayerConfig config, PrefillDelayer::Gather gather,
                                    std::function<double()> token_usage,
                                    PrefillDelayerReleased released) {
  // The gather is collective: it needs the prefill gate's one round per
  // scheduling pass on every shard.
  if (!spec_dp_prefill_gate_)
    throw std::logic_error("the prefill delayer needs the prefill gate");
  prefill_delayer_.emplace(std::move(config), std::move(gather));
  prefill_delayer_token_usage_ = std::move(token_usage);
  prefill_delayer_released_ = std::move(released);
}

void Scheduler::end_prefill_delayer_pass(PrefillDelayerSinglePass &pass,
                                         std::int64_t actual_prefill_bs) {
  const auto observed = pass.finalize(actual_prefill_bs);
  if (observed > 0) max_prefill_bs_ = prefill_bs_tracker_.observe_attempt(observed);
  const auto &result = *pass.result();
  // A wait also ends, with nothing to release, when no shard is prefillable.
  if (prefill_delayer_released_ && result.allow && result.wait_forward_passes > 0 &&
      result.reason != PrefillDelayer::Reason::kNone)
    prefill_delayer_released_(result);
}

void Scheduler::skip_prefill_delayer_pass() {
  if (!prefill_delayer_) return;
  PrefillDelayerSinglePass pass(*prefill_delayer_, 0.0);
  end_prefill_delayer_pass(pass, 0);
}

NextBatchPlan Scheduler::get_new_batch_prefill(ResourceObservation resources) {
  // Mixed chunk needs the preceding host token for its decode rows. Leave
  // that existing path to the caller; ordinary prefills have no such input.
  if (!inflight_batch_ || inflight_batch_->forward_mode != ForwardMode::DECODE ||
      config_.enable_mixed_prefill_decode || prefill_decode_interval_remaining_ > 0)
    return {};
  if (queued_decode_batch_)
    throw std::logic_error("a decode result is already queued");
  queued_decode_batch_ = std::move(inflight_batch_);
  inflight_batch_.reset();
  try {
    auto plan = get_next_batch_to_run(resources, PlanScope::kPrefillOnly);
    if (!plan.batch_to_run) {
      inflight_batch_ = std::move(queued_decode_batch_);
      queued_decode_batch_.reset();
    }
    return plan;
  } catch (...) {
    inflight_batch_ = std::move(queued_decode_batch_);
    queued_decode_batch_.reset();
    throw;
  }
}

NextBatchPlan Scheduler::get_next_batch_to_run(ResourceObservation resources,
                                               PlanScope scope,
                                               bool finishing_inflight) {
  const bool launched_decode = scope == PlanScope::kLaunchedDecode;
  const bool decode_only = scope == PlanScope::kDecodeOnly || launched_decode;
  NextBatchPlan plan;
  if (inflight_batch_) {
    plan.running_batch = running_batch_;
    return plan;
  }
  if (config_.abort_timeouts_in_scheduler) {
    abort_timed_out_requests(plan);
  }
  // Drop stale references left by lazy retirement even if no new request
  // joins that list (notably the final result before an idle period).
  (void)decoding_.items();
  (void)chunked_.items();
  (void)prefill_launched_.items();
  (void)deferred_.items();
  // Finished rows are filtered before prefill, every step, including after
  // the scheduler has been idle.
  const auto running_before_filter = running_batch_.reqs.size();
  running_batch_.filter_finished();
  if (running_batch_.reqs.size() < running_before_filter)
    running_batch_.batch_is_full = false;
  if (running_batch_.empty() || config_.enable_priority_preemption ||
      config_.prefill.sliding_window_size.has_value()) {
    // Retry SWA admission: decode can free window slots before any running
    // request finishes.
    running_batch_.batch_is_full = false;
  }
  if (!chunked_req_ && !waiting_queue_.empty() &&
      running_batch_.reqs.size() >= config_.max_running_requests &&
      !config_.enable_priority_preemption) {
    running_batch_.batch_is_full = true;
  }
  // The prefill deferral consumes one scheduling round even when there is
  // no runnable decode (for example, a lone prefill chunk). Decode-only
  // overlap plans are real rounds too. An in-flight retry has already
  // returned above and must not consume the interval again.
  const bool defer_prefill = prefill_decode_interval_remaining_ > 0;
  if (defer_prefill)
    --prefill_decode_interval_remaining_;
  // One delayer pass per round that reaches the prefill gate.
  std::optional<PrefillDelayerSinglePass> delayer_pass;
  if (prefill_delayer_ && !decode_only)
    delayer_pass.emplace(*prefill_delayer_, prefill_delayer_token_usage_
                                                ? prefill_delayer_token_usage_() : 0.0);
  if (!decode_only && !defer_prefill &&
      (chunked_req_ ||
       (!running_batch_.batch_is_full &&
        (!waiting_queue_.empty() &&
         (running_batch_.reqs.size() < config_.max_running_requests ||
          config_.enable_priority_preemption))))) {
    PrefillConfig prefill_config = config_.prefill;
    // A lone probe runs a forward; probes behind actual work acknowledge the
    // live scheduler without waiting for every prompt chunk. The terminal,
    // empty IPC row is the health signal; no extra token or device
    // allocation is manufactured for it.
    const auto& waiting = waiting_queue_.items();
    const auto probe = [](const ReqPtr& req) { return req->rid.starts_with("HEALTH_CHECK"); };
    const bool has_row = config_.enable_priority_preemption ||
        get_num_allocatable_reqs(config_.max_running_requests, running_batch_.reqs.size(),
                                 resources.available_request_slots) > 0;
    if (chunked_req_ || (has_row && std::any_of(waiting.begin(), waiting.end(),
                                  [&](const auto& req) { return !probe(req); }))) {
      for (const auto& req : waiting) {
        if (!probe(req)) continue;
        req->finished_reason = FinishReason{FinishReason::Kind::kAbort, "health check acknowledged"};
        plan.releases.push_back(release_req(req));
        plan.output.events.push_back({req->rid, {}, req->finished_reason});
      }
    }
    auto waiting_order = waiting_queue_.items();
    policy_.calc_priority(waiting_order, prefix_observer_, &running_batch_,
                          processed_prefill_tokens_, dfs_order_);
    waiting_queue_.reorder(std::move(waiting_order));
    prefill_config.new_token_ratio = ratio_tracker_.current;
    if (config_.enable_mixed_prefill_decode) {
      prefill_config.mixed_decode_tokens =
          static_cast<std::int64_t>(running_batch_.reqs.size());
    }
    PrefillAdder adder(prefill_config, resources, running_batch_,
                       &admission_hooks_,
                       {delayer_pass ? &*delayer_pass : nullptr, max_prefill_bs_,
                        static_cast<std::int64_t>(config_.max_running_requests),
                        static_cast<std::int64_t>(waiting_queue_.size())});
    if (chunked_req_) {
      chunked_req_ = adder.add_chunked_req(chunked_req_);
    }

    const bool chunk_parked = chunked_req_ &&
        !contains_req(adder.can_run_list(), chunked_req_);
    std::vector<ReqPtr> preempted;
    if (admission_hooks_.admission_begin)
      admission_hooks_.admission_begin(waiting_queue_.size());
    for (const ReqPtr &req : waiting_queue_.items()) {
      // A continuing chunk or mixed decode can spend this pass's budget
      // before its first waiting candidate.
      if (chunk_parked || adder.budget_state() == AddReqResult::kOther) break;
      const auto held_rows = std::count_if(
          adder.can_run_list().begin(), adder.can_run_list().end(),
          [](const ReqPtr& row) { return row->kv.holds_kv(); });
      const bool running_full =
          static_cast<std::int64_t>(adder.can_run_list().size()) >=
          get_num_allocatable_reqs(
              static_cast<std::int64_t>(config_.max_running_requests),
              static_cast<std::int64_t>(running_batch_.reqs.size()),
              adder.available_request_rows(), held_rows);
      AddReqResult result = AddReqResult::kOther;
      bool admitted = false;
      // A request whose storage prefetch is ongoing is skipped this pass.
      if (!running_full && admission_hooks_.storage_prefetch_ready &&
          !admission_hooks_.storage_prefetch_ready(*req))
        continue;
      if (!running_full) {
        if (admission_hooks_.match_prefix)
          admission_hooks_.match_prefix(*req);
        if (admission_hooks_.prefetch_after_device_hit_loss &&
            admission_hooks_.prefetch_after_device_hit_loss(*req)) {
          if (admission_hooks_.not_admitted) admission_hooks_.not_admitted(*req);
          continue;
        }
        const std::size_t before = adder.can_run_list().size();
        result = adder.add_one_req(req, chunked_req_ != nullptr);
        admitted = adder.can_run_list().size() != before;
      }
      if (!admitted && config_.enable_priority_preemption &&
          (running_full || result == AddReqResult::kNoToken)) {
        const std::vector<ReqPtr> victims =
            adder.plan_preemption(req, running_full);
        if (!victims.empty()) {
          adder.commit_preemption(victims);
          // The storage prefetch is checked after preemption.
          const bool prefetch_pending = running_full && admission_hooks_.storage_prefetch_ready &&
                                        !admission_hooks_.storage_prefetch_ready(*req);
          if (retraction_hooks_.release_req) {
            // release_req for each victim in running-batch order, the batch
            // keeping the others.
            std::size_t released = 0;
            const std::size_t running = running_batch_.reqs.size();
            for (const ReqPtr &running_req : running_batch_.reqs) {
              if (contains_req(victims, running_req))
                retraction_hooks_.release_req(running_req, running - ++released);
            }
          }
          for (const ReqPtr &victim : victims) {
            running_batch_.reqs.erase(
                std::remove_if(
                    running_batch_.reqs.begin(), running_batch_.reqs.end(),
                    [&](const ReqPtr &item) { return same_req(item, victim); }),
                running_batch_.reqs.end());
            ResourceRelease release = RequestRetirer::retract(victim);
            plan.releases.push_back(std::move(release));
            victim->reset_for_retract();
            if (!contains_req(preempted, victim)) {
              preempted.push_back(victim);
            }
          }
          if (prefetch_pending) continue;
          const std::size_t before = adder.can_run_list().size();
          result = adder.add_one_req(req, chunked_req_ != nullptr);
          admitted = adder.can_run_list().size() != before;
          if (!admitted) {
            throw std::logic_error(
                "validated priority preemption was not atomic");
          }
        }
      }
      if (!admitted && !running_full && admission_hooks_.not_admitted)
        admission_hooks_.not_admitted(*req);
      if (!admitted || result != AddReqResult::kContinue) {
        if (running_full || result == AddReqResult::kNoToken) {
          running_batch_.batch_is_full = running_full ||
              admission_no_token_batch_is_full(adder.can_run_list().size(),
                                               running_batch_.reqs.size());
        }
        break;
      }
    }
    if (admission_hooks_.admission_end)
      admission_hooks_.admission_end();
    if (!adder.can_run_list().empty()) {
      const std::vector<ReqPtr> admitted = adder.can_run_list();
      const auto forward_entry = Req::Clock::now();
      for (const ReqPtr &req : admitted) {
        if (req && !req->forward_entry_time) {
          req->forward_entry_time = forward_entry;
        }
      }
      move_requests(admitted, prefill_launched_);
      for (const ReqPtr &req : preempted)
        requeue_once(req, plan.output, plan.releases);
      if (adder.new_chunked_req()) {
        chunked_req_ = adder.new_chunked_req();
      }

      ScheduleBatch batch;
      batch.reqs = admitted;
      batch.num_prefill_reqs = admitted.size();
      batch.forward_mode = ForwardMode::EXTEND;
      batch.chunked_req = chunked_req_;
      batch.contains_last_prefill_chunk = !chunked_req_ || admitted.size() != 1;
      if (admission_hooks_.ready_to_load_host_cache)
        batch.hicache_consumer_index = admission_hooks_.ready_to_load_host_cache();
      batch.batch_is_full = running_batch_.batch_is_full;
      batch.reservations = adder.reservations();
      for (const ReqPtr &req : admitted) {
        batch.prefix_lens.push_back(req->extend_range->begin);
        batch.extend_lens.push_back(req->extend_range->size());
      }

      // Completed decode rows are filtered before mixing with the running
      // batch, even when admission did not need a decode pass.
      if (config_.enable_mixed_prefill_decode)
        running_batch_.filter_finished();
      if (config_.enable_mixed_prefill_decode && !running_batch_.empty()) {
        batch.forward_mode = ForwardMode::MIXED;
        for (const ReqPtr &running : running_batch_.reqs) {
          const std::int64_t begin = running->kv.kv_committed_len;
          running->set_extend_range(begin, begin + 1);
          batch.reqs.push_back(running);
          batch.prefix_lens.push_back(begin);
          batch.extend_lens.push_back(1);
          const std::int64_t target =
              ceil_page(begin + config_.decode_reserve_tokens -
                            running->kv.cache_protected_len,
                        config_.prefill.page_size);
          const std::int64_t actual =
              std::max(target - running->kv.kv_allocated_len, std::int64_t{0});
          batch.reservations.push_back(ResourceReservation{
              .rid = running->rid,
              .budget_kv_tokens = actual,
              .actual_kv_tokens = actual,
              .budget_swa_tokens =
                  resources.available_swa_tokens < 0 ? 0 : actual,
              .actual_swa_tokens =
                  resources.available_swa_tokens < 0 ? 0 : actual,
          });
        }
      }
      // Arm the prefill-decode interval: EXTEND and MIXED both contain prefill.
      prefill_decode_interval_remaining_ = config_.prefill_decode_interval;
      if (delayer_pass)
        end_prefill_delayer_pass(*delayer_pass, static_cast<std::int64_t>(admitted.size()));
      // Every shard syncs the prefill candidate; this one prefills.
      if (spec_dp_prefill_gate_) (void)spec_dp_prefill_gate_(&batch);
      inflight_batch_ = batch;
      plan.batch_to_run = batch;
      plan.running_batch = running_batch_;
      return plan;
    }
  }

  if (delayer_pass) end_prefill_delayer_pass(*delayer_pass, 0);
  // No local prefill: a peer's prefill means this shard runs IDLE in that
  // round; with none, decode follows its own sync.
  if (!decode_only && spec_dp_prefill_gate_ && spec_dp_prefill_gate_(nullptr)) {
    plan.dp_peer_prefill = true;
    plan.running_batch = running_batch_;
    return plan;
  }

  if (scope == PlanScope::kPrefillOnly) {
    plan.running_batch = running_batch_;
    return plan;
  }

  const std::size_t running_size_before_filter = running_batch_.reqs.size();
  running_batch_.filter_finished();
  if (running_batch_.empty() ||
      running_batch_.reqs.size() < running_size_before_filter)
    running_batch_.batch_is_full = false;

  // update_running_batch: every serving runtime supplies the prefix-cache
  // hooks, so decode memory is checked and victims are released against the
  // allocator that owns the pages. There is no estimate-only fallback with
  // manufactured capacity.
  if (!running_batch_.empty()) {
    if (!retraction_hooks_.check_decode_capacity ||
        !retraction_hooks_.release_req) {
      throw std::logic_error(
          "running decode requires prefix-cache retraction hooks");
    }
    // The finishing requests' release frees KV once their result is
    // processed: decode the rest next round instead of retracting them.
    if (finishing_inflight && !launched_decode &&
        !retraction_hooks_.check_decode_capacity(
            running_batch_.new_tokens_required_next_decode(
                config_.prefill.page_size, config_.decode_reserve_tokens))) {
      running_batch_.batch_is_full = false;
      plan.running_batch = running_batch_;
      return plan;
    }
    // A relayed ordinary decode already owns its pages. The host counts
    // them in the reservations below once it consumes that step's result.
    // Rechecking capacity here could evict for pages already allocated.
    if (const auto retracting = launched_decode
            ? std::nullopt
            : check_decode_mem_or_retract(running_batch_.reqs, config_,
                                          retraction_hooks_)) {
      const RetractDecodeResult &retraction = *retracting;
      for (const ReqPtr &req : retraction.retracted) {
        plan.releases.push_back(RequestRetirer::retract(req));
        req->reset_for_retract();
        requeue_once(req, plan.output, plan.releases);
      }
      if (retraction.aborted) {
        const ReqPtr &req = retraction.aborted;
        req->finished_reason =
            FinishReason{FinishReason::Kind::kResourceExhausted,
                         "decode cannot fit after retraction"};
        plan.output.events.push_back(
            TokenOutputEvent{req->rid, {}, req->finished_reason});
        plan.releases.push_back(release_req(req));
        req->reset_for_retract();
      }
      if (retraction.kept.size() < running_batch_.reqs.size())
        running_batch_.batch_is_full = false;
      running_batch_.reqs = retraction.kept;
      const double old_ratio = ratio_tracker_.current;
      ratio_tracker_.current = retraction.new_token_ratio;
      if (retraction_hooks_.retraction_finished)
        retraction_hooks_.retraction_finished(retraction, old_ratio);
    } else {
      ratio_tracker_.decay_step();
    }
  }

  if (!running_batch_.empty()) {
    ScheduleBatch decode = running_batch_;
    decode.forward_mode = ForwardMode::DECODE;
    decode.num_prefill_reqs = 0;
    for (const ReqPtr &req : decode.reqs) {
      const std::int64_t target =
          ceil_page(req->kv.kv_committed_len + config_.decode_reserve_tokens -
                        req->kv.cache_protected_len,
                    config_.prefill.page_size);
      const std::int64_t actual =
          std::max(target - req->kv.kv_allocated_len, std::int64_t{0});
      if (actual > 0) {
        decode.reservations.push_back(ResourceReservation{
            .rid = req->rid,
            .budget_kv_tokens = actual,
            .actual_kv_tokens = actual,
            .budget_swa_tokens =
                resources.available_swa_tokens < 0 ? 0 : actual,
            .actual_swa_tokens =
                resources.available_swa_tokens < 0 ? 0 : actual,
        });
      }
    }
    inflight_batch_ = decode;
    plan.batch_to_run = decode;
  }
  plan.running_batch = running_batch_;
  return plan;
}

std::vector<ReqPtr> Scheduler::merge_last_batch(ScheduleBatch &batch) {
  if (batch.forward_mode != ForwardMode::EXTEND || batch.prefill_merged)
    throw std::invalid_argument("merge_last_batch requires an unmerged extend");
  if (!inflight_batch_)
    throw std::logic_error("merge_last_batch has no launched batch");
  for (std::size_t row = 0; row < batch.num_prefill_reqs; ++row) {
    const ReqPtr &req = batch.reqs[row];
    const auto begin = batch.prefix_lens.at(row);
    const auto end = begin + batch.extend_lens.at(row);
    req->num_matched_prefix_tokens = end;
    req->kv.kv_committed_len = end;
    if (req->kv.kv_allocated_len == 0)
      req->kv.cache_protected_len = begin;
    for (const auto &reservation : batch.reservations) {
      if (reservation.rid != req->rid) continue;
      req->kv.kv_allocated_len += reservation.actual_kv_tokens;
      req->kv.request_slot_reserved |= reservation.request_slots != 0;
      req->kv.recurrent_slot_reserved |= reservation.recurrent_slots != 0;
      break;
    }
    req->extend_range.reset();
    if (end < req->sequence_length()) {
      chunked_req_ = req;
      move_requests({req}, chunked_);
      // Middle chunks leave the last batch before merging.
      running_batch_.batch_is_full = false;
    } else {
      if (same_req(chunked_req_, req)) chunked_req_.reset();
      if (!req->finished() && !contains_req(running_batch_.reqs, req)) {
        if (running_batch_.empty())
          running_batch_.hicache_consumer_index = batch.hicache_consumer_index;
        move_requests({req}, decoding_);
        running_batch_.reqs.push_back(req);
      }
    }
  }
  batch.prefill_merged = true;
  inflight_batch_.reset();
  return filter_finishing_inflight(batch);
}

SchedulerOutputBatch
Scheduler::complete_prefill_rows(const ScheduleBatch &batch,
                                 const std::vector<PrefillResult> &results) {
  const auto indexed = index_results(results);
  std::unordered_map<std::string, ResourceReservation> reservations;
  for (const ResourceReservation &reservation : batch.reservations) {
    reservations.try_emplace(reservation.rid, reservation);
  }

  SchedulerOutputBatch output;
  for (std::size_t i = 0; i < batch.num_prefill_reqs; ++i) {
    const ReqPtr &req = batch.reqs[i];
    if (!req || (!batch.prefill_merged && !req->extend_range)) {
      throw std::invalid_argument("prefill row has no extend range");
    }
    // Admission/retraction may have released this row while its old sample
    // was queued. Result processing drops retracted rows.
    if (batch.prefill_merged && req->kv.is_released()) continue;
    // A following chunk may already have replaced Req::extend_range.
    const ExtendRange range = batch.prefill_merged
        ? ExtendRange{batch.prefix_lens.at(i),
                      batch.prefix_lens.at(i) + batch.extend_lens.at(i)}
        : *req->extend_range;
    const bool final_chunk = range.end >= req->sequence_length();
    if (!batch.prefill_merged) {
      req->num_matched_prefix_tokens = range.end;
      req->kv.kv_committed_len = range.end;
      if (req->kv.kv_allocated_len == 0) {
        req->kv.cache_protected_len = range.begin;
      }
      if (const auto reservation = reservations.find(req->rid);
          reservation != reservations.end()) {
        req->kv.kv_allocated_len += reservation->second.actual_kv_tokens;
        req->kv.request_slot_reserved |= reservation->second.request_slots != 0;
        req->kv.recurrent_slot_reserved |=
            reservation->second.recurrent_slots != 0;
      }
      req->extend_range.reset();
    }

    if (req->abort_pending) {
      if (same_req(chunked_req_, req)) {
        chunked_req_.reset();
      }
      (void)finalize_pending_abort(req, output, final_chunk);
      continue;
    }
    if (!final_chunk) {
      if (!batch.prefill_merged) {
        chunked_req_ = req;
        move_requests({req}, chunked_);
      }
      continue;
    }
    if (!batch.prefill_merged && same_req(chunked_req_, req)) {
      chunked_req_.reset();
    }
    const auto result = indexed.find(req->rid);
    if (result == indexed.end()) {
      throw std::invalid_argument("missing final-prefill result");
    }
    std::vector<SchedulerTokenId> emitted;
    if (result->second.token_id) {
      req->output_ids.push_back(*result->second.token_id);
      req->sampling_offset += result->second.rng_advance;
      emitted.push_back(*result->second.token_id);
    }
    if (result->second.finished_reason) {
      req->finished_reason = result->second.finished_reason;
    } else if (req->remaining_new_tokens() == 0) {
      req->finished_reason = FinishReason{FinishReason::Kind::kLength,
                                          "maximum new token count reached"};
    }
    output.events.push_back(
        TokenOutputEvent{req->rid, std::move(emitted), req->finished_reason});
    if (req->finished()) {
      output.releases.push_back(release_req(req));
    } else if (!contains_req(running_batch_.reqs, req)) {
      if (running_batch_.empty())
        running_batch_.hicache_consumer_index = batch.hicache_consumer_index;
      if (!decoding_.contains(req)) move_requests({req}, decoding_);
      running_batch_.reqs.push_back(req);
    }
  }
  return output;
}

SchedulerOutputBatch Scheduler::complete_decode_rows(
    const std::vector<ReqPtr> &rows,
    const std::vector<ResourceReservation> &reservations,
    const std::vector<DecodeResult> &results) {
  const auto indexed = index_results(results);
  std::unordered_map<std::string, std::int64_t> actual;
  for (const ResourceReservation &reservation : reservations) {
    actual[reservation.rid] += reservation.actual_kv_tokens;
  }
  SchedulerOutputBatch output;
  for (const ReqPtr &req : rows) {
    // Result batches retain references after retirement. Rows that have left
    // the owner list are ignored; a terminal row must not consume another
    // token, publish again, or acquire another release record.
    if (req->finished()) continue;
    const auto result = indexed.find(req->rid);
    if (result == indexed.end()) {
      throw std::invalid_argument("missing decode result");
    }
    if (result->second.retracted) {
      if (!req->kv.is_released()) {
        output.releases.push_back(RequestRetirer::retract(req));
      }
      running_batch_.reqs.erase(
          std::remove_if(running_batch_.reqs.begin(), running_batch_.reqs.end(),
                         [&](const ReqPtr& running) {
                           return running && running->rid == req->rid;
                         }),
          running_batch_.reqs.end());
      req->reset_for_retract();
      running_batch_.batch_is_full = false;
      requeue_once(req, output, output.releases);
      continue;
    }
    const std::int64_t committed_tokens =
        result->second.committed_tokens.value_or(result->second.token_ids.empty()
            ? 1
            : static_cast<std::int64_t>(result->second.token_ids.size()));
    req->kv.kv_committed_len += committed_tokens;
    req->kv.kv_allocated_len += actual[req->rid];
    req->extend_range.reset();
    if (finalize_pending_abort(req, output, /*insert=*/true)) {
      continue;
    }
    std::vector<SchedulerTokenId> emitted;
    if (!result->second.token_ids.empty()) {
      req->output_ids.insert(req->output_ids.end(),
                             result->second.token_ids.begin(),
                             result->second.token_ids.end());
      req->sampling_offset += result->second.rng_advance;
      emitted = result->second.token_ids;
    } else if (result->second.token_id) {
      req->output_ids.push_back(*result->second.token_id);
      req->sampling_offset += result->second.rng_advance;
      emitted.push_back(*result->second.token_id);
    }
    if (result->second.finished_reason) {
      req->finished_reason = result->second.finished_reason;
    } else if (req->remaining_new_tokens() == 0) {
      req->finished_reason = FinishReason{FinishReason::Kind::kLength,
                                          "maximum new token count reached"};
    }
    if (!emitted.empty() || req->finished()) {
      output.events.push_back(
          TokenOutputEvent{req->rid, std::move(emitted), req->finished_reason});
    }
    if (req->finished()) {
      output.releases.push_back(release_req(req));
    }
  }
  // Keep finished rows until update_running_batch, after the next prefill
  // admission check. Their resources are released by the result consumer;
  // these are only scheduler lifecycle references.
  return output;
}

SchedulerOutputBatch
Scheduler::complete_prefill(const ScheduleBatch &batch,
                            const std::vector<PrefillResult> &results) {
  if (batch.forward_mode != ForwardMode::EXTEND) {
    throw std::invalid_argument("complete_prefill requires extend");
  }
  SchedulerOutputBatch output = complete_prefill_rows(batch, results);
  processed_prefill_tokens_ +=
      static_cast<std::uint64_t>(batch.compute_extend_num_tokens());
  if (!batch.prefill_merged) inflight_batch_.reset();
  return output;
}

SchedulerOutputBatch
Scheduler::complete_mixed(const ScheduleBatch &batch,
                          const std::vector<PrefillResult> &prefill_results,
                          const std::vector<DecodeResult> &decode_results) {
  if (batch.forward_mode != ForwardMode::MIXED) {
    throw std::invalid_argument("complete_mixed requires mixed");
  }
  SchedulerOutputBatch output = complete_prefill_rows(batch, prefill_results);
  std::vector<ReqPtr> decode_rows(
      batch.reqs.begin() + static_cast<std::ptrdiff_t>(batch.num_prefill_reqs),
      batch.reqs.end());
  SchedulerOutputBatch decoded =
      complete_decode_rows(decode_rows, batch.reservations, decode_results);
  output.events.insert(output.events.end(), decoded.events.begin(),
                       decoded.events.end());
  output.releases.insert(output.releases.end(), decoded.releases.begin(),
                         decoded.releases.end());
  processed_prefill_tokens_ += static_cast<std::uint64_t>(
      batch.compute_extend_num_tokens() - decode_rows.size());
  inflight_batch_.reset();
  return output;
}

SchedulerOutputBatch
Scheduler::complete_decode(const ScheduleBatch &batch,
                           const std::vector<DecodeResult> &results) {
  if (batch.forward_mode != ForwardMode::DECODE) {
    throw std::invalid_argument("complete_decode requires decode");
  }
  SchedulerOutputBatch output =
      complete_decode_rows(batch.reqs, batch.reservations, results);
  if (queued_decode_batch_)
    queued_decode_batch_.reset();
  else
    inflight_batch_.reset();
  return output;
}

NextBatchPlan Scheduler::abort_request(const std::string &rid, bool abort_all,
                                       bool defer_inflight,
                                       const std::string &abort_message) {
  NextBatchPlan plan;
  if (!abort_all && rid.empty()) {
    plan.running_batch = running_batch_;
    return plan;
  }
  std::vector<ReqPtr> matched;
  const auto collect = [&](const ReqPtr &req) {
    if (rid_matches(req, rid, abort_all) && !req->finished() &&
        !contains_req(matched, req)) {
      matched.push_back(req);
    }
  };
  for (const auto* owner : {&waiting_queue_, &decoding_, &chunked_,
                            &prefill_launched_, &deferred_})
    for (const auto& req : owner->items()) collect(req);
  std::vector<ReqPtr> immediate;
  for (const ReqPtr &req : matched) {
    const bool launched =
        (inflight_batch_ && contains_req(inflight_batch_->reqs, req)) ||
        (queued_decode_batch_ && contains_req(queued_decode_batch_->reqs, req));
    if (defer_inflight && (launched || decoding_.contains(req) || deferred_.contains(req))) {
      req->abort_pending = true;
      req->abort_message = abort_message;
    } else {
      req->abort_pending = false;
      immediate.push_back(req);
    }
  }
  const auto erase = [&](std::vector<ReqPtr> &reqs) {
    reqs.erase(std::remove_if(reqs.begin(), reqs.end(),
                              [&](const ReqPtr &req) {
                                return contains_req(immediate, req);
                              }),
               reqs.end());
  };
  // Owner-list removal is performed by RequestRetirer below.
  erase(running_batch_.reqs);
  if (contains_req(matched, chunked_req_)) {
    chunked_req_.reset();
  }
  if (inflight_batch_) {
    if (!defer_inflight) {
      erase(inflight_batch_->reqs);
      if (inflight_batch_->empty()) {
        inflight_batch_.reset();
      }
    }
  }
  for (const ReqPtr &req : immediate) {
    req->abort_pending = false;
    req->finished_reason = FinishReason{
        FinishReason::Kind::kAbort,
        abort_message.empty() ? "request aborted" : abort_message};
    if (!req->kv.is_released())
      plan.releases.push_back(release_req(req));
    else
      RequestRetirer::settle_output(req);
    plan.output.events.push_back(
        TokenOutputEvent{req->rid, {}, req->finished_reason});
  }
  if (!matched.empty()) {
    running_batch_.batch_is_full = false;
  }
  plan.running_batch = running_batch_;
  return plan;
}

} // namespace qvac_grid
