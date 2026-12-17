#pragma once

#include <cstddef>
#include <memory>
#include <optional>
#include <vector>

namespace qvac_grid {
struct Req;
class RequestRetirer;

// The request lists used by serving.
enum class ListKind { Waiting, Decoding, Chunked, PrefillLaunched, Grammar, Deferred };

// A request has exactly one lifecycle owner. ScheduleBatch rows are
// snapshots, not owners: an overlapped result may retain a row after it moves
// to another list or retires. Only move_requests and RequestRetirer may change
// membership; reorder may only permute the existing requests.
class ReqList final {
public:
  using Items = std::vector<std::shared_ptr<Req>>;
  explicit ReqList(ListKind kind) : kind_(kind) {}
  ~ReqList();
  ReqList(const ReqList&) = delete;
  ReqList& operator=(const ReqList&) = delete;
  ReqList(ReqList&&) = delete;
  ReqList& operator=(ReqList&&) = delete;

  [[nodiscard]] ListKind kind() const noexcept { return kind_; }
  [[nodiscard]] const Items& items() const;
  [[nodiscard]] std::size_t size() const noexcept { return items_.size() - num_left_; }
  [[nodiscard]] bool empty() const noexcept { return size() == 0; }
  [[nodiscard]] bool contains(const std::shared_ptr<Req>& req) const noexcept;
  void reorder(Items items);

private:
  friend void move_requests(const Items&, ReqList&, std::optional<std::size_t>);
  friend class RequestRetirer;
  void leave(const std::shared_ptr<Req>& req) noexcept;
  void compact() const;
  ListKind kind_;
  mutable Items items_;
  mutable std::size_t num_left_ = 0;
};

void move_requests(const ReqList::Items& reqs, ReqList& destination,
                   std::optional<std::size_t> at = std::nullopt);
} // namespace qvac_grid
