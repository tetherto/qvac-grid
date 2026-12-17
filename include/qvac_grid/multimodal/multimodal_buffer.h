#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <memory>
#include <utility>
#include <vector>

namespace qvac_grid {
class MultimodalSharedMemory;

// Composing requests and forwarding them to ranks copies CPU tensor handles,
// which share ownership; a mutation detaches so modifying one request cannot
// change a cached artifact or another request.
// This remains independent of LibTorch for frontend and scheduler IPC use.
class MultimodalBuffer {
 public:
  struct SharedHandle {
    std::uint64_t process_id = 0, descriptor = 0;
    bool operator==(const SharedHandle&) const = default;
  };
  using value_type = std::byte;
  using const_iterator = const std::byte*;

  MultimodalBuffer() = default;
  MultimodalBuffer(std::initializer_list<std::byte> bytes)
      : storage_(std::make_shared<Storage>(bytes)) {}
  MultimodalBuffer(std::vector<std::byte> bytes)
      : storage_(std::make_shared<Storage>(std::move(bytes))) {}

  [[nodiscard]] std::size_t size() const noexcept {
    return mapping_ ? mapped_size_ : (storage_ ? storage_->size() : 0);
  }
  [[nodiscard]] bool empty() const noexcept { return size() == 0; }
  [[nodiscard]] const std::byte* data() const noexcept {
    return mapping_ ? mapped_data_ : (storage_ ? storage_->data() : nullptr);
  }
  [[nodiscard]] const_iterator begin() const noexcept { return data(); }
  [[nodiscard]] const_iterator end() const noexcept {
    return empty() ? data() : data() + size();
  }
  [[nodiscard]] const std::byte& operator[](std::size_t i) const { return data()[i]; }
  [[nodiscard]] const std::byte& back() const { return data()[size()-1]; }
  [[nodiscard]] const SharedHandle& shared_handle() const noexcept { return handle_; }
  // Do not expose writable pointers/references: an escaped reference could
  // otherwise mutate a later copy without invoking the detachment boundary.
  void set(std::size_t i, std::byte value) { writable().at(i) = value; }
  void clear() noexcept { storage_.reset(); mapping_.reset(); mapped_data_=nullptr; mapped_size_=0; handle_={}; }
  void resize(std::size_t size) { writable().resize(size); }
  void push_back(std::byte value) { writable().push_back(value); }
  template<class It> void assign(It first, It last) {
    // Construct before replacing: the range may belong to this buffer.
    auto replacement = std::make_shared<Storage>(first, last);
    clear(); storage_=std::move(replacement);
  }
  bool operator==(const MultimodalBuffer& other) const {
    return data() == other.data() ||
        (size() == other.size() && std::equal(begin(), end(), other.begin()));
  }

 private:
  friend class MultimodalSharedMemory;
  using Storage = std::vector<std::byte>;
  Storage& writable() {
    if (mapping_) {
      auto replacement=std::make_shared<Storage>(begin(),end());
      clear(); storage_=std::move(replacement);
    }
    if (!storage_) storage_ = std::make_shared<Storage>();
    else if (!storage_.unique()) storage_ = std::make_shared<Storage>(*storage_);
    return *storage_;
  }
  std::shared_ptr<Storage> storage_;
  std::shared_ptr<void> mapping_;
  const std::byte* mapped_data_=nullptr;
  std::size_t mapped_size_=0;
  SharedHandle handle_;
};

} // namespace qvac_grid
