#pragma once
#include <algorithm>
#include <vector>

namespace qvac_grid {
// The submitter calls add before launching work. Record dependencies only
// when an expert image changes or a new stream first consumes that image.
template<class Stream>
class ExpertLayoutReaders {
 public:
  bool add(Stream stream) {
    if (std::find(readers_.begin(), readers_.end(), stream) != readers_.end()) return false;
    readers_.push_back(stream);
    return true;
  }

  template<class Wait>
  void before_write(Stream writer, Wait wait) {
    for (const auto reader : readers_) {
      if (reader != writer) wait(reader);
    }
    readers_.assign(1, writer);
  }

 private:
  std::vector<Stream> readers_;
};
}  // namespace qvac_grid
