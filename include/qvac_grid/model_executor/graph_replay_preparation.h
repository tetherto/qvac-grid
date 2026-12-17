#pragma once
#include <functional>
#include <vector>

namespace qvac_grid {
// Capture-time host state needed by a replay (for example the weight
// contents at an address baked into a GEMM graph node).
using ReplayPreparations = std::vector<std::function<void()>>;
inline thread_local ReplayPreparations* recording_replay_preparations = nullptr;

class RecordReplayPreparations {
 public:
  explicit RecordReplayPreparations(ReplayPreparations& list)
      : previous_(recording_replay_preparations) {
    list.clear();
    recording_replay_preparations = &list;
  }
  ~RecordReplayPreparations() { recording_replay_preparations = previous_; }
 private:
  ReplayPreparations* previous_;
};
}  // namespace qvac_grid
