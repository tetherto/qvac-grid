#include "qvac_grid/model_executor/model_runner.h"
#include "qvac_grid/distributed/nccl_group.h"
#include "qvac_grid/distributed/parallel_state.h"

#include <cstdlib>
#include <iostream>
#include <stdexcept>

int main() {
  try {
    using namespace qvac_grid;
    // No CUDA context is needed for rejected layouts or a TP1 identity group.
    for (auto devices : {std::vector<int>{}, std::vector<int>{0, 1}, std::vector<int>{0, 0}}) {
      bool rejected = false;
      try { NcclGroup group(std::move(devices)); }
      catch (const std::invalid_argument&) { rejected = true; }
      if (!rejected) throw std::runtime_error("legacy collective topology was accepted");
    }
    unsetenv("QVAC_GRID_TP_WORLD_SIZE"); unsetenv("QVAC_GRID_TP_RANK");
    std::weak_ptr<NcclGroup> weak;
    {
      ModelRunnerConfig config; config.devices = {0};
      ModelRunner target(config);
      weak = target.group();
      if (!target.group()->single_rank_mode() || target.group()->world_size() != 1 ||
          target.group()->rank() != 0 || get_tp_group() != target.group() ||
          target.attention_tp_group() != target.group())
        throw std::runtime_error("target runner does not own the process TP group");
      bool missing_profile = false;
      try { (void)target.pre_model_load_available_bytes(); }
      catch (const std::logic_error&) { missing_profile = true; }
      if (!missing_profile) throw std::runtime_error("missing shared memory baseline was accepted");
      config.init_collectives = false; config.group = target.group();
      ModelRunner draft(config);
      if (draft.group() != target.group() || draft.attention_tp_group() != target.group())
        throw std::runtime_error("draft runner created a separate communicator");
      config.dp_attention = DpAttentionConfig{ParallelTopology(1), 0, 16};
      config.attention_tp_group = target.attention_tp_group();
      ModelRunner dp1_draft(config);
      if (dp1_draft.attention_tp_group() != target.group())
        throw std::runtime_error("DP1 draft did not alias its target group");
      const auto rejects_config = [](const ModelRunnerConfig& value) {
        try { ModelRunner invalid(value); }
        catch (const std::invalid_argument&) { return; }
        throw std::runtime_error("inconsistent runner attention ownership was accepted");
      };
      auto bad = config;
      bad.dp_attention.reset(); rejects_config(bad);
      bad = config; bad.init_collectives = true; rejects_config(bad);
      bad = config; bad.group.reset(); rejects_config(bad);
      bad = config; bad.dp_attention = DpAttentionConfig{ParallelTopology(2, 2), 0, 16};
      rejects_config(bad);
      bad = config; bad.devices = {1}; rejects_config(bad);
      bad = config;
      bad.attention_tp_group = NcclGroup::create_process_group(0, 0, 1, ncclUniqueId{});
      rejects_config(bad);
      bad = config; bad.attention_tp_group.reset();
      ModelRunner implicit_dp1(bad);
      if (implicit_dp1.attention_tp_group() != target.group())
        throw std::runtime_error("DP1 adoption allocated another group");
      config.profile_memory_before_load = true;
      bool rejected = false;
      try { ModelRunner invalid_draft(config); }
      catch (const std::invalid_argument&) { rejected = true; }
      if (!rejected) throw std::runtime_error("draft independently profiled its target group");
    }
    if (!weak.expired()) throw std::runtime_error("parallel_state retained TP group ownership");
    bool rejected = false;
    try { (void)get_tp_group(); }
    catch (const std::logic_error&) { rejected = true; }
    if (!rejected) throw std::runtime_error("uninitialized process TP group was accepted");
    std::cout << "runner collective ownership and rejected layouts pass\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n'; return 1;
  }
}
