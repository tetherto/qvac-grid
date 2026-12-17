// The model families. Shared code finds adapters only through this table
// (model_adapter_entries); a new family adds its entries here.

#include "qvac_grid/model_executor/model_adapter.h"
#include "qvac_grid/models/deepseek_v41/deepseek_v41_model_adapter.h"

#include "qvac_grid/models/deepseek_v4/deepseek_v4_model_adapter.h"
#include "qvac_grid/models/qwen3_5/qwen3_5_model_adapter.h"
#include "qvac_grid/models/qwen4_exp/qwen_model_adapter.h"
#include "qvac_grid/models/glm5_next/glm5_next_model_adapter.h"
#include "qvac_grid/models/dflash/dflash_model_adapter.h"
#include "qvac_grid/models/glm_moe_dsa/glm_moe_dsa_model_adapter.h"

#include <vector>

namespace qvac_grid {

const std::vector<ModelAdapterEntry>& model_adapter_entries() {
  static const std::vector<ModelAdapterEntry> entries = [] {
    std::vector<ModelAdapterEntry> all;
    for (auto family : {&qwen_model_adapter_entries, &deepseek_v4_model_adapter_entries,
                        &qwen3_5_model_adapter_entries, &glm5_next_model_adapter_entries, &deepseek_v41_model_adapter_entries,
                        &dflash_model_adapter_entries,
                        &glm_moe_dsa_model_adapter_entries})
      for (const auto& entry : family()) all.push_back(entry);
    return all;
  }();
  return entries;
}

}  // namespace qvac_grid
