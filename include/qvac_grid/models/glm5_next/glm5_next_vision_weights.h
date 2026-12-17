#pragma once
#include "qvac_grid/models/glm5_next/glm5_next_vision.h"

namespace qvac_grid {
// Compatibility name for the target's original residency owner. The executable
// tower registers the same checkpoint tensors in the same target ModelWeights;
// no separate encoder allocation or checkpoint load is introduced.
using Glm5NextVisionWeights = Glm5NextVisionModel;
}  // namespace qvac_grid
