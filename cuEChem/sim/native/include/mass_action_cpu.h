#pragma once
// Mass-action chemistry (CPU): per-node source term and its concentration Jacobian.
#include <torch/extension.h>

#include "sparse_cv_inputs.h"
#include "stats.h"

namespace cuechem::cpu {

struct SourceJacobian {
  torch::Tensor source;    // [B, N, S]
  torch::Tensor jacobian;  // [B, N, S, S]
};

// Evaluates all mass-action events at `conc` [B, N, S]; zeros (not counted) if there are none.
SourceJacobian mass_action_source_jacobian(
    const torch::Tensor& conc,
    const SparseCvInputs& in,
    StatsCounters& stats);

}  // namespace cuechem::cpu
