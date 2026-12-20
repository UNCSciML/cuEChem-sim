#pragma once
// One coupled step (CPU): Crank-Nicolson diffusion, trapezoid chemistry, lane-masked Newton.
#include <torch/extension.h>

#include "diffusion_operator_cpu.h"
#include "sparse_cv_inputs.h"
#include "stats.h"

namespace cuechem::cpu {

struct CoupledStepResult {
  torch::Tensor state;                // [B, N, S]; rejected lanes keep the input
  torch::Tensor accepted_case_mask;   // [B] bool
  torch::Tensor nonfinite_case_mask;  // [B] bool, rejected for non-finite values
};

// Advances the lanes of `active_case_mask` [B] (CPU bool) by `dt` [B].
CoupledStepResult coupled_reaction_diffusion_step(
    const torch::Tensor& state_in,
    const torch::Tensor& dt,
    const DiffusionBlocks& blocks,
    const SparseCvInputs& in,
    StatsCounters& stats,
    torch::Tensor active_case_mask,
    bool backward_euler = false);

}  // namespace cuechem::cpu
