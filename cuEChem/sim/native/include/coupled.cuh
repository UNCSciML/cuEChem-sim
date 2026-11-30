#pragma once
// One coupled step: CN with lane-masked Newton, or a direct solve without chemistry.
// The first two graded startup microsteps may use backward Euler for damping.
#include "common.cuh"
#include "electrode.cuh"
#include "sparse_cv_inputs.h"

namespace cuechem::cuda {

struct CoupledStepResult {
  torch::Tensor state;
  torch::Tensor accepted_mask;
  torch::Tensor nonfinite_mask;
  // A speculative prefix can continue in place after ordinary finite
  // nonconvergence. Only a nonfinite prefix needs the exact slow replay.
  bool speculative_replay_required = false;
  bool speculative_continued = false;
};

// Advances the `active_mask` [B] lanes by `dt` [B]; `speculative_min_iters` runs
// the first newton_min_iters iterations without host convergence checks.
CoupledStepResult coupled_reaction_diffusion_step_cuda(
    torch::Tensor state_in,
    torch::Tensor dt,
    torch::Tensor active_mask,
    const DiffusionScaffoldCuda& scaffold,
    const SparseCvInputs& in,
    StatsCounters& stats,
    bool speculative_min_iters,
    bool backward_euler = false);

// Buffers reused by every electrode-only step. Two state slots keep the input
// separate from the solve output; no storage grows with the number of steps.
struct ElectrodeOnlyWorkspaceCuda {
  bool partitioned_route = false;
  torch::Tensor lhs_diag, lhs_lower, lhs_upper, rhs;
  torch::Tensor rhs_tilde, upper_factor, spike_w;
  torch::Tensor state_slots[2];
  torch::Tensor accepted_mask, nonfinite_mask;
};

ElectrodeOnlyWorkspaceCuda build_electrode_only_workspace_cuda(
    const DiffusionScaffoldCuda& scaffold);

// No mass-action events: lanes with a nonfinite result keep their state.
CoupledStepResult electrode_only_step_cuda(
    const torch::Tensor& state_in,
    const torch::Tensor& dt,
    const torch::Tensor& active_mask,
    const DiffusionScaffoldCuda& scaffold,
    ElectrodeOnlyWorkspaceCuda& workspace,
    StatsCounters& stats,
    bool backward_euler = false);

// Fused kernels (coupled_fused_kernels.cu).  The *_into_cuda launchers
// write caller-owned buffers; the others allocate their outputs.

// out = (diag, lower, upper) block operator applied to `state`.
void apply_block_operator_into_cuda(
    const torch::Tensor& state,
    const torch::Tensor& diag_blocks,
    const torch::Tensor& lower_blocks,
    const torch::Tensor& upper_blocks,
    torch::Tensor& result);
torch::Tensor apply_block_operator_cuda(
    torch::Tensor state,
    torch::Tensor diag_blocks,
    torch::Tensor lower_blocks,
    torch::Tensor upper_blocks);

// Clamped Euler predictor of the active lanes; inactive lanes copy `prev`.
void coupled_predict_into_cuda(
    const torch::Tensor& prev,
    const torch::Tensor& prev_diff,
    const torch::Tensor& source_blocks,
    const torch::Tensor& prev_chem,
    const torch::Tensor& dt,
    const torch::Tensor& active_mask,
    torch::Tensor& est);
torch::Tensor coupled_predict_cuda(
    torch::Tensor prev,
    torch::Tensor prev_diff,
    torch::Tensor source_blocks,
    torch::Tensor prev_chem,
    torch::Tensor dt,
    torch::Tensor active_mask);

// Newton system {lhs_diag, lhs_lower, lhs_upper, residual, finite_flags}.
// `finite_flags` must be all 1 on entry: the kernel only clears flags.
// `lhs_lower` / `lhs_upper` are written only when `store_offdiag` is set.
void coupled_system_into_cuda(
    const torch::Tensor& prev,
    const torch::Tensor& est,
    const torch::Tensor& prev_diff,
    const torch::Tensor& source_blocks,
    const torch::Tensor& prev_chem,
    const torch::Tensor& est_chem,
    const torch::Tensor& chem_jac,
    const torch::Tensor& diag_blocks,
    const torch::Tensor& lower_blocks,
    const torch::Tensor& upper_blocks,
    const torch::Tensor& dt,
    torch::Tensor& lhs_diag,
    torch::Tensor& lhs_lower,
    torch::Tensor& lhs_upper,
    torch::Tensor& residual,
    torch::Tensor& finite_flags,
    bool store_offdiag,
    bool backward_euler = false);
std::vector<torch::Tensor> coupled_system_cuda(
    torch::Tensor prev,
    torch::Tensor est,
    torch::Tensor prev_diff,
    torch::Tensor source_blocks,
    torch::Tensor prev_chem,
    torch::Tensor est_chem,
    torch::Tensor chem_jac,
    torch::Tensor diag_blocks,
    torch::Tensor lower_blocks,
    torch::Tensor upper_blocks,
    torch::Tensor dt,
    torch::Tensor lhs_lower,
    torch::Tensor lhs_upper,
    bool store_offdiag,
    bool backward_euler = false);

// True when the two off-diagonal block tensors exceed L2: store them on a step's first
// iteration only.  Smaller ones are re-stored each iteration to stay L2-resident.
bool coupled_offdiag_store_once(const torch::Tensor& lower_blocks);

// Identity / zero systems for the lanes outside `solve_mask`.
void neutralize_coupled_system_cuda(
    std::vector<torch::Tensor>& system,
    torch::Tensor solve_mask);

// est -= delta (clamped at 0) on the active lanes, with the per-lane metric
// max |delta| / (atol + rtol * scale) and a finite flag.
void coupled_update_into_cuda(
    torch::Tensor& est,
    const torch::Tensor& delta,
    const torch::Tensor& prev,
    const torch::Tensor& active_mask,
    double rtol,
    double atol,
    torch::Tensor& metric,
    torch::Tensor& finite_mask);
std::vector<torch::Tensor> coupled_update_cuda(
    torch::Tensor est,
    torch::Tensor delta,
    torch::Tensor prev,
    torch::Tensor active_mask,
    double rtol,
    double atol);

}  // namespace cuechem::cuda
