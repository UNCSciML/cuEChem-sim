#pragma once
// Workspace and host-sync-free speculative prefix of the fused Newton step.
#include "common.cuh"
#include "electrode.cuh"
#include "sparse_cv_inputs.h"

namespace cuechem::cuda {

struct NewtonWorkspaceCuda {
  bool valid = false;
  int64_t batch = 0;
  int64_t nodes = 0;
  int64_t species = 0;
  bool partitioned_route = false;
  int64_t dense_system_count = 0;
  // Static topology tensors, made contiguous once.
  torch::Tensor event_case;
  torch::Tensor event_param_row;
  torch::Tensor edge_state;
  torch::Tensor edge_stoich;
  torch::Tensor edge_order;
  torch::Tensor mass_action_params;
  torch::Tensor all_ma_events;
  torch::Tensor reactant_edge_start;
  torch::Tensor reactant_edges;
  torch::Tensor product_edge_start;
  torch::Tensor product_edges;
  // Newton work tensors, reused by every substep.
  torch::Tensor effective_active;  // [B] bool
  torch::Tensor active_dt;         // [B] compute dtype
  torch::Tensor prev_diff;         // [B, N, S]
  torch::Tensor prev_chem;         // [B, N, S]
  torch::Tensor est;               // [B, N, S]
  torch::Tensor est_chem;          // [B, N, S]
  torch::Tensor est_jac;           // [B, N, S, S]
  torch::Tensor lhs_diag;          // [B, N, S, S]
  torch::Tensor lhs_lower;         // [B, N-1, S, S]
  torch::Tensor lhs_upper;         // [B, N-1, S, S]
  torch::Tensor residual;          // [B, N, S]
  torch::Tensor finite_flags;      // [B] int32
  torch::Tensor delta;             // [B, N, S]
  torch::Tensor rhs_tilde;         // [B, N, S]
  torch::Tensor upper_factor;      // [B, N-1, S, S]
  torch::Tensor spike_w;           // [B, N, S, S] partitioned route only
  torch::Tensor metric;            // [B] float64
  torch::Tensor candidate_finite;  // [B] bool
  // [B] bool lane masks.
  torch::Tensor nonfinite_mask;
  torch::Tensor unresolved_mask;
  torch::Tensor solve_mask;
  torch::Tensor accepted_mask;
  // State ping-pong, interval checkpoint, deferred "lane not accepted" flag.
  torch::Tensor state_slots[2];
  torch::Tensor checkpoint;
  torch::Tensor pending_flag;      // [1] int32
};

// Requires S <= kMaxSpecies and at least one mass-action event.
NewtonWorkspaceCuda build_newton_workspace_cuda(
    const DiffusionScaffoldCuda& scaffold,
    const SparseCvInputs& in);

// The speculative prefix of coupled_reaction_diffusion_step_cuda,
// no host sync.  Returns the next state; sets ws.pending_flag if a lane is not
// accepted.  Stats assume every lane accepted; a replay restores them.
torch::Tensor speculative_prefix_trimmed_cuda(
    NewtonWorkspaceCuda& ws,
    const torch::Tensor& state_in,
    const torch::Tensor& dt_step,
    const torch::Tensor& active_mask,
    const torch::Tensor& failed_case_mask,
    const DiffusionScaffoldCuda& scaffold,
    const SparseCvInputs& in,
    StatsCounters& stats);

}  // namespace cuechem::cuda
