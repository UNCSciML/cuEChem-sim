// Fused coupled step: the trapezoid Newton iteration on the kernels of
// coupled_fused_kernels.cu; the host decides only at convergence checks.
#include "block_tridiagonal.cuh"
#include "coupled.cuh"
#include "mass_action.cuh"
#include "newton_lanes.cuh"

namespace cuechem::cuda {
namespace {

// Fused-route mass-action {source, jac} of `conc`, counted in `stats`
// (`jac` undefined without `with_jacobian`).
std::vector<torch::Tensor> fused_source_jacobian_cuda(
    const torch::Tensor& conc,
    const SparseCvInputs& in,
    StatsCounters& stats,
    bool with_jacobian = true) {
  auto pair = mass_action_source_jacobian_ranges_cuda(
      conc.contiguous(),
      in.event_case.contiguous(),
      in.event_param_row.contiguous(),
      in.edge_state.contiguous(),
      in.edge_stoich.contiguous(),
      in.edge_order.contiguous(),
      in.mass_action_params.contiguous(),
      in.all_ma_events.contiguous(),
      in.fused_reactant_edge_start.contiguous(),
      in.fused_reactant_edges.contiguous(),
      in.fused_product_edge_start.contiguous(),
      in.fused_product_edges.contiguous(),
      in.concentration_floor,
      with_jacobian);
  stats[kReactionCalls] += 1;
  return pair;
}

}  // namespace

CoupledStepResult coupled_reaction_diffusion_step_cuda(
    torch::Tensor state_in,
    torch::Tensor dt,
    torch::Tensor active_mask,
    const DiffusionScaffoldCuda& scaffold,
    const SparseCvInputs& in,
    StatsCounters& stats,
    bool speculative_min_iters,
    bool backward_euler) {
  const torch::Tensor& diag_blocks = scaffold.diag_blocks;
  const torch::Tensor& lower_blocks = scaffold.lower_blocks;
  const torch::Tensor& upper_blocks = scaffold.upper_blocks;
  const torch::Tensor& source_blocks = scaffold.source_blocks;
  TORCH_CHECK(state_in.size(2) <= kMaxSpecies, "fused coupled step supports at most 16 species");
  const int64_t batch = state_in.size(0);
  TORCH_CHECK(
      active_mask.is_cuda() && active_mask.scalar_type() == torch::kBool &&
          active_mask.dim() == 1 && active_mask.size(0) == batch,
      "active_mask must be a CUDA bool tensor with shape [B]");
  active_mask = active_mask.contiguous();

  // BE starts at prev; CN keeps its clamped explicit-Euler predictor.
  const torch::Tensor& prev = state_in;
  auto prev_diff =
      apply_block_operator_cuda(prev, diag_blocks, lower_blocks, upper_blocks);
  // The start-of-step Jacobian is never read: compute the source only.
  auto prev_pair =
      fused_source_jacobian_cuda(prev, in, stats, /*with_jacobian=*/false);
  auto prev_chem = prev_pair[0];
  auto est = backward_euler ? prev.clone() : coupled_predict_cuda(
      prev,
      prev_diff,
      source_blocks,
      prev_chem,
      dt,
      active_mask);
  auto predictor_finite_mask = at::isfinite(est).all(2).all(1);
  NewtonLanes lanes(active_mask, predictor_finite_mask, speculative_min_iters);
  est = at::where(
      predictor_finite_mask.view({batch, 1, 1}),
      est,
      prev);

  int64_t iterations_used = 0;
  auto lhs_lower = torch::empty_like(lower_blocks);
  auto lhs_upper = torch::empty_like(upper_blocks);
  const bool offdiag_store_once = coupled_offdiag_store_once(lower_blocks);
  for (int64_t iter = 0; iter < in.coupled_newton_max_iters; ++iter) {
    if (lanes.all_resolved()) {
      break;
    }
    auto est_pair = fused_source_jacobian_cuda(est, in, stats);
    auto system = coupled_system_cuda(
        prev,
        est,
        prev_diff,
        source_blocks,
        prev_chem,
        est_pair[0],
        est_pair[1],
        diag_blocks,
        lower_blocks,
        upper_blocks,
        dt,
        lhs_lower,
        lhs_upper,
        /*store_offdiag=*/iter == 0 || !offdiag_store_once,
        backward_euler);
    bool nothing_to_solve = false;
    auto solve_mask = lanes.solve_mask(system[4] != 0, nothing_to_solve);
    if (nothing_to_solve) {
      break;
    }

    neutralize_coupled_system_cuda(system, solve_mask.contiguous());
    auto delta = block_tridiagonal_solve_counted_cuda(
        system[0],
        system[1],
        system[2],
        system[3],
        stats);
    // Updates est in place on the solve_mask lanes.
    auto update = coupled_update_cuda(
        est,
        delta,
        prev,
        solve_mask,
        in.coupled_newton_rtol,
        in.coupled_newton_atol);
    // update[1] already certifies every value the kernel read or wrote, and the
    // metric update[0] is finite exactly when it is set: no extra isfinite needed.
    iterations_used = iter + 1;
    lanes.record_update(
        solve_mask,
        update[1],
        update[0],
        iterations_used,
        in.coupled_newton_min_iters);
    if (lanes.stop_after_prefix(iterations_used, in.coupled_newton_min_iters)) {
      break;
    }
  }
  stats[kFusedCoupledSteps] += 1;
  lanes.reject_nonfinite_output(est);
  lanes.record_stats(iterations_used, stats);
  return lanes.result(est, state_in);
}

}  // namespace cuechem::cuda
