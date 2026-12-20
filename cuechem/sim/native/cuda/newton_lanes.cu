// NewtonLanes: [B] bool lane masks of the masked Newton iteration.
#include "newton_lanes.cuh"

namespace cuechem::cuda {

NewtonLanes::NewtonLanes(
    const torch::Tensor& active_mask,
    const torch::Tensor& predictor_finite_mask,
    bool speculative_min_iters)
    : active_mask_(active_mask),
      inactive_mask_(at::logical_not(active_mask)),
      nonfinite_mask_(at::logical_and(
          active_mask,
          at::logical_not(predictor_finite_mask))),
      unresolved_mask_(at::logical_and(active_mask, predictor_finite_mask)),
      accepted_mask_(torch::zeros_like(active_mask)),
      speculative_prefix_active_(speculative_min_iters) {}

bool NewtonLanes::all_resolved() const {
  return !speculative_prefix_active_ && !unresolved_mask_.any().item<bool>();
}

torch::Tensor NewtonLanes::solve_mask(
    const torch::Tensor& system_finite_mask,
    bool& nothing_to_solve) {
  auto system_nonfinite_mask = at::logical_and(
      unresolved_mask_,
      at::logical_not(system_finite_mask));
  nonfinite_mask_ = at::logical_or(nonfinite_mask_, system_nonfinite_mask);
  auto solve = at::logical_and(unresolved_mask_, system_finite_mask);
  nothing_to_solve =
      !speculative_prefix_active_ && !solve.any().item<bool>();
  if (nothing_to_solve) {
    unresolved_mask_ = torch::zeros_like(unresolved_mask_);
  }
  return solve;
}

torch::Tensor NewtonLanes::record_update(
    const torch::Tensor& solve_mask,
    const torch::Tensor& candidate_finite_mask,
    const torch::Tensor& metric,
    int64_t iterations_used,
    int64_t newton_min_iters) {
  auto candidate_nonfinite_mask = at::logical_and(
      solve_mask,
      at::logical_not(candidate_finite_mask));
  nonfinite_mask_ = at::logical_or(nonfinite_mask_, candidate_nonfinite_mask);
  auto update_mask = at::logical_and(solve_mask, candidate_finite_mask);
  auto converged_now = torch::zeros_like(active_mask_);
  if (iterations_used >= newton_min_iters) {
    converged_now = at::logical_and(update_mask, metric <= 1.0);
  }
  accepted_mask_ = at::logical_or(accepted_mask_, converged_now);
  unresolved_mask_ = at::logical_and(
      update_mask,
      at::logical_not(converged_now));
  return update_mask;
}

bool NewtonLanes::stop_after_prefix(
    int64_t iterations_used,
    int64_t newton_min_iters) {
  if (!speculative_prefix_active_ || iterations_used < newton_min_iters) {
    return false;
  }
  auto all_active_converged = at::logical_or(inactive_mask_, accepted_mask_);
  if (all_active_converged.all().item<bool>()) {
    speculative_all_converged_ = true;
    return true;
  }
  // A finite prefix leaves the checked path's exact iterate and masks: go on.
  // A nonfinite one may have solved systems the checked path skips: replay.
  if (nonfinite_mask_.any().item<bool>()) {
    speculative_replay_required_ = true;
    return true;
  }
  speculative_continued_ = true;
  speculative_prefix_active_ = false;
  return false;
}

void NewtonLanes::reject_nonfinite_output(const torch::Tensor& est) {
  auto output_finite_mask = at::isfinite(est).all(2).all(1);
  auto output_nonfinite_mask = at::logical_and(
      accepted_mask_,
      at::logical_not(output_finite_mask));
  nonfinite_mask_ = at::logical_or(nonfinite_mask_, output_nonfinite_mask);
  accepted_mask_ = at::logical_and(accepted_mask_, output_finite_mask);
}

void NewtonLanes::record_stats(int64_t iterations_used, StatsCounters& stats) const {
  stats[kNewtonIterations] += iterations_used;
  stats[kNewtonIterationsMax] =
      std::max(stats[kNewtonIterationsMax], iterations_used);
  if (!speculative_all_converged_ && !speculative_replay_required_) {
    auto all_active_converged = at::logical_or(inactive_mask_, accepted_mask_);
    if (active_mask_.any().item<bool>() &&
        all_active_converged.all().item<bool>()) {
      stats[kNewtonConvergedSteps] += 1;
    }
  }
}

CoupledStepResult NewtonLanes::result(
    const torch::Tensor& est,
    const torch::Tensor& fallback) const {
  const int64_t batch = est.size(0);
  return {
      at::where(accepted_mask_.view({batch, 1, 1}), est, fallback),
      accepted_mask_,
      nonfinite_mask_,
      speculative_replay_required_,
      speculative_continued_,
  };
}

}  // namespace cuechem::cuda
