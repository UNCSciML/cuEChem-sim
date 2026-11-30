#pragma once
// Lane masks of the masked Newton iteration of the fused coupled step.
#include "common.cuh"
#include "coupled.cuh"

namespace cuechem::cuda {

class NewtonLanes {
 public:
  // Active lanes start unresolved if their predictor is finite, else nonfinite.
  // `speculative_min_iters` skips host checks for the first newton_min_iters.
  NewtonLanes(
      const torch::Tensor& active_mask,
      const torch::Tensor& predictor_finite_mask,
      bool speculative_min_iters);

  // No unresolved lane is left (never reported inside the prefix).
  bool all_resolved() const;

  // Flags lanes with a nonfinite system and returns the lanes to solve; outside
  // the prefix, an empty set resolves every lane and sets `nothing_to_solve`.
  torch::Tensor solve_mask(
      const torch::Tensor& system_finite_mask,
      bool& nothing_to_solve);

  // A finite candidate converges on metric <= 1 once iterations_used >=
  // newton_min_iters; a nonfinite one fails its lane.  Returns advanced lanes.
  torch::Tensor record_update(
      const torch::Tensor& solve_mask,
      const torch::Tensor& candidate_finite_mask,
      const torch::Tensor& metric,
      int64_t iterations_used,
      int64_t newton_min_iters);

  // After the prefix: true if every active lane converged or a nonfinite lane
  // forces a replay; false continues on the host-checked path.
  bool stop_after_prefix(int64_t iterations_used, int64_t newton_min_iters);

  // Rejects accepted lanes whose final iterate `est` is nonfinite.
  void reject_nonfinite_output(const torch::Tensor& est);

  // Newton iteration counters and the converged-step count of the step.
  void record_stats(int64_t iterations_used, StatsCounters& stats) const;

  // where(accepted, est, fallback) with the step's masks and prefix flags.
  CoupledStepResult result(
      const torch::Tensor& est,
      const torch::Tensor& fallback) const;

 private:
  torch::Tensor active_mask_;
  torch::Tensor inactive_mask_;
  torch::Tensor nonfinite_mask_;
  torch::Tensor unresolved_mask_;
  torch::Tensor accepted_mask_;
  bool speculative_prefix_active_;
  bool speculative_all_converged_ = false;
  bool speculative_replay_required_ = false;
  bool speculative_continued_ = false;
};

}  // namespace cuechem::cuda
