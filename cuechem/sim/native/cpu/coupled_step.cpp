// Coupled reaction-diffusion step (CPU): per-lane Newton on the block-tridiagonal system.
#include "coupled_step_cpu.h"

#include <algorithm>
#include <cstdint>

#include "block_tridiagonal_cpu.h"
#include "mass_action_cpu.h"

namespace cuechem::cpu {
namespace {

// Batches without mass-action events: one linear Crank-Nicolson step, no Newton.
CoupledStepResult diffusion_only_step(
    const torch::Tensor& state_in,
    const torch::Tensor& dt,
    const DiffusionBlocks& blocks,
    StatsCounters& stats,
    const torch::Tensor& active_case_mask,
    bool backward_euler) {
  const int64_t batch = state_in.size(0);
  const int64_t species = state_in.size(2);
  auto eye = torch::eye(species, state_in.options()).view({1, 1, species, species});
  auto operator_state = apply_block_operator(state_in, blocks);
  auto rhs = backward_euler
      ? state_in + dt.view({batch, 1, 1}) * blocks.source
      : state_in + 0.5 * dt.view({batch, 1, 1}) * operator_state +
      dt.view({batch, 1, 1}) * blocks.source;
  const double weight = backward_euler ? 1.0 : 0.5;
  auto lhs_diag = eye - weight * dt.view({batch, 1, 1, 1}) * blocks.diag;
  auto lhs_lower = -weight * dt.view({batch, 1, 1, 1}) * blocks.lower;
  auto lhs_upper = -weight * dt.view({batch, 1, 1, 1}) * blocks.upper;
  auto candidate = block_tridiagonal_solve(lhs_diag, lhs_lower, lhs_upper, rhs, stats);
  auto finite_case_mask = at::isfinite(candidate).all(2).all(1);
  auto accepted_case_mask =
      at::logical_and(active_case_mask, finite_case_mask);
  auto nonfinite_case_mask = at::logical_and(
      active_case_mask,
      at::logical_not(finite_case_mask));
  return {
      at::where(
          accepted_case_mask.view({batch, 1, 1}),
          candidate,
          state_in),
      accepted_case_mask,
      nonfinite_case_mask,
  };
}

// Newton linear system of one iteration: lhs * delta = residual.
struct NewtonSystem {
  torch::Tensor residual, lhs_diag, lhs_lower, lhs_upper;
};

// Trapezoid/Newton solve of one coupled step with chemistry; convergence is per lane.
class CoupledNewtonStep {
 public:
  CoupledNewtonStep(
      const torch::Tensor& state_in,
      const torch::Tensor& dt,
      const DiffusionBlocks& blocks,
      const SparseCvInputs& in,
      StatsCounters& stats,
      const torch::Tensor& active_case_mask,
      bool backward_euler)
      : in_(in),
        blocks_(blocks),
        stats_(stats),
        dt_(dt),
        active_(active_case_mask),
        batch_(state_in.size(0)),
        prev_(state_in),
        backward_euler_(backward_euler) {}

  CoupledStepResult run() {
    auto inactive_case_mask = at::logical_not(active_);
    predict();
    int64_t iterations_used = 0;
    for (int64_t iter = 0; iter < in_.coupled_newton_max_iters; ++iter) {
      if (!unresolved_.any().item<bool>()) {
        break;
      }
      if (!iterate(iter)) {
        break;
      }
      iterations_used = iter + 1;
    }
    stats_[kNewtonIterations] += iterations_used;
    stats_[kNewtonIterationsMax] =
        std::max(stats_[kNewtonIterationsMax], iterations_used);
    auto all_active_converged = at::logical_or(
        inactive_case_mask,
        accepted_);
    if (active_.any().item<bool>() &&
        all_active_converged.all().item<bool>()) {
      stats_[kNewtonConvergedSteps] += 1;
    }
    return {
        at::where(accepted_.view({batch_, 1, 1}), est_, prev_),
        accepted_,
        nonfinite_,
    };
  }

 private:
  // Explicit Euler predictor, clipped at zero; non-finite lanes are rejected.
  void predict() {
    const int64_t species = prev_.size(2);
    prev_diff_ = apply_block_operator(prev_, blocks_);
    prev_chem_ = mass_action_source_jacobian(prev_, in_, stats_).source;
    est_ = backward_euler_ ? prev_.clone() : at::clamp_min(
        prev_ + dt_.view({batch_, 1, 1}) * (prev_diff_ + blocks_.source + prev_chem_),
        0.0);
    auto predictor_finite_case_mask = at::isfinite(est_).all(2).all(1);
    nonfinite_ = at::logical_and(
        active_,
        at::logical_not(predictor_finite_case_mask));
    unresolved_ = at::logical_and(active_, predictor_finite_case_mask);
    accepted_ = torch::zeros_like(active_);
    est_ = at::where(
        predictor_finite_case_mask.view({batch_, 1, 1}),
        est_,
        prev_);
    identity_ =
        torch::eye(species, prev_.options()).view({1, 1, species, species});
  }

  NewtonSystem assemble() {
    auto est_diff = apply_block_operator(est_, blocks_);
    auto est_pair = mass_action_source_jacobian(est_, in_, stats_);
    auto est_chem = est_pair.source;
    auto chem_jac = est_pair.jacobian;
    const auto& dt = dt_;
    const int64_t batch = batch_;
    if (backward_euler_) {
      return {
          est_ - prev_ - dt.view({batch, 1, 1}) * est_diff -
              dt.view({batch, 1, 1}) * blocks_.source -
              dt.view({batch, 1, 1}) * est_chem,
          identity_ - dt.view({batch, 1, 1, 1}) * blocks_.diag -
              dt.view({batch, 1, 1, 1}) * chem_jac,
          -dt.view({batch, 1, 1, 1}) * blocks_.lower,
          -dt.view({batch, 1, 1, 1}) * blocks_.upper,
      };
    }
    auto residual =
        est_ - prev_ - 0.5 * dt.view({batch, 1, 1}) * (prev_diff_ + est_diff) -
        dt.view({batch, 1, 1}) * blocks_.source -
        0.5 * dt.view({batch, 1, 1}) * (prev_chem_ + est_chem);
    auto lhs_diag =
        identity_ - 0.5 * dt.view({batch, 1, 1, 1}) * blocks_.diag -
        0.5 * dt.view({batch, 1, 1, 1}) * chem_jac;
    auto lhs_lower = -0.5 * dt.view({batch, 1, 1, 1}) * blocks_.lower;
    auto lhs_upper = -0.5 * dt.view({batch, 1, 1, 1}) * blocks_.upper;
    return {residual, lhs_diag, lhs_lower, lhs_upper};
  }

  static torch::Tensor finite_system_mask(const NewtonSystem& system) {
    auto system_finite_case_mask = at::logical_and(
        at::isfinite(system.residual).all(2).all(1),
        at::isfinite(system.lhs_diag).all(3).all(2).all(1));
    system_finite_case_mask = at::logical_and(
        system_finite_case_mask,
        at::isfinite(system.lhs_lower).all(3).all(2).all(1));
    system_finite_case_mask = at::logical_and(
        system_finite_case_mask,
        at::isfinite(system.lhs_upper).all(3).all(2).all(1));
    return system_finite_case_mask;
  }

  // Lanes not being solved get identity systems so they stay bitwise frozen.
  torch::Tensor solve_masked(NewtonSystem& system, const torch::Tensor& solve_case_mask) {
    auto solve_value_view = solve_case_mask.view({batch_, 1, 1});
    auto solve_matrix_view = solve_case_mask.view({batch_, 1, 1, 1});
    system.residual = at::where(
        solve_value_view,
        system.residual,
        torch::zeros_like(system.residual));
    system.lhs_diag = at::where(
        solve_matrix_view,
        system.lhs_diag,
        identity_.expand_as(system.lhs_diag));
    system.lhs_lower = at::where(
        solve_matrix_view,
        system.lhs_lower,
        torch::zeros_like(system.lhs_lower));
    system.lhs_upper = at::where(
        solve_matrix_view,
        system.lhs_upper,
        torch::zeros_like(system.lhs_upper));
    return block_tridiagonal_solve(
        system.lhs_diag,
        system.lhs_lower,
        system.lhs_upper,
        system.residual,
        stats_);
  }

  // One Newton iteration; returns false when no lane had a finite system.
  bool iterate(int64_t iter) {
    auto system = assemble();
    auto system_finite_case_mask = finite_system_mask(system);
    auto system_nonfinite_case_mask = at::logical_and(
        unresolved_,
        at::logical_not(system_finite_case_mask));
    nonfinite_ = at::logical_or(nonfinite_, system_nonfinite_case_mask);
    auto solve_case_mask =
        at::logical_and(unresolved_, system_finite_case_mask);
    if (!solve_case_mask.any().item<bool>()) {
      unresolved_ = torch::zeros_like(unresolved_);
      return false;
    }
    auto delta = solve_masked(system, solve_case_mask);
    update_lanes(delta, solve_case_mask, iter + 1);
    return true;
  }

  // Applies the Newton update and the per-lane convergence test.
  void update_lanes(
      const torch::Tensor& delta,
      const torch::Tensor& solve_case_mask,
      int64_t iterations_used) {
    auto next = at::clamp_min(est_ - delta, 0.0);
    auto denom = in_.coupled_newton_atol +
        in_.coupled_newton_rtol *
            at::clamp_min(at::maximum(at::abs(est_), at::abs(prev_)), 1.0);
    auto metric =
        at::amax(at::abs(delta) / denom.clamp_min(1.0e-30), {1, 2});
    auto candidate_finite_case_mask = at::logical_and(
        at::isfinite(next).all(2).all(1),
        at::isfinite(delta).all(2).all(1));
    candidate_finite_case_mask = at::logical_and(
        candidate_finite_case_mask,
        at::isfinite(metric));
    auto candidate_nonfinite_case_mask = at::logical_and(
        solve_case_mask,
        at::logical_not(candidate_finite_case_mask));
    nonfinite_ = at::logical_or(nonfinite_, candidate_nonfinite_case_mask);

    auto converged_now = torch::zeros_like(active_);
    if (iterations_used >= in_.coupled_newton_min_iters) {
      converged_now = at::logical_and(
          at::logical_and(solve_case_mask, candidate_finite_case_mask),
          metric <= 1.0);
    }
    auto update_case_mask =
        at::logical_and(solve_case_mask, candidate_finite_case_mask);
    est_ = at::where(update_case_mask.view({batch_, 1, 1}), next, est_);
    accepted_ = at::logical_or(accepted_, converged_now);
    unresolved_ = at::logical_and(
        update_case_mask,
        at::logical_not(converged_now));
  }

  const SparseCvInputs& in_;
  const DiffusionBlocks& blocks_;
  StatsCounters& stats_;
  const torch::Tensor& dt_;
  const torch::Tensor active_;
  const int64_t batch_;
  const torch::Tensor prev_;
  const bool backward_euler_;
  torch::Tensor prev_diff_, prev_chem_, identity_, est_;
  torch::Tensor accepted_, unresolved_, nonfinite_;  // [B] bool lane masks
};

}  // namespace

CoupledStepResult coupled_reaction_diffusion_step(
    const torch::Tensor& state_in,
    const torch::Tensor& dt,
    const DiffusionBlocks& blocks,
    const SparseCvInputs& in,
    StatsCounters& stats,
    torch::Tensor active_case_mask,
    bool backward_euler) {
  const int64_t batch = state_in.size(0);
  TORCH_CHECK(
      active_case_mask.device().is_cpu() &&
          active_case_mask.scalar_type() == torch::kBool &&
          active_case_mask.dim() == 1 &&
          active_case_mask.size(0) == batch,
      "active_case_mask must be a CPU bool tensor with shape [B]");
  active_case_mask = active_case_mask.contiguous();
  if (in.all_ma_events.numel() == 0) {
    return diffusion_only_step(state_in, dt, blocks, stats, active_case_mask, backward_euler);
  }
  return CoupledNewtonStep(state_in, dt, blocks, in, stats, active_case_mask, backward_euler).run();
}

}  // namespace cuechem::cpu
