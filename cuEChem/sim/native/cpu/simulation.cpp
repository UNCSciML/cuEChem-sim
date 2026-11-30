// CPU sparse CV loop: validation, rest phase, voltage scan and halving of rejected steps.
#include "simulation_cpu.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

#include "coupled_step_cpu.h"
#include "electrode_cpu.h"

namespace cuechem::cpu {
namespace {

using torch::indexing::Slice;

}  // namespace

CpuSparseCvSimulation::CpuSparseCvSimulation(const SparseCvInputs& inputs, bool record_surface)
    : in_(inputs) {
  validate_arguments();
  // CPU and CUDA share the event-local CSR participant ranges.
  batch_ = in_.state0.size(0);
  nodes_ = in_.state0.size(1);
  n_steps_ = in_.voltages.size(1) - 1;
  plan_rest_phase();
  state_ = in_.state0.clone();
  currents_ = torch::zeros({batch_, n_steps_ + 1}, in_.state0.options());
  if (record_surface) {
    surface_history_ = torch::empty({batch_, n_steps_ + 1, in_.state0.size(2)}, state_.options());
  }
  failed_case_mask_ = torch::zeros(
      {batch_},
      torch::TensorOptions().dtype(torch::kBool).device(in_.state0.device()));
}

void CpuSparseCvSimulation::validate_arguments() const {
  const auto& state0 = in_.state0;
  TORCH_CHECK(state0.device().is_cpu(), "state0 must be CPU");
  TORCH_CHECK(in_.voltages.device().is_cpu(), "voltages must be CPU");
  TORCH_CHECK(in_.dt.device().is_cpu(), "dt must be CPU");
  TORCH_CHECK(in_.rest_time_s.device().is_cpu(), "rest_time_s must be CPU");
  TORCH_CHECK(in_.rest_dt_s.device().is_cpu(), "rest_dt_s must be CPU");
  TORCH_CHECK(state0.scalar_type() == in_.voltages.scalar_type(), "dtype mismatch");
  TORCH_CHECK(state0.scalar_type() == in_.rest_time_s.scalar_type(), "dtype mismatch");
  TORCH_CHECK(state0.scalar_type() == in_.rest_dt_s.scalar_type(), "dtype mismatch");
  TORCH_CHECK(state0.scalar_type() == in_.diffusion.scalar_type(), "dtype mismatch");
  TORCH_CHECK(state0.dim() == 3, "state0 must have shape [B, N, S]");
  TORCH_CHECK(in_.voltages.dim() == 2, "voltages must have shape [B, T]");
  TORCH_CHECK(in_.time_substeps >= 1, "time_substeps must be >= 1");
  TORCH_CHECK(in_.startup_grading_depth >= 0 && in_.startup_grading_depth <= 30,
              "startup_grading_depth must be between 0 and 30");
  TORCH_CHECK(in_.startup_ramps >= 1 && in_.startup_ramps <=
              (std::numeric_limits<int64_t>::max() - in_.time_substeps) / (in_.startup_grading_depth + 1),
              "startup_ramps must be positive and fit the native step counter");
  TORCH_CHECK(in_.cn_retry_depth >= 0 && in_.cn_retry_depth <= 12,
              "cn_retry_depth must be between 0 and 12");
  TORCH_CHECK(
      state0.scalar_type() == torch::kFloat64,
      "native CPU full sparse CV requires float64");

  TORCH_CHECK(in_.coupled_newton_max_iters >= 1, "coupled_newton_max_iters must be >= 1");
  TORCH_CHECK(in_.coupled_newton_min_iters >= 1, "coupled_newton_min_iters must be >= 1");
  TORCH_CHECK(
      in_.coupled_newton_min_iters <= in_.coupled_newton_max_iters,
      "coupled_newton_min_iters must be <= coupled_newton_max_iters");
  TORCH_CHECK(in_.coupled_newton_rtol >= 0.0, "coupled_newton_rtol must be non-negative");
  TORCH_CHECK(in_.coupled_newton_atol >= 0.0, "coupled_newton_atol must be non-negative");
  TORCH_CHECK(
      in_.coupled_newton_rtol > 0.0 || in_.coupled_newton_atol > 0.0,
      "coupled_newton_rtol or coupled_newton_atol must be positive");
}

// Rest steps of the longest rest; every case rests rest_time_s / rest_steps.
void CpuSparseCvSimulation::plan_rest_phase() {
  const auto& rest_time_s = in_.rest_time_s;
  const auto& rest_dt_s = in_.rest_dt_s;
  TORCH_CHECK(rest_time_s.dim() == 1, "rest_time_s must have shape [B]");
  TORCH_CHECK(rest_time_s.size(0) == batch_, "rest_time_s batch mismatch");
  TORCH_CHECK(at::isfinite(rest_time_s).all().item<bool>(), "rest_time_s must be finite");
  TORCH_CHECK((rest_time_s >= 0.0).all().item<bool>(), "rest_time_s must be non-negative");
  TORCH_CHECK(rest_dt_s.dim() == 1, "rest_dt_s must have shape [B]");
  TORCH_CHECK(rest_dt_s.size(0) == batch_, "rest_dt_s batch mismatch");
  TORCH_CHECK(at::isfinite(rest_dt_s).all().item<bool>(), "rest_dt_s must be finite");
  TORCH_CHECK((rest_dt_s > 0.0).all().item<bool>(), "rest_dt_s must be positive");
  if ((rest_time_s > 0.0).any().item<bool>()) {
    auto ratio = rest_time_s / at::clamp_min(rest_dt_s, 1.0e-30);
    rest_steps_ = std::max<int64_t>(
        int64_t(1),
        static_cast<int64_t>(std::ceil(ratio.max().item<double>())));
  }
  rest_dt_ = rest_steps_ > 0
      ? rest_time_s / static_cast<double>(rest_steps_)
      : torch::zeros_like(in_.dt);
}

std::vector<torch::Tensor> CpuSparseCvSimulation::run() {
  rest_phase();
  record_current(0);
  scan_loop();
  return outputs();
}

void CpuSparseCvSimulation::rest_phase() {
  if (rest_steps_ == 0) {
    return;
  }
  const auto voltage = in_.voltages.index({Slice(), 0});
  // The mesh, voltage and boundary kinetics are fixed during rest. Concentrations
  // still advance each step, but the linear diffusion operator is invariant.
  const DiffusionBlocks blocks = blocks_at(voltage);
  for (int64_t rest_step = 0; rest_step < rest_steps_; ++rest_step) {
    advance_fixed_interval(
        voltage, voltage, rest_dt_, true, &blocks, rest_step == 0);
  }
}

void CpuSparseCvSimulation::scan_loop() {
  auto slopes = in_.voltages.slice(1, 1) - in_.voltages.slice(1, 0, -1);
  auto reversals = (slopes.slice(1, 1).sign() != slopes.slice(1, 0, -1).sign())
      .any(0).to(torch::kCPU);
  for (int64_t step = 0; step < n_steps_; ++step) {
    advance_fixed_interval(
        in_.voltages.index({Slice(), step}),
        in_.voltages.index({Slice(), step + 1}),
        in_.dt,
        false, nullptr, step == 0 || reversals[step - 1].item<bool>());
    record_current(step + 1);
  }
}

void CpuSparseCvSimulation::record_current(int64_t column) {
  auto boundary = electrode_boundary(in_.voltages.index({Slice(), column}), in_, stats_);
  auto surface = surface_concentration(boundary, state_);
  if (surface_history_.defined()) {
    surface_history_.select(1, column).copy_(surface);
  }
  currents_.index_put_(
      {Slice(), column},
      current_at(in_.voltages.index({Slice(), column}), surface, in_));
}

DiffusionBlocks CpuSparseCvSimulation::blocks_at(const torch::Tensor& voltage) {
  auto boundary = electrode_boundary(voltage, in_, stats_);
  return build_diffusion_blocks(in_, boundary, nodes_);
}

torch::Tensor CpuSparseCvSimulation::all_cases_mask() const {
  return torch::ones(
      {batch_},
      torch::TensorOptions().dtype(torch::kBool).device(in_.state0.device()));
}

// Advances every lane over one waveform interval in time_substeps substeps,
// each at the blocks of its mid-substep potential.
void CpuSparseCvSimulation::advance_fixed_interval(
    const torch::Tensor& voltage_start,
    const torch::Tensor& voltage_end,
    const torch::Tensor& interval_dt,
    bool fixed_voltage,
    const DiffusionBlocks* fixed_blocks,
    bool graded_start) {
  const int64_t time_substeps = in_.time_substeps;
  const int64_t grading_depth = in_.startup_grading_depth;
  const int64_t ramps = in_.startup_ramps;
  auto nominal_dt = interval_dt / static_cast<double>(time_substeps);
  const int64_t extra_steps = graded_start ? ramps * (grading_depth + 1) - 1 : 0;
  stats_[kFullLoopSteps] += extra_steps;
  auto voltage_delta = voltage_end - voltage_start;
  for (int64_t substep = 0; substep < time_substeps + extra_steps; ++substep) {
    // Geometric ramps span only the first nominal microstep.
    const bool graded = graded_start && substep <= extra_steps;
    // The initial electrode boundary layer excites a broad range of stiff
    // modes. Dampen the first rest ramp; scan starts/reversals keep two steps.
    const int64_t damping_steps = fixed_voltage ? grading_depth + 1 : 2;
    backward_euler_ = graded && grading_depth > 0 && substep < damping_steps;
    const int64_t ramp_step = substep % (grading_depth + 1);
    const double offset = graded ? static_cast<double>(substep / (grading_depth + 1)) / ramps : 0.0;
    const double first = graded ? std::ldexp(1.0, ramp_step - grading_depth - 1) / ramps
                                : static_cast<double>(substep - extra_steps);
    const double frac0 = (offset + (graded && ramp_step == 0 ? 0.0 : first)) / time_substeps;
    const double frac1 = (offset + (graded ? 2.0 * first : first + 1.0)) / time_substeps;
    auto sub_dt = graded ? nominal_dt * (ramp_step == 0 ? 2.0 * first : first)
                         : nominal_dt;
    auto sub_voltage_start = voltage_start + voltage_delta * frac0;
    auto sub_voltage_end = voltage_start + voltage_delta * frac1;
    const DiffusionBlocks blocks = fixed_blocks == nullptr
        ? blocks_at(0.5 * (sub_voltage_start + sub_voltage_end))
        : *fixed_blocks;
    if (in_.all_ma_events.numel() == 0) {
      advance_electrode_only(sub_dt, blocks);
    } else {
      fixed_voltage_ = fixed_voltage;
      substep_blocks_ = &blocks;
      state_ = advance_coupled_cases(
          state_,
          sub_voltage_start,
          sub_voltage_end,
          sub_dt,
          all_cases_mask(),
          &blocks,
          0, backward_euler_);
      substep_blocks_ = nullptr;
    }
  }
}

// No chemistry: one direct step without subdivision, so its counters must stay zero.
void CpuSparseCvSimulation::advance_electrode_only(
    const torch::Tensor& sub_dt,
    const DiffusionBlocks& blocks) {
  auto result = coupled_reaction_diffusion_step(
      state_, sub_dt, blocks, in_, stats_, all_cases_mask(), backward_euler_);
  TORCH_CHECK(
      result.accepted_case_mask.all().item<bool>(),
      "native CPU electrode-only coupled step produced a nonfinite state");
  state_ = result.state;
}

// Rejected lanes subdivide up to cn_retry_depth. At that limit, a rejected CN
// step gets one same-h BE attempt before quarantine. Children rebuild scan blocks.
torch::Tensor CpuSparseCvSimulation::advance_coupled_cases(
    const torch::Tensor& state_at_interval_start,
    const torch::Tensor& child_voltage_start,
    const torch::Tensor& child_voltage_end,
    const torch::Tensor& dt_step,
    const torch::Tensor& active_case_mask,
    const DiffusionBlocks* fixed_blocks,
    int64_t depth,
    bool backward_euler) {
  auto eligible_case_mask = at::logical_and(
      active_case_mask,
      at::logical_not(failed_case_mask_));
  const int64_t attempted = eligible_case_mask.sum().item<int64_t>();
  if (attempted == 0) {
    return state_at_interval_start;
  }
  stats_[kSubdivisionMaxDepth] = std::max(stats_[kSubdivisionMaxDepth], depth);
  auto masked_dt = at::where(
      eligible_case_mask,
      dt_step,
      torch::zeros_like(dt_step));
  DiffusionBlocks varying_blocks;
  if (fixed_blocks == nullptr) {
    varying_blocks = blocks_at(0.5 * (child_voltage_start + child_voltage_end));
  }
  const auto& attempt_blocks =
      fixed_blocks == nullptr ? varying_blocks : *fixed_blocks;
  auto result = coupled_reaction_diffusion_step(
      state_at_interval_start, masked_dt, attempt_blocks, in_, stats_,
      eligible_case_mask, backward_euler);
  auto accepted_case_mask = at::logical_and(
      eligible_case_mask,
      result.accepted_case_mask);
  auto rejected_case_mask = at::logical_and(
      eligible_case_mask,
      at::logical_not(accepted_case_mask));
  const int64_t accepted = accepted_case_mask.sum().item<int64_t>();
  int64_t rejected = attempted - accepted;
  stats_[kAttemptedCaseSteps] += attempted;
  stats_[kAcceptedCaseSteps] += accepted;
  stats_[kRejectedCaseSteps] += rejected;
  if (depth > 0) {
    stats_[kSubstepsBelowDepthZero] += accepted;
  }
  stats_[kNonfiniteRejectedCaseSteps] +=
      at::logical_and(rejected_case_mask, result.nonfinite_case_mask)
          .sum()
          .item<int64_t>();
  if (rejected == 0) {
    return result.state;
  }
  auto committed = at::where(
      accepted_case_mask.view({batch_, 1, 1}), result.state, state_at_interval_start);
  if (depth >= in_.cn_retry_depth) {
    if (!backward_euler) {
      auto fallback_dt = at::where(rejected_case_mask, dt_step, torch::zeros_like(dt_step));
      auto fallback = coupled_reaction_diffusion_step(
          state_at_interval_start, fallback_dt, attempt_blocks, in_, stats_,
          rejected_case_mask, true);
      auto recovered = at::logical_and(rejected_case_mask, fallback.accepted_case_mask);
      const int64_t recovered_count = recovered.sum().item<int64_t>();
      stats_[kBeFallbackAttempts] += rejected;
      stats_[kBeFallbackAccepted] += recovered_count;
      stats_[kAttemptedCaseSteps] += rejected;
      stats_[kAcceptedCaseSteps] += recovered_count;
      stats_[kRejectedCaseSteps] += rejected - recovered_count;
      stats_[kNonfiniteRejectedCaseSteps] +=
          at::logical_and(rejected_case_mask, fallback.nonfinite_case_mask).sum().item<int64_t>();
      if (depth > 0) {
        stats_[kSubstepsBelowDepthZero] += recovered_count;
      }
      committed = at::where(recovered.view({batch_, 1, 1}), fallback.state, committed);
      rejected_case_mask = at::logical_and(rejected_case_mask, at::logical_not(recovered));
      rejected -= recovered_count;
    }
    stats_[kExhaustedCaseSteps] += rejected;
    failed_case_mask_ = at::logical_or(failed_case_mask_, rejected_case_mask);
    return committed;
  }
  stats_[kSubdivisionRetries] += rejected;
  auto half_dt = 0.5 * dt_step;
  auto voltage_mid = 0.5 * (child_voltage_start + child_voltage_end);
  const auto* child_fixed_blocks = fixed_voltage_ ? substep_blocks_ : nullptr;
  auto after_first_half = advance_coupled_cases(
      committed, child_voltage_start, voltage_mid, half_dt,
      rejected_case_mask, child_fixed_blocks, depth + 1, backward_euler);
  return advance_coupled_cases(
      after_first_half, voltage_mid, child_voltage_end, half_dt,
      rejected_case_mask, child_fixed_blocks, depth + 1, backward_euler);
}

std::vector<torch::Tensor> CpuSparseCvSimulation::outputs() {
  if (failed_case_mask_.any().item<bool>()) {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    currents_ = at::where(
        failed_case_mask_.view({batch_, 1}),
        torch::full_like(currents_, nan),
        currents_);
    state_ = at::where(
        failed_case_mask_.view({batch_, 1, 1}),
        torch::full_like(state_, nan),
        state_);
    if (surface_history_.defined()) {
      surface_history_.masked_fill_(failed_case_mask_.view({batch_, 1, 1}), nan);
    }
  }

  // Each attempted lane step is accepted or rejected; rejected ones are never committed.
  TORCH_CHECK(
      stats_[kAttemptedCaseSteps] ==
          stats_[kAcceptedCaseSteps] + stats_[kRejectedCaseSteps],
      "native CPU coupled step accounting invariant violated");
  stats_[kFullLoopSteps] +=
      n_steps_ * in_.time_substeps + rest_steps_ * in_.time_substeps;
  auto stats = torch::tensor(
      at::ArrayRef<int64_t>(stats_.value, kStatsCount),
      torch::TensorOptions().dtype(torch::kInt64).device(in_.state0.device()));
  if (surface_history_.defined()) {
    return {currents_, state_, stats, surface_history_};
  }
  return {currents_, state_, stats};
}

}  // namespace cuechem::cpu
