// CUDA sparse CV loop: rest phase, voltage scan, fixed-interval substepping
// (trimmed route with whole-interval replay) and halving of rejected steps.
#include "simulation.cuh"
#include <limits>

namespace cuechem::cuda {
namespace {

using torch::indexing::Slice;

// Intervals on the per-substep route after a replay: stiff stretches replay repeatedly and
// each discarded trimmed attempt wastes an interval. Both routes give identical results.
constexpr int64_t kTrimReplayBackoffIntervals = 32;

// Keep the rounding/order of the separate tensor subtraction, multiplications
// and additions; in particular, do not contract endpoint interpolation to FMA.
__global__ void substep_voltages_kernel(
    const double* __restrict__ voltage_start,
    int64_t start_stride,
    const double* __restrict__ voltage_end,
    int64_t end_stride,
    double frac0,
    double frac1,
    double* __restrict__ workspace,
    int64_t batch) {
  const int64_t lane = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (lane >= batch) {
    return;
  }
  const double start = voltage_start[lane * start_stride];
  const double delta = __dsub_rn(voltage_end[lane * end_stride], start);
  const double sub_start = __dadd_rn(start, __dmul_rn(delta, frac0));
  const double sub_end = __dadd_rn(start, __dmul_rn(delta, frac1));
  workspace[lane] = sub_start;
  workspace[batch + lane] = sub_end;
  workspace[2 * batch + lane] = __dmul_rn(0.5, __dadd_rn(sub_start, sub_end));
}

}  // namespace

CudaSparseCvSimulation::CudaSparseCvSimulation(const SparseCvInputs& inputs)
    : in_(inputs) {
  validate_arguments();
  batch_ = in_.state0.size(0);
  n_steps_ = in_.voltages.size(1) - 1;
  plan_rest_phase();
  state_ = in_.state0.clone();
  currents_ = torch::zeros({batch_, n_steps_ + 1}, in_.state0.options());

  has_mass_action_ = in_.all_ma_events.numel() > 0;
  build_workspaces();
  all_active_mask_ = torch::ones(
      {batch_}, torch::TensorOptions().dtype(torch::kBool).device(in_.state0.device()));
  failed_case_mask_ = torch::zeros_like(all_active_mask_);
  coupled_speculative_fast_path_available_ = has_mass_action_;
}

void CudaSparseCvSimulation::validate_arguments() const {
  const auto& state0 = in_.state0;
  TORCH_CHECK(state0.is_cuda(), "state0 must be CUDA");
  TORCH_CHECK(in_.voltages.is_cuda(), "voltages must be CUDA");
  TORCH_CHECK(in_.dt.is_cuda(), "dt must be CUDA");
  TORCH_CHECK(in_.rest_time_s.is_cuda(), "rest_time_s must be CUDA");
  TORCH_CHECK(in_.rest_dt_s.is_cuda(), "rest_dt_s must be CUDA");
  TORCH_CHECK(state0.scalar_type() == in_.voltages.scalar_type(), "dtype mismatch");
  TORCH_CHECK(state0.scalar_type() == in_.rest_time_s.scalar_type(), "dtype mismatch");
  TORCH_CHECK(state0.scalar_type() == in_.rest_dt_s.scalar_type(), "dtype mismatch");
  TORCH_CHECK(state0.scalar_type() == in_.diffusion.scalar_type(), "dtype mismatch");
  TORCH_CHECK(state0.dim() == 3, "state0 must have shape [B, N, S]");
  TORCH_CHECK(in_.voltages.dim() == 2, "voltages must have shape [B, T]");
  TORCH_CHECK(in_.time_substeps >= 1, "time_substeps must be >= 1");
  TORCH_CHECK(in_.cn_retry_depth >= 0 && in_.cn_retry_depth <= 12,
              "cn_retry_depth must be between 0 and 12");
  TORCH_CHECK(in_.startup_grading_depth >= 0 && in_.startup_grading_depth <= 30,
              "startup_grading_depth must be between 0 and 30");
  TORCH_CHECK(in_.startup_ramps >= 1 && in_.startup_ramps <=
              (std::numeric_limits<int64_t>::max() - in_.time_substeps) / (in_.startup_grading_depth + 1),
              "startup_ramps must be positive and fit the native step counter");
  TORCH_CHECK(
      state0.scalar_type() == torch::kFloat64,
      "native CUDA full sparse CV requires float64");
  TORCH_CHECK(state0.size(2) <= kMaxSpecies, "native CUDA full sparse CV supports at most 16 species");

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

// Each case rests rest_time_s / rest_steps_; rest_steps_ fits the longest rest.
void CudaSparseCvSimulation::plan_rest_phase() {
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

void CudaSparseCvSimulation::build_workspaces() {
  substep_voltage_workspace_ = torch::empty({3, batch_}, in_.voltages.options());
  substep_voltage_views_ = {
      substep_voltage_workspace_.select(0, 0),
      substep_voltage_workspace_.select(0, 1),
      substep_voltage_workspace_.select(0, 2),
      1.0,
  };
  diffusion_scaffold_ = build_diffusion_scaffold_cuda(in_);
  boundary_plan_ = build_electrode_boundary_plan_cuda(in_);
  if (has_mass_action_) {
    newton_workspace_ = build_newton_workspace_cuda(diffusion_scaffold_, in_);
  } else {
    electrode_only_workspace_ = build_electrode_only_workspace_cuda(diffusion_scaffold_);
  }
}

std::vector<torch::Tensor> CudaSparseCvSimulation::run() {
  rest_phase();
  record_current(0);
  scan_loop();
  return outputs();
}

void CudaSparseCvSimulation::rest_phase() {
  if (rest_steps_ <= 0) {
    return;
  }
  const auto voltage = in_.voltages.index({Slice(), 0});
  const auto nominal_dt = rest_dt_ / static_cast<double>(in_.time_substeps);
  patch_boundary_at(voltage);
  for (int64_t rest_step = 0; rest_step < rest_steps_; ++rest_step) {
    advance_interval(
        voltage,
        voltage,
        nominal_dt,
        true, rest_step == 0);
  }
}

void CudaSparseCvSimulation::scan_loop() {
  const auto nominal_dt = in_.dt / static_cast<double>(in_.time_substeps);
  auto slopes = in_.voltages.slice(1, 1) - in_.voltages.slice(1, 0, -1);
  auto reversals = (slopes.slice(1, 1).sign() != slopes.slice(1, 0, -1).sign())
      .any(0).to(torch::kCPU);
  for (int64_t step = 0; step < n_steps_; ++step) {
    advance_interval(
        in_.voltages.index({Slice(), step}),
        in_.voltages.index({Slice(), step + 1}),
        nominal_dt,
        false, step == 0 || reversals[step - 1].item<bool>());
    record_current(step + 1);
  }
}

void CudaSparseCvSimulation::record_current(int64_t column) {
  auto boundary = build_electrode_boundary(in_.voltages.index({Slice(), column}));
  auto surface = surface_concentration_cuda(boundary[0], boundary[1], state_);
  currents_.index_put_(
      {Slice(), column},
      current_at_cuda(in_.voltages.index({Slice(), column}), surface, in_));
}

std::vector<torch::Tensor> CudaSparseCvSimulation::outputs() {
  TORCH_CHECK(
      stats_[kAttemptedCaseSteps] ==
          stats_[kAcceptedCaseSteps] + stats_[kRejectedCaseSteps],
      "native CUDA coupled step accounting invariant violated");
  if (failed_case_mask_.any().item<bool>()) {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    auto failed_current_view = failed_case_mask_.view({batch_, 1});
    auto failed_state_view = failed_case_mask_.view({batch_, 1, 1});
    currents_.masked_fill_(failed_current_view, nan);
    state_.masked_fill_(failed_state_view, nan);
  }
  // Boundary solves defer their singular checks; raise the first here.
  check_electrode_boundary_solve_errors_cuda(boundary_plan_);
  stats_[kFullLoopSteps] +=
      n_steps_ * in_.time_substeps + rest_steps_ * in_.time_substeps;
  auto stats_tensor = torch::tensor(
      at::ArrayRef<int64_t>(stats_.value, kStatsCount),
      torch::TensorOptions().dtype(torch::kInt64).device(in_.state0.device()));
  return {currents_, state_, stats_tensor};
}

std::vector<torch::Tensor> CudaSparseCvSimulation::build_electrode_boundary(
    const torch::Tensor& voltage) {
  return electrode_boundary_cuda(voltage, boundary_plan_, in_, stats_);
}

void CudaSparseCvSimulation::patch_boundary_at(const torch::Tensor& voltage) {
  auto boundary = build_electrode_boundary(voltage);
  patch_diffusion_boundary_cuda(diffusion_scaffold_, boundary[0], boundary[1]);
}

// Patches the span's midpoint boundary once, unless fixed or prepatched.
void CudaSparseCvSimulation::ensure_diffusion_boundary(
    bool& diffusion_boundary_ready,
    bool boundary_prepatched,
    const torch::Tensor& voltage_start,
    const torch::Tensor& voltage_end) {
  if (diffusion_boundary_ready) {
    return;
  }
  if (boundary_prepatched) {
    // Already patched by the driver; count the two batched B-system solves a
    // rebuild would do so kLinearSystems matches the unpatched route.
    stats_[kLinearSystems] += 2 * boundary_plan_.batch;
    diffusion_boundary_ready = true;
    return;
  }
  patch_boundary_at(0.5 * (voltage_start + voltage_end));
  diffusion_boundary_ready = true;
}

CudaSparseCvSimulation::SubstepVoltages CudaSparseCvSimulation::substep_voltages(
    const torch::Tensor& voltage_start,
    const torch::Tensor& voltage_end,
    int64_t substep,
    bool graded_start,
    bool fixed_voltage) {
  const int64_t time_substeps = in_.time_substeps;
  const int64_t grading_depth = in_.startup_grading_depth;
  const int64_t ramps = in_.startup_ramps;
  const int64_t extra_steps = graded_start ? ramps * (grading_depth + 1) - 1 : 0;
  // Geometric ramps; trimmed attempts and replay share them.
  const bool graded = graded_start && substep <= extra_steps;
  const int64_t ramp_step = substep % (grading_depth + 1);
  const double offset = graded ? static_cast<double>(substep / (grading_depth + 1)) / ramps : 0.0;
  const double first = graded ? std::ldexp(1.0, ramp_step - grading_depth - 1) / ramps
      : static_cast<double>(substep - extra_steps);
  const double frac0 = (offset + (graded && ramp_step == 0 ? 0.0 : first)) / time_substeps;
  const double frac1 = (offset + (graded ? 2.0 * first : first + 1.0)) / time_substeps;
  SubstepVoltages voltages = substep_voltage_views_;
  if (fixed_voltage) {
    // Rest has a fixed boundary and needs no voltage preparation kernel.
    voltages.start = voltage_start;
    voltages.end = voltage_start;
    voltages.midpoint = voltage_start;
  } else if (batch_ > 0) {
    constexpr int threads = 128;
    const int blocks = static_cast<int>((batch_ + threads - 1) / threads);
    substep_voltages_kernel<<<blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
        voltage_start.data_ptr<double>(), voltage_start.stride(0),
        voltage_end.data_ptr<double>(), voltage_end.stride(0),
        frac0, frac1, substep_voltage_workspace_.data_ptr<double>(), batch_);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  voltages.dt_scale = graded ? (ramp_step == 0 ? 2.0 * first : first) : 1.0;
  return voltages;
}

// Runs the interval trimmed from a checkpoint; if a lane is not accepted at
// newton_min_iters, restores state and stats and replays it per substep.
void CudaSparseCvSimulation::advance_interval(
    const torch::Tensor& voltage_start,
    const torch::Tensor& voltage_end,
    const torch::Tensor& nominal_dt,
    bool fixed_diffusion_boundary,
    bool graded_start) {
  stats_[kFullLoopSteps] += graded_start ? in_.startup_ramps * (in_.startup_grading_depth + 1) - 1 : 0;
  // Startup damping uses the existing per-step route; ordinary intervals retain
  // the trimmed CN path. Depth zero remains the undamped CN control.
  const bool damped_start = graded_start && in_.startup_grading_depth > 0;
  if (damped_start || !coupled_speculative_fast_path_available_ ||
      trim_backoff_intervals_ > 0) {
    if (trim_backoff_intervals_ > 0) {
      --trim_backoff_intervals_;
    }
    advance_fixed_interval(
        voltage_start, voltage_end, nominal_dt, fixed_diffusion_boundary, graded_start);
    return;
  }
  newton_workspace_.checkpoint.copy_(state_);
  const StatsCounters saved_stats = stats_;
  newton_workspace_.pending_flag.zero_();
  advance_trimmed_interval(
      voltage_start, voltage_end, nominal_dt, fixed_diffusion_boundary, graded_start);
  // The interval's one deferred device->host read.
  if (newton_workspace_.pending_flag.item<int32_t>() == 0) {
    return;
  }
  stats_ = saved_stats;
  state_ = newton_workspace_.checkpoint.clone();
  advance_fixed_interval(
      voltage_start, voltage_end, nominal_dt, fixed_diffusion_boundary, graded_start);
  trim_backoff_intervals_ = kTrimReplayBackoffIntervals;
}

// Each substep runs exactly newton_min_iters Newton iterations, no host decision.
void CudaSparseCvSimulation::advance_trimmed_interval(
    const torch::Tensor& voltage_start,
    const torch::Tensor& voltage_end,
    const torch::Tensor& nominal_dt,
    bool fixed_diffusion_boundary,
    bool graded_start) {
  const int64_t extra_steps = graded_start ? in_.startup_ramps * (in_.startup_grading_depth + 1) - 1 : 0;
  for (int64_t substep = 0; substep < in_.time_substeps + extra_steps; ++substep) {
    const SubstepVoltages sub =
        substep_voltages(voltage_start, voltage_end, substep, graded_start, fixed_diffusion_boundary);
    auto sub_dt = sub.dt_scale == 1.0 ? nominal_dt : nominal_dt * sub.dt_scale;
    if (!fixed_diffusion_boundary) {
      patch_boundary_at(sub.midpoint);
      // Count the two logical B-system solves of ensure_diffusion_boundary on
      // the per-substep route, so stats match on both routes.
      stats_[kLinearSystems] += 2 * batch_;
    }
    state_ = speculative_prefix_trimmed_cuda(
        newton_workspace_,
        state_,
        sub_dt,
        all_active_mask_,
        failed_case_mask_,
        diffusion_scaffold_,
        in_,
        stats_);
  }
}

// Per-substep route: one coupled step per substep, halving rejected lanes.
void CudaSparseCvSimulation::advance_fixed_interval(
    const torch::Tensor& voltage_start,
    const torch::Tensor& voltage_end,
    const torch::Tensor& nominal_dt,
    bool fixed_diffusion_boundary,
    bool graded_start) {
  const int64_t extra_steps = graded_start ? in_.startup_ramps * (in_.startup_grading_depth + 1) - 1 : 0;
  for (int64_t substep = 0; substep < in_.time_substeps + extra_steps; ++substep) {
    const int64_t damping_steps = fixed_diffusion_boundary ? in_.startup_grading_depth + 1 : 2;
    backward_euler_ = graded_start && in_.startup_grading_depth > 0 && substep < damping_steps;
    const SubstepVoltages sub =
        substep_voltages(voltage_start, voltage_end, substep, graded_start, fixed_diffusion_boundary);
    auto sub_dt = sub.dt_scale == 1.0 ? nominal_dt : nominal_dt * sub.dt_scale;
    if (!fixed_diffusion_boundary) {
      patch_boundary_at(sub.midpoint);
    }
    if (!has_mass_action_) {
      advance_electrode_only(sub_dt);
    } else {
      state_ = advance_coupled_span(
          state_,
          sub.start,
          sub.end,
          sub_dt,
          fixed_diffusion_boundary,
          !fixed_diffusion_boundary,
          all_active_mask_,
          0,
          backward_euler_);
    }
  }
}

// No mass action: one step per substep, never subdivided (counters stay 0).
void CudaSparseCvSimulation::advance_electrode_only(const torch::Tensor& sub_dt) {
  auto result = coupled_attempt(state_, sub_dt, all_active_mask_, false, backward_euler_);
  const bool electrode_only_accepted = result.accepted_mask.all().item<bool>();
  if (!electrode_only_accepted) {
    // Report a deferred singular-boundary error before the generic one below.
    check_electrode_boundary_solve_errors_cuda(boundary_plan_);
  }
  TORCH_CHECK(
      electrode_only_accepted,
      "native CUDA electrode-only coupled step produced a nonfinite state");
  state_ = result.state;
}

CoupledStepResult CudaSparseCvSimulation::coupled_attempt(
    const torch::Tensor& state_in,
    const torch::Tensor& dt_step,
    const torch::Tensor& active_mask,
    bool speculative_min_iters,
    bool backward_euler) {
  if (!has_mass_action_) {
    return electrode_only_step_cuda(
        state_in, dt_step, active_mask, diffusion_scaffold_,
        electrode_only_workspace_, stats_, backward_euler);
  }
  auto active_dt = torch::where(active_mask, dt_step, torch::zeros_like(dt_step));
  return coupled_reaction_diffusion_step_cuda(
      state_in, active_dt, active_mask, diffusion_scaffold_, in_, stats_,
      speculative_min_iters, backward_euler);
}

// No host checks until newton_min_iters, then one sync.  kAllAccepted:
// `result` is committed; kContinue: `result` is the finished attempt with
// rejected lanes; kReplay: nonfinite prefix, stats restored, caller recomputes.
CudaSparseCvSimulation::SpeculativeOutcome CudaSparseCvSimulation::speculative_attempt(
    const torch::Tensor& state_in,
    const torch::Tensor& dt_step,
    const torch::Tensor& active_mask,
    bool backward_euler,
    CoupledStepResult& result) {
  const StatsCounters saved_stats = stats_;

  auto speculative_result = coupled_attempt(state_in, dt_step, active_mask, true, backward_euler);
  if (speculative_result.accepted_mask.all().item<bool>()) {
    if (!speculative_result.speculative_continued) {
      stats_[kNewtonConvergedSteps] += 1;
    }
    stats_[kAttemptedCaseSteps] += batch_;
    stats_[kAcceptedCaseSteps] += batch_;
    result = speculative_result;
    return SpeculativeOutcome::kAllAccepted;
  }
  if (!speculative_result.speculative_replay_required) {
    result = speculative_result;
    return SpeculativeOutcome::kContinue;
  }
  stats_ = saved_stats;
  return SpeculativeOutcome::kReplay;
}

// Rejected CN lanes subdivide up to cn_retry_depth, then try BE at the same h
// before quarantine. Only depth 0 tries the speculative prefix.
torch::Tensor CudaSparseCvSimulation::advance_coupled_span(
    const torch::Tensor& state_in,
    const torch::Tensor& voltage_start,
    const torch::Tensor& voltage_end,
    const torch::Tensor& dt_step,
    bool fixed_diffusion_boundary,
    bool boundary_prepatched,
    const torch::Tensor& active_mask,
    int64_t depth,
    bool backward_euler) {
  auto effective_active_mask = at::logical_and(
      active_mask,
      at::logical_not(failed_case_mask_));
  if (depth > 0) {
    // Surface a deferred boundary-solve failure before it drives every rejected
    // lane down the whole subdivision ladder (this path syncs anyway).
    check_electrode_boundary_solve_errors_cuda(boundary_plan_);
  }

  bool diffusion_boundary_ready = fixed_diffusion_boundary;
  CoupledStepResult result;
  bool have_coupled_result = false;
  if (depth == 0 && coupled_speculative_fast_path_available_) {
    ensure_diffusion_boundary(
        diffusion_boundary_ready, boundary_prepatched, voltage_start, voltage_end);
    const SpeculativeOutcome outcome =
        speculative_attempt(state_in, dt_step, effective_active_mask, backward_euler, result);
    if (outcome == SpeculativeOutcome::kAllAccepted) {
      return result.state;
    }
    have_coupled_result = outcome == SpeculativeOutcome::kContinue;
  }

  const int64_t active_count = effective_active_mask.sum().item<int64_t>();
  if (active_count == 0) {
    return state_in;
  }
  stats_[kSubdivisionMaxDepth] = std::max(stats_[kSubdivisionMaxDepth], depth);

  ensure_diffusion_boundary(
      diffusion_boundary_ready, boundary_prepatched, voltage_start, voltage_end);
  if (!have_coupled_result) {
    result = coupled_attempt(state_in, dt_step, effective_active_mask, false, backward_euler);
  }
  auto accepted_mask =
      at::logical_and(effective_active_mask, result.accepted_mask);
  auto rejected_mask = at::logical_and(
      effective_active_mask,
      at::logical_not(result.accepted_mask));
  const int64_t accepted_count = accepted_mask.sum().item<int64_t>();
  int64_t rejected_count = active_count - accepted_count;
  const int64_t nonfinite_count =
      at::logical_and(rejected_mask, result.nonfinite_mask)
          .sum()
          .item<int64_t>();
  stats_[kAttemptedCaseSteps] += active_count;
  stats_[kAcceptedCaseSteps] += accepted_count;
  stats_[kRejectedCaseSteps] += rejected_count;
  stats_[kNonfiniteRejectedCaseSteps] += nonfinite_count;
  if (depth > 0) {
    stats_[kSubstepsBelowDepthZero] += accepted_count;
  }

  auto committed = torch::where(
      accepted_mask.view({batch_, 1, 1}), result.state, state_in);
  if (rejected_count == 0) {
    return committed;
  }
  if (!backward_euler && depth >= in_.cn_retry_depth) {
    // Retry from the original accepted state with the same midpoint boundary.
    // Preserve successful CN lanes and account for both numerical attempts.
    auto fallback = coupled_attempt(state_in, dt_step, rejected_mask, false, true);
    auto recovered_mask = at::logical_and(rejected_mask, fallback.accepted_mask);
    const int64_t recovered_count = recovered_mask.sum().item<int64_t>();
    const int64_t fallback_nonfinite_count =
        at::logical_and(rejected_mask, fallback.nonfinite_mask).sum().item<int64_t>();
    stats_[kBeFallbackAttempts] += rejected_count;
    stats_[kBeFallbackAccepted] += recovered_count;
    stats_[kAttemptedCaseSteps] += rejected_count;
    stats_[kAcceptedCaseSteps] += recovered_count;
    stats_[kRejectedCaseSteps] += rejected_count - recovered_count;
    stats_[kNonfiniteRejectedCaseSteps] += fallback_nonfinite_count;
    if (depth > 0) {
      stats_[kSubstepsBelowDepthZero] += recovered_count;
    }
    committed = torch::where(
        recovered_mask.view({batch_, 1, 1}), fallback.state, committed);
    rejected_mask = at::logical_and(rejected_mask, at::logical_not(recovered_mask));
    rejected_count -= recovered_count;
    if (rejected_count == 0) {
      return committed;
    }
  }
  return retry_rejected_lanes(
      committed, voltage_start, voltage_end, dt_step, fixed_diffusion_boundary,
      rejected_mask, rejected_count, depth, backward_euler);
}

torch::Tensor CudaSparseCvSimulation::retry_rejected_lanes(
    const torch::Tensor& committed,
    const torch::Tensor& voltage_start,
    const torch::Tensor& voltage_end,
    const torch::Tensor& dt_step,
    bool fixed_diffusion_boundary,
    const torch::Tensor& rejected_mask,
    int64_t rejected_count,
    int64_t depth,
    bool backward_euler) {
  if (depth >= in_.cn_retry_depth) {
    stats_[kExhaustedCaseSteps] += rejected_count;
    failed_case_mask_ = at::logical_or(failed_case_mask_, rejected_mask);
    // Quarantined lanes would fail the all-lanes speculative check from now on.
    coupled_speculative_fast_path_available_ = false;
    return committed;
  }

  stats_[kSubdivisionRetries] += rejected_count;
  auto voltage_mid = 0.5 * (voltage_start + voltage_end);
  auto dt_half = 0.5 * dt_step;
  auto left = advance_coupled_span(
      committed,
      voltage_start,
      voltage_mid,
      dt_half,
      fixed_diffusion_boundary,
      /*boundary_prepatched=*/false,
      rejected_mask,
      depth + 1,
      backward_euler);
  return advance_coupled_span(
      left,
      voltage_mid,
      voltage_end,
      dt_half,
      fixed_diffusion_boundary,
      /*boundary_prepatched=*/false,
      rejected_mask,
      depth + 1,
      backward_euler);
}

}  // namespace cuechem::cuda
