#pragma once
// CudaSparseCvSimulation: the native CUDA sparse CV loop (simulation.cu).
#include <cstdint>
#include <vector>

#include "common.cuh"
#include "coupled.cuh"
#include "electrode.cuh"
#include "newton_trims.cuh"
#include "sparse_cv_inputs.h"

namespace cuechem::cuda {

class CudaSparseCvSimulation {
 public:
  // `inputs` is held by reference and must outlive run().
  explicit CudaSparseCvSimulation(const SparseCvInputs& inputs);

  // Returns {currents [B, T], final_state [B, N, S], stats int64[kStatsCount]}.
  std::vector<torch::Tensor> run();

 private:
  void validate_arguments() const;
  void plan_rest_phase();
  void build_workspaces();

  void rest_phase();
  void scan_loop();
  void record_current(int64_t column);
  std::vector<torch::Tensor> outputs();

  std::vector<torch::Tensor> build_electrode_boundary(const torch::Tensor& voltage);
  void patch_boundary_at(const torch::Tensor& voltage);
  void ensure_diffusion_boundary(
      bool& diffusion_boundary_ready,
      bool boundary_prepatched,
      const torch::Tensor& voltage_start,
      const torch::Tensor& voltage_end);

  struct SubstepVoltages {
    torch::Tensor start;
    torch::Tensor end;
    torch::Tensor midpoint;
    double dt_scale;
  };
  SubstepVoltages substep_voltages(
      const torch::Tensor& voltage_start,
      const torch::Tensor& voltage_end,
      int64_t substep,
      bool graded_start,
      bool fixed_voltage);
  void advance_interval(
      const torch::Tensor& voltage_start,
      const torch::Tensor& voltage_end,
      const torch::Tensor& nominal_dt,
      bool fixed_diffusion_boundary,
      bool graded_start = false);
  void advance_trimmed_interval(
      const torch::Tensor& voltage_start,
      const torch::Tensor& voltage_end,
      const torch::Tensor& nominal_dt,
      bool fixed_diffusion_boundary,
      bool graded_start);
  void advance_fixed_interval(
      const torch::Tensor& voltage_start,
      const torch::Tensor& voltage_end,
      const torch::Tensor& nominal_dt,
      bool fixed_diffusion_boundary,
      bool graded_start);
  void advance_electrode_only(const torch::Tensor& sub_dt);

  enum class SpeculativeOutcome { kAllAccepted, kContinue, kReplay };
  CoupledStepResult coupled_attempt(
      const torch::Tensor& state_in,
      const torch::Tensor& dt_step,
      const torch::Tensor& active_mask,
      bool speculative_min_iters,
      bool backward_euler);
  SpeculativeOutcome speculative_attempt(
      const torch::Tensor& state_in,
      const torch::Tensor& dt_step,
      const torch::Tensor& active_mask,
      bool backward_euler,
      CoupledStepResult& result);
  torch::Tensor advance_coupled_span(
      const torch::Tensor& state_in,
      const torch::Tensor& voltage_start,
      const torch::Tensor& voltage_end,
      const torch::Tensor& dt_step,
      bool fixed_diffusion_boundary,
      bool boundary_prepatched,
      const torch::Tensor& active_mask,
      int64_t depth,
      bool backward_euler);
  torch::Tensor retry_rejected_lanes(
      const torch::Tensor& committed,
      const torch::Tensor& voltage_start,
      const torch::Tensor& voltage_end,
      const torch::Tensor& dt_step,
      bool fixed_diffusion_boundary,
      const torch::Tensor& rejected_mask,
      int64_t rejected_count,
      int64_t depth,
      bool backward_euler);

  const SparseCvInputs& in_;
  int64_t batch_ = 0;
  int64_t n_steps_ = 0;
  int64_t rest_steps_ = 0;
  torch::Tensor rest_dt_;            // [B] rest substep interval
  torch::Tensor state_;              // [B, N, S]
  torch::Tensor currents_;           // [B, T]
  // Reused on the current stream after each nominal substep and all its retries
  // have queued their reads. Recursive retries use separate midpoint tensors.
  torch::Tensor substep_voltage_workspace_;  // [3, B] start, end, midpoint
  SubstepVoltages substep_voltage_views_;
  StatsCounters stats_;
  bool has_mass_action_ = false;
  // Scheduled startup method; recursive retries carry their own method value.
  bool backward_euler_ = false;
  DiffusionScaffoldCuda diffusion_scaffold_;
  ElectrodeBoundaryPlanCuda boundary_plan_;
  ElectrodeOnlyWorkspaceCuda electrode_only_workspace_;
  // Trimmed Newton route (newton_trims.cu); built for mass-action batches only.
  NewtonWorkspaceCuda newton_workspace_;
  // Intervals left on the per-substep route before the trimmed route is tried again.
  int64_t trim_backoff_intervals_ = 0;
  torch::Tensor all_active_mask_;    // [B] all true
  // Lanes quarantined after subdivision is exhausted: kept finite and frozen so
  // they cannot contaminate healthy lanes, NaN-filled only in outputs().
  torch::Tensor failed_case_mask_;   // [B]
  bool coupled_speculative_fast_path_available_ = false;
};

}  // namespace cuechem::cuda
