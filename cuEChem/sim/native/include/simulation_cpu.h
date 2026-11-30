#pragma once
// Native CPU sparse CV loop: rest at the start potential, then the fixed-step voltage scan.
#include <torch/extension.h>

#include <cstdint>
#include <vector>

#include "diffusion_operator_cpu.h"
#include "sparse_cv_inputs.h"
#include "stats.h"

namespace cuechem::cpu {

class CpuSparseCvSimulation {
 public:
  // Validates the inputs and plans the rest phase. `inputs` must outlive run().
  explicit CpuSparseCvSimulation(const SparseCvInputs& inputs, bool record_surface = false);

  // Returns {currents [B, T], final_state [B, N, S], stats int64[kStatsCount]}.
  // With recording enabled, append the electrode-boundary concentrations [B, T, S].
  std::vector<torch::Tensor> run();

 private:
  void validate_arguments() const;
  void plan_rest_phase();
  void rest_phase();
  void scan_loop();
  void record_current(int64_t column);
  std::vector<torch::Tensor> outputs();

  DiffusionBlocks blocks_at(const torch::Tensor& voltage);
  torch::Tensor all_cases_mask() const;
  void advance_fixed_interval(
      const torch::Tensor& voltage_start,
      const torch::Tensor& voltage_end,
      const torch::Tensor& interval_dt,
      bool fixed_voltage,
      const DiffusionBlocks* fixed_blocks = nullptr,
      bool graded_start = false);
  void advance_electrode_only(const torch::Tensor& sub_dt, const DiffusionBlocks& blocks);
  torch::Tensor advance_coupled_cases(
      const torch::Tensor& state_at_interval_start,
      const torch::Tensor& child_voltage_start,
      const torch::Tensor& child_voltage_end,
      const torch::Tensor& dt_step,
      const torch::Tensor& active_case_mask,
      const DiffusionBlocks* fixed_blocks,
      int64_t depth,
      bool backward_euler);

  const SparseCvInputs& in_;
  int64_t batch_ = 0;
  int64_t nodes_ = 0;
  int64_t n_steps_ = 0;
  int64_t rest_steps_ = 0;
  torch::Tensor rest_dt_;            // [B] rest substep interval
  torch::Tensor state_;              // [B, N, S]
  torch::Tensor surface_history_;    // [B, T, S] when requested
  torch::Tensor currents_;           // [B, T]
  torch::Tensor failed_case_mask_;   // [B] lanes quarantined after max depth
  StatsCounters stats_;
  // The fixed interval being advanced: its voltage kind and substep blocks.
  bool fixed_voltage_ = false;
  bool backward_euler_ = false;       // method of the scheduled startup microstep
  const DiffusionBlocks* substep_blocks_ = nullptr;
};

}  // namespace cuechem::cpu
