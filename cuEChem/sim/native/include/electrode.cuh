#pragma once
// Electrode boundary and diffusion operator of the CUDA CV loop (electrode.cu).
#include "common.cuh"
#include "sparse_cv_inputs.h"

namespace cuechem::cuda {

// Crank-Nicolson diffusion operator: [B, N, S, S] diagonal, [B, N-1, S, S] off-diagonal
// blocks, far-node bulk source, and the unpatched electrode-row blocks.
struct DiffusionScaffoldCuda {
  torch::Tensor lower_boundary;
  torch::Tensor diag_boundary;
  torch::Tensor upper_boundary;
  torch::Tensor diag_blocks;
  torch::Tensor lower_blocks;
  torch::Tensor upper_blocks;
  torch::Tensor source_blocks;
};

// Static plan of the electrode-row assembly, built once per simulation.
struct ElectrodeBoundaryPlanCuda {
  int64_t batch = 0;
  int64_t species = 0;
  torch::Tensor diag_a0;         // [B, S, S] diag_embed(diffusion * a0)
  torch::Tensor rhs_maps;       // [B, S, 2S] concatenated first/second-node RHS
  // One CSR segment per destination cell, entries ordered by (index_put_ call, event position).
  torch::Tensor dest_slot;       // [B*S*S] int32 segment index or -1
  torch::Tensor segment_start;   // [U+1] int32
  torch::Tensor entry_kind;      // [4A] int32: 0=-kf 1=+kb 2=+kf 3=-kb
  torch::Tensor entry_event;     // [4A] int64 global event index
  // First failing linalg info vector and whether one has been recorded.
  torch::Tensor solve_info;             // [B] int32
  torch::Tensor solve_failure_recorded;  // [1] int32
};

DiffusionScaffoldCuda build_diffusion_scaffold_cuda(const SparseCvInputs& in);

// Writes the electrode row of the scaffold from the surface maps.
void patch_diffusion_boundary_cuda(
    DiffusionScaffoldCuda& scaffold,
    const torch::Tensor& surface_map_1,
    const torch::Tensor& surface_map_2);

// Surface maps {M1, M2} [B, S, S] at `voltage` [B]: c_surface = M1 c_1 + M2 c_2.
// Solve errors are recorded on the device and raised by check_electrode_boundary_solve_errors_cuda.
ElectrodeBoundaryPlanCuda build_electrode_boundary_plan_cuda(const SparseCvInputs& in);
std::vector<torch::Tensor> electrode_boundary_cuda(
    const torch::Tensor& voltage,
    ElectrodeBoundaryPlanCuda& plan,
    const SparseCvInputs& in,
    StatsCounters& stats);
void check_electrode_boundary_solve_errors_cuda(const ElectrodeBoundaryPlanCuda& plan);

// Surface concentrations [B, S] of `state` [B, N, S].
torch::Tensor surface_concentration_cuda(
    torch::Tensor surface_map_1,
    torch::Tensor surface_map_2,
    torch::Tensor state);

// Faradaic current [B] at `voltage` for the surface concentrations.
torch::Tensor current_at_cuda(
    const torch::Tensor& voltage,
    const torch::Tensor& surface,
    const SparseCvInputs& in);

}  // namespace cuechem::cuda
