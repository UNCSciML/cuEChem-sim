#pragma once
// Inputs of one sparse CV simulation (CPU and CUDA); field order must match
// cuEChem.sim.driver.NativeInputs and the pybind signature.
#include <torch/extension.h>

namespace cuechem {

struct SparseCvInputs {
  // Initial state [B, N, S], waveform [B, T], per-case time step and rest.
  torch::Tensor state0, voltages, dt, rest_time_s, rest_dt_s;
  // Per-case species data [B, S] and the geometric-mesh operator.
  torch::Tensor diffusion, bulk;
  torch::Tensor lower_coeff, diag_coeff, upper_coeff;
  torch::Tensor boundary_a0, boundary_a1, boundary_a2;
  // Sparse reaction tables: events, participant edges, kinetic parameters.
  torch::Tensor event_case, event_param_row, event_reactant, event_product;
  torch::Tensor edge_event, edge_state, edge_role, edge_stoich, edge_order;
  torch::Tensor active_interface_events, bv_interface_events, bv_params, mass_action_params;
  torch::Tensor all_ma_events, all_ma_edges, all_reactant_edges, all_product_edges;
  torch::Tensor all_jac_source_edges, all_jac_deriv_edges;
  // CSR ranges of reactant/product edges per mass-action event (fused kernels).
  torch::Tensor fused_reactant_edge_start, fused_reactant_edges;
  torch::Tensor fused_product_edge_start, fused_product_edges;
  torch::Tensor temperature;
  // Scalars.
  int64_t time_substeps;
  int64_t reactant_role, product_role;
  double concentration_floor, faraday_constant, gas_constant;
  int64_t coupled_newton_max_iters, coupled_newton_min_iters;
  double coupled_newton_rtol, coupled_newton_atol;
  int64_t startup_ramps, startup_grading_depth;
  int64_t cn_retry_depth;
};

}  // namespace cuechem
