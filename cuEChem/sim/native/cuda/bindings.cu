// Python binding of the CUDA extension; argument order must match
// cuEChem.sim.driver.NativeInputs and SparseCvInputs field for field.
#include <torch/extension.h>

#include <vector>

#include "simulation.cuh"
#include "sparse_cv_inputs.h"

namespace {

std::vector<torch::Tensor> simulate_sparse_cv_cuda(
    torch::Tensor state0,
    torch::Tensor voltages,
    torch::Tensor dt,
    torch::Tensor rest_time_s,
    torch::Tensor rest_dt_s,
    torch::Tensor diffusion,
    torch::Tensor bulk,
    torch::Tensor lower_coeff,
    torch::Tensor diag_coeff,
    torch::Tensor upper_coeff,
    torch::Tensor boundary_a0,
    torch::Tensor boundary_a1,
    torch::Tensor boundary_a2,
    torch::Tensor event_case,
    torch::Tensor event_param_row,
    torch::Tensor event_reactant,
    torch::Tensor event_product,
    torch::Tensor edge_event,
    torch::Tensor edge_state,
    torch::Tensor edge_role,
    torch::Tensor edge_stoich,
    torch::Tensor edge_order,
    torch::Tensor active_interface_events,
    torch::Tensor bv_interface_events,
    torch::Tensor bv_params,
    torch::Tensor mass_action_params,
    torch::Tensor all_ma_events,
    torch::Tensor all_ma_edges,
    torch::Tensor all_reactant_edges,
    torch::Tensor all_product_edges,
    torch::Tensor all_jac_source_edges,
    torch::Tensor all_jac_deriv_edges,
    torch::Tensor fused_reactant_edge_start,
    torch::Tensor fused_reactant_edges,
    torch::Tensor fused_product_edge_start,
    torch::Tensor fused_product_edges,
    torch::Tensor temperature,
    int64_t time_substeps,
    int64_t reactant_role,
    int64_t product_role,
    double concentration_floor,
    double faraday_constant,
    double gas_constant,
    int64_t coupled_newton_max_iters,
    int64_t coupled_newton_min_iters,
    double coupled_newton_rtol,
    double coupled_newton_atol,
    int64_t startup_ramps,
    int64_t startup_grading_depth,
    int64_t cn_retry_depth) {
  const cuechem::SparseCvInputs inputs{
      state0, voltages, dt, rest_time_s, rest_dt_s,
      diffusion, bulk,
      lower_coeff, diag_coeff, upper_coeff,
      boundary_a0, boundary_a1, boundary_a2,
      event_case, event_param_row, event_reactant, event_product,
      edge_event, edge_state, edge_role, edge_stoich, edge_order,
      active_interface_events, bv_interface_events, bv_params, mass_action_params,
      all_ma_events, all_ma_edges, all_reactant_edges, all_product_edges,
      all_jac_source_edges, all_jac_deriv_edges,
      fused_reactant_edge_start, fused_reactant_edges,
      fused_product_edge_start, fused_product_edges,
      temperature,
      time_substeps,
      reactant_role, product_role,
      concentration_floor, faraday_constant, gas_constant,
      coupled_newton_max_iters, coupled_newton_min_iters,
      coupled_newton_rtol, coupled_newton_atol,
      startup_ramps, startup_grading_depth,
      cn_retry_depth,
  };
  return cuechem::cuda::CudaSparseCvSimulation(inputs).run();
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  // No Python objects are touched after argument conversion, so the GIL is released:
  // Python threads can drive independent batches on separate CUDA streams.
  m.def(
      "simulate_sparse_cv_cuda",
      &simulate_sparse_cv_cuda,
      py::call_guard<py::gil_scoped_release>(),
      "Sparse CV full-loop driver (CUDA)");
}
