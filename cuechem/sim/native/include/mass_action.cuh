#pragma once
// Mass-action source vector [B, N, S] and Jacobian [B, N, S, S] over the per-event
// CSR edge ranges of the sparse reaction tables, evaluated on the GPU (mass_action.cu).
#include "common.cuh"

namespace cuechem::cuda {

// Unchecked launch; accumulates (atomicAdd) into caller-owned, already zeroed `source`/`jac`.
// An undefined `jac` accumulates the source only.
void mass_action_source_jacobian_ranges_launch_cuda(
    const torch::Tensor& conc,
    const torch::Tensor& event_case,
    const torch::Tensor& event_param_row,
    const torch::Tensor& edge_state,
    const torch::Tensor& edge_stoich,
    const torch::Tensor& edge_order,
    const torch::Tensor& mass_action_params,
    const torch::Tensor& ma_events,
    const torch::Tensor& reactant_start,
    const torch::Tensor& reactant_edges,
    const torch::Tensor& product_start,
    const torch::Tensor& product_edges,
    double concentration_floor,
    torch::Tensor& source,
    torch::Tensor& jac);

// Checked; returns {source, jac} (`jac` undefined without `with_jacobian`).
std::vector<torch::Tensor> mass_action_source_jacobian_ranges_cuda(
    torch::Tensor conc,
    torch::Tensor event_case,
    torch::Tensor event_param_row,
    torch::Tensor edge_state,
    torch::Tensor edge_stoich,
    torch::Tensor edge_order,
    torch::Tensor mass_action_params,
    torch::Tensor ma_events,
    torch::Tensor reactant_start,
    torch::Tensor reactant_edges,
    torch::Tensor product_start,
    torch::Tensor product_edges,
    double concentration_floor,
    bool with_jacobian = true);

}  // namespace cuechem::cuda
