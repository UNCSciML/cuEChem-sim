#pragma once
// Electrode boundary (CPU): Butler-Volmer rates, surface concentration maps and current.
#include <torch/extension.h>

#include "sparse_cv_inputs.h"
#include "stats.h"

namespace cuechem::cpu {

// Surface concentration = first @ c(node 0) + second @ c(node 1), per case.
struct SurfaceMaps {
  torch::Tensor first;   // [B, S, S]
  torch::Tensor second;  // [B, S, S]
};

// Surface maps at electrode potential `voltage` [B]; counts its dense solves in `stats`.
SurfaceMaps electrode_boundary(
    const torch::Tensor& voltage,
    const SparseCvInputs& in,
    StatsCounters& stats);

// Surface concentrations [B, S] of `state` [B, N, S].
torch::Tensor surface_concentration(
    const SurfaceMaps& maps,
    const torch::Tensor& state);

// Faradaic current density [B] at `voltage` [B] for surface concentrations.
torch::Tensor current_at(
    const torch::Tensor& voltage,
    const torch::Tensor& surface,
    const SparseCvInputs& in);

}  // namespace cuechem::cpu
