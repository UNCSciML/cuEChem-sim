#pragma once
// Batched block-tridiagonal solve (CPU): block Thomas with partially pivoted S x S blocks.
#include <torch/extension.h>

#include "stats.h"

namespace cuechem::cpu {

// Solves diag [B, N, S, S], lower/upper [B, N-1, S, S] against rhs [B, N, S]
// (float64). Counts one block solve and its dense systems in `stats`.
torch::Tensor block_tridiagonal_solve(
    const torch::Tensor& diag,
    const torch::Tensor& lower,
    const torch::Tensor& upper,
    const torch::Tensor& rhs,
    StatsCounters& stats);

}  // namespace cuechem::cpu
