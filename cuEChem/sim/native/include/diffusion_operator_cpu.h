#pragma once
// Block-tridiagonal diffusion operator (CPU): mesh Laplacian closed by the electrode maps.
#include <torch/extension.h>

#include "electrode_cpu.h"
#include "sparse_cv_inputs.h"

namespace cuechem::cpu {

struct DiffusionBlocks {
  torch::Tensor diag;    // [B, N, S, S]
  torch::Tensor lower;   // [B, N-1, S, S]
  torch::Tensor upper;   // [B, N-1, S, S]
  torch::Tensor source;  // [B, N, S], the bulk inflow at the far node
};

DiffusionBlocks build_diffusion_blocks(
    const SparseCvInputs& in,
    const SurfaceMaps& maps,
    int64_t nodes);

// Applies the operator to `state` [B, N, S].
torch::Tensor apply_block_operator(
    const torch::Tensor& state,
    const DiffusionBlocks& blocks);

}  // namespace cuechem::cpu
