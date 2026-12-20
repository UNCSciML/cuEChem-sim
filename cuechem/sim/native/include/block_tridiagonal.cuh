#pragma once
// Batched block-tridiagonal solves (diag [B, N, S, S], lower/upper [B, N-1, S, S],
// rhs [B, N, S]): the dispatch and one launcher per kernel family (FP64 only).
#include "common.cuh"

namespace cuechem::cuda {

// The partitioned (SPIKE) route: latency-bound narrow batches of long S = 4..8 chains.
inline bool block_tridiagonal_partitioned_route(int64_t species, int64_t batch, int64_t nodes) {
  return species >= 4 && species <= 8 && batch <= 512 && nodes >= 32;
}

// Solve into caller-owned buffers; `spike_w` is used only on the partitioned route.
void block_tridiagonal_solve_dispatch_cuda(
    const torch::Tensor& diag,
    const torch::Tensor& lower,
    const torch::Tensor& upper,
    const torch::Tensor& rhs,
    torch::Tensor& result,
    torch::Tensor& rhs_tilde,
    torch::Tensor& upper_factor,
    torch::Tensor& spike_w,
    bool partitioned_route);

// Checked, allocating solve: picks the route and returns the solution.
torch::Tensor block_tridiagonal_solve_cuda(
    torch::Tensor diag,
    torch::Tensor lower,
    torch::Tensor upper,
    torch::Tensor rhs);

// Number of dense SxS systems one solve factors (counted as kLinearSystems).
int64_t block_tridiagonal_dense_system_count(torch::Tensor diag);

// block_tridiagonal_solve_cuda on contiguous operands, counted in `stats`.
torch::Tensor block_tridiagonal_solve_counted_cuda(
    torch::Tensor diag,
    torch::Tensor lower,
    torch::Tensor upper,
    torch::Tensor rhs,
    StatsCounters& stats);

// Serial sweep, one thread per system; kSpecies = kWorkspaceSpecies fixes S at compile
// time (S = 1, narrow S = 2), kSpecies = 0 reads `species` (kWorkspaceSpecies 16).
template <typename scalar_t, int kWorkspaceSpecies, int kSpecies = 0>
void launch_block_tridiagonal_solve_kernel(
    const scalar_t* diag,
    const scalar_t* lower,
    const scalar_t* upper,
    const scalar_t* rhs,
    scalar_t* result,
    scalar_t* rhs_tilde,
    scalar_t* upper_factor,
    int64_t batch,
    int64_t nodes,
    int64_t species,
    int threads);

// Lane-cooperative sweep, S = 2..8: two lanes per system for S = 2, four for S = 3..4,
// eight for S = 5..8.
template <typename scalar_t>
void launch_block_tridiagonal_solve_cooperative_species_kernel(
    const scalar_t* diag,
    const scalar_t* lower,
    const scalar_t* upper,
    const scalar_t* rhs,
    scalar_t* result,
    scalar_t* rhs_tilde,
    scalar_t* upper_factor,
    int64_t batch,
    int64_t nodes,
    int64_t species);

// Node-parallel partitioned (SPIKE) solve, S = 4..8.
template <typename scalar_t>
void launch_block_tridiagonal_solve_partitioned_species_kernel(
    const scalar_t* diag,
    const scalar_t* lower,
    const scalar_t* upper,
    const scalar_t* rhs,
    scalar_t* result,
    scalar_t* spike_w,
    scalar_t* factor,
    int64_t batch,
    int64_t nodes,
    int64_t species);

}  // namespace cuechem::cuda
