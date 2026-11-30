// Lane-cooperative block Thomas sweeps: 2 (S = 2), 4 (S = 3, 4) or 8 (S = 5..8) lanes
// share each system's dense solves in shared memory, in the serial sweep's per-row order.
#include "block_tridiagonal.cuh"
#include "dense_solve.cuh"

namespace cuechem::cuda {
namespace {

// One lane's view of its group's system: operand/scratch slices and shared workspace.
template <typename scalar_t>
struct CooperativeLane {
  const scalar_t* diag_case;
  const scalar_t* rhs_case;
  const scalar_t* lower_case;
  const scalar_t* upper_case;
  scalar_t* out_case;
  scalar_t* rhs_tilde_case;
  scalar_t* upper_factor_case;
  scalar_t* dense_a;
  scalar_t* dense_x;
  int64_t nodes;
  int lane;
  unsigned int group_mask;
  // False for padding lanes (lane >= kSpecies).
  bool active;
};

template <typename scalar_t, int kSpecies, int kLanesPerSystem>
__device__ __forceinline__ void cooperative_single_node(
    const CooperativeLane<scalar_t>& t) {
  const int lane = t.lane;
  if (t.active) {
    for (int col = 0; col < kSpecies; ++col) {
      t.dense_a[lane * kSpecies + col] =
          t.diag_case[lane * kSpecies + col];
    }
    t.dense_x[lane] = t.rhs_case[lane];
  }
  __syncwarp(t.group_mask);
  cooperative_dense_solve<scalar_t, kSpecies, kLanesPerSystem>(
      t.dense_a, t.dense_x, 1, lane, t.group_mask);
  if (t.active) {
    t.out_case[lane] = t.dense_x[lane];
  }
}

// State vector and upper block are packed rhs of one factorization, as in the sweep;
// node 0's packed solution [rhs_tilde | upper_factor] stays in dense_x.
template <typename scalar_t, int kSpecies, int kLanesPerSystem>
__device__ __forceinline__ void cooperative_first_node(
    const CooperativeLane<scalar_t>& t) {
  constexpr int kPackedRhs = kSpecies + 1;
  const int lane = t.lane;
  if (t.active) {
    for (int col = 0; col < kSpecies; ++col) {
      t.dense_a[lane * kSpecies + col] =
          t.diag_case[lane * kSpecies + col];
      t.dense_x[lane * kPackedRhs + 1 + col] =
          t.upper_case[lane * kSpecies + col];
    }
    t.dense_x[lane * kPackedRhs] = t.rhs_case[lane];
  }
  __syncwarp(t.group_mask);
  cooperative_dense_solve<scalar_t, kSpecies, kLanesPerSystem>(
      t.dense_a, t.dense_x, kPackedRhs, lane, t.group_mask);
  if (t.active) {
    t.rhs_tilde_case[lane] = t.dense_x[lane * kPackedRhs];
    for (int col = 0; col < kSpecies; ++col) {
      t.upper_factor_case[lane * kSpecies + col] =
          t.dense_x[lane * kPackedRhs + 1 + col];
    }
  }
}

// Expects the node's system already staged in dense_a / dense_x.
template <typename scalar_t, int kSpecies, int kLanesPerSystem>
__device__ __forceinline__ void cooperative_solve_node(
    const CooperativeLane<scalar_t>& t,
    int64_t node,
    bool has_upper,
    int nrhs) {
  constexpr int kBlockSize = kSpecies * kSpecies;
  const int lane = t.lane;
  __syncwarp(t.group_mask);
  cooperative_dense_solve<scalar_t, kSpecies, kLanesPerSystem>(
      t.dense_a, t.dense_x, nrhs, lane, t.group_mask);
  if (t.active) {
    t.rhs_tilde_case[node * kSpecies + lane] = t.dense_x[lane * nrhs];
    if (has_upper) {
      for (int col = 0; col < kSpecies; ++col) {
        t.upper_factor_case[node * kBlockSize + lane * kSpecies + col] =
            t.dense_x[lane * nrhs + 1 + col];
      }
    }
  }
}

// Forward elimination carrying the previous node's [rhs_tilde | upper_factor] in dense_x.
// Rows are built in registers first: other lanes read dense_x until the barrier.
template <typename scalar_t, int kSpecies, int kLanesPerSystem>
__device__ __forceinline__ void cooperative_forward_sweep(
    const CooperativeLane<scalar_t>& t) {
  constexpr int kBlockSize = kSpecies * kSpecies;
  constexpr int kPackedRhs = kSpecies + 1;
  const int lane = t.lane;
  cooperative_first_node<scalar_t, kSpecies, kLanesPerSystem>(t);

  for (int64_t node = 1; node < t.nodes; ++node) {
    const scalar_t* lower_block =
        t.lower_case + (node - 1) * kBlockSize;
    const scalar_t* diag_block = t.diag_case + node * kBlockSize;
    const bool has_upper = node < t.nodes - 1;
    const int nrhs = has_upper ? kPackedRhs : 1;
    scalar_t a_row[kSpecies];
    scalar_t x_row = scalar_t(0);
    if (t.active) {
      for (int col = 0; col < kSpecies; ++col) {
        scalar_t product = scalar_t(0);
        for (int k = 0; k < kSpecies; ++k) {
          product += lower_block[lane * kSpecies + k] *
              t.dense_x[k * kPackedRhs + 1 + col];
        }
        a_row[col] = diag_block[lane * kSpecies + col] - product;
      }

      scalar_t product = scalar_t(0);
      for (int k = 0; k < kSpecies; ++k) {
        product += lower_block[lane * kSpecies + k] * t.dense_x[k * kPackedRhs];
      }
      x_row = t.rhs_case[node * kSpecies + lane] - product;
    }
    __syncwarp(t.group_mask);
    if (t.active) {
      for (int col = 0; col < kSpecies; ++col) {
        t.dense_a[lane * kSpecies + col] = a_row[col];
      }
      t.dense_x[lane * nrhs] = x_row;
      if (has_upper) {
        const scalar_t* upper_block = t.upper_case + node * kBlockSize;
        for (int col = 0; col < kSpecies; ++col) {
          t.dense_x[lane * nrhs + 1 + col] =
              upper_block[lane * kSpecies + col];
        }
      }
    }
    cooperative_solve_node<scalar_t, kSpecies, kLanesPerSystem>(
        t, node, has_upper, nrhs);
  }
}

// Follows the forward sweep: dense_x[0..kSpecies) holds the last node's
// rhs_tilde (its solution, nrhs = 1), then carries the running solution.
template <typename scalar_t, int kSpecies>
__device__ __forceinline__ void cooperative_back_substitution(
    const CooperativeLane<scalar_t>& t) {
  constexpr int kBlockSize = kSpecies * kSpecies;
  const int lane = t.lane;
  if (t.active) {
    t.out_case[(t.nodes - 1) * kSpecies + lane] = t.dense_x[lane];
  }
  for (int64_t node = t.nodes - 2; node >= 0; --node) {
    scalar_t value = scalar_t(0);
    if (t.active) {
      const scalar_t* upper_block =
          t.upper_factor_case + node * kBlockSize;
      scalar_t product = scalar_t(0);
      for (int k = 0; k < kSpecies; ++k) {
        product += upper_block[lane * kSpecies + k] * t.dense_x[k];
      }
      value = t.rhs_tilde_case[node * kSpecies + lane] - product;
    }
    __syncwarp(t.group_mask);
    if (t.active) {
      t.dense_x[lane] = value;
      t.out_case[node * kSpecies + lane] = value;
    }
    __syncwarp(t.group_mask);
  }
}

// One system per kLanesPerSystem contiguous lanes; workspace in dynamic shared memory.
template <
    typename scalar_t,
    int kSpecies,
    int kLanesPerSystem,
    int kWorkspaceScalars>
__device__ __forceinline__ void cooperative_block_tridiagonal_solve(
    const scalar_t* __restrict__ diag,
    const scalar_t* __restrict__ lower,
    const scalar_t* __restrict__ upper,
    const scalar_t* __restrict__ rhs,
    scalar_t* __restrict__ result,
    scalar_t* __restrict__ rhs_tilde,
    scalar_t* __restrict__ upper_factor,
    int64_t batch,
    int64_t nodes) {
  constexpr int kBlockSize = kSpecies * kSpecies;
  const int lane = threadIdx.x % kLanesPerSystem;
  const int system_in_block = threadIdx.x / kLanesPerSystem;
  const int warp_lane = threadIdx.x % warpSize;
  const unsigned int group_mask = ((1u << kLanesPerSystem) - 1u)
      << ((warp_lane / kLanesPerSystem) * kLanesPerSystem);
  const bool active = lane < kSpecies;
  const int64_t b =
      static_cast<int64_t>(blockIdx.x) * (blockDim.x / kLanesPerSystem) +
      system_in_block;
  if (b >= batch) {
    return;
  }

  extern __shared__ __align__(16) unsigned char shared_raw[];
  scalar_t* shared_workspace =
      reinterpret_cast<scalar_t*>(shared_raw);
  scalar_t* dense_a =
      shared_workspace + system_in_block * kWorkspaceScalars;
  scalar_t* dense_x = dense_a + kBlockSize;

  const scalar_t* diag_case = diag + b * nodes * kBlockSize;
  const scalar_t* rhs_case = rhs + b * nodes * kSpecies;
  const scalar_t* lower_case =
      nodes > 1 ? lower + b * (nodes - 1) * kBlockSize : nullptr;
  const scalar_t* upper_case =
      nodes > 1 ? upper + b * (nodes - 1) * kBlockSize : nullptr;
  scalar_t* out_case = result + b * nodes * kSpecies;
  scalar_t* rhs_tilde_case = rhs_tilde + b * nodes * kSpecies;
  scalar_t* upper_factor_case =
      nodes > 1 ? upper_factor + b * (nodes - 1) * kBlockSize : nullptr;
  const CooperativeLane<scalar_t> t{
      diag_case, rhs_case, lower_case, upper_case, out_case, rhs_tilde_case,
      upper_factor_case, dense_a, dense_x, nodes, lane, group_mask, active,
  };
  if (nodes == 1) {
    cooperative_single_node<scalar_t, kSpecies, kLanesPerSystem>(t);
    return;
  }
  cooperative_forward_sweep<scalar_t, kSpecies, kLanesPerSystem>(t);
  cooperative_back_substitution<scalar_t, kSpecies>(t);
}

// S = 2..8: 2, 4 or 8 lanes per system, lanes >= kSpecies are padding.
template <typename scalar_t, int kSpecies, int kLanesPerSystem>
__global__ void block_tridiagonal_solve_cooperative_kernel(
    const scalar_t* __restrict__ diag,
    const scalar_t* __restrict__ lower,
    const scalar_t* __restrict__ upper,
    const scalar_t* __restrict__ rhs,
    scalar_t* __restrict__ result,
    scalar_t* __restrict__ rhs_tilde,
    scalar_t* __restrict__ upper_factor,
    int64_t batch,
    int64_t nodes) {
  static_assert(
      kSpecies <= kLanesPerSystem &&
          32 % kLanesPerSystem == 0,
      "cooperative sweep needs one lane per matrix row inside a warp");
  cooperative_block_tridiagonal_solve<
      scalar_t, kSpecies, kLanesPerSystem,
      cooperative_workspace_scalars<kSpecies>()>(
      diag, lower, upper, rhs, result, rhs_tilde, upper_factor, batch, nodes);
}

// 32-thread blocks spread narrow batches over more SMs.
constexpr int kCooperativeThreads = 32;

template <
    typename scalar_t,
    int kSpecies,
    int kLanesPerSystem = kCooperativeS8LanesPerSystem>
void launch_block_tridiagonal_solve_cooperative_kernel(
    const scalar_t* diag,
    const scalar_t* lower,
    const scalar_t* upper,
    const scalar_t* rhs,
    scalar_t* result,
    scalar_t* rhs_tilde,
    scalar_t* upper_factor,
    int64_t batch,
    int64_t nodes) {
  constexpr int kThreads = kCooperativeThreads;
  constexpr int kWorkspaceScalars =
      cooperative_workspace_scalars<kSpecies>();
  constexpr int kSystemsPerBlock = kThreads / kLanesPerSystem;
  const int blocks =
      static_cast<int>((batch + kSystemsPerBlock - 1) / kSystemsPerBlock);
  const size_t shared_bytes =
      kSystemsPerBlock * kWorkspaceScalars * sizeof(scalar_t);
  block_tridiagonal_solve_cooperative_kernel<
      scalar_t, kSpecies, kLanesPerSystem><<<
      blocks,
      kThreads,
      shared_bytes,
      at::cuda::getCurrentCUDAStream()>>>(
      diag,
      lower,
      upper,
      rhs,
      result,
      rhs_tilde,
      upper_factor,
      batch,
      nodes);
}

}  // namespace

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
    int64_t species) {
  switch (species) {
    case 2:
      launch_block_tridiagonal_solve_cooperative_kernel<scalar_t, 2, 2>(
          diag, lower, upper, rhs, result, rhs_tilde, upper_factor,
          batch, nodes);
      return;
    case 3:
      // One padding lane: a power-of-two group stays inside one warp.
      launch_block_tridiagonal_solve_cooperative_kernel<scalar_t, 3, 4>(
          diag, lower, upper, rhs, result, rhs_tilde, upper_factor,
          batch, nodes);
      return;
    case 4:
      launch_block_tridiagonal_solve_cooperative_kernel<scalar_t, 4, 4>(
          diag, lower, upper, rhs, result, rhs_tilde, upper_factor,
          batch, nodes);
      return;
    case 5:
      launch_block_tridiagonal_solve_cooperative_kernel<scalar_t, 5>(
          diag, lower, upper, rhs, result, rhs_tilde, upper_factor,
          batch, nodes);
      return;
    case 6:
      launch_block_tridiagonal_solve_cooperative_kernel<scalar_t, 6>(
          diag, lower, upper, rhs, result, rhs_tilde, upper_factor,
          batch, nodes);
      return;
    case 7:
      launch_block_tridiagonal_solve_cooperative_kernel<scalar_t, 7>(
          diag, lower, upper, rhs, result, rhs_tilde, upper_factor,
          batch, nodes);
      return;
    case 8:
      launch_block_tridiagonal_solve_cooperative_kernel<scalar_t, 8>(
          diag, lower, upper, rhs, result, rhs_tilde, upper_factor,
          batch, nodes);
      return;
    default:
      TORCH_CHECK(
          false,
          "cooperative block solver requires 2 <= species <= 8, got ",
          species);
  }
}

// The FP64 instantiations block_tridiagonal_solve_dispatch_cuda launches.
template void launch_block_tridiagonal_solve_cooperative_species_kernel<double>(
    const double*, const double*, const double*, const double*, double*,
    double*, double*, int64_t, int64_t, int64_t);

}  // namespace cuechem::cuda
