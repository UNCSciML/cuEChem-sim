#pragma once
// Device-side dense SxS solves shared by the block-tridiagonal kernels.
#include "common.cuh"

namespace cuechem::cuda {

// S = 5..8: eight lanes per system (four systems per warp); the workspace is the
// dense matrix followed by the packed rhs (state vector, upper block). The S = 2
// and S = 3, 4 sweeps use two and four lanes per system.
constexpr int kCooperativeS8LanesPerSystem = 8;

// S = 4 adds one pad scalar that rotates adjacent systems across shared-memory banks.
template <int kSpecies>
constexpr int cooperative_workspace_scalars() {
  return kSpecies * kSpecies + kSpecies * (kSpecies + 1) + (kSpecies == 4 ? 1 : 0);
}

template <typename scalar_t>
__device__ scalar_t pivot_tiny();

template <>
__device__ __forceinline__ double pivot_tiny<double>() {
  return 1.0e-12;
}

template <typename scalar_t, int kSpecies, int kLanesPerSystem>
__device__ __forceinline__ void cooperative_dense_solve(
    scalar_t* a,
    scalar_t* x,
    int nrhs,
    int lane,
    unsigned int group_mask) {
  static_assert(
      kSpecies >= 1 && kSpecies <= kLanesPerSystem,
      "cooperative dense solve needs one lane per matrix row");
  // Padding lanes (lane >= kSpecies) never touch memory but must join every
  // shuffle and barrier.
  const bool active = lane < kSpecies;

  // Lane 0 runs the serial pivot search; other lanes split rows / rhs columns only,
  // and every update keeps solve_dense_system's operation order (do not reorder).
  const scalar_t tiny = pivot_tiny<scalar_t>();
  for (int k = 0; k < kSpecies; ++k) {
    int pivot = k;
    int near_singular = 0;
    if (lane == 0) {
      scalar_t pivot_abs = device_abs(a[k * kSpecies + k]);
      for (int row = k + 1; row < kSpecies; ++row) {
        const scalar_t value_abs = device_abs(a[row * kSpecies + k]);
        if (value_abs > pivot_abs) {
          pivot_abs = value_abs;
          pivot = row;
        }
      }
      near_singular = !(pivot_abs > tiny);
    }
    pivot = __shfl_sync(group_mask, pivot, 0, kLanesPerSystem);
    near_singular =
        __shfl_sync(group_mask, near_singular, 0, kLanesPerSystem);

    if (pivot != k && active) {
      const scalar_t a_temp = a[k * kSpecies + lane];
      a[k * kSpecies + lane] = a[pivot * kSpecies + lane];
      a[pivot * kSpecies + lane] = a_temp;
      for (int col = lane; col < nrhs; col += kSpecies) {
        const scalar_t x_temp = x[k * nrhs + col];
        x[k * nrhs + col] = x[pivot * nrhs + col];
        x[pivot * nrhs + col] = x_temp;
      }
    }
    __syncwarp(group_mask);

    if (near_singular && lane == 0) {
      a[k * kSpecies + k] =
          a[k * kSpecies + k] < scalar_t(0) ? -tiny : tiny;
    }
    __syncwarp(group_mask);

    const scalar_t pivot_diag = a[k * kSpecies + k];
    if (lane > k && active) {
      const scalar_t factor = a[lane * kSpecies + k] / pivot_diag;
      a[lane * kSpecies + k] = scalar_t(0);
      for (int col = k + 1; col < kSpecies; ++col) {
        a[lane * kSpecies + col] -=
            factor * a[k * kSpecies + col];
      }
      for (int col = 0; col < nrhs; ++col) {
        x[lane * nrhs + col] -= factor * x[k * nrhs + col];
      }
    }
    __syncwarp(group_mask);
  }

  for (int row = kSpecies - 1; row >= 0; --row) {
    if (active) {
      for (int col = lane; col < nrhs; col += kSpecies) {
        scalar_t value = x[row * nrhs + col];
        for (int next = row + 1; next < kSpecies; ++next) {
          value -=
              a[row * kSpecies + next] * x[next * nrhs + col];
        }
        x[row * nrhs + col] = value / a[row * kSpecies + row];
      }
    }
    __syncwarp(group_mask);
  }
}

}  // namespace cuechem::cuda
