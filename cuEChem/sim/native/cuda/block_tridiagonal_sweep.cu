// Serial block Thomas sweep, one thread per system with a per-thread workspace;
// serves every S outside the cooperative routes (S = 1, narrow S = 2, S = 9..16).
#include "block_tridiagonal.cuh"
#include "dense_solve.cuh"

namespace cuechem::cuda {
namespace {

template <typename scalar_t>
__device__ __forceinline__ void solve_dense_system(
    const scalar_t* a_in,
    const scalar_t* b_in,
    scalar_t* x_out,
    int64_t n,
    int64_t nrhs,
    scalar_t* a,
    scalar_t* x) {
  for (int64_t idx = 0; idx < n * n; ++idx) {
    a[idx] = a_in[idx];
  }
  for (int64_t idx = 0; idx < n * nrhs; ++idx) {
    x[idx] = b_in[idx];
  }

  const scalar_t tiny = pivot_tiny<scalar_t>();
  for (int64_t k = 0; k < n; ++k) {
    int64_t pivot = k;
    scalar_t pivot_abs = device_abs(a[k * n + k]);
    for (int64_t row = k + 1; row < n; ++row) {
      const scalar_t value_abs = device_abs(a[row * n + k]);
      if (value_abs > pivot_abs) {
        pivot_abs = value_abs;
        pivot = row;
      }
    }
    const bool near_singular = !(pivot_abs > tiny);
    if (pivot != k) {
      for (int64_t col = 0; col < n; ++col) {
        const scalar_t temp = a[k * n + col];
        a[k * n + col] = a[pivot * n + col];
        a[pivot * n + col] = temp;
      }
      for (int64_t col = 0; col < nrhs; ++col) {
        const scalar_t temp = x[k * nrhs + col];
        x[k * nrhs + col] = x[pivot * nrhs + col];
        x[pivot * nrhs + col] = temp;
      }
    }
    if (near_singular) {
      a[k * n + k] = a[k * n + k] < scalar_t(0) ? -tiny : tiny;
    }

    const scalar_t diag = a[k * n + k];
    for (int64_t row = k + 1; row < n; ++row) {
      const scalar_t factor = a[row * n + k] / diag;
      a[row * n + k] = scalar_t(0);
      for (int64_t col = k + 1; col < n; ++col) {
        a[row * n + col] -= factor * a[k * n + col];
      }
      for (int64_t col = 0; col < nrhs; ++col) {
        x[row * nrhs + col] -= factor * x[k * nrhs + col];
      }
    }
  }

  for (int64_t row = n - 1; row >= 0; --row) {
    const scalar_t diag = a[row * n + row];
    for (int64_t col = 0; col < nrhs; ++col) {
      scalar_t value = x[row * nrhs + col];
      for (int64_t next = row + 1; next < n; ++next) {
        value -= a[row * n + next] * x[next * nrhs + col];
      }
      x[row * nrhs + col] = value / diag;
    }
  }

  for (int64_t idx = 0; idx < n * nrhs; ++idx) {
    x_out[idx] = x[idx];
  }
}

template <typename scalar_t>
__device__ __forceinline__ void matmul_square(
    const scalar_t* left,
    const scalar_t* right,
    scalar_t* out,
    int64_t n) {
  for (int64_t row = 0; row < n; ++row) {
    for (int64_t col = 0; col < n; ++col) {
      scalar_t value = scalar_t(0);
      for (int64_t k = 0; k < n; ++k) {
        value += left[row * n + k] * right[k * n + col];
      }
      out[row * n + col] = value;
    }
  }
}

template <typename scalar_t>
__device__ __forceinline__ void matvec_square(
    const scalar_t* left,
    const scalar_t* right,
    scalar_t* out,
    int64_t n) {
  for (int64_t row = 0; row < n; ++row) {
    scalar_t value = scalar_t(0);
    for (int64_t k = 0; k < n; ++k) {
      value += left[row * n + k] * right[k];
    }
    out[row] = value;
  }
}

// kSpecies > 0 fixes S at compile time (static loop bounds, same operation order);
// kSpecies == 0 reads it from `species_arg`.
template <typename scalar_t, int kWorkspaceSpecies, int kSpecies = 0>
__global__ void block_tridiagonal_solve_kernel(
    const scalar_t* __restrict__ diag,
    const scalar_t* __restrict__ lower,
    const scalar_t* __restrict__ upper,
    const scalar_t* __restrict__ rhs,
    scalar_t* __restrict__ result,
    scalar_t* __restrict__ rhs_tilde,
    scalar_t* __restrict__ upper_factor,
    int64_t batch,
    int64_t nodes,
    int64_t species_arg) {
  const int64_t species = kSpecies > 0 ? int64_t(kSpecies) : species_arg;
  const int64_t b = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (b >= batch) {
    return;
  }

  const int64_t block_size = species * species;
  const scalar_t* diag_case = diag + b * nodes * block_size;
  const scalar_t* rhs_case = rhs + b * nodes * species;
  const scalar_t* lower_case =
      nodes > 1 ? lower + b * (nodes - 1) * block_size : nullptr;
  const scalar_t* upper_case =
      nodes > 1 ? upper + b * (nodes - 1) * block_size : nullptr;
  scalar_t* out_case = result + b * nodes * species;
  scalar_t* rhs_tilde_case = rhs_tilde + b * nodes * species;
  scalar_t* upper_factor_case =
      nodes > 1 ? upper_factor + b * (nodes - 1) * block_size : nullptr;

  scalar_t diag_eff[kWorkspaceSpecies * kWorkspaceSpecies];
  scalar_t product_block[kWorkspaceSpecies * kWorkspaceSpecies];
  scalar_t product_vec[kWorkspaceSpecies];
  scalar_t dense_a[kWorkspaceSpecies * kWorkspaceSpecies];
  scalar_t packed_b[kWorkspaceSpecies * (kWorkspaceSpecies + 1)];
  scalar_t packed_x[kWorkspaceSpecies * (kWorkspaceSpecies + 1)];
  scalar_t packed_scratch[kWorkspaceSpecies * (kWorkspaceSpecies + 1)];

  if (nodes == 1) {
    solve_dense_system(
        diag_case,
        rhs_case,
        out_case,
        species,
        1,
        dense_a,
        packed_scratch);
    return;
  }

  // State vector and upper block are packed rhs of one factorization; pivoting
  // depends only on the matrix, so each column keeps a separate solve's arithmetic.
  const int64_t packed_rhs = species + 1;
  for (int64_t row = 0; row < species; ++row) {
    packed_b[row * packed_rhs] = rhs_case[row];
    for (int64_t col = 0; col < species; ++col) {
      packed_b[row * packed_rhs + 1 + col] = upper_case[row * species + col];
    }
  }
  solve_dense_system(
      diag_case,
      packed_b,
      packed_x,
      species,
      packed_rhs,
      dense_a,
      packed_scratch);
  for (int64_t row = 0; row < species; ++row) {
    rhs_tilde_case[row] = packed_x[row * packed_rhs];
    for (int64_t col = 0; col < species; ++col) {
      upper_factor_case[row * species + col] =
          packed_x[row * packed_rhs + 1 + col];
    }
  }

  for (int64_t node = 1; node < nodes; ++node) {
    const scalar_t* lower_block = lower_case + (node - 1) * block_size;
    const scalar_t* prev_upper = upper_factor_case + (node - 1) * block_size;
    matmul_square(lower_block, prev_upper, product_block, species);
    const scalar_t* diag_block = diag_case + node * block_size;
    for (int64_t idx = 0; idx < block_size; ++idx) {
      diag_eff[idx] = diag_block[idx] - product_block[idx];
    }

    const scalar_t* prev_rhs = rhs_tilde_case + (node - 1) * species;
    matvec_square(lower_block, prev_rhs, product_vec, species);
    const scalar_t* rhs_block = rhs_case + node * species;
    const bool has_upper = node < nodes - 1;
    const int64_t node_rhs = has_upper ? packed_rhs : 1;
    const scalar_t* upper_block =
        has_upper ? upper_case + node * block_size : nullptr;
    for (int64_t row = 0; row < species; ++row) {
      packed_b[row * node_rhs] = rhs_block[row] - product_vec[row];
      for (int64_t col = 0; col < node_rhs - 1; ++col) {
        packed_b[row * node_rhs + 1 + col] = upper_block[row * species + col];
      }
    }
    solve_dense_system(
        diag_eff,
        packed_b,
        packed_x,
        species,
        node_rhs,
        dense_a,
        packed_scratch);
    for (int64_t row = 0; row < species; ++row) {
      rhs_tilde_case[node * species + row] = packed_x[row * node_rhs];
      for (int64_t col = 0; col < node_rhs - 1; ++col) {
        upper_factor_case[node * block_size + row * species + col] =
            packed_x[row * node_rhs + 1 + col];
      }
    }
  }

  for (int64_t idx = 0; idx < species; ++idx) {
    out_case[(nodes - 1) * species + idx] =
        rhs_tilde_case[(nodes - 1) * species + idx];
  }
  for (int64_t node = nodes - 2; node >= 0; --node) {
    const scalar_t* upper_block = upper_factor_case + node * block_size;
    const scalar_t* next_solution = out_case + (node + 1) * species;
    matvec_square(upper_block, next_solution, product_vec, species);
    const scalar_t* rhs_block = rhs_tilde_case + node * species;
    scalar_t* out_block = out_case + node * species;
    for (int64_t idx = 0; idx < species; ++idx) {
      out_block[idx] = rhs_block[idx] - product_vec[idx];
    }
  }
}

}  // namespace

template <typename scalar_t, int kWorkspaceSpecies, int kSpecies>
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
    int threads) {
  const int blocks = static_cast<int>((batch + threads - 1) / threads);
  block_tridiagonal_solve_kernel<scalar_t, kWorkspaceSpecies, kSpecies><<<
      blocks,
      threads,
      0,
      at::cuda::getCurrentCUDAStream()>>>(
      diag,
      lower,
      upper,
      rhs,
      result,
      rhs_tilde,
      upper_factor,
      batch,
      nodes,
      species);
}

// The FP64 instantiations block_tridiagonal_solve_dispatch_cuda launches.
template void launch_block_tridiagonal_solve_kernel<double, 1, 1>(
    const double*, const double*, const double*, const double*, double*,
    double*, double*, int64_t, int64_t, int64_t, int);
template void launch_block_tridiagonal_solve_kernel<double, 2, 2>(
    const double*, const double*, const double*, const double*, double*,
    double*, double*, int64_t, int64_t, int64_t, int);
template void launch_block_tridiagonal_solve_kernel<double, 16>(
    const double*, const double*, const double*, const double*, double*,
    double*, double*, int64_t, int64_t, int64_t, int);

}  // namespace cuechem::cuda
