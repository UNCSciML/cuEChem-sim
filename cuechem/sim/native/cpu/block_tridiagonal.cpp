// Batched block-tridiagonal solve (CPU): block Thomas elimination, one batch case per task.
#include "block_tridiagonal_cpu.h"

#include <ATen/Parallel.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

namespace cuechem::cpu {
namespace {

template <typename scalar_t>
void solve_dense_system(
    const scalar_t* a_in,
    const scalar_t* b_in,
    scalar_t* x_out,
    scalar_t* a_workspace,
    int64_t n,
    int64_t nrhs) {
  // Scratch belongs to the worker, not to each node factorization.
  scalar_t* a = a_workspace;
  scalar_t* x = x_out;
  std::copy(a_in, a_in + n * n, a);
  std::copy(b_in, b_in + n * nrhs, x);

  const scalar_t tiny = std::numeric_limits<scalar_t>::epsilon();
  for (int64_t k = 0; k < n; ++k) {
    int64_t pivot = k;
    scalar_t pivot_abs = std::abs(a[static_cast<size_t>(k * n + k)]);
    for (int64_t row = k + 1; row < n; ++row) {
      scalar_t value_abs = std::abs(a[static_cast<size_t>(row * n + k)]);
      if (value_abs > pivot_abs) {
        pivot_abs = value_abs;
        pivot = row;
      }
    }
    if (!(pivot_abs > tiny)) {
      throw std::runtime_error("native block solve encountered a singular block");
    }
    if (pivot != k) {
      for (int64_t col = 0; col < n; ++col) {
        std::swap(
            a[static_cast<size_t>(k * n + col)],
            a[static_cast<size_t>(pivot * n + col)]);
      }
      for (int64_t col = 0; col < nrhs; ++col) {
        std::swap(
            x[static_cast<size_t>(k * nrhs + col)],
            x[static_cast<size_t>(pivot * nrhs + col)]);
      }
    }

    const scalar_t diag = a[static_cast<size_t>(k * n + k)];
    for (int64_t row = k + 1; row < n; ++row) {
      const scalar_t factor = a[static_cast<size_t>(row * n + k)] / diag;
      a[static_cast<size_t>(row * n + k)] = scalar_t(0);
      for (int64_t col = k + 1; col < n; ++col) {
        a[static_cast<size_t>(row * n + col)] -=
            factor * a[static_cast<size_t>(k * n + col)];
      }
      for (int64_t col = 0; col < nrhs; ++col) {
        x[static_cast<size_t>(row * nrhs + col)] -=
            factor * x[static_cast<size_t>(k * nrhs + col)];
      }
    }
  }

  for (int64_t row = n - 1; row >= 0; --row) {
    const scalar_t diag = a[static_cast<size_t>(row * n + row)];
    for (int64_t col = 0; col < nrhs; ++col) {
      scalar_t value = x[static_cast<size_t>(row * nrhs + col)];
      for (int64_t next = row + 1; next < n; ++next) {
        value -= a[static_cast<size_t>(row * n + next)] *
            x[static_cast<size_t>(next * nrhs + col)];
      }
      x[static_cast<size_t>(row * nrhs + col)] = value / diag;
    }
  }
}

template <typename scalar_t>
void matmul_square(
    const scalar_t* left,
    const scalar_t* right,
    scalar_t* out,
    int64_t n) {
  for (int64_t row = 0; row < n; ++row) {
    for (int64_t col = 0; col < n; ++col) {
      scalar_t value = scalar_t(0);
      for (int64_t k = 0; k < n; ++k) {
        value += left[static_cast<size_t>(row * n + k)] *
            right[static_cast<size_t>(k * n + col)];
      }
      out[static_cast<size_t>(row * n + col)] = value;
    }
  }
}

template <typename scalar_t>
void matvec_square(
    const scalar_t* left,
    const scalar_t* right,
    scalar_t* out,
    int64_t n) {
  for (int64_t row = 0; row < n; ++row) {
    scalar_t value = scalar_t(0);
    for (int64_t k = 0; k < n; ++k) {
      value += left[static_cast<size_t>(row * n + k)] * right[k];
    }
    out[row] = value;
  }
}

// Scratch buffers of one worker, reused for every case it solves.
template <typename scalar_t>
struct BlockThomasWorkspace {
  BlockThomasWorkspace(int64_t nodes, int64_t species)
      : packed_rhs(species + 1),
        rhs_tilde(static_cast<size_t>(nodes * species)),
        upper_factor(static_cast<size_t>(std::max<int64_t>(nodes - 1, 0) * species * species)),
        diag_eff(static_cast<size_t>(species * species)),
        product_block(static_cast<size_t>(species * species)),
        product_vec(static_cast<size_t>(species)),
        dense_matrix(static_cast<size_t>(species * species)),
        packed_b(static_cast<size_t>(species * packed_rhs)),
        packed_x(static_cast<size_t>(species * packed_rhs)) {}

  const int64_t packed_rhs;
  std::vector<scalar_t> rhs_tilde;     // eliminated right-hand side per node
  std::vector<scalar_t> upper_factor;  // eliminated upper block per node
  std::vector<scalar_t> diag_eff, product_block, product_vec, dense_matrix, packed_b, packed_x;
};

// The rhs and the upper block are packed columns of one pivoted factorization; pivoting
// depends only on the matrix, so each column matches a separate solve bitwise.
template <typename scalar_t>
void eliminate_first_node(
    const scalar_t* diag_case,
    const scalar_t* rhs_case,
    const scalar_t* upper_case,
    int64_t species,
    BlockThomasWorkspace<scalar_t>& ws) {
  const int64_t packed_rhs = ws.packed_rhs;
  auto& packed_b = ws.packed_b;
  auto& packed_x = ws.packed_x;
  for (int64_t row = 0; row < species; ++row) {
    packed_b[static_cast<size_t>(row * packed_rhs)] = rhs_case[row];
    for (int64_t col = 0; col < species; ++col) {
      packed_b[static_cast<size_t>(row * packed_rhs + 1 + col)] =
          upper_case[row * species + col];
    }
  }
  solve_dense_system(
      diag_case,
      packed_b.data(),
      packed_x.data(),
      ws.dense_matrix.data(),
      species,
      packed_rhs);
  for (int64_t row = 0; row < species; ++row) {
    ws.rhs_tilde[static_cast<size_t>(row)] =
        packed_x[static_cast<size_t>(row * packed_rhs)];
    for (int64_t col = 0; col < species; ++col) {
      ws.upper_factor[static_cast<size_t>(row * species + col)] =
          packed_x[static_cast<size_t>(row * packed_rhs + 1 + col)];
    }
  }
}

// Eliminates the lower block of `node` against the previous node's factors.
template <typename scalar_t>
void eliminate_node(
    int64_t node,
    int64_t nodes,
    int64_t species,
    const scalar_t* diag_case,
    const scalar_t* lower_case,
    const scalar_t* upper_case,
    const scalar_t* rhs_case,
    BlockThomasWorkspace<scalar_t>& ws) {
  const int64_t block_size = species * species;
  const int64_t packed_rhs = ws.packed_rhs;
  auto& packed_b = ws.packed_b;
  auto& packed_x = ws.packed_x;
  const scalar_t* lower_block = lower_case + (node - 1) * block_size;
  const scalar_t* prev_upper = ws.upper_factor.data() + (node - 1) * block_size;
  matmul_square(lower_block, prev_upper, ws.product_block.data(), species);
  const scalar_t* diag_block = diag_case + node * block_size;
  for (int64_t idx = 0; idx < block_size; ++idx) {
    ws.diag_eff[static_cast<size_t>(idx)] =
        diag_block[idx] - ws.product_block[static_cast<size_t>(idx)];
  }

  const scalar_t* prev_rhs = ws.rhs_tilde.data() + (node - 1) * species;
  matvec_square(lower_block, prev_rhs, ws.product_vec.data(), species);
  const scalar_t* rhs_block = rhs_case + node * species;
  const bool has_upper = node < nodes - 1;
  const int64_t node_rhs = has_upper ? packed_rhs : 1;
  const scalar_t* upper_block =
      has_upper ? upper_case + node * block_size : nullptr;
  for (int64_t row = 0; row < species; ++row) {
    packed_b[static_cast<size_t>(row * node_rhs)] =
        rhs_block[row] - ws.product_vec[static_cast<size_t>(row)];
    for (int64_t col = 0; col < node_rhs - 1; ++col) {
      packed_b[static_cast<size_t>(row * node_rhs + 1 + col)] =
          upper_block[row * species + col];
    }
  }
  solve_dense_system(
      ws.diag_eff.data(),
      packed_b.data(),
      packed_x.data(),
      ws.dense_matrix.data(),
      species,
      node_rhs);
  for (int64_t row = 0; row < species; ++row) {
    ws.rhs_tilde[static_cast<size_t>(node * species + row)] =
        packed_x[static_cast<size_t>(row * node_rhs)];
    for (int64_t col = 0; col < node_rhs - 1; ++col) {
      ws.upper_factor[static_cast<size_t>(
          node * block_size + row * species + col)] =
          packed_x[static_cast<size_t>(row * node_rhs + 1 + col)];
    }
  }
}

template <typename scalar_t>
void back_substitute(
    int64_t nodes,
    int64_t species,
    BlockThomasWorkspace<scalar_t>& ws,
    scalar_t* out_case) {
  const int64_t block_size = species * species;
  std::copy(
      ws.rhs_tilde.begin() + (nodes - 1) * species,
      ws.rhs_tilde.begin() + nodes * species,
      out_case + (nodes - 1) * species);
  for (int64_t node = nodes - 2; node >= 0; --node) {
    const scalar_t* upper_block = ws.upper_factor.data() + node * block_size;
    const scalar_t* next_solution = out_case + (node + 1) * species;
    matvec_square(upper_block, next_solution, ws.product_vec.data(), species);
    const scalar_t* rhs_block = ws.rhs_tilde.data() + node * species;
    scalar_t* out_block = out_case + node * species;
    for (int64_t idx = 0; idx < species; ++idx) {
      out_block[idx] = rhs_block[idx] - ws.product_vec[static_cast<size_t>(idx)];
    }
  }
}

template <typename scalar_t>
void solve_batch(
    const torch::Tensor& diag,
    const torch::Tensor& lower,
    const torch::Tensor& upper,
    const torch::Tensor& rhs,
    torch::Tensor& result) {
  const int64_t batch = diag.size(0);
  const int64_t nodes = diag.size(1);
  const int64_t species = diag.size(2);
  const int64_t block_size = species * species;

  const scalar_t* diag_ptr = diag.data_ptr<scalar_t>();
  const scalar_t* lower_ptr = lower.numel() == 0 ? nullptr : lower.data_ptr<scalar_t>();
  const scalar_t* upper_ptr = upper.numel() == 0 ? nullptr : upper.data_ptr<scalar_t>();
  const scalar_t* rhs_ptr = rhs.data_ptr<scalar_t>();
  scalar_t* out_ptr = result.data_ptr<scalar_t>();

  at::parallel_for(0, batch, 1, [&](int64_t begin, int64_t end) {
    BlockThomasWorkspace<scalar_t> ws(nodes, species);
    for (int64_t b = begin; b < end; ++b) {
      const scalar_t* diag_case = diag_ptr + b * nodes * block_size;
      const scalar_t* rhs_case = rhs_ptr + b * nodes * species;
      const scalar_t* lower_case =
          lower_ptr == nullptr ? nullptr : lower_ptr + b * (nodes - 1) * block_size;
      const scalar_t* upper_case =
          upper_ptr == nullptr ? nullptr : upper_ptr + b * (nodes - 1) * block_size;
      scalar_t* out_case = out_ptr + b * nodes * species;

      if (nodes == 1) {
        solve_dense_system(
            diag_case,
            rhs_case,
            out_case,
            ws.dense_matrix.data(),
            species,
            1);
        continue;
      }
      eliminate_first_node(diag_case, rhs_case, upper_case, species, ws);
      for (int64_t node = 1; node < nodes; ++node) {
        eliminate_node(node, nodes, species, diag_case, lower_case, upper_case, rhs_case, ws);
      }
      back_substitute(nodes, species, ws, out_case);
    }
  });
}

// Dense systems per block solve: N factorizations plus one per packed upper block.
int64_t dense_system_count(const torch::Tensor& diag) {
  const int64_t batch = diag.size(0);
  const int64_t nodes = diag.size(1);
  return batch * (nodes <= 1 ? 1 : (2 * nodes - 1));
}

}  // namespace

torch::Tensor block_tridiagonal_solve(
    const torch::Tensor& diag,
    const torch::Tensor& lower,
    const torch::Tensor& upper,
    const torch::Tensor& rhs,
    StatsCounters& stats) {
  stats[kLinearSystems] += dense_system_count(diag);
  stats[kBlockSolveCalls] += 1;
  const auto diag_c = diag.contiguous();
  const auto lower_c = lower.contiguous();
  const auto upper_c = upper.contiguous();
  const auto rhs_c = rhs.contiguous();
  auto result = torch::empty_like(rhs_c);
  solve_batch<double>(diag_c, lower_c, upper_c, rhs_c, result);
  return result;
}

}  // namespace cuechem::cpu
