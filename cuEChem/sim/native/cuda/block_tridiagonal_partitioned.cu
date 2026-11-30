// Node-parallel partitioned (SPIKE) block-tridiagonal solve for S = 4..8:
// one thread block per system, one lane group per contiguous node partition.
#include "block_tridiagonal.cuh"
#include "dense_solve.cuh"

namespace cuechem::cuda {
namespace {

// Phase 1: each group factors its partition into y (result), W (spike_w), V (factor).
// Phase 2: group 0 solves the reduced interface system; phase 3 recovers interiors.
// Keep the phases in one kernel body: moving them into device functions was slower.
constexpr int kPartitionedSolveMinNodesPerPartition = 8;
constexpr int kPartitionedSolveMaxPartitions = 16;

inline int partitioned_solve_partition_count(int64_t nodes) {
  // The dispatch guard (nodes >= 32) keeps this at four or more partitions.
  int partitions = nodes > 160 ? kPartitionedSolveMaxPartitions : 8;
  const int64_t by_size = nodes / kPartitionedSolveMinNodesPerPartition;
  if (by_size < partitions) {
    partitions = static_cast<int>(by_size);
  }
  return partitions < 2 ? 2 : partitions;
}

template <int kSpecies>
constexpr int partitioned_lanes_per_group() {
  return kSpecies == 4 ? 4 : kCooperativeS8LanesPerSystem;
}

// Per-group workspace: SxS matrix, S x (2S + 1) packed rhs (state, W spike, upper)
// and one pad scalar that rotates adjacent groups across shared-memory banks.
template <int kSpecies>
constexpr int partitioned_workspace_scalars() {
  return kSpecies * kSpecies + kSpecies * (2 * kSpecies + 1) + 1;
}

template <typename scalar_t, int kSpecies>
__global__ void block_tridiagonal_solve_partitioned_kernel(
    const scalar_t* __restrict__ diag,
    const scalar_t* __restrict__ lower,
    const scalar_t* __restrict__ upper,
    const scalar_t* __restrict__ rhs,
    scalar_t* __restrict__ result,
    scalar_t* __restrict__ spike_w,
    scalar_t* __restrict__ factor,
    int64_t nodes,
    int partitions) {
  static_assert(
      kSpecies >= 4 && kSpecies <= kCooperativeS8LanesPerSystem,
      "partitioned kernel covers species 4..8");
  constexpr int kBlockSize = kSpecies * kSpecies;
  constexpr int kLanesPerGroup = partitioned_lanes_per_group<kSpecies>();
  constexpr int kWorkspaceScalars = partitioned_workspace_scalars<kSpecies>();
  // Phase-2 slot per partition reuses the group workspace: yt_f, yt_l, Vt_f, Vt_l.
  constexpr int kReducedRhs = kSpecies + 1;
  static_assert(
      2 * kSpecies + 2 * kBlockSize <= kWorkspaceScalars,
      "reduced-system slot must fit the per-group workspace");
  static_assert(
      kBlockSize + kSpecies * kReducedRhs <= kWorkspaceScalars,
      "reduced dense solve must fit one workspace");

  const int lane = threadIdx.x % kLanesPerGroup;
  const int group = threadIdx.x / kLanesPerGroup;
  const int warp_lane = threadIdx.x % warpSize;
  const unsigned int group_mask = ((1u << kLanesPerGroup) - 1u)
      << ((warp_lane / kLanesPerGroup) * kLanesPerGroup);
  const bool active = lane < kSpecies;
  const int64_t b = blockIdx.x;

  extern __shared__ __align__(16) unsigned char shared_raw[];
  scalar_t* shared_workspace = reinterpret_cast<scalar_t*>(shared_raw);
  scalar_t* dense_a = shared_workspace + group * kWorkspaceScalars;
  scalar_t* dense_x = dense_a + kBlockSize;

  const scalar_t* diag_case = diag + b * nodes * kBlockSize;
  const scalar_t* rhs_case = rhs + b * nodes * kSpecies;
  const scalar_t* lower_case = lower + b * (nodes - 1) * kBlockSize;
  const scalar_t* upper_case = upper + b * (nodes - 1) * kBlockSize;
  scalar_t* out_case = result + b * nodes * kSpecies;
  scalar_t* w_case = spike_w + b * nodes * kBlockSize;
  scalar_t* factor_case = factor + b * (nodes - 1) * kBlockSize;

  // Contiguous balanced partitions; sizes differ by at most one node.
  const int64_t start = (static_cast<int64_t>(group) * nodes) / partitions;
  const int64_t end = (static_cast<int64_t>(group + 1) * nodes) / partitions;
  const bool has_w = group > 0;
  const bool has_v = group + 1 < partitions;
  // Packed right-hand-side layout: [state | W spike (if has_w) | upper].
  constexpr int kWOffset = 1;
  const int upper_offset = has_w ? 1 + kSpecies : 1;

  // Phase 1a: forward sweep. W rhs: L_p at the first node, -lower * Wt_prev after;
  // the last node's upper slot holds the coupling U_p, so its factor is the V spike.
  for (int64_t node = start; node < end; ++node) {
    const bool has_upper = node + 1 < nodes;
    const int nrhs = upper_offset + (has_upper ? kSpecies : 0);
    if (active) {
      const scalar_t* diag_block = diag_case + node * kBlockSize;
      if (node == start) {
        for (int col = 0; col < kSpecies; ++col) {
          dense_a[lane * kSpecies + col] = diag_block[lane * kSpecies + col];
        }
        dense_x[lane * nrhs] = rhs_case[node * kSpecies + lane];
        if (has_w) {
          const scalar_t* coupling = lower_case + (node - 1) * kBlockSize;
          for (int col = 0; col < kSpecies; ++col) {
            dense_x[lane * nrhs + kWOffset + col] =
                coupling[lane * kSpecies + col];
          }
        }
      } else {
        const scalar_t* lower_block = lower_case + (node - 1) * kBlockSize;
        const scalar_t* prev_factor = factor_case + (node - 1) * kBlockSize;
        for (int col = 0; col < kSpecies; ++col) {
          scalar_t product = scalar_t(0);
          for (int k = 0; k < kSpecies; ++k) {
            product += lower_block[lane * kSpecies + k] *
                prev_factor[k * kSpecies + col];
          }
          dense_a[lane * kSpecies + col] =
              diag_block[lane * kSpecies + col] - product;
        }
        const scalar_t* prev_rhs = out_case + (node - 1) * kSpecies;
        scalar_t product = scalar_t(0);
        for (int k = 0; k < kSpecies; ++k) {
          product += lower_block[lane * kSpecies + k] * prev_rhs[k];
        }
        dense_x[lane * nrhs] = rhs_case[node * kSpecies + lane] - product;
        if (has_w) {
          const scalar_t* prev_w = w_case + (node - 1) * kBlockSize;
          for (int col = 0; col < kSpecies; ++col) {
            scalar_t w_product = scalar_t(0);
            for (int k = 0; k < kSpecies; ++k) {
              w_product += lower_block[lane * kSpecies + k] *
                  prev_w[k * kSpecies + col];
            }
            dense_x[lane * nrhs + kWOffset + col] = -w_product;
          }
        }
      }
      if (has_upper) {
        const scalar_t* upper_block = upper_case + node * kBlockSize;
        for (int col = 0; col < kSpecies; ++col) {
          dense_x[lane * nrhs + upper_offset + col] =
              upper_block[lane * kSpecies + col];
        }
      }
    }
    __syncwarp(group_mask);
    cooperative_dense_solve<scalar_t, kSpecies, kLanesPerGroup>(
        dense_a, dense_x, nrhs, lane, group_mask);
    if (active) {
      out_case[node * kSpecies + lane] = dense_x[lane * nrhs];
      if (has_w) {
        for (int col = 0; col < kSpecies; ++col) {
          w_case[node * kBlockSize + lane * kSpecies + col] =
              dense_x[lane * nrhs + kWOffset + col];
        }
      }
      if (has_upper) {
        for (int col = 0; col < kSpecies; ++col) {
          factor_case[node * kBlockSize + lane * kSpecies + col] =
              dense_x[lane * nrhs + upper_offset + col];
        }
      }
    }
    __syncwarp(group_mask);
  }

  // Phase 1b: local back-substitution (last node already final). Each lane reads its
  // upper-factor row into registers before overwriting that row with the V spike.
  for (int64_t node = end - 2; node >= start; --node) {
    if (active) {
      const scalar_t* factor_block = factor_case + node * kBlockSize;
      scalar_t factor_row[kSpecies];
      for (int k = 0; k < kSpecies; ++k) {
        factor_row[k] = factor_block[lane * kSpecies + k];
      }
      const scalar_t* next_solution = out_case + (node + 1) * kSpecies;
      scalar_t product = scalar_t(0);
      for (int k = 0; k < kSpecies; ++k) {
        product += factor_row[k] * next_solution[k];
      }
      out_case[node * kSpecies + lane] =
          out_case[node * kSpecies + lane] - product;
      if (has_w) {
        const scalar_t* next_w = w_case + (node + 1) * kBlockSize;
        for (int col = 0; col < kSpecies; ++col) {
          scalar_t w_product = scalar_t(0);
          for (int k = 0; k < kSpecies; ++k) {
            w_product += factor_row[k] * next_w[k * kSpecies + col];
          }
          w_case[node * kBlockSize + lane * kSpecies + col] =
              w_case[node * kBlockSize + lane * kSpecies + col] - w_product;
        }
      }
      if (has_v) {
        const scalar_t* next_v = factor_case + (node + 1) * kBlockSize;
        for (int col = 0; col < kSpecies; ++col) {
          scalar_t v_product = scalar_t(0);
          for (int k = 0; k < kSpecies; ++k) {
            v_product += factor_row[k] * next_v[k * kSpecies + col];
          }
          factor_case[node * kBlockSize + lane * kSpecies + col] = -v_product;
        }
      }
    }
    __syncwarp(group_mask);
  }

  // Every partition's y, W and V must be visible to the reduced solve.
  __syncthreads();

  // Phase 2: group 0 runs block Thomas over the partitions' interface pairs. Slot p
  // holds (yt_f, yt_l, Vt_f, Vt_l), then (x_f, x_l) after the back sweep.
  if (group == 0) {
    scalar_t* reduced_a = shared_workspace + partitions * kWorkspaceScalars;
    scalar_t* reduced_x = reduced_a + kBlockSize;
    for (int p = 0; p < partitions; ++p) {
      const int64_t p_start = (static_cast<int64_t>(p) * nodes) / partitions;
      const int64_t p_end =
          (static_cast<int64_t>(p + 1) * nodes) / partitions;
      const bool p_has_v = p + 1 < partitions;
      scalar_t* slot = shared_workspace + p * kWorkspaceScalars;
      scalar_t* slot_yf = slot;
      scalar_t* slot_yl = slot + kSpecies;
      scalar_t* slot_vf = slot + 2 * kSpecies;
      scalar_t* slot_vl = slot_vf + kBlockSize;
      const scalar_t* yf = out_case + p_start * kSpecies;
      const scalar_t* yl = out_case + (p_end - 1) * kSpecies;
      const scalar_t* vf = factor_case + p_start * kBlockSize;
      const scalar_t* vl = factor_case + (p_end - 1) * kBlockSize;
      if (p == 0) {
        // No previous partition: the tilde quantities are the spikes.
        if (active) {
          slot_yf[lane] = yf[lane];
          slot_yl[lane] = yl[lane];
          for (int col = 0; col < kSpecies; ++col) {
            slot_vf[lane * kSpecies + col] = vf[lane * kSpecies + col];
            slot_vl[lane * kSpecies + col] = vl[lane * kSpecies + col];
          }
        }
        __syncwarp(group_mask);
        continue;
      }
      const scalar_t* prev_slot = slot - kWorkspaceScalars;
      const scalar_t* prev_yl = prev_slot + kSpecies;
      const scalar_t* prev_vl = prev_slot + 2 * kSpecies + kBlockSize;
      const scalar_t* wf = w_case + p_start * kBlockSize;
      const scalar_t* wl = w_case + (p_end - 1) * kBlockSize;
      const int nrhs = p_has_v ? kReducedRhs : 1;
      if (active) {
        // One SxS solve per partition: M_p = I - W_f Vt_{p-1,l} against
        // the packed rhs [y_f - W_f yt_{p-1,l}, V_f].
        for (int col = 0; col < kSpecies; ++col) {
          scalar_t product = scalar_t(0);
          for (int k = 0; k < kSpecies; ++k) {
            product += wf[lane * kSpecies + k] * prev_vl[k * kSpecies + col];
          }
          reduced_a[lane * kSpecies + col] =
              (lane == col ? scalar_t(1) : scalar_t(0)) - product;
        }
        scalar_t product = scalar_t(0);
        for (int k = 0; k < kSpecies; ++k) {
          product += wf[lane * kSpecies + k] * prev_yl[k];
        }
        reduced_x[lane * nrhs] = yf[lane] - product;
        if (p_has_v) {
          for (int col = 0; col < kSpecies; ++col) {
            reduced_x[lane * nrhs + 1 + col] = vf[lane * kSpecies + col];
          }
        }
      }
      __syncwarp(group_mask);
      cooperative_dense_solve<scalar_t, kSpecies, kLanesPerGroup>(
          reduced_a, reduced_x, nrhs, lane, group_mask);
      if (active) {
        slot_yf[lane] = reduced_x[lane * nrhs];
        if (p_has_v) {
          for (int col = 0; col < kSpecies; ++col) {
            slot_vf[lane * kSpecies + col] = reduced_x[lane * nrhs + 1 + col];
          }
        }
      }
      __syncwarp(group_mask);
      // Stage t = yt_{p-1,l} - Vt_{p-1,l} yt_{p,f} and Q = Vt_{p-1,l} Vt_{p,f}, then
      // yt_{p,l} = y_l - W_l t and Vt_{p,l} = V_l + W_l Q.
      if (active) {
        scalar_t product = scalar_t(0);
        for (int k = 0; k < kSpecies; ++k) {
          product += prev_vl[lane * kSpecies + k] * slot_yf[k];
        }
        reduced_x[lane * kReducedRhs] = prev_yl[lane] - product;
        if (p_has_v) {
          for (int col = 0; col < kSpecies; ++col) {
            scalar_t q_product = scalar_t(0);
            for (int k = 0; k < kSpecies; ++k) {
              q_product +=
                  prev_vl[lane * kSpecies + k] * slot_vf[k * kSpecies + col];
            }
            reduced_x[lane * kReducedRhs + 1 + col] = q_product;
          }
        }
      }
      __syncwarp(group_mask);
      if (active) {
        scalar_t product = scalar_t(0);
        for (int k = 0; k < kSpecies; ++k) {
          product += wl[lane * kSpecies + k] * reduced_x[k * kReducedRhs];
        }
        slot_yl[lane] = yl[lane] - product;
        if (p_has_v) {
          for (int col = 0; col < kSpecies; ++col) {
            scalar_t v_product = scalar_t(0);
            for (int k = 0; k < kSpecies; ++k) {
              v_product += wl[lane * kSpecies + k] *
                  reduced_x[k * kReducedRhs + 1 + col];
            }
            slot_vl[lane * kSpecies + col] =
                vl[lane * kSpecies + col] + v_product;
          }
        }
      }
      __syncwarp(group_mask);
    }

    // Back sweep: the last partition has no V spike, so its tilde values are
    // final; then x_p^f = yt_p^f - Vt_p^f x_{p+1}^f and likewise for x_p^l.
    for (int p = partitions - 2; p >= 0; --p) {
      scalar_t* slot = shared_workspace + p * kWorkspaceScalars;
      const scalar_t* next_xf = slot + kWorkspaceScalars;
      if (active) {
        const scalar_t* slot_vf = slot + 2 * kSpecies;
        const scalar_t* slot_vl = slot_vf + kBlockSize;
        scalar_t f_product = scalar_t(0);
        scalar_t l_product = scalar_t(0);
        for (int k = 0; k < kSpecies; ++k) {
          f_product += slot_vf[lane * kSpecies + k] * next_xf[k];
          l_product += slot_vl[lane * kSpecies + k] * next_xf[k];
        }
        slot[lane] = slot[lane] - f_product;
        slot[kSpecies + lane] = slot[kSpecies + lane] - l_product;
      }
      __syncwarp(group_mask);
    }
  }
  __syncthreads();

  // Phase 3 (all groups): x_j = y_j - W_j x_{p-1}^l - V_j x_{p+1}^f for interior nodes.
  if (active) {
    const scalar_t* slot = shared_workspace + group * kWorkspaceScalars;
    const scalar_t* prev_xl = slot - kWorkspaceScalars + kSpecies;
    const scalar_t* next_xf = slot + kWorkspaceScalars;
    out_case[start * kSpecies + lane] = slot[lane];
    out_case[(end - 1) * kSpecies + lane] = slot[kSpecies + lane];
    for (int64_t node = start + 1; node + 1 < end; ++node) {
      scalar_t value = out_case[node * kSpecies + lane];
      if (has_w) {
        const scalar_t* w_block = w_case + node * kBlockSize;
        scalar_t product = scalar_t(0);
        for (int k = 0; k < kSpecies; ++k) {
          product += w_block[lane * kSpecies + k] * prev_xl[k];
        }
        value -= product;
      }
      if (has_v) {
        const scalar_t* v_block = factor_case + node * kBlockSize;
        scalar_t product = scalar_t(0);
        for (int k = 0; k < kSpecies; ++k) {
          product += v_block[lane * kSpecies + k] * next_xf[k];
        }
        value -= product;
      }
      out_case[node * kSpecies + lane] = value;
    }
  }
}

template <typename scalar_t, int kSpecies>
void launch_block_tridiagonal_solve_partitioned_kernel(
    const scalar_t* diag,
    const scalar_t* lower,
    const scalar_t* upper,
    const scalar_t* rhs,
    scalar_t* result,
    scalar_t* spike_w,
    scalar_t* factor,
    int64_t batch,
    int64_t nodes) {
  constexpr int kLanesPerGroup = partitioned_lanes_per_group<kSpecies>();
  constexpr int kWorkspaceScalars = partitioned_workspace_scalars<kSpecies>();
  const int partitions = partitioned_solve_partition_count(nodes);
  // P group workspaces (reused as reduced-system slots) plus one for the reduced solve.
  const int threads = partitions * kLanesPerGroup;
  const size_t shared_bytes =
      static_cast<size_t>(partitions + 1) * kWorkspaceScalars *
      sizeof(scalar_t);
  block_tridiagonal_solve_partitioned_kernel<scalar_t, kSpecies><<<
      static_cast<int>(batch),
      threads,
      shared_bytes,
      at::cuda::getCurrentCUDAStream()>>>(
      diag,
      lower,
      upper,
      rhs,
      result,
      spike_w,
      factor,
      nodes,
      partitions);
}

}  // namespace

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
    int64_t species) {
  switch (species) {
    case 4:
      launch_block_tridiagonal_solve_partitioned_kernel<scalar_t, 4>(
          diag, lower, upper, rhs, result, spike_w, factor, batch, nodes);
      return;
    case 5:
      launch_block_tridiagonal_solve_partitioned_kernel<scalar_t, 5>(
          diag, lower, upper, rhs, result, spike_w, factor, batch, nodes);
      return;
    case 6:
      launch_block_tridiagonal_solve_partitioned_kernel<scalar_t, 6>(
          diag, lower, upper, rhs, result, spike_w, factor, batch, nodes);
      return;
    case 7:
      launch_block_tridiagonal_solve_partitioned_kernel<scalar_t, 7>(
          diag, lower, upper, rhs, result, spike_w, factor, batch, nodes);
      return;
    case 8:
      launch_block_tridiagonal_solve_partitioned_kernel<scalar_t, 8>(
          diag, lower, upper, rhs, result, spike_w, factor, batch, nodes);
      return;
    default:
      TORCH_CHECK(
          false,
          "partitioned block solver requires 4 <= species <= 8, got ",
          species);
  }
}

// The FP64 instantiation block_tridiagonal_solve_dispatch_cuda launches.
template void launch_block_tridiagonal_solve_partitioned_species_kernel<double>(
    const double*, const double*, const double*, const double*, double*,
    double*, double*, int64_t, int64_t, int64_t);

}  // namespace cuechem::cuda
