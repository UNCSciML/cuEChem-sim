// Electrode-only CN (or startup BE): fused assembly and reusable solve buffers.
#include "block_tridiagonal.cuh"
#include "coupled.cuh"

namespace cuechem::cuda {
namespace {

constexpr int kAssemblyThreads = 128;
constexpr int kCommitThreads = 128;

// The operator's three block products are accumulated separately, preserving
// the former bmm(diag) + bmm(lower) + bmm(upper) expression. Explicit rounded
// scalar operations preserve the separate tensor operations in CN assembly.
__global__ void electrode_only_system_kernel(
    const double* __restrict__ state,
    const double* __restrict__ dt,
    int64_t dt_stride,
    const bool* __restrict__ active,
    const double* __restrict__ diag,
    const double* __restrict__ lower,
    const double* __restrict__ upper,
    const double* __restrict__ source,
    double* __restrict__ lhs_diag,
    double* __restrict__ lhs_lower,
    double* __restrict__ lhs_upper,
    double* __restrict__ rhs,
    bool backward_euler,
    int64_t batch,
    int64_t nodes,
    int64_t species) {
  const int64_t linear = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (linear >= batch * nodes * species * species) {
    return;
  }
  const int64_t j = linear % species;
  const int64_t i = (linear / species) % species;
  const int64_t node = (linear / (species * species)) % nodes;
  const int64_t b = linear / (nodes * species * species);
  const double step = active[b] ? dt[b * dt_stride] : 0.0;
  const double half_step = 0.5 * step;
  lhs_diag[linear] = backward_euler
      ? __dsub_rn(i == j ? 1.0 : 0.0, __dmul_rn(step, diag[linear]))
      : __dsub_rn(i == j ? 1.0 : 0.0, __dmul_rn(half_step, diag[linear]));
  if (node + 1 < nodes) {
    const int64_t off = ((b * (nodes - 1) + node) * species + i) * species + j;
    lhs_lower[off] = backward_euler ? -step * lower[off] : -half_step * lower[off];
    lhs_upper[off] = backward_euler ? -step * upper[off] : -half_step * upper[off];
  }
  if (j != 0) {
    return;
  }
  const int64_t value = (b * nodes + node) * species + i;
  if (backward_euler) {
    rhs[value] = __dadd_rn(state[value], __dmul_rn(step, source[value]));
    return;
  }
  double diagonal_value = 0.0;
  for (int64_t col = 0; col < species; ++col) {
    diagonal_value += diag[linear + col] * state[(b * nodes + node) * species + col];
  }
  double operator_value = diagonal_value;
  if (node > 0) {
    double lower_value = 0.0;
    const int64_t off = ((b * (nodes - 1) + node - 1) * species + i) * species;
    for (int64_t col = 0; col < species; ++col) {
      lower_value += lower[off + col] * state[(b * nodes + node - 1) * species + col];
    }
    operator_value = __dadd_rn(operator_value, lower_value);
  }
  if (node + 1 < nodes) {
    double upper_value = 0.0;
    const int64_t off = ((b * (nodes - 1) + node) * species + i) * species;
    for (int64_t col = 0; col < species; ++col) {
      upper_value += upper[off + col] * state[(b * nodes + node + 1) * species + col];
    }
    operator_value = __dadd_rn(operator_value, upper_value);
  }
  rhs[value] = __dadd_rn(
      __dadd_rn(state[value], __dmul_rn(half_step, operator_value)),
      __dmul_rn(step, source[value]));
}

// One block checks and commits an entire lane; failed/inactive lanes retain
// their input exactly, including when the block solve returned nonfinite data.
__global__ void electrode_only_commit_kernel(
    const double* __restrict__ state,
    double* __restrict__ candidate,
    const bool* __restrict__ active,
    bool* __restrict__ accepted,
    bool* __restrict__ nonfinite,
    int64_t lane_elements) {
  const int64_t b = blockIdx.x;
  __shared__ int finite_flags[kCommitThreads];
  bool finite = true;
  for (int64_t i = threadIdx.x; i < lane_elements; i += blockDim.x) {
    finite = finite && isfinite(candidate[b * lane_elements + i]);
  }
  finite_flags[threadIdx.x] = finite;
  __syncthreads();
  for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
    if (threadIdx.x < stride) {
      finite_flags[threadIdx.x] &= finite_flags[threadIdx.x + stride];
    }
    __syncthreads();
  }
  const bool take = active[b] && finite_flags[0];
  if (threadIdx.x == 0) {
    accepted[b] = take;
    nonfinite[b] = active[b] && !finite_flags[0];
  }
  if (!take) {
    for (int64_t i = threadIdx.x; i < lane_elements; i += blockDim.x) {
      candidate[b * lane_elements + i] = state[b * lane_elements + i];
    }
  }
}

}  // namespace

ElectrodeOnlyWorkspaceCuda build_electrode_only_workspace_cuda(
    const DiffusionScaffoldCuda& scaffold) {
  ElectrodeOnlyWorkspaceCuda ws;
  const auto& diag = scaffold.diag_blocks;
  const int64_t batch = diag.size(0), nodes = diag.size(1), species = diag.size(2);
  ws.partitioned_route = block_tridiagonal_partitioned_route(species, batch, nodes);
  ws.lhs_diag = torch::empty_like(diag);
  ws.lhs_lower = torch::empty_like(scaffold.lower_blocks);
  ws.lhs_upper = torch::empty_like(scaffold.upper_blocks);
  ws.rhs = torch::empty_like(scaffold.source_blocks);
  ws.rhs_tilde = torch::empty_like(ws.rhs);
  ws.upper_factor = torch::empty_like(ws.lhs_upper);
  if (ws.partitioned_route) {
    ws.spike_w = torch::empty_like(diag);
  }
  ws.state_slots[0] = torch::empty_like(ws.rhs);
  ws.state_slots[1] = torch::empty_like(ws.rhs);
  ws.accepted_mask = torch::empty({batch}, diag.options().dtype(torch::kBool));
  ws.nonfinite_mask = torch::empty_like(ws.accepted_mask);
  return ws;
}

CoupledStepResult electrode_only_step_cuda(
    const torch::Tensor& state_in,
    const torch::Tensor& dt,
    const torch::Tensor& active_mask,
    const DiffusionScaffoldCuda& scaffold,
    ElectrodeOnlyWorkspaceCuda& ws,
    StatsCounters& stats,
    bool backward_euler) {
  const int64_t batch = state_in.size(0), nodes = state_in.size(1), species = state_in.size(2);
  auto& candidate = ws.state_slots[state_in.data_ptr() == ws.state_slots[0].data_ptr() ? 1 : 0];
  const int64_t total = ws.lhs_diag.numel();
  electrode_only_system_kernel<<<
      (total + kAssemblyThreads - 1) / kAssemblyThreads,
      kAssemblyThreads, 0, at::cuda::getCurrentCUDAStream()>>>(
      state_in.data_ptr<double>(), dt.data_ptr<double>(), dt.stride(0),
      active_mask.data_ptr<bool>(), scaffold.diag_blocks.data_ptr<double>(),
      scaffold.lower_blocks.data_ptr<double>(), scaffold.upper_blocks.data_ptr<double>(),
      scaffold.source_blocks.data_ptr<double>(), ws.lhs_diag.data_ptr<double>(),
      ws.lhs_lower.data_ptr<double>(), ws.lhs_upper.data_ptr<double>(), ws.rhs.data_ptr<double>(),
      backward_euler, batch, nodes, species);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  stats[kLinearSystems] += block_tridiagonal_dense_system_count(ws.lhs_diag);
  stats[kBlockSolveCalls] += 1;
  block_tridiagonal_solve_dispatch_cuda(
      ws.lhs_diag, ws.lhs_lower, ws.lhs_upper, ws.rhs, candidate,
      ws.rhs_tilde, ws.upper_factor, ws.spike_w, ws.partitioned_route);
  electrode_only_commit_kernel<<<batch, kCommitThreads, 0, at::cuda::getCurrentCUDAStream()>>>(
      state_in.data_ptr<double>(), candidate.data_ptr<double>(), active_mask.data_ptr<bool>(),
      ws.accepted_mask.data_ptr<bool>(), ws.nonfinite_mask.data_ptr<bool>(), nodes * species);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {candidate, ws.accepted_mask, ws.nonfinite_mask, false, false};
}

}  // namespace cuechem::cuda
