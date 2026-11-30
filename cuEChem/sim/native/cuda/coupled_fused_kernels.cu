// Elementwise kernels of the fused Newton step: block operator, predictor,
// system assembly, neutralization, and the clamped update with its metric.
#include "coupled.cuh"

namespace cuechem::cuda {
namespace {

template <typename scalar_t>
__device__ __forceinline__ scalar_t apply_block_operator_value(
    const scalar_t* __restrict__ state,
    const scalar_t* __restrict__ diag,
    const scalar_t* __restrict__ lower,
    const scalar_t* __restrict__ upper,
    int64_t b,
    int64_t node,
    int64_t s,
    int64_t nodes,
    int64_t species) {
  scalar_t value = scalar_t(0);
  for (int64_t j = 0; j < species; ++j) {
    value += diag[((b * nodes + node) * species + s) * species + j] *
        state[(b * nodes + node) * species + j];
  }
  if (node > 0) {
    const int64_t block = b * (nodes - 1) + (node - 1);
    for (int64_t j = 0; j < species; ++j) {
      value += lower[(block * species + s) * species + j] *
          state[(b * nodes + node - 1) * species + j];
    }
  }
  if (node + 1 < nodes) {
    const int64_t block = b * (nodes - 1) + node;
    for (int64_t j = 0; j < species; ++j) {
      value += upper[(block * species + s) * species + j] *
          state[(b * nodes + node + 1) * species + j];
    }
  }
  return value;
}

template <typename scalar_t>
__global__ void apply_block_operator_kernel(
    const scalar_t* __restrict__ state,
    const scalar_t* __restrict__ diag,
    const scalar_t* __restrict__ lower,
    const scalar_t* __restrict__ upper,
    scalar_t* __restrict__ out,
    int64_t batch,
    int64_t nodes,
    int64_t species) {
  const int64_t linear = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t total = batch * nodes * species;
  if (linear >= total) {
    return;
  }
  const int64_t s = linear % species;
  const int64_t node = (linear / species) % nodes;
  const int64_t b = linear / (nodes * species);
  scalar_t value = scalar_t(0);
  for (int64_t j = 0; j < species; ++j) {
    value += diag[((b * nodes + node) * species + s) * species + j] *
        state[(b * nodes + node) * species + j];
  }
  if (node > 0) {
    const int64_t block = b * (nodes - 1) + (node - 1);
    for (int64_t j = 0; j < species; ++j) {
      value += lower[(block * species + s) * species + j] *
          state[(b * nodes + node - 1) * species + j];
    }
  }
  if (node + 1 < nodes) {
    const int64_t block = b * (nodes - 1) + node;
    for (int64_t j = 0; j < species; ++j) {
      value += upper[(block * species + s) * species + j] *
          state[(b * nodes + node + 1) * species + j];
    }
  }
  out[linear] = value;
}

template <typename scalar_t>
__global__ void coupled_predict_kernel(
    const scalar_t* __restrict__ prev,
    const scalar_t* __restrict__ prev_diff,
    const scalar_t* __restrict__ source_blocks,
    const scalar_t* __restrict__ prev_chem,
    const scalar_t* __restrict__ dt,
    const bool* __restrict__ active_mask,
    scalar_t* __restrict__ est,
    int64_t total,
    int64_t nodes,
    int64_t species) {
  const int64_t linear = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (linear >= total) {
    return;
  }
  const int64_t b = linear / (nodes * species);
  if (!active_mask[b]) {
    est[linear] = prev[linear];
    return;
  }
  const scalar_t value = prev[linear] +
      dt[b] * (prev_diff[linear] + source_blocks[linear] + prev_chem[linear]);
  est[linear] = value > scalar_t(0) ? value : scalar_t(0);
}

template <typename scalar_t>
__global__ void coupled_system_kernel(
    const scalar_t* __restrict__ prev,
    const scalar_t* __restrict__ est,
    const scalar_t* __restrict__ prev_diff,
    const scalar_t* __restrict__ source_blocks,
    const scalar_t* __restrict__ prev_chem,
    const scalar_t* __restrict__ est_chem,
    const scalar_t* __restrict__ chem_jac,
    const scalar_t* __restrict__ diag_blocks,
    const scalar_t* __restrict__ lower_blocks,
    const scalar_t* __restrict__ upper_blocks,
    const scalar_t* __restrict__ dt,
    scalar_t* __restrict__ lhs_diag,
    scalar_t* __restrict__ lhs_lower,
    scalar_t* __restrict__ lhs_upper,
    scalar_t* __restrict__ residual,
    int32_t* __restrict__ finite_flags,
    bool store_offdiag,
    bool backward_euler,
    int64_t batch,
    int64_t nodes,
    int64_t species) {
  const int64_t linear = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t total = batch * nodes * species * species;
  if (linear >= total) {
    return;
  }
  const int64_t j = linear % species;
  const int64_t i = (linear / species) % species;
  const int64_t node = (linear / (species * species)) % nodes;
  const int64_t b = linear / (nodes * species * species);
  const scalar_t dt_b = dt[b];
  const scalar_t diag_value = backward_euler ?
      (i == j ? scalar_t(1) : scalar_t(0)) -
          dt_b * diag_blocks[linear] - dt_b * chem_jac[linear] :
      (i == j ? scalar_t(1) : scalar_t(0)) -
      scalar_t(0.5) * dt_b * diag_blocks[linear] -
      scalar_t(0.5) * dt_b * chem_jac[linear];
  lhs_diag[linear] = diag_value;
  bool finite = isfinite(static_cast<double>(diag_value));
  if (j == 0) {
    const int64_t value_index = (b * nodes + node) * species + i;
    const scalar_t est_diff_value = apply_block_operator_value(
        est,
        diag_blocks,
        lower_blocks,
        upper_blocks,
        b,
        node,
        i,
        nodes,
        species);
    const scalar_t residual_value = backward_euler ?
        est[value_index] - prev[value_index] - dt_b * est_diff_value -
            dt_b * source_blocks[value_index] - dt_b * est_chem[value_index] :
        est[value_index] - prev[value_index] -
        scalar_t(0.5) * dt_b * (prev_diff[value_index] + est_diff_value) -
        dt_b * source_blocks[value_index] -
        scalar_t(0.5) * dt_b * (prev_chem[value_index] + est_chem[value_index]);
    residual[value_index] = residual_value;
    finite = finite && isfinite(static_cast<double>(residual_value));
  }
  if (node + 1 < nodes) {
    const int64_t block_index = ((b * (nodes - 1) + node) * species + i) * species + j;
    const scalar_t lower_value = backward_euler ?
        -dt_b * lower_blocks[block_index] :
        -scalar_t(0.5) * dt_b * lower_blocks[block_index];
    const scalar_t upper_value = backward_euler ?
        -dt_b * upper_blocks[block_index] :
        -scalar_t(0.5) * dt_b * upper_blocks[block_index];
    if (store_offdiag) {
      lhs_lower[block_index] = lower_value;
      lhs_upper[block_index] = upper_value;
    }
    finite = finite && isfinite(static_cast<double>(lower_value)) &&
        isfinite(static_cast<double>(upper_value));
  }
  if (!finite) {
    atomicAnd(reinterpret_cast<int*>(finite_flags) + b, 0);
  }
}

// Identity diagonal, zero off-diagonals and residual for lanes outside solve_mask.
// With off-diagonals stored on iteration 0 only, these zeros persist; exact because
// solve_mask only shrinks within a step, so a solving lane was never zeroed before.
template <typename scalar_t>
__global__ void neutralize_coupled_system_kernel(
    const bool* __restrict__ solve_mask,
    scalar_t* __restrict__ lhs_diag,
    scalar_t* __restrict__ lhs_lower,
    scalar_t* __restrict__ lhs_upper,
    scalar_t* __restrict__ residual,
    int64_t batch,
    int64_t nodes,
    int64_t species) {
  const int64_t b = blockIdx.x;
  if (b >= batch || solve_mask[b]) {
    return;
  }
  const int64_t count = nodes * species * species;
  for (int64_t local = threadIdx.x; local < count;
       local += static_cast<int64_t>(blockDim.x)) {
    const int64_t j = local % species;
    const int64_t i = (local / species) % species;
    const int64_t node = local / (species * species);
    lhs_diag[b * count + local] = i == j ? scalar_t(1) : scalar_t(0);
    if (j == 0) {
      residual[(b * nodes + node) * species + i] = scalar_t(0);
    }
    if (node + 1 < nodes) {
      const int64_t block_index =
          ((b * (nodes - 1) + node) * species + i) * species + j;
      lhs_lower[block_index] = scalar_t(0);
      lhs_upper[block_index] = scalar_t(0);
    }
  }
}

// One block per case; launch with exactly kCoupledUpdateThreads (a power of two).
// The reduction is a max and an AND, so results do not depend on thread order.
constexpr int kCoupledUpdateThreads = 128;

template <typename scalar_t>
__global__ void coupled_update_kernel(
    scalar_t* __restrict__ est,
    const scalar_t* __restrict__ delta,
    const scalar_t* __restrict__ prev,
    const bool* __restrict__ active_mask,
    double rtol,
    double atol,
    double* __restrict__ metric,
    bool* __restrict__ finite_mask,
    int64_t batch,
    int64_t nodes,
    int64_t species) {
  const int64_t b = blockIdx.x;
  if (b >= batch) {
    return;
  }
  const int tid = threadIdx.x;
  __shared__ double shared_local[kCoupledUpdateThreads];
  __shared__ int shared_finite[kCoupledUpdateThreads];
  if (!active_mask[b]) {
    if (tid == 0) {
      metric[b] = 0.0;
      finite_mask[b] = true;
    }
    return;
  }
  const int64_t count = nodes * species;
  double local = 0.0;
  bool finite = true;
  for (int64_t offset = tid; offset < count; offset += blockDim.x) {
    const int64_t index = b * count + offset;
    const scalar_t old_value = est[index];
    const scalar_t update = delta[index];
    const double old_double = static_cast<double>(old_value);
    const double update_double = static_cast<double>(update);
    const double prev_double = static_cast<double>(prev[index]);
    if (!isfinite(old_double) || !isfinite(update_double) ||
        !isfinite(prev_double)) {
      finite = false;
      continue;
    }
    scalar_t next = old_value - update;
    if (next < scalar_t(0)) {
      next = scalar_t(0);
    }
    if (!isfinite(static_cast<double>(next))) {
      finite = false;
      continue;
    }
    est[index] = next;
    double scale = static_cast<double>(device_abs(old_value));
    const double prev_abs = static_cast<double>(device_abs(prev[index]));
    if (prev_abs > scale) {
      scale = prev_abs;
    }
    if (scale < 1.0) {
      scale = 1.0;
    }
    double denom = atol + rtol * scale;
    if (denom < 1.0e-30) {
      denom = 1.0e-30;
    }
    const double ratio = static_cast<double>(device_abs(update)) / denom;
    if (!isfinite(ratio)) {
      finite = false;
      continue;
    }
    if (ratio > local) {
      local = ratio;
    }
  }
  shared_local[tid] = local;
  shared_finite[tid] = finite ? 1 : 0;
  __syncthreads();
  for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
    if (tid < stride) {
      if (shared_local[tid + stride] > shared_local[tid]) {
        shared_local[tid] = shared_local[tid + stride];
      }
      shared_finite[tid] = shared_finite[tid] & shared_finite[tid + stride];
    }
    __syncthreads();
  }
  if (tid == 0) {
    const bool all_finite = shared_finite[0] != 0;
    metric[b] = all_finite ? shared_local[0]
                           : std::numeric_limits<double>::infinity();
    finite_mask[b] = all_finite;
  }
}

}  // namespace

void apply_block_operator_into_cuda(
    const torch::Tensor& state,
    const torch::Tensor& diag_blocks,
    const torch::Tensor& lower_blocks,
    const torch::Tensor& upper_blocks,
    torch::Tensor& result) {
  const int64_t batch = state.size(0);
  const int64_t nodes = state.size(1);
  const int64_t species = state.size(2);
  const int threads = 256;
  const int64_t total = batch * nodes * species;
  const int blocks = static_cast<int>((total + threads - 1) / threads);
  const auto stream = at::cuda::getCurrentCUDAStream();
  CUECHEM_DISPATCH_FP64(state.scalar_type(), "apply_block_operator_cuda", [&] {
    apply_block_operator_kernel<scalar_t><<<blocks, threads, 0, stream>>>(
        state.data_ptr<scalar_t>(),
        diag_blocks.data_ptr<scalar_t>(),
        lower_blocks.data_ptr<scalar_t>(),
        upper_blocks.data_ptr<scalar_t>(),
        result.data_ptr<scalar_t>(),
        batch,
        nodes,
        species);
  });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

torch::Tensor apply_block_operator_cuda(
    torch::Tensor state,
    torch::Tensor diag_blocks,
    torch::Tensor lower_blocks,
    torch::Tensor upper_blocks) {
  TORCH_CHECK(state.size(2) <= kMaxSpecies, "fused block operator supports at most 16 species");
  auto result = torch::empty_like(state);
  apply_block_operator_into_cuda(
      state, diag_blocks, lower_blocks, upper_blocks, result);
  return result;
}

void coupled_predict_into_cuda(
    const torch::Tensor& prev,
    const torch::Tensor& prev_diff,
    const torch::Tensor& source_blocks,
    const torch::Tensor& prev_chem,
    const torch::Tensor& dt,
    const torch::Tensor& active_mask,
    torch::Tensor& est) {
  const int64_t nodes = prev.size(1);
  const int64_t species = prev.size(2);
  const int64_t total = prev.numel();
  const int threads = 256;
  const int blocks = static_cast<int>((total + threads - 1) / threads);
  const auto stream = at::cuda::getCurrentCUDAStream();
  CUECHEM_DISPATCH_FP64(prev.scalar_type(), "coupled_predict_cuda", [&] {
    coupled_predict_kernel<scalar_t><<<blocks, threads, 0, stream>>>(
        prev.data_ptr<scalar_t>(),
        prev_diff.data_ptr<scalar_t>(),
        source_blocks.data_ptr<scalar_t>(),
        prev_chem.data_ptr<scalar_t>(),
        dt.data_ptr<scalar_t>(),
        active_mask.data_ptr<bool>(),
        est.data_ptr<scalar_t>(),
        total,
        nodes,
        species);
  });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

torch::Tensor coupled_predict_cuda(
    torch::Tensor prev,
    torch::Tensor prev_diff,
    torch::Tensor source_blocks,
    torch::Tensor prev_chem,
    torch::Tensor dt,
    torch::Tensor active_mask) {
  auto est = torch::empty_like(prev);
  coupled_predict_into_cuda(
      prev, prev_diff, source_blocks, prev_chem, dt, active_mask, est);
  return est;
}

void coupled_system_into_cuda(
    const torch::Tensor& prev,
    const torch::Tensor& est,
    const torch::Tensor& prev_diff,
    const torch::Tensor& source_blocks,
    const torch::Tensor& prev_chem,
    const torch::Tensor& est_chem,
    const torch::Tensor& chem_jac,
    const torch::Tensor& diag_blocks,
    const torch::Tensor& lower_blocks,
    const torch::Tensor& upper_blocks,
    const torch::Tensor& dt,
    torch::Tensor& lhs_diag,
    torch::Tensor& lhs_lower,
    torch::Tensor& lhs_upper,
    torch::Tensor& residual,
    torch::Tensor& finite_flags,
    bool store_offdiag,
    bool backward_euler) {
  const int64_t batch = est.size(0);
  const int64_t nodes = est.size(1);
  const int64_t species = est.size(2);
  const int threads = 256;
  const int64_t total = batch * nodes * species * species;
  const int blocks = static_cast<int>((total + threads - 1) / threads);
  const auto stream = at::cuda::getCurrentCUDAStream();
  CUECHEM_DISPATCH_FP64(est.scalar_type(), "coupled_system_cuda", [&] {
    coupled_system_kernel<scalar_t><<<blocks, threads, 0, stream>>>(
        prev.data_ptr<scalar_t>(),
        est.data_ptr<scalar_t>(),
        prev_diff.data_ptr<scalar_t>(),
        source_blocks.data_ptr<scalar_t>(),
        prev_chem.data_ptr<scalar_t>(),
        est_chem.data_ptr<scalar_t>(),
        chem_jac.data_ptr<scalar_t>(),
        diag_blocks.data_ptr<scalar_t>(),
        lower_blocks.data_ptr<scalar_t>(),
        upper_blocks.data_ptr<scalar_t>(),
        dt.data_ptr<scalar_t>(),
        lhs_diag.data_ptr<scalar_t>(),
        lhs_lower.data_ptr<scalar_t>(),
        lhs_upper.data_ptr<scalar_t>(),
        residual.data_ptr<scalar_t>(),
        finite_flags.data_ptr<int32_t>(),
        store_offdiag,
        backward_euler,
        batch,
        nodes,
        species);
  });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

bool coupled_offdiag_store_once(const torch::Tensor& lower_blocks) {
  return 2 * lower_blocks.nbytes() > static_cast<size_t>(
      at::cuda::getCurrentDeviceProperties()->l2CacheSize);
}

std::vector<torch::Tensor> coupled_system_cuda(
    torch::Tensor prev,
    torch::Tensor est,
    torch::Tensor prev_diff,
    torch::Tensor source_blocks,
    torch::Tensor prev_chem,
    torch::Tensor est_chem,
    torch::Tensor chem_jac,
    torch::Tensor diag_blocks,
    torch::Tensor lower_blocks,
    torch::Tensor upper_blocks,
    torch::Tensor dt,
    torch::Tensor lhs_lower,
    torch::Tensor lhs_upper,
    bool store_offdiag,
    bool backward_euler) {
  auto lhs_diag = torch::empty_like(diag_blocks);
  auto residual = torch::empty_like(est);
  const int64_t batch = est.size(0);
  auto finite_flags = torch::ones(
      {batch},
      torch::TensorOptions().dtype(torch::kInt32).device(est.device()));
  coupled_system_into_cuda(
      prev,
      est,
      prev_diff,
      source_blocks,
      prev_chem,
      est_chem,
      chem_jac,
      diag_blocks,
      lower_blocks,
      upper_blocks,
      dt,
      lhs_diag,
      lhs_lower,
      lhs_upper,
      residual,
      finite_flags,
      store_offdiag,
      backward_euler);
  return {lhs_diag, lhs_lower, lhs_upper, residual, finite_flags};
}

void neutralize_coupled_system_cuda(
    std::vector<torch::Tensor>& system,
    torch::Tensor solve_mask) {
  auto& lhs_diag = system[0];
  const int64_t batch = lhs_diag.size(0);
  const int64_t nodes = lhs_diag.size(1);
  const int64_t species = lhs_diag.size(2);
  const int threads = 256;
  const int blocks = static_cast<int>(batch);
  const auto stream = at::cuda::getCurrentCUDAStream();
  CUECHEM_DISPATCH_FP64(
      lhs_diag.scalar_type(), "neutralize_coupled_system_cuda", [&] {
    neutralize_coupled_system_kernel<scalar_t><<<blocks, threads, 0, stream>>>(
        solve_mask.data_ptr<bool>(),
        system[0].data_ptr<scalar_t>(),
        system[1].data_ptr<scalar_t>(),
        system[2].data_ptr<scalar_t>(),
        system[3].data_ptr<scalar_t>(),
        batch,
        nodes,
        species);
  });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void coupled_update_into_cuda(
    torch::Tensor& est,
    const torch::Tensor& delta,
    const torch::Tensor& prev,
    const torch::Tensor& active_mask,
    double rtol,
    double atol,
    torch::Tensor& metric,
    torch::Tensor& finite_mask) {
  const int64_t batch = est.size(0);
  const int64_t nodes = est.size(1);
  const int64_t species = est.size(2);
  const int threads = kCoupledUpdateThreads;
  const int blocks = static_cast<int>(batch);
  const auto stream = at::cuda::getCurrentCUDAStream();
  CUECHEM_DISPATCH_FP64(est.scalar_type(), "coupled_update_cuda", [&] {
    coupled_update_kernel<scalar_t><<<blocks, threads, 0, stream>>>(
        est.data_ptr<scalar_t>(),
        delta.data_ptr<scalar_t>(),
        prev.data_ptr<scalar_t>(),
        active_mask.data_ptr<bool>(),
        rtol,
        atol,
        metric.data_ptr<double>(),
        finite_mask.data_ptr<bool>(),
        batch,
        nodes,
        species);
  });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

std::vector<torch::Tensor> coupled_update_cuda(
    torch::Tensor est,
    torch::Tensor delta,
    torch::Tensor prev,
    torch::Tensor active_mask,
    double rtol,
    double atol) {
  const int64_t batch = est.size(0);
  auto metric = torch::empty({batch}, torch::TensorOptions().dtype(torch::kFloat64).device(est.device()));
  auto finite_mask = torch::empty(
      {batch}, torch::TensorOptions().dtype(torch::kBool).device(est.device()));
  coupled_update_into_cuda(
      est,
      delta,
      prev,
      active_mask,
      rtol,
      atol,
      metric,
      finite_mask);
  return {metric, finite_mask};
}

}  // namespace cuechem::cuda
