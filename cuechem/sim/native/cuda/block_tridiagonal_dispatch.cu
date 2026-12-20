// Block-tridiagonal route selection and the checked / counted solve wrappers.
#include "block_tridiagonal.cuh"

namespace cuechem::cuda {
namespace {

// Below this batch the serial S = 2 sweep beats the two-lane cooperative one.
constexpr int64_t kCooperativeS2MinBatch = 20;
// Small blocks spread the latency-bound S = 1 / 2 serial sweeps over more SMs.
constexpr int kSerialFixedThreads = 32;
constexpr int kSerialThreads = 128;

}  // namespace

void block_tridiagonal_solve_dispatch_cuda(
    const torch::Tensor& diag,
    const torch::Tensor& lower,
    const torch::Tensor& upper,
    const torch::Tensor& rhs,
    torch::Tensor& result,
    torch::Tensor& rhs_tilde,
    torch::Tensor& upper_factor,
    torch::Tensor& spike_w,
    bool partitioned_route) {
  const int64_t batch = diag.size(0);
  const int64_t nodes = diag.size(1);
  const int64_t species = diag.size(2);
  CUECHEM_DISPATCH_FP64(diag.scalar_type(), "block_tridiagonal_solve_cuda", [&] {
    const scalar_t* diag_ptr = diag.data_ptr<scalar_t>();
    const scalar_t* lower_ptr = lower.data_ptr<scalar_t>();
    const scalar_t* upper_ptr = upper.data_ptr<scalar_t>();
    const scalar_t* rhs_ptr = rhs.data_ptr<scalar_t>();
    scalar_t* result_ptr = result.data_ptr<scalar_t>();
    scalar_t* upper_factor_ptr = upper_factor.data_ptr<scalar_t>();
    if (partitioned_route) {
      launch_block_tridiagonal_solve_partitioned_species_kernel<scalar_t>(
          diag_ptr, lower_ptr, upper_ptr, rhs_ptr, result_ptr,
          spike_w.data_ptr<scalar_t>(), upper_factor_ptr,
          batch, nodes, species);
      return;
    }
    scalar_t* rhs_tilde_ptr = rhs_tilde.data_ptr<scalar_t>();
    if (species == 1) {
      launch_block_tridiagonal_solve_kernel<scalar_t, 1, 1>(
          diag_ptr, lower_ptr, upper_ptr, rhs_ptr, result_ptr, rhs_tilde_ptr,
          upper_factor_ptr, batch, nodes, species, kSerialFixedThreads);
    } else if (species == 2 && batch < kCooperativeS2MinBatch) {
      launch_block_tridiagonal_solve_kernel<scalar_t, 2, 2>(
          diag_ptr, lower_ptr, upper_ptr, rhs_ptr, result_ptr, rhs_tilde_ptr,
          upper_factor_ptr, batch, nodes, species, kSerialFixedThreads);
    } else if (species <= 8) {
      launch_block_tridiagonal_solve_cooperative_species_kernel<scalar_t>(
          diag_ptr, lower_ptr, upper_ptr, rhs_ptr, result_ptr, rhs_tilde_ptr,
          upper_factor_ptr, batch, nodes, species);
    } else {
      launch_block_tridiagonal_solve_kernel<scalar_t, 16>(
          diag_ptr, lower_ptr, upper_ptr, rhs_ptr, result_ptr, rhs_tilde_ptr,
          upper_factor_ptr, batch, nodes, species, kSerialThreads);
    }
  });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

torch::Tensor block_tridiagonal_solve_cuda(
    torch::Tensor diag,
    torch::Tensor lower,
    torch::Tensor upper,
    torch::Tensor rhs) {
  TORCH_CHECK(diag.is_cuda(), "diag must be a CUDA tensor");
  TORCH_CHECK(lower.is_cuda(), "lower must be a CUDA tensor");
  TORCH_CHECK(upper.is_cuda(), "upper must be a CUDA tensor");
  TORCH_CHECK(rhs.is_cuda(), "rhs must be a CUDA tensor");
  TORCH_CHECK(diag.is_contiguous(), "diag must be contiguous");
  TORCH_CHECK(lower.is_contiguous(), "lower must be contiguous");
  TORCH_CHECK(upper.is_contiguous(), "upper must be contiguous");
  TORCH_CHECK(rhs.is_contiguous(), "rhs must be contiguous");
  TORCH_CHECK(diag.dim() == 4, "diag must have shape [B, N, S, S]");
  TORCH_CHECK(lower.dim() == 4, "lower must have shape [B, N-1, S, S]");
  TORCH_CHECK(upper.dim() == 4, "upper must have shape [B, N-1, S, S]");
  TORCH_CHECK(rhs.dim() == 3, "rhs must have shape [B, N, S]");
  TORCH_CHECK(diag.scalar_type() == rhs.scalar_type(), "diag/rhs dtype mismatch");
  TORCH_CHECK(diag.scalar_type() == lower.scalar_type(), "diag/lower dtype mismatch");
  TORCH_CHECK(diag.scalar_type() == upper.scalar_type(), "diag/upper dtype mismatch");

  const int64_t batch = diag.size(0);
  const int64_t nodes = diag.size(1);
  const int64_t species = diag.size(2);
  TORCH_CHECK(nodes >= 1, "node count must be positive");
  TORCH_CHECK(species >= 1, "species count must be positive");
  TORCH_CHECK(species <= kMaxSpecies, "native CUDA block solver supports at most 16 species");
  TORCH_CHECK(diag.size(3) == species, "diag blocks must be square");
  TORCH_CHECK(lower.size(0) == batch, "lower batch mismatch");
  TORCH_CHECK(upper.size(0) == batch, "upper batch mismatch");
  TORCH_CHECK(lower.size(1) == nodes - 1, "lower node mismatch");
  TORCH_CHECK(upper.size(1) == nodes - 1, "upper node mismatch");
  TORCH_CHECK(lower.size(2) == species && lower.size(3) == species, "lower shape mismatch");
  TORCH_CHECK(upper.size(2) == species && upper.size(3) == species, "upper shape mismatch");
  TORCH_CHECK(rhs.size(0) == batch && rhs.size(1) == nodes && rhs.size(2) == species, "rhs shape mismatch");

  auto result = torch::empty_like(rhs);
  auto rhs_tilde = torch::empty_like(rhs);
  auto upper_factor = torch::empty_like(upper);

  // The partitioned route needs W-spike scratch; `upper_factor` doubles as its V spike.
  const bool partitioned_route =
      block_tridiagonal_partitioned_route(species, batch, nodes);
  torch::Tensor spike_w;
  if (partitioned_route) {
    spike_w = at::empty({batch, nodes, species, species}, diag.options());
  }
  block_tridiagonal_solve_dispatch_cuda(
      diag,
      lower,
      upper,
      rhs,
      result,
      rhs_tilde,
      upper_factor,
      spike_w,
      partitioned_route);
  return result;
}

int64_t block_tridiagonal_dense_system_count(torch::Tensor diag) {
  const int64_t batch = diag.size(0);
  const int64_t nodes = diag.size(1);
  return batch * (nodes <= 1 ? 1 : (2 * nodes - 1));
}

torch::Tensor block_tridiagonal_solve_counted_cuda(
    torch::Tensor diag,
    torch::Tensor lower,
    torch::Tensor upper,
    torch::Tensor rhs,
    StatsCounters& stats) {
  const int64_t system_count = block_tridiagonal_dense_system_count(diag);
  stats[kLinearSystems] += system_count;
  stats[kBlockSolveCalls] += 1;
  return block_tridiagonal_solve_cuda(
      diag.contiguous(),
      lower.contiguous(),
      upper.contiguous(),
      rhs.contiguous());
}

}  // namespace cuechem::cuda
