// Speculative prefix of the fused coupled step without host syncs.
// Kernels, inputs and launch order must match coupled_fused.cu's prefix so
// accepted intervals stay bitwise identical to it.
#include "newton_trims.cuh"

#include "block_tridiagonal.cuh"
#include "coupled.cuh"
#include "mass_action.cuh"

namespace cuechem::cuda {
namespace {

constexpr int kNewtonTrimLaneThreads = 128;

template <typename in_t, typename out_t>
__global__ void newton_trim_prologue_kernel(
    const bool* __restrict__ active_mask,
    const bool* __restrict__ failed_mask,
    const in_t* __restrict__ dt,
    int64_t dt_stride,
    bool* __restrict__ effective_active,
    out_t* __restrict__ active_dt,
    int64_t batch) {
  const int64_t b = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (b >= batch) {
    return;
  }
  const bool active = active_mask[b] && !failed_mask[b];
  effective_active[b] = active;
  active_dt[b] = active ? static_cast<out_t>(dt[b * dt_stride]) : out_t(0);
}

// Zeroes the mass-action source and Jacobian accumulators in one launch.
template <typename scalar_t>
__global__ void newton_trim_zero_two_kernel(
    scalar_t* __restrict__ first,
    int64_t first_count,
    scalar_t* __restrict__ second,
    int64_t second_count) {
  const int64_t linear = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (linear < first_count) {
    first[linear] = scalar_t(0);
  } else if (linear < first_count + second_count) {
    second[linear - first_count] = scalar_t(0);
  }
}

// Block-wide AND, returned to every thread; blockDim.x must be a power of two.
__device__ bool newton_trim_block_all(int* shared_flags, bool value) {
  const int tid = threadIdx.x;
  shared_flags[tid] = value ? 1 : 0;
  __syncthreads();
  for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
    if (tid < stride) {
      shared_flags[tid] = shared_flags[tid] & shared_flags[tid + stride];
    }
    __syncthreads();
  }
  return shared_flags[0] != 0;
}

// After the predictor, one block per lane: a nonfinite predictor resets est to
// prev and marks the lane nonfinite; finite_flags is the first system's input.
template <typename scalar_t>
__global__ void newton_trim_predictor_masks_kernel(
    const bool* __restrict__ effective_active,
    const scalar_t* __restrict__ prev,
    scalar_t* __restrict__ est,
    bool* __restrict__ nonfinite_mask,
    bool* __restrict__ unresolved_mask,
    bool* __restrict__ accepted_mask,
    int32_t* __restrict__ finite_flags,
    int64_t batch,
    int64_t lane_elements) {
  const int64_t b = blockIdx.x;
  if (b >= batch) {
    return;
  }
  __shared__ int shared_flags[kNewtonTrimLaneThreads];
  const int64_t base = b * lane_elements;
  bool finite = true;
  for (int64_t offset = threadIdx.x; offset < lane_elements;
       offset += blockDim.x) {
    finite = finite && isfinite(static_cast<double>(est[base + offset]));
  }
  const bool predictor_finite = newton_trim_block_all(shared_flags, finite);
  if (!predictor_finite) {
    for (int64_t offset = threadIdx.x; offset < lane_elements;
         offset += blockDim.x) {
      est[base + offset] = prev[base + offset];
    }
  }
  if (threadIdx.x == 0) {
    const bool active = effective_active[b];
    nonfinite_mask[b] = active && !predictor_finite;
    unresolved_mask[b] = active && predictor_finite;
    accepted_mask[b] = false;
    finite_flags[b] = 1;
  }
}

// After coupled_system: flags nonfinite systems and selects the lanes to solve.
__global__ void newton_trim_system_masks_kernel(
    const int32_t* __restrict__ finite_flags,
    const bool* __restrict__ unresolved_mask,
    bool* __restrict__ nonfinite_mask,
    bool* __restrict__ solve_mask,
    int64_t batch) {
  const int64_t b = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (b >= batch) {
    return;
  }
  const bool system_finite = finite_flags[b] != 0;
  const bool unresolved = unresolved_mask[b];
  nonfinite_mask[b] = nonfinite_mask[b] || (unresolved && !system_finite);
  solve_mask[b] = unresolved && system_finite;
}

// After coupled_update: finite lanes converge on metric <= 1 when
// check_convergence; finite_flags is reset as the next system's input.
__global__ void newton_trim_update_masks_kernel(
    const bool* __restrict__ solve_mask,
    const bool* __restrict__ candidate_finite_mask,
    const double* __restrict__ metric,
    bool check_convergence,
    bool* __restrict__ nonfinite_mask,
    bool* __restrict__ accepted_mask,
    bool* __restrict__ unresolved_mask,
    int32_t* __restrict__ finite_flags,
    int64_t batch) {
  const int64_t b = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (b >= batch) {
    return;
  }
  const bool solve = solve_mask[b];
  const bool candidate_finite = candidate_finite_mask[b];
  nonfinite_mask[b] = nonfinite_mask[b] || (solve && !candidate_finite);
  const bool update = solve && candidate_finite;
  const bool converged_now = check_convergence && update && (metric[b] <= 1.0);
  accepted_mask[b] = accepted_mask[b] || converged_now;
  unresolved_mask[b] = update && !converged_now;
  finite_flags[b] = 1;
}

// One block per lane: rejects nonfinite outputs, sets pending_flag if the lane
// is not accepted and writes next_state = where(accepted, output, state_in).
template <typename scalar_t>
__global__ void newton_trim_epilogue_kernel(
    const scalar_t* __restrict__ output,
    const scalar_t* __restrict__ state_in,
    bool* __restrict__ accepted_mask,
    bool* __restrict__ nonfinite_mask,
    int32_t* __restrict__ pending_flag,
    scalar_t* __restrict__ next_state,
    int64_t batch,
    int64_t lane_elements) {
  const int64_t b = blockIdx.x;
  if (b >= batch) {
    return;
  }
  __shared__ int shared_flags[kNewtonTrimLaneThreads];
  __shared__ int shared_accepted;
  const int64_t base = b * lane_elements;
  bool finite = true;
  for (int64_t offset = threadIdx.x; offset < lane_elements;
       offset += blockDim.x) {
    finite = finite && isfinite(static_cast<double>(output[base + offset]));
  }
  const bool output_finite = newton_trim_block_all(shared_flags, finite);
  if (threadIdx.x == 0) {
    const bool converged = accepted_mask[b];
    nonfinite_mask[b] = nonfinite_mask[b] || (converged && !output_finite);
    const bool accepted = converged && output_finite;
    accepted_mask[b] = accepted;
    shared_accepted = accepted ? 1 : 0;
    if (!accepted) {
      atomicOr(pending_flag, 1);
    }
  }
  __syncthreads();
  const bool accepted = shared_accepted != 0;
  for (int64_t offset = threadIdx.x; offset < lane_elements;
       offset += blockDim.x) {
    next_state[base + offset] =
        accepted ? output[base + offset] : state_in[base + offset];
  }
}

// mass_action_source_jacobian_ranges_cuda into preallocated source and jac;
// an undefined `jac` computes the source only.
void newton_trim_mass_action_cuda(
    const NewtonWorkspaceCuda& ws,
    const torch::Tensor& conc,
    double concentration_floor,
    torch::Tensor& source,
    torch::Tensor& jac) {
  const auto stream = at::cuda::getCurrentCUDAStream();
  const int threads = 256;
  const int64_t jac_count = jac.defined() ? jac.numel() : 0;
  const int64_t total = source.numel() + jac_count;
  const int blocks = static_cast<int>((total + threads - 1) / threads);
  CUECHEM_DISPATCH_FP64(conc.scalar_type(), "newton_trim_zero_two", [&] {
    newton_trim_zero_two_kernel<scalar_t><<<blocks, threads, 0, stream>>>(
        source.data_ptr<scalar_t>(),
        source.numel(),
        jac.defined() ? jac.data_ptr<scalar_t>() : nullptr,
        jac_count);
  });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  mass_action_source_jacobian_ranges_launch_cuda(
      conc,
      ws.event_case,
      ws.event_param_row,
      ws.edge_state,
      ws.edge_stoich,
      ws.edge_order,
      ws.mass_action_params,
      ws.all_ma_events,
      ws.reactant_edge_start,
      ws.reactant_edges,
      ws.product_edge_start,
      ws.product_edges,
      concentration_floor,
      source,
      jac);
}

struct LaneLaunch {
  cudaStream_t stream;
  int64_t batch;
  int64_t lane_elements;  // N * S scalars per lane
  int lane_blocks;        // ceil(batch / kNewtonTrimLaneThreads)
};

// Operator and chemistry at `prev`, the predictor ws.est and the lane masks.
void trimmed_prefix_prologue(
    NewtonWorkspaceCuda& ws,
    const torch::Tensor& prev,
    const torch::Tensor& dt_step,
    const torch::Tensor& active_mask,
    const torch::Tensor& failed_case_mask,
    const DiffusionScaffoldCuda& scaffold,
    const SparseCvInputs& in,
    StatsCounters& stats,
    const LaneLaunch& launch) {
  const int64_t dt_stride = dt_step.numel() == 1 ? 0 : 1;
  CUECHEM_DISPATCH_FP64(
      prev.scalar_type(), "newton_trim_prologue", [&] {
    newton_trim_prologue_kernel<scalar_t, scalar_t>
        <<<launch.lane_blocks, kNewtonTrimLaneThreads, 0, launch.stream>>>(
            active_mask.data_ptr<bool>(),
            failed_case_mask.data_ptr<bool>(),
            dt_step.data_ptr<scalar_t>(),
            dt_stride,
            ws.effective_active.data_ptr<bool>(),
            ws.active_dt.data_ptr<scalar_t>(),
            launch.batch);
  });
  C10_CUDA_KERNEL_LAUNCH_CHECK();

  apply_block_operator_into_cuda(
      prev,
      scaffold.diag_blocks,
      scaffold.lower_blocks,
      scaffold.upper_blocks,
      ws.prev_diff);
  torch::Tensor no_jac;  // the start-of-step Jacobian is never read
  newton_trim_mass_action_cuda(
      ws,
      prev,
      in.concentration_floor,
      ws.prev_chem,
      no_jac);
  stats[kReactionCalls] += 1;
  coupled_predict_into_cuda(
      prev,
      ws.prev_diff,
      scaffold.source_blocks,
      ws.prev_chem,
      ws.active_dt,
      ws.effective_active,
      ws.est);
  CUECHEM_DISPATCH_FP64(
      prev.scalar_type(), "newton_trim_predictor_masks", [&] {
    newton_trim_predictor_masks_kernel<scalar_t>
        <<<static_cast<int>(launch.batch), kNewtonTrimLaneThreads, 0,
           launch.stream>>>(
            ws.effective_active.data_ptr<bool>(),
            prev.data_ptr<scalar_t>(),
            ws.est.data_ptr<scalar_t>(),
            ws.nonfinite_mask.data_ptr<bool>(),
            ws.unresolved_mask.data_ptr<bool>(),
            ws.accepted_mask.data_ptr<bool>(),
            ws.finite_flags.data_ptr<int32_t>(),
            launch.batch,
            launch.lane_elements);
  });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void trimmed_prefix_iteration(
    NewtonWorkspaceCuda& ws,
    std::vector<torch::Tensor>& system,
    const torch::Tensor& prev,
    int64_t iter,
    bool store_offdiag,
    const DiffusionScaffoldCuda& scaffold,
    const SparseCvInputs& in,
    StatsCounters& stats,
    const LaneLaunch& launch) {
  newton_trim_mass_action_cuda(
      ws,
      ws.est,
      in.concentration_floor,
      ws.est_chem,
      ws.est_jac);
  stats[kReactionCalls] += 1;
  coupled_system_into_cuda(
      prev,
      ws.est,
      ws.prev_diff,
      scaffold.source_blocks,
      ws.prev_chem,
      ws.est_chem,
      ws.est_jac,
      scaffold.diag_blocks,
      scaffold.lower_blocks,
      scaffold.upper_blocks,
      ws.active_dt,
      ws.lhs_diag,
      ws.lhs_lower,
      ws.lhs_upper,
      ws.residual,
      ws.finite_flags,
      store_offdiag);
  newton_trim_system_masks_kernel
      <<<launch.lane_blocks, kNewtonTrimLaneThreads, 0, launch.stream>>>(
          ws.finite_flags.data_ptr<int32_t>(),
          ws.unresolved_mask.data_ptr<bool>(),
          ws.nonfinite_mask.data_ptr<bool>(),
          ws.solve_mask.data_ptr<bool>(),
          launch.batch);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  neutralize_coupled_system_cuda(system, ws.solve_mask);
  block_tridiagonal_solve_dispatch_cuda(
      ws.lhs_diag,
      ws.lhs_lower,
      ws.lhs_upper,
      ws.residual,
      ws.delta,
      ws.rhs_tilde,
      ws.upper_factor,
      ws.spike_w,
      ws.partitioned_route);
  stats[kLinearSystems] += ws.dense_system_count;
  stats[kBlockSolveCalls] += 1;
  coupled_update_into_cuda(
      ws.est,
      ws.delta,
      prev,
      ws.solve_mask,
      in.coupled_newton_rtol,
      in.coupled_newton_atol,
      ws.metric,
      ws.candidate_finite);
  newton_trim_update_masks_kernel
      <<<launch.lane_blocks, kNewtonTrimLaneThreads, 0, launch.stream>>>(
          ws.solve_mask.data_ptr<bool>(),
          ws.candidate_finite.data_ptr<bool>(),
          ws.metric.data_ptr<double>(),
          iter + 1 >= in.coupled_newton_min_iters,
          ws.nonfinite_mask.data_ptr<bool>(),
          ws.accepted_mask.data_ptr<bool>(),
          ws.unresolved_mask.data_ptr<bool>(),
          ws.finite_flags.data_ptr<int32_t>(),
          launch.batch);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// Writes to the state slot that is not `state_in`, so they never alias.
torch::Tensor trimmed_prefix_epilogue(
    NewtonWorkspaceCuda& ws,
    const torch::Tensor& state_in,
    const LaneLaunch& launch) {
  torch::Tensor output = ws.est;
  torch::Tensor& next_state = state_in.is_same(ws.state_slots[0])
      ? ws.state_slots[1]
      : ws.state_slots[0];
  CUECHEM_DISPATCH_FP64(
      state_in.scalar_type(), "newton_trim_epilogue", [&] {
    newton_trim_epilogue_kernel<scalar_t>
        <<<static_cast<int>(launch.batch), kNewtonTrimLaneThreads, 0,
           launch.stream>>>(
            output.data_ptr<scalar_t>(),
            state_in.data_ptr<scalar_t>(),
            ws.accepted_mask.data_ptr<bool>(),
            ws.nonfinite_mask.data_ptr<bool>(),
            ws.pending_flag.data_ptr<int32_t>(),
            next_state.data_ptr<scalar_t>(),
            launch.batch,
            launch.lane_elements);
  });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return next_state;
}

}  // namespace

NewtonWorkspaceCuda build_newton_workspace_cuda(
    const DiffusionScaffoldCuda& scaffold,
    const SparseCvInputs& in) {
  const torch::Tensor& state0 = in.state0;
  const torch::Tensor& diag_blocks = scaffold.diag_blocks;
  NewtonWorkspaceCuda ws;
  TORCH_CHECK(state0.dim() == 3 && state0.size(2) <= kMaxSpecies,
      "fused Newton workspace expects [B, N, S] with S <= 16");
  TORCH_CHECK(in.all_ma_events.numel() > 0,
      "Newton workspace requires mass-action events");
  ws.batch = state0.size(0);
  ws.nodes = state0.size(1);
  ws.species = state0.size(2);
  const auto compute_dtype = state0.scalar_type();
  const auto compute_options = state0.options().dtype(compute_dtype);
  const auto bool_options = state0.options().dtype(torch::kBool);
  const auto int_options = state0.options().dtype(torch::kInt32);

  ws.event_case = in.event_case.contiguous();
  ws.event_param_row = in.event_param_row.contiguous();
  ws.edge_state = in.edge_state.contiguous();
  ws.edge_stoich = in.edge_stoich.contiguous();
  ws.edge_order = in.edge_order.contiguous();
  ws.mass_action_params = in.mass_action_params.contiguous();
  ws.all_ma_events = in.all_ma_events.contiguous();
  ws.reactant_edge_start = in.fused_reactant_edge_start.contiguous();
  ws.reactant_edges = in.fused_reactant_edges.contiguous();
  ws.product_edge_start = in.fused_product_edge_start.contiguous();
  ws.product_edges = in.fused_product_edges.contiguous();
  for (const auto& named : std::vector<std::pair<const char*, torch::Tensor>>{
           {"event_case", ws.event_case},
           {"event_param_row", ws.event_param_row},
           {"edge_state", ws.edge_state},
           {"edge_stoich", ws.edge_stoich},
           {"edge_order", ws.edge_order},
           {"mass_action_params", ws.mass_action_params},
           {"all_ma_events", ws.all_ma_events},
           {"fused_reactant_edge_start", ws.reactant_edge_start},
           {"fused_reactant_edges", ws.reactant_edges},
           {"fused_product_edge_start", ws.product_edge_start},
           {"fused_product_edges", ws.product_edges},
       }) {
    TORCH_CHECK(named.second.is_cuda(), named.first, " must be a CUDA tensor");
    TORCH_CHECK(named.second.is_contiguous(), named.first, " must be contiguous");
  }
  TORCH_CHECK(
      ws.edge_stoich.scalar_type() == compute_dtype &&
          ws.edge_order.scalar_type() == compute_dtype &&
          ws.mass_action_params.scalar_type() == compute_dtype,
      "Newton workspace dtype mismatch");
  TORCH_CHECK(
      ws.reactant_edge_start.numel() == ws.event_case.numel() + 1 &&
          ws.product_edge_start.numel() == ws.event_case.numel() + 1,
      "Newton workspace edge-range shape mismatch");

  ws.effective_active = torch::empty({ws.batch}, bool_options);
  ws.active_dt = torch::empty({ws.batch}, compute_options);
  ws.prev_diff = torch::empty(state0.sizes(), compute_options);
  ws.prev_chem = torch::empty(state0.sizes(), compute_options);
  ws.est = torch::empty(state0.sizes(), compute_options);
  ws.est_chem = torch::empty(state0.sizes(), compute_options);
  ws.est_jac = torch::empty(diag_blocks.sizes(), compute_options);
  ws.lhs_diag = torch::empty(diag_blocks.sizes(), compute_options);
  ws.lhs_lower = torch::empty(scaffold.lower_blocks.sizes(), compute_options);
  ws.lhs_upper = torch::empty(scaffold.upper_blocks.sizes(), compute_options);
  ws.residual = torch::empty(state0.sizes(), compute_options);
  ws.finite_flags = torch::empty({ws.batch}, int_options);
  ws.delta = torch::empty(state0.sizes(), compute_options);
  ws.rhs_tilde = torch::empty(state0.sizes(), compute_options);
  ws.upper_factor = torch::empty(scaffold.upper_blocks.sizes(), compute_options);
  ws.partitioned_route =
      block_tridiagonal_partitioned_route(ws.species, ws.batch, ws.nodes);
  if (ws.partitioned_route) {
    ws.spike_w = torch::empty(diag_blocks.sizes(), compute_options);
  }
  ws.dense_system_count = block_tridiagonal_dense_system_count(ws.lhs_diag);
  ws.metric = torch::empty({ws.batch}, state0.options().dtype(torch::kFloat64));
  ws.candidate_finite = torch::empty({ws.batch}, bool_options);
  ws.nonfinite_mask = torch::empty({ws.batch}, bool_options);
  ws.unresolved_mask = torch::empty({ws.batch}, bool_options);
  ws.solve_mask = torch::empty({ws.batch}, bool_options);
  ws.accepted_mask = torch::empty({ws.batch}, bool_options);
  ws.state_slots[0] = torch::empty_like(state0);
  ws.state_slots[1] = torch::empty_like(state0);
  ws.checkpoint = torch::empty_like(state0);
  ws.pending_flag = torch::zeros({1}, int_options);
  ws.valid = true;
  return ws;
}

torch::Tensor speculative_prefix_trimmed_cuda(
    NewtonWorkspaceCuda& ws,
    const torch::Tensor& state_in,
    const torch::Tensor& dt_step,
    const torch::Tensor& active_mask,
    const torch::Tensor& failed_case_mask,
    const DiffusionScaffoldCuda& scaffold,
    const SparseCvInputs& in,
    StatsCounters& stats) {
  const int64_t newton_min_iters = in.coupled_newton_min_iters;
  TORCH_CHECK(ws.valid, "Newton workspace is not built");
  TORCH_CHECK(
      state_in.is_contiguous() && dt_step.is_contiguous() &&
          active_mask.is_contiguous() && failed_case_mask.is_contiguous(),
      "trimmed prefix expects contiguous inputs");
  TORCH_CHECK(
      dt_step.numel() == ws.batch || dt_step.numel() == 1,
      "trimmed prefix expects dt with shape [B] or [1]");
  TORCH_CHECK(
      state_in.scalar_type() == dt_step.scalar_type() &&
          state_in.sizes() == ws.state_slots[0].sizes() &&
          state_in.scalar_type() == ws.est.scalar_type(),
      "trimmed prefix dtype/shape mismatch with its workspace");
  TORCH_CHECK(newton_min_iters >= 1, "newton_min_iters must be >= 1");
  const LaneLaunch launch{
      at::cuda::getCurrentCUDAStream(),
      ws.batch,
      ws.nodes * ws.species,
      static_cast<int>(
          (ws.batch + kNewtonTrimLaneThreads - 1) / kNewtonTrimLaneThreads),
  };

  trimmed_prefix_prologue(
      ws, state_in, dt_step, active_mask, failed_case_mask, scaffold, in,
      stats, launch);
  std::vector<torch::Tensor> system{
      ws.lhs_diag, ws.lhs_lower, ws.lhs_upper, ws.residual, ws.finite_flags};
  const bool offdiag_store_once = coupled_offdiag_store_once(ws.lhs_lower);
  for (int64_t iter = 0; iter < newton_min_iters; ++iter) {
    trimmed_prefix_iteration(
        ws, system, state_in, iter, iter == 0 || !offdiag_store_once,
        scaffold, in, stats, launch);
  }
  stats[kFusedCoupledSteps] += 1;
  stats[kNewtonIterations] += newton_min_iters;
  stats[kNewtonIterationsMax] =
      std::max(stats[kNewtonIterationsMax], newton_min_iters);

  torch::Tensor next_state = trimmed_prefix_epilogue(ws, state_in, launch);
  // Counted as all accepted, like speculative_attempt; a replay restores them.
  stats[kNewtonConvergedSteps] += 1;
  stats[kAttemptedCaseSteps] += ws.batch;
  stats[kAcceptedCaseSteps] += ws.batch;
  return next_state;
}

}  // namespace cuechem::cuda
