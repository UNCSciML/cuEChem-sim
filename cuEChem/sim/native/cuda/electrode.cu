// Electrode boundary of the diffusion operator: Butler-Volmer rate constants, surface maps
// (planned sync-free assembly), surface concentrations, current and the diffusion scaffold.
#include "electrode.cuh"

namespace cuechem::cuda {

using torch::indexing::Slice;

namespace {

torch::Tensor case_scale_cuda(torch::Tensor value, int64_t batch) {
  TORCH_CHECK(value.numel() == batch, "case-scaled tensor must be [B]");
  return value.reshape({batch});
}

// One thread per Butler-Volmer event. Explicit round-to-nearest operations
// retain the order of the former tensor expression without intermediate arrays.
__global__ void interface_coefficients_kernel(
    const double* __restrict__ voltage,
    int64_t voltage_stride,
    const int64_t* __restrict__ events,
    const int64_t* __restrict__ event_case,
    const int64_t* __restrict__ event_param_row,
    const double* __restrict__ params,
    int64_t param_stride,
    const double* __restrict__ temperature,
    double faraday,
    double gas_constant,
    double* __restrict__ kf,
    double* __restrict__ kb,
    double* __restrict__ ne,
    int64_t event_count) {
  const int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index >= event_count) {
    return;
  }
  const int64_t event = events[index];
  const int64_t b = event_case[event];
  const double* p = params + event_param_row[event] * param_stride;
  const double n = p[0], e0 = p[1], k0 = p[2], alpha = p[3];
  const double scale = __ddiv_rn(__dmul_rn(n, faraday), __dmul_rn(gas_constant, temperature[b]));
  const double overpotential = __dsub_rn(voltage[b * voltage_stride], e0);
  const double forward = __dmul_rn(__dmul_rn(-alpha, scale), overpotential);
  const double backward = __dmul_rn(__dmul_rn(__dsub_rn(1.0, alpha), scale), overpotential);
  kf[event] = __dmul_rn(k0, exp(forward));
  kb[event] = __dmul_rn(k0, exp(backward));
  ne[event] = n;
}

// Butler-Volmer {kf, kb, n} per event at `voltage` [B]; zero elsewhere.
std::vector<torch::Tensor> interface_coefficients_cuda(
    const torch::Tensor& voltage,
    const SparseCvInputs& in) {
  const torch::Tensor& bv_interface_events = in.bv_interface_events;
  auto kf = torch::zeros({in.event_case.numel()}, voltage.options());
  auto kb = torch::zeros_like(kf);
  auto ne = torch::zeros_like(kf);
  const int64_t count = bv_interface_events.numel();
  if (count > 0) {
    constexpr int threads = 128;
    interface_coefficients_kernel<<<
        (count + threads - 1) / threads, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
        voltage.data_ptr<double>(), voltage.stride(0), bv_interface_events.data_ptr<int64_t>(),
        in.event_case.data_ptr<int64_t>(), in.event_param_row.data_ptr<int64_t>(),
        in.bv_params.data_ptr<double>(), in.bv_params.stride(0), in.temperature.data_ptr<double>(),
        in.faraday_constant, in.gas_constant, kf.data_ptr<double>(), kb.data_ptr<double>(),
        ne.data_ptr<double>(), count);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  return {kf, kb, ne};
}

// lhs = diag(D * a0) + kf/kb terms, summed per cell in torch index_put_(accumulate) order (from 0,
// event order, call by call) so results stay bitwise; >= 32 terms per call per cell are rejected.

constexpr int64_t kIndexPutWarpSize = 32;

template <typename scalar_t>
__global__ void electrode_boundary_assemble_kernel(
    const scalar_t* __restrict__ diag_a0,
    const int32_t* __restrict__ dest_slot,
    const int32_t* __restrict__ segment_start,
    const int32_t* __restrict__ entry_kind,
    const int64_t* __restrict__ entry_event,
    const scalar_t* __restrict__ kf,
    const scalar_t* __restrict__ kb,
    scalar_t* __restrict__ lhs,
    int64_t total_cells) {
  const int64_t cell =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (cell >= total_cells) {
    return;
  }
  // Untouched cells still add +0.0 onto diag_a0 (-0.0 -> +0.0), as index_put_ into zeros does.
  scalar_t accumulated = scalar_t(0);
  const int32_t slot = dest_slot[cell];
  if (slot >= 0) {
    const int32_t begin = segment_start[slot];
    const int32_t end = segment_start[slot + 1];
    int32_t current_kind = -1;
    scalar_t partial = scalar_t(0);
    for (int32_t entry = begin; entry < end; ++entry) {
      const int32_t kind = entry_kind[entry];
      if (kind != current_kind) {
        if (current_kind >= 0) {
          // Next index_put_ call: fold the previous call's partial sum in.
          accumulated = accumulated + partial;
        }
        current_kind = kind;
        partial = scalar_t(0);
      }
      const int64_t event = entry_event[entry];
      scalar_t value;
      switch (kind) {
        case 0:
          value = -kf[event];
          break;
        case 1:
          value = kb[event];
          break;
        case 2:
          value = kf[event];
          break;
        default:
          value = -kb[event];
          break;
      }
      partial = partial + value;
    }
    accumulated = accumulated + partial;
  }
  lhs[cell] = diag_a0[cell] + accumulated;
}

// Single block: keeps the first nonzero `info` vector, so the deferred check raises
// the error a checked linalg_solve would have raised first.
__global__ void record_first_linalg_failure_kernel(
    const int32_t* __restrict__ info,
    int32_t* __restrict__ first_failure_info,
    int32_t* __restrict__ failure_recorded,
    int64_t count) {
  __shared__ int32_t block_any_failure;
  if (threadIdx.x == 0) {
    block_any_failure = 0;
  }
  __syncthreads();
  // Only this kernel writes the flag, on this stream, so every thread reads
  // the same value and the early return is block-uniform.
  if (failure_recorded[0] != 0) {
    return;
  }
  for (int64_t index = threadIdx.x; index < count; index += blockDim.x) {
    if (info[index] != 0) {
      block_any_failure = 1;
    }
  }
  __syncthreads();
  if (block_any_failure == 0) {
    return;
  }
  for (int64_t index = threadIdx.x; index < count; index += blockDim.x) {
    first_failure_info[index] = info[index];
  }
  if (threadIdx.x == 0) {
    failure_recorded[0] = 1;
  }
}

void record_electrode_boundary_solve_info_cuda(
    ElectrodeBoundaryPlanCuda& plan,
    const torch::Tensor& info) {
  auto info_contiguous = info.to(torch::kInt32).contiguous();
  TORCH_CHECK(
      info_contiguous.numel() == plan.batch,
      "electrode boundary solve info must have one entry per case");
  const auto stream = at::cuda::getCurrentCUDAStream();
  record_first_linalg_failure_kernel<<<1, 256, 0, stream>>>(
      info_contiguous.data_ptr<int32_t>(),
      plan.solve_info.data_ptr<int32_t>(),
      plan.solve_failure_recorded.data_ptr<int32_t>(),
      plan.batch);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// Both surface maps share lhs: factor it once and solve their concatenated RHS.
// Defer the same per-case singular checks as the separate linalg_solve calls.
torch::Tensor solve_surface_maps_deferred_check_cuda(
    const torch::Tensor& lhs,
    const torch::Tensor& rhs,
    ElectrodeBoundaryPlanCuda& plan,
    int64_t& linear_solve_total_systems) {
  const int64_t n = lhs.size(-1);
  const int64_t system_count = lhs.numel() / (n * n);
  // Keep the public count of two logical B-system solves per boundary.
  linear_solve_total_systems += 2 * system_count;
  auto outputs = at::linalg_solve_ex(
      lhs, rhs, /*left=*/true, /*check_errors=*/false);
  record_electrode_boundary_solve_info_cuda(plan, std::get<1>(outputs));
  return std::get<0>(outputs);
}

}  // namespace

ElectrodeBoundaryPlanCuda build_electrode_boundary_plan_cuda(
    const SparseCvInputs& in) {
  const torch::Tensor& diffusion = in.diffusion;
  const torch::Tensor& active_interface_events = in.active_interface_events;
  ElectrodeBoundaryPlanCuda plan;
  const int64_t batch = diffusion.size(0);
  const int64_t species = diffusion.size(1);
  plan.batch = batch;
  plan.species = species;
  // Voltage-independent diagonal of lhs and the two right-hand sides.
  plan.diag_a0 =
      torch::diag_embed(
          diffusion * case_scale_cuda(in.boundary_a0, batch).view({batch, 1}))
          .contiguous();
  auto d_diag_a1 =
      torch::diag_embed(diffusion * case_scale_cuda(in.boundary_a1, batch).view({batch, 1}));
  auto d_diag_a2 =
      torch::diag_embed(diffusion * case_scale_cuda(in.boundary_a2, batch).view({batch, 1}));
  plan.rhs_maps = torch::cat({-d_diag_a1, -d_diag_a2}, -1).contiguous();
  const auto int_options =
      torch::TensorOptions().dtype(torch::kInt32).device(diffusion.device());
  const auto long_options =
      torch::TensorOptions().dtype(torch::kInt64).device(diffusion.device());
  plan.solve_info = torch::zeros({batch}, int_options);
  plan.solve_failure_recorded = torch::zeros({1}, int_options);

  const int64_t total_cells = batch * species * species;
  const int64_t active_count = active_interface_events.numel();
  if (active_count == 0) {
    plan.dest_slot = torch::full({total_cells}, -1, int_options);
    plan.segment_start = torch::zeros({1}, int_options);
    plan.entry_kind = torch::zeros({0}, int_options);
    plan.entry_event = torch::zeros({0}, long_options);
    return plan;
  }

  auto active = active_interface_events.to(torch::kInt64).reshape({-1});
  auto cases = in.event_case.to(torch::kInt64).index({active});
  auto reactants = in.event_reactant.to(torch::kInt64).index({active});
  auto products = in.event_product.to(torch::kInt64).index({active});
  auto in_range = at::logical_and(
      at::logical_and((cases >= 0).all(), (cases < batch).all()),
      at::logical_and(
          at::logical_and((reactants >= 0).all(), (reactants < species).all()),
          at::logical_and((products >= 0).all(), (products < species).all())));
  TORCH_CHECK(
      in_range.item<bool>(),
      "electrode event case, reactant or product index out of range");

  // Destinations of the four index_put_ calls, call-major:
  //   0: (c, r, r) -kf   1: (c, r, p) +kb   2: (c, p, r) +kf   3: (c, p, p) -kb
  auto rows = torch::stack({reactants, reactants, products, products}, 0);
  auto cols = torch::stack({reactants, products, reactants, products}, 0);
  auto destinations =
      (cases.unsqueeze(0) * (species * species) + rows * species + cols)
          .reshape({-1});
  auto kinds = torch::arange(4, long_options)
                   .unsqueeze(1)
                   .expand({4, active_count})
                   .reshape({-1});
  auto positions = torch::arange(active_count, long_options)
                       .unsqueeze(0)
                       .expand({4, active_count})
                       .reshape({-1});
  auto events = active.unsqueeze(0).expand({4, active_count}).reshape({-1});
  // Unique sort key: destination, then call, then position (index_put_'s stable order).
  auto composite = (destinations * 4 + kinds) * active_count + positions;
  auto order = std::get<1>(at::sort(composite));
  auto entry_dest = destinations.index({order});
  auto entry_kind = kinds.index({order});
  auto entry_event = events.index({order});

  auto per_call_groups =
      at::unique_consecutive(entry_dest * 4 + entry_kind, false, true);
  const int64_t max_multiplicity =
      std::get<2>(per_call_groups).max().item<int64_t>();
  TORCH_CHECK(
      max_multiplicity < kIndexPutWarpSize,
      "at most 31 electrode events of one case may share a reactant or a product");

  auto dest_groups = at::unique_consecutive(entry_dest, false, true);
  auto unique_dest = std::get<0>(dest_groups);
  auto dest_counts = std::get<2>(dest_groups);
  const int64_t unique_count = unique_dest.numel();
  auto segment_start = torch::zeros({unique_count + 1}, long_options);
  segment_start.index_put_(
      {Slice(1, torch::indexing::None)}, at::cumsum(dest_counts, 0));
  auto dest_slot = torch::full({total_cells}, -1, long_options);
  dest_slot.index_put_({unique_dest}, torch::arange(unique_count, long_options));

  plan.dest_slot = dest_slot.to(torch::kInt32).contiguous();
  plan.segment_start = segment_start.to(torch::kInt32).contiguous();
  plan.entry_kind = entry_kind.to(torch::kInt32).contiguous();
  plan.entry_event = entry_event.contiguous();
  return plan;
}

// Raises what at::linalg_solve's own check would (same helper, name and batched flag).
void check_electrode_boundary_solve_errors_cuda(
    const ElectrodeBoundaryPlanCuda& plan) {
  at::_linalg_check_errors(
      plan.solve_info, "torch.linalg.solve", /*is_matrix=*/false);
}

std::vector<torch::Tensor> electrode_boundary_cuda(
    const torch::Tensor& voltage,
    ElectrodeBoundaryPlanCuda& plan,
    const SparseCvInputs& in,
    StatsCounters& stats) {
  torch::Tensor kf;
  torch::Tensor kb;
  if (plan.entry_event.numel() > 0) {
    auto coeffs = interface_coefficients_cuda(voltage, in);
    kf = coeffs[0].contiguous();
    kb = coeffs[1].contiguous();
  } else {
    // No interface events: the kernel never dereferences the coefficients.
    kf = plan.diag_a0;
    kb = plan.diag_a0;
  }
  auto lhs = torch::empty_like(plan.diag_a0);
  const int64_t total_cells = plan.batch * plan.species * plan.species;
  if (total_cells > 0) {
    const int threads = 256;
    const int blocks = static_cast<int>((total_cells + threads - 1) / threads);
    const auto stream = at::cuda::getCurrentCUDAStream();
    CUECHEM_DISPATCH_FP64(
        plan.diag_a0.scalar_type(), "electrode_boundary_assemble_cuda", [&] {
          electrode_boundary_assemble_kernel<scalar_t><<<blocks, threads, 0, stream>>>(
              plan.diag_a0.data_ptr<scalar_t>(),
              plan.dest_slot.data_ptr<int32_t>(),
              plan.segment_start.data_ptr<int32_t>(),
              plan.entry_kind.data_ptr<int32_t>(),
              plan.entry_event.data_ptr<int64_t>(),
              kf.data_ptr<scalar_t>(),
              kb.data_ptr<scalar_t>(),
              lhs.data_ptr<scalar_t>(),
              total_cells);
        });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  auto surface_maps = solve_surface_maps_deferred_check_cuda(
      lhs,
      plan.rhs_maps,
      plan,
      stats[kLinearSystems]);
  return {
      surface_maps.narrow(2, 0, plan.species),
      surface_maps.narrow(2, plan.species, plan.species),
  };
}

torch::Tensor surface_concentration_cuda(
    torch::Tensor surface_map_1,
    torch::Tensor surface_map_2,
    torch::Tensor state) {
  const int64_t batch = state.size(0);
  const int64_t nodes = state.size(1);
  const int64_t species = state.size(2);
  auto first = state.index({Slice(), 0, Slice()});
  torch::Tensor second;
  if (nodes >= 2) {
    second = state.index({Slice(), 1, Slice()});
  } else {
    second = torch::zeros({batch, species}, state.options());
  }
  return torch::bmm(surface_map_1, first.unsqueeze(-1)).squeeze(-1) +
      torch::bmm(surface_map_2, second.unsqueeze(-1)).squeeze(-1);
}

torch::Tensor current_at_cuda(
    const torch::Tensor& voltage,
    const torch::Tensor& surface,
    const SparseCvInputs& in) {
  const torch::Tensor& active_interface_events = in.active_interface_events;
  const int64_t batch = surface.size(0);
  auto current = torch::zeros({batch}, surface.options());
  if (active_interface_events.numel() == 0) {
    return current;
  }
  auto coeffs = interface_coefficients_cuda(voltage, in);
  auto kf = coeffs[0];
  auto kb = coeffs[1];
  auto ne = coeffs[2];
  auto cases = in.event_case.index({active_interface_events});
  auto reactants = in.event_reactant.index({active_interface_events});
  auto products = in.event_product.index({active_interface_events});
  auto rates =
      kf.index({active_interface_events}) * surface.index({cases, reactants}) -
      kb.index({active_interface_events}) * surface.index({cases, products});
  current.index_add_(
      0,
      cases,
      in.faraday_constant * ne.index({active_interface_events}) * rates);
  return current;
}

DiffusionScaffoldCuda build_diffusion_scaffold_cuda(const SparseCvInputs& in) {
  const torch::Tensor& diffusion = in.diffusion;
  const int64_t batch = diffusion.size(0);
  const int64_t species = diffusion.size(1);
  const int64_t nodes = in.state0.size(1);
  auto lower_scale = in.lower_coeff.view({batch, nodes, 1});
  auto diag_scale = in.diag_coeff.view({batch, nodes, 1});
  auto upper_scale = in.upper_coeff.view({batch, nodes, 1});
  auto lower_all = torch::diag_embed(diffusion.unsqueeze(1) * lower_scale);
  auto diag_all = torch::diag_embed(diffusion.unsqueeze(1) * diag_scale);
  auto upper_all = torch::diag_embed(diffusion.unsqueeze(1) * upper_scale);
  auto diag_blocks = diag_all.clone();
  auto lower_blocks = lower_all.index({Slice(), Slice(1, torch::indexing::None), Slice(), Slice()}).clone();
  auto upper_blocks = upper_all.index({Slice(), Slice(torch::indexing::None, -1), Slice(), Slice()}).clone();
  auto lower_boundary = lower_all.index({Slice(), 0, Slice(), Slice()}).clone();
  auto diag_boundary = diag_all.index({Slice(), 0, Slice(), Slice()}).clone();
  auto upper_boundary = upper_all.index({Slice(), 0, Slice(), Slice()}).clone();
  auto source_blocks = torch::zeros({batch, nodes, species}, diffusion.options());
  source_blocks.index_put_(
      {Slice(), -1, Slice()},
      torch::bmm(
          upper_all.index({Slice(), -1, Slice(), Slice()}),
          in.bulk.unsqueeze(-1))
          .squeeze(-1));
  return {
      lower_boundary,
      diag_boundary,
      upper_boundary,
      diag_blocks,
      lower_blocks,
      upper_blocks,
      source_blocks,
  };
}

void patch_diffusion_boundary_cuda(
    DiffusionScaffoldCuda& scaffold,
    const torch::Tensor& surface_map_1,
    const torch::Tensor& surface_map_2) {
  scaffold.diag_blocks.index_put_(
      {Slice(), 0, Slice(), Slice()},
      torch::bmm(
          scaffold.lower_boundary,
          surface_map_1) + scaffold.diag_boundary);
  if (scaffold.diag_blocks.size(1) > 1) {
    scaffold.upper_blocks.index_put_(
        {Slice(), 0, Slice(), Slice()},
        scaffold.upper_boundary +
            torch::bmm(scaffold.lower_boundary, surface_map_2));
  }
}

}  // namespace cuechem::cuda
