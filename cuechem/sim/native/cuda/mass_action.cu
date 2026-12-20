// Mass-action source vector and Jacobian on the GPU, accumulated with atomics over
// per-event CSR edge ranges.
#include "mass_action.cuh"

namespace cuechem::cuda {
namespace {

// Side with <= 2 integer molecular slots: at/below the floor its exact polynomial replaces
// the log/exp law (no floor seed); keep log/exp above the floor, or existing results change.
template <typename scalar_t>
struct ElementaryMassActionSide {
  bool replace_floor = false;
  int count = 0;
  int64_t owner[2] = {-1, -1};
  scalar_t value[2] = {scalar_t(0), scalar_t(0)};
  bool active[2] = {false, false};

  __device__ __forceinline__ scalar_t rate(scalar_t k) const {
    if (!(k > scalar_t(0))) return scalar_t(0);
    scalar_t product = scalar_t(1);
    // Invalid positive/NaN states must still reach numerical health checks.
    for (int j = 0; j < count; ++j) {
      if (value[j] != value[j] || value[j] > std::numeric_limits<scalar_t>::max()) return value[j];
    }
    for (int j = 0; j < count; ++j) {
      if (value[j] == scalar_t(0)) return scalar_t(0);
    }
    for (int j = 0; j < count; ++j) product *= value[j];
    return k * product;
  }

  __device__ __forceinline__ scalar_t gradient(scalar_t k, int64_t edge) const {
    if (!(k > scalar_t(0))) return scalar_t(0);
    scalar_t result = scalar_t(0);
    for (int j = 0; j < count; ++j) {
      if (owner[j] == edge && active[j]) {
        result += count == 2 ? k * value[1 - j] : k;
      }
    }
    return result;
  }
};

template <typename scalar_t>
__device__ __forceinline__ ElementaryMassActionSide<scalar_t> elementary_mass_action_side(
    const scalar_t* conc, int64_t concentration_offset,
    const int64_t* side_edges, int64_t begin, int64_t end,
    const int64_t* edge_state, const scalar_t* edge_order,
    scalar_t concentration_floor) {
  ElementaryMassActionSide<scalar_t> side;
  bool boundary = false;
  for (int64_t i = begin; i < end; ++i) {
    const int64_t edge = side_edges[i];
    const scalar_t order = edge_order[edge];
    if (!(order == scalar_t(0) || order == scalar_t(1) || order == scalar_t(2))) {
      return ElementaryMassActionSide<scalar_t>();
    }
    const int multiplicity = static_cast<int>(order);
    if (side.count + multiplicity > 2) return ElementaryMassActionSide<scalar_t>();
    if (multiplicity == 0) continue;
    const int64_t index = concentration_offset + edge_state[edge];
    const scalar_t raw = conc[index];
    boundary = boundary || !(raw > concentration_floor);
    for (int j = 0; j < multiplicity; ++j) {
      side.owner[side.count] = edge;
      // At zero use the physical right derivative; negative clipped trials
      // are inactive. NaN values propagate to the solver's nonfinite checks.
      side.value[side.count] = raw < scalar_t(0) ? scalar_t(0) : raw;
      side.active[side.count] = raw >= scalar_t(0);
      ++side.count;
    }
  }
  side.replace_floor = boundary;
  return side;
}

// Jacobian row of `source_edge` (sign -1 reactant, +1 product) at one (event, node):
// d(fwd)/d(reactants), then d(bwd)/d(products).
template <typename scalar_t>
__device__ __forceinline__ void accumulate_ranges_jacobian_row(
    const scalar_t* __restrict__ conc,
    const int64_t* __restrict__ edge_state,
    const scalar_t* __restrict__ edge_stoich,
    const scalar_t* __restrict__ edge_order,
    const int64_t* __restrict__ reactant_edges,
    const int64_t* __restrict__ product_edges,
    scalar_t* __restrict__ jac,
    int64_t r_begin,
    int64_t r_end,
    int64_t p_begin,
    int64_t p_end,
    const ElementaryMassActionSide<scalar_t>& forward_side,
    const ElementaryMassActionSide<scalar_t>& backward_side,
    scalar_t k_forward,
    scalar_t k_backward,
    scalar_t fwd,
    scalar_t bwd,
    int64_t lane_offset,
    int64_t species,
    scalar_t concentration_floor,
    int64_t source_edge,
    scalar_t source_sign) {
  const int64_t source_state = edge_state[source_edge];
  for (int64_t deriv_slot = r_begin; deriv_slot < r_end; ++deriv_slot) {
    const int64_t deriv_edge = reactant_edges[deriv_slot];
    const int64_t deriv_state = edge_state[deriv_edge];
    const scalar_t deriv_conc = device_max(
        conc[lane_offset + deriv_state],
        concentration_floor);
    const scalar_t deriv_rate = forward_side.replace_floor
        ? forward_side.gradient(k_forward, deriv_edge)
        : fwd * edge_order[deriv_edge] / deriv_conc;
    atomicAdd(
        jac + (lane_offset + source_state) * species + deriv_state,
        source_sign * edge_stoich[source_edge] * deriv_rate);
  }
  for (int64_t deriv_slot = p_begin; deriv_slot < p_end; ++deriv_slot) {
    const int64_t deriv_edge = product_edges[deriv_slot];
    const int64_t deriv_state = edge_state[deriv_edge];
    const scalar_t deriv_conc = device_max(
        conc[lane_offset + deriv_state],
        concentration_floor);
    const scalar_t deriv_rate = backward_side.replace_floor
        ? -backward_side.gradient(k_backward, deriv_edge)
        : -bwd * edge_order[deriv_edge] / deriv_conc;
    atomicAdd(
        jac + (lane_offset + source_state) * species + deriv_state,
        source_sign * edge_stoich[source_edge] * deriv_rate);
  }
}

template <typename scalar_t>
__global__ void mass_action_source_jacobian_ranges_kernel(
    const scalar_t* __restrict__ conc,
    const int64_t* __restrict__ event_case,
    const int64_t* __restrict__ event_param_row,
    const int64_t* __restrict__ edge_state,
    const scalar_t* __restrict__ edge_stoich,
    const scalar_t* __restrict__ edge_order,
    const scalar_t* __restrict__ mass_action_params,
    const int64_t* __restrict__ ma_events,
    const int64_t* __restrict__ reactant_start,
    const int64_t* __restrict__ reactant_edges,
    const int64_t* __restrict__ product_start,
    const int64_t* __restrict__ product_edges,
    scalar_t* __restrict__ source,
    scalar_t* __restrict__ jac,
    int64_t ma_event_count,
    int64_t nodes,
    int64_t species,
    scalar_t concentration_floor) {
  const int64_t linear = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t total = ma_event_count * nodes;
  if (linear >= total) {
    return;
  }
  const int64_t event_slot = linear / nodes;
  const int64_t node = linear - event_slot * nodes;
  const int64_t event = ma_events[event_slot];
  const int64_t b = event_case[event];
  const int64_t param_row = event_param_row[event];
  const scalar_t k_forward = mass_action_params[param_row * 2];
  const scalar_t k_backward = mass_action_params[param_row * 2 + 1];
  const int64_t r_begin = reactant_start[event];
  const int64_t r_end = reactant_start[event + 1];
  const int64_t p_begin = product_start[event];
  const int64_t p_end = product_start[event + 1];

  const auto forward_side = elementary_mass_action_side(
      conc, (b * nodes + node) * species, reactant_edges, r_begin,
      r_end, edge_state, edge_order, concentration_floor);
  const auto backward_side = elementary_mass_action_side(
      conc, (b * nodes + node) * species, product_edges, p_begin,
      p_end, edge_state, edge_order, concentration_floor);
  scalar_t fwd_log = scalar_t(0);
  scalar_t bwd_log = scalar_t(0);
  for (int64_t slot = r_begin; slot < r_end; ++slot) {
    const int64_t edge = reactant_edges[slot];
    const int64_t state = edge_state[edge];
    const scalar_t c = device_max(
        conc[(b * nodes + node) * species + state],
        concentration_floor);
    fwd_log += edge_order[edge] * log(c);
  }
  for (int64_t slot = p_begin; slot < p_end; ++slot) {
    const int64_t edge = product_edges[slot];
    const int64_t state = edge_state[edge];
    const scalar_t c = device_max(
        conc[(b * nodes + node) * species + state],
        concentration_floor);
    bwd_log += edge_order[edge] * log(c);
  }
  const scalar_t fwd =
      forward_side.replace_floor ? forward_side.rate(k_forward) :
      (k_forward > scalar_t(0) ? k_forward * exp(fwd_log) : scalar_t(0));
  const scalar_t bwd =
      backward_side.replace_floor ? backward_side.rate(k_backward) :
      (k_backward > scalar_t(0) ? k_backward * exp(bwd_log) : scalar_t(0));
  const scalar_t net_rate = fwd - bwd;

  for (int64_t slot = r_begin; slot < r_end; ++slot) {
    const int64_t edge = reactant_edges[slot];
    const int64_t state = edge_state[edge];
    atomicAdd(
        source + ((b * nodes + node) * species + state),
        -edge_stoich[edge] * net_rate);
  }
  for (int64_t slot = p_begin; slot < p_end; ++slot) {
    const int64_t edge = product_edges[slot];
    const int64_t state = edge_state[edge];
    atomicAdd(
        source + ((b * nodes + node) * species + state),
        edge_stoich[edge] * net_rate);
  }

  if (jac == nullptr) {  // source-only call
    return;
  }

  const int64_t lane_offset = (b * nodes + node) * species;
  for (int64_t source_slot = r_begin; source_slot < r_end; ++source_slot) {
    accumulate_ranges_jacobian_row(
        conc, edge_state, edge_stoich, edge_order, reactant_edges,
        product_edges, jac, r_begin, r_end, p_begin, p_end, forward_side,
        backward_side, k_forward, k_backward, fwd, bwd, lane_offset, species,
        concentration_floor, reactant_edges[source_slot], scalar_t(-1));
  }
  for (int64_t source_slot = p_begin; source_slot < p_end; ++source_slot) {
    accumulate_ranges_jacobian_row(
        conc, edge_state, edge_stoich, edge_order, reactant_edges,
        product_edges, jac, r_begin, r_end, p_begin, p_end, forward_side,
        backward_side, k_forward, k_backward, fwd, bwd, lane_offset, species,
        concentration_floor, product_edges[source_slot], scalar_t(1));
  }
}

// Every named tensor must be a CUDA tensor, then every one contiguous.
void check_cuda_contiguous(
    std::initializer_list<std::pair<const char*, torch::Tensor>> tensors) {
  for (const auto& [name, tensor] : tensors) {
    TORCH_CHECK(tensor.is_cuda(), name, " must be a CUDA tensor");
  }
  for (const auto& [name, tensor] : tensors) {
    TORCH_CHECK(tensor.is_contiguous(), name, " must be contiguous");
  }
}

}  // namespace

void mass_action_source_jacobian_ranges_launch_cuda(
    const torch::Tensor& conc,
    const torch::Tensor& event_case,
    const torch::Tensor& event_param_row,
    const torch::Tensor& edge_state,
    const torch::Tensor& edge_stoich,
    const torch::Tensor& edge_order,
    const torch::Tensor& mass_action_params,
    const torch::Tensor& ma_events,
    const torch::Tensor& reactant_start,
    const torch::Tensor& reactant_edges,
    const torch::Tensor& product_start,
    const torch::Tensor& product_edges,
    double concentration_floor,
    torch::Tensor& source,
    torch::Tensor& jac) {
  const int64_t nodes = conc.size(1);
  const int64_t species = conc.size(2);
  const int threads = 256;
  const int64_t total = ma_events.numel() * nodes;
  const int blocks = static_cast<int>((total + threads - 1) / threads);
  const auto stream = at::cuda::getCurrentCUDAStream();
  CUECHEM_DISPATCH_FP64(conc.scalar_type(), "mass_action_source_jacobian_ranges_cuda", [&] {
    mass_action_source_jacobian_ranges_kernel<scalar_t><<<blocks, threads, 0, stream>>>(
        conc.data_ptr<scalar_t>(),
        event_case.data_ptr<int64_t>(),
        event_param_row.data_ptr<int64_t>(),
        edge_state.data_ptr<int64_t>(),
        edge_stoich.data_ptr<scalar_t>(),
        edge_order.data_ptr<scalar_t>(),
        mass_action_params.data_ptr<scalar_t>(),
        ma_events.data_ptr<int64_t>(),
        reactant_start.data_ptr<int64_t>(),
        reactant_edges.data_ptr<int64_t>(),
        product_start.data_ptr<int64_t>(),
        product_edges.data_ptr<int64_t>(),
        source.data_ptr<scalar_t>(),
        jac.defined() ? jac.data_ptr<scalar_t>() : nullptr,
        ma_events.numel(),
        nodes,
        species,
        static_cast<scalar_t>(concentration_floor));
  });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

std::vector<torch::Tensor> mass_action_source_jacobian_ranges_cuda(
    torch::Tensor conc,
    torch::Tensor event_case,
    torch::Tensor event_param_row,
    torch::Tensor edge_state,
    torch::Tensor edge_stoich,
    torch::Tensor edge_order,
    torch::Tensor mass_action_params,
    torch::Tensor ma_events,
    torch::Tensor reactant_start,
    torch::Tensor reactant_edges,
    torch::Tensor product_start,
    torch::Tensor product_edges,
    double concentration_floor,
    bool with_jacobian) {
  check_cuda_contiguous({
      {"conc", conc},
      {"event_case", event_case},
      {"event_param_row", event_param_row},
      {"edge_state", edge_state},
      {"edge_stoich", edge_stoich},
      {"edge_order", edge_order},
      {"mass_action_params", mass_action_params},
      {"ma_events", ma_events},
      {"reactant_start", reactant_start},
      {"reactant_edges", reactant_edges},
      {"product_start", product_start},
      {"product_edges", product_edges},
  });
  TORCH_CHECK(conc.dim() == 3, "conc must have shape [B, N, S]");
  TORCH_CHECK(conc.size(2) <= kMaxSpecies, "fused source/Jacobian supports at most 16 species");
  TORCH_CHECK(reactant_start.numel() == event_case.numel() + 1, "reactant_start shape mismatch");
  TORCH_CHECK(product_start.numel() == event_case.numel() + 1, "product_start shape mismatch");
  TORCH_CHECK(conc.scalar_type() == edge_stoich.scalar_type(), "conc/edge_stoich dtype mismatch");
  TORCH_CHECK(conc.scalar_type() == edge_order.scalar_type(), "conc/edge_order dtype mismatch");
  TORCH_CHECK(conc.scalar_type() == mass_action_params.scalar_type(), "conc/mass_action_params dtype mismatch");

  const int64_t nodes = conc.size(1);
  const int64_t species = conc.size(2);
  auto source = torch::zeros_like(conc);
  torch::Tensor jac;
  if (with_jacobian) {
    jac = torch::zeros({conc.size(0), nodes, species, species}, conc.options());
  }
  if (ma_events.numel() == 0) {
    return {source, jac};
  }

  mass_action_source_jacobian_ranges_launch_cuda(
      conc,
      event_case,
      event_param_row,
      edge_state,
      edge_stoich,
      edge_order,
      mass_action_params,
      ma_events,
      reactant_start,
      reactant_edges,
      product_start,
      product_edges,
      concentration_floor,
      source,
      jac);
  return {source, jac};
}

}  // namespace cuechem::cuda
