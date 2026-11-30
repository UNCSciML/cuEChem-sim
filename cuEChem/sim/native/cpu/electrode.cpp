// Electrode boundary (CPU): Butler-Volmer rates, surface maps and the Faradaic current.
#include "electrode_cpu.h"

#include <cstdint>
#include <vector>

namespace cuechem::cpu {
namespace {

using torch::indexing::Slice;

struct InterfaceCoefficients {
  torch::Tensor kf, kb, ne;  // [E] forward/backward rate constants, electrons
};

InterfaceCoefficients interface_coefficients(
    const torch::Tensor& voltage,
    const SparseCvInputs& in) {
  const int64_t event_count = in.event_case.numel();
  const auto& bv_interface_events = in.bv_interface_events;
  auto kf = torch::zeros({event_count}, voltage.options());
  auto kb = torch::zeros_like(kf);
  auto ne = torch::zeros_like(kf);
  if (bv_interface_events.numel() > 0) {
    auto rows = in.event_param_row.index({bv_interface_events});
    auto cases = in.event_case.index({bv_interface_events});
    auto params = in.bv_params.index({rows});
    auto n = params.index({Slice(), 0});
    auto e0 = params.index({Slice(), 1});
    auto k0 = params.index({Slice(), 2});
    auto alpha = params.index({Slice(), 3});
    auto scale = n * in.faraday_constant / (in.gas_constant * in.temperature.index({cases}));
    auto overpotential = voltage.index({cases}) - e0;
    kf.index_put_({bv_interface_events}, k0 * torch::exp(-alpha * scale * overpotential));
    kb.index_put_(
        {bv_interface_events},
        k0 * torch::exp((1.0 - alpha) * scale * overpotential));
    ne.index_put_({bv_interface_events}, n);
  }
  return {kf, kb, ne};
}

torch::Tensor case_scale(const torch::Tensor& value, int64_t batch) {
  TORCH_CHECK(value.numel() == batch, "case-scaled tensor must be [B]");
  return value.reshape({batch});
}

torch::Tensor solve_small(
    const torch::Tensor& lhs,
    const torch::Tensor& rhs,
    StatsCounters& stats) {
  const int64_t n = lhs.size(-1);
  const int64_t system_count = lhs.numel() / (n * n);
  stats[kLinearSystems] += system_count;
  return at::linalg_solve(lhs, rhs);
}

}  // namespace

SurfaceMaps electrode_boundary(
    const torch::Tensor& voltage,
    const SparseCvInputs& in,
    StatsCounters& stats) {
  const auto& diffusion = in.diffusion;
  const auto& active_interface_events = in.active_interface_events;
  const int64_t batch = diffusion.size(0);
  const int64_t species = diffusion.size(1);
  auto bmat = torch::zeros({batch, species, species}, diffusion.options());
  if (active_interface_events.numel() > 0) {
    auto coeffs = interface_coefficients(voltage, in);
    auto kf = coeffs.kf;
    auto kb = coeffs.kb;
    auto cases = in.event_case.index({active_interface_events});
    auto ridx = in.event_reactant.index({active_interface_events});
    auto pidx = in.event_product.index({active_interface_events});
    bmat.index_put_({cases, ridx, ridx}, -kf.index({active_interface_events}), true);
    bmat.index_put_({cases, ridx, pidx}, kb.index({active_interface_events}), true);
    bmat.index_put_({cases, pidx, ridx}, kf.index({active_interface_events}), true);
    bmat.index_put_({cases, pidx, pidx}, -kb.index({active_interface_events}), true);
  }

  auto d_diag_a0 =
      torch::diag_embed(diffusion * case_scale(in.boundary_a0, batch).view({batch, 1}));
  auto d_diag_a1 =
      torch::diag_embed(diffusion * case_scale(in.boundary_a1, batch).view({batch, 1}));
  auto d_diag_a2 =
      torch::diag_embed(diffusion * case_scale(in.boundary_a2, batch).view({batch, 1}));
  auto lhs = d_diag_a0 + bmat;
  auto surface_map_1 = solve_small(lhs, -d_diag_a1, stats);
  auto surface_map_2 = solve_small(lhs, -d_diag_a2, stats);
  return {surface_map_1, surface_map_2};
}

torch::Tensor surface_concentration(
    const SurfaceMaps& maps,
    const torch::Tensor& state) {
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
  return torch::bmm(maps.first, first.unsqueeze(-1)).squeeze(-1) +
      torch::bmm(maps.second, second.unsqueeze(-1)).squeeze(-1);
}

torch::Tensor current_at(
    const torch::Tensor& voltage,
    const torch::Tensor& surface,
    const SparseCvInputs& in) {
  const auto& active_interface_events = in.active_interface_events;
  const int64_t batch = surface.size(0);
  auto current = torch::zeros({batch}, surface.options());
  if (active_interface_events.numel() == 0) {
    return current;
  }
  auto coeffs = interface_coefficients(voltage, in);
  auto kf = coeffs.kf;
  auto kb = coeffs.kb;
  auto ne = coeffs.ne;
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

}  // namespace cuechem::cpu
