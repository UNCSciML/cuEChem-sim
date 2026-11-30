// Mass-action chemistry (CPU): sparse event rates, species source term and its Jacobian.
#include "mass_action_cpu.h"

#include <ATen/Parallel.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

namespace cuechem::cpu {
namespace {

// Exact polynomial rate of a side with integer orders and <= 2 molecular slots;
// any other side gets replace_floor = false and keeps the log/exp law.
template <typename scalar_t>
struct ElementaryMassActionSide {
  bool replace_floor = false;
  int count = 0;
  int64_t owner[2] = {-1, -1};
  scalar_t value[2] = {scalar_t(0), scalar_t(0)};
  bool active[2] = {false, false};

  inline scalar_t rate(scalar_t k) const {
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

  inline scalar_t gradient(scalar_t k, int64_t edge) const {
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
inline ElementaryMassActionSide<scalar_t> elementary_mass_action_side(
    const scalar_t* conc, int64_t concentration_offset,
    const int64_t* side_edges, int64_t begin, int64_t end,
    const int64_t* edge_event, int64_t event,
    const int64_t* edge_state, const scalar_t* edge_order,
    scalar_t concentration_floor) {
  ElementaryMassActionSide<scalar_t> side;
  bool boundary = false;
  for (int64_t i = begin; i < end; ++i) {
    const int64_t edge = side_edges[i];
    if (edge_event != nullptr && edge_event[edge] != event) continue;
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

// Contiguous copies of the reaction tables the kernel reads by raw pointer.
struct MassActionTables {
  explicit MassActionTables(const SparseCvInputs& in)
      : event_case(in.event_case.contiguous()),
        event_param_row(in.event_param_row.contiguous()),
        edge_event(in.edge_event.contiguous()),
        edge_state(in.edge_state.contiguous()),
        edge_role(in.edge_role.contiguous()),
        edge_stoich(in.edge_stoich.contiguous()),
        edge_order(in.edge_order.contiguous()),
        mass_action_params(in.mass_action_params.contiguous()),
        ma_events(in.all_ma_events.contiguous()),
        ma_edge_indices(in.all_ma_edges.contiguous()),
        reactant_ma_edge_indices(in.all_reactant_edges.contiguous()),
        product_ma_edge_indices(in.all_product_edges.contiguous()),
        reactant_edge_start(in.fused_reactant_edge_start.contiguous()),
        reactant_edges(in.fused_reactant_edges.contiguous()),
        product_edge_start(in.fused_product_edge_start.contiguous()),
        product_edges(in.fused_product_edges.contiguous()),
        jac_source_edge(in.all_jac_source_edges.contiguous()),
        jac_deriv_edge(in.all_jac_deriv_edges.contiguous()) {}

  torch::Tensor event_case, event_param_row;
  torch::Tensor edge_event, edge_state, edge_role, edge_stoich, edge_order;
  torch::Tensor mass_action_params, ma_events, ma_edge_indices;
  torch::Tensor reactant_ma_edge_indices, product_ma_edge_indices;
  torch::Tensor reactant_edge_start, reactant_edges, product_edge_start, product_edges;
  torch::Tensor jac_source_edge, jac_deriv_edge;
};

// CSR participant ranges keep elementary-side inspection local to each event.
// Sparse mass-action evaluation over all nodes: event rates are built in
// event_fwd/event_bwd [E, N], then scattered into the source and its Jacobian.
template <typename scalar_t>
struct MassActionKernel {
  MassActionKernel(
      const torch::Tensor& conc,
      const MassActionTables& t,
      int64_t reactant_role,
      int64_t product_role,
      double concentration_floor)
      : nodes(conc.size(1)),
        species(conc.size(2)),
        reactant_role(reactant_role),
        product_role(product_role),
        concentration_floor(concentration_floor),
        reactant_count(t.reactant_ma_edge_indices.numel()),
        product_count(t.product_ma_edge_indices.numel()),
        ma_edge_count(t.ma_edge_indices.numel()),
        ma_event_count(t.ma_events.numel()),
        jac_pair_count(t.jac_source_edge.numel()),
        conc_ptr(conc.data_ptr<scalar_t>()),
        event_case_ptr(t.event_case.data_ptr<int64_t>()),
        event_param_row_ptr(t.event_param_row.data_ptr<int64_t>()),
        edge_event_ptr(t.edge_event.data_ptr<int64_t>()),
        edge_state_ptr(t.edge_state.data_ptr<int64_t>()),
        edge_role_ptr(t.edge_role.data_ptr<int64_t>()),
        edge_stoich_ptr(t.edge_stoich.data_ptr<scalar_t>()),
        edge_order_ptr(t.edge_order.data_ptr<scalar_t>()),
        ma_params_ptr(t.mass_action_params.data_ptr<scalar_t>()),
        ma_events_ptr(t.ma_events.data_ptr<int64_t>()),
        ma_edge_indices_ptr(t.ma_edge_indices.data_ptr<int64_t>()),
        reactant_edges_ptr(t.reactant_ma_edge_indices.data_ptr<int64_t>()),
        product_edges_ptr(t.product_ma_edge_indices.data_ptr<int64_t>()),
        reactant_start_ptr(t.reactant_edge_start.data_ptr<int64_t>()),
        reactant_event_edges_ptr(t.reactant_edges.data_ptr<int64_t>()),
        product_start_ptr(t.product_edge_start.data_ptr<int64_t>()),
        product_event_edges_ptr(t.product_edges.data_ptr<int64_t>()),
        jac_source_ptr(t.jac_source_edge.data_ptr<int64_t>()),
        jac_deriv_ptr(t.jac_deriv_edge.data_ptr<int64_t>()),
        event_fwd(static_cast<size_t>(t.event_case.numel() * nodes), scalar_t(0)),
        event_bwd(static_cast<size_t>(t.event_case.numel() * nodes), scalar_t(0)) {}

  void run(scalar_t* source_ptr, scalar_t* jac_ptr) {
    accumulate_log_concentrations(reactant_edges_ptr, reactant_count, event_fwd);
    accumulate_log_concentrations(product_edges_ptr, product_count, event_bwd);
    evaluate_rates();
    scatter_source(source_ptr);
    scatter_jacobian(jac_ptr);
  }

  int64_t conc_index(int64_t b, int64_t node, int64_t s) const {
    return (b * nodes + node) * species + s;
  }
  int64_t event_index(int64_t event, int64_t node) const {
    return event * nodes + node;
  }
  int64_t jac_index(
      int64_t b,
      int64_t node,
      int64_t source_state,
      int64_t deriv_state) const {
    return ((b * nodes + node) * species + source_state) * species + deriv_state;
  }

  // Sum over one side's edges of order * log(max(c, floor)), per event/node.
  void accumulate_log_concentrations(
      const int64_t* side_edges_ptr,
      int64_t side_count,
      std::vector<scalar_t>& event_log) {
    at::parallel_for(0, nodes, 1, [&](int64_t begin, int64_t end) {
      for (int64_t node = begin; node < end; ++node) {
        for (int64_t idx = 0; idx < side_count; ++idx) {
          const int64_t edge = side_edges_ptr[idx];
          const int64_t event = edge_event_ptr[edge];
          const int64_t b = event_case_ptr[event];
          const int64_t state = edge_state_ptr[edge];
          const scalar_t order = edge_order_ptr[edge];
          const scalar_t c = std::max(
              conc_ptr[conc_index(b, node, state)],
              static_cast<scalar_t>(concentration_floor));
          event_log[static_cast<size_t>(event_index(event, node))] +=
              order * std::log(c);
        }
      }
    });
  }

  // k * exp(log sum), or the elementary polynomial when a participant is at or below
  // the floor; keep the log/exp path above it, or existing results change.
  void evaluate_rates() {
    at::parallel_for(0, ma_event_count, 1, [&](int64_t begin, int64_t end) {
      for (int64_t idx = begin; idx < end; ++idx) {
        const int64_t event = ma_events_ptr[idx];
        const int64_t param_row = event_param_row_ptr[event];
        const scalar_t k_forward = ma_params_ptr[param_row * 2];
        const scalar_t k_backward = ma_params_ptr[param_row * 2 + 1];
        for (int64_t node = 0; node < nodes; ++node) {
          const int64_t concentration_offset = conc_index(event_case_ptr[event], node, 0);
          const auto forward_side = elementary_mass_action_side(
              conc_ptr, concentration_offset, reactant_event_edges_ptr,
              reactant_start_ptr[event], reactant_start_ptr[event + 1], nullptr, event,
              edge_state_ptr, edge_order_ptr, static_cast<scalar_t>(concentration_floor));
          const auto backward_side = elementary_mass_action_side(
              conc_ptr, concentration_offset, product_event_edges_ptr,
              product_start_ptr[event], product_start_ptr[event + 1], nullptr, event,
              edge_state_ptr, edge_order_ptr, static_cast<scalar_t>(concentration_floor));
          const int64_t rate_index = event_index(event, node);
          event_fwd[static_cast<size_t>(rate_index)] =
              forward_side.replace_floor ? forward_side.rate(k_forward) :
              (k_forward > scalar_t(0)
              ? k_forward * std::exp(event_fwd[static_cast<size_t>(rate_index)])
              : scalar_t(0));
          event_bwd[static_cast<size_t>(rate_index)] =
              backward_side.replace_floor ? backward_side.rate(k_backward) :
              (k_backward > scalar_t(0)
              ? k_backward * std::exp(event_bwd[static_cast<size_t>(rate_index)])
              : scalar_t(0));
        }
      }
    });
  }

  void scatter_source(scalar_t* source_ptr) const {
    at::parallel_for(0, nodes, 1, [&](int64_t begin, int64_t end) {
      for (int64_t node = begin; node < end; ++node) {
        for (int64_t idx = 0; idx < ma_edge_count; ++idx) {
          const int64_t edge = ma_edge_indices_ptr[idx];
          const int64_t event = edge_event_ptr[edge];
          const int64_t b = event_case_ptr[event];
          const int64_t state = edge_state_ptr[edge];
          const scalar_t sign =
              edge_role_ptr[edge] == product_role ? scalar_t(1) : scalar_t(-1);
          const scalar_t stoich = edge_stoich_ptr[edge];
          const int64_t rate_index = event_index(event, node);
          source_ptr[conc_index(b, node, state)] +=
              sign
              * stoich
              * (event_fwd[static_cast<size_t>(rate_index)]
                 - event_bwd[static_cast<size_t>(rate_index)]);
        }
      }
    });
  }

  void scatter_jacobian(scalar_t* jac_ptr) const {
    at::parallel_for(0, nodes, 1, [&](int64_t begin, int64_t end) {
      for (int64_t node = begin; node < end; ++node) {
        for (int64_t idx = 0; idx < jac_pair_count; ++idx) {
          const int64_t source_edge = jac_source_ptr[idx];
          const int64_t deriv_edge = jac_deriv_ptr[idx];
          const int64_t event = edge_event_ptr[source_edge];
          const int64_t b = event_case_ptr[event];
          const int64_t source_state = edge_state_ptr[source_edge];
          const int64_t deriv_state = edge_state_ptr[deriv_edge];
          const bool deriv_is_reactant = edge_role_ptr[deriv_edge] == reactant_role;
          const scalar_t source_sign =
              edge_role_ptr[source_edge] == product_role ? scalar_t(1) : scalar_t(-1);
          const scalar_t source_stoich = edge_stoich_ptr[source_edge];
          const scalar_t deriv_order = edge_order_ptr[deriv_edge];
          const scalar_t deriv_conc = std::max(
              conc_ptr[conc_index(b, node, deriv_state)],
              static_cast<scalar_t>(concentration_floor));
          const int64_t rate_index = event_index(event, node);
          const auto side = elementary_mass_action_side(
              conc_ptr, conc_index(b, node, 0),
              deriv_is_reactant ? reactant_event_edges_ptr : product_event_edges_ptr,
              deriv_is_reactant ? reactant_start_ptr[event] : product_start_ptr[event],
              deriv_is_reactant ? reactant_start_ptr[event + 1] : product_start_ptr[event + 1],
              nullptr, event, edge_state_ptr, edge_order_ptr,
              static_cast<scalar_t>(concentration_floor));
          const scalar_t k = ma_params_ptr[event_param_row_ptr[event] * 2 + (deriv_is_reactant ? 0 : 1)];
          const scalar_t deriv_rate = side.replace_floor
              ? (deriv_is_reactant ? scalar_t(1) : scalar_t(-1)) * side.gradient(k, deriv_edge)
              : deriv_is_reactant
              ? event_fwd[static_cast<size_t>(rate_index)] * deriv_order / deriv_conc
              : -event_bwd[static_cast<size_t>(rate_index)] * deriv_order / deriv_conc;
          jac_ptr[jac_index(b, node, source_state, deriv_state)] +=
              source_sign * source_stoich * deriv_rate;
        }
      }
    });
  }

  const int64_t nodes, species;
  const int64_t reactant_role, product_role;
  const double concentration_floor;
  const int64_t reactant_count, product_count, ma_edge_count, ma_event_count, jac_pair_count;
  const scalar_t* conc_ptr;
  const int64_t* event_case_ptr;
  const int64_t* event_param_row_ptr;
  const int64_t* edge_event_ptr;
  const int64_t* edge_state_ptr;
  const int64_t* edge_role_ptr;
  const scalar_t* edge_stoich_ptr;
  const scalar_t* edge_order_ptr;
  const scalar_t* ma_params_ptr;
  const int64_t* ma_events_ptr;
  const int64_t* ma_edge_indices_ptr;
  const int64_t* reactant_edges_ptr;
  const int64_t* product_edges_ptr;
  const int64_t* reactant_start_ptr;
  const int64_t* reactant_event_edges_ptr;
  const int64_t* product_start_ptr;
  const int64_t* product_event_edges_ptr;
  const int64_t* jac_source_ptr;
  const int64_t* jac_deriv_ptr;
  std::vector<scalar_t> event_fwd;
  std::vector<scalar_t> event_bwd;
};

}  // namespace

SourceJacobian mass_action_source_jacobian(
    const torch::Tensor& conc,
    const SparseCvInputs& in,
    StatsCounters& stats) {
  if (in.all_ma_events.numel() == 0) {
    auto source = torch::zeros_like(conc);
    auto jac = torch::zeros(
        {conc.size(0), conc.size(1), conc.size(2), conc.size(2)},
        conc.options());
    return {source, jac};
  }
  const auto conc_c = conc.contiguous();
  const MassActionTables tables(in);
  auto source = torch::zeros_like(conc_c);
  auto jac = torch::zeros(
      {conc_c.size(0), conc_c.size(1), conc_c.size(2), conc_c.size(2)},
      conc_c.options());
  MassActionKernel<double>(
      conc_c, tables, in.reactant_role, in.product_role, in.concentration_floor)
      .run(source.data_ptr<double>(), jac.data_ptr<double>());
  stats[kReactionCalls] += 1;
  return {source, jac};
}

}  // namespace cuechem::cpu
