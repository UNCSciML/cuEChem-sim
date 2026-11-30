"""Compilation of mechanism graphs and experiment scalars into the native solver's flat tables."""

from __future__ import annotations

from typing import Any, Sequence

import torch

from .mechanism import (
    CONTEXT_CODES,
    CVExperiment,
    EDGE_ROLE_CODES,
    KINETICS_CODES,
    EventParticipant,
    MechanismGraph,
)


TORCH_DTYPE = torch.float64


def _scalar_value(value: Any) -> float:
    if isinstance(value, torch.Tensor):
        if value.ndim == 0:
            return float(value.item())
        if value.numel() != 1:
            raise ValueError("Tensor values in graph tensorization must be scalar per case.")
        return float(value.reshape(-1)[0].item())
    if isinstance(value, (list, tuple)):
        if len(value) != 1:
            raise ValueError("List values in graph tensorization must be scalar per case.")
        return float(value[0])
    return float(value)


def _long(values: list[int]) -> torch.Tensor:
    return torch.tensor(values, dtype=torch.long)


def _real(values: list[Any], width: int | None = None) -> torch.Tensor:
    table = torch.tensor(values, dtype=TORCH_DTYPE)
    return table if width is None else table.reshape(-1, width)


class ReactionGraphCompiler:
    """Flatten validated mechanism graphs into one set of sparse tables.

    Per case, all reactant edges (event, then input order) precede all product edges.
    """

    def __init__(self) -> None:
        self.state_count: list[int] = []
        self.state_case: list[int] = []
        self.state_local: list[int] = []
        self.state_initial: list[float] = []
        self.state_diffusion: list[float] = []
        self.event_case: list[int] = []
        self.event_location: list[int] = []
        self.event_rate_law: list[int] = []
        self.event_param_row: list[int] = []
        self.event_reactant: list[int] = []
        self.event_product: list[int] = []
        self.edge_event: list[int] = []
        self.edge_state: list[int] = []
        self.edge_role: list[int] = []
        self.edge_stoich: list[float] = []
        self.edge_order: list[float] = []
        self.jac_source: list[int] = []
        self.jac_deriv: list[int] = []
        self.bv_params: list[list[float]] = []
        self.mass_action_params: list[list[float]] = []

    def add(self, b: int, graph: MechanismGraph) -> None:
        """Append case ``b``'s graph to the tables."""

        state_index = {state.id: local for local, state in enumerate(graph.states)}
        self.state_count.append(len(graph.states))
        for local, state in enumerate(graph.states):
            self.state_case.append(b)
            self.state_local.append(local)
            self.state_initial.append(_scalar_value(state.initial))
            self.state_diffusion.append(
                float("nan")
                if state.diffusion_m2_per_s is None
                else _scalar_value(state.diffusion_m2_per_s)
            )

        event_offset = len(self.event_case)
        event_edges: list[list[int]] = [[] for _ in graph.events]
        reactants: list[tuple[int, EventParticipant]] = []
        products: list[tuple[int, EventParticipant]] = []
        for local_event, event in enumerate(graph.events):
            self.event_case.append(b)
            self.event_location.append(CONTEXT_CODES[event.context])
            self.event_rate_law.append(KINETICS_CODES[event.kinetics])
            self.event_param_row.append(self._parameter_row(event))
            # The last participant of each side names the event's state.
            self.event_reactant.append(
                state_index[event.inputs[-1].state] if event.inputs else -1
            )
            self.event_product.append(
                state_index[event.outputs[-1].state] if event.outputs else -1
            )
            reactants.extend((local_event, part) for part in event.inputs)
            products.extend((local_event, part) for part in event.outputs)

        for role, participations in (
            (EDGE_ROLE_CODES["reactant"], reactants),
            (EDGE_ROLE_CODES["product"], products),
        ):
            for local_event, part in participations:
                event_edges[local_event].append(len(self.edge_event))
                self.edge_event.append(event_offset + local_event)
                self.edge_state.append(state_index[part.state])
                self.edge_role.append(role)
                self.edge_stoich.append(float(part.nu))
                self.edge_order.append(
                    float(part.nu if part.order is None else part.order)
                )

        for edges in event_edges:
            for source_edge in edges:
                self.jac_source.extend([source_edge] * len(edges))
                self.jac_deriv.extend(edges)

    def _parameter_row(self, event: Any) -> int:
        """Append the event's kinetic parameters; return their table row."""

        params = event.parameters
        if event.kinetics == "butler_volmer":
            self.bv_params.append(
                [
                    _scalar_value(params["n_electrons"]),
                    _scalar_value(params["e0_volt"]),
                    _scalar_value(params["k0_m_per_s"]),
                    _scalar_value(params["alpha"]),
                ]
            )
            return len(self.bv_params) - 1
        if event.kinetics == "mass_action":
            self.mass_action_params.append(
                [
                    _scalar_value(params["k_forward_per_s"]),
                    _scalar_value(params.get("k_backward_per_s", 0.0)),
                ]
            )
            return len(self.mass_action_params) - 1
        return -1

    def tables(self) -> dict[str, Any]:
        """The tables, by ``CVGraphSparseBatch`` field."""

        max_states = max(self.state_count)
        return {
            "num_cases": len(self.state_count),
            "max_states": max_states,
            "state_mask": torch.arange(max_states) < _long(self.state_count)[:, None],
            "state_case": _long(self.state_case),
            "state_local_index": _long(self.state_local),
            "state_initial": _real(self.state_initial),
            "state_diffusion_m2_per_s": _real(self.state_diffusion),
            "event_case": _long(self.event_case),
            "event_location_code": _long(self.event_location),
            "event_rate_law_code": _long(self.event_rate_law),
            "event_param_row": _long(self.event_param_row),
            "event_reactant_state": _long(self.event_reactant),
            "event_product_state": _long(self.event_product),
            "edge_event": _long(self.edge_event),
            "edge_state": _long(self.edge_state),
            "edge_role": _long(self.edge_role),
            "edge_stoich": _real(self.edge_stoich),
            "edge_order": _real(self.edge_order),
            "jac_source_edge": _long(self.jac_source),
            "jac_deriv_edge": _long(self.jac_deriv),
            "bv_params": _real(self.bv_params, 4),
            "mass_action_params": _real(self.mass_action_params, 2),
        }


class ExperimentEncoder:
    """Stack the scalars of a sequence of :class:`CVExperiment`, one row per case."""

    _REAL_FIELDS = (
        "e_start_volt",
        "e_vertex_volt",
        "scan_rate_v_per_s",
        "temperature_kelvin",
        "rest_time_s",
        "rest_dt_s",
    )
    _LONG_FIELDS = ("cycles", "points_per_segment")

    def encode(self, experiments: Sequence[CVExperiment]) -> dict[str, torch.Tensor]:
        """The experiment tensors, by ``CVGraphSparseBatch`` field."""

        if not experiments:
            raise ValueError("encode() requires at least one CVExperiment.")
        encoded = {
            field: _real([_scalar_value(getattr(item, field)) for item in experiments])
            for field in self._REAL_FIELDS
        }
        encoded.update(
            {
                field: _long([int(getattr(item, field)) for item in experiments])
                for field in self._LONG_FIELDS
            }
        )
        return encoded
