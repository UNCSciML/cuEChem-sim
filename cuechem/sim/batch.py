"""Validated case batches and their flattening into the sparse tables read by the native solver."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Sequence

import torch

from .compiler import ExperimentEncoder, ReactionGraphCompiler
from .mechanism import CVGraphCase, MechanismGraphValidator


@dataclass(frozen=True)
class CVGraphSparseBatch:
    """Flat state/event/edge tables of a whole batch: the graph IR read by the native solver."""

    num_cases: int
    max_states: int
    state_mask: torch.Tensor
    state_case: torch.Tensor
    state_local_index: torch.Tensor
    state_initial: torch.Tensor
    state_diffusion_m2_per_s: torch.Tensor
    event_case: torch.Tensor
    event_location_code: torch.Tensor
    event_rate_law_code: torch.Tensor
    event_param_row: torch.Tensor
    event_reactant_state: torch.Tensor
    event_product_state: torch.Tensor
    edge_event: torch.Tensor
    edge_state: torch.Tensor
    edge_role: torch.Tensor
    edge_stoich: torch.Tensor
    edge_order: torch.Tensor
    jac_source_edge: torch.Tensor
    jac_deriv_edge: torch.Tensor
    bv_params: torch.Tensor
    mass_action_params: torch.Tensor
    e_start_volt: torch.Tensor
    e_vertex_volt: torch.Tensor
    scan_rate_v_per_s: torch.Tensor
    temperature_kelvin: torch.Tensor
    rest_time_s: torch.Tensor
    rest_dt_s: torch.Tensor
    cycles: torch.Tensor
    points_per_segment: torch.Tensor
    case_names: tuple[str, ...]
    graph_names: tuple[str, ...]
    state_ids: tuple[tuple[str, ...], ...]
    event_ids: tuple[tuple[str, ...], ...]

    def select_cases(self, indices: Sequence[int]) -> CVGraphSparseBatch:
        """Return the given distinct cases, in order, as a new batch."""

        return _sparse_batch_case_subset(self, indices)


def _sparse_batch_case_subset(
    sparse_batch: CVGraphSparseBatch,
    case_indices: Sequence[int],
) -> CVGraphSparseBatch:
    """Slice a sparse reaction batch by case while preserving parameter rows."""

    normalized_indices = tuple(int(item) for item in case_indices)
    if not normalized_indices:
        raise ValueError("case_indices must not be empty.")
    if len(set(normalized_indices)) != len(normalized_indices):
        raise ValueError("case_indices must not contain duplicates.")
    if any(
        item < 0 or item >= int(sparse_batch.num_cases)
        for item in normalized_indices
    ):
        raise IndexError("case index is out of range.")
    device = sparse_batch.state_case.device
    index = torch.tensor(normalized_indices, dtype=torch.long, device=device)
    case_old_to_new = torch.full(
        (int(sparse_batch.num_cases),), -1, dtype=torch.long, device=device
    )
    case_old_to_new[index] = torch.arange(
        index.numel(), dtype=torch.long, device=device
    )

    state_keep = case_old_to_new[sparse_batch.state_case] >= 0
    event_keep = case_old_to_new[sparse_batch.event_case] >= 0
    old_event_indices = torch.where(event_keep)[0]
    event_old_to_new = torch.full(
        (sparse_batch.event_case.numel(),),
        -1,
        dtype=torch.long,
        device=device,
    )
    event_old_to_new[old_event_indices] = torch.arange(
        old_event_indices.numel(),
        dtype=torch.long,
        device=device,
    )

    edge_keep = event_old_to_new[sparse_batch.edge_event] >= 0
    old_edge_indices = torch.where(edge_keep)[0]
    edge_old_to_new = torch.full(
        (sparse_batch.edge_event.numel(),),
        -1,
        dtype=torch.long,
        device=device,
    )
    edge_old_to_new[old_edge_indices] = torch.arange(
        old_edge_indices.numel(),
        dtype=torch.long,
        device=device,
    )
    jac_keep = (
        edge_old_to_new[sparse_batch.jac_source_edge] >= 0
    ) & (
        edge_old_to_new[sparse_batch.jac_deriv_edge] >= 0
    )

    selected_max_states = max(
        len(sparse_batch.state_ids[item]) for item in normalized_indices
    )

    def slice_tuple(values: tuple[Any, ...]) -> tuple[Any, ...]:
        return tuple(values[item] for item in normalized_indices)

    return replace(
        sparse_batch,
        num_cases=int(index.numel()),
        max_states=selected_max_states,
        state_mask=sparse_batch.state_mask[index, :selected_max_states],
        state_case=case_old_to_new[sparse_batch.state_case[state_keep]],
        state_local_index=sparse_batch.state_local_index[state_keep],
        state_initial=sparse_batch.state_initial[state_keep],
        state_diffusion_m2_per_s=sparse_batch.state_diffusion_m2_per_s[state_keep],
        event_case=case_old_to_new[sparse_batch.event_case[event_keep]],
        event_location_code=sparse_batch.event_location_code[event_keep],
        event_rate_law_code=sparse_batch.event_rate_law_code[event_keep],
        event_param_row=sparse_batch.event_param_row[event_keep],
        event_reactant_state=sparse_batch.event_reactant_state[event_keep],
        event_product_state=sparse_batch.event_product_state[event_keep],
        edge_event=event_old_to_new[sparse_batch.edge_event[edge_keep]],
        edge_state=sparse_batch.edge_state[edge_keep],
        edge_role=sparse_batch.edge_role[edge_keep],
        edge_stoich=sparse_batch.edge_stoich[edge_keep],
        edge_order=sparse_batch.edge_order[edge_keep],
        jac_source_edge=edge_old_to_new[sparse_batch.jac_source_edge[jac_keep]],
        jac_deriv_edge=edge_old_to_new[sparse_batch.jac_deriv_edge[jac_keep]],
        e_start_volt=sparse_batch.e_start_volt[index],
        e_vertex_volt=sparse_batch.e_vertex_volt[index],
        scan_rate_v_per_s=sparse_batch.scan_rate_v_per_s[index],
        temperature_kelvin=sparse_batch.temperature_kelvin[index],
        rest_time_s=sparse_batch.rest_time_s[index],
        rest_dt_s=sparse_batch.rest_dt_s[index],
        cycles=sparse_batch.cycles[index],
        points_per_segment=sparse_batch.points_per_segment[index],
        case_names=slice_tuple(sparse_batch.case_names),
        graph_names=slice_tuple(sparse_batch.graph_names),
        state_ids=slice_tuple(sparse_batch.state_ids),
        event_ids=slice_tuple(sparse_batch.event_ids),
    )


def _native_event_edge_ranges(
    *,
    event_count: int,
    edge_event: torch.Tensor,
    edge_indices: torch.Tensor,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build event->edge CSR ranges for native fused reaction kernels."""

    edge_event_cpu = edge_event.detach().cpu().to(dtype=torch.long)
    edge_indices_cpu = edge_indices.detach().cpu().to(dtype=torch.long)
    if int(edge_indices_cpu.numel()) == 0:
        return (
            torch.zeros(event_count + 1, dtype=torch.long, device=device),
            torch.empty((0,), dtype=torch.long, device=device),
        )
    events = edge_event_cpu[edge_indices_cpu]
    order = torch.argsort(events, stable=True)
    sorted_edges = edge_indices_cpu[order].contiguous()
    counts = torch.bincount(events, minlength=event_count)
    start = torch.zeros(event_count + 1, dtype=torch.long)
    start[1:] = torch.cumsum(counts, dim=0)
    return start.to(device=device), sorted_edges.to(device=device)


@dataclass(frozen=True)
class CVGraphBatch:
    """Validated graph cases, ready to be flattened for the CV solver."""

    cases: tuple[CVGraphCase, ...]

    def to_sparse_reaction_batch(self) -> CVGraphSparseBatch:
        """Produce sparse graph-reaction tables for the graph backend."""
        compiler = ReactionGraphCompiler()
        for b, case in enumerate(self.cases):
            compiler.add(b, case.graph)
        return CVGraphSparseBatch(
            **compiler.tables(),
            **ExperimentEncoder().encode([case.experiment for case in self.cases]),
            case_names=tuple(case.name for case in self.cases),
            graph_names=tuple(case.graph.name for case in self.cases),
            state_ids=tuple(
                tuple(state.id for state in case.graph.states) for case in self.cases
            ),
            event_ids=tuple(
                tuple(event.id for event in case.graph.events) for case in self.cases
            ),
        )


class CVGraphBatchBuilder:
    """Validate :class:`CVGraphCase` sequences into a :class:`CVGraphBatch`."""

    def __init__(self) -> None:
        self.validator = MechanismGraphValidator()

    def build(self, cases: Sequence[CVGraphCase]) -> CVGraphBatch:
        if not cases:
            raise ValueError("build() requires at least one CVGraphCase.")
        for case in cases:
            self.validator.validate(case.graph)
        return CVGraphBatch(cases=tuple(cases))
