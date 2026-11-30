"""One native CV call (inputs, CPU or CUDA extension loop, result dict) for both entry points."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import torch

from .batch import CVGraphSparseBatch, _native_event_edge_ranges
from .constants import (
    CONCENTRATION_FLOOR,
    DEFAULT_CN_RETRY_DEPTH,
    DEFAULT_COUPLED_NEWTON_ATOL,
    DEFAULT_COUPLED_NEWTON_MAX_ITERS,
    DEFAULT_COUPLED_NEWTON_MIN_ITERS,
    DEFAULT_COUPLED_NEWTON_RTOL,
    DEFAULT_STARTUP_RAMPS,
    DEFAULT_STARTUP_GRADING_DEPTH,
    FARADAY_CONSTANT,
    GAS_CONSTANT,
)
from .grid import (
    _build_spatial_grid,
    _build_triangular_waveform,
    _resolve_domain_length,
    _resolve_rest_dt_tensor,
    _rest_step_schedule,
    _validate_rest_time_tensor,
)
from .mechanism import CONTEXT_CODES, EDGE_ROLE_CODES, KINETICS_CODES
from .reachability import reachable_events


# (StatsSlot, result key, how microbatch/chunk results combine), in the slot order of
# native/include/stats.h: keep the two in sync.
_NATIVE_STATS = (
    ("kBlockSolveCalls", "native_block_solve_calls", sum),
    ("kReactionCalls", "native_reaction_source_jacobian_calls", sum),
    ("kFullLoopSteps", "native_full_loop_steps", sum),
    ("kLinearSystems", "linear_solve_total_systems", sum),
    ("kFusedCoupledSteps", "native_fused_coupled_steps", sum),
    ("kNewtonIterations", "coupled_newton_iterations_total", sum),
    ("kNewtonIterationsMax", "coupled_newton_iterations_max_observed", max),
    ("kNewtonConvergedSteps", "coupled_newton_converged_steps", sum),
    ("kAttemptedCaseSteps", "coupled_step_attempted_case_steps", sum),
    ("kAcceptedCaseSteps", "coupled_step_accepted_case_steps", sum),
    ("kRejectedCaseSteps", "coupled_step_rejected_case_steps", sum),
    ("kSubdivisionRetries", "coupled_subdivision_retries", sum),
    ("kSubstepsBelowDepthZero", "coupled_substeps_applied", sum),
    ("kSubdivisionMaxDepth", "coupled_subdivision_max_depth_observed", max),
    ("kExhaustedCaseSteps", "coupled_subdivision_exhausted_case_steps", sum),
    ("kNonfiniteRejectedCaseSteps", "coupled_nonfinite_rejected_case_steps", sum),
    ("kBeFallbackAttempts", "coupled_be_fallback_attempted_case_steps", sum),
    ("kBeFallbackAccepted", "coupled_be_fallback_accepted_case_steps", sum),
)


class _NativeLoopUnavailable(RuntimeError):
    """The native extension could not be loaded or run for this batch."""


@dataclass(frozen=True, eq=False)
class NativeInputs:
    """Native inputs in pybind/``SparseCvInputs`` order (B cases, N nodes, S species, T points)."""

    # Initial state [B, N, S], waveform [B, T], per-case time step and rest.
    state0: torch.Tensor
    voltages: torch.Tensor
    dt: torch.Tensor
    rest_time_s: torch.Tensor
    rest_dt_s: torch.Tensor
    # Per-case species data [B, S] and the geometric-mesh operator.
    diffusion: torch.Tensor
    bulk: torch.Tensor
    lower_coeff: torch.Tensor
    diag_coeff: torch.Tensor
    upper_coeff: torch.Tensor
    boundary_a0: torch.Tensor
    boundary_a1: torch.Tensor
    boundary_a2: torch.Tensor
    # Sparse reaction tables: events, participant edges, kinetic parameters.
    event_case: torch.Tensor
    event_param_row: torch.Tensor
    event_reactant: torch.Tensor
    event_product: torch.Tensor
    edge_event: torch.Tensor
    edge_state: torch.Tensor
    edge_role: torch.Tensor
    edge_stoich: torch.Tensor
    edge_order: torch.Tensor
    active_interface_events: torch.Tensor
    bv_interface_events: torch.Tensor
    bv_params: torch.Tensor
    mass_action_params: torch.Tensor
    all_ma_events: torch.Tensor
    all_ma_edges: torch.Tensor
    all_reactant_edges: torch.Tensor
    all_product_edges: torch.Tensor
    all_jac_source_edges: torch.Tensor
    all_jac_deriv_edges: torch.Tensor
    # CSR ranges of reactant/product edges per mass-action event (fused kernels).
    fused_reactant_edge_start: torch.Tensor
    fused_reactant_edges: torch.Tensor
    fused_product_edge_start: torch.Tensor
    fused_product_edges: torch.Tensor
    temperature: torch.Tensor
    # Scalars.
    time_substeps: int
    reactant_role: int
    product_role: int
    concentration_floor: float
    faraday_constant: float
    gas_constant: float
    coupled_newton_max_iters: int
    coupled_newton_min_iters: int
    coupled_newton_rtol: float
    coupled_newton_atol: float
    startup_ramps: int = DEFAULT_STARTUP_RAMPS
    startup_grading_depth: int = DEFAULT_STARTUP_GRADING_DEPTH
    cn_retry_depth: int = DEFAULT_CN_RETRY_DEPTH


def _validate_startup_grading(ramps: int, depth: int, time_substeps: int) -> None:
    if isinstance(ramps, bool) or not isinstance(ramps, int) or ramps < 1:
        raise ValueError("startup_ramps must be a positive integer.")
    if isinstance(depth, bool) or not isinstance(depth, int) or not 0 <= depth <= 30:
        raise ValueError("startup_grading_depth must be an integer between 0 and 30.")
    if ramps > ((1 << 63) - 1 - time_substeps) // (depth + 1):
        raise ValueError("startup_ramps is too large for the native step counter.")


def _validate_cn_retry_depth(depth: int) -> None:
    if isinstance(depth, bool) or not isinstance(depth, int) or not 0 <= depth <= 12:
        raise ValueError("cn_retry_depth must be an integer between 0 and 12.")


@dataclass(frozen=True)
class _ScanMesh:
    """Waveform, rest schedule and spatial mesh of one native call."""

    voltages: torch.Tensor
    times: torch.Tensor
    dt: torch.Tensor
    temperature: torch.Tensor
    rest_time_s: torch.Tensor
    requested_rest_dt_s: torch.Tensor
    rest_steps: int
    rest_dt: torch.Tensor
    domain_length: torch.Tensor
    spatial_grid: dict[str, torch.Tensor]


def _require_uniform_schedule(sparse_batch: CVGraphSparseBatch, label: str) -> None:
    if not (sparse_batch.cycles == sparse_batch.cycles[0]).all() or not (
        sparse_batch.points_per_segment == sparse_batch.points_per_segment[0]
    ).all():
        raise ValueError(
            f"{label} requires all cases to share cycles and points_per_segment."
        )


def _dense_case_diffusion(
    sparse_batch: CVGraphSparseBatch, device: torch.device
) -> torch.Tensor:
    """[cases, max_states] FP64 diffusion; padding and unspecified species get 1e-30."""

    diffusion = torch.full(
        (int(sparse_batch.num_cases), int(sparse_batch.max_states)),
        1.0e-30,
        dtype=torch.float64,
        device=device,
    )
    diffusion[
        sparse_batch.state_case.to(device=device),
        sparse_batch.state_local_index.to(device=device),
    ] = sparse_batch.state_diffusion_m2_per_s.to(device=device, dtype=torch.float64)
    return torch.where(
        diffusion.isnan(),
        torch.tensor(1.0e-30, dtype=torch.float64, device=device),
        diffusion,
    )


def _scan_and_mesh(
    sb: CVGraphSparseBatch,
    *,
    diffusion: torch.Tensor,
    state_mask: torch.Tensor,
    n_cycles: int,
    n_pps: int,
    grid_points: int,
    domain_factor: float,
    grid_growth_factor: float,
    domain_length_override: torch.Tensor | None,
    device: torch.device,
) -> _ScanMesh:
    """Triangular waveform, rest schedule, domain length and geometric mesh."""

    start = sb.e_start_volt.to(device=device, dtype=torch.float64)
    vertex = sb.e_vertex_volt.to(device=device, dtype=torch.float64)
    scan_rate = sb.scan_rate_v_per_s.to(device=device, dtype=torch.float64)
    temperature = sb.temperature_kelvin.to(device=device, dtype=torch.float64)
    rest_time_s = _validate_rest_time_tensor(
        sb.rest_time_s.to(device=device, dtype=torch.float64)
    )
    requested_rest_dt_s = _resolve_rest_dt_tensor(
        sb.rest_dt_s,
        device=device,
        dtype=torch.float64,
        batch_size=int(sb.num_cases),
    )
    waveform = _build_triangular_waveform(
        start,
        vertex,
        scan_rate,
        cycles=n_cycles,
        points_per_segment=n_pps,
        device=device,
    )
    times = waveform["times"]
    rest_steps, rest_dt = _rest_step_schedule(
        rest_time_s, waveform["dt"], requested_rest_dt_s
    )
    total_time = times[:, -1] + rest_time_s
    if domain_length_override is None:
        domain_length = _resolve_domain_length(
            diffusion,
            total_time,
            domain_factor,
            active_mask=state_mask,
        )
    else:
        domain_length = domain_length_override.to(device=device, dtype=torch.float64)
    spatial_grid = _build_spatial_grid(
        int(grid_points),
        domain_length,
        growth_factor=grid_growth_factor,
        device=device,
    )
    return _ScanMesh(
        voltages=waveform["voltages"],
        times=times,
        dt=waveform["dt"],
        temperature=temperature,
        rest_time_s=rest_time_s,
        requested_rest_dt_s=requested_rest_dt_s,
        rest_steps=rest_steps,
        rest_dt=rest_dt,
        domain_length=domain_length,
        spatial_grid=spatial_grid,
    )


def _reaction_tables(
    sb: CVGraphSparseBatch, device: torch.device, bulk: torch.Tensor
) -> dict[str, Any]:
    """Sparse event/edge tables and mass-action index lists, by NativeInputs field."""

    event_case = sb.event_case.to(device=device)
    event_location = sb.event_location_code.to(device=device)
    event_rate_law = sb.event_rate_law_code.to(device=device)
    event_param_row = sb.event_param_row.to(device=device)
    event_reactant = sb.event_reactant_state.to(device=device)
    event_product = sb.event_product_state.to(device=device)
    edge_event = sb.edge_event.to(device=device)
    edge_state = sb.edge_state.to(device=device)
    edge_role = sb.edge_role.to(device=device)
    edge_stoich = sb.edge_stoich.to(device=device, dtype=torch.float64)
    edge_order = sb.edge_order.to(device=device, dtype=torch.float64)
    jac_source_edge = sb.jac_source_edge.to(device=device)
    jac_deriv_edge = sb.jac_deriv_edge.to(device=device)
    bv_params = sb.bv_params.to(device=device, dtype=torch.float64)
    ma_params = sb.mass_action_params.to(device=device, dtype=torch.float64)

    # Prune only private execution lists. Keep the input graph, parameter rows,
    # species slots and batch geometry unchanged for callers and result metadata.
    reachable = reachable_events(bulk, dict(
        event_case=event_case, event_param_row=event_param_row,
        edge_event=edge_event, edge_state=edge_state, edge_role=edge_role,
        edge_order=edge_order, edge_stoich=edge_stoich,
        bv_params=bv_params, mass_action_params=ma_params,
    ), event_rate_law)
    # Retain the original native error path for invalid electrode conditions.
    finite_experiment = (
        torch.isfinite(sb.temperature_kelvin.to(device=device))
        & torch.isfinite(sb.e_start_volt.to(device=device))
        & torch.isfinite(sb.e_vertex_volt.to(device=device))
    )
    reachable |= ~finite_experiment[event_case]
    # Butler-Volmer electrode events; the validator admits no other interface
    # kinetics, so the native "active" and "BV" interface lists coincide.
    interface_events = torch.where(
        (event_location == CONTEXT_CODES["electrode"])
        & (event_rate_law == KINETICS_CODES["butler_volmer"])
        & reachable
    )[0]
    ma_event_mask = (event_rate_law == KINETICS_CODES["mass_action"]) & reachable
    ma_events = torch.where(ma_event_mask)[0]
    ma_edges = ma_event_mask[edge_event]
    ma_edge_indices = torch.where(ma_edges)[0]
    reactant_ma_edge_indices = torch.where(
        (edge_role == EDGE_ROLE_CODES["reactant"]) & ma_edges
    )[0]
    product_ma_edge_indices = torch.where(
        (edge_role == EDGE_ROLE_CODES["product"]) & ma_edges
    )[0]
    jac_ma_pairs = ma_event_mask[edge_event[jac_source_edge]]
    return dict(
        event_case=event_case,
        event_param_row=event_param_row,
        event_reactant=event_reactant,
        event_product=event_product,
        edge_event=edge_event,
        edge_state=edge_state,
        edge_role=edge_role,
        edge_stoich=edge_stoich,
        edge_order=edge_order,
        active_interface_events=interface_events,
        bv_interface_events=interface_events,
        bv_params=bv_params,
        mass_action_params=ma_params,
        all_ma_events=ma_events,
        all_ma_edges=ma_edge_indices,
        all_reactant_edges=reactant_ma_edge_indices,
        all_product_edges=product_ma_edge_indices,
        all_jac_source_edges=jac_source_edge[jac_ma_pairs],
        all_jac_deriv_edges=jac_deriv_edge[jac_ma_pairs],
    )


def _fused_edge_ranges(tables: Mapping[str, Any], device: torch.device) -> dict[str, Any]:
    """Event->edge CSR ranges of the reactant and product mass-action edges."""

    ranges: dict[str, Any] = {}
    for side in ("reactant", "product"):
        start, edges = _native_event_edge_ranges(
            event_count=int(tables["event_case"].numel()),
            edge_event=tables["edge_event"],
            edge_indices=tables[f"all_{side}_edges"],
            device=device,
        )
        ranges[f"fused_{side}_edge_start"] = start
        ranges[f"fused_{side}_edges"] = edges
    return ranges


def build_native_inputs(
    sb: CVGraphSparseBatch,
    *,
    grid_points: int,
    domain_factor: float,
    grid_growth_factor: float,
    time_substeps: int,
    device: torch.device,
    domain_length_override: torch.Tensor | None,
    startup_ramps: int = DEFAULT_STARTUP_RAMPS,
    startup_grading_depth: int = DEFAULT_STARTUP_GRADING_DEPTH,
    cn_retry_depth: int = DEFAULT_CN_RETRY_DEPTH,
) -> tuple[NativeInputs, _ScanMesh]:
    """Assemble the native inputs of ``sb`` on ``device`` (plus its scan/mesh)."""

    if time_substeps < 1:
        raise ValueError("time_substeps must be >= 1.")
    _validate_startup_grading(startup_ramps, startup_grading_depth, time_substeps)
    _validate_cn_retry_depth(cn_retry_depth)
    B = int(sb.num_cases)
    S = int(sb.max_states)
    _require_uniform_schedule(sb, "simulate_cv_sparse")
    n_cycles = int(sb.cycles[0].item())
    n_pps = int(sb.points_per_segment[0].item())

    state_mask = sb.state_mask.to(device=device)
    diffusion = _dense_case_diffusion(sb, device)
    bulk = torch.zeros((B, S), dtype=torch.float64, device=device)
    bulk[sb.state_case.to(device=device), sb.state_local_index.to(device=device)] = (
        sb.state_initial.to(device=device, dtype=torch.float64)
    )
    scan = _scan_and_mesh(
        sb,
        diffusion=diffusion,
        state_mask=state_mask,
        n_cycles=n_cycles,
        n_pps=n_pps,
        grid_points=grid_points,
        domain_factor=domain_factor,
        grid_growth_factor=grid_growth_factor,
        domain_length_override=domain_length_override,
        device=device,
    )
    tables = _reaction_tables(sb, device, bulk)
    state = bulk[:, None, :].expand(B, int(grid_points), S).clone()
    fused_ranges = _fused_edge_ranges(tables, device)
    grid = {
        key: scan.spatial_grid[key].to(device=device, dtype=torch.float64)
        for key in ("lower_coeff", "diag_coeff", "upper_coeff")
        + ("boundary_a0", "boundary_a1", "boundary_a2")
    }
    inputs = NativeInputs(
        state0=state,
        voltages=scan.voltages,
        dt=scan.dt,
        rest_time_s=scan.rest_time_s,
        rest_dt_s=scan.requested_rest_dt_s,
        diffusion=diffusion,
        bulk=bulk,
        **grid,
        **tables,
        **fused_ranges,
        temperature=scan.temperature,
        time_substeps=time_substeps,
        reactant_role=EDGE_ROLE_CODES["reactant"],
        product_role=EDGE_ROLE_CODES["product"],
        concentration_floor=CONCENTRATION_FLOOR,
        faraday_constant=FARADAY_CONSTANT,
        gas_constant=GAS_CONSTANT,
        coupled_newton_max_iters=DEFAULT_COUPLED_NEWTON_MAX_ITERS,
        coupled_newton_min_iters=DEFAULT_COUPLED_NEWTON_MIN_ITERS,
        coupled_newton_rtol=DEFAULT_COUPLED_NEWTON_RTOL,
        coupled_newton_atol=DEFAULT_COUPLED_NEWTON_ATOL,
        startup_ramps=startup_ramps,
        startup_grading_depth=startup_grading_depth,
        cn_retry_depth=cn_retry_depth,
    )
    return inputs, scan


def _decode_result(
    sb: CVGraphSparseBatch,
    scan: _ScanMesh,
    outputs: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    *,
    backend: str,
    time_substeps: int,
    startup_ramps: int,
    startup_grading_depth: int,
    cn_retry_depth: int,
    device: torch.device,
) -> dict[str, Any]:
    """Result dict of one native call: outputs, scan/mesh, stats and metadata."""

    currents, final_state, native_stats = outputs
    stats_cpu = native_stats.detach().cpu()
    if stats_cpu.numel() != len(_NATIVE_STATS):
        raise RuntimeError(
            f"Native CV returned {stats_cpu.numel()} stats; "
            f"expected {len(_NATIVE_STATS)} (native/include/stats.h)."
        )
    B = int(sb.num_cases)
    spatial_grid = scan.spatial_grid
    result: dict[str, Any] = {
        "times_s": scan.times,
        "voltage_v": scan.voltages,
        "current_density_a_per_m2": currents,
        "final_state_mol_per_m3": final_state,
        "batch_size": torch.tensor(B, device=device),
        "grid_dx_m": spatial_grid["electrode_spacing_m"],
        "grid_spacing_m": spatial_grid["segment_spacing_m"],
        "grid_x_m": spatial_grid["grid_x_m"],
        "domain_length_m": scan.domain_length.to(dtype=torch.float64, device=device),
        "time_substeps": torch.tensor(time_substeps, device=device),
        "startup_ramps": torch.tensor(startup_ramps, device=device),
        "startup_grading_depth": torch.tensor(startup_grading_depth, device=device),
        "cn_retry_depth": torch.tensor(cn_retry_depth, device=device),
        "rest_time_s": scan.rest_time_s,
        "rest_steps": torch.tensor(scan.rest_steps, device=device),
        "rest_dt_s": scan.rest_dt,
        "simulation_loop_backend": backend,
        "case_names": sb.case_names,
        "graph_names": sb.graph_names,
        "state_ids": sb.state_ids,
        "event_ids": sb.event_ids,
        "sparse_reaction_batch": sb,
    }
    for slot, (_, key, _) in enumerate(_NATIVE_STATS):
        result[key] = torch.tensor(int(stats_cpu[slot].item()), device=device)
    flat_state = final_state.reshape(B, -1)
    finite_state = torch.isfinite(flat_state)
    safe_state = torch.where(
        finite_state,
        flat_state,
        torch.zeros_like(flat_state),
    )
    result["state_finite_mask"] = finite_state.all(dim=1)
    result["max_concentration_mol_per_m3"] = safe_state.amax(dim=1)
    result["min_concentration_mol_per_m3"] = safe_state.amin(dim=1)
    return result


def simulate_cv_sparse(
    sparse_batch: CVGraphSparseBatch,
    *,
    grid_points: int = 96,
    domain_factor: float = 8.0,
    grid_growth_factor: float = 1.03,
    time_substeps: int = 1,
    device: torch.device | str = "cpu",
    domain_length_override: torch.Tensor | None = None,
    startup_ramps: int = DEFAULT_STARTUP_RAMPS,
    startup_grading_depth: int = DEFAULT_STARTUP_GRADING_DEPTH,
    cn_retry_depth: int = DEFAULT_CN_RETRY_DEPTH,
    return_surface_concentration: bool = False,
) -> dict[str, Any]:
    """Run the native CV loop. CPU surface recording returns [cases, samples, species] in mol/m³."""

    device = torch.device(device)
    if return_surface_concentration and device.type != "cpu":
        raise ValueError("Electrode-boundary concentration recording requires the CPU solver.")
    inputs, scan = build_native_inputs(
        sparse_batch,
        grid_points=grid_points,
        domain_factor=domain_factor,
        grid_growth_factor=grid_growth_factor,
        time_substeps=time_substeps,
        device=device,
        domain_length_override=domain_length_override,
        startup_ramps=startup_ramps,
        startup_grading_depth=startup_grading_depth,
        cn_retry_depth=cn_retry_depth,
    )
    # Imported at call time so that patching ``cuEChem.sim.native`` (as kinetics does) takes effect.
    if device.type == "cuda":
        backend, label = "native_cuda_full", "native CUDA full loop"
        from .native import simulate_sparse_cv_cuda as simulate_sparse_cv_native
    else:
        backend, label = "native_cpu_full", "native CPU full loop"
        if return_surface_concentration:
            from .native import simulate_sparse_cv_cpu_with_surface as simulate_sparse_cv_native
        else:
            from .native import simulate_sparse_cv_cpu as simulate_sparse_cv_native
    try:
        outputs = simulate_sparse_cv_native(inputs)
    except Exception as exc:
        raise _NativeLoopUnavailable(
            "simulation_loop_backend='native' cannot be used for this sparse "
            f"simulation: {label} is unavailable: {type(exc).__name__}: {exc}."
        ) from exc
    result = _decode_result(
        sparse_batch,
        scan,
        outputs[:3],
        backend=backend,
        time_substeps=time_substeps,
        startup_ramps=startup_ramps,
        startup_grading_depth=startup_grading_depth,
        cn_retry_depth=cn_retry_depth,
        device=device,
    )
    if return_surface_concentration:
        result["surface_concentration_mol_per_m3"] = outputs[3]
    return result
