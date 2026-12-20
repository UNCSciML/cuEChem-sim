"""One-pass mesh/time planning from graph scales, without trial simulations.

The estimates are diagnostics, not error bounds. In particular, a nonlinear
reaction scale depends on an estimated concentration envelope. Offline
convergence measurements must establish the useful range of any policy.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Sequence

from .constants import FARADAY_CONSTANT, GAS_CONSTANT
from .mechanism import CVGraphCase, MechanismGraphValidator


class ResolutionWarning(UserWarning):
    """A bounded resolution plan leaves a numerical target or range unresolved."""


@dataclass(frozen=True)
class ResolutionPolicy:
    """Bounded candidate policy; these controls never trigger additional solves.

    ``near_surface_spacing_fraction`` limits h(x)/length at the characteristic
    diffusion/reaction length. ``chemical_step_limit`` targets dt*||J||. Both
    are heuristic targets; unmet targets are returned explicitly. A mesh that
    is finer than a case's spacing target tightens its voltage-step target.
    Up to four
    times the original scan substeps may fit the total nominal work budget when
    rest dominates. The default nominal work budget is 1.8 times the original,
    reserving empirical runtime headroom; an explicit budget may be at most 2.
    Rounded rest counts are included in that budget. The
    scan-rate interval is a candidate calibration range, not a success guarantee.
    """

    near_surface_spacing_fraction: float = 0.20
    chemical_step_limit: float = 1.0
    voltage_step_limit: float = 0.25
    max_grid_growth_factor: float = 1.12
    max_time_substeps_factor: int = 4
    max_work_factor: float = 1.8
    regular_scan_rate_min_v_per_s: float = 0.1
    candidate_scan_rate_min_v_per_s: float = 0.01
    candidate_scan_rate_max_v_per_s: float = 100.0

    def __post_init__(self) -> None:
        for name in (
            "near_surface_spacing_fraction", "chemical_step_limit", "voltage_step_limit",
            "max_grid_growth_factor", "max_work_factor",
            "regular_scan_rate_min_v_per_s",
            "candidate_scan_rate_min_v_per_s", "candidate_scan_rate_max_v_per_s",
        ):
            _positive(getattr(self, name), name)
        if not 1.0 <= self.max_grid_growth_factor <= 1.12:
            raise ValueError("max_grid_growth_factor must be between 1 and 1.12.")
        if not 1.0 <= self.max_work_factor <= 2.0:
            raise ValueError("max_work_factor must be between 1 and 2.")
        if (isinstance(self.max_time_substeps_factor, bool)
                or not isinstance(self.max_time_substeps_factor, int)
                or not 1 <= self.max_time_substeps_factor <= 4):
            raise ValueError("max_time_substeps_factor must be an integer between 1 and 4.")
        if not (self.candidate_scan_rate_min_v_per_s
                <= self.regular_scan_rate_min_v_per_s
                <= self.candidate_scan_rate_max_v_per_s):
            raise ValueError("Scan-rate bounds must be ordered.")


@dataclass(frozen=True)
class CaseResolutionDiagnostics:
    """Physical scales and unresolved targets for one case in a shared plan."""

    case_name: str
    scan_rate_v_per_s: float
    chemical_rate_scale_per_s: float
    concentration_reference_mol_per_m3: float
    voltage_timescale_s: float
    reaction_timescale_s: float
    target_length_m: float
    domain_length_m: float
    first_spacing_m: float
    local_spacing_ratio: float
    required_time_substeps: int | None
    selected_dt_s: float
    chemical_step_number: float
    voltage_step_number: float
    mesh_time_factor: float
    effective_voltage_step_limit: float
    rest_step_cap_s: float
    rest_chemical_step_number: float
    limiting_reasons: tuple[str, ...]
    notes: tuple[str, ...]


@dataclass(frozen=True)
class ResolutionPlan:
    """Settings for one solve, with original output waveform and node count.

    Work sums nominal native steps over the configured CPU chunks or CUDA
    microbatches, excluding retries and per-step solver cost. Consequently
    ``estimated_work_ratio`` is not a wall-clock guarantee.
    """

    grid_growth_factor: float
    time_substeps: int
    rest_dt_s: tuple[float, ...]
    baseline_native_steps: int
    estimated_native_steps: int
    estimated_work_ratio: float
    cases: tuple[CaseResolutionDiagnostics, ...]
    resolution_limited: bool
    policy_version: str = "graph-scales-v5"


def _finite(value: Any, name: str) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError, RuntimeError) as exc:
        raise ValueError(f"{name} must be a finite scalar.") from exc
    if isinstance(value, bool) or not math.isfinite(result):
        raise ValueError(f"{name} must be a finite scalar.")
    return result


def _positive(value: Any, name: str) -> float:
    result = _finite(value, name)
    if result <= 0.0:
        raise ValueError(f"{name} must be positive.")
    return result


def _nonnegative(value: Any, name: str) -> float:
    result = _finite(value, name)
    if result < 0.0:
        raise ValueError(f"{name} must be non-negative.")
    return result


def _chemistry_scale(case: CVGraphCase) -> tuple[float, float, list[str], list[str]]:
    """Bound ||J||_infinity conditional on each c_i <= sum(initial c_i).

    The bound is concentration-independent for first-order sides. Taking
    absolute contributions before summation avoids cancellation between events.
    This uses stoichiometry and order independently, including repeated edges.
    """

    concentration = sum(_nonnegative(s.initial, f"{s.id}.initial")
                        for s in case.graph.states)
    reference = max(concentration, 1.0e-12)
    row_sums = {s.id: 0.0 for s in case.graph.states}
    notes: list[str] = []
    limits: list[str] = []
    nonlinear = False
    for event in case.graph.events:
        if event.kinetics != "mass_action":
            continue
        net = {s.id: 0.0 for s in case.graph.states}
        for sign, participants in ((-1.0, event.inputs), (1.0, event.outputs)):
            for part in participants:
                net[part.state] += sign * _positive(part.nu, f"{event.id}.stoichiometry")
        derivative_sum = 0.0
        for participants, rate_name in ((event.inputs, "k_forward_per_s"),
                                        (event.outputs, "k_backward_per_s")):
            rate = _nonnegative(event.parameters.get(rate_name, 0.0),
                                f"{event.id}.{rate_name}")
            orders = [_nonnegative(p.nu if p.order is None else p.order,
                                   f"{event.id}.order") for p in participants]
            if rate == 0.0:
                continue
            if any(not order.is_integer() for order in orders):
                limits.append("fractional_reaction_order_outside_calibration")
            if any(order == 0.0 for order in orders) or not orders:
                limits.append("zero_reaction_order_outside_calibration")
            if any(0.0 < order < 1.0 for order in orders):
                derivative_sum = math.inf  # derivative is unbounded at c=0
                continue
            total_order = sum(orders)
            nonlinear |= total_order > 1.0
            if total_order > 0.0:
                try:
                    derivative_sum += rate * total_order * reference ** (total_order - 1.0)
                except OverflowError:
                    derivative_sum = math.inf
        for state_id, stoich in net.items():
            if stoich != 0.0:
                row_sums[state_id] += abs(stoich) * derivative_sum
    if nonlinear:
        notes.append("nonlinear_scale_assumes_each_concentration_below_initial_total")
    rate_scale = max(row_sums.values(), default=0.0)
    return rate_scale, reference, notes, limits


def _first_spacing_ratio(nodes: int, growth: float) -> float:
    """h0/L, evaluated accurately for growth close to one."""

    if growth == 1.0:
        return 1.0 / (nodes + 1)
    exponent = (nodes + 1) * math.log(growth)
    return 0.0 if exponent > 700.0 else (growth - 1.0) / math.expm1(exponent)


def _select_growth(nodes: int, original: float, length_ratio: float,
                   policy: ResolutionPolicy) -> float:
    """Smallest permitted growth satisfying h(length)/length, if feasible.

    For a geometric mesh h(x)=h0+(q-1)x. A very large q eventually makes the
    spacing at the characteristic length coarser again, so locate the minimum
    before bisecting instead of assuming that more stretching always helps.
    """

    upper = max(original, policy.max_grid_growth_factor)
    if not math.isfinite(length_ratio):
        # An unbounded kinetic scale supplies no resolvable target. Preserve
        # the user's grid instead of introducing severe diffusion stiffness.
        return original
    def ratio(q: float) -> float:
        return length_ratio * _first_spacing_ratio(nodes, q) + q - 1.0
    if ratio(original) <= policy.near_surface_spacing_fraction or upper == original:
        return original
    left, right = original, upper
    for _ in range(64):
        q1, q2 = left + (right - left) / 3.0, right - (right - left) / 3.0
        if ratio(q1) < ratio(q2):
            right = q2
        else:
            left = q1
    best = (left + right) / 2.0
    if ratio(best) > policy.near_surface_spacing_fraction:
        return best
    left, right = original, best
    for _ in range(64):
        mid = (left + right) / 2.0
        if ratio(mid) <= policy.near_surface_spacing_fraction:
            right = mid
        else:
            left = mid
    return right


def _nominal_steps(raw: Sequence[dict[str, Any]], rest_dts: Sequence[float],
                   substeps: int, scan_steps: int, chunk_size: int) -> int:
    """Nominal steps by chunk, excluding startup grading and rejected-step retries."""

    total = 0
    for start in range(0, len(raw), chunk_size):
        end = min(start + chunk_size, len(raw))
        rest_steps = math.ceil(max(raw[index]["rest"] / rest_dts[index]
                                   for index in range(start, end)))
        total += substeps * (scan_steps + rest_steps)
    return total


def plan_cv_resolution(cases: Sequence[CVGraphCase], config: Any,
                       policy: ResolutionPolicy | None = None) -> ResolutionPlan:
    """Choose a bounded shared mesh/time plan using only scalar input algebra.

    ``config`` supplies grid_points, grid_growth_factor, domain_factor and
    time_substeps, allowing both CPU and CUDA runtime configs. Optional chunk_size
    or max_cases_per_solve determines the nominal aggregate work. Output points and
    grid-node count remain unchanged. Voltage resolution may increase substeps
    at any rate; extra chemical substeps are restricted to slow scans. Rest
    intervals preserve the original requested effective rest-step cap.
    """

    if policy is None:
        policy = getattr(config, "resolution_policy", None)
    policy = ResolutionPolicy() if policy is None else policy
    if not isinstance(policy, ResolutionPolicy):
        raise TypeError("policy must be a ResolutionPolicy instance or None.")
    if not cases:
        raise ValueError("Resolution planning requires at least one case.")
    nodes, base_substeps = config.grid_points, config.time_substeps
    for name, value in (("grid_points", nodes), ("time_substeps", base_substeps)):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{name} must be a positive integer.")
    original_growth = _positive(config.grid_growth_factor, "grid_growth_factor")
    if original_growth < 1.0:
        raise ValueError("grid_growth_factor must be >= 1.")
    domain_factor = _positive(config.domain_factor, "domain_factor")
    schedule = (cases[0].experiment.cycles, cases[0].experiment.points_per_segment)
    for name, value in zip(("cycles", "points_per_segment"), schedule):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{name} must be a positive integer.")
    raw: list[dict[str, Any]] = []
    required = base_substeps
    for case in cases:
        MechanismGraphValidator().validate(case.graph)
        exp = case.experiment
        if (exp.cycles, exp.points_per_segment) != schedule:
            raise ValueError("Resolution planning requires uniform cycles and points_per_segment.")
        rate = _positive(exp.scan_rate_v_per_s, "scan_rate_v_per_s")
        temperature = _positive(exp.temperature_kelvin, "temperature_kelvin")
        start, vertex = _finite(exp.e_start_volt, "e_start_volt"), _finite(exp.e_vertex_volt, "e_vertex_volt")
        window = abs(start - vertex)
        if window == 0.0:
            raise ValueError("Resolution planning requires a nonzero potential window.")
        dt = window / (rate * exp.points_per_segment)
        rest = _nonnegative(exp.rest_time_s, "rest_time_s")
        rest_dt = _positive(exp.rest_dt_s, "rest_dt_s")
        if rest_dt < 1.0e-30:
            raise ValueError("Automatic resolution requires rest_dt_s >= 1e-30 (the native floor).")
        diffusion = [_positive(s.diffusion_m2_per_s, f"{s.id}.diffusion_m2_per_s")
                     for s in case.graph.states]
        if not diffusion:
            raise ValueError("Resolution planning requires at least one species.")
        electrons = [_positive(e.parameters["n_electrons"], f"{e.id}.n_electrons")
                     for e in case.graph.events if e.kinetics == "butler_volmer"]
        voltage_time = GAS_CONSTANT * temperature / (max(electrons, default=1.0) * FARADAY_CONSTANT * rate)
        chemistry, reference, notes, limits = _chemistry_scale(case)
        reaction_time = 1.0 / chemistry if chemistry > 0.0 else math.inf
        length = math.sqrt(min(diffusion) * min(voltage_time, reaction_time))
        domain = domain_factor * math.sqrt(max(diffusion) * (2 * exp.cycles * window / rate + rest))
        step_number = dt * chemistry / policy.chemical_step_limit
        voltage_step_number = dt / (voltage_time * policy.voltage_step_limit)
        chemical_needed = max(base_substeps, math.ceil(step_number)) if math.isfinite(step_number) else None
        voltage_needed = max(base_substeps, math.ceil(voltage_step_number)) if math.isfinite(voltage_step_number) else None
        needed = (max(chemical_needed, voltage_needed)
                  if chemical_needed is not None and voltage_needed is not None else None)
        maximum = policy.max_time_substeps_factor * base_substeps
        required = max(required, voltage_needed if voltage_needed is not None else maximum)
        if rate < policy.regular_scan_rate_min_v_per_s:
            required = max(required, chemical_needed if chemical_needed is not None else maximum)
        if not policy.candidate_scan_rate_min_v_per_s <= rate <= policy.candidate_scan_rate_max_v_per_s:
            limits.append("scan_rate_outside_candidate_calibration_range")
        if original_growth > policy.max_grid_growth_factor:
            limits.append("original_grid_growth_exceeds_policy_limit")
        raw.append(dict(case_name=case.name, scan_rate_v_per_s=rate,
                        chemical_rate_scale_per_s=chemistry,
                        concentration_reference_mol_per_m3=reference,
                        voltage_timescale_s=voltage_time, reaction_timescale_s=reaction_time,
                        target_length_m=length, domain_length_m=domain,
                        required_time_substeps=needed, dt=dt, rest=rest, rest_dt=rest_dt,
                        limiting_reasons=limits, notes=notes))
    worst_ratio = max(r["domain_length_m"] / r["target_length_m"]
                      if r["target_length_m"] > 0.0 else math.inf for r in raw)
    growth = _select_growth(nodes, original_growth, worst_ratio, policy)
    # Shared or user-requested meshes can be much finer than an individual
    # case needs. Tighten its temporal target to avoid relying on cancellation
    # of spatial and temporal errors. This is an offline-calibrated heuristic,
    # not an explicit-diffusion stability condition or an error bound.
    spacing_ratio = _first_spacing_ratio(nodes, growth)
    desired_hrel = policy.near_surface_spacing_fraction - (growth - 1.0)
    for r in raw:
        length = r["target_length_m"]
        factor = 1.0
        if desired_hrel > 0.0 and math.isfinite(length) and length > 0.0:
            hrel = r["domain_length_m"] * spacing_ratio / length
            if math.isfinite(hrel) and hrel >= 0.0:
                factor = math.sqrt(min(1.0, hrel / desired_hrel))
        effective_limit = policy.voltage_step_limit * factor
        voltage_requirement = (r["dt"] / r["voltage_timescale_s"] / effective_limit
                               if effective_limit > 0.0 else math.inf)
        voltage_needed = (max(base_substeps, math.ceil(voltage_requirement))
                          if math.isfinite(voltage_requirement) else None)
        existing_needed = r["required_time_substeps"]
        r["required_time_substeps"] = (max(existing_needed, voltage_needed)
                                      if existing_needed is not None and voltage_needed is not None else None)
        r["mesh_time_factor"] = factor
        r["effective_voltage_step_limit"] = effective_limit
        required = max(required, voltage_needed if voltage_needed is not None else maximum)
    scan_steps = 2 * schedule[0] * schedule[1]
    chunk_size = getattr(config, "chunk_size", None)
    if chunk_size is None:
        chunk_size = getattr(config, "max_cases_per_solve", None)
    if chunk_size is None:
        chunk_size = len(raw)
    if isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or chunk_size < 1:
        raise ValueError("The configured solve chunk size must be a positive integer or None.")
    original_rest_dts = tuple(r["rest_dt"] for r in raw)
    baseline_steps = _nominal_steps(raw, original_rest_dts, base_substeps, scan_steps, chunk_size)
    # Rounding makes m*ceil(rest_work/m) nonmonotone. Test candidate integer
    # schedules directly rather than assuming a proportional scan-step budget.
    cap = min(required, policy.max_time_substeps_factor * base_substeps)
    budget = policy.max_work_factor * baseline_steps
    for selected in range(cap, base_substeps - 1, -1):
        rest_dts = (original_rest_dts if selected == base_substeps else
                    tuple(dt * selected / base_substeps for dt in original_rest_dts))
        selected_steps = _nominal_steps(raw, rest_dts, selected, scan_steps, chunk_size)
        if selected_steps <= budget:
            break
    diagnostics = []
    for r in raw:
        spacing = r["domain_length_m"] * _first_spacing_ratio(nodes, growth)
        local_ratio = spacing / r["target_length_m"] + growth - 1.0 if r["target_length_m"] > 0.0 else math.inf
        chemical_number = r["dt"] * r["chemical_rate_scale_per_s"] / selected
        voltage_number = r["dt"] / (selected * r["voltage_timescale_s"])
        # A per-case upper bound remains valid when CPU/CUDA chunking changes
        # the shared rest count; the unsplit batch's actual dt need not do so.
        rest_step_cap = min(r["rest"], r["rest_dt"] * selected / base_substeps) / selected
        rest_chemical_number = (rest_step_cap * r["chemical_rate_scale_per_s"]
                                if rest_step_cap > 0.0 else 0.0)
        if local_ratio > policy.near_surface_spacing_fraction * (1.0 + 1.0e-12):
            r["limiting_reasons"].append("spatial_resolution_target_unmet")
        if chemical_number > policy.chemical_step_limit * (1.0 + 1.0e-12):
            r["limiting_reasons"].append("chemical_timestep_target_unmet")
        if voltage_number > r["effective_voltage_step_limit"] * (1.0 + 1.0e-12):
            r["limiting_reasons"].append("voltage_timestep_target_unmet")
        if rest_chemical_number > policy.chemical_step_limit * (1.0 + 1.0e-12):
            r["limiting_reasons"].append("rest_chemical_timestep_target_unmet")
        diagnostics.append(CaseResolutionDiagnostics(
            **{key: value for key, value in r.items()
               if key not in {"dt", "rest", "rest_dt", "limiting_reasons", "notes"}},
            first_spacing_m=spacing, local_spacing_ratio=local_ratio,
            selected_dt_s=r["dt"] / selected, chemical_step_number=chemical_number,
            voltage_step_number=voltage_number, rest_step_cap_s=rest_step_cap,
            rest_chemical_step_number=rest_chemical_number,
            limiting_reasons=tuple(dict.fromkeys(r["limiting_reasons"])), notes=tuple(r["notes"])))
    return ResolutionPlan(
        grid_growth_factor=growth, time_substeps=selected, rest_dt_s=rest_dts,
        baseline_native_steps=baseline_steps, estimated_native_steps=selected_steps,
        estimated_work_ratio=selected_steps / baseline_steps, cases=tuple(diagnostics),
        resolution_limited=any(d.limiting_reasons for d in diagnostics))
