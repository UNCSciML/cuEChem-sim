"""Batched homogeneous chemical evolution before electrode rest and CV.

The solver uses FP64 PyTorch operations on the requested CPU or CUDA device.
Three-stage, fifth-order Radau IIA is L-stable; step doubling supplies an error
estimate without introducing an explicit stability restriction for stiff rates.
Each batch lane has its own time, step size, Newton convergence and rejection
state. Python constructs graph metadata and coordinates iterations, but never
integrates individual graphs or transfers intermediate concentrations to CPU.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, replace
import math
from numbers import Integral, Real
from typing import Sequence, TypeVar

import torch

from .compiler import _scalar_value
from .chemical_cache import ChemicalPreparationCache
from .constants import CONCENTRATION_FLOOR
from .mechanism import CVGraphCase, MechanismGraph, MechanismGraphValidator


class ChemicalIntegrationError(RuntimeError):
    """Pre-CV chemistry failed integration or concentration/conservation checks."""


def _nonnegative(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite nonnegative number.")
    value = float(value)
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be a finite nonnegative number.")
    return value


def _positive_integer(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
        raise ValueError(f"{name} must be a positive integer.")
    return int(value)


_GraphOrCase = TypeVar("_GraphOrCase", MechanismGraph, CVGraphCase)


@dataclass
class _PreparedWait:
    index: int
    initial: list[float]
    directions: list[list[float]]
    orders: list[list[float]]
    constants: list[float]
    elementary: list[bool]
    scale: float
    end: float
    source_indices: tuple[int, ...] = ()


def _check_cache(cache: ChemicalPreparationCache | None) -> None:
    if cache is not None and not isinstance(cache, ChemicalPreparationCache):
        raise TypeError("cache must be a ChemicalPreparationCache instance or None.")


def _cache_key(
    case: _PreparedWait, device: torch.device, rtol: float, atol: float, max_steps: int,
) -> tuple:
    """Snapshot every normalized input to the ODE, excluding caller metadata."""
    return (
        "radau-iia-fp64-v1", str(device), tuple(case.initial),
        tuple(tuple(row) for row in case.directions),
        tuple(tuple(row) for row in case.orders), tuple(case.constants),
        tuple(case.elementary), case.scale, case.end, CONCENTRATION_FLOOR,
        rtol, atol, max_steps,
    )


def _replace_initials(results: list, index: int, values: Sequence[float]) -> None:
    result = results[index]
    graph = result.graph if isinstance(result, CVGraphCase) else result
    graph = replace(graph, states=tuple(
        replace(state, initial=float(value)) for state, value in zip(graph.states, values)
    ))
    results[index] = replace(result, graph=graph) if isinstance(result, CVGraphCase) else graph


def _group_prepared_by_kinetics(
    prepared: Sequence[_PreparedWait], batch_size: int,
) -> Sequence[_PreparedWait]:
    """Order similar chemical workloads without changing chunk widths or padding."""
    if len(prepared) <= batch_size:
        return prepared
    first = prepared[0]
    if any(len(case.initial) != len(first.initial)
           or case.directions != first.directions or case.orders != first.orders
           or case.elementary != first.elementary for case in prepared[1:]):
        return prepared

    def log_factor(values: Sequence[float]) -> float | None:
        # log(max(1, sum(values))), without overflowing a finite large sum.
        if any(not math.isfinite(value) for value in values):
            return None
        largest = max(values, default=0.0)
        if largest == 0:
            return 0.0
        return max(0.0, math.log(largest) + math.log(sum(value / largest for value in values)))

    factors = []
    for direction, orders in zip(first.directions, first.orders):
        stoich_factor = log_factor([abs(value) for value in direction])
        order_factor = log_factor(orders)
        if stoich_factor is None or order_factor is None:
            return prepared  # Preserve integration's existing nonfinite error reporting.
        factors.append(stoich_factor + order_factor)
    proxies = []
    for case in prepared:
        sides = [math.log(rate) + factor for rate, factor in zip(case.constants, factors) if rate > 0]
        if not sides:
            return prepared  # Scaled rates may underflow to zero for extreme inputs.
        proxy = math.log(case.end) + max(sides)
        if not math.isfinite(proxy):
            return prepared
        proxies.append(proxy)
    # Small spreads do not justify sorting. This is a conservative policy guard,
    # not a stiffness estimate or a claim that 100 is an optimal threshold.
    if max(proxies) - min(proxies) < math.log(100.0):
        return prepared
    return [case for _, case in sorted(zip(proxies, prepared), key=lambda pair: pair[0])]


def _prepare_graph(graph: MechanismGraph, index: int, end: float) -> _PreparedWait | None:
    MechanismGraphValidator().validate(graph)
    initial = [
        _nonnegative(_scalar_value(state.initial), f"{state.id}.initial")
        for state in graph.states
    ]
    chemical = [event for event in graph.events if event.event_class == "chemical"]
    if not chemical:
        return None
    state_indices = {state.id: i for i, state in enumerate(graph.states)}
    directions, orders, constants, elementary = [], [], [], []
    for event in chemical:
        stoich = [0.0] * len(initial)
        event_sides = []
        for participants, sign, key in (
            (event.inputs, -1, "k_forward_per_s"),
            (event.outputs, 1, "k_backward_per_s"),
        ):
            constant = _nonnegative(
                _scalar_value(event.parameters.get(key, 0.0)), f"{event.id}.{key}"
            )
            exponents = [0.0] * len(initial)
            polynomial = True
            for part in participants:
                nu = _nonnegative(part.nu, f"{event.id}.{part.state}.nu")
                order = _nonnegative(
                    part.nu if part.order is None else part.order,
                    f"{event.id}.{part.state}.order",
                )
                i = state_indices[part.state]
                stoich[i] += sign * nu
                exponents[i] += order
                polynomial &= order in (0, 1, 2)
            event_sides.append((constant, exponents, polynomial and sum(exponents) <= 2))
        for sign, (constant, exponents, polynomial) in zip((1, -1), event_sides):
            if constant > 0 and any(stoich):
                directions.append([sign * value for value in stoich])
                orders.append(exponents)
                constants.append(constant)
                elementary.append(polynomial)
    # A missing elementary reactant cannot be supplied by roundoff. Find every
    # direction reachable from the exact initial support before assembling the
    # implicit system, so dormant chemistry cannot couple its Jacobian into it.
    # General orders retain the existing concentration-floor law and therefore
    # may run even with all participants absent. Propagating every nonzero
    # stoichiometric/order participant is conservative for custom reaction orders.
    reachable = [value != 0 for value in initial]
    enabled = [False] * len(directions)
    changed = True
    while changed:
        changed = False
        for side, (direction, exponents, polynomial) in enumerate(
            zip(directions, orders, elementary)
        ):
            if enabled[side] or (polynomial and any(
                order > 0 and not reachable[i] for i, order in enumerate(exponents)
            )):
                continue
            enabled[side] = True
            for i, (stoich, order) in enumerate(zip(direction, exponents)):
                if (stoich != 0 or order > 0) and not reachable[i]:
                    reachable[i] = True
                    changed = True
    directions = [row for row, keep in zip(directions, enabled) if keep]
    orders = [row for row, keep in zip(orders, enabled) if keep]
    constants = [value for value, keep in zip(constants, enabled) if keep]
    elementary = [value for value, keep in zip(elementary, enabled) if keep]
    if not directions:
        return None
    scale = max(initial, default=0.0) or 1.0
    try:
        constants = [k * scale ** (sum(order) - 1)
                     for k, order in zip(constants, orders)]
        if not all(math.isfinite(k) for k in constants) or not math.isfinite(CONCENTRATION_FLOOR / scale):
            raise ArithmeticError("nonfinite scaled rates or concentration floor")
    except (ArithmeticError, ValueError) as exc:
        raise ChemicalIntegrationError(f"Scaled chemical rates overflow for model {index}.") from exc
    return _PreparedWait(index, initial, directions, orders, constants, elementary, scale, end)


class _MassActionSystem:
    """Padded heterogeneous systems; tensor axes are batch, stage, species, side."""

    def __init__(self, prepared: Sequence[_PreparedWait], device: torch.device):
        self.prepared = prepared
        self.n = max(len(case.initial) for case in prepared)
        sides = max(len(case.constants) for case in prepared)
        initial, directions, orders, constants, elementary, scales, floors, ends = ([] for _ in range(8))
        for case in prepared:
            n = len(case.initial)
            r = len(case.constants)
            initial.append([value / case.scale for value in case.initial] + [0.] * (self.n - n))
            directions.append([row + [0.] * (self.n - n) for row in case.directions]
                              + [[0.] * self.n for _ in range(sides - r)])
            orders.append([row + [0.] * (self.n - n) for row in case.orders]
                          + [[0.] * self.n for _ in range(sides - r)])
            constants.append(case.constants + [0.] * (sides - r))
            elementary.append(case.elementary + [True] * (sides - r))
            scales.append(case.scale)
            floors.append(CONCENTRATION_FLOOR / case.scale)
            ends.append(case.end)
        def tensor(values):
            return torch.tensor(values, device=device, dtype=torch.float64)
        self.initial = tensor(initial)
        self.directions = tensor(directions).transpose(1, 2)
        self.orders = tensor(orders).transpose(1, 2)[:, None]
        self.constants = tensor(constants)[:, None]
        self.elementary = torch.tensor(elementary, device=device, dtype=torch.bool)[:, None, None]
        self.scales = tensor(scales)
        self.floors = tensor(floors)[:, None, None, None]
        self.ends = tensor(ends)
        self.device = device

    def rhs_and_jacobian(self, y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Evaluate rates and analytic Jacobians, including exact polynomial zeros."""
        values = torch.where(self.elementary, y[..., None].clamp_min(0),
                             torch.maximum(y[..., None], self.floors))
        powers = values.pow(self.orders)
        rates = self.constants * powers.prod(dim=-2)
        rhs = torch.einsum("bnr,bsr->bsn", self.directions, rates)
        # Product-except-self avoids dividing a zero rate by a zero concentration.
        # It also handles repeated participants and fractional reaction orders.
        one = torch.ones_like(powers[..., :1, :])
        prefix = torch.cat((one, powers.cumprod(dim=-2)[..., :-1, :]), dim=-2)
        suffix = torch.cat((powers.flip((-2,)).cumprod(dim=-2).flip((-2,))[..., 1:, :], one), dim=-2)
        exponent = torch.where(self.orders > 0, self.orders - 1, 0)
        derivatives = (self.constants[..., None, :] * self.orders * values.pow(exponent)
                       * prefix * suffix)
        differentiable = torch.where(self.elementary, y[..., None] >= 0,
                                     y[..., None] > self.floors)
        derivatives = torch.where(differentiable, derivatives, 0)
        jacobian = torch.einsum("bmr,bsnr->bsmn", self.directions, derivatives)
        return rhs, jacobian

    def fail(self, mask: torch.Tensor, message: str) -> None:
        indices = mask.nonzero().flatten().cpu().tolist()
        models = sorted(index for i in indices
                        for index in (self.prepared[i].source_indices or (self.prepared[i].index,)))
        raise ChemicalIntegrationError(f"{message} Model indices: {models[:16]}.")


def _radau_step(
    system: _MassActionSystem, y: torch.Tensor, step: torch.Tensor,
    tableau: torch.Tensor, identity: torch.Tensor, rtol: float, atol: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """One implicit step, solving every lane's three stages together on device."""
    batch, n = y.shape
    z = torch.zeros((batch, 3, n), dtype=y.dtype, device=y.device)
    converged = step == 0
    healthy = torch.ones_like(converged)
    for _ in range(10):
        stage = y[:, None] + z
        rhs, jacobian = system.rhs_and_jacobian(stage)
        residual = z - step[:, None, None] * torch.einsum("ij,bjn->bin", tableau, rhs)
        # Blocks (i,j): I delta_ij - h A_ij J(stage_j).
        matrix = identity - (step[:, None, None, None, None]
                             * tableau[None, :, None, :, None]
                             * jacobian[:, None].permute(0, 1, 3, 2, 4)).reshape(batch, 3 * n, 3 * n)
        finite = (torch.isfinite(matrix).flatten(1).all(dim=1)
                  & torch.isfinite(residual).flatten(1).all(dim=1))
        healthy &= finite
        active = healthy & ~converged
        matrix = torch.where(active[:, None, None], matrix, identity)
        residual = torch.where(active[:, None, None], residual, 0)
        correction, info = torch.linalg.solve_ex(matrix, -residual.reshape(batch, 3 * n, 1),
                                                check_errors=False)
        correction = correction.reshape(batch, 3, n)
        healthy &= (info == 0) & torch.isfinite(correction).flatten(1).all(dim=1)
        correction = torch.where(healthy[:, None, None], correction, 0)
        z = z + correction
        weight = atol + rtol * torch.maximum(y[:, None].abs(), (y[:, None] + z).abs())
        # Newton error is well below the local discretization error budget.
        converged |= healthy & ((correction.abs() / weight).amax(dim=(-2, -1)) <= .03)
        if bool((converged | ~healthy).all()):
            break
    return y + z[:, -1], converged & healthy


def _integrate_chunk(
    prepared: Sequence[_PreparedWait], device: torch.device, rtol: float, atol: float,
    max_steps: int,
) -> list[list[float]]:
    system = _MassActionSystem(prepared, device)
    y = system.initial.clone()
    rhs, jacobian = system.rhs_and_jacobian(y[:, None])
    invalid = (~torch.isfinite(rhs).flatten(1).all(dim=1)
               | ~torch.isfinite(jacobian).flatten(1).all(dim=1))
    if bool(invalid.any()):
        system.fail(invalid, "Nonfinite initial chemical rates or Jacobian.")
    running = rhs.abs().amax(dim=(-2, -1)) > 0
    time = torch.where(running, torch.zeros_like(system.ends), system.ends)
    rate = torch.maximum(jacobian.abs().sum(dim=-1).amax(dim=(-2, -1)),
                         rhs.abs().amax(dim=(-2, -1)))
    step = torch.minimum(system.ends, .01 / rate.clamp_min(torch.finfo(y.dtype).tiny))
    sqrt6 = math.sqrt(6)
    tableau = torch.tensor([
        [(88 - 7 * sqrt6) / 360, (296 - 169 * sqrt6) / 1800, (-2 + 3 * sqrt6) / 225],
        [(296 + 169 * sqrt6) / 1800, (88 + 7 * sqrt6) / 360, (-2 - 3 * sqrt6) / 225],
        [(16 - sqrt6) / 36, (16 + sqrt6) / 36, 1 / 9],
    ], device=device, dtype=y.dtype)
    identity = torch.eye(3 * system.n, device=device, dtype=y.dtype)[None]
    # Left nullspace of the stoichiometric matrix, evaluated once per chunk.
    # Padded singular vectors are also invariants of the padded zero species.
    # Only U needs a complete species basis. Avoid an unused sides-by-sides
    # right basis when a mechanism has many more reaction sides than species.
    u, singular, _ = torch.linalg.svd(
        system.directions, full_matrices=system.directions.shape[-1] < system.n,
    )
    threshold = torch.finfo(y.dtype).eps * max(system.directions.shape[-2:]) * singular[:, :1]
    rank_columns = singular > threshold
    invariant = torch.ones((len(prepared), system.n), dtype=torch.bool, device=device)
    invariant[:, :singular.shape[-1]] = ~rank_columns
    conservation_tolerance = 20 * (atol + rtol * torch.linalg.vector_norm(system.initial, dim=-1))
    for _ in range(max_steps):
        running = time < system.ends
        if not bool(running.any()):
            break
        remaining = system.ends - time
        step = torch.where(running, torch.minimum(step, remaining), 0)
        underflow = running & ((time + step == time) | (step <= 0))
        if bool(underflow.any()):
            system.fail(underflow, "Chemical step size underflow; increase tolerances or check rates.")
        full, full_ok = _radau_step(system, y, step, tableau, identity, rtol, atol)
        half, half_ok = _radau_step(system, y, step / 2, tableau, identity, rtol, atol)
        refined, refined_ok = _radau_step(system, half, step / 2, tableau, identity, rtol, atol)
        weight = atol + rtol * torch.maximum(y.abs(), refined.abs())
        # Step doubling estimates the refined local error as |fine-coarse|/31.
        # Reserve a factor-four margin for accumulation over accepted steps;
        # retain the unextrapolated Radau state and its stiff stability.
        error = 4 * ((refined - full).abs() / (31 * weight)).amax(dim=-1)
        finite = torch.isfinite(refined).all(dim=-1) & torch.isfinite(error)
        positive = refined.amin(dim=-1) >= -10 * atol
        success = full_ok & half_ok & refined_ok & finite & positive
        accepted = running & success & (error <= 1)
        clipped = refined.clamp_min(0)
        drift = torch.einsum("bni,bn->bi", u, clipped - system.initial).abs()
        violated = accepted & ((drift * invariant).amax(dim=-1) > conservation_tolerance)
        if bool(violated.any()):
            system.fail(violated, "Chemical evolution violates stoichiometric conservation.")
        y = torch.where(accepted[:, None], clipped, y)
        time = torch.where(accepted, torch.where(step >= remaining, system.ends, time + step), time)
        factor = (.9 * error.clamp_min(1.e-16).pow(-1 / 6)).clamp(.2, 5.)
        factor = torch.where(success, factor, .2)
        # A rejected step must shrink even when its failure was not an error estimate.
        factor = torch.where(accepted, factor, factor.clamp_max(.5))
        step = step * factor
    else:
        unfinished = time < system.ends
        if bool(unfinished.any()):
            system.fail(unfinished, f"Chemical integration exceeded max_steps={max_steps}.")
    values = y * system.scales[:, None]
    invalid = ~torch.isfinite(values).all(dim=-1)
    if bool(invalid.any()):
        system.fail(invalid, "Chemical concentrations overflow after scaling.")
    return values.cpu().tolist()


def chem_step_bef_CV_batch(
    models: Sequence[_GraphOrCase],
    waiting_time_s: float | Sequence[float] = 0.0,
    *,
    device: torch.device | str | None = None,
    rtol: float = 1.e-8,
    atol: float = 1.e-12,
    batch_size: int = 1024,
    max_steps: int = 10000,
    cache: ChemicalPreparationCache | None = None,
    group_by_kinetics: bool = True,
) -> tuple[_GraphOrCase, ...]:
    """Copy graphs/cases and evolve their bulk chemistry in bounded tensor batches.

    A scalar wait applies to every model; a sequence gives each model its own
    duration in seconds. Heterogeneous mechanisms are padded within each chunk.
    ``device=None`` means CPU; ``device="cuda"`` keeps the implicit solves on
    CUDA and fails if CUDA is unavailable. There is no SciPy dependency or CPU
    fallback. Graph packing and the final graph copies use host memory.

    The closed, well-mixed solution evolves for a finite time without electrode
    reactions or diffusion. ``nu`` controls stoichiometry; ``order`` controls
    rate exponents (default ``nu``). First-/second-order polynomial sides use
    exact zeros, while general orders use the native concentration floor.
    The experiment, including its electrode rest, is preserved.

    FP64 Radau IIA uses full analytic Newton matrices and step doubling, with
    separate adaptive steps for every model. ``atol`` is relative to each
    model's largest initial concentration (or 1 mol/m^3 for a blank). Tiny
    negatives up to ten scaled absolute tolerances are clipped; conservation
    is checked on every accepted step. Newton retries are bounded, and
    ``max_steps`` bounds attempted steps per chunk (including rejections).

    Dense three-stage matrices cost O(batch_size * species**2) memory; padding
    and Python-controlled adaptive iterations can limit throughput for very
    large or dissimilar mechanisms. Choose smaller chunks to limit memory.
    This preprocessing returns Python graph copies and is not differentiable.
    An explicit ``ChemicalPreparationCache`` reuses waited concentrations for
    identical chemical inputs, waits and numerical settings on the same backend.
    Repeated missing inputs within one call are integrated once. Inputs are still
    validated, and returned graph copies never share cached mutable state.
    With ``group_by_kinetics=True``, unresolved cases with identical chemical
    structure may be ordered by a rate/time proxy when they span multiple chunks
    and at least a hundredfold proxy range. Chunk sizes, output order and model
    indices are preserved. ``False`` retains input-order chunks.
    """
    if not isinstance(group_by_kinetics, bool):
        raise TypeError("group_by_kinetics must be a bool.")
    _check_cache(cache)
    rtol = _nonnegative(rtol, "rtol")
    atol = _nonnegative(atol, "atol")
    if rtol == 0 or atol == 0:
        raise ValueError("rtol and atol must be positive.")
    batch_size = _positive_integer(batch_size, "batch_size")
    max_steps = _positive_integer(max_steps, "max_steps")
    models = tuple(models)
    if isinstance(waiting_time_s, Real):
        waits = [_nonnegative(waiting_time_s, "waiting_time_s")] * len(models)
    else:
        if isinstance(waiting_time_s, (str, bytes)):
            raise ValueError("waiting_time_s must be a nonnegative number or a sequence of them.")
        try:
            waits = [_nonnegative(value, "waiting_time_s") for value in waiting_time_s]
        except TypeError as exc:
            raise ValueError("waiting_time_s must be a nonnegative number or a sequence of them.") from exc
        if len(waits) != len(models):
            raise ValueError("waiting_time_s must have one value per model.")
    results = []
    prepared = []
    for index, (model, end) in enumerate(zip(models, waits)):
        if not isinstance(model, (MechanismGraph, CVGraphCase)):
            raise TypeError("models must contain only MechanismGraph or CVGraphCase objects.")
        result = deepcopy(model)
        results.append(result)
        if end:
            graph = result.graph if isinstance(result, CVGraphCase) else result
            case = _prepare_graph(graph, index, end)
            if case is not None:
                prepared.append(case)
    if not prepared:
        return tuple(results)
    device = torch.device("cpu" if device is None else device)
    if device.type not in ("cpu", "cuda"):
        raise ValueError("Chemical waiting supports CPU or CUDA devices.")
    if device.type == "cuda" and not torch.cuda.is_available():
        # Import lazily: the public CUDA runner also imports this adapter.
        from .simulate import CudaCVUnavailableError
        raise CudaCVUnavailableError("CUDA chemical waiting requested, but CUDA is unavailable.")
    pending: dict[tuple, _PreparedWait] = {}
    pending_indices: dict[tuple, list[int]] = {}
    pending_by_index: dict[int, tuple] = {}
    published: list[tuple[tuple, tuple[float, ...], int]] = []
    if cache is not None:
        # Canonicalize implicit cuda to its actual device before keying results.
        device = (torch.device("cuda", torch.cuda.current_device() if device.index is None else device.index)
                  if device.type == "cuda" else torch.device("cpu"))
        for case in prepared:
            key = _cache_key(case, device, rtol, atol, max_steps)
            values, generation = cache._get(key)
            if values is not None:
                _replace_initials(results, case.index, values)
                continue
            pending_key = (key, generation)
            if pending_key not in pending:
                pending[pending_key] = case
                pending_indices[pending_key] = []
                pending_by_index[case.index] = pending_key
            pending_indices[pending_key].append(case.index)
        prepared = [replace(case, source_indices=tuple(pending_indices[key]))
                    for key, case in pending.items()]
    if group_by_kinetics:
        prepared = _group_prepared_by_kinetics(prepared, batch_size)
    with torch.no_grad():
        for offset in range(0, len(prepared), batch_size):
            chunk = prepared[offset:offset + batch_size]
            values = _integrate_chunk(chunk, device, rtol, atol, max_steps)
            for case, row in zip(chunk, values):
                for index in case.source_indices or (case.index,):
                    _replace_initials(results, index, row)
                if cache is not None:
                    key, generation = pending_by_index[case.index]
                    published.append((key, tuple(float(value) for value in row[:len(case.initial)]), generation))
    if cache is not None:
        cache._publish(published)
    return tuple(results)


def chem_step_bef_CV(
    model: _GraphOrCase,
    waiting_time_s: float = 0.0,
    *,
    device: torch.device | str | None = None,
    rtol: float = 1.e-8,
    atol: float = 1.e-12,
    max_steps: int = 10000,
    cache: ChemicalPreparationCache | None = None,
) -> _GraphOrCase:
    """Single-model wrapper for :func:`chem_step_bef_CV_batch` (CPU by default)."""
    end = _nonnegative(waiting_time_s, "waiting_time_s")
    return chem_step_bef_CV_batch((model,), end, device=device, rtol=rtol, atol=atol,
                                  max_steps=max_steps, cache=cache)[0]


def _prepare_chemical_wait(
    cases: Sequence[CVGraphCase], waiting_time_s: float, *, device: torch.device | str | None = None,
    cache: ChemicalPreparationCache | None = None,
) -> Sequence[CVGraphCase]:
    """Preserve the original simulation path for a zero wait."""
    _check_cache(cache)
    waiting_time_s = _nonnegative(waiting_time_s, "waiting_time_s")
    if waiting_time_s == 0:
        return cases
    return chem_step_bef_CV_batch(cases, waiting_time_s, device=device, cache=cache)
