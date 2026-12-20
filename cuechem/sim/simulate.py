"""Production CUDA CV entry point: config validation, microbatching and result combination."""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
from numbers import Real
import warnings
from typing import Any, Mapping, Sequence

import torch

from .batch import CVGraphBatchBuilder, CVGraphSparseBatch
from .chem_step_bef_CV import ChemicalPreparationCache, _prepare_chemical_wait
from .constants import (
    DEFAULT_CN_RETRY_DEPTH,
    DEFAULT_STARTUP_RAMPS,
    DEFAULT_STARTUP_GRADING_DEPTH,
)
from .driver import (
    _NATIVE_STATS,
    _NativeLoopUnavailable,
    _dense_case_diffusion,
    _require_uniform_schedule,
    _validate_cn_retry_depth,
    _validate_startup_grading,
    simulate_cv_sparse,
)
from .grid import _resolve_domain_length
from .mechanism import CVGraphCase
from .resolution import ResolutionPolicy, ResolutionWarning, plan_cv_resolution


class CudaCVUnavailableError(RuntimeError):
    """Raised when the strict production CUDA CV runtime is unavailable."""


@dataclass(frozen=True)
class CudaCVRuntimeConfig:
    """Mesh, time-substep and microbatch-size controls for :func:`simulate_cv_graph_batch`."""

    grid_points: int = 96
    domain_factor: float = 8.0
    grid_growth_factor: float = 1.03
    time_substeps: int = 1
    max_cases_per_solve: int | None = None
    resolution_policy: ResolutionPolicy | None = None
    startup_ramps: int = DEFAULT_STARTUP_RAMPS
    startup_grading_depth: int = DEFAULT_STARTUP_GRADING_DEPTH
    cn_retry_depth: int = DEFAULT_CN_RETRY_DEPTH

    def __post_init__(self) -> None:
        _validate_config_fields(
            self, ("grid_points", "time_substeps"), "max_cases_per_solve"
        )


def _validate_config_fields(
    config: Any, int_fields: Sequence[str], optional_int_field: str
) -> None:
    """Shared mesh/time validation of CudaCVRuntimeConfig and CpuCVProcessConfig."""

    policy = getattr(config, "resolution_policy", None)
    if policy is not None and not isinstance(policy, ResolutionPolicy):
        raise TypeError("resolution_policy must be a ResolutionPolicy instance or None.")
    for field_name in int_fields:
        value = getattr(config, field_name)
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{field_name} must be a positive integer.")
    for field_name in ("domain_factor", "grid_growth_factor"):
        value = getattr(config, field_name)
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(float(value))
            or float(value) <= 0.0
        ):
            raise ValueError(f"{field_name} must be finite and positive.")
    if config.grid_growth_factor < 1.0:
        raise ValueError("grid_growth_factor must be >= 1.0.")
    _validate_startup_grading(
        config.startup_ramps, config.startup_grading_depth, config.time_substeps
    )
    _validate_cn_retry_depth(config.cn_retry_depth)
    value = getattr(config, optional_int_field)
    if value is not None and (
        isinstance(value, bool) or not isinstance(value, int) or value < 1
    ):
        raise ValueError(f"{optional_int_field} must be a positive integer or None.")


def _resolve_cuda_cv_runtime_config(
    config: CudaCVRuntimeConfig | None,
) -> CudaCVRuntimeConfig:
    if config is None:
        return CudaCVRuntimeConfig()
    if not isinstance(config, CudaCVRuntimeConfig):
        raise TypeError("config must be a CudaCVRuntimeConfig instance.")
    return config


def _validate_species_count(sparse_batch: CVGraphSparseBatch) -> None:
    species_count = int(sparse_batch.max_states)
    if species_count < 1:
        raise ValueError("CUDA CV requires at least one species.")
    if species_count > 16:
        raise ValueError(
            "CUDA CV supports at most 16 species per case; "
            f"received {species_count}."
        )


def _scalar_result_count(result: Mapping[str, Any], key: str) -> int:
    value = result.get(key)
    if isinstance(value, torch.Tensor):
        if value.numel() != 1:
            raise RuntimeError(f"CV result field {key!r} must be scalar.")
        return int(value.detach().cpu().item())
    if isinstance(value, int):
        return value
    raise RuntimeError(f"CV result is missing scalar field {key!r}.")


def _validate_native_result(
    result: Mapping[str, Any],
    *,
    backend: str,
    label: str,
    error: type[Exception],
) -> None:
    """Require a result produced by the complete native ``backend`` loop."""

    reported = result.get("simulation_loop_backend")
    if reported != backend:
        raise error(
            f"{label} requires the complete {backend} loop; "
            f"solver reported {reported!r}."
        )


def _validate_native_cuda_result(result: Mapping[str, Any]) -> None:
    _validate_native_result(
        result,
        backend="native_cuda_full",
        label="Production CV",
        error=CudaCVUnavailableError,
    )


def _result_tensor_device(result: Mapping[str, Any]) -> torch.device:
    for key in ("current_density_a_per_m2", "times_s", "voltage_v", "batch_size"):
        value = result.get(key)
        if isinstance(value, torch.Tensor):
            return value.device
    raise RuntimeError("CUDA CV result does not contain a tensor output device.")


def _slice_case_override(value: torch.Tensor, indices: Sequence[int]) -> torch.Tensor:
    index = torch.tensor(indices, dtype=torch.long, device=value.device)
    return value.index_select(0, index)


def _run_cv_sparse_cuda_native(
    sparse_batch: CVGraphSparseBatch,
    *,
    config: CudaCVRuntimeConfig,
    domain_length_override: torch.Tensor | None,
) -> dict[str, Any]:
    try:
        result = simulate_cv_sparse(
            sparse_batch,
            grid_points=config.grid_points,
            domain_factor=config.domain_factor,
            grid_growth_factor=config.grid_growth_factor,
            time_substeps=config.time_substeps,
            startup_ramps=config.startup_ramps,
            startup_grading_depth=config.startup_grading_depth,
            cn_retry_depth=config.cn_retry_depth,
            device="cuda",
            domain_length_override=domain_length_override,
        )
    except _NativeLoopUnavailable as exc:
        raise CudaCVUnavailableError(str(exc)) from exc
    _validate_native_cuda_result(result)
    return result


def _simulate_cv_sparse_cuda_batch(
    sparse_batch: CVGraphSparseBatch,
    *,
    config: CudaCVRuntimeConfig | None = None,
) -> dict[str, Any]:
    """Strict CUDA runner for an already compiled sparse graph batch."""

    config = _resolve_cuda_cv_runtime_config(config)
    if int(sparse_batch.num_cases) < 1:
        raise ValueError("Production CUDA CV requires at least one case.")
    _validate_species_count(sparse_batch)
    _require_uniform_schedule(sparse_batch, "Production CUDA CV")
    if not torch.cuda.is_available():
        raise CudaCVUnavailableError(
            "Production CV requires CUDA, but torch.cuda.is_available() is false. "
            "Use simulate_cv_graph_batch_processes for native CPU runs."
        )

    batch_size = int(sparse_batch.num_cases)
    solve_limit = config.max_cases_per_solve or batch_size
    if solve_limit >= batch_size:
        result = _run_cv_sparse_cuda_native(
            sparse_batch,
            config=config,
            domain_length_override=None,
        )
        microbatch_indices = (tuple(range(batch_size)),)
    else:
        full_domain_length = _domain_length_from_sparse_batch(
            sparse_batch,
            domain_factor=config.domain_factor,
            device=torch.device("cpu"),
        )

        grouped_results: list[tuple[list[int], dict[str, Any]]] = []
        microbatch_indices_list: list[tuple[int, ...]] = []
        for start in range(0, batch_size, solve_limit):
            indices = list(range(start, min(start + solve_limit, batch_size)))
            sub_batch = sparse_batch.select_cases(indices)
            sub_result = _run_cv_sparse_cuda_native(
                sub_batch,
                config=config,
                domain_length_override=_slice_case_override(
                    full_domain_length, indices
                ),
            )
            grouped_results.append((indices, sub_result))
            microbatch_indices_list.append(tuple(indices))
        result = _combine_sparse_waveform_group_results(
            grouped_results,
            sparse_batch,
            device=_result_tensor_device(grouped_results[0][1]),
        )
        microbatch_indices = tuple(microbatch_indices_list)

    result_device = _result_tensor_device(result)
    result["cuda_runtime"] = "native_cuda_full"
    result["microbatch_count"] = torch.tensor(
        len(microbatch_indices),
        device=result_device,
    )
    result["microbatch_indices"] = microbatch_indices
    return result


def _apply_resolution_policy(cases: Sequence[CVGraphCase], config: Any):
    """Apply scalar planning once, before packing or chunking a public batch."""

    if config.resolution_policy is None:
        return cases, config, None
    plan = plan_cv_resolution(cases, config=config, policy=config.resolution_policy)
    if plan.resolution_limited:
        reasons = sorted({reason for case in plan.cases for reason in case.limiting_reasons})
        warnings.warn(
            "Automatic resolution could not meet every target within the configured "
            "work budget: " + ", ".join(reasons) +
            ". Inspect result['resolution_plan']; offline validation is required.",
            ResolutionWarning, stacklevel=3,
        )
    selected_config = replace(config, grid_growth_factor=plan.grid_growth_factor,
                              time_substeps=plan.time_substeps, resolution_policy=None)
    selected_cases = tuple(replace(case, experiment=replace(case.experiment, rest_dt_s=dt))
                           for case, dt in zip(cases, plan.rest_dt_s))
    return selected_cases, selected_config, plan


def _validate_scan_rate_panel(
    scan_rates_v_per_s: Sequence[float] | None,
) -> tuple[float, ...] | None:
    """Normalize a shared panel before potentially expensive chemical preparation."""

    if scan_rates_v_per_s is None:
        return None
    if isinstance(scan_rates_v_per_s, (str, bytes)):
        raise TypeError("scan_rates_v_per_s must be a sequence of real numbers.")
    try:
        values = tuple(scan_rates_v_per_s)
    except TypeError as exc:
        raise TypeError("scan_rates_v_per_s must be a sequence of real numbers.") from exc
    if not values:
        raise ValueError("scan_rates_v_per_s must not be empty.")
    rates = []
    for value in values:
        if isinstance(value, bool) or not isinstance(value, Real):
            raise TypeError("scan_rates_v_per_s entries must be real numbers, not bool or strings.")
        try:
            rate = float(value)
        except OverflowError as exc:
            raise ValueError("scan_rates_v_per_s entries must be finite and positive.") from exc
        if not math.isfinite(rate) or rate <= 0.0:
            raise ValueError("scan_rates_v_per_s entries must be finite and positive.")
        rates.append(rate)
    return tuple(rates)


def _expand_scan_rate_panel(
    cases: Sequence[CVGraphCase], rates: Sequence[float] | None,
) -> Sequence[CVGraphCase]:
    """Expand validated rates in case-major order while retaining graph objects."""
    if rates is None:
        return cases
    return tuple(
        replace(case, experiment=replace(case.experiment, scan_rate_v_per_s=rate))
        for case in cases for rate in rates
    )


def simulate_cv_graph_batch(
    cases: Sequence[CVGraphCase],
    *,
    config: CudaCVRuntimeConfig | None = None,
    waiting_time_s: float = 0.0,
    scan_rates_v_per_s: Sequence[float] | None = None,
    chemical_cache: ChemicalPreparationCache | None = None,
) -> dict[str, Any]:
    """Simulate graph CV cases with the native CUDA solver (FP64, CN/Newton with BE recovery).

    Raises :class:`CudaCVUnavailableError` without CUDA or the native extension (no fallback).
    The result includes ``current_density_a_per_m2`` (``[cases, steps + 1]``) and the end-of-scan
    ``final_state_mol_per_m3`` (``[cases, grid_points, species]``): nodes sit at ``grid_x_m``,
    excluding the electrode and the bulk boundary; species follow ``state_ids[case]``, zero-padded.
    ``waiting_time_s`` evolves batched bulk chemistry on CUDA before planning and CV.
    For different waits per case or custom tolerances, apply :func:`chem_step_bef_CV_batch`
    explicitly and leave this argument zero.

    With ``scan_rates_v_per_s``, chemical waiting runs once per input case, then each
    prepared case runs at every supplied rate before resolution planning. Flat output row
    ``case_index * len(scan_rates_v_per_s) + rate_index`` follows the supplied rate order.
    Other experiment fields, including electrode rest, are preserved. With ``None``, each
    case uses its own scan rate. Input cases are never modified.
    ``chemical_cache`` optionally reuses pre-CV chemical concentrations across calls;
    electrode rest and CV are always recomputed with the current experiment.
    """

    config = _resolve_cuda_cv_runtime_config(config)
    rates = _validate_scan_rate_panel(scan_rates_v_per_s)
    cases = _prepare_chemical_wait(cases, waiting_time_s, device="cuda", cache=chemical_cache)
    cases = _expand_scan_rate_panel(cases, rates)
    cases, config, plan = _apply_resolution_policy(cases, config)
    sparse_batch = CVGraphBatchBuilder().build(
        cases
    ).to_sparse_reaction_batch()
    result = _simulate_cv_sparse_cuda_batch(
        sparse_batch,
        config=config,
    )
    if plan is not None:
        result["resolution_plan"] = plan
    return result


def _domain_length_from_sparse_batch(
    sparse_batch: CVGraphSparseBatch,
    *,
    domain_factor: float,
    device: torch.device,
) -> torch.Tensor:
    state_mask = sparse_batch.state_mask.to(device=device)
    diffusion = _dense_case_diffusion(sparse_batch, device)
    total_time = (
        2.0
        * sparse_batch.cycles.to(device=device, dtype=torch.float64)
        * torch.abs(
            sparse_batch.e_start_volt.to(device=device, dtype=torch.float64)
            - sparse_batch.e_vertex_volt.to(device=device, dtype=torch.float64)
        )
        / sparse_batch.scan_rate_v_per_s.to(device=device, dtype=torch.float64)
        + sparse_batch.rest_time_s.to(device=device, dtype=torch.float64)
    )
    return _resolve_domain_length(
        diffusion,
        total_time,
        domain_factor,
        active_mask=state_mask,
    )


def _combine_sparse_waveform_group_results(
    group_results: list[tuple[list[int], dict[str, Any]]],
    sparse_batch: CVGraphSparseBatch,
    *,
    device: torch.device,
) -> dict[str, Any]:
    if not group_results:
        raise ValueError("Expected at least one waveform group result.")
    batch_size = int(sparse_batch.num_cases)
    max_states = int(sparse_batch.max_states)
    for _, result in group_results:
        # A group may hold fewer species than the full batch; pad with zeros.
        for key in ("final_state_mol_per_m3", "surface_concentration_mol_per_m3"):
            if key in result and result[key].shape[-1] < max_states:
                result[key] = torch.nn.functional.pad(result[key], (0, max_states - result[key].shape[-1]))
    first_indices, first = group_results[0]
    combined: dict[str, Any] = {}

    for key, value in first.items():
        if key == "sparse_reaction_batch":
            continue
        if (
            isinstance(value, torch.Tensor)
            and value.ndim >= 1
            and int(value.shape[0]) == len(first_indices)
        ):
            out = torch.empty(
                (batch_size, *value.shape[1:]),
                dtype=value.dtype,
                device=value.device,
            )
            for indices, result in group_results:
                if result[key].shape[1:] != value.shape[1:]:
                    raise ValueError(
                        "Sparse waveform groups produced different output "
                        "shapes. Run scan schedules with different cycles or "
                        "points_per_segment separately."
                    )
                index_tensor = torch.tensor(indices, dtype=torch.long, device=value.device)
                out[index_tensor] = result[key]
            combined[key] = out
        else:
            combined[key] = value

    for _, key, reduce in _NATIVE_STATS:
        combined[key] = torch.tensor(
            reduce(_scalar_result_count(result, key) for _, result in group_results),
            device=device,
        )

    combined["batch_size"] = torch.tensor(batch_size, device=device)
    combined["sparse_reaction_batch"] = sparse_batch
    combined["case_names"] = sparse_batch.case_names
    combined["graph_names"] = sparse_batch.graph_names
    combined["state_ids"] = sparse_batch.state_ids
    combined["event_ids"] = sparse_batch.event_ids
    return combined
